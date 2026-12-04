"""캐글 채팅 데이터 + 직접 라벨링한 댓글로 자모 CNN 학습. 실행: python -m src.train_cnn"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.cnn_model import JamoCNN, JamoCNNScorer, encode, normalize_text
from src.hard_rules import CHECK, CHECK2, apply_rules


def load_kaggle(path, negatives_per_positive, seed):
    """검증/시험은 원래 비율 그대로 떼고, 학습용 정상 문장만 줄인다."""
    rng = np.random.default_rng(seed)
    pos, neg, valid, test, hard, total = [], [], [], [], [], 0
    reader = pd.read_csv(path, sep="\t", chunksize=500_000, dtype=str, quoting=3, on_bad_lines="skip")
    for chunk in reader:
        chunk.columns = ["text", "label"]
        chunk = chunk[chunk.label.isin(["0", "1"]) & chunk.text.notna()]
        total += len(chunk)
        y_orig = chunk.label.astype(np.int8)
        y, harmless = apply_rules(chunk.text, y_orig)
        r = rng.random(len(chunk))
        for bucket, mask in ((valid, r < 0.007), (test, (r >= 0.007) & (r < 0.021))):
            bucket.append(pd.DataFrame({"text": chunk.text[mask], "y": y[mask], "y_orig": y_orig[mask]}))
        hard.append(chunk.text[(r >= 0.021) & harmless])
        rest = r >= 0.021
        pos.append(chunk.text[rest & (y == 1)])
        # 청크 안의 비율(약 4% 양성)을 기준으로 넉넉히 뽑은 뒤 마지막에 맞춘다.
        c = chunk.text[rest & (y == 0)]
        keep = min(len(c), int((rest & (y == 1)).sum() * negatives_per_positive * 1.15) + 1)
        neg.append(c.sample(keep, random_state=seed))
        print(f"  읽음 {total:,}", flush=True)
    pos, neg = pd.concat(pos), pd.concat(neg)
    neg = neg.sample(min(len(neg), len(pos) * negatives_per_positive), random_state=seed)
    train = pd.concat([pd.DataFrame({"text": pos, "y": 1}), pd.DataFrame({"text": neg, "y": 0})])
    parts = [train, pd.concat(valid), pd.concat(test)]
    for part in parts:
        part["text"] = part.text.map(normalize_text)
    train, valid, test = [p[p.text.str.len() >= 1].drop_duplicates("text") for p in parts]
    held = set(valid.text) | set(test.text)
    hard = pd.concat(hard).map(normalize_text).drop_duplicates()
    hard = pd.DataFrame({"text": hard[~hard.isin(held)], "y": 0})
    return train[~train.text.isin(held)], valid, test[~test.text.isin(set(valid.text))], total, hard


def load_comments(folder, seed):
    """댓글은 게시글/영상(source) 단위로 약 60/20/20 분리."""
    d = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("*.csv"))], ignore_index=True)
    d = d[d.label.isin(["clean", "offensive"])].copy()
    d["text"] = d.text.map(normalize_text)
    d = d[d.text.str.len() >= 1].drop_duplicates("text").reset_index(drop=True)
    d["y"] = (d.label == "offensive").astype(np.int8)
    folds = [te for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(d, d.y, groups=d.source)]
    test, valid = d.iloc[folds[0]], d.iloc[folds[1]]
    train = d.drop(index=np.concatenate(folds[:2]))
    return train, valid, test


def evaluate(scorer, frame, threshold):
    score = scorer.predict_proba(list(frame.text))[:, 1]
    y, pred = frame.y.to_numpy(), (score >= threshold).astype(int)
    rep = classification_report(y, pred, labels=[0, 1], target_names=["clean", "offensive"], output_dict=True, zero_division=0)
    return {"rows": int(len(frame)), "offensive_rows": int(y.sum()), "macro_f1": float(f1_score(y, pred, average="macro")),
            "offensive_precision": rep["offensive"]["precision"], "offensive_recall": rep["offensive"]["recall"],
            "offensive_f1": rep["offensive"]["f1-score"], "roc_auc": float(roc_auc_score(y, score)),
            "average_precision": float(average_precision_score(y, score)),
            "confusion_matrix_labels_clean_offensive": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def best_threshold(scorer, frame):
    score = scorer.predict_proba(list(frame.text))[:, 1]
    grid = np.arange(0.05, 0.96, 0.01)
    return float(max(grid, key=lambda t: f1_score(frame.y, score >= t, average="macro")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kaggle", type=Path, default=Path("data/raw/kaggle/data.tsv"))
    p.add_argument("--comments", type=Path, default=Path("data/raw/annotated"))
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--negatives-per-positive", type=int, default=4)
    p.add_argument("--comment-repeat", type=int, default=20)
    p.add_argument("--augment", type=Path, default=Path("data/raw/augment/hard_examples.csv"))
    p.add_argument("--hard-repeat", type=int, default=10)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    kg_train, kg_valid, kg_test, total, hard = load_kaggle(a.kaggle, a.negatives_per_positive, a.seed)
    c_train, c_valid, c_test = load_comments(a.comments, a.seed)
    held = set(c_valid.text) | set(c_test.text)
    kg_train = kg_train[~kg_train.text.isin(held)]
    extra = pd.read_csv(a.augment)
    extra = pd.DataFrame({"text": extra.text.map(normalize_text), "y": (extra.label == "offensive").astype(np.int8)})
    hard = pd.concat([hard, extra], ignore_index=True)
    check = {normalize_text(t) for t, _ in CHECK + CHECK2}
    hard = hard[~hard.text.isin(held | check)]
    kg_train = kg_train[~kg_train.text.isin(check)]
    print(f"보완 예문 {len(hard):,} (직접 작성 {len(extra):,}) x{a.hard_repeat}", flush=True)
    train = pd.concat([kg_train[["text", "y"]], *[c_train[["text", "y"]]] * a.comment_repeat, *[hard] * a.hard_repeat], ignore_index=True)
    print(f"캐글 원본 {total:,} / 학습 {len(kg_train):,} (욕설 {int(kg_train.y.sum()):,}) / 댓글 학습 {len(c_train):,} x{a.comment_repeat}", flush=True)

    x = torch.from_numpy(encode(list(train.text)))
    y = torch.from_numpy(train.y.to_numpy(np.float32))
    net = JamoCNN()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    steps = (len(x) + a.batch_size - 1) // a.batch_size
    lengths = torch.cat([(part != 0).sum(dim=1, dtype=torch.int16) for part in x.split(100_000)]).long()
    n_train, n_positive = len(kg_train), int(kg_train.y.sum())
    del train, kg_train, held
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps * a.epochs, pct_start=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    a.out.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for epoch in range(a.epochs):
        net.train()
        start, running = time.time(), 0.0
        # 길이가 비슷한 문장끼리 묶어 패딩 계산을 줄인다(묶음 순서는 무작위).
        order = torch.randperm(len(x))
        order = torch.cat([block[lengths[block].argsort()] for block in order.split(a.batch_size * 100)])
        batches = order.split(a.batch_size)
        for step, b in enumerate(torch.randperm(len(batches)).tolist()):
            idx = batches[b]
            width = max(int(lengths[idx].max()), 8)
            loss = loss_fn(net(x[idx, :width].long()), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
            if (step + 1) % 500 == 0:
                print(f"  epoch {epoch + 1} step {step + 1}/{steps} loss {running / (step + 1):.4f} {time.time() - start:.0f}s", flush=True)
        scorer = JamoCNNScorer(net)
        kg_ap = float(average_precision_score(kg_valid.y, scorer.predict_proba(list(kg_valid.text))[:, 1]))
        c_ap = float(average_precision_score(c_valid.y, scorer.predict_proba(list(c_valid.text))[:, 1]))
        history.append({"epoch": epoch + 1, "loss": running / steps, "kaggle_valid_ap": kg_ap, "comment_valid_ap": c_ap, "seconds": time.time() - start})
        print(json.dumps(history[-1]), flush=True)
        if kg_ap + c_ap > best:
            best = kg_ap + c_ap
            torch.save(net.state_dict(), a.out / "cnn_state.pt")

    net.load_state_dict(torch.load(a.out / "cnn_state.pt", weights_only=True))
    scorer = JamoCNNScorer(net)
    threshold = best_threshold(scorer, pd.concat([kg_valid[["text", "y"]], c_valid[["text", "y"]]]))
    site = c_test.source.str.split(":").str[0]
    metrics = {"model": "jamo_1d_cnn", "parameters": sum(t.numel() for t in net.parameters()), "kaggle_rows_total": total,
               "kaggle_rows_train": n_train, "kaggle_rows_train_offensive": n_positive, "comment_rows": {"train": len(c_train), "valid": len(c_valid), "test": len(c_test)},
               "comment_repeat": a.comment_repeat, "negatives_per_positive": a.negatives_per_positive, "history": history,
               "threshold_from_valid": threshold, "tests": {}}
    sets = {"kaggle_test": kg_test, "comment_test": c_test, **{f"comment_test_{k}": c_test[site == k] for k in sorted(site.unique())}}
    for name, frame in sets.items():
        metrics["tests"][name] = {"at_0.5": evaluate(scorer, frame, 0.5), "at_valid_threshold": evaluate(scorer, frame, threshold)}
    # 캐글 원래 라벨 기준 점수(이전 모델과 비교용)
    metrics["tests"]["kaggle_test_original_labels"] = {"at_0.5": evaluate(scorer, kg_test.assign(y=kg_test.y_orig), 0.5), "at_valid_threshold": evaluate(scorer, kg_test.assign(y=kg_test.y_orig), threshold)}
    joblib.dump(scorer, a.out / "model.joblib")
    (a.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"threshold(valid)={threshold:.2f}"]
    for name, r in metrics["tests"].items():
        for key, m in r.items():
            lines.append(f"{name:24s} {key:20s} rows={m['rows']:7d} macroF1={m['macro_f1']:.4f} P={m['offensive_precision']:.4f} R={m['offensive_recall']:.4f} AP={m['average_precision']:.4f}")
    (a.out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
