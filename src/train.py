import argparse
import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

LABEL_MAP = {"0": "clean", "1": "offensive", "2": "offensive", "clean": "clean", "none": "clean", "normal": "clean", "non-toxic": "clean", "non_toxic": "clean", "offensive": "offensive", "toxic": "offensive", "hate": "offensive", "욕설": "offensive", "비속어": "offensive"}


def normalize_text(value):
    s = str(value).strip().lower()
    s = re.sub(r"https?://\S+|www\.\S+", " URL ", s)
    s = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", " EMAIL ", s)
    s = re.sub(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)", " PHONE ", s)
    s = re.sub(r"@[\w.-]+", " USER ", s)
    return re.sub(r"\s+", " ", s).strip()


def read_one(path, text_col, label_col, source_override=None):
    # Support CSV and TSV exports. Callers may add mappings for other formats.
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"{path}: columns={list(df.columns)}; required {text_col!r} and {label_col!r}")
    out = pd.DataFrame({"text": df[text_col], "raw_label": df[label_col]})
    out["source"] = df["source"].fillna("unknown").astype(str) if "source" in df else (source_override or path.parent.name)
    out["source"] = source_override or out["source"]
    out["label"] = out.raw_label.astype(str).str.strip().str.lower().map(LABEL_MAP)
    out["text"] = out.text.fillna("").map(normalize_text)
    return out.drop(columns="raw_label")


def load_data(path, text_col, label_col, source_override=None):
    files = [path] if path.is_file() else sorted([*path.rglob("*.csv"), *path.rglob("*.tsv")])
    if not files:
        raise SystemExit(f"CSV/TSV 파일이 없습니다: {path}")
    frames = []
    for file in files:
        override = source_override
        if override is None and file.name.lower().startswith("train") and "kaggle" in str(file.parent).lower():
            override = "kaggle_korean_hate_chat_train"
        try:
            frames.append(read_one(file, text_col, label_col, override))
        except ValueError as e:
            raise SystemExit(str(e))
    data = pd.concat(frames, ignore_index=True)
    data["label"] = data.label.replace(r"^\s*$", pd.NA, regex=True)
    unknown = data.label.isna()
    if unknown.any():
        examples = data.loc[unknown, "source"].value_counts().to_dict()
        print(f"지원하지 않는 라벨 {int(unknown.sum())}개 제외: {examples}")
    data = data.dropna(subset=["label"])
    data = data[data.text.str.len().between(2, 2000)]
    data = data.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    if data.label.nunique() != 2 or data.label.value_counts().min() < 2:
        raise SystemExit("clean/offensive 두 라벨 모두 최소 2개 이상의 유효 행이 필요합니다")
    return data


def main():
    p = argparse.ArgumentParser(description="한국어 비속어 이진 분류기 학습")
    p.add_argument("--input", type=Path, default=Path("data/raw"))
    p.add_argument("--text-column", default="text")
    p.add_argument("--label-column", default="label")
    p.add_argument("--source", help="입력 파일 전체의 출처명 지정")
    p.add_argument("--holdout-source", help="선택: 이 출처 전체를 테스트에 둠")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    data = load_data(a.input, a.text_column, a.label_column, a.source)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    data.to_csv("data/processed/merged.csv", index=False)
    if a.holdout_source:
        test_mask = data.source.eq(a.holdout_source)
        train, test = data[~test_mask], data[test_mask]
        if train.empty or test.empty or train.label.nunique() < 2 or test.label.nunique() < 2:
            raise SystemExit("학습과 홀드아웃 출처 테스트 각각에 두 라벨이 모두 필요합니다")
    elif data.source.nunique() > 1:
        # Keep exact duplicate messages out of both sides; use source holdout when feasible.
        splitter = StratifiedGroupKFold(n_splits=min(5, data.source.nunique()), shuffle=True, random_state=a.seed)
        choices = list(splitter.split(data, data.label, groups=data.source))
        valid = [(tr, te) for tr, te in choices if data.iloc[tr].label.nunique() == 2 and data.iloc[te].label.nunique() == 2]
        if valid:
            tr, te = valid[0]
            train, test = data.iloc[tr], data.iloc[te]
        else:
            print("출처별 라벨 구성이 맞지 않아 문장 중복 제거 후 층화 분할합니다.")
            train, test = train_test_split(data, test_size=0.2, random_state=a.seed, stratify=data.label)
    else:
        train, test = train_test_split(data, test_size=0.2, random_state=a.seed, stratify=data.label)

    model = Pipeline([
        ("char_tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, max_features=400000, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=a.seed)),
    ])
    model.fit(train.text, train.label)
    pred = model.predict(test.text)
    report = classification_report(test.label, pred, labels=["clean", "offensive"], output_dict=True, zero_division=0)
    joblib.dump(model, "artifacts/model.joblib")
    Path("artifacts/report.txt").write_text(classification_report(test.label, pred, labels=["clean", "offensive"], zero_division=0), encoding="utf-8")
    metrics = {"rows_total": int(len(data)), "rows_train": int(len(train)), "rows_test": int(len(test)), "label_counts": {k: int(v) for k, v in data.label.value_counts().items()}, "sources": sorted(data.source.unique().tolist()), "test_sources": sorted(test.source.unique().tolist()), "macro_f1": float(f1_score(test.label, pred, average="macro")), "confusion_matrix_labels_clean_offensive": confusion_matrix(test.label, pred, labels=["clean", "offensive"]).tolist(), "classification_report": report, "model": "char_tfidf_logistic_regression"}
    Path("artifacts/metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(Path("artifacts/report.txt").read_text(encoding="utf-8"))
    print("Saved: artifacts/model.joblib, artifacts/metrics.json")


if __name__ == "__main__":
    main()
