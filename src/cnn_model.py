"""자모 단위 소형 1D CNN. api.py가 그대로 쓸 수 있게 classes_ / predict_proba를 제공한다."""
import re

import numpy as np
import torch
from torch import nn

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ["", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"]
SYLLABLES = {0xAC00 + i: CHO[i // 588] + JUNG[i % 588 // 28] + JONG[i % 28] for i in range(11172)}

# 0은 패딩, 1은 목록에 없는 문자
CHARS = sorted(set(CHO + JUNG + "".join(JONG) + "".join(chr(c) for c in range(0x3131, 0x3164))
                   + "abcdefghijklmnopqrstuvwxyz0123456789 .,!?~^-_;:'\"()[]/*+=<>@#$%&|\\"))
VOCAB = {c: i + 2 for i, c in enumerate(CHARS)}
MAX_LEN = 160
STRIDE = 120
MAX_WINDOWS = 64  # API 최대 2000자(자모 약 6000개)를 끝까지 본다


def normalize_text(value):
    """train.py / api.py와 같은 정규화."""
    s = str(value).strip().lower()
    s = re.sub(r"https?://\S+|www\.\S+", " URL ", s)
    s = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", " EMAIL ", s)
    s = re.sub(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)", " PHONE ", s)
    s = re.sub(r"@[\w.-]+", " USER ", s)
    return re.sub(r"\s+", " ", s).strip()


def to_ids(text):
    jamo = text.lower().translate(SYLLABLES)
    return np.fromiter((VOCAB.get(c, 1) for c in jamo), dtype=np.uint8, count=len(jamo))


def encode(texts):
    """문장마다 앞 MAX_LEN 자모만 담은 배열(학습용)."""
    out = np.zeros((len(texts), MAX_LEN), dtype=np.uint8)
    for row, text in enumerate(texts):
        ids = to_ids(text)[:MAX_LEN]
        out[row, :len(ids)] = ids
    return out


class JamoCNN(nn.Module):
    def __init__(self, vocab=len(CHARS) + 2, emb=32, filters=64, kernels=(2, 3, 4, 5, 7)):
        super().__init__()
        self.embedding = nn.Embedding(vocab, emb, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb, filters, k, padding=k // 2) for k in kernels)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(filters * len(kernels), 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.embedding(x).transpose(1, 2)
        pooled = [torch.relu(conv(h)).amax(dim=2) for conv in self.convs]
        return self.head(torch.cat(pooled, dim=1)).squeeze(1)


class JamoCNNScorer:
    """긴 글은 겹치는 구간으로 나눠 가장 높은 점수를 쓴다."""

    classes_ = np.array(["clean", "offensive"])

    def __init__(self, net):
        self.net = net.eval()

    def predict_proba(self, texts, batch_size=1024):
        windows, owner = [], []
        for i, text in enumerate(texts):
            ids = to_ids(text)
            starts = range(0, max(len(ids) - MAX_LEN + STRIDE, 1), STRIDE)
            for start in list(starts)[:MAX_WINDOWS]:
                row = np.zeros(MAX_LEN, dtype=np.int64)
                part = ids[start:start + MAX_LEN]
                row[:len(part)] = part
                windows.append(row)
                owner.append(i)
        scores = np.zeros(len(texts))
        if windows:
            x = torch.from_numpy(np.stack(windows))
            with torch.inference_mode():
                p = torch.cat([torch.sigmoid(self.net(x[s:s + batch_size])) for s in range(0, len(x), batch_size)]).numpy()
            np.maximum.at(scores, np.array(owner), p)
        return np.column_stack([1 - scores, scores])

    def predict(self, texts):
        return self.classes_[(self.predict_proba(texts)[:, 1] >= 0.5).astype(int)]
