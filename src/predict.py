import argparse
import re
import sys
from pathlib import Path

import joblib

# 저장된 모델이 src.cnn_model을 참조하므로 프로젝트 루트를 import 경로에 둔다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def clean_text(s):
    s = s.strip().lower()
    s = re.sub(r"https?://\S+|www\.\S+", " URL ", s)
    s = re.sub(r"@[\w.-]+", " USER ", s)
    return re.sub(r"\s+", " ", s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--text", required=True)
    a = p.parse_args()
    model = joblib.load(a.model)
    text = clean_text(a.text)
    scores = model.predict_proba([text])[0]
    labels = model.classes_
    print({"label": str(model.predict([text])[0]), "probabilities": {str(k): round(float(v), 4) for k, v in zip(labels, scores)}})


if __name__ == "__main__":
    main()
