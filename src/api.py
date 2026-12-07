"""Low-latency scoring API. Launch with: uvicorn src.api:app --host 127.0.0.1 --port 8000"""
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.mask import mask_text

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
CACHE_SIZE = int(os.getenv("SCORE_CACHE_SIZE", "10000"))
_cache = OrderedDict()
_lock = threading.Lock()
_model = None
app = FastAPI(title="Korean Chat Safety Scoring API", version="1.0.0")


class ScoreRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class MaskRequest(ScoreRequest):
    threshold: float = Field(default=0.95, ge=0, le=1)


def normalize(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", " EMAIL ", text)
    text = re.sub(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)", " PHONE ", text)
    text = re.sub(r"@[\w.-]+", " USER ", text)
    return re.sub(r"\s+", " ", text).strip()


@app.on_event("startup")
def load_model():
    global _model
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok" if _model is not None else "model_not_loaded", "cache_entries": len(_cache)}


@app.post("/v1/score")
def score(req: ScoreRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Train it and restart the API.")
    text = normalize(req.text)
    if not text:
        raise HTTPException(status_code=422, detail="text must contain non-whitespace characters")
    with _lock:
        if text in _cache:
            value = _cache.pop(text)
            _cache[text] = value
            return {"score": value, "cached": True}
    classes = list(_model.classes_)
    probs = _model.predict_proba([text])[0]
    value = float(probs[classes.index("offensive")])
    with _lock:
        _cache[text] = value
        if len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    return {"score": value, "cached": False}


def score_many(texts):
    """여러 문장을 한 번에 채점한다. 캐시는 쓰지 않는다(어절 조각이 캐시를 밀어내지 않게)."""
    normalized = [normalize(t) for t in texts]
    column = list(_model.classes_).index("offensive")
    return [float(p[column]) if t else 0.0 for t, p in zip(normalized, _model.predict_proba(normalized))]


@app.post("/v1/mask")
def mask(req: MaskRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Train it and restart the API.")
    value, masked = mask_text(req.text, score_many, req.threshold)
    return {"score": value, "masked": masked}
