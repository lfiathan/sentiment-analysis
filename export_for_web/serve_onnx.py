"""Simple FastAPI server to serve an exported ONNX classification model.

Usage:
    uvicorn serve_onnx:app --host 0.0.0.0 --port 8000

POST /predict
    JSON body: { "text": "some text to classify" }
    Response: {"label": <int>, "score": <float>, "logits": [..]}
"""
from pathlib import Path
from typing import Dict

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer


class PredictRequest(BaseModel):
    text: str


MODEL_DIR = Path(__file__).resolve().parent
# default names; place your exported ONNX next to this script or pass absolute path
ONNX_PATH = MODEL_DIR / "model.onnx"

app = FastAPI(title="ONNX Sentiment Inference")


def load_session(onnx_path: Path):
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found at {onnx_path}")
    sess_options = ort.SessionOptions()
    session = ort.InferenceSession(str(onnx_path), sess_options, providers=["CPUExecutionProvider"])
    return session


print("Loading tokenizer from parent folder (expects tokenizer files in ../my_sentiment_model or next to ONNX)...")
# Try to find tokenizer next to ONNX or in repo's my_sentiment_model
tokenizer = None
try:
    # prefer local sibling folder `my_sentiment_model` if present
    candidates = [MODEL_DIR / ".." / "my_sentiment_model", MODEL_DIR]
    for c in candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(c, local_files_only=True)
            print(f"Loaded tokenizer from {c}")
            break
        except Exception:
            continue
    if tokenizer is None:
        raise RuntimeError("Could not load tokenizer from local folders. Put tokenizer files next to this script or in ../my_sentiment_model.")
except Exception as e:
    print("Tokenizer load error:", e)
    raise


session = load_session(ONNX_PATH)


def predict_text(text: str, max_length: int = 128) -> Dict:
    enc = tokenizer(text, truncation=True, padding="max_length", max_length=max_length, return_tensors="np")
    # Ensure types compatible with ONNX Runtime
    ort_inputs = {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    }
    logits = session.run(None, ort_inputs)[0]
    # apply softmax
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    top_idx = int(np.argmax(probs, axis=-1)[0])
    top_score = float(probs[0, top_idx])
    return {"label": top_idx, "score": top_score, "logits": logits[0].tolist()}


@app.post("/predict")
def predict(req: PredictRequest):
    return predict_text(req.text)
