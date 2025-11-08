# Export model for web (ONNX) and serve from FastAPI

This folder contains utility scripts to export a Hugging Face sequence-classification model
to ONNX and run a minimal FastAPI server that performs inference using ONNX Runtime.

Files added
- `export_to_onnx.py`: Export a local HF model (safetensors or pytorch) to `model.onnx`.
- `serve_onnx.py`: Minimal FastAPI server exposing `/predict` which accepts `{ "text": "..." }`.
- `requirements_export.txt`: Python packages needed.

Quick steps

1) Create a virtualenv and install requirements (example):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r export_for_web/requirements_export.txt
```

2) Export ONNX (run from repo root):

```bash
python export_for_web/export_to_onnx.py --model_dir ./my_sentiment_model --output_path ./export_for_web/model.onnx --max_length 128
```

3) Start the server:

```bash
uvicorn export_for_web.serve_onnx:app --host 0.0.0.0 --port 8000
```

4) Call from React (example):

```javascript
// POST to http://localhost:8000/predict
async function classify(text) {
  const res = await fetch('http://localhost:8000/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text })
  });
  const data = await res.json();
  return data; // { label, score, logits }
}

// Usage in a React component
// const result = await classify('Saya sangat senang hari ini');
// console.log(result);
```

Notes and caveats
- Browser-side running (ONNX Runtime Web / WebGPU) is possible but requires a separate conversion and different packaging; serving via an API is simpler and recommended for large transformer models.
- ONNX export may require a compatible PyTorch and transformers version—if you see export errors, try lowering `--opset` to 12 or upgrade libraries.
- If your model uses extra inputs (like token_type_ids), you may need to adapt the exporter wrapper to include them.

Next steps
- (Optional) Provide a sample React component or convert the ONNX model to a browser-friendly format and demonstrate loading it client-side with `onnxruntime-web`.
