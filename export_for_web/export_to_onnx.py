"""Export a Hugging Face transformers sequence-classification model to ONNX.

Usage:
    python export_to_onnx.py --model_dir ../my_sentiment_model --output_path model.onnx --max_length 128

This script attempts to load the model & tokenizer from a local directory and
export a single ONNX file with dynamic axes for batch and sequence length.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def export_to_onnx(model_dir: str, output_path: str, max_length: int = 128, opset: int = 13):
    model_dir = Path(model_dir)
    output_path = Path(output_path)

    print(f"Loading tokenizer from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    print(f"Loading model from {model_dir} (local files only)...")
    # transformers will auto-detect safetensors if present in the folder
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.eval()

    sample_text = "This is a sample input for ONNX export."
    encoded = tokenizer(
        sample_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    # Some models accept token_type_ids; include when present
    inputs = (input_ids, attention_mask)

    # Create a wrapper module to expose a clean forward signature
    class ModelWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            # return logits tensor
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            return outputs.logits

    wrapper = ModelWrapper(model)

    input_names = ["input_ids", "attention_mask"]
    output_names = ["logits"]

    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }

    print(f"Exporting to ONNX at {output_path} (opset {opset})...")
    torch.onnx.export(
        wrapper,
        inputs,
        str(output_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )

    # Save tokenizer config and label mapping (if available) next to the ONNX model
    try:
        config = model.config
        config_path = output_path.with_suffix(".config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config.to_dict(), f, indent=2)
        print(f"Wrote model config to {config_path}")
    except Exception:
        pass

    print("ONNX export completed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True, help="Path to the local HF model directory")
    parser.add_argument("--output_path", required=True, help="Where to write the ONNX model")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    export_to_onnx(args.model_dir, args.output_path, args.max_length, args.opset)


if __name__ == "__main__":
    main()
