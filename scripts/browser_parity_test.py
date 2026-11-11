"""
scripts/browser_parity_test.py
--------------------------------
Runs the Python ONNX pipeline on 20 test images (10 real, 10 fake)
and outputs probabilities side-by-side so the Node.js parity script
can compare them.

The 20 images are pre-aligned 224x224 crops (same as training).
The browser pipeline ALSO receives 224x224 input after MediaPipe alignment,
so this is a fair comparison.

Outputs:
  outputs/parity_python_probs.csv   – columns: filepath, label, p_eff, p_vit, p_ens
"""

from __future__ import annotations
import csv
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EFF_PATH = ROOT / "web/public/models/efficientnet_b0.onnx"
VIT_PATH = ROOT / "web/public/models/vit_tiny_int8.onnx"


def preprocess(path: str) -> np.ndarray:
    """Load a 224x224 JPEG crop and return (1,3,224,224) float32 tensor."""
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]  # CHW → BCHW


def softmax_binary(logits: np.ndarray) -> float:
    """Return p(fake) from [real_logit, fake_logit]."""
    e = np.exp(logits - logits.max())
    return float((e / e.sum())[1])


def main() -> None:
    print("Loading ONNX models…")
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 2
    opts.intra_op_num_threads = 2
    sess_eff = ort.InferenceSession(str(EFF_PATH), opts, providers=["CPUExecutionProvider"])
    sess_vit = ort.InferenceSession(str(VIT_PATH), opts, providers=["CPUExecutionProvider"])
    print(f"  EfficientNet FP32 : {EFF_PATH.name}")
    print(f"  ViT-Tiny INT8     : {VIT_PATH.name}")

    # Sample 20 images
    df = pd.read_csv(ROOT / "data/faces/manifest.csv")
    test = df[df["split"] == "test"]
    real_df = test[test["label_idx"] == 0].sample(10, random_state=42)
    fake_df = test[test["label_idx"] == 1].sample(10, random_state=42)
    sample = pd.concat([real_df, fake_df]).reset_index(drop=True)

    print(f"\nRunning inference on {len(sample)} images…\n")
    rows = []
    for _, row in sample.iterrows():
        fp = row["filepath"]
        label = "real" if row["label_idx"] == 0 else "fake"
        x = preprocess(str(ROOT / fp))

        out_eff = sess_eff.run(None, {sess_eff.get_inputs()[0].name: x})
        logits_eff = next(o for o in out_eff if o.ndim == 2 and o.shape[1] == 2)[0]
        p_eff = softmax_binary(logits_eff)

        out_vit = sess_vit.run(None, {sess_vit.get_inputs()[0].name: x})
        logits_vit = next(o for o in out_vit if o.ndim == 2 and o.shape[1] == 2)[0]
        p_vit = softmax_binary(logits_vit)

        p_ens = (p_eff + p_vit) / 2.0
        verdict = "FAKE" if p_ens >= 0.5 else "REAL"
        correct = (verdict == "FAKE") == (label == "fake")

        rows.append({
            "filepath": fp,
            "label": label,
            "p_eff": round(p_eff, 6),
            "p_vit": round(p_vit, 6),
            "p_ens": round(p_ens, 6),
            "verdict": verdict,
            "correct": correct,
        })
        status = "✓" if correct else "✗"
        print(f"  {status} {label.upper():4s}  eff={p_eff:.4f}  vit={p_vit:.4f}  ens={p_ens:.4f}  → {verdict}  {Path(fp).name}")

    out_path = ROOT / "outputs/parity_python_probs.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    n_correct = sum(r["correct"] for r in rows)
    print(f"\nAccuracy on 20 parity images: {n_correct}/20 = {n_correct/20*100:.1f}%")
    print(f"\nSaved to: {out_path}")
    print("\n--- Parity CSV (copy these for Node comparison) ---")
    for r in rows:
        print(f"{r['filepath']},{r['label']},{r['p_eff']},{r['p_vit']},{r['p_ens']}")


if __name__ == "__main__":
    main()

