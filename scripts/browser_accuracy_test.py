"""
scripts/browser_accuracy_test.py
-----------------------------------
Evaluates the browser ensemble pipeline (EfficientNet FP32 + ViT INT8, p>=0.5 → FAKE)
on 100 balanced test-split crops using Python ONNX (identical preprocessing).

Outputs:
  outputs/browser_accuracy_100.csv
  prints summary table
"""

from __future__ import annotations
import csv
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
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def softmax_p1(logits: np.ndarray) -> float:
    e = np.exp(logits - logits.max())
    return float((e / e.sum())[1])


def main() -> None:
    print("Loading ONNX models…")
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 4
    opts.intra_op_num_threads = 4
    sess_eff = ort.InferenceSession(str(EFF_PATH), opts, providers=["CPUExecutionProvider"])
    sess_vit = ort.InferenceSession(str(VIT_PATH), opts, providers=["CPUExecutionProvider"])

    df = pd.read_csv(ROOT / "data/faces/manifest.csv")
    test = df[df["split"] == "test"]
    real_df = test[test["label_idx"] == 0].sample(50, random_state=1)
    fake_df = test[test["label_idx"] == 1].sample(50, random_state=1)
    sample = pd.concat([real_df, fake_df]).reset_index(drop=True)
    print(f"Evaluating on {len(sample)} test crops (50 real + 50 fake)…\n")

    rows = []
    for i, (_, row) in enumerate(sample.iterrows()):
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(sample)} done…")
        fp = row["filepath"]
        label = int(row["label_idx"])
        x = preprocess(str(ROOT / fp))

        out_eff = sess_eff.run(None, {sess_eff.get_inputs()[0].name: x})
        logits_eff = next(o for o in out_eff if o.ndim == 2 and o.shape[1] == 2)[0]
        p_eff = softmax_p1(logits_eff)

        out_vit = sess_vit.run(None, {sess_vit.get_inputs()[0].name: x})
        logits_vit = next(o for o in out_vit if o.ndim == 2 and o.shape[1] == 2)[0]
        p_vit = softmax_p1(logits_vit)

        p_ens = (p_eff + p_vit) / 2.0
        pred = 1 if p_ens >= 0.5 else 0
        rows.append({
            "filepath": fp, "label": label,
            "p_eff": round(p_eff, 6), "p_vit": round(p_vit, 6), "p_ens": round(p_ens, 6),
            "pred": pred, "correct": int(pred == label),
        })

    # Summary
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    real_rows = [r for r in rows if r["label"] == 0]
    fake_rows = [r for r in rows if r["label"] == 1]
    real_correct = sum(r["correct"] for r in real_rows)
    fake_correct = sum(r["correct"] for r in fake_rows)
    fp_err = sum(1 for r in real_rows if r["pred"] == 1)   # real predicted fake
    fn_err = sum(1 for r in fake_rows if r["pred"] == 0)   # fake predicted real

    print("\n" + "=" * 60)
    print("BROWSER PIPELINE ACCURACY — 100 BALANCED TEST CROPS")
    print("=" * 60)
    print(f"  Overall accuracy    : {correct}/{n} = {correct/n*100:.1f}%")
    print(f"  Real accuracy       : {real_correct}/50 = {real_correct/50*100:.1f}%")
    print(f"  Fake accuracy       : {fake_correct}/50 = {fake_correct/50*100:.1f}%")
    print(f"  False positives     : {fp_err}/50  (real images called fake)")
    print(f"  False negatives     : {fn_err}/50  (fake images called real)")
    print(f"  Decision threshold  : 0.50 (p_ens >= 0.5 → FAKE)")
    print("=" * 60)

    out_path = ROOT / "outputs/browser_accuracy_100.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

