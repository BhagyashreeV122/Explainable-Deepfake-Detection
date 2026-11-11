"""
scripts/threshold_report.py
-----------------------------
Reports accuracy, real→fake errors, and fake→real errors at thresholds
0.5, 0.45, 0.4, 0.35 on the VALIDATION split only.
No threshold is changed — this is reporting only.

Outputs a markdown table printed to stdout and saved to
outputs/threshold_report_val.md
"""

from __future__ import annotations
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
N_VAL = 1000   # 500 real + 500 fake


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
    val = df[df["split"] == "val"]
    half = N_VAL // 2
    real_df = val[val["label_idx"] == 0].sample(min(half, len(val[val["label_idx"] == 0])), random_state=42)
    fake_df = val[val["label_idx"] == 1].sample(min(half, len(val[val["label_idx"] == 1])), random_state=42)
    sample = pd.concat([real_df, fake_df]).reset_index(drop=True)
    print(f"Validation sample: {len(sample)} images ({len(real_df)} real, {len(fake_df)} fake)\n")
    print("Running inference (this will take ~2 minutes)…")

    p_ens_arr = []
    labels = []
    for i, (_, row) in enumerate(sample.iterrows()):
        if (i + 1) % 250 == 0:
            print(f"  {i+1}/{len(sample)}…")
        x = preprocess(str(ROOT / row["filepath"]))
        out_eff = sess_eff.run(None, {sess_eff.get_inputs()[0].name: x})
        logits_eff = next(o for o in out_eff if o.ndim == 2 and o.shape[1] == 2)[0]
        out_vit = sess_vit.run(None, {sess_vit.get_inputs()[0].name: x})
        logits_vit = next(o for o in out_vit if o.ndim == 2 and o.shape[1] == 2)[0]
        p_ens = (softmax_p1(logits_eff) + softmax_p1(logits_vit)) / 2.0
        p_ens_arr.append(p_ens)
        labels.append(int(row["label_idx"]))

    p_arr = np.array(p_ens_arr)
    y     = np.array(labels)
    n_real = int((y == 0).sum())
    n_fake = int((y == 1).sum())
    thresholds = [0.50, 0.45, 0.40, 0.35]

    header = "| Threshold | Accuracy | Real→Fake (FP) | Fake→Real (FN) | Note |"
    sep    = "|---|---|---|---|---|"
    rows_md = [header, sep]

    print("\n" + "=" * 72)
    print("  THRESHOLD REPORT — VALIDATION SPLIT (no threshold changed)")
    print("=" * 72)
    print(f"{'Threshold':>10}  {'Accuracy':>10}  {'Real→Fake':>12}  {'Fake→Real':>12}  Note")
    print("-" * 72)

    for th in thresholds:
        pred = (p_arr >= th).astype(int)
        correct = int((pred == y).sum())
        acc = correct / len(y)
        fp = int(((pred == 1) & (y == 0)).sum())   # real called fake
        fn = int(((pred == 0) & (y == 1)).sum())   # fake called real
        note = "(current deployed)" if th == 0.50 else ""
        print(f"  th={th:.2f}    {acc*100:6.2f}%    {fp}/{n_real} = {fp/n_real*100:.1f}%    {fn}/{n_fake} = {fn/n_fake*100:.1f}%    {note}")
        rows_md.append(
            f"| {th:.2f} | {acc*100:.2f}% | {fp}/{n_real} ({fp/n_real*100:.1f}%) | {fn}/{n_fake} ({fn/n_fake*100:.1f}%) | {note} |"
        )

    print("=" * 72)
    print("\nNote: lower threshold → fewer fake→real errors, more real→fake errors.")
    print("No threshold is being changed by this script.")

    md = "\n".join(rows_md)
    out_path = ROOT / "outputs/threshold_report_val.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        f"# Threshold Report — Validation Split\n\n{md}\n\n"
        f"> Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} from {len(sample)} balanced val images.\n"
        f"> No threshold was changed.\n"
    )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

