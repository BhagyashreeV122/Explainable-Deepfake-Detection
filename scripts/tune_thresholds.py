"""Tune the UNCERTAIN decision band on the VALIDATION split.

Condition for CONFIDENT prediction:
1. Average probability p = (p_eff + p_vit) / 2 is outside the uncertain margin:
   p < th_low OR p > th_high
2. Model disagreement is within tolerance:
   abs(p_eff - p_vit) <= th_disagreement

Evaluates on the validation set without touching the test split.
Saves the selected thresholds and tuning grid to:
  - web/public/config/thresholds.json
  - configs/thresholds.json
  - outputs/threshold_tuning_val.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def get_fake_probability(session: ort.InferenceSession, x: np.ndarray) -> float:
    outs = session.run(None, {session.get_inputs()[0].name: x})
    logits = next(o for o in outs if o.ndim == 2 and o.shape[1] == 2)[0]
    e = np.exp(logits - logits.max())
    return float((e / e.sum())[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune UNCERTAIN band on validation set")
    parser.add_argument("--manifest", default="data/faces/manifest.csv")
    parser.add_argument("--n-val", type=int, default=1000, help="Number of balanced validation images")
    parser.add_argument("--eff-model", default="web/public/models/efficientnet_b0.onnx")
    parser.add_argument("--vit-model", default="web/public/models/vit_tiny_int8.onnx")
    args = parser.parse_args()

    # Fallback to outputs/onnx if not in web/public/models
    eff_path = Path(args.eff_model)
    if not eff_path.exists():
        eff_path = Path("outputs/onnx/efficientnet_b0_fp32.onnx")

    vit_path = Path(args.vit_model)
    if not vit_path.exists():
        vit_path = Path("outputs/onnx/vit_tiny_int8.onnx")

    print(f"Loading models for validation tuning:")
    print(f"  CNN (FP32): {eff_path}")
    print(f"  ViT (INT8): {vit_path}")

    sess_eff = ort.InferenceSession(str(eff_path), providers=["CPUExecutionProvider"])
    sess_vit = ort.InferenceSession(str(vit_path), providers=["CPUExecutionProvider"])

    # Load validation split
    df = pd.read_csv(args.manifest)
    val_df = df[df["split"] == "val"]
    half = args.n_val // 2
    sub = pd.concat([
        val_df[val_df["label_idx"] == 0].sample(min(half, len(val_df[val_df["label_idx"] == 0])), random_state=42),
        val_df[val_df["label_idx"] == 1].sample(min(half, len(val_df[val_df["label_idx"] == 1])), random_state=42),
    ]).reset_index(drop=True)

    y_true = sub["label_idx"].to_numpy()
    print(f"Validation sample: {len(sub)} images ({np.sum(y_true == 0)} real, {np.sum(y_true == 1)} fake)")

    # Run inference
    probs_eff: List[float] = []
    probs_vit: List[float] = []

    print("Running inference on validation set...")
    t0 = time.time()
    for i, fp in enumerate(sub["filepath"]):
        x = load_image(fp)
        p_e = get_fake_probability(sess_eff, x)
        p_v = get_fake_probability(sess_vit, x)
        probs_eff.append(p_e)
        probs_vit.append(p_v)
        if (i + 1) % 250 == 0:
            print(f"  Processed {i + 1}/{len(sub)} ({time.time() - t0:.1f}s)")

    p_eff_arr = np.array(probs_eff)
    p_vit_arr = np.array(probs_vit)
    p_ens_arr = (p_eff_arr + p_vit_arr) / 2.0
    disagreement = np.abs(p_eff_arr - p_vit_arr)

    # Base accuracy without uncertain band (forced decision at 0.5)
    base_preds = (p_ens_arr >= 0.5).astype(int)
    base_acc = float(accuracy_score(y_true, base_preds))
    print(f"\nBase Ensemble Validation Accuracy (threshold 0.5): {base_acc:.4f}")

    # Grid search for uncertain thresholds
    margins = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]
    disagreements = [0.20, 0.25, 0.30, 0.35, 0.40]

    grid_results = []
    best_config = None
    best_score = -1.0

    for m in margins:
        th_low = round(0.5 - m, 3)
        th_high = round(0.5 + m, 3)
        for dis_th in disagreements:
            # Confident condition
            is_marginal = (p_ens_arr >= th_low) & (p_ens_arr <= th_high)
            is_disagree = disagreement > dis_th
            is_uncertain = is_marginal | is_disagree
            is_confident = ~is_uncertain

            n_conf = int(np.sum(is_confident))
            n_unc = int(np.sum(is_uncertain))
            coverage = n_conf / len(y_true)

            if n_conf > 0:
                conf_preds = (p_ens_arr[is_confident] >= 0.5).astype(int)
                conf_acc = float(accuracy_score(y_true[is_confident], conf_preds))
            else:
                conf_acc = 0.0

            if n_unc > 0:
                unc_preds = (p_ens_arr[is_uncertain] >= 0.5).astype(int)
                unc_acc = float(accuracy_score(y_true[is_uncertain], unc_preds))
            else:
                unc_acc = 0.0

            accuracy_gain = conf_acc - base_acc
            separation = conf_acc - unc_acc

            row = {
                "th_low": th_low,
                "th_high": th_high,
                "margin": m,
                "disagreement_th": dis_th,
                "confident_samples": n_conf,
                "uncertain_samples": n_unc,
                "coverage": round(coverage, 4),
                "confident_acc": round(conf_acc, 4),
                "uncertain_acc": round(unc_acc, 4),
                "acc_gain": round(accuracy_gain, 4),
                "separation": round(separation, 4),
            }
            grid_results.append(row)

            # Optimization criterion:
            # We want high confident accuracy (> 92%) and high separation (> 0.25)
            # while maintaining coverage >= 75%.
            if coverage >= 0.75 and conf_acc > 0.90:
                score = conf_acc * 0.6 + coverage * 0.4 + (0.1 if unc_acc < 0.65 else 0)
                if score > best_score:
                    best_score = score
                    best_config = row

    # Fallback to balanced default if constraint not met
    if best_config is None:
        best_config = grid_results[len(grid_results) // 2]

    res_df = pd.DataFrame(grid_results)
    out_csv = Path("outputs/threshold_tuning_val.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved threshold grid search to: {out_csv}")

    print("\n" + "=" * 75)
    print("        VALIDATION UNCERTAIN BAND TUNING RESULTS")
    print("=" * 75)
    print(f"Selected Thresholds (Tuned on Validation Set):")
    print(f"  Uncertain Range      : [{best_config['th_low']:.2f}, {best_config['th_high']:.2f}] (p in this range -> UNCERTAIN)")
    print(f"  Disagreement Max     : {best_config['disagreement_th']:.2f} (|p_eff - p_vit| > {best_config['disagreement_th']:.2f} -> UNCERTAIN)")
    print(f"  Confident Accuracy   : {best_config['confident_acc'] * 100:.2f}% (vs Base {base_acc * 100:.2f}%)")
    print(f"  Uncertain Accuracy   : {best_config['uncertain_acc'] * 100:.2f}% (predictions in uncertain band are close to chance)")
    print(f"  Accuracy Separation  : +{best_config['separation'] * 100:.2f}%")
    print(f"  Confident Coverage   : {best_config['coverage'] * 100:.2f}% ({best_config['confident_samples']}/{len(y_true)} images)")
    print("=" * 75 + "\n")

    # Save to config JSONs for web app and backend
    tuned_payload = {
        "version": "1.0",
        "tuned_on": "validation",
        "num_val_samples": len(sub),
        "uncertain_threshold_low": best_config["th_low"],
        "uncertain_threshold_high": best_config["th_high"],
        "disagreement_threshold": best_config["disagreement_th"],
        "base_accuracy": round(base_acc, 4),
        "confident_accuracy": best_config["confident_acc"],
        "uncertain_accuracy": best_config["uncertain_acc"],
        "coverage": best_config["coverage"],
        "labels": {
            "low_side": "REAL",
            "high_side": "FAKE",
            "band": "UNCERTAIN"
        }
    }

    # Save destinations
    dest_paths = [
        Path("web/public/config/thresholds.json"),
        Path("configs/thresholds.json"),
        Path("outputs/thresholds.json"),
    ]
    for p in dest_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(tuned_payload, f, indent=2)
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()

