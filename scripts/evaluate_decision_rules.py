"""
scripts/evaluate_decision_rules.py
----------------------------------
1. Runs EfficientNet FP32 and ViT FP32 on the full validation split (7,374 crops)
   using the exact preprocessing of the web app (direct crops, no face re-detection).
2. Compares decision rules on validation:
   - Average probability at thresholds 0.50, 0.45, 0.40, 0.35, 0.30
   - Max probability at thresholds 0.50, 0.60
   Reports accuracy, balanced accuracy, real->fake errors, and fake->real errors.
3. Identifies the rule maximizing balanced accuracy on validation.
4. Applies the chosen rule to the full test split (9,470 crops), reporting:
   - Overall accuracy, AUC, balanced accuracy, confusion matrix
   - Breakdown by dataset (FF++ vs Celeb-DF)
   - Breakdown by FF++ method (Deepfakes, Face2Face, FaceSwap, NeuralTextures)
"""

from __future__ import annotations
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
EFF_PATH = ROOT / "web/public/models/efficientnet_b0.onnx"
VIT_PATH = ROOT / "web/public/models/vit_tiny.onnx"
MANIFEST_PATH = ROOT / "data/faces/manifest.csv"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_and_preprocess_single(path_str: str) -> np.ndarray:
    """Load image from disk and apply identical preprocessing to web app:
    RGB order, bilinear resize to 224x224, ImageNet normalization, NCHW.
    """
    img = Image.open(path_str).convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)
    return (arr - MEAN) / STD


def softmax_binary(logits: np.ndarray) -> np.ndarray:
    """Compute binary softmax over 2-class logits (shape: [N, 2])."""
    shift = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shift)
    return exp[:, 1] / np.sum(exp, axis=1)


def run_split_inference(df_split: pd.DataFrame, split_name: str, batch_size: int = 128) -> pd.DataFrame:
    print(f"\n========================================================")
    print(f"Running Inference on {split_name.upper()} split ({len(df_split)} images)...")
    print(f"========================================================")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    sess_eff = ort.InferenceSession(str(EFF_PATH), opts, providers=["CPUExecutionProvider"])
    sess_vit = ort.InferenceSession(str(VIT_PATH), opts, providers=["CPUExecutionProvider"])

    filepaths = df_split["filepath"].tolist()
    labels = df_split["label_idx"].tolist()
    total = len(filepaths)

    p_eff_all = []
    p_vit_all = []

    t0 = time.time()
    for start_idx in range(0, total, batch_size):
        end_idx = min(start_idx + batch_size, total)
        batch_paths = filepaths[start_idx:end_idx]

        # Multithreaded image loading
        with ThreadPoolExecutor(max_workers=8) as ex:
            batch_tensors = list(ex.map(load_and_preprocess_single, batch_paths))

        batch_arr = np.stack(batch_tensors, axis=0)

        # EfficientNet inference
        out_eff = sess_eff.run(["logits"], {"input": batch_arr})[0]
        p_eff_batch = softmax_binary(out_eff[:, :2])
        p_eff_all.extend(p_eff_batch.tolist())

        # ViT inference
        out_vit = sess_vit.run(["logits"], {"input": batch_arr})[0]
        p_vit_batch = softmax_binary(out_vit[:, :2])
        p_vit_all.extend(p_vit_batch.tolist())

        elapsed = time.time() - t0
        speed = end_idx / max(elapsed, 0.001)
        if end_idx % (batch_size * 2) == 0 or end_idx == total:
            print(f"  Processed {end_idx}/{total} ({end_idx/total*100:.1f}%) | Speed: {speed:.1f} img/s", flush=True)

    df_res = df_split.copy()
    df_res["p_eff"] = p_eff_all
    df_res["p_vit"] = p_vit_all
    df_res["p_avg"] = (df_res["p_eff"] + df_res["p_vit"]) / 2.0
    df_res["p_max"] = np.maximum(df_res["p_eff"], df_res["p_vit"])

    print(f"Completed {split_name} split in {time.time() - t0:.1f}s.")
    return df_res


def evaluate_rule(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))

    total = len(y_true)
    n_real = tn + fp
    n_fake = tp + fn

    acc = (tp + tn) / total
    tpr = tp / n_fake if n_fake > 0 else 0.0 # Sensitivity / Fake recall
    tnr = tn / n_real if n_real > 0 else 0.0 # Specificity / Real recall
    bal_acc = 0.5 * (tpr + tnr)

    return {
        "rule": name,
        "total": total,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "tpr_fake_recall": tpr,
        "tnr_real_recall": tnr,
        "real_to_fake_fp": fp,
        "real_to_fake_pct": (fp / n_real * 100.0) if n_real > 0 else 0.0,
        "fake_to_real_fn": fn,
        "fake_to_real_pct": (fn / n_fake * 100.0) if n_fake > 0 else 0.0,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
    }


def main():
    if not MANIFEST_PATH.exists():
        print(f"Error: {MANIFEST_PATH} not found.")
        sys.exit(1)

    df_manifest = pd.read_csv(MANIFEST_PATH)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 1: Validation Split (7,374 crops)
    # ──────────────────────────────────────────────────────────────────────────
    val_csv_path = ROOT / "outputs/val_predictions.csv"
    val_df = df_manifest[df_manifest["split"] == "val"].reset_index(drop=True)
    assert len(val_df) == 7374, f"Expected 7,374 validation samples, got {len(val_df)}"

    if val_csv_path.exists():
        print(f"Loading existing validation predictions from {val_csv_path}...")
        val_res = pd.read_csv(val_csv_path)
    else:
        val_res = run_split_inference(val_df, "val", batch_size=64)
        val_csv_path.parent.mkdir(parents=True, exist_ok=True)
        val_res.to_csv(val_csv_path, index=False)
        print(f"Saved validation predictions to {val_csv_path}")

    # ──────────────────────────────────────────────────────────────────────────
    # Step 2: Compare Decision Rules on Validation
    # ──────────────────────────────────────────────────────────────────────────
    y_val = val_res["label_idx"].to_numpy(dtype=int)
    p_eff_val = val_res["p_eff"].to_numpy(dtype=float)
    p_vit_val = val_res["p_vit"].to_numpy(dtype=float)
    p_avg_val = (p_eff_val + p_vit_val) / 2.0
    p_max_val = np.maximum(p_eff_val, p_vit_val)

    rule_definitions = [
        ("Average p >= 0.50", p_avg_val >= 0.50, "avg", 0.50),
        ("Average p >= 0.45", p_avg_val >= 0.45, "avg", 0.45),
        ("Average p >= 0.40", p_avg_val >= 0.40, "avg", 0.40),
        ("Average p >= 0.35", p_avg_val >= 0.35, "avg", 0.35),
        ("Average p >= 0.30", p_avg_val >= 0.30, "avg", 0.30),
        ("Max p >= 0.50", p_max_val >= 0.50, "max", 0.50),
        ("Max p >= 0.60", p_max_val >= 0.60, "max", 0.60),
    ]

    val_rule_results = []
    for name, pred_mask, rule_type, thresh in rule_definitions:
        res = evaluate_rule(y_val, pred_mask.astype(int), name)
        res["type"] = rule_type
        res["threshold"] = thresh
        val_rule_results.append(res)

    print("\n" + "=" * 105)
    print("  DECISION RULES COMPARISON ON VALIDATION SPLIT (7,374 crops: 3,687 Real, 3,687 Fake)")
    print("=" * 105)
    print(f"{'Decision Rule':<20} | {'Accuracy':>8} | {'Bal. Acc':>9} | {'Real->Fake (FP)':>16} | {'Fake->Real (FN)':>16} | {'Note':<15}")
    print("-" * 105)

    for r in val_rule_results:
        fp_str = f"{r['real_to_fake_fp']}/3687 ({r['real_to_fake_pct']:.2f}%)"
        fn_str = f"{r['fake_to_real_fn']}/3687 ({r['fake_to_real_pct']:.2f}%)"
        note = "(current)" if r["rule"] == "Average p >= 0.50" else ""
        print(f"{r['rule']:<20} | {r['accuracy']*100:7.2f}% | {r['balanced_accuracy']*100:8.2f}% | {fp_str:>16} | {fn_str:>16} | {note}")

    print("=" * 105)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 3: Choose the rule that maximizes Balanced Accuracy on Validation
    # ──────────────────────────────────────────────────────────────────────────
    best_rule_val = max(val_rule_results, key=lambda x: x["balanced_accuracy"])
    print(f"\nOPTIMAL RULE ON VALIDATION: '{best_rule_val['rule']}'")
    print(f"  Balanced Accuracy: {best_rule_val['balanced_accuracy']*100:.2f}%")
    print(f"  Overall Accuracy : {best_rule_val['accuracy']*100:.2f}%")
    print(f"  Real->Fake (FP)  : {best_rule_val['real_to_fake_fp']}/3687 ({best_rule_val['real_to_fake_pct']:.2f}%)")
    print(f"  Fake->Real (FN)  : {best_rule_val['fake_to_real_fn']}/3687 ({best_rule_val['fake_to_real_pct']:.2f}%)")

    # ──────────────────────────────────────────────────────────────────────────
    # Step 4: Apply Chosen Rule to TEST split (9,470 crops)
    # ──────────────────────────────────────────────────────────────────────────
    test_csv_path = ROOT / "outputs/test_predictions.csv"
    test_df = df_manifest[df_manifest["split"] == "test"].reset_index(drop=True)
    assert len(test_df) == 9470, f"Expected 9,470 test samples, got {len(test_df)}"

    if test_csv_path.exists():
        print(f"\nLoading existing test predictions from {test_csv_path}...")
        test_res = pd.read_csv(test_csv_path)
    else:
        test_res = run_split_inference(test_df, "test", batch_size=64)
        test_csv_path.parent.mkdir(parents=True, exist_ok=True)
        test_res.to_csv(test_csv_path, index=False)
        print(f"Saved test predictions to {test_csv_path}")

    y_test = test_res["label_idx"].to_numpy(dtype=int)
    p_eff_test = test_res["p_eff"].to_numpy(dtype=float)
    p_vit_test = test_res["p_vit"].to_numpy(dtype=float)
    p_avg_test = (p_eff_test + p_vit_test) / 2.0
    p_max_test = np.maximum(p_eff_test, p_vit_test)

    # Apply chosen rule
    if best_rule_val["type"] == "avg":
        chosen_score_test = p_avg_test
        y_pred_chosen = (p_avg_test >= best_rule_val["threshold"]).astype(int)
    else:
        chosen_score_test = p_max_test
        y_pred_chosen = (p_max_test >= best_rule_val["threshold"]).astype(int)

    test_eval = evaluate_rule(y_test, y_pred_chosen, best_rule_val["rule"])
    test_auc = float(roc_auc_score(y_test, chosen_score_test))
    test_eval["auc"] = test_auc

    print("\n" + "=" * 80)
    print(f"  TEST SPLIT EVALUATION USING CHOSEN RULE: '{best_rule_val['rule']}'")
    print("=" * 80)
    print(f"  Total Test Samples   : {test_eval['total']} (4,735 Real, 4,735 Fake)")
    print(f"  Overall Accuracy     : {test_eval['accuracy']*100:.2f}% ({test_eval['tp'] + test_eval['tn']}/{test_eval['total']})")
    print(f"  Balanced Accuracy    : {test_eval['balanced_accuracy']*100:.2f}%")
    print(f"  AUC (ROC)            : {test_eval['auc']:.4f}")
    print("\n  Confusion Matrix:")
    print(f"    True Positives  (Fake -> FAKE): {test_eval['tp']:>5} / 4735 ({test_eval['tp']/4735*100:.2f}%)")
    print(f"    False Negatives (Fake -> REAL): {test_eval['fn']:>5} / 4735 ({test_eval['fn']/4735*100:.2f}%)")
    print(f"    True Negatives  (Real -> REAL): {test_eval['tn']:>5} / 4735 ({test_eval['tn']/4735*100:.2f}%)")
    print(f"    False Positives (Real -> FAKE): {test_eval['fp']:>5} / 4735 ({test_eval['fp']/4735*100:.2f}%)")

    # ── Dataset Breakdown (FF++ vs Celeb-DF) ──
    print("\n" + "-" * 80)
    print("  BREAKDOWN BY DATASET")
    print("-" * 80)
    dataset_breakdowns = {}
    for ds_name in ["ffpp", "celebdf"]:
        mask = (test_res["dataset"] == ds_name).to_numpy()
        sub_y = y_test[mask]
        sub_pred = y_pred_chosen[mask]
        sub_score = chosen_score_test[mask]
        sub_eval = evaluate_rule(sub_y, sub_pred, f"{ds_name.upper()} - {best_rule_val['rule']}")
        sub_auc = float(roc_auc_score(sub_y, sub_score))
        sub_eval["auc"] = sub_auc
        dataset_breakdowns[ds_name] = sub_eval

        print(f"  Dataset: {ds_name.upper():<8} | Total: {sub_eval['total']:>5} | Acc: {sub_eval['accuracy']*100:6.2f}% | Bal Acc: {sub_eval['balanced_accuracy']*100:6.2f}% | AUC: {sub_eval['auc']:.4f}")
        print(f"    Real Accuracy: {sub_eval['tn']}/{sub_eval['tn']+sub_eval['fp']} ({sub_eval['tnr_real_recall']*100:.2f}%) | Fake Recall: {sub_eval['tp']}/{sub_eval['tp']+sub_eval['fn']} ({sub_eval['tpr_fake_recall']*100:.2f}%)")

    # ── FF++ Method Breakdown ──
    print("\n" + "-" * 80)
    print("  BREAKDOWN BY FF++ MANIPULATION METHOD")
    print("-" * 80)
    ffpp_methods = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    method_breakdowns = {}

    # FF++ Real baseline
    ffpp_real_mask = (test_res["dataset"] == "ffpp") & (test_res["label"] == "real")
    n_ffpp_real = int(ffpp_real_mask.sum())
    ffpp_real_correct = int(np.sum(y_pred_chosen[ffpp_real_mask] == 0))
    print(f"  FF++ Real (original)  : {ffpp_real_correct}/{n_ffpp_real} correct ({ffpp_real_correct/n_ffpp_real*100:.2f}% Real Accuracy)")

    for method in ffpp_methods:
        method_mask = (test_res["dataset"] == "ffpp") & (test_res["method"] == method)
        n_method = int(method_mask.sum())
        method_detected = int(np.sum(y_pred_chosen[method_mask] == 1))
        det_rate = (method_detected / n_method * 100.0) if n_method > 0 else 0.0

        # Method-specific AUC against all FF++ real images
        combo_mask = method_mask | ffpp_real_mask
        method_auc = float(roc_auc_score(y_test[combo_mask], chosen_score_test[combo_mask]))

        method_breakdowns[method] = {
            "total_fake": n_method,
            "detected_fake": method_detected,
            "fake_recall": det_rate,
            "auc_vs_real": method_auc,
        }
        print(f"  Method: {method:<14} : {method_detected:>4}/{n_method} detected ({det_rate:6.2f}% Fake Recall) | AUC vs FF++ Real: {method_auc:.4f}")

    print("=" * 80)

    # ──────────────────────────────────────────────────────────────────────────
    # Save Full Results JSON
    # ──────────────────────────────────────────────────────────────────────────
    output_summary = {
        "chosen_rule": best_rule_val["rule"],
        "chosen_type": best_rule_val["type"],
        "chosen_threshold": best_rule_val["threshold"],
        "validation_rules_comparison": val_rule_results,
        "test_results": {
            "overall": test_eval,
            "by_dataset": dataset_breakdowns,
            "by_ffpp_method": method_breakdowns,
            "ffpp_real_accuracy": {
                "correct": ffpp_real_correct,
                "total": n_ffpp_real,
                "pct": ffpp_real_correct / n_ffpp_real * 100.0,
            }
        }
    }

    out_json_path = ROOT / "outputs/decision_rule_evaluation.json"
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(output_summary, f, indent=2)

    print(f"\nSaved evaluation summary to {out_json_path}")


if __name__ == "__main__":
    main()

