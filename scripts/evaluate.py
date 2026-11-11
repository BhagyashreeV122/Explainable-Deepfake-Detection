"""Multi-engine evaluation with headline AUC + balanced accuracy, per-method FF++ results,
frame and video level, majority-class detection, and cross-dataset protocol.

Outputs:
  outputs/evaluation_results.csv
  outputs/evaluation_results.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import FaceDataset
from src.data.transforms import get_val_transforms
from src.evaluation.metrics import compute_metrics, compute_video_level_metrics
from src.models.detector import DeepfakeDetector
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("evaluate")

MAJORITY_FLAG_THRESHOLD = 0.90   # Flag if ≥90% of predictions are one class


# ---------------------------------------------------------------------------
# Prediction extractors
# ---------------------------------------------------------------------------

def extract_pytorch_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[List[int], List[float], List[str], List[str]]:
    """Return (labels, fake_probs, video_ids, methods) from a DataLoader."""
    model.eval()
    all_labels: List[int] = []
    all_probs: List[float] = []
    all_video_ids: List[str] = []
    all_methods: List[str] = []

    with torch.no_grad():
        for images, labels, meta in loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1)[:, 1]
            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_video_ids.extend(meta["video_id"])
            all_methods.extend(meta.get("method", ["unknown"] * len(labels)))

    return all_labels, all_probs, all_video_ids, all_methods


def extract_onnx_predictions(
    session: ort.InferenceSession,
    loader: DataLoader,
) -> Tuple[List[int], List[float], List[str], List[str]]:
    """Return (labels, fake_probs, video_ids, methods) from ONNX session."""
    all_labels: List[int] = []
    all_probs: List[float] = []
    all_video_ids: List[str] = []
    all_methods: List[str] = []

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name   # logits

    for images, labels, meta in loader:
        logits = session.run([output_name], {input_name: images.numpy().astype(np.float32)})[0]
        # stable softmax
        logits -= np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = (exp / exp.sum(axis=1, keepdims=True))[:, 1].tolist()

        all_labels.extend(labels.numpy().tolist())
        all_probs.extend(probs)
        all_video_ids.extend(meta["video_id"])
        all_methods.extend(meta.get("method", ["unknown"] * len(labels)))

    return all_labels, all_probs, all_video_ids, all_methods


def create_ort_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------------
# Majority-class collapse detection
# ---------------------------------------------------------------------------

def check_majority_collapse(labels: List[int], probs: List[float], model_tag: str) -> None:
    preds = [1 if p >= 0.5 else 0 for p in probs]
    n = len(preds)
    if n == 0:
        return
    n1 = sum(preds)
    n0 = n - n1
    for cls_name, cnt in [("FAKE", n1), ("REAL", n0)]:
        pct = cnt / n
        if pct >= MAJORITY_FLAG_THRESHOLD:
            print(
                f"⚠️  MAJORITY-CLASS COLLAPSE DETECTED [{model_tag}]: "
                f"Model predicted {cls_name} for {pct*100:.1f}% of samples. "
                "Metrics are unreliable. The model may be untrained or trivially biased."
            )
            logger.warning(
                f"[{model_tag}] Majority-class collapse: {cls_name}={pct*100:.1f}%"
            )


# ---------------------------------------------------------------------------
# Single variant evaluation
# ---------------------------------------------------------------------------

def evaluate_variant(
    model_name: str,
    engine_format: str,
    protocol_name: str,
    target_dataset: str,
    model_or_session: Any,
    loader: DataLoader,
    device: torch.device,
    method_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate one (model, engine, protocol) combination at frame and video level."""
    if engine_format == "PyTorch FP32":
        labels, probs, video_ids, methods = extract_pytorch_predictions(
            model_or_session, loader, device
        )
    else:
        labels, probs, video_ids, methods = extract_onnx_predictions(model_or_session, loader)

    # Optional per-method filter
    if method_filter is not None:
        filtered = [
            (l, p, v, m) for l, p, v, m in zip(labels, probs, video_ids, methods)
            if m == method_filter
        ]
        if not filtered:
            return {}
        labels, probs, video_ids, _ = zip(*filtered)
        labels, probs, video_ids = list(labels), list(probs), list(video_ids)

    tag = f"{model_name}/{engine_format}/{protocol_name}"
    check_majority_collapse(labels, probs, tag)

    f_met = compute_metrics(labels, probs)
    v_met = compute_video_level_metrics(video_ids, labels, probs, aggregation="median")

    record = {
        "model": model_name,
        "engine_format": engine_format,
        "evaluation_protocol": protocol_name,
        "test_dataset": target_dataset,
        "method_filter": method_filter or "all",
        # Frame-level
        "frame_accuracy": round(float(f_met.get("accuracy", 0.0)), 4),
        "frame_balanced_acc": round(float(f_met.get("balanced_accuracy", 0.0)), 4),
        "frame_auc": round(float(f_met.get("auc", 0.0)), 4),
        "frame_f1": round(float(f_met.get("f1", 0.0)), 4),
        # Video-level
        "video_accuracy": round(float(v_met.get("accuracy", 0.0)), 4),
        "video_balanced_acc": round(float(v_met.get("balanced_accuracy", 0.0)), 4),
        "video_auc": round(float(v_met.get("auc", 0.0)), 4),
        "video_f1": round(float(v_met.get("f1", 0.0)), 4),
        "num_frames": len(labels),
        "num_videos": len(set(video_ids)),
    }
    return record


# ---------------------------------------------------------------------------
# Markdown helper
# ---------------------------------------------------------------------------

def df_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    sep = ["---"] * len(headers)
    rows = [[str(row[c]) for c in headers] for _, row in df.iterrows()]
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(sep) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deepfake detectors across engines and datasets.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    parser.add_argument("--onnx-dir", default="outputs/onnx")
    parser.add_argument("--manifest", default="data/faces/manifest.csv")
    parser.add_argument("--output-csv", default="outputs/evaluation_results.csv")
    parser.add_argument("--output-md", default="outputs/evaluation_results.md")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Evaluation device: {device}")

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path)
    val_tf = get_val_transforms(image_size=cfg["dataset"].get("image_size", 224))
    ckpt_dir = Path(args.checkpoint_dir)
    onnx_dir = Path(args.onnx_dir)
    web_dir = Path("web/public/models")

    # --- Build DataLoaders ---
    ds_ffpp = FaceDataset(manifest_path, split="test", dataset="ffpp", transform=val_tf)
    ds_celeb = FaceDataset(manifest_path, split="test", dataset="celebdf", transform=val_tf)
    loader_ffpp = DataLoader(ds_ffpp, batch_size=args.batch_size, shuffle=False)
    loader_celeb = DataLoader(ds_celeb, batch_size=args.batch_size, shuffle=False)

    logger.info(f"FF++ test frames: {len(ds_ffpp)}, Celeb-DF test frames: {len(ds_celeb)}")

    # --- Identify per-method FF++ loaders ---
    ffpp_methods_in_manifest: List[str] = []
    if "method" in manifest_df.columns:
        ffpp_test = manifest_df[(manifest_df["dataset"] == "ffpp") & (manifest_df["split"] == "test")]
        ffpp_methods_in_manifest = sorted(
            [m for m in ffpp_test["method"].unique() if m != "original"]
        )

    # --- Protocols ---
    protocols = [
        ("FF++ Test (In-Dataset)",          "ffpp",    loader_ffpp,  None),
        ("Celeb-DF Test (In-Dataset)",       "celebdf", loader_celeb, None),
        ("Cross-Dataset (FF++→Celeb-DF)",   "celebdf", loader_celeb, None),
    ]
    # Add per-method FF++ protocols
    for method in ffpp_methods_in_manifest:
        protocols.append((f"FF++ {method}", "ffpp", loader_ffpp, method))

    model_names = ["efficientnet_b0", "vit_tiny_patch16_224"]
    results_list: List[Dict[str, Any]] = []

    for model_name in model_names:
        short = "efficientnet_b0" if "efficientnet" in model_name else "vit_tiny"
        logger.info(f"\n{'=' * 65}\n  EVALUATING: {model_name}\n{'=' * 65}")

        # --- Load PyTorch model ---
        pt_model = DeepfakeDetector(model_name=model_name, pretrained=True, num_classes=2)

        def _try_load_checkpoint(names):
            for name in names:
                p = ckpt_dir / name
                if p.exists():
                    return p
            return None

        # Standard checkpoint
        pt_ckpt = _try_load_checkpoint([
            f"best_{model_name}.pt", f"best_{short}.pt", "best_model.pt"
        ])
        if pt_ckpt:
            logger.info(f"Loading checkpoint: {pt_ckpt}")
            ckpt_data = torch.load(pt_ckpt, map_location=device)
            pt_model.load_state_dict(ckpt_data.get("model_state_dict", ckpt_data))
        else:
            logger.warning(f"No trained checkpoint found for {model_name}; using ImageNet weights only.")
        pt_model.to(device)

        # FF++-only checkpoint for cross-dataset protocol
        ffpp_ckpt_path = _try_load_checkpoint([
            f"best_{model_name}_ffpp.pt", f"best_{short}_ffpp.pt"
        ])
        if ffpp_ckpt_path:
            logger.info(f"FF++-only checkpoint found: {ffpp_ckpt_path}")
            ffpp_model = DeepfakeDetector(model_name=model_name, pretrained=False, num_classes=2)
            ffpp_ckpt_data = torch.load(ffpp_ckpt_path, map_location=device)
            ffpp_model.load_state_dict(ffpp_ckpt_data.get("model_state_dict", ffpp_ckpt_data))
            ffpp_model.to(device)
        else:
            ffpp_model = None
            logger.info(f"No FF++-only checkpoint found; cross-dataset will use standard checkpoint.")

        # --- ONNX FP32 ---
        onnx_fp32_path = None
        for p in [onnx_dir / f"{short}_fp32.onnx", web_dir / f"{short}.onnx",
                  onnx_dir / f"{short}.onnx"]:
            if p.exists():
                onnx_fp32_path = p
                break
        session_fp32 = create_ort_session(onnx_fp32_path) if onnx_fp32_path else None
        if session_fp32:
            logger.info(f"ONNX FP32: {onnx_fp32_path}")

        # --- ONNX INT8 ---
        onnx_int8_path = None
        for p in [onnx_dir / f"{short}_int8.onnx", web_dir / f"{short}_int8.onnx"]:
            if p.exists():
                onnx_int8_path = p
                break
        session_int8 = create_ort_session(onnx_int8_path) if onnx_int8_path else None
        if session_int8:
            logger.info(f"ONNX INT8: {onnx_int8_path}")

        # --- Run all protocols ---
        for proto_name, ds_name, loader, method_filter in protocols:
            if len(loader.dataset) == 0:
                logger.warning(f"Skipping {proto_name}: 0 samples.")
                continue

            # Choose model for cross-dataset: prefer FF++-only checkpoint
            is_cross = "Cross-Dataset" in proto_name
            active_model = ffpp_model if (is_cross and ffpp_model is not None) else pt_model

            logger.info(
                f"  {proto_name} | {len(loader.dataset)} frames "
                f"| method_filter={method_filter or 'all'}"
            )

            rec = evaluate_variant(
                model_name=model_name,
                engine_format="PyTorch FP32",
                protocol_name=proto_name,
                target_dataset=ds_name,
                model_or_session=active_model,
                loader=loader,
                device=device,
                method_filter=method_filter,
            )
            if rec:
                results_list.append(rec)

            # ONNX only for primary protocols (not per-method)
            if method_filter is None:
                for engine, session in [("ONNX FP32", session_fp32), ("ONNX INT8", session_int8)]:
                    if session is None:
                        continue
                    rec = evaluate_variant(
                        model_name=model_name,
                        engine_format=engine,
                        protocol_name=proto_name,
                        target_dataset=ds_name,
                        model_or_session=session,
                        loader=loader,
                        device=device,
                        method_filter=None,
                    )
                    if rec:
                        results_list.append(rec)

    if not results_list:
        logger.error("No results produced. Check manifest and model files.")
        return

    # --- Save ---
    results_df = pd.DataFrame(results_list)
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_csv, index=False)
    logger.info(f"Saved CSV: {out_csv}")

    out_md = Path(args.output_md)
    md_content = (
        "# Evaluation Results\n\n"
        f"- Manifest: `{manifest_path}`\n"
        "- Headline metrics: **AUC** and **Balanced Accuracy** (frame & video level)\n"
        "- Cross-dataset: FF++-only checkpoint → Celeb-DF test\n"
        "- Majority-class collapse warnings printed to stdout if detected\n\n"
        + df_to_markdown(results_df) + "\n"
    )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_content)
    logger.info(f"Saved markdown: {out_md}")

    # --- Console summary (headline metrics only) ---
    headline_cols = [
        "model", "engine_format", "evaluation_protocol", "method_filter",
        "frame_auc", "frame_balanced_acc", "frame_f1",
        "video_auc", "video_balanced_acc",
    ]
    summary_df = results_df[headline_cols] if all(
        c in results_df.columns for c in headline_cols
    ) else results_df

    print("\n" + "=" * 100)
    print("   EVALUATION RESULTS SUMMARY  (headline: AUC + Balanced Accuracy)")
    print("=" * 100)
    print(summary_df.to_string(index=False))
    print("=" * 100 + "\n")


if __name__ == "__main__":
    main()
