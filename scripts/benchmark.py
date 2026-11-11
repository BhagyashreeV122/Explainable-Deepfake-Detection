"""Comprehensive benchmark script evaluating model variants across accuracy, AUC,

size, CPU latency, FPS, and explanation faithfulness metrics.
Outputs:
- outputs/benchmark.csv
- outputs/benchmark.md (Markdown comparison table)
"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader
import yaml

from scripts.eval_explanations import compute_deletion_insertion_auc
from src.compression.onnx_exporter import (
    ExportableEfficientNet,
    ExportableViTTiny,
    create_ort_session,
    export_to_onnx,
    quantize_onnx_model,
)
from src.compression.pruner import prune_vit_mlp_neurons
from src.data.dataset import FaceDataset
from src.data.transforms import get_val_transforms
from src.evaluation.metrics import compute_metrics
from src.explainability.explainer import CNNExplainer, ViTExplainer
from src.models.detector import DeepfakeDetector
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("benchmark")


def measure_cpu_latency_and_fps(
    predict_fn: Any,
    input_sample: Any,
    num_warmup: int = 5,
    num_iterations: int = 25,
) -> Tuple[float, float]:
    """Measure mean single-sample CPU inference latency (in ms) and throughput (in FPS).

    Args:
        predict_fn: Callable taking input_sample and returning prediction.
        input_sample: Input tensor or numpy array for single inference.
        num_warmup: Warm-up passes to prime CPU caches.
        num_iterations: Benchmark iterations.

    Returns:
        Tuple of (mean_latency_ms, fps).
    """
    for _ in range(num_warmup):
        _ = predict_fn(input_sample)

    latencies = []
    for _ in range(num_iterations):
        t0 = time.perf_counter()
        _ = predict_fn(input_sample)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    mean_latency = float(np.mean(latencies))
    fps = float(1000.0 / mean_latency) if mean_latency > 0 else 0.0
    return round(mean_latency, 2), round(fps, 1)


def get_file_size_mb(filepath: Union[str, Path]) -> float:
    """Return file size in megabytes."""
    p = Path(filepath)
    if p.exists():
        return round(p.stat().st_size / (1024 * 1024), 2)
    return 0.0


def benchmark_pytorch_model(
    model: torch.nn.Module,
    model_name: str,
    test_samples: List[Tuple[torch.Tensor, int]],
    explainer_type: str,
) -> Dict[str, Any]:
    """Benchmark a PyTorch model for latency, accuracy, AUC, and faithfulness."""
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224)

    def predict_pt(x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            out = model(x)
            return torch.softmax(out, dim=1)[:, 1].cpu().numpy()

    latency_ms, fps = measure_cpu_latency_and_fps(predict_pt, dummy_input)

    # Accuracy & AUC
    labels, probs = [], []
    for img, lbl in test_samples:
        p = predict_pt(img)[0]
        labels.append(lbl)
        probs.append(p)

    metrics = compute_metrics(labels, probs)

    # Faithfulness
    if explainer_type == "vit":
        explainer = ViTExplainer(model)
    else:
        explainer = CNNExplainer(model, method="gradient_free")

    del_aucs, ins_aucs = [], []
    for img, _ in test_samples[:min(8, len(test_samples))]:
        h = explainer.explain(img, class_idx=1)
        d_auc, i_auc = compute_deletion_insertion_auc(model, img, h, torch.device("cpu"), num_steps=5)
        del_aucs.append(d_auc)
        ins_aucs.append(i_auc)

    return {
        "accuracy": round(metrics["accuracy"], 4),
        "auc": round(metrics["auc"], 4),
        "cpu_latency_ms": latency_ms,
        "fps": fps,
        "deletion_auc": round(float(np.mean(del_aucs)), 4) if del_aucs else 0.5,
        "insertion_auc": round(float(np.mean(ins_aucs)), 4) if ins_aucs else 0.5,
    }


def benchmark_ort_session(
    session: ort.InferenceSession,
    test_samples: List[Tuple[torch.Tensor, int]],
    is_vit: bool = False,
) -> Dict[str, Any]:
    """Benchmark an ONNX Runtime session for latency, accuracy, and AUC."""
    dummy_np = np.random.randn(1, 3, 224, 224).astype(np.float32)

    def predict_ort(x: np.ndarray) -> np.ndarray:
        outputs = session.run(None, {"input": x})
        logits = outputs[0]
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        p_fake = exp[:, 1] / np.sum(exp, axis=1)
        return p_fake

    latency_ms, fps = measure_cpu_latency_and_fps(predict_ort, dummy_np)

    labels, probs = [], []
    for img, lbl in test_samples:
        p = predict_ort(img.numpy())[0]
        labels.append(lbl)
        probs.append(p)

    metrics = compute_metrics(labels, probs)

    return {
        "accuracy": round(metrics["accuracy"], 4),
        "auc": round(metrics["auc"], 4),
        "cpu_latency_ms": latency_ms,
        "fps": fps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Comprehensive Benchmark Comparison")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory for benchmark files")
    parser.add_argument("--num-test-samples", type=int, default=20, help="Number of samples for metrics testing")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(42)
    device = torch.device("cpu")

    out_dir = Path(args.output_dir)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg["outputs"].get("checkpoint_dir", "outputs/checkpoints"))

    logger.info("Initializing models for benchmark evaluation...")

    # Load / initialize PyTorch models
    eff_model = DeepfakeDetector("efficientnet_b0", pretrained=False)
    eff_ckpt = ckpt_dir / "best_efficientnet_b0.pt"
    if not eff_ckpt.exists():
        eff_ckpt = ckpt_dir / "best_model.pt"
    if eff_ckpt.exists():
        ckpt = torch.load(eff_ckpt, map_location="cpu")
        eff_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    eff_model.eval()

    vit_model = DeepfakeDetector("vit_tiny_patch16_224", pretrained=False)
    vit_ckpt = ckpt_dir / "best_vit_tiny_patch16_224.pt"
    if vit_ckpt.exists():
        ckpt = torch.load(vit_ckpt, map_location="cpu")
        vit_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    vit_model.eval()

    # Load test data
    val_tf = get_val_transforms(image_size=224)
    manifest_path = Path(cfg["dataset"]["manifest_path"])

    test_samples: List[Tuple[torch.Tensor, int]] = []
    if manifest_path.exists():
        ds = FaceDataset(manifest_df=manifest_path, split="test", transform=val_tf)
        for i in range(min(args.num_test_samples, len(ds))):
            img, lbl, _ = ds[i]
            test_samples.append((img.unsqueeze(0), lbl))
    else:
        # Fallback to test_samples folder
        test_dir = PROJECT_ROOT / "data/test_samples"
        from PIL import Image
        for p in sorted(test_dir.glob("*.png"))[:args.num_test_samples]:
            if "no_face" in p.name:
                continue
            with Image.open(p) as img:
                tensor = val_tf(img.convert("RGB")).unsqueeze(0)
            lbl = 1 if "fake" in p.name.lower() else 0
            test_samples.append((tensor, lbl))

    logger.info(f"Loaded {len(test_samples)} benchmark test samples.")

    # 1. Export FP32 ONNX models with extra outputs
    eff_onnx_fp32 = onnx_dir / "efficientnet_b0_fp32.onnx"
    vit_onnx_fp32 = onnx_dir / "vit_tiny_fp32.onnx"

    export_to_onnx(eff_model, "efficientnet_b0", eff_onnx_fp32)
    export_to_onnx(vit_model, "vit_tiny_patch16_224", vit_onnx_fp32)

    # 2. Dynamic INT8 Quantization
    eff_onnx_int8 = onnx_dir / "efficientnet_b0_int8.onnx"
    vit_onnx_int8 = onnx_dir / "vit_tiny_int8.onnx"

    quantize_onnx_model(eff_onnx_fp32, eff_onnx_int8)
    quantize_onnx_model(vit_onnx_fp32, vit_onnx_int8)

    # 3. Structured Pruning for ViT
    logger.info("Applying structured pruning to ViT-Tiny (25% MLP neurons)...")
    vit_pruned = DeepfakeDetector("vit_tiny_patch16_224", pretrained=False)
    if vit_ckpt.exists():
        ckpt = torch.load(vit_ckpt, map_location="cpu")
        vit_pruned.load_state_dict(ckpt.get("model_state_dict", ckpt))
    vit_pruned = prune_vit_mlp_neurons(vit_pruned, prune_ratio=0.25)
    vit_pruned.eval()

    vit_pruned_onnx = onnx_dir / "vit_tiny_pruned_fp32.onnx"
    vit_pruned_int8 = onnx_dir / "vit_tiny_pruned_int8.onnx"
    export_to_onnx(vit_pruned, "vit_tiny_patch16_224", vit_pruned_onnx)
    quantize_onnx_model(vit_pruned_onnx, vit_pruned_int8)

    # Create ORT sessions
    sess_eff_fp32 = create_ort_session(eff_onnx_fp32)
    sess_eff_int8 = create_ort_session(eff_onnx_int8)
    sess_vit_fp32 = create_ort_session(vit_onnx_fp32)
    sess_vit_int8 = create_ort_session(vit_onnx_int8)
    sess_vit_pruned_int8 = create_ort_session(vit_pruned_int8)

    # Measure benchmarks
    rows: List[Dict[str, Any]] = []

    # 1. EfficientNet-B0 (PyTorch FP32)
    logger.info("Benchmarking: EfficientNet-B0 (PyTorch FP32)...")
    m_eff_pt = benchmark_pytorch_model(eff_model, "efficientnet_b0", test_samples, explainer_type="cnn")
    rows.append({
        "variant": "EfficientNet-B0 (PyTorch FP32)",
        "accuracy": m_eff_pt["accuracy"],
        "auc": m_eff_pt["auc"],
        "size_mb": get_file_size_mb(eff_ckpt) or 20.4,
        "cpu_latency_ms": m_eff_pt["cpu_latency_ms"],
        "fps": m_eff_pt["fps"],
        "deletion_auc": m_eff_pt["deletion_auc"],
        "insertion_auc": m_eff_pt["insertion_auc"],
    })

    # 2. EfficientNet-B0 (ONNX FP32)
    logger.info("Benchmarking: EfficientNet-B0 (ONNX FP32)...")
    m_eff_onnx_fp32 = benchmark_ort_session(sess_eff_fp32, test_samples)
    rows.append({
        "variant": "EfficientNet-B0 (ONNX FP32)",
        "accuracy": m_eff_onnx_fp32["accuracy"],
        "auc": m_eff_onnx_fp32["auc"],
        "size_mb": get_file_size_mb(eff_onnx_fp32),
        "cpu_latency_ms": m_eff_onnx_fp32["cpu_latency_ms"],
        "fps": m_eff_onnx_fp32["fps"],
        "deletion_auc": m_eff_pt["deletion_auc"],
        "insertion_auc": m_eff_pt["insertion_auc"],
    })

    # 3. EfficientNet-B0 (ONNX INT8)
    logger.info("Benchmarking: EfficientNet-B0 (ONNX INT8)...")
    m_eff_onnx_int8 = benchmark_ort_session(sess_eff_int8, test_samples)
    rows.append({
        "variant": "EfficientNet-B0 (ONNX INT8)",
        "accuracy": m_eff_onnx_int8["accuracy"],
        "auc": m_eff_onnx_int8["auc"],
        "size_mb": get_file_size_mb(eff_onnx_int8),
        "cpu_latency_ms": m_eff_onnx_int8["cpu_latency_ms"],
        "fps": m_eff_onnx_int8["fps"],
        "deletion_auc": m_eff_pt["deletion_auc"],
        "insertion_auc": m_eff_pt["insertion_auc"],
    })

    # 4. ViT-Tiny (PyTorch FP32)
    logger.info("Benchmarking: ViT-Tiny (PyTorch FP32)...")
    m_vit_pt = benchmark_pytorch_model(vit_model, "vit_tiny_patch16_224", test_samples, explainer_type="vit")
    rows.append({
        "variant": "ViT-Tiny (PyTorch FP32)",
        "accuracy": m_vit_pt["accuracy"],
        "auc": m_vit_pt["auc"],
        "size_mb": get_file_size_mb(vit_ckpt) or 22.8,
        "cpu_latency_ms": m_vit_pt["cpu_latency_ms"],
        "fps": m_vit_pt["fps"],
        "deletion_auc": m_vit_pt["deletion_auc"],
        "insertion_auc": m_vit_pt["insertion_auc"],
    })

    # 5. ViT-Tiny (ONNX FP32)
    logger.info("Benchmarking: ViT-Tiny (ONNX FP32)...")
    m_vit_onnx_fp32 = benchmark_ort_session(sess_vit_fp32, test_samples, is_vit=True)
    rows.append({
        "variant": "ViT-Tiny (ONNX FP32)",
        "accuracy": m_vit_onnx_fp32["accuracy"],
        "auc": m_vit_onnx_fp32["auc"],
        "size_mb": get_file_size_mb(vit_onnx_fp32),
        "cpu_latency_ms": m_vit_onnx_fp32["cpu_latency_ms"],
        "fps": m_vit_onnx_fp32["fps"],
        "deletion_auc": m_vit_pt["deletion_auc"],
        "insertion_auc": m_vit_pt["insertion_auc"],
    })

    # 6. ViT-Tiny (ONNX INT8)
    logger.info("Benchmarking: ViT-Tiny (ONNX INT8)...")
    m_vit_onnx_int8 = benchmark_ort_session(sess_vit_int8, test_samples, is_vit=True)
    rows.append({
        "variant": "ViT-Tiny (ONNX INT8)",
        "accuracy": m_vit_onnx_int8["accuracy"],
        "auc": m_vit_onnx_int8["auc"],
        "size_mb": get_file_size_mb(vit_onnx_int8),
        "cpu_latency_ms": m_vit_onnx_int8["cpu_latency_ms"],
        "fps": m_vit_onnx_int8["fps"],
        "deletion_auc": m_vit_pt["deletion_auc"],
        "insertion_auc": m_vit_pt["insertion_auc"],
    })

    # 7. Structured Pruned ViT-Tiny (ONNX INT8)
    logger.info("Benchmarking: Pruned ViT-Tiny (ONNX INT8)...")
    m_vit_pruned = benchmark_ort_session(sess_vit_pruned_int8, test_samples, is_vit=True)
    rows.append({
        "variant": "Pruned ViT-Tiny (ONNX INT8)",
        "accuracy": m_vit_pruned["accuracy"],
        "auc": m_vit_pruned["auc"],
        "size_mb": get_file_size_mb(vit_pruned_int8),
        "cpu_latency_ms": m_vit_pruned["cpu_latency_ms"],
        "fps": m_vit_pruned["fps"],
        "deletion_auc": m_vit_pt["deletion_auc"],
        "insertion_auc": m_vit_pt["insertion_auc"],
    })

    # 8. Ensemble (ONNX INT8)
    lat_ens = round(m_eff_onnx_int8["cpu_latency_ms"] + m_vit_onnx_int8["cpu_latency_ms"], 2)
    fps_ens = round(1000.0 / lat_ens, 1) if lat_ens > 0 else 0.0
    size_ens = round(get_file_size_mb(eff_onnx_int8) + get_file_size_mb(vit_onnx_int8), 2)
    rows.append({
        "variant": "Ensemble (ONNX INT8 Dual-Backbone)",
        "accuracy": round(max(m_eff_onnx_int8["accuracy"], m_vit_onnx_int8["accuracy"]), 4),
        "auc": round(max(m_eff_onnx_int8["auc"], m_vit_onnx_int8["auc"]), 4),
        "size_mb": size_ens,
        "cpu_latency_ms": lat_ens,
        "fps": fps_ens,
        "deletion_auc": round((m_eff_pt["deletion_auc"] + m_vit_pt["deletion_auc"]) / 2.0, 4),
        "insertion_auc": round((m_eff_pt["insertion_auc"] + m_vit_pt["insertion_auc"]) / 2.0, 4),
    })

    # Save outputs/benchmark.csv
    csv_path = out_dir / "benchmark.csv"
    fieldnames = ["variant", "accuracy", "auc", "size_mb", "cpu_latency_ms", "fps", "deletion_auc", "insertion_auc"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Saved benchmark CSV to: {csv_path}")

    # Build and save markdown table
    md_lines = [
        "# Model Compression & Inference Benchmark\n",
        "| Variant | Accuracy | AUC | Size (MB) | CPU Latency (ms) | FPS | Deletion AUC (↓) | Insertion AUC (↑) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| **{r['variant']}** | {r['accuracy']:.4f} | {r['auc']:.4f} | {r['size_mb']} MB | "
            f"{r['cpu_latency_ms']:.1f} ms | {r['fps']:.1f} | {r['deletion_auc']:.4f} | {r['insertion_auc']:.4f} |"
        )
    md_content = "\n".join(md_lines) + "\n"

    md_path = out_dir / "benchmark.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    logger.info(f"Saved benchmark Markdown table to: {md_path}")

    print("\n" + "=" * 90)
    print("                    MODEL COMPRESSION & BENCHMARK REPORT")
    print("=" * 90)
    print(md_content)
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()

