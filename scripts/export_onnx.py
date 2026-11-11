"""Script to export trained PyTorch checkpoints to ONNX with metadata enforcement.

Refuses to export if metadata.json is missing or invalid.
Copies verified metadata.json alongside the exported ONNX models into web/public/models.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Dict, Optional

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.compression.onnx_exporter import export_to_onnx, quantize_onnx_model
from src.models.detector import DeepfakeDetector
from src.utils.logger import get_logger

logger = get_logger("export_onnx")


REQUIRED_METADATA_KEYS = {"date", "datasets", "epochs", "val_auc"}


def validate_metadata(metadata_path: Path) -> dict:
    """Validate that metadata.json exists and contains all required forensic training keys.

    Raises:
        FileNotFoundError: If metadata.json does not exist.
        ValueError: If metadata.json is invalid or missing required keys.
    """
    if not metadata_path.exists():
        err_msg = (
            f"REFUSING TO EXPORT: Required model metadata not found at: {metadata_path}\n"
            f"Models cannot be deployed without verified training metadata (metadata.json). "
            f"Please run model training notebook/script to produce valid checkpoints and metadata."
        )
        logger.error(err_msg)
        raise FileNotFoundError(err_msg)

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Corrupted metadata.json at {metadata_path}: {e}")

    missing_keys = REQUIRED_METADATA_KEYS - set(data.keys())
    if missing_keys:
        raise ValueError(
            f"Invalid metadata.json at {metadata_path}: missing required keys: {sorted(list(missing_keys))}"
        )

    logger.info(f"Metadata verified: trained on {data.get('datasets')} (val AUC: {data.get('val_auc')})")
    return data


def load_model_from_checkpoint(model_name: str, checkpoint_path: Path) -> DeepfakeDetector:
    """Load detector model from checkpoint file."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = DeepfakeDetector(model_name=model_name, pretrained=False, num_classes=2)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch checkpoints to ONNX with metadata enforcement")
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints", help="Directory containing .pt checkpoints")
    parser.add_argument("--output-dir", type=str, default="web/public/models", help="Destination folder for .onnx and metadata.json")
    parser.add_argument("--metadata-path", type=str, default=None, help="Explicit path to metadata.json")
    parser.add_argument("--opset-version", type=int, default=18, help="ONNX operator set version")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Enforce metadata presence and validity
    meta_path = Path(args.metadata_path) if args.metadata_path else ckpt_dir / "metadata.json"
    metadata = validate_metadata(meta_path)

    # 2. Identify checkpoints
    eff_ckpt = ckpt_dir / "best_efficientnet_b0.pt"
    if not eff_ckpt.exists():
        eff_ckpt = ckpt_dir / "best_model.pt"

    vit_ckpt = ckpt_dir / "best_vit_tiny_patch16_224.pt"
    if not vit_ckpt.exists():
        vit_ckpt = ckpt_dir / "best_vit_tiny.pt"

    # 3. Export EfficientNet-B0
    if eff_ckpt.exists():
        logger.info(f"Loading EfficientNet-B0 checkpoint from {eff_ckpt}...")
        eff_model = load_model_from_checkpoint("efficientnet_b0", eff_ckpt)
        eff_onnx_fp32 = out_dir / "efficientnet_b0.onnx"
        export_to_onnx(eff_model, "efficientnet_b0", eff_onnx_fp32, opset_version=args.opset_version)

        # Dynamic INT8 (optional copy for non-web or testing)
        eff_onnx_int8 = out_dir / "efficientnet_b0_int8.onnx"
        quantize_onnx_model(eff_onnx_fp32, eff_onnx_int8, op_types_to_quantize=["MatMul", "Gemm"])
    else:
        logger.warning(f"EfficientNet-B0 checkpoint not found at {eff_ckpt}. Skipping.")

    # 4. Export ViT-Tiny
    if vit_ckpt.exists():
        logger.info(f"Loading ViT-Tiny checkpoint from {vit_ckpt}...")
        vit_model = load_model_from_checkpoint("vit_tiny_patch16_224", vit_ckpt)
        vit_onnx_fp32 = out_dir / "vit_tiny.onnx"
        export_to_onnx(vit_model, "vit_tiny_patch16_224", vit_onnx_fp32, opset_version=args.opset_version)

        # Dynamic INT8 quantized (MatMul and Gemm only for WASM compatibility)
        vit_onnx_int8 = out_dir / "vit_tiny_int8.onnx"
        quantize_onnx_model(vit_onnx_fp32, vit_onnx_int8, op_types_to_quantize=["MatMul", "Gemm"])
    else:
        logger.warning(f"ViT-Tiny checkpoint not found at {vit_ckpt}. Skipping.")

    # 5. Copy verified metadata.json to web public directory
    dest_meta = out_dir / "metadata.json"
    shutil.copyfile(meta_path, dest_meta)
    logger.info(f"Successfully copied verified metadata.json to {dest_meta}")
    print("\n" + "=" * 55)
    print("      ONNX EXPORT COMPLETE WITH METADATA ENFORCEMENT")
    print("=" * 55)
    print(f"Target directory : {out_dir}")
    print(f"Metadata file    : {dest_meta}")
    print(f"Datasets         : {metadata.get('datasets')}")
    print(f"Val AUC          : {metadata.get('val_auc')}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()

