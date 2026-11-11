"""Training script for Deepfake Detectors (EfficientNet-B0 and ViT-Tiny).

New flags:
  --datasets {all,ffpp,celebdf}  Filter manifest; 'ffpp' produces an FF++-only checkpoint
                                  named best_{model}_ffpp.pt for cross-dataset evaluation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
import sys
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import FaceDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.detector import DeepfakeDetector
from src.training.trainer import Trainer
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.utils.visualize import plot_confusion_matrix

logger = get_logger("train")


# ---------------------------------------------------------------------------
# Single-model training helper
# ---------------------------------------------------------------------------

def train_single_model(
    model_name: str,
    cfg: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    checkpoint_name: Optional[str] = None,
    train_labels: Optional[List[int]] = None,
) -> dict:
    """Train one architecture, evaluate on test, save metrics and confusion matrix."""
    logger.info(f"\n{'=' * 60}\n   TRAINING: {model_name}\n{'=' * 60}")

    num_classes = cfg["model"].get("num_classes", 2)
    dropout = cfg["model"].get("dropout", 0.2)
    pretrained = cfg["model"].get("pretrained", True)

    model = DeepfakeDetector(
        model_name=model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        dropout=dropout,
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        device=device,
        model_name=model_name,
        checkpoint_name=checkpoint_name,
        train_labels=train_labels,
    )

    train_results = trainer.fit()
    logger.info(f"Training complete. Best Val AUC: {train_results['best_val_auc']:.4f}")

    # Reload best checkpoint for test evaluation
    ckpt = torch.load(train_results["best_checkpoint"], map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_metrics = trainer.evaluate(test_loader, desc=f"Test ({model_name})")

    # Save metrics
    log_dir = Path(cfg["outputs"]["log_dir"])
    metrics_path = log_dir / f"test_metrics_{checkpoint_name or model_name}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    logger.info(f"Test metrics saved: {metrics_path}")

    # Confusion matrix plot
    import numpy as np
    cm = np.array(test_metrics["confusion_matrix"])
    cm_path = log_dir / f"confusion_matrix_{checkpoint_name or model_name}.png"
    plot_confusion_matrix(
        cm, class_names=["Real", "Fake"],
        save_path=str(cm_path),
        title=f"Test ({model_name})",
    )

    print("\n" + "=" * 55)
    print(f"   FINAL TEST METRICS: {model_name}")
    print("=" * 55)
    print(f"Accuracy         : {test_metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy : {test_metrics.get('balanced_accuracy', float('nan')):.4f}")
    print(f"AUC              : {test_metrics['auc']:.4f}")
    print(f"F1-Score         : {test_metrics['f1']:.4f}")
    print(f"Precision        : {test_metrics['precision']:.4f}")
    print(f"Recall           : {test_metrics['recall']:.4f}")
    print(f"Loss             : {test_metrics['loss']:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    print("=" * 55 + "\n")

    return {
        "model_name": model_name,
        "checkpoint_name": checkpoint_name or model_name,
        "best_checkpoint": train_results["best_checkpoint"],
        "test_metrics": test_metrics,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 and ViT-Tiny deepfake detectors.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--model", default="efficientnet_b0",
        choices=["efficientnet_b0", "vit_tiny_patch16_224", "all"],
    )
    parser.add_argument(
        "--datasets", default="all", choices=["all", "ffpp", "celebdf"],
        help=(
            "Filter manifest to a specific dataset. "
            "Use 'ffpp' to train an FF++-only checkpoint for cross-dataset evaluation."
        ),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr-cnn", type=float, default=None, help="Learning rate for CNN models.")
    parser.add_argument("--lr-vit", type=float, default=None, help="Learning rate for ViT models.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr_cnn is not None:
        cfg["training"]["lr_cnn"] = args.lr_cnn
    if args.lr_vit is not None:
        cfg["training"]["lr_vit"] = args.lr_vit

    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # --- Dataset filter ---
    dataset_filter: Optional[str] = None if args.datasets == "all" else args.datasets
    is_ffpp_only = args.datasets == "ffpp"
    logger.info(f"Dataset filter: {dataset_filter or 'all'} | ffpp_only={is_ffpp_only}")

    # --- Manifest ---
    manifest_path = Path(cfg["dataset"]["manifest_path"])
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run scripts/prepare_data.py first."
        )

    img_size = cfg["dataset"].get("image_size", 224)
    train_tf = get_train_transforms(image_size=img_size, robustness_config=cfg.get("robustness", {}))
    val_tf = get_val_transforms(image_size=img_size)

    train_ds = FaceDataset(manifest_path, split="train", dataset=dataset_filter, transform=train_tf)
    val_ds = FaceDataset(manifest_path, split="val",   dataset=dataset_filter, transform=val_tf)
    test_ds = FaceDataset(manifest_path, split="test", dataset=dataset_filter, transform=val_tf)

    logger.info(f"Sizes -> Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    if len(train_ds) == 0:
        raise RuntimeError("Training set is empty. Check manifest and --datasets flag.")

    batch_size = cfg["training"].get("batch_size", 32)
    num_workers = cfg["training"].get("num_workers", 0)

    # Collect labels for class-balanced sampler
    train_labels = [int(train_ds.df.iloc[i]["label_idx"]) for i in range(len(train_ds))]

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )

    models_to_train: List[str] = (
        ["efficientnet_b0", "vit_tiny_patch16_224"] if args.model == "all" else [args.model]
    )

    # Build checkpoint name suffix for FF++-only runs
    suffix = "_ffpp" if is_ffpp_only else ""

    all_results = {}
    for mname in models_to_train:
        set_seed(seed)
        ckpt_name = f"best_{mname}{suffix}"
        res = train_single_model(
            model_name=mname,
            cfg=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            checkpoint_name=ckpt_name,
            train_labels=train_labels,
        )
        all_results[mname] = res

    # --- Summary table ---
    if len(all_results) > 1:
        print("\n" + "=" * 70)
        print("   MULTI-MODEL TRAINING SUMMARY")
        print("=" * 70)
        print(f"{'Model':<28} | {'Acc':<8} | {'BalAcc':<8} | {'AUC':<8} | {'F1'}")
        print("-" * 70)
        for mname, data in all_results.items():
            m = data["test_metrics"]
            print(
                f"{mname:<28} | {m['accuracy']:<8.4f} | "
                f"{m.get('balanced_accuracy', float('nan')):<8.4f} | "
                f"{m['auc']:<8.4f} | {m['f1']:.4f}"
            )
        print("=" * 70 + "\n")

    # --- Write metadata.json ---
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
    except Exception:
        git_hash = "local-run"

    val_aucs = {mname: round(float(d["test_metrics"].get("auc", 0.0)), 4)
                for mname, d in all_results.items()}

    metadata = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "datasets": ["ffpp"] if is_ffpp_only else (
            ["celebdf"] if args.datasets == "celebdf" else ["FaceForensics++", "Celeb-DF v2"]
        ),
        "ffpp_only": is_ffpp_only,
        "splits": cfg["dataset"].get("split_ratios", {}),
        "seed": seed,
        "epochs": cfg["training"].get("epochs", 10),
        "val_auc": val_aucs,
        "git_hash": git_hash,
        "model_architectures": {
            "cnn": "efficientnet_b0",
            "vit": "vit_tiny_patch16_224",
        },
    }

    ckpt_dir = Path(cfg.get("outputs", {}).get("checkpoint_dir", "outputs/checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ckpt_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Metadata saved: {meta_path}")


if __name__ == "__main__":
    main()
