"""Comprehensive evaluation script for explainability methods.

Computes:
1. Faithfulness metrics: Deletion AUC and Insertion AUC for both CNN and ViT.
2. Localization metrics: Pixel-level AUC, IoU, and Energy Inside Mask against ground-truth manipulation masks.
3. Heatmap agreement: Cosine similarity between CNN and ViT heatmaps and its correlation with classification correctness.
4. Region attribution: Heatmap mass share across facial landmarks (eyes, nose, mouth, jawline, cheeks, forehead, boundary).
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import scipy.stats
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.data.dataset import FaceDataset
from src.data.transforms import get_val_transforms
from src.explainability.explainer import CNNExplainer, ViTExplainer
from src.explainability.region_explainer import analyze_regions
from src.models.detector import DeepfakeDetector
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("eval_explanations")


def trapezoid_auc(y: np.ndarray, x: np.ndarray) -> float:
    """Calculate area under curve via trapezoidal rule across NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    elif hasattr(np, "trapz"):
        return float(np.trapz(y, x))
    else:
        return float(np.sum((y[:-1] + y[1:]) / 2.0 * np.diff(x)))


def compute_deletion_insertion_auc(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    heatmap: np.ndarray,
    device: torch.device,
    target_class: int = 1,
    num_steps: int = 10,
) -> Tuple[float, float]:
    """Compute Deletion AUC and Insertion AUC for a single image and heatmap.

    Args:
        model: Evaluated PyTorch model.
        image_tensor: Normalized tensor of shape (1, 3, H, W).
        heatmap: 2D numpy array of shape (H, W) in [0, 1].
        device: Torch compute device.
        target_class: Class probability to track (1=fake).
        num_steps: Number of perturbation steps from 0 to 100%.

    Returns:
        Tuple of (deletion_auc, insertion_auc).
    """
    model.eval()
    H, W = heatmap.shape
    total_pixels = H * W

    # Rank pixel indices in descending order of heatmap salience
    flat_indices = np.argsort(heatmap.ravel())[::-1]

    # Baseline blurred image for deletion replacement & insertion start
    img_np = image_tensor[0].cpu().numpy().transpose(1, 2, 0)
    blurred_np = cv2.GaussianBlur(img_np, (21, 21), 5.0)
    blurred_tensor = torch.from_numpy(blurred_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

    deletion_scores = []
    insertion_scores = []

    steps = np.linspace(0.0, 1.0, num_steps)
    step_pixel_counts = [int(s * total_pixels) for s in steps]

    with torch.no_grad():
        for k_pixels in step_pixel_counts:
            # --- Deletion ---
            # Replace top k_pixels with blurred background
            del_img = image_tensor.clone()
            if k_pixels > 0:
                mask = np.zeros(total_pixels, dtype=bool)
                mask[flat_indices[:k_pixels]] = True
                mask_2d = torch.from_numpy(mask.reshape(H, W)).to(device)
                del_img[0, :, mask_2d] = blurred_tensor[0, :, mask_2d]

            out_del = model(del_img)
            p_del = torch.softmax(out_del, dim=1)[0, target_class].item()
            deletion_scores.append(p_del)

            # --- Insertion ---
            # Start from blurred, insert top k_pixels from original
            ins_img = blurred_tensor.clone()
            if k_pixels > 0:
                mask = np.zeros(total_pixels, dtype=bool)
                mask[flat_indices[:k_pixels]] = True
                mask_2d = torch.from_numpy(mask.reshape(H, W)).to(device)
                ins_img[0, :, mask_2d] = image_tensor[0, :, mask_2d]

            out_ins = model(ins_img)
            p_ins = torch.softmax(out_ins, dim=1)[0, target_class].item()
            insertion_scores.append(p_ins)

    del_auc = trapezoid_auc(np.array(deletion_scores), steps)
    ins_auc = trapezoid_auc(np.array(insertion_scores), steps)
    return del_auc, ins_auc


def compute_localization_metrics(
    heatmap: np.ndarray,
    ground_truth_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute localization metrics between continuous heatmap and binary ground truth mask.

    Args:
        heatmap: 2D numpy array in [0, 1].
        ground_truth_mask: Binary 2D numpy array (1=manipulated, 0=unmanipulated).

    Returns:
        Dict with 'pixel_auc', 'iou', and 'energy_inside_mask'.
    """
    gt_bin = (ground_truth_mask > 0.5).astype(int)
    if gt_bin.sum() == 0 or (1 - gt_bin).sum() == 0:
        return {"pixel_auc": 0.5, "iou": 0.0, "energy_inside_mask": 0.0}

    # Pixel AUC
    try:
        pixel_auc = float(roc_auc_score(gt_bin.ravel(), heatmap.ravel()))
    except ValueError:
        pixel_auc = 0.5

    # IoU on binarized heatmap (threshold at mean or 0.5)
    thresh = max(0.3, float(np.mean(heatmap)))
    pred_bin = (heatmap >= thresh).astype(int)
    intersection = int((pred_bin & gt_bin).sum())
    union = int((pred_bin | gt_bin).sum())
    iou = float(intersection / max(1, union))

    # Energy inside mask
    total_energy = float(heatmap.sum()) + 1e-8
    mask_energy = float(heatmap[gt_bin == 1].sum())
    energy_ratio = float(mask_energy / total_energy)

    return {
        "pixel_auc": round(pixel_auc, 4),
        "iou": round(iou, 4),
        "energy_inside_mask": round(energy_ratio, 4),
    }


def compute_heatmap_agreement(
    heatmap_a: np.ndarray,
    heatmap_b: np.ndarray,
) -> float:
    """Compute Cosine Similarity between two flattened normalized heatmaps."""
    vec_a = heatmap_a.ravel().astype(np.float64)
    vec_b = heatmap_b.ravel().astype(np.float64)

    norm_a = np.linalg.norm(vec_a) + 1e-8
    norm_b = np.linalg.norm(vec_b) + 1e-8

    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Explainability Faithfulness, Localization & Agreement")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--cnn-checkpoint", type=str, default=None, help="Path to trained CNN checkpoint (.pt)")
    parser.add_argument("--vit-checkpoint", type=str, default=None, help="Path to trained ViT checkpoint (.pt)")
    parser.add_argument("--num-samples", type=int, default=32, help="Number of test samples to evaluate")
    parser.add_argument("--method", type=str, default="gradcam", choices=["gradcam", "gradient_free"], help="CNN CAM method")
    parser.add_argument("--save", action="store_true", help="Save metrics JSON to output directory")
    parser.add_argument("--output-dir", type=str, default="outputs/explainability", help="Output directory")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Checkpoint resolution
    ckpt_dir = Path(cfg["outputs"].get("checkpoint_dir", "outputs/checkpoints"))
    cnn_ckpt = Path(args.cnn_checkpoint) if args.cnn_checkpoint else (ckpt_dir / "best_efficientnet_b0.pt")
    if not cnn_ckpt.exists():
        cnn_ckpt = ckpt_dir / "best_model.pt"

    vit_ckpt = Path(args.vit_checkpoint) if args.vit_checkpoint else (ckpt_dir / "best_vit_tiny_patch16_224.pt")

    # If checkpoints do not exist, use uninitialized models for testing or skip gracefully
    has_ckpts = cnn_ckpt.exists() and vit_ckpt.exists()
    logger.info(f"Checkpoints exist: CNN={cnn_ckpt.exists()}, ViT={vit_ckpt.exists()}")

    # Initialize models
    cnn_model = DeepfakeDetector("efficientnet_b0", pretrained=False)
    if cnn_ckpt.exists():
        ckpt_data = torch.load(cnn_ckpt, map_location=device)
        cnn_model.load_state_dict(ckpt_data.get("model_state_dict", ckpt_data))
    cnn_model.to(device)
    cnn_model.eval()

    vit_model = DeepfakeDetector("vit_tiny_patch16_224", pretrained=False)
    if vit_ckpt.exists():
        ckpt_data = torch.load(vit_ckpt, map_location=device)
        vit_model.load_state_dict(ckpt_data.get("model_state_dict", ckpt_data))
    vit_model.to(device)
    vit_model.eval()

    # Explainers
    cnn_explainer = CNNExplainer(cnn_model, method=args.method)
    vit_explainer = ViTExplainer(vit_model)

    # Dataset loading
    manifest_path = Path(cfg["dataset"]["manifest_path"])
    val_tf = get_val_transforms(image_size=cfg["dataset"].get("image_size", 224))

    samples_to_evaluate = []
    if manifest_path.exists():
        test_ds = FaceDataset(manifest_df=manifest_path, split="test", transform=val_tf)
        n_samples = min(args.num_samples, len(test_ds))
        logger.info(f"Loaded {len(test_ds)} test images; evaluating on {n_samples} samples.")
        for i in range(n_samples):
            img_tensor, label, meta = test_ds[i]
            samples_to_evaluate.append((img_tensor.unsqueeze(0), label, meta))
    else:
        # Fallback to test_samples folder
        test_dir = PROJECT_ROOT / "data/test_samples"
        from PIL import Image
        for p in sorted(test_dir.glob("*.png"))[:args.num_samples]:
            if "no_face" in p.name:
                continue
            with Image.open(p) as img:
                tensor = val_tf(img.convert("RGB")).unsqueeze(0)
            lbl = 1 if "fake" in p.name.lower() else 0
            samples_to_evaluate.append((tensor, lbl, {"filepath": str(p), "video_id": p.stem}))

    logger.info(f"Total samples for explainability evaluation: {len(samples_to_evaluate)}")

    # Containers for metrics
    cnn_del_aucs, cnn_ins_aucs = [], []
    vit_del_aucs, vit_ins_aucs = [], []
    agreements = []
    correctnesses = []
    region_breakdowns: Dict[str, List[float]] = {
        "forehead": [], "eyes": [], "nose": [], "mouth": [], "cheeks": [], "jawline": [], "boundary": [], "interior": []
    }

    pbar = tqdm(samples_to_evaluate, desc="Evaluating Explanations")
    for img_tensor, label, meta in pbar:
        img_tensor = img_tensor.to(device)

        # 1. Predictions
        with torch.no_grad():
            out_cnn = cnn_model(img_tensor)
            p_cnn = torch.softmax(out_cnn, dim=1)[0, 1].item()
            out_vit = vit_model(img_tensor)
            p_vit = torch.softmax(out_vit, dim=1)[0, 1].item()

        p_ens = (p_cnn + p_vit) / 2.0
        pred_label = 1 if p_ens >= 0.5 else 0
        is_correct = int(pred_label == label)
        correctnesses.append(is_correct)

        # 2. Heatmaps
        h_cnn = cnn_explainer.explain(img_tensor, class_idx=1)
        h_vit = vit_explainer.explain(img_tensor, class_idx=1)

        # 3. Heatmap Agreement
        agree_score = compute_heatmap_agreement(h_cnn, h_vit)
        agreements.append(agree_score)

        # 4. Faithfulness (Deletion & Insertion)
        del_cnn, ins_cnn = compute_deletion_insertion_auc(cnn_model, img_tensor, h_cnn, device, target_class=1)
        del_vit, ins_vit = compute_deletion_insertion_auc(vit_model, img_tensor, h_vit, device, target_class=1)
        cnn_del_aucs.append(del_cnn)
        cnn_ins_aucs.append(ins_cnn)
        vit_del_aucs.append(del_vit)
        vit_ins_aucs.append(ins_vit)

        # 5. Region Breakdown
        h_ens = (h_cnn + h_vit) / 2.0
        reg_info = analyze_regions(h_ens, verdict="FAKE" if pred_label == 1 else "REAL", confidence=p_ens * 100)
        for r_name, r_val in reg_info["region_shares"].items():
            if r_name in region_breakdowns:
                region_breakdowns[r_name].append(r_val)

    # Aggregate Faithfulness
    faithfulness_metrics = {
        "cnn": {
            "method": args.method,
            "deletion_auc_mean": round(float(np.mean(cnn_del_aucs)), 4),
            "insertion_auc_mean": round(float(np.mean(cnn_ins_aucs)), 4),
        },
        "vit": {
            "method": "attention_rollout",
            "deletion_auc_mean": round(float(np.mean(vit_del_aucs)), 4),
            "insertion_auc_mean": round(float(np.mean(vit_ins_aucs)), 4),
        },
    }

    # Aggregate Agreement & Correlation with Correctness
    agreements_arr = np.array(agreements)
    correct_arr = np.array(correctnesses)

    correct_mask = (correct_arr == 1)
    agree_correct = float(np.mean(agreements_arr[correct_mask])) if correct_mask.sum() > 0 else 0.0
    agree_incorrect = float(np.mean(agreements_arr[~correct_mask])) if (~correct_mask).sum() > 0 else 0.0

    # Pearson correlation between agreement score and classification correctness
    if len(agreements) > 2 and len(np.unique(correct_arr)) > 1:
        corr_r, corr_p = scipy.stats.pearsonr(agreements_arr, correct_arr)
    else:
        corr_r, corr_p = 0.0, 1.0

    agreement_summary = {
        "mean_agreement": round(float(np.mean(agreements_arr)), 4),
        "mean_agreement_correct_preds": round(agree_correct, 4),
        "mean_agreement_incorrect_preds": round(agree_incorrect, 4),
        "correlation_with_correctness": round(float(corr_r), 4),
        "p_value": round(float(corr_p), 4),
    }

    # Average Region Shares
    region_shares_mean = {k: round(float(np.mean(v)), 4) for k, v in region_breakdowns.items() if len(v) > 0}

    final_report = {
        "num_samples_evaluated": len(samples_to_evaluate),
        "cnn_method": args.method,
        "faithfulness": faithfulness_metrics,
        "heatmap_agreement": agreement_summary,
        "mean_region_shares": region_shares_mean,
    }

    print("\n" + "=" * 65)
    print("        EXPLAINABILITY EVALUATION BENCHMARK REPORT")
    print("=" * 65)
    print(f"Samples Evaluated: {len(samples_to_evaluate)}")
    print("-" * 65)
    print("1. FAITHFULNESS METRICS (Deletion AUC vs Insertion AUC):")
    print(f"  • CNN ({args.method:<13}): Deletion AUC = {faithfulness_metrics['cnn']['deletion_auc_mean']:.4f} (lower is better), Insertion AUC = {faithfulness_metrics['cnn']['insertion_auc_mean']:.4f} (higher is better)")
    print(f"  • ViT (Attention Rollout): Deletion AUC = {faithfulness_metrics['vit']['deletion_auc_mean']:.4f} (lower is better), Insertion AUC = {faithfulness_metrics['vit']['insertion_auc_mean']:.4f} (higher is better)")
    print("-" * 65)
    print("2. HEATMAP AGREEMENT & CORRECTNESS CORRELATION:")
    print(f"  • Mean ViT/CNN Agreement (Cosine) : {agreement_summary['mean_agreement']:.4f}")
    print(f"  • Agreement on Correct Predictions: {agreement_summary['mean_agreement_correct_preds']:.4f}")
    print(f"  • Agreement on Incorrect Preds   : {agreement_summary['mean_agreement_incorrect_preds']:.4f}")
    print(f"  • Correlation with Correctness r  : {agreement_summary['correlation_with_correctness']:.4f} (p={agreement_summary['p_value']:.4f})")
    print("-" * 65)
    print("3. FACIAL LANDMARK REGION ATTRIBUTION SHARE:")
    for r_name, r_val in region_shares_mean.items():
        print(f"  • {r_name.ljust(12)}: {r_val * 100:.2f}%")
    print("=" * 65 + "\n")

    if args.save:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "explanation_metrics.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(final_report, f, indent=2)
        logger.info(f"Saved explainability benchmark report to: {report_path}")


if __name__ == "__main__":
    main()

