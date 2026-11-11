"""Ensemble detector combining EfficientNet-B0 and ViT-Tiny with UNCERTAIN verdict gating."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn

from src.evaluation.metrics import compute_ensemble_verdicts
from src.models.detector import DeepfakeDetector
from src.utils.logger import get_logger

logger = get_logger("ensemble")


class EnsembleDetector(nn.Module):
    """Ensemble detector combining CNN (EfficientNet-B0) and ViT (ViT-Tiny).

    Applies probability averaging and outputs UNCERTAIN when either:
    1. Average fake probability falls into the marginal zone [uncertain_low, uncertain_high] (near 0.5)
    2. Absolute difference between CNN and ViT fake probabilities exceeds disagreement_threshold
    """

    def __init__(
        self,
        cnn_model: Optional[nn.Module] = None,
        vit_model: Optional[nn.Module] = None,
        cnn_checkpoint: Optional[Union[str, Path]] = None,
        vit_checkpoint: Optional[Union[str, Path]] = None,
        cnn_name: str = "efficientnet_b0",
        vit_name: str = "vit_tiny_patch16_224",
        uncertain_low: float = 0.40,
        uncertain_high: float = 0.60,
        disagreement_threshold: float = 0.30,
        device: Optional[torch.device] = None,
    ) -> None:
        """Initialize the ensemble detector.

        Args:
            cnn_model: Pre-instantiated CNN model.
            vit_model: Pre-instantiated ViT model.
            cnn_checkpoint: Path to checkpoint for CNN.
            vit_checkpoint: Path to checkpoint for ViT.
            cnn_name: Architecture name for CNN.
            vit_name: Architecture name for ViT.
            uncertain_low: Lower probability margin bound.
            uncertain_high: Upper probability margin bound.
            disagreement_threshold: Model disagreement threshold.
            device: Compute device.
        """
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.uncertain_low = uncertain_low
        self.uncertain_high = uncertain_high
        self.disagreement_threshold = disagreement_threshold

        # Setup CNN
        if cnn_model is not None:
            self.cnn = cnn_model.to(self.device)
        else:
            self.cnn = DeepfakeDetector(model_name=cnn_name, pretrained=False, num_classes=2)
            if cnn_checkpoint and Path(cnn_checkpoint).exists():
                ckpt = torch.load(cnn_checkpoint, map_location=self.device)
                self.cnn.load_state_dict(ckpt.get("model_state_dict", ckpt))
            self.cnn.to(self.device)

        # Setup ViT
        if vit_model is not None:
            self.vit = vit_model.to(self.device)
        else:
            self.vit = DeepfakeDetector(model_name=vit_name, pretrained=False, num_classes=2)
            if vit_checkpoint and Path(vit_checkpoint).exists():
                ckpt = torch.load(vit_checkpoint, map_location=self.device)
                self.vit.load_state_dict(ckpt.get("model_state_dict", ckpt))
            self.vit.to(self.device)

        self.cnn.eval()
        self.vit.eval()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through both backbones returning raw logits.

        Args:
            x: Input image tensor (B, 3, 224, 224).

        Returns:
            Tuple of (cnn_logits, vit_logits).
        """
        cnn_logits = self.cnn(x)
        vit_logits = self.vit(x)
        return cnn_logits, vit_logits

    @torch.no_grad()
    def predict_batch(self, x: torch.Tensor) -> Dict[str, Any]:
        """Compute ensemble predictions with UNCERTAIN gating for a batch of images.

        Args:
            x: Input image tensor of shape (B, 3, 224, 224).

        Returns:
            Dict containing per-model probs, ensemble probs, verdicts, and disagreement.
        """
        x = x.to(self.device)
        cnn_logits, vit_logits = self.forward(x)

        p_cnn = torch.softmax(cnn_logits, dim=1)[:, 1].cpu().numpy()
        p_vit = torch.softmax(vit_logits, dim=1)[:, 1].cpu().numpy()

        results = compute_ensemble_verdicts(
            probs_cnn=p_cnn,
            probs_vit=p_vit,
            uncertain_low=self.uncertain_low,
            uncertain_high=self.uncertain_high,
            disagreement_threshold=self.disagreement_threshold,
        )
        results["probs_cnn"] = p_cnn.tolist()
        results["probs_vit"] = p_vit.tolist()
        return results

    @torch.no_grad()
    def predict_single(self, x: torch.Tensor) -> Dict[str, Any]:
        """Predict for a single image tensor (1, 3, 224, 224) or (3, 224, 224).

        Returns:
            Dict with scalar probabilities and single verdict.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        batch_res = self.predict_batch(x)
        return {
            "verdict": batch_res["verdicts"][0],
            "reason": batch_res["reasons"][0],
            "prob_fake": batch_res["ensemble_probs"][0],
            "prob_real": 1.0 - batch_res["ensemble_probs"][0],
            "prob_cnn_fake": batch_res["probs_cnn"][0],
            "prob_vit_fake": batch_res["probs_vit"][0],
            "disagreement": batch_res["disagreement"][0],
            "is_uncertain": batch_res["uncertain_mask"][0],
        }


def tune_thresholds_on_val(
    val_labels: Union[List[int], np.ndarray],
    val_probs_cnn: Union[List[float], np.ndarray],
    val_probs_vit: Union[List[float], np.ndarray],
    max_uncertain_rate: float = 0.20,
) -> Dict[str, float]:
    """Grid-search optimal UNCERTAIN thresholds on validation set to maximize decisive accuracy.

    Args:
        val_labels: Ground truth binary labels for validation set.
        val_probs_cnn: Validation fake probabilities from CNN.
        val_probs_vit: Validation fake probabilities from ViT.
        max_uncertain_rate: Maximum allowed fraction of UNCERTAIN samples.

    Returns:
        Dict with tuned 'uncertain_low', 'uncertain_high', 'disagreement_threshold', and 'val_accuracy'.
    """
    labels = np.asarray(val_labels, dtype=int)
    p_cnn = np.asarray(val_probs_cnn, dtype=float)
    p_vit = np.asarray(val_probs_vit, dtype=float)

    best_score = -1.0
    best_params = {
        "uncertain_low": 0.40,
        "uncertain_high": 0.60,
        "disagreement_threshold": 0.30,
        "decisive_accuracy": 0.0,
        "uncertain_rate": 0.0,
    }

    # Grid search candidate bounds
    margin_candidates = [(0.45, 0.55), (0.40, 0.60), (0.35, 0.65)]
    disagreement_candidates = [0.20, 0.25, 0.30, 0.35, 0.40]

    for low, high in margin_candidates:
        for dis in disagreement_candidates:
            res = compute_ensemble_verdicts(
                p_cnn, p_vit, uncertain_low=low, uncertain_high=high, disagreement_threshold=dis
            )
            unc_mask = np.array(res["uncertain_mask"])
            unc_rate = float(np.mean(unc_mask))

            if unc_rate > max_uncertain_rate:
                continue

            decisive_mask = ~unc_mask
            if decisive_mask.sum() == 0:
                continue

            p_ens = np.array(res["ensemble_probs"])[decisive_mask]
            true_decisive = labels[decisive_mask]
            pred_decisive = (p_ens >= 0.5).astype(int)

            acc = float(np.mean(true_decisive == pred_decisive))
            if acc > best_score:
                best_score = acc
                best_params = {
                    "uncertain_low": low,
                    "uncertain_high": high,
                    "disagreement_threshold": dis,
                    "decisive_accuracy": acc,
                    "uncertain_rate": unc_rate,
                }

    logger.info(f"Tuned ensemble thresholds: {best_params}")
    return best_params

