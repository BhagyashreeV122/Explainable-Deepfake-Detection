"""Unit tests for Phase 2: Ensemble detector, UNCERTAIN verdict gating, and video-level metrics."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (
    compute_ensemble_verdicts,
    compute_video_level_metrics,
)
from src.models.detector import DeepfakeDetector
from src.models.ensemble import EnsembleDetector, tune_thresholds_on_val


class MockClassifier(nn.Module):
    """Simple linear mock classifier for testing ensemble forward pass without downloading weights."""

    def __init__(self, fixed_fake_prob: float = 0.5) -> None:
        super().__init__()
        self.fixed_prob = fixed_fake_prob
        self.fc = nn.Linear(3 * 224 * 224, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        # Create unnormalized logits that correspond to [1-fixed_prob, fixed_prob]
        logits = torch.zeros(b, 2, device=x.device)
        logits[:, 0] = np.log(max(1e-6, 1.0 - self.fixed_prob))
        logits[:, 1] = np.log(max(1e-6, self.fixed_prob))
        return logits


def test_ensemble_detector_predict_batch_and_single() -> None:
    """Verify EnsembleDetector forward pass and predictions."""
    m_cnn = MockClassifier(fixed_fake_prob=0.85)
    m_vit = MockClassifier(fixed_fake_prob=0.80)

    ensemble = EnsembleDetector(
        cnn_model=m_cnn,
        vit_model=m_vit,
        uncertain_low=0.40,
        uncertain_high=0.60,
        disagreement_threshold=0.30,
        device=torch.device("cpu"),
    )

    dummy_input = torch.randn(4, 3, 224, 224)
    res_batch = ensemble.predict_batch(dummy_input)

    assert len(res_batch["verdicts"]) == 4
    assert all(v == "FAKE" for v in res_batch["verdicts"])
    assert np.isclose(res_batch["ensemble_probs"][0], 0.825, atol=1e-2)

    # Test predict_single
    single_res = ensemble.predict_single(dummy_input[0])
    assert single_res["verdict"] == "FAKE"
    assert single_res["prob_fake"] > 0.80
    assert not single_res["is_uncertain"]


def test_uncertain_verdict_on_model_disagreement() -> None:
    """Verify UNCERTAIN verdict triggers when CNN and ViT disagree beyond threshold."""
    # Disagreement: CNN predicts 0.90 fake, ViT predicts 0.10 fake (diff = 0.80 > 0.30)
    probs_cnn = [0.90]
    probs_vit = [0.10]

    res = compute_ensemble_verdicts(
        probs_cnn=probs_cnn,
        probs_vit=probs_vit,
        uncertain_low=0.40,
        uncertain_high=0.60,
        disagreement_threshold=0.30,
    )

    assert res["verdicts"][0] == "UNCERTAIN"
    assert res["uncertain_mask"][0] is True
    assert res["reasons"][0] == "model_disagreement"


def test_uncertain_verdict_on_marginal_probability() -> None:
    """Verify UNCERTAIN verdict triggers when average probability is within [0.40, 0.60]."""
    # Marginal probability: CNN predicts 0.52 fake, ViT predicts 0.48 fake (mean = 0.50, diff = 0.04 < 0.30)
    probs_cnn = [0.52]
    probs_vit = [0.48]

    res = compute_ensemble_verdicts(
        probs_cnn=probs_cnn,
        probs_vit=probs_vit,
        uncertain_low=0.40,
        uncertain_high=0.60,
        disagreement_threshold=0.30,
    )

    assert res["verdicts"][0] == "UNCERTAIN"
    assert res["uncertain_mask"][0] is True
    assert res["reasons"][0] == "marginal_confidence"


def test_confident_verdicts_real_and_fake() -> None:
    """Verify confident REAL and FAKE verdicts are returned when consensus is reached."""
    # Confident REAL: both predict low fake probability
    res_real = compute_ensemble_verdicts(
        probs_cnn=[0.10],
        probs_vit=[0.15],
        uncertain_low=0.40,
        uncertain_high=0.60,
        disagreement_threshold=0.30,
    )
    assert res_real["verdicts"][0] == "REAL"
    assert res_real["uncertain_mask"][0] is False

    # Confident FAKE: both predict high fake probability
    res_fake = compute_ensemble_verdicts(
        probs_cnn=[0.88],
        probs_vit=[0.92],
        uncertain_low=0.40,
        uncertain_high=0.60,
        disagreement_threshold=0.30,
    )
    assert res_fake["verdicts"][0] == "FAKE"
    assert res_fake["uncertain_mask"][0] is False


def test_tune_thresholds_on_val() -> None:
    """Verify grid search tuning on validation predictions produces valid bounded parameters."""
    val_labels = [0, 0, 0, 0, 1, 1, 1, 1]
    # Synthetic validation probabilities: mostly accurate, one ambiguous sample
    val_p_cnn = [0.10, 0.15, 0.20, 0.50, 0.85, 0.90, 0.95, 0.45]
    val_p_vit = [0.12, 0.18, 0.22, 0.52, 0.82, 0.88, 0.92, 0.48]

    params = tune_thresholds_on_val(val_labels, val_p_cnn, val_p_vit, max_uncertain_rate=0.30)
    assert "uncertain_low" in params
    assert "uncertain_high" in params
    assert "disagreement_threshold" in params
    assert params["uncertain_low"] < params["uncertain_high"]
    assert params["decisive_accuracy"] >= 0.75


def test_video_level_metrics_aggregation() -> None:
    """Verify compute_video_level_metrics aggregates frame probabilities by video_id correctly."""
    # Video A: Real video with 3 frames (probs: 0.1, 0.2, 0.15 -> median = 0.15)
    # Video B: Fake video with 3 frames (probs: 0.8, 0.9, 0.85 -> median = 0.85)
    # Video C: Fake video with 2 frames (probs: 0.7, 0.75 -> median = 0.725)
    video_ids = ["vid_A", "vid_A", "vid_A", "vid_B", "vid_B", "vid_B", "vid_C", "vid_C"]
    y_true = [0, 0, 0, 1, 1, 1, 1, 1]
    y_probs = [0.10, 0.20, 0.15, 0.80, 0.90, 0.85, 0.70, 0.75]

    metrics = compute_video_level_metrics(video_ids, y_true, y_probs, aggregation="median", threshold=0.5)

    assert metrics["num_videos"] == 3
    assert metrics["accuracy"] == 1.0  # all 3 videos correctly classified
    assert metrics["auc"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"] == [[1, 0], [0, 2]]  # 1 real, 2 fake

