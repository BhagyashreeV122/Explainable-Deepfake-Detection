"""Unit tests for Phase 3 explainability: Gradient-free CAM, region attribution, and faithfulness metrics."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.explainer import CNNExplainer, get_explainer
from src.explainability.gradient_free_cam import GradientFreeCAM
from src.explainability.region_explainer import (
    analyze_regions,
    build_facial_region_masks,
    compute_region_shares,
    generate_explanation_text,
)
from src.models.detector import DeepfakeDetector
from scripts.eval_explanations import (
    compute_deletion_insertion_auc,
    compute_heatmap_agreement,
    compute_localization_metrics,
)


def test_gradient_free_cam_generation() -> None:
    """Verify GradientFreeCAM produces normalized (224, 224) heatmap without backpropagation."""
    model = DeepfakeDetector("efficientnet_b0", pretrained=False)
    model.eval()

    gcam = GradientFreeCAM(model=model)
    dummy_input = torch.randn(1, 3, 224, 224)

    heatmap = gcam.generate(dummy_input)
    assert isinstance(heatmap, np.ndarray), "Heatmap must be a numpy ndarray"
    assert heatmap.shape == (224, 224), f"Expected shape (224, 224), got {heatmap.shape}"
    assert np.isfinite(heatmap).all(), "Heatmap contains NaN or Inf"
    assert heatmap.min() >= 0.0 - 1e-6 and heatmap.max() <= 1.0 + 1e-6, "Values out of bounds [0, 1]"


def test_cnn_explainer_gradient_free_method() -> None:
    """Verify CNNExplainer supports method='gradient_free' via get_explainer factory."""
    model = DeepfakeDetector("efficientnet_b0", pretrained=False)
    model.eval()

    explainer = get_explainer(model, model_name="efficientnet_b0", method="gradient_free")
    dummy_input = torch.randn(1, 3, 224, 224)

    heatmap = explainer.explain(dummy_input)
    assert heatmap.shape == (224, 224)
    assert 0.0 <= heatmap.min() and heatmap.max() <= 1.0 + 1e-5


def test_facial_region_masks_and_shares() -> None:
    """Verify facial region masks correctly partition the face and compute proportional shares."""
    masks = build_facial_region_masks(224, 224)
    required_regions = ["forehead", "eyes", "nose", "mouth", "cheeks", "jawline", "boundary", "interior"]
    for r in required_regions:
        assert r in masks, f"Missing region mask: {r}"
        assert masks[r].shape == (224, 224), f"Wrong mask shape for {r}"

    # Synthetic heatmap with mass concentrated on mouth
    heatmap = np.zeros((224, 224), dtype=np.float32)
    heatmap[masks["mouth"]] = 1.0

    shares = compute_region_shares(heatmap, masks)
    assert shares["mouth"] > 0.80, f"Expected mouth share > 0.80, got {shares['mouth']}"
    assert shares["forehead"] == 0.0


def test_explanation_text_rules() -> None:
    """Verify rule-based text generation for FAKE, REAL, and UNCERTAIN verdicts."""
    # Case 1: FAKE verdict with mouth concentration
    shares_fake = {"mouth": 0.45, "jawline": 0.25, "boundary": 0.30, "eyes": 0.10}
    text_fake = generate_explanation_text(
        verdict="FAKE",
        confidence=91.0,
        region_shares=shares_fake,
        models_agree=True,
    )
    assert "FAKE (91%)" in text_fake
    assert "mouth" in text_fake
    assert "both models agree" in text_fake
    assert "model activation evidence, not forensic proof" in text_fake

    # Case 2: REAL verdict
    shares_real = {"mouth": 0.12, "eyes": 0.14, "boundary": 0.15, "interior": 0.85}
    text_real = generate_explanation_text(
        verdict="REAL",
        confidence=94.0,
        region_shares=shares_real,
        models_agree=True,
    )
    assert "REAL (94%)" in text_real
    assert "no concentrated suspicious region" in text_real
    assert "model activation evidence, not forensic proof" in text_real

    # Case 3: UNCERTAIN verdict
    text_unc = generate_explanation_text(
        verdict="UNCERTAIN",
        confidence=52.0,
        region_shares=shares_real,
        models_agree=False,
    )
    assert "UNCERTAIN" in text_unc
    assert "model activation evidence, not forensic proof" in text_unc


def test_heatmap_agreement_and_localization_metrics() -> None:
    """Verify agreement cosine similarity and localization metrics functions."""
    # Agreement
    h1 = np.ones((224, 224), dtype=np.float32)
    h2 = np.ones((224, 224), dtype=np.float32)
    agree = compute_heatmap_agreement(h1, h2)
    assert np.isclose(agree, 1.0, atol=1e-4)

    # Orthogonal / disjoint heatmaps
    h_top = np.zeros((224, 224), dtype=np.float32)
    h_top[:112, :] = 1.0
    h_bottom = np.zeros((224, 224), dtype=np.float32)
    h_bottom[112:, :] = 1.0
    agree_disjoint = compute_heatmap_agreement(h_top, h_bottom)
    assert np.isclose(agree_disjoint, 0.0, atol=1e-4)

    # Localization against binary mask
    gt_mask = np.zeros((224, 224), dtype=np.uint8)
    gt_mask[:112, :] = 1  # top half manipulated

    loc = compute_localization_metrics(heatmap=h_top, ground_truth_mask=gt_mask)
    assert loc["pixel_auc"] == 1.0  # perfect localization
    assert loc["energy_inside_mask"] == 1.0


def test_deletion_insertion_auc_bounds() -> None:
    """Verify compute_deletion_insertion_auc returns valid floats in [0, 1]."""
    model = DeepfakeDetector("efficientnet_b0", pretrained=False)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)
    dummy_heatmap = np.random.rand(224, 224).astype(np.float32)

    del_auc, ins_auc = compute_deletion_insertion_auc(
        model=model,
        image_tensor=dummy_input,
        heatmap=dummy_heatmap,
        device=torch.device("cpu"),
        target_class=1,
        num_steps=5,
    )

    assert 0.0 <= del_auc <= 1.0 + 1e-4, f"del_auc out of bounds: {del_auc}"
    assert 0.0 <= ins_auc <= 1.0 + 1e-4, f"ins_auc out of bounds: {ins_auc}"


def test_models_agree_strictly_on_same_side_of_threshold() -> None:
    """Verify explanation never claims models agree when probabilities fall on opposite sides of threshold."""
    # Opposite sides: p_cnn=0.55 (fake), p_vit=0.45 (real)
    text_disagree = generate_explanation_text(
        verdict="FAKE",
        confidence=55.0,
        region_shares={"mouth": 0.40, "eyes": 0.15, "nose": 0.15, "cheeks": 0.15, "jawline": 0.15},
        models_agree=True,  # Caller erroneously passed True
        p_cnn=0.55,
        p_vit=0.45,
        threshold=0.50,
    )
    assert "both models agree" not in text_disagree, "Must not claim agreement when on opposite sides of 0.50"
    assert "disagreement" in text_disagree

    # Same side: p_cnn=0.85 (fake), p_vit=0.75 (fake)
    text_agree = generate_explanation_text(
        verdict="FAKE",
        confidence=80.0,
        region_shares={"mouth": 0.40, "eyes": 0.15, "nose": 0.15, "cheeks": 0.15, "jawline": 0.15},
        models_agree=True,
        p_cnn=0.85,
        p_vit=0.75,
        threshold=0.50,
    )
    assert "both models agree" in text_agree


def test_uniform_heatmap_never_names_specific_region() -> None:
    """Verify explanation never names a facial region when the distribution across landmarks is near uniform."""
    # Perfectly flat/diffuse region shares
    uniform_shares = {
        "mouth": 0.17,
        "jawline": 0.16,
        "eyes": 0.17,
        "nose": 0.17,
        "cheeks": 0.16,
        "boundary": 0.20,
    }
    text = generate_explanation_text(
        verdict="FAKE",
        confidence=75.0,
        region_shares=uniform_shares,
        models_agree=True,
    )
    assert "mouth region" not in text, "Must not attribute to mouth when distribution is uniform"
    assert "jawline region" not in text
    assert "eyes region" not in text
    assert "diffuse across facial landmarks" in text or "no concentrated suspicious region" in text


