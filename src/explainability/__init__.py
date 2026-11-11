"""Explainability module for CNNs (Grad-CAM, Gradient-Free CAM) and ViTs (Attention Rollout)."""

from src.explainability.explainer import (
    BaseExplainer,
    CNNExplainer,
    ViTExplainer,
    get_explainer,
)
from src.explainability.gradcam import GradCAM
from src.explainability.gradient_free_cam import GradientFreeCAM
from src.explainability.region_explainer import (
    analyze_regions,
    build_facial_region_masks,
    compute_region_shares,
    generate_explanation_text,
)
from src.explainability.rollout import AttentionRollout

__all__ = [
    "BaseExplainer",
    "CNNExplainer",
    "ViTExplainer",
    "get_explainer",
    "GradCAM",
    "GradientFreeCAM",
    "AttentionRollout",
    "build_facial_region_masks",
    "compute_region_shares",
    "generate_explanation_text",
    "analyze_regions",
]
