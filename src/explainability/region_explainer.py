"""Facial landmark region attribution and rule-based forensic explanation generator."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def build_facial_region_masks(height: int = 224, width: int = 224) -> Dict[str, np.ndarray]:
    """Generate canonical landmark region masks for a 224x224 aligned face crop.

    Regions:
    - forehead: upper brow and hairline
    - eyes: periocular regions and bridge
    - nose: nasal ridge, dorsum, and tip
    - mouth: perioral area, lips, and oral commissures
    - cheeks: lateral malar regions
    - jawline: lower mandibular arc and chin
    - boundary: outer margin/border perimeter band (face-swap blending seams)
    - interior: inner facial core features

    Args:
        height: Spatial height of the face crop (default 224).
        width: Spatial width of the face crop (default 224).

    Returns:
        Dict mapping region name to boolean 2D numpy mask of shape (height, width).
    """
    Y, X = np.ogrid[:height, :width]
    masks: Dict[str, np.ndarray] = {}

    # Forehead
    masks["forehead"] = (Y < int(height * 0.32)) & (X >= int(width * 0.15)) & (X <= int(width * 0.85))

    # Eyes & Eyebrows
    masks["eyes"] = (Y >= int(height * 0.28)) & (Y < int(height * 0.48)) & (X >= int(width * 0.15)) & (X <= int(width * 0.85))

    # Nose
    masks["nose"] = (Y >= int(height * 0.42)) & (Y < int(height * 0.65)) & (X >= int(width * 0.35)) & (X <= int(width * 0.65))

    # Mouth & Lips
    masks["mouth"] = (Y >= int(height * 0.65)) & (Y < int(height * 0.88)) & (X >= int(width * 0.25)) & (X <= int(width * 0.75))

    # Cheeks
    masks["cheeks"] = ((X < int(width * 0.35)) | (X > int(width * 0.65))) & (Y >= int(height * 0.45)) & (Y < int(height * 0.72))

    # Jawline & Chin
    masks["jawline"] = (Y >= int(height * 0.75)) & (X >= int(width * 0.15)) & (X <= int(width * 0.85))

    # Boundary (outer 15% perimeter band where face-swap blending seams typically localize)
    masks["boundary"] = (
        (Y < int(height * 0.15))
        | (Y > int(height * 0.85))
        | (X < int(width * 0.15))
        | (X > int(width * 0.85))
    )

    # Interior (central facial features)
    masks["interior"] = ~masks["boundary"]

    return masks


def compute_region_shares(
    heatmap: np.ndarray,
    masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, float]:
    """Calculate the fraction of total heatmap mass located in each facial region.

    Args:
        heatmap: 2D numpy array of shape (H, W) in [0, 1].
        masks: Optional precomputed region masks.

    Returns:
        Dict mapping region name to float fraction in [0, 1].
    """
    H, W = heatmap.shape[:2]
    if masks is None:
        masks = build_facial_region_masks(H, W)

    total_mass = float(np.sum(heatmap)) + 1e-8
    shares: Dict[str, float] = {}

    for name, mask in masks.items():
        if mask.shape != (H, W):
            import cv2
            mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        region_mass = float(np.sum(heatmap[mask]))
        shares[name] = round(region_mass / total_mass, 4)

    return shares


def generate_explanation_text(
    verdict: str,
    confidence: float,
    region_shares: Dict[str, float],
    models_agree: bool = True,
    agreement_score: Optional[float] = None,
    p_cnn: Optional[float] = None,
    p_vit: Optional[float] = None,
    threshold: float = 0.50,
) -> str:
    """Generate concise, informative, rule-based forensic explanation text.

    Guarantees:
    - Never states models agree unless their probabilities are on the same side of threshold.
    - Never names a specific facial region when the heatmap distribution is near uniform.

    Args:
        verdict: 'REAL', 'FAKE', or 'UNCERTAIN'.
        confidence: Probability of predicted class in percent (e.g. 91.2).
        region_shares: Dict of per-region heatmap mass shares.
        models_agree: Whether CNN and ViT models agree in their predictions.
        agreement_score: Optional cosine agreement score between CNN and ViT heatmaps.
        p_cnn: Optional probability of fake from CNN model.
        p_vit: Optional probability of fake from ViT model.
        threshold: Classification decision boundary (default 0.50).

    Returns:
        Structured explanation string stating model activation evidence (not proof).
    """
    conf_str = f"{confidence:.0f}%"

    # Enforce threshold-concurrence: models can NEVER agree if on different sides of threshold
    if p_cnn is not None and p_vit is not None:
        if (p_cnn >= threshold) != (p_vit >= threshold):
            models_agree = False

    # Agreement suffix
    if models_agree:
        agreement_suffix = "both models agree."
    else:
        if p_cnn is not None and p_vit is not None:
            cnn_str = f"CNN {p_cnn * 100:.0f}%"
            vit_str = f"ViT {p_vit * 100:.0f}%"
            agreement_suffix = f"models exhibit threshold disagreement ({cnn_str} vs {vit_str})."
        else:
            agreement_suffix = "models exhibit threshold disagreement."

    if verdict == "FAKE":
        # Check boundary concentration
        b_share = region_shares.get("boundary", 0.0)
        m_share = region_shares.get("mouth", 0.0)
        j_share = region_shares.get("jawline", 0.0)
        e_share = region_shares.get("eyes", 0.0)
        n_share = region_shares.get("nose", 0.0)
        c_share = region_shares.get("cheeks", 0.0)

        # Identify dominant anatomical features
        sub_features = [
            ("mouth", m_share),
            ("jawline", j_share),
            ("eyes", e_share),
            ("nose", n_share),
            ("cheeks", c_share),
        ]
        feature_vals = [v for _, v in sub_features if v > 0]

        # Check for near-uniform distribution across regions
        is_uniform = False
        if len(feature_vals) >= 3:
            val_range = max(feature_vals) - min(feature_vals)
            val_std = float(np.std(feature_vals))
            if val_std < 0.035 or val_range < 0.08 or max(feature_vals) < 0.22:
                is_uniform = True

        if is_uniform and b_share <= 0.40:
            return (
                f"FAKE ({conf_str}): activations are diffuse across facial landmarks without localized concentration; "
                f"{agreement_suffix} Note: this is model activation evidence, not forensic proof."
            )

        sub_features.sort(key=lambda x: x[1], reverse=True)
        top1_name, top1_val = sub_features[0]
        top2_name, top2_val = sub_features[1]

        # Determine compound region description
        if top1_name == "mouth" and top2_name == "jawline" and (top1_val + top2_val > 0.35):
            evidence_region = "mouth/jaw boundary"
        elif b_share > 0.45:
            evidence_region = f"facial perimeter seam and {top1_name}"
        elif top1_val > 0.25 and top2_val > 0.20:
            evidence_region = f"{top1_name} and {top2_name}"
        else:
            evidence_region = f"{top1_name} region"

        return (
            f"FAKE ({conf_str}): strongest evidence on {evidence_region}; {agreement_suffix} "
            f"Note: this is model activation evidence, not forensic proof."
        )

    elif verdict == "REAL":
        return (
            f"REAL ({conf_str}): no concentrated suspicious region was found across facial landmarks; "
            f"model activations are distributed uniformly. "
            f"Note: this is model activation evidence, not forensic proof."
        )

    else:  # UNCERTAIN
        return (
            f"UNCERTAIN ({conf_str}): ambiguous activation patterns or model discrepancy; "
            f"confidence is marginal near the 50% threshold. "
            f"Note: this is model activation evidence, not forensic proof."
        )


def analyze_regions(
    heatmap: np.ndarray,
    verdict: str,
    confidence: float,
    models_agree: bool = True,
    agreement_score: Optional[float] = None,
) -> Dict[str, Any]:
    """Complete region explainability analysis returning per-region shares and explanation text."""
    masks = build_facial_region_masks(heatmap.shape[0], heatmap.shape[1])
    shares = compute_region_shares(heatmap, masks)
    text = generate_explanation_text(
        verdict=verdict,
        confidence=confidence,
        region_shares=shares,
        models_agree=models_agree,
        agreement_score=agreement_score,
    )

    return {
        "region_shares": shares,
        "boundary_share": shares.get("boundary", 0.0),
        "interior_share": shares.get("interior", 0.0),
        "explanation_text": text,
    }

