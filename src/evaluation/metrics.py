"""Evaluation metrics computation for binary deepfake detection at frame and video levels."""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred_probs: Union[List[float], np.ndarray],
    threshold: float = 0.5,
) -> Dict[str, Union[float, list]]:
    """Compute binary classification metrics including Accuracy, AUC, F1, Precision, and Recall.

    Args:
        y_true: Ground-truth binary labels (0 = real, 1 = fake).
        y_pred_probs: Predicted probabilities for class 1 (fake).
        threshold: Classification decision threshold. Defaults to 0.5.

    Returns:
        Dictionary containing calculated metrics and confusion matrix.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred_probs = np.asarray(y_pred_probs, dtype=float)
    y_pred = (y_pred_probs >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    try:
        balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        balanced_acc = acc

    # ROC AUC calculation (handle single-class edge cases gracefully)
    try:
        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, y_pred_probs))
        else:
            auc = 0.5
    except ValueError:
        auc = 0.5

    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "accuracy": acc,
        "balanced_accuracy": balanced_acc,
        "auc": auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": cm,
    }


def compute_video_level_metrics(
    video_ids: List[str],
    y_true: Union[List[int], np.ndarray],
    y_pred_probs: Union[List[float], np.ndarray],
    aggregation: str = "median",
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Aggregate per-frame predictions by video_id and compute video-level metrics.

    Args:
        video_ids: List of video identifier strings corresponding to each frame.
        y_true: Ground truth labels (0=real, 1=fake) for each frame.
        y_pred_probs: Predicted fake probabilities for each frame.
        aggregation: Aggregation method across frames ('median' or 'mean').
        threshold: Decision threshold for fake classification.

    Returns:
        Dictionary containing video-level accuracy, AUC, F1, confusion matrix, and video counts.
    """
    vid_groups: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"labels": [], "probs": []})

    for vid, label, prob in zip(video_ids, y_true, y_pred_probs):
        vid_groups[vid]["labels"].append(int(label))
        vid_groups[vid]["probs"].append(float(prob))

    agg_labels = []
    agg_probs = []

    for vid, data in vid_groups.items():
        # Label is unanimous for frames of the same video
        v_label = int(data["labels"][0])
        probs = data["probs"]
        if aggregation == "mean":
            v_prob = float(np.mean(probs))
        else:
            v_prob = float(np.median(probs))

        agg_labels.append(v_label)
        agg_probs.append(v_prob)

    metrics = compute_metrics(agg_labels, agg_probs, threshold=threshold)
    metrics["num_videos"] = len(agg_labels)
    metrics["aggregation"] = aggregation
    return metrics


def compute_ensemble_verdicts(
    probs_cnn: Union[List[float], np.ndarray],
    probs_vit: Union[List[float], np.ndarray],
    uncertain_low: float = 0.40,
    uncertain_high: float = 0.60,
    disagreement_threshold: float = 0.30,
) -> Dict[str, Any]:
    """Compute ensemble probabilities and determine REAL / FAKE / UNCERTAIN verdicts.

    Args:
        probs_cnn: Probabilities of fake from CNN model.
        probs_vit: Probabilities of fake from ViT model.
        uncertain_low: Lower margin bound for average probability.
        uncertain_high: Upper margin bound for average probability.
        disagreement_threshold: Max allowed discrepancy between CNN and ViT.

    Returns:
        Dict with ensemble_probs, verdicts, uncertain_mask, and disagreement_scores.
    """
    p_cnn = np.asarray(probs_cnn, dtype=float)
    p_vit = np.asarray(probs_vit, dtype=float)

    p_ens = (p_cnn + p_vit) / 2.0
    disagreement = np.abs(p_cnn - p_vit)

    verdicts = []
    uncertain_mask = []
    reasons = []

    for pe, dis in zip(p_ens, disagreement):
        if dis > disagreement_threshold:
            verdicts.append("UNCERTAIN")
            uncertain_mask.append(True)
            reasons.append("model_disagreement")
        elif uncertain_low <= pe <= uncertain_high:
            verdicts.append("UNCERTAIN")
            uncertain_mask.append(True)
            reasons.append("marginal_confidence")
        elif pe > uncertain_high:
            verdicts.append("FAKE")
            uncertain_mask.append(False)
            reasons.append("confident_fake")
        else:
            verdicts.append("REAL")
            uncertain_mask.append(False)
            reasons.append("confident_real")

    return {
        "ensemble_probs": p_ens.tolist(),
        "disagreement": disagreement.tolist(),
        "verdicts": verdicts,
        "uncertain_mask": uncertain_mask,
        "reasons": reasons,
        "uncertain_rate": float(np.mean(uncertain_mask)) if len(uncertain_mask) > 0 else 0.0,
    }
