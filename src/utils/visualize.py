"""Visualization utilities for training curves, confusion matrix, heatmap overlays, and video timelines."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_accs: List[float],
    val_accs: List[float],
    save_path: str,
) -> None:
    """Plot and save loss and accuracy curves across training epochs."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    ax1.plot(epochs, train_losses, "b-o", label="Train Loss", linewidth=2)
    ax1.plot(epochs, val_losses, "r-s", label="Val Loss", linewidth=2)
    ax1.set_title("Epoch Loss Curve", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Accuracy curve
    ax2.plot(epochs, train_accs, "b-o", label="Train Acc", linewidth=2)
    ax2.plot(epochs, val_accs, "r-s", label="Val Acc", linewidth=2)
    ax2.set_title("Epoch Accuracy Curve", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_confusion_matrix(
    cm: Union[np.ndarray, List],
    class_names: List[str],
    save_path: str,
    title: str = "Confusion Matrix",
) -> None:
    """Plot and save a stylized confusion matrix."""
    cm = np.asarray(cm)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def apply_heatmap_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> np.ndarray:
    """Overlay a normalized 2D heatmap [0, 1] onto an RGB image [0, 255]."""
    cmap = plt.get_cmap(colormap_name)
    heatmap_colored = cmap(np.clip(heatmap, 0.0, 1.0))[:, :, :3]
    heatmap_rgb = (heatmap_colored * 255).astype(np.uint8)

    if image.dtype != np.uint8:
        image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)

    blended = (1.0 - alpha) * image.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def plot_video_probability_timeline(
    timeline_records: List[Dict[str, Any]],
    verdict: str,
    confidence: float,
    video_name: str,
    save_path: str,
    uncertain_low: float = 0.40,
    uncertain_high: float = 0.60,
) -> None:
    """Plot and save a comprehensive video probability timeline with temporal smoothing.

    Args:
        timeline_records: List of dicts with 'timestamp', 'prob_fake', 'prob_smooth', 'top_region'.
        verdict: Final video verdict ('REAL', 'FAKE', or 'UNCERTAIN').
        confidence: Video confidence percentage (0 to 100).
        video_name: Identifier name of the analyzed video.
        save_path: Output file path for timeline PNG.
        uncertain_low: Lower margin bound for UNCERTAIN zone.
        uncertain_high: Upper margin bound for UNCERTAIN zone.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    if not timeline_records:
        return

    timestamps = [r.get("timestamp", idx) for idx, r in enumerate(timeline_records)]
    raw_probs = [r.get("prob_fake", 0.5) for r in timeline_records]
    smooth_probs = [r.get("prob_smooth", r.get("prob_fake", 0.5)) for r in timeline_records]

    fig, ax = plt.subplots(figsize=(12, 5))

    # Zone shading
    t_min = min(timestamps)
    t_max = max(timestamps)
    if t_min == t_max:
        t_max = t_min + 1.0

    ax.axhspan(uncertain_high, 1.0, color="red", alpha=0.10, label="FAKE Zone (>0.60)")
    ax.axhspan(uncertain_low, uncertain_high, color="orange", alpha=0.12, label="UNCERTAIN Band (0.40–0.60)")
    ax.axhspan(0.0, uncertain_low, color="green", alpha=0.10, label="REAL Zone (<0.40)")

    # Threshold horizontal reference lines
    ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.axhline(uncertain_low, color="orange", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axhline(uncertain_high, color="orange", linestyle="--", linewidth=1.2, alpha=0.8)

    # Plot raw vs smoothed curves
    ax.scatter(timestamps, raw_probs, color="steelblue", alpha=0.55, s=28, label="Per-Frame P(Fake)")
    ax.plot(timestamps, smooth_probs, color="darkblue", linewidth=2.5, label="Temporally Smoothed")

    # Annotate top suspicious regions for high-confidence fake frames
    for r in timeline_records:
        if r.get("prob_fake", 0) > 0.70 and r.get("top_region"):
            ax.annotate(
                r["top_region"],
                (r["timestamp"], r["prob_fake"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                color="darkred",
                fontweight="bold",
            )

    # Title with verdict styling
    verdict_color = "red" if verdict == "FAKE" else ("orange" if verdict == "UNCERTAIN" else "green")
    ax.set_title(
        f"Video Probability Timeline: {video_name} | Verdict: {verdict} ({confidence:.1f}%)",
        fontsize=14,
        fontweight="bold",
        color=verdict_color,
    )
    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("P(Fake)", fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(t_min - 0.2, t_max + 0.2)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def create_gallery_grid(
    items: List[dict],
    save_path: str,
    cols: int = 4,
) -> None:
    """Create a structured gallery image of original images side-by-side with explainability overlays."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    num_items = len(items)
    rows = (num_items + cols - 1) // cols

    card_w, card_h = 460, 260
    grid_img = Image.new("RGB", (cols * card_w, rows * card_h), color=(25, 25, 25))
    draw = ImageDraw.Draw(grid_img)

    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols
        x_offset = c * card_w + 10
        y_offset = r * card_h + 10

        orig = item["orig_image"]
        if isinstance(orig, np.ndarray):
            orig = Image.fromarray(orig)
        orig = orig.resize((210, 210))

        overlay = item["overlay_image"]
        if isinstance(overlay, np.ndarray):
            overlay = Image.fromarray(overlay)
        overlay = overlay.resize((210, 210))

        grid_img.paste(orig, (x_offset, y_offset + 25))
        grid_img.paste(overlay, (x_offset + 220, y_offset + 25))

        true_lbl = item.get("true_label", "?")
        pred_lbl = item.get("pred_label", "?")
        fake_prob = item.get("fake_prob", 0.0)
        is_correct = (true_lbl.lower() == pred_lbl.lower())
        color = (100, 255, 100) if is_correct else (255, 100, 100)

        header_text = f"True: {true_lbl} | Pred: {pred_lbl} (p_fake={fake_prob:.2f})"
        draw.text((x_offset + 5, y_offset + 5), header_text, fill=color)

    grid_img.save(save_path, quality=95)
