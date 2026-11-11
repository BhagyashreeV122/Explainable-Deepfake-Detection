"""Unit tests for Phase 4: Video inference pipeline, temporal smoothing, aggregation, and failure handling."""

import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.video_pipeline import VideoInferencePipeline, apply_exponential_smoothing
from src.utils.visualize import plot_video_probability_timeline


def test_exponential_smoothing() -> None:
    """Verify exponential moving average smoothing reduces variance while preserving length."""
    raw = [0.1, 0.9, 0.1, 0.9, 0.1]
    smoothed = apply_exponential_smoothing(raw, alpha=0.5)

    assert len(smoothed) == len(raw)
    assert smoothed[0] == raw[0]
    # Smoothed peak at index 1 should be damped below 0.9
    assert smoothed[1] < 0.9
    # Smoothed valley at index 2 should be lifted above 0.1
    assert smoothed[2] > 0.1


def test_video_pipeline_insufficient_frames_returns_uncertain() -> None:
    """Verify video pipeline returns UNCERTAIN when valid face count is below min_valid_frames."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        tmp_video_path = Path(f.name)

    try:
        # Create a video with pure black frames (no faces detectable)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(tmp_video_path), fourcc, 10.0, (224, 224))
        for _ in range(20):
            out.write(np.zeros((224, 224, 3), dtype=np.uint8))
        out.release()

        pipeline = VideoInferencePipeline(
            config_path="configs/config.yaml",
            min_valid_frames=3,
            device="cpu",
        )

        res = pipeline.analyze_video(tmp_video_path, save_timeline=False)
        assert res["verdict"] == "UNCERTAIN"
        assert "Insufficient valid face detections" in res["reason"]
        assert res["valid_frames_count"] == 0
        assert res["prob_fake"] == 0.50
    finally:
        tmp_video_path.unlink(missing_ok=True)


def test_video_pipeline_with_synthetic_face_frames() -> None:
    """Verify video pipeline processes frames, computes timeline, and generates verdict."""
    sample_img_path = PROJECT_ROOT / "data/test_samples/test_real_031_f0048.png"
    if not sample_img_path.exists():
        pytest.skip("Sample face image test_real_031_f0048.png not found")

    sample_frame = cv2.imread(str(sample_img_path))
    H, W = sample_frame.shape[:2]

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        tmp_video_path = Path(f.name)

    try:
        # Create a 20-frame video using real face sample
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(tmp_video_path), fourcc, 10.0, (W, H))
        for _ in range(20):
            out.write(sample_frame)
        out.release()

        pipeline = VideoInferencePipeline(
            config_path="configs/config.yaml",
            sample_fps=2.0,
            max_frames=10,
            min_valid_frames=2,
            device="cpu",
        )

        res = pipeline.analyze_video(tmp_video_path, save_timeline=False)

        assert res["valid_frames_count"] >= 2
        assert res["verdict"] in ("REAL", "FAKE", "UNCERTAIN")
        assert "prob_fake" in res
        assert "median_prob" in res
        assert "top_k_mean" in res
        assert "explanation" in res
        assert len(res["timeline"]) == res["valid_frames_count"]

        # Check timeline entry structure
        first_frame = res["timeline"][0]
        assert "frame_idx" in first_frame
        assert "timestamp" in first_frame
        assert "prob_fake" in first_frame
        assert "prob_smooth" in first_frame
        assert "top_region" in first_frame
        assert "region_shares" in first_frame
    finally:
        tmp_video_path.unlink(missing_ok=True)


def test_plot_video_probability_timeline() -> None:
    """Verify plot_video_probability_timeline generates and saves a valid PNG plot."""
    timeline = [
        {"frame_idx": 0, "timestamp": 0.0, "prob_fake": 0.15, "prob_smooth": 0.15, "top_region": "mouth"},
        {"frame_idx": 5, "timestamp": 0.5, "prob_fake": 0.20, "prob_smooth": 0.18, "top_region": "eyes"},
        {"frame_idx": 10, "timestamp": 1.0, "prob_fake": 0.75, "prob_smooth": 0.45, "top_region": "jawline"},
        {"frame_idx": 15, "timestamp": 1.5, "prob_fake": 0.85, "prob_smooth": 0.65, "top_region": "mouth"},
    ]

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_png = Path(f.name)

    try:
        plot_video_probability_timeline(
            timeline_records=timeline,
            verdict="FAKE",
            confidence=85.0,
            video_name="test_video_sample",
            save_path=str(tmp_png),
        )
        assert tmp_png.exists(), "Timeline plot file was not created"
        assert tmp_png.stat().st_size > 1000, "Timeline plot file is suspiciously small"
    finally:
        tmp_png.unlink(missing_ok=True)

