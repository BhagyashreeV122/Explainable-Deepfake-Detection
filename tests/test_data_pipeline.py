"""Unit tests for Phase 1 data pipeline: face alignment, robustness transforms, dataset splitting and filtering."""

from pathlib import Path
import random
import sys
import numpy as np
from PIL import Image
import pytest
import torch

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import FaceDataset
from src.data.face_alignment import FaceAligner, extract_face_crop
from src.data.transforms import (
    RandomGaussianNoise,
    RandomJPEGCompression,
    RandomResizeArtifacts,
    RandomVideoCompression,
    get_train_transforms,
    get_val_transforms,
)
from scripts.prepare_data import split_ffpp_by_identity


def test_face_aligner_on_sample_image() -> None:
    """Verify FaceAligner detects face, performs alignment, and outputs (224, 224, 3)."""
    sample_path = PROJECT_ROOT / "data/test_samples/test_real_031_f0048.png"
    if not sample_path.exists():
        pytest.skip("Sample image test_real_031_f0048.png not found")

    import cv2
    img = cv2.imread(str(sample_path))
    aligner = FaceAligner(crop_margin=0.25, target_size=224)

    crop = aligner.detect_and_align(img)
    assert crop is not None, "Failed to detect and align face on sample image"
    assert crop.shape == (224, 224, 3), f"Expected shape (224, 224, 3), got {crop.shape}"
    assert crop.dtype == np.uint8, "Expected uint8 array"


def test_face_aligner_returns_none_on_no_face() -> None:
    """Verify FaceAligner returns None when image has no face."""
    blank_img = np.zeros((300, 300, 3), dtype=np.uint8)
    aligner = FaceAligner(crop_margin=0.25, target_size=224)

    crop, detected, bbox = aligner.detect_and_align(blank_img, return_bbox=True)
    assert crop is None, "Expected None for blank image"
    assert detected is False, "Expected detected=False for blank image"
    assert bbox is None, "Expected bbox=None for blank image"


def test_robustness_transforms_output_properties() -> None:
    """Verify all robustness transforms execute and preserve valid image representations."""
    pil_img = Image.new("RGB", (224, 224), color=(120, 150, 180))

    # 1. JPEG Compression
    t_jpeg = RandomJPEGCompression(quality_min=30, quality_max=80, p=1.0)
    out_jpeg = t_jpeg(pil_img)
    assert isinstance(out_jpeg, Image.Image), "JPEG transform must return PIL Image"
    assert out_jpeg.size == (224, 224), "JPEG transform changed image size"

    # 2. Resize Artifacts
    t_resize = RandomResizeArtifacts(scale_min=0.4, scale_max=0.8, p=1.0)
    out_resize = t_resize(pil_img)
    assert isinstance(out_resize, Image.Image), "Resize transform must return PIL Image"
    assert out_resize.size == (224, 224), "Resize transform changed final image size"

    # 3. Gaussian Noise
    t_noise = RandomGaussianNoise(std_min=5.0, std_max=15.0, p=1.0)
    out_noise = t_noise(pil_img)
    assert isinstance(out_noise, Image.Image), "Noise transform must return PIL Image"
    assert out_noise.size == (224, 224), "Noise transform changed image size"
    arr = np.array(out_noise)
    assert arr.min() >= 0 and arr.max() <= 255, "Noise caused pixel values out of [0, 255]"

    # 4. Video Compression
    t_video = RandomVideoCompression(quality_min=20, quality_max=50, p=1.0)
    out_video = t_video(pil_img)
    assert isinstance(out_video, Image.Image), "Video transform must return PIL Image"
    assert out_video.size == (224, 224), "Video transform changed image size"


def test_train_and_val_transform_pipelines() -> None:
    """Verify full torchvision transform pipelines produce (3, 224, 224) tensors with finite values."""
    pil_img = Image.new("RGB", (250, 300), color=(100, 150, 200))

    train_tf = get_train_transforms(image_size=224)
    val_tf = get_val_transforms(image_size=224)

    train_tensor = train_tf(pil_img)
    assert isinstance(train_tensor, torch.Tensor), "Train transform must return torch.Tensor"
    assert train_tensor.shape == (3, 224, 224), f"Expected (3, 224, 224), got {train_tensor.shape}"
    assert torch.isfinite(train_tensor).all(), "Train tensor contains NaN or Inf"

    val_tensor = val_tf(pil_img)
    assert isinstance(val_tensor, torch.Tensor), "Val transform must return torch.Tensor"
    assert val_tensor.shape == (3, 224, 224), f"Expected (3, 224, 224), got {val_tensor.shape}"
    assert torch.isfinite(val_tensor).all(), "Val tensor contains NaN or Inf"


def test_face_dataset_dataset_and_split_filtering() -> None:
    """Verify FaceDataset correctly filters by dataset ('ffpp', 'celebdf') and split."""
    import pandas as pd
    dummy_data = [
        {"filepath": "data/test_samples/test_real_031_f0048.png", "dataset": "ffpp", "split": "train", "label": "real", "video_id": "031", "frame_idx": 48},
        {"filepath": "data/test_samples/test_real_031_f0048.png", "dataset": "ffpp", "split": "test", "label": "real", "video_id": "031", "frame_idx": 48},
        {"filepath": "data/test_samples/test_real_031_f0048.png", "dataset": "celebdf", "split": "train", "label": "fake", "video_id": "id1_id0_0007", "frame_idx": 7},
        {"filepath": "data/test_samples/test_real_031_f0048.png", "dataset": "celebdf", "split": "test", "label": "fake", "video_id": "id1_id0_0007", "frame_idx": 7},
    ]
    df = pd.DataFrame(dummy_data)

    ds_all = FaceDataset(manifest_df=df)
    assert len(ds_all) == 4

    ds_ffpp_train = FaceDataset(manifest_df=df, dataset="ffpp", split="train")
    assert len(ds_ffpp_train) == 1
    tensor, label, meta = ds_ffpp_train[0]
    assert label == 0  # real
    assert meta["dataset"] == "ffpp"
    assert meta["split"] == "train"

    ds_celeb_test = FaceDataset(manifest_df=df, dataset="celebdf", split="test")
    assert len(ds_celeb_test) == 1
    tensor, label, meta = ds_celeb_test[0]
    assert label == 1  # fake
    assert meta["dataset"] == "celebdf"
    assert meta["split"] == "test"


def test_zero_identity_leakage_split() -> None:
    """Verify that FF++ splitting algorithm guarantees strict disjointness across all splits."""
    pairs = [
        ("001", "002"),
        ("001", "003"),
        ("002", "003"),
        ("004", "005"),
        ("005", "006"),
        ("007", "008"),
        ("009", "010"),
        ("011", "012"),
    ]
    rng = random.Random(42)
    splits = split_ffpp_by_identity(pairs, split_ratios={"train": 0.50, "val": 0.25, "test": 0.25}, rng=rng)

    train_ids = set(p for pair in splits["train"] for p in pair)
    val_ids = set(p for pair in splits["val"] for p in pair)
    test_ids = set(p for pair in splits["test"] for p in pair)

    assert train_ids.isdisjoint(val_ids), f"Train and Val identity leakage: {train_ids & val_ids}"
    assert train_ids.isdisjoint(test_ids), f"Train and Test identity leakage: {train_ids & test_ids}"
    assert val_ids.isdisjoint(test_ids), f"Val and Test identity leakage: {val_ids & test_ids}"

