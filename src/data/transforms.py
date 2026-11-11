"""Image transformation and data augmentation pipelines with robustness augmentations."""

import io
import random
from typing import Optional
import numpy as np
from PIL import Image
import torchvision.transforms as T


class RandomJPEGCompression:
    """Randomly re-encodes an image using JPEG compression with random quality factors."""

    def __init__(self, quality_min: int = 40, quality_max: int = 90, p: float = 0.5) -> None:
        """Initialize the transform.

        Args:
            quality_min: Minimum JPEG quality (1-100).
            quality_max: Maximum JPEG quality (1-100).
            p: Probability of applying compression.
        """
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply random JPEG re-encoding."""
        if random.random() > self.p:
            return img

        quality = random.randint(self.quality_min, self.quality_max)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


class RandomResizeArtifacts:
    """Simulates resolution variation and downsampling artifacts."""

    def __init__(self, scale_min: float = 0.4, scale_max: float = 0.9, p: float = 0.5) -> None:
        """Initialize the transform.

        Args:
            scale_min: Minimum scaling factor for downsampling.
            scale_max: Maximum scaling factor for downsampling.
            p: Probability of applying the transform.
        """
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply random downscaling and upscaling."""
        if random.random() > self.p:
            return img

        w, h = img.size
        scale = random.uniform(self.scale_min, self.scale_max)
        down_w, down_h = max(16, int(w * scale)), max(16, int(h * scale))
        interp = random.choice([Image.Resampling.BILINEAR, Image.Resampling.NEAREST])
        down = img.resize((down_w, down_h), interp)
        return down.resize((w, h), Image.Resampling.BILINEAR)


class RandomGaussianNoise:
    """Adds zero-mean Gaussian noise to simulate camera sensor and ISO noise."""

    def __init__(self, std_min: float = 2.0, std_max: float = 12.0, p: float = 0.5) -> None:
        """Initialize the transform.

        Args:
            std_min: Minimum standard deviation of Gaussian noise.
            std_max: Maximum standard deviation of Gaussian noise.
            p: Probability of applying noise.
        """
        self.std_min = std_min
        self.std_max = std_max
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply Gaussian noise to image array."""
        if random.random() > self.p:
            return img

        arr = np.array(img, dtype=np.float32)
        std = random.uniform(self.std_min, self.std_max)
        noise = np.random.normal(0, std, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


class RandomVideoCompression:
    """Simulates video compression artifacts, macroblocking, and chroma subsampling."""

    def __init__(self, quality_min: int = 25, quality_max: int = 65, p: float = 0.5) -> None:
        """Initialize video-style re-encoding transform.

        Args:
            quality_min: Minimum quality factor for video re-encoding.
            quality_max: Maximum quality factor for video re-encoding.
            p: Probability of applying compression.
        """
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply video-style compression simulation."""
        if random.random() > self.p:
            return img

        q = random.randint(self.quality_min, self.quality_max)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=q, subsampling=2)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


def get_train_transforms(
    image_size: int = 224,
    robustness_config: Optional[dict] = None,
) -> T.Compose:
    """Build data augmentation transform pipeline for training with robustness.

    Augmentations included per specification:
    - Random horizontal flip
    - Color jitter
    - Light Gaussian blur
    - Random JPEG re-encoding
    - Random resize / downscaling artifacts
    - Random Gaussian noise
    - Video-style re-encoding / compression artifacts

    Args:
        image_size: Target image dimension (square).
        robustness_config: Optional dict controlling augmentation probabilities.

    Returns:
        torchvision.transforms.Compose pipeline.
    """
    cfg = robustness_config or {}
    jpeg_p = cfg.get("jpeg_p", 0.5)
    resize_p = cfg.get("resize_p", 0.3)
    blur_p = cfg.get("blur_p", 0.3)
    noise_p = cfg.get("noise_p", 0.3)
    video_p = cfg.get("video_p", 0.3)

    transforms_list = [
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        RandomResizeArtifacts(scale_min=0.5, scale_max=0.9, p=resize_p),
        T.RandomApply([T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0))], p=blur_p),
        RandomGaussianNoise(std_min=2.0, std_max=12.0, p=noise_p),
        RandomJPEGCompression(quality_min=45, quality_max=90, p=jpeg_p),
        RandomVideoCompression(quality_min=25, quality_max=65, p=video_p),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return T.Compose(transforms_list)


def get_val_transforms(image_size: int = 224) -> T.Compose:
    """Build validation/test transform pipeline without stochastic augmentations.

    Args:
        image_size: Target image dimension.

    Returns:
        torchvision.transforms.Compose pipeline.
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
