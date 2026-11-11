"""Test suite to ensure models produce non-trivial, varying logits across diverse images.

Fails if model outputs are near-constant (e.g. collapsed weights or uninitialized dummy heads).
"""

import numpy as np
import pytest
import torch

from src.models.detector import DeepfakeDetector


def create_32_diverse_synthetic_images() -> torch.Tensor:
    """Generate 32 visually diverse, distinct images of size (32, 3, 224, 224)."""
    images = []

    # 1. 8 solid colors
    colors = [
        (0.0, 0.0, 0.0),       # Black
        (1.0, 1.0, 1.0),       # White
        (1.0, 0.0, 0.0),       # Red
        (0.0, 1.0, 0.0),       # Green
        (0.0, 0.0, 1.0),       # Blue
        (1.0, 1.0, 0.0),       # Yellow
        (1.0, 0.0, 1.0),       # Magenta
        (0.0, 1.0, 1.0),       # Cyan
    ]
    for r, g, b in colors:
        img = torch.zeros(3, 224, 224)
        img[0, :, :] = r
        img[1, :, :] = g
        img[2, :, :] = b
        images.append(img)

    # 2. 8 spatial gradients and geometric patterns
    Y, X = torch.meshgrid(torch.linspace(0, 1, 224), torch.linspace(0, 1, 224), indexing="ij")

    # Horizontal gradient
    images.append(X.unsqueeze(0).repeat(3, 1, 1))
    # Vertical gradient
    images.append(Y.unsqueeze(0).repeat(3, 1, 1))
    # Diagonal gradient
    images.append(((X + Y) / 2.0).unsqueeze(0).repeat(3, 1, 1))
    # Radial circular gradient
    dist = torch.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2)
    images.append(torch.clamp(1.0 - dist * 2.0, 0.0, 1.0).unsqueeze(0).repeat(3, 1, 1))

    # Checkerboard 16x16
    chk16 = (((X * 14).long() + (Y * 14).long()) % 2).float().unsqueeze(0).repeat(3, 1, 1)
    images.append(chk16)
    # Checkerboard 32x32
    chk32 = (((X * 28).long() + (Y * 28).long()) % 2).float().unsqueeze(0).repeat(3, 1, 1)
    images.append(chk32)
    # Sinusoidal vertical stripes
    images.append((torch.sin(X * 40) * 0.5 + 0.5).unsqueeze(0).repeat(3, 1, 1))
    # Sinusoidal horizontal stripes
    images.append((torch.cos(Y * 40) * 0.5 + 0.5).unsqueeze(0).repeat(3, 1, 1))

    # 3. 8 noise and texture patterns
    rng = torch.Generator().manual_seed(12345)
    for _ in range(4):
        # Gaussian noise
        noise = torch.randn(3, 224, 224, generator=rng) * 0.3 + 0.5
        images.append(torch.clamp(noise, 0.0, 1.0))
    for _ in range(4):
        # Uniform noise
        noise = torch.rand(3, 224, 224, generator=rng)
        images.append(noise)

    # 4. 8 mixed color blocks and edges
    for i in range(8):
        block = torch.zeros(3, 224, 224)
        split = (i + 1) * 25
        block[0, :split, :] = 0.8
        block[1, split:, :] = 0.6
        block[2, :, :split] = 0.4
        images.append(block)

    assert len(images) == 32, f"Expected 32 images, got {len(images)}"

    # Normalize with ImageNet mean and std
    batch = torch.stack(images, dim=0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (batch - mean) / std


@pytest.mark.parametrize("model_name", ["efficientnet_b0", "vit_tiny_patch16_224"])
def test_model_logits_variance_across_32_images(model_name: str) -> None:
    """Verify that a real detector produces significant variance across 32 diverse inputs."""
    device = torch.device("cpu")
    model = DeepfakeDetector(model_name=model_name, pretrained=True, num_classes=2)
    model.eval()

    inputs = create_32_diverse_synthetic_images().to(device)

    with torch.no_grad():
        logits = model(inputs)  # shape (32, 2)
        probs = torch.softmax(logits, dim=1)[:, 1]  # P(fake)

    logits_fake = logits[:, 1].cpu().numpy()
    probs_fake = probs.cpu().numpy()

    logit_std = float(np.std(logits_fake))
    logit_range = float(np.ptp(logits_fake))  # max - min
    prob_std = float(np.std(probs_fake))
    prob_range = float(np.ptp(probs_fake))

    # Real models with non-collapsed representations must exhibit non-trivial variance
    assert logit_std > 0.05, (
        f"{model_name} logits are near-constant: std={logit_std:.6f} <= 0.05. "
        "Weights may be uninitialized or collapsed."
    )
    assert logit_range > 0.20, (
        f"{model_name} logit range is too narrow: range={logit_range:.6f} <= 0.20. "
        "Model produces nearly identical outputs for completely different inputs."
    )
    assert prob_std > 0.01, (
        f"{model_name} predicted probabilities have near-zero variance: std={prob_std:.6f} <= 0.01."
    )
    assert prob_range > 0.05, (
        f"{model_name} predicted probability range is too narrow: range={prob_range:.6f} <= 0.05."
    )


def test_fails_on_constant_logits_model() -> None:
    """Demonstrate that the variance check correctly flags a degenerate/constant model."""
    class DummyCollapsedModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B = x.shape[0]
            # Near-constant outputs: [0.001, 0.001]
            return torch.full((B, 2), 0.001)

    dummy = DummyCollapsedModel()
    inputs = create_32_diverse_synthetic_images()

    with torch.no_grad():
        logits = dummy(inputs)
        probs = torch.softmax(logits, dim=1)[:, 1]

    logit_std = float(np.std(logits[:, 1].numpy()))
    assert logit_std < 0.001, "Expected dummy model to have near-zero variance"

    # Verify our threshold catches it
    is_collapsed = logit_std <= 0.05
    assert is_collapsed is True, "Collapsed model should be caught by threshold check"

