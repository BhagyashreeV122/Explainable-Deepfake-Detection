"""Unit tests for Phase 5: ONNX export parity, int8 quantization, and structured pruning."""

import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.compression.onnx_exporter import (
    ExportableEfficientNet,
    ExportableViTTiny,
    create_ort_session,
    export_to_onnx,
    quantize_onnx_model,
)
from src.compression.pruner import prune_vit_mlp_neurons
from src.models.detector import DeepfakeDetector


def test_efficientnet_onnx_outputs_match_pytorch() -> None:
    """Verify that exported EfficientNet-B0 ONNX matches PyTorch within numerical tolerance."""
    model = DeepfakeDetector("efficientnet_b0", pretrained=False)
    model.eval()

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        onnx_path = Path(f.name)

    try:
        export_to_onnx(model, "efficientnet_b0", onnx_path)
        assert onnx_path.exists()

        # Run comparison on test input
        torch.manual_seed(42)
        dummy_input = torch.randn(1, 3, 224, 224)

        wrapper = ExportableEfficientNet(model)
        with torch.no_grad():
            pt_logits, pt_feat = wrapper(dummy_input)

        session = create_ort_session(onnx_path)
        ort_outputs = session.run(None, {"input": dummy_input.numpy()})
        ort_logits = ort_outputs[0]
        ort_feat = ort_outputs[1]

        # Assert outputs match within numerical tolerance
        assert np.allclose(pt_logits.numpy(), ort_logits, atol=1e-4), "EfficientNet ONNX logits mismatch!"
        assert np.allclose(pt_feat.numpy(), ort_feat, atol=1e-4), "EfficientNet ONNX feature map mismatch!"
    finally:
        onnx_path.unlink(missing_ok=True)


def test_vit_tiny_onnx_outputs_match_pytorch() -> None:
    """Verify that exported ViT-Tiny ONNX with attention matrices matches PyTorch within numerical tolerance."""
    model = DeepfakeDetector("vit_tiny_patch16_224", pretrained=False)
    model.eval()

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        onnx_path = Path(f.name)

    try:
        export_to_onnx(model, "vit_tiny_patch16_224", onnx_path)
        assert onnx_path.exists()

        torch.manual_seed(42)
        dummy_input = torch.randn(1, 3, 224, 224)

        wrapper = ExportableViTTiny(model)
        with torch.no_grad():
            pt_logits, pt_attns = wrapper(dummy_input)

        session = create_ort_session(onnx_path)
        ort_outputs = session.run(None, {"input": dummy_input.numpy()})
        ort_logits = ort_outputs[0]
        ort_attns = ort_outputs[1]

        assert np.allclose(pt_logits.numpy(), ort_logits, atol=1e-4), "ViT ONNX logits mismatch!"
        assert np.allclose(pt_attns.numpy(), ort_attns, atol=1e-4), "ViT ONNX attention matrices mismatch!"
    finally:
        onnx_path.unlink(missing_ok=True)


def test_int8_quantization_reduces_model_size() -> None:
    """Verify ONNX Runtime dynamic int8 quantization completes and substantially reduces file size."""
    model = DeepfakeDetector("efficientnet_b0", pretrained=False)
    model.eval()

    with tempfile.NamedTemporaryFile(suffix="_fp32.onnx", delete=False) as f1:
        fp32_path = Path(f1.name)
    with tempfile.NamedTemporaryFile(suffix="_int8.onnx", delete=False) as f2:
        int8_path = Path(f2.name)

    try:
        export_to_onnx(model, "efficientnet_b0", fp32_path)
        quantize_onnx_model(fp32_path, int8_path)

        assert int8_path.exists()
        size_fp32 = fp32_path.stat().st_size
        size_int8 = int8_path.stat().st_size

        assert size_int8 < size_fp32 * 0.60, f"Expected >40% size reduction, got {size_int8} vs {size_fp32}"

        # Test running quantized session
        sess = create_ort_session(int8_path)
        dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
        out = sess.run(None, {"input": dummy})
        assert len(out) >= 1
    finally:
        fp32_path.unlink(missing_ok=True)
        int8_path.unlink(missing_ok=True)


def test_structured_pruning_vit_mlp() -> None:
    """Verify structured pruning reduces MLP hidden neurons and maintains functional execution."""
    model = DeepfakeDetector("vit_tiny_patch16_224", pretrained=False)
    model.eval()

    # Original MLP hidden dim is 768
    orig_hidden = model.backbone.blocks[0].mlp.fc1.out_features
    assert orig_hidden == 768

    pruned = prune_vit_mlp_neurons(model, prune_ratio=0.25)
    new_hidden = pruned.backbone.blocks[0].mlp.fc1.out_features
    assert new_hidden == 576, f"Expected 576 neurons after 25% pruning, got {new_hidden}"

    # Forward pass executes cleanly
    dummy = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = pruned(dummy)
    assert out.shape == (2, 2)
    assert torch.isfinite(out).all()

