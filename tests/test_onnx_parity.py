"""Test ONNX FP32 logit parity with PyTorch models (max diff < 1e-4)."""

from pathlib import Path
import tempfile
import numpy as np
import onnxruntime as ort
import pytest
import torch

from src.compression.onnx_exporter import export_to_onnx
from src.models.detector import DeepfakeDetector


@pytest.mark.parametrize("model_name", ["efficientnet_b0", "vit_tiny_patch16_224"])
def test_onnx_fp32_logit_parity(model_name: str) -> None:
    """Verify that PyTorch FP32 and ONNX FP32 produce logits within 1e-4 max absolute difference on 32 diverse inputs."""
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Instantiate detector in eval mode
    model = DeepfakeDetector(model_name=model_name, pretrained=False, num_classes=2)
    model.eval()

    # Generate 32 diverse inputs
    inputs = torch.randn(32, 3, 224, 224, dtype=torch.float32)

    # 2. PyTorch forward pass
    with torch.no_grad():
        pt_logits = model(inputs).detach().cpu().numpy()

    # 3. Export to temporary ONNX file
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / f"{model_name}.onnx"
        export_to_onnx(model, model_name, onnx_path, opset_version=18)

        assert onnx_path.exists(), f"ONNX export failed to create {onnx_path}"

        # 4. ONNX Runtime forward pass
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        ort_logits = session.run([output_name], {input_name: inputs.numpy()})[0]

    # 5. Parity assertion
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_diff = float(np.mean(np.abs(pt_logits - ort_logits)))

    print(f"[{model_name}] Max logit diff: {max_diff:.6e}, Mean diff: {mean_diff:.6e}")
    assert max_diff < 1e-4, f"[{model_name}] ONNX logit diff ({max_diff:.6e}) exceeds tolerance 1e-4!"


if __name__ == "__main__":
    for m in ["efficientnet_b0", "vit_tiny_patch16_224"]:
        test_onnx_fp32_logit_parity(m)

