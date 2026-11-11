"""ONNX export and dynamic int8 quantization module with extra outputs for explainability."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.detector import DeepfakeDetector
from src.utils.logger import get_logger

logger = get_logger("onnx_exporter")


class ExportableEfficientNet(nn.Module):
    """Wrapper for EfficientNet returning class logits and last convolutional feature map."""

    def __init__(self, detector: DeepfakeDetector) -> None:
        super().__init__()
        self.detector = detector
        self.backbone = detector.backbone

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input image tensor (B, 3, 224, 224).

        Returns:
            Tuple of:
            - logits: Class unnormalized logits (B, 2)
            - feature_map: Last convolutional feature activations (B, 1280, 7, 7)
        """
        features = self.backbone.forward_features(x)
        logits = self.backbone.forward_head(features)
        return logits, features


class ExportableViTTiny(nn.Module):
    """Wrapper for ViT-Tiny returning class logits and attention weight matrices for all 12 blocks."""

    def __init__(self, detector: DeepfakeDetector) -> None:
        super().__init__()
        self.detector = detector
        self.vit = detector.backbone

        # Ensure fused attention is disabled
        for block in self.vit.blocks:
            if hasattr(block.attn, "fused_attn"):
                block.attn.fused_attn = False

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass capturing multi-layer attention matrices.

        Args:
            x: Input image tensor (B, 3, 224, 224).

        Returns:
            Tuple of:
            - logits: Class logits (B, 2)
            - attentions: Multi-layer attention matrices (B, num_blocks, num_tokens, num_tokens)
        """
        B = x.shape[0]
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)

        layer_attentions = []
        for block in self.vit.blocks:
            y = block.norm1(x)
            attn_mod = block.attn
            B_b, N_b, _ = y.shape

            # Compute QKV projections
            qkv = (
                attn_mod.qkv(y)
                .reshape(B_b, N_b, 3, attn_mod.num_heads, attn_mod.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.unbind(0)
            q, k = attn_mod.q_norm(q), attn_mod.k_norm(k)
            q = q * attn_mod.scale

            # Multi-head attention map
            attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
            # Average across heads: (B, N, N)
            layer_attentions.append(attn.mean(dim=1))

            x_attn = (attn @ v).transpose(1, 2).reshape(B_b, N_b, attn_mod.attn_dim)
            x_attn = attn_mod.norm(x_attn)
            x_attn = attn_mod.proj(x_attn)
            x = x + block.ls1(x_attn)
            x = x + block.ls2(block.mlp(block.norm2(x)))

        x = self.vit.norm(x)
        logits = self.vit.forward_head(x)
        stacked_attns = torch.stack(layer_attentions, dim=1)  # shape (B, 12, 197, 197)

        return logits, stacked_attns


def export_to_onnx(
    model: nn.Module,
    model_name: str,
    output_path: Union[str, Path],
    opset_version: int = 18,
    dynamic_batch: bool = True,
) -> Path:
    """Export detector model to ONNX with extra outputs for explainability.

    Args:
        model: DeepfakeDetector instance or compatible PyTorch model.
        model_name: 'efficientnet_b0' or 'vit_tiny_patch16_224'.
        output_path: Destination path for .onnx file.
        opset_version: ONNX operator set version (default 18).
        dynamic_batch: If True, supports dynamic batch dimensions.

    Returns:
        Path to exported ONNX model.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, 224, 224)

    if "vit" in model_name.lower():
        exportable = ExportableViTTiny(model) if isinstance(model, DeepfakeDetector) else model
        output_names = ["logits", "attentions"]
        dynamic_axes = (
            {"input": {0: "batch_size"}, "logits": {0: "batch_size"}, "attentions": {0: "batch_size"}}
            if dynamic_batch
            else None
        )
    else:
        exportable = ExportableEfficientNet(model) if isinstance(model, DeepfakeDetector) else model
        output_names = ["logits", "feature_map"]
        dynamic_axes = (
            {"input": {0: "batch_size"}, "logits": {0: "batch_size"}, "feature_map": {0: "batch_size"}}
            if dynamic_batch
            else None
        )

    exportable.eval()
    logger.info(f"Exporting {model_name} to ONNX: {output_path} (opset {opset_version})")

    export_kwargs = {
        "input_names": ["input"],
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset_version,
    }
    # In PyTorch >= 2.0, disable dynamo to ensure a monolithic self-contained ONNX
    # model file without external data sidecars, maintaining browser/ORT-web compatibility.
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        exportable,
        dummy_input,
        str(output_path),
        **export_kwargs,
    )
    logger.info(f"Successfully exported {output_path} ({output_path.stat().st_size / (1024*1024):.2f} MB)")
    return output_path


def quantize_onnx_model(
    input_onnx_path: Union[str, Path],
    output_int8_path: Union[str, Path],
    op_types_to_quantize: Optional[List[str]] = None,
) -> Path:
    """Perform ONNX Runtime dynamic int8 quantization.

    Args:
        input_onnx_path: Path to input FP32 ONNX model.
        output_int8_path: Path to save quantized INT8 ONNX model.
        op_types_to_quantize: Op types to quantize. Defaults to ['MatMul', 'Gemm']
            to ensure full compatibility with ONNX Runtime Web (WebAssembly),
            which lacks ConvInteger implementation.

    Returns:
        Path to quantized INT8 ONNX model.
    """
    input_path = Path(input_onnx_path)
    output_path = Path(output_int8_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # In newer PyTorch exports, value_info contains shape annotations that conflict
    # with ONNXRuntime's internal GEMM -> MatMul weight transpose step. Clearing
    # stale value_info allows clean shape inference during quantization.
    model_proto = onnx.load(str(input_path))
    model_proto.graph.ClearField("value_info")
    clean_input_path = input_path.with_suffix(".clean.onnx")
    onnx.save(model_proto, str(clean_input_path))

    logger.info(f"Quantizing {input_path} -> {output_path} (Dynamic INT8)...")
    try:
        quant_kwargs = {
            "model_input": str(clean_input_path),
            "model_output": str(output_path),
            "weight_type": QuantType.QInt8,
        }
        if op_types_to_quantize is not None:
            quant_kwargs["op_types_to_quantize"] = op_types_to_quantize

        quantize_dynamic(**quant_kwargs)
    finally:
        if clean_input_path.exists():
            clean_input_path.unlink()

    size_orig = input_path.stat().st_size / (1024 * 1024)
    size_int8 = output_path.stat().st_size / (1024 * 1024)
    reduction = (1.0 - size_int8 / size_orig) * 100
    logger.info(
        f"Quantization complete: {size_orig:.2f} MB -> {size_int8:.2f} MB ({reduction:.1f}% size reduction)"
    )
    return output_path


def create_ort_session(onnx_path: Union[str, Path]) -> ort.InferenceSession:
    """Instantiate an ONNX Runtime InferenceSession configured for CPU execution."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

