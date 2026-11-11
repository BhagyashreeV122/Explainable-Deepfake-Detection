"""Gradient-free Class Activation Mapping (Eigen-CAM / Feature-CAM) for deployment-side explainability."""

from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientFreeCAM:
    """Computes gradient-free class activation heatmaps via principal component projection of feature maps."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        """Initialize GradientFreeCAM.

        Args:
            model: PyTorch CNN model.
            target_layer: Target convolutional layer (e.g. conv_head for EfficientNet).
        """
        self.model = model
        if target_layer is None:
            if hasattr(model, "get_target_layer_for_cam"):
                target_layer = model.get_target_layer_for_cam()
            elif hasattr(model, "conv_head"):
                target_layer = model.conv_head
            elif hasattr(model, "backbone") and hasattr(model.backbone, "conv_head"):
                target_layer = model.backbone.conv_head
            else:
                raise ValueError("Target layer must be provided or discoverable on model.")
        self.target_layer = target_layer

        self.activations: List[torch.Tensor] = []
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []

    def _register_hooks(self) -> None:
        self.remove_hooks()
        self.activations.clear()

        def hook_fn(module: nn.Module, inp: Tuple[torch.Tensor], output: torch.Tensor) -> None:
            self.activations.append(output)

        self.hooks.append(self.target_layer.register_forward_hook(hook_fn))

    def remove_hooks(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    @torch.no_grad()
    def generate(
        self,
        image_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Generate gradient-free heatmap from convolutional feature activations.

        Args:
            image_tensor: Tensor of shape (1, 3, H, W) or (3, H, W).
            class_idx: Kept for API compatibility with GradCAM.

        Returns:
            Normalized 2D numpy array heatmap of shape (H, W) in [0, 1].
        """
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        device = next(self.model.parameters()).device
        image_tensor = image_tensor.to(device)

        self._register_hooks()
        try:
            _ = self.model(image_tensor)

            if not self.activations:
                raise RuntimeError("No feature activations captured during forward pass.")

            feat = self.activations[0][0]  # shape (C, H', W')
            C, H_prime, W_prime = feat.shape

            # Flatten spatial dimensions
            feat_flat = feat.view(C, -1)  # shape (C, H'*W')
            feat_centered = feat_flat - feat_flat.mean(dim=1, keepdim=True)

            # Compute SVD / 1st Principal Component
            U, _, _ = torch.linalg.svd(feat_centered, full_matrices=False)
            v1 = U[:, 0]  # 1st principal component vector: shape (C,)

            # Project features onto 1st principal component
            cam = torch.matmul(v1, feat_flat).view(1, 1, H_prime, W_prime)
            cam = F.relu(cam)

            # Resize to input dimensions
            H, W = image_tensor.shape[2], image_tensor.shape[3]
            cam_resized = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
            heatmap = cam_resized.squeeze().cpu().numpy()

            # Min-Max Normalization to [0, 1]
            h_min, h_max = heatmap.min(), heatmap.max()
            if h_max > h_min:
                heatmap = (heatmap - h_min) / (h_max - h_min)
            else:
                heatmap = np.zeros_like(heatmap, dtype=np.float32)

            return heatmap.astype(np.float32)
        finally:
            self.remove_hooks()

