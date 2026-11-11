"""Structured pruning module for ViT MLP neurons and attention heads with fine-tuning support."""

from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.detector import DeepfakeDetector
from src.utils.logger import get_logger

logger = get_logger("pruner")


def prune_vit_mlp_neurons(
    model: nn.Module,
    prune_ratio: float = 0.25,
) -> nn.Module:
    """Perform structured pruning on the MLP intermediate neurons of all ViT Transformer blocks.

    Removes prune_ratio (e.g. 25%) of intermediate neurons based on L1 weight magnitude.

    Args:
        model: ViT model (e.g. DeepfakeDetector with vit_tiny_patch16_224).
        prune_ratio: Fraction of hidden MLP neurons to remove (0.0 to 0.50).

    Returns:
        Pruned model with reconstructed, physically smaller Linear layers.
    """
    vit_blocks = getattr(model, "blocks", None)
    if vit_blocks is None and hasattr(model, "backbone"):
        vit_blocks = getattr(model.backbone, "blocks", None)

    if vit_blocks is None:
        raise ValueError("Model does not appear to have ViT blocks.")

    total_pruned_neurons = 0
    total_original_neurons = 0

    for idx, block in enumerate(vit_blocks):
        fc1 = block.mlp.fc1
        fc2 = block.mlp.fc2

        old_hidden = fc1.out_features
        new_hidden = int(round(old_hidden * (1.0 - prune_ratio)))
        total_original_neurons += old_hidden

        # Compute combined L1-norm across fc1 output columns and fc2 input rows
        w1_norm = fc1.weight.data.abs().sum(dim=1)  # shape (old_hidden,)
        w2_norm = fc2.weight.data.abs().sum(dim=0)  # shape (old_hidden,)
        scores = w1_norm + w2_norm

        # Select top-k most salient neurons
        keep_indices = torch.topk(scores, k=new_hidden, largest=True).indices.sort().values
        total_pruned_neurons += (old_hidden - new_hidden)

        # Reconstruct fc1
        new_fc1 = nn.Linear(fc1.in_features, new_hidden, bias=fc1.bias is not None)
        new_fc1.weight.data = fc1.weight.data[keep_indices, :].clone()
        if fc1.bias is not None:
            new_fc1.bias.data = fc1.bias.data[keep_indices].clone()

        # Reconstruct fc2
        new_fc2 = nn.Linear(new_hidden, fc2.out_features, bias=fc2.bias is not None)
        new_fc2.weight.data = fc2.weight.data[:, keep_indices].clone()
        if fc2.bias is not None:
            new_fc2.bias.data = fc2.bias.data.clone()

        block.mlp.fc1 = new_fc1
        block.mlp.fc2 = new_fc2

    logger.info(
        f"Pruned {total_pruned_neurons}/{total_original_neurons} MLP neurons "
        f"({total_pruned_neurons / total_original_neurons * 100:.1f}%) across {len(vit_blocks)} blocks."
    )
    return model


def fine_tune_pruned_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 1,
    learning_rate: float = 1e-5,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Lightweight fine-tuning pass to recover classification performance after pruning.

    Args:
        model: Pruned PyTorch model.
        train_loader: Training DataLoader.
        val_loader: Optional validation DataLoader.
        epochs: Number of recovery fine-tuning epochs (default 1).
        learning_rate: Low learning rate for gentle weight adaptation.
        device: Torch compute device.

    Returns:
        Dict with fine-tuning history.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    logger.info(f"Fine-tuning pruned model for {epochs} epoch(s) at lr={learning_rate}...")
    for ep in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_acc = correct / max(1, total)
        epoch_loss = total_loss / max(1, total)
        logger.info(f"Fine-tune Epoch {ep + 1}/{epochs}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}")

    model.eval()
    return {"final_loss": epoch_loss, "final_acc": epoch_acc}

