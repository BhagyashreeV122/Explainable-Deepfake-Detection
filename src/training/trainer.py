"""Training loop manager with warmup + cosine LR, early stopping, label smoothing,
class-balanced sampling, and separate learning rates for CNN vs ViT backbones.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.evaluation.metrics import compute_metrics
from src.utils.logger import get_logger
from src.utils.visualize import plot_training_curves

logger = get_logger("trainer")


# ---------------------------------------------------------------------------
# Sampler factory
# ---------------------------------------------------------------------------

def make_balanced_sampler(labels: List[int]) -> WeightedRandomSampler:
    """Return a WeightedRandomSampler that over/under-samples to balance classes."""
    import numpy as np
    labels_arr = np.asarray(labels)
    class_counts = np.bincount(labels_arr)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels_arr]
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(labels_arr),
        replacement=True,
    )
    return sampler


# ---------------------------------------------------------------------------
# LR schedule: linear warmup then CosineAnnealing
# ---------------------------------------------------------------------------

def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    min_lr: float,
    base_lr: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warmup for `warmup_epochs` then cosine decay to `min_lr`."""

    def warmup_lambda(current_epoch: int) -> float:
        if current_epoch < warmup_epochs:
            return float(current_epoch + 1) / float(max(1, warmup_epochs))
        return 1.0  # will be handled by CosineAnnealingLR

    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_epochs - warmup_epochs),
        eta_min=min_lr,
    )
    # SequentialLR switches schedulers after warmup_epochs milestones
    combined = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )
    return combined


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Trainer with warmup+cosine LR, label smoothing, early stopping on val AUC,
    class-balanced sampling, and separate learning rates for ViT vs CNN."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: torch.device,
        model_name: str = "efficientnet_b0",
        checkpoint_name: Optional[str] = None,
        *,
        train_labels: Optional[List[int]] = None,
    ) -> None:
        """
        Args:
            model: PyTorch model.
            train_loader: DataLoader for training (may be replaced with balanced sampler if
                          train_labels is supplied).
            val_loader: DataLoader for validation.
            config: Full experiment configuration dictionary.
            device: Compute device.
            model_name: Architecture name.
            checkpoint_name: Override filename for saved best checkpoint.
            train_labels: Optional flat list of integer labels; if provided a
                          WeightedRandomSampler is used for class-balanced training.
        """
        self.model = model.to(device)
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.model_name = model_name

        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 10)
        self.min_lr = float(train_cfg.get("min_lr", 1e-6))
        self.weight_decay = float(train_cfg.get("weight_decay", 1e-4))
        self.warmup_epochs = int(train_cfg.get("warmup_epochs", 2))
        self.patience = int(train_cfg.get("early_stopping_patience", 5))
        label_smoothing = float(train_cfg.get("label_smoothing", 0.05))

        # Separate LRs for ViT vs CNN
        is_vit = "vit" in model_name.lower()
        base_lr = float(train_cfg.get("lr_vit" if is_vit else "lr_cnn",
                                      train_cfg.get("learning_rate", 3e-4)))
        logger.info(f"[{model_name}] base_lr={base_lr:.2e}, warmup={self.warmup_epochs}ep, "
                    f"patience={self.patience}, label_smoothing={label_smoothing}")

        # AMP
        self.use_amp = (
            train_cfg.get("mixed_precision", True)
            and device.type == "cuda"
            and torch.cuda.is_available()
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=base_lr,
            weight_decay=self.weight_decay,
        )

        # Class-balanced sampler (replaces shuffle=True in DataLoader)
        if train_labels is not None:
            sampler = make_balanced_sampler(train_labels)
            self.train_loader = DataLoader(
                train_loader.dataset,
                batch_size=train_loader.batch_size,
                sampler=sampler,
                num_workers=train_loader.num_workers,
                pin_memory=train_loader.pin_memory,
            )
            logger.info(f"[{model_name}] WeightedRandomSampler enabled for class balance.")
        else:
            self.train_loader = train_loader

        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            warmup_epochs=self.warmup_epochs,
            total_epochs=self.epochs,
            min_lr=self.min_lr,
            base_lr=base_lr,
        )

        # Paths
        outputs_cfg = config.get("outputs", {})
        self.checkpoint_dir = Path(outputs_cfg.get("checkpoint_dir", "outputs/checkpoints"))
        self.log_dir = Path(outputs_cfg.get("log_dir", "outputs/logs"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.history: List[Dict[str, Any]] = []
        self.best_val_auc = -1.0
        self._no_improve = 0  # epochs without AUC improvement

        ckpt_file = checkpoint_name or f"best_{model_name}.pt"
        self.best_checkpoint_path = self.checkpoint_dir / ckpt_file
        self.legacy_checkpoint_path = self.checkpoint_dir / "best_model.pt"

    # ------------------------------------------------------------------
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """Train for one epoch; return (loss, accuracy)."""
        self.model.train()
        total_loss = total_correct = total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.epochs} [Train]", leave=False)
        for images, labels, _ in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            _, preds = torch.max(outputs, 1)
            total_correct += (preds == labels).sum().item()
            total += bs
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{total_correct / total:.4f}"})

        return total_loss / total, total_correct / total

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, loader: DataLoader, desc: str = "Val") -> Dict[str, Any]:
        """Full evaluation pass returning all metrics including balanced_accuracy."""
        self.model.eval()
        total_loss = total = 0
        all_labels: List[int] = []
        all_probs: List[float] = []

        for images, labels, _ in tqdm(loader, desc=desc, leave=False):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            bs = labels.size(0)
            total_loss += loss.item() * bs
            total += bs
            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

        metrics = compute_metrics(all_labels, all_probs)
        metrics["loss"] = total_loss / max(total, 1)
        return metrics

    # ------------------------------------------------------------------
    def fit(self) -> Dict[str, Any]:
        """Full training loop with warmup, cosine decay, and early stopping on val AUC."""
        logger.info(
            f"[{self.model_name}] Training on {self.device} | "
            f"epochs={self.epochs} | AMP={self.use_amp}"
        )

        train_losses, val_losses = [], []
        train_accs, val_accs, val_aucs = [], [], []

        for epoch in range(1, self.epochs + 1):
            current_lr = self.optimizer.param_groups[0]["lr"]
            train_loss, train_acc = self.train_epoch(epoch)
            val_metrics = self.evaluate(self.val_loader, desc=f"Epoch {epoch}/{self.epochs} [Val]")

            val_loss = val_metrics["loss"]
            val_acc = val_metrics["accuracy"]
            val_auc = val_metrics["auc"]
            val_bal_acc = val_metrics.get("balanced_accuracy", val_acc)
            val_f1 = val_metrics["f1"]

            self.scheduler.step()

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            val_aucs.append(val_auc)

            epoch_record = {
                "epoch": epoch,
                "model": self.model_name,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_balanced_acc": val_bal_acc,
                "val_auc": val_auc,
                "val_f1": val_f1,
            }
            self.history.append(epoch_record)

            logger.info(
                f"[{self.model_name}] E{epoch:02d}/{self.epochs} LR={current_lr:.2e} | "
                f"TrLoss={train_loss:.4f} TrAcc={train_acc:.4f} | "
                f"ValLoss={val_loss:.4f} ValAcc={val_acc:.4f} "
                f"ValBalAcc={val_bal_acc:.4f} ValAUC={val_auc:.4f} ValF1={val_f1:.4f}"
            )

            # --- Checkpoint on best val AUC ---
            if val_auc > self.best_val_auc:
                self.best_val_auc = val_auc
                self._no_improve = 0
                payload = {
                    "epoch": epoch,
                    "model_name": self.model_name,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "best_val_auc": self.best_val_auc,
                    "config": self.config,
                }
                torch.save(payload, self.best_checkpoint_path)
                if "efficientnet" in self.model_name:
                    torch.save(payload, self.legacy_checkpoint_path)
                logger.info(
                    f"[*] New best checkpoint saved "
                    f"(Val AUC={val_auc:.4f}) -> {self.best_checkpoint_path}"
                )
            else:
                self._no_improve += 1
                logger.info(
                    f"[{self.model_name}] No AUC improvement for {self._no_improve}/{self.patience} epochs."
                )

            # --- Early stopping ---
            if self._no_improve >= self.patience:
                logger.info(
                    f"[{self.model_name}] Early stopping triggered after {epoch} epochs "
                    f"(best val AUC={self.best_val_auc:.4f})."
                )
                break

        # --- Save history ---
        history_csv = self.log_dir / f"training_history_{self.model_name}.csv"
        pd.DataFrame(self.history).to_csv(history_csv, index=False)
        logger.info(f"Training history saved to {history_csv}")

        # --- Save training curves ---
        curves_png = self.log_dir / f"curves_{self.model_name}.png"
        plot_training_curves(train_losses, val_losses, train_accs, val_accs, str(curves_png))

        # --- Save AUC curve ---
        auc_csv = self.log_dir / f"val_auc_curve_{self.model_name}.csv"
        pd.DataFrame({"epoch": range(1, len(val_aucs) + 1), "val_auc": val_aucs}).to_csv(
            auc_csv, index=False
        )
        logger.info(f"Val AUC curve saved to {auc_csv}")

        return {
            "model_name": self.model_name,
            "best_val_auc": self.best_val_auc,
            "best_checkpoint": str(self.best_checkpoint_path),
            "history": self.history,
        }
