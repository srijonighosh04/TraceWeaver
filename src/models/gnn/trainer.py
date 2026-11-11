"""Training, early stopping, and validation thresholding engine for TraceWeaver GNN models."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import psutil
import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.evaluation.metrics import (
    compute_auprc,
    compute_auroc,
    compute_comprehensive_metrics,
    select_decision_threshold,
)
from src.models.gnn.base import BaseEdgeGNN


class GNNTrainer:
    """Orchestrates GNN training, validation-based model selection, and test evaluation.

    Enforces strict zero-leakage:
    - Hyperparameters and decision threshold tau* are tuned strictly on validation split.
    - Test set is evaluated exactly once using the frozen validation threshold.
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        max_epochs: int = 30,
        patience: int = 7,
        grad_clip_norm: float = 1.0,
        threshold_method: str = "optimal_f1",
        target_recall: float = 0.95,
        device: str = "cpu",
    ):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm
        self.threshold_method = threshold_method
        self.target_recall = target_recall
        self.device = torch.device(device)

    def train_epoch(
        self,
        model: BaseEdgeGNN,
        data: Data,
        optimizer: torch.optim.Optimizer,
        criterion: nn.BCEWithLogitsLoss,
    ) -> Tuple[float, float]:
        """Execute single training epoch and return (train_loss, train_auprc)."""
        model.train()
        optimizer.zero_grad()

        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        edge_attr = data.edge_attr.to(self.device) if hasattr(data, "edge_attr") else None
        y = data.y.to(self.device)

        logits = model(x, edge_index, edge_attr)
        loss = criterion(logits, y)

        loss.backward()
        if self.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_norm)
        optimizer.step()

        probs = torch.sigmoid(logits).detach().cpu().numpy()
        y_np = y.detach().cpu().numpy()
        score = compute_auprc(y_np, probs)

        return float(loss.item()), float(score) if not np.isnan(score) else 0.0

    @torch.no_grad()
    def evaluate(
        self,
        model: BaseEdgeGNN,
        data: Data,
        criterion: Optional[nn.BCEWithLogitsLoss] = None,
    ) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
        """Evaluate model on graph data, returning (loss, auprc, auroc, y_true, probs)."""
        model.eval()
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        edge_attr = data.edge_attr.to(self.device) if hasattr(data, "edge_attr") else None
        y = data.y.to(self.device)

        logits = model(x, edge_index, edge_attr)
        loss = criterion(logits, y).item() if criterion is not None else 0.0

        probs = torch.sigmoid(logits).cpu().numpy()
        y_np = y.cpu().numpy()

        auprc = compute_auprc(y_np, probs)
        auroc = compute_auroc(y_np, probs)

        return (
            float(loss),
            float(auprc) if not np.isnan(auprc) else 0.0,
            float(auroc) if not np.isnan(auroc) else 0.5,
            y_np,
            probs,
        )

    def fit_and_evaluate(
        self,
        model: BaseEdgeGNN,
        train_data: Data,
        val_data: Data,
        test_data: Data,
        pos_weight: float = 1.0,
        model_name: str = "GNN",
    ) -> Dict[str, Any]:
        """Complete training, validation threshold selection, and test evaluation pipeline."""
        model = model.to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )

        pos_weight_tensor = torch.tensor([pos_weight], device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        best_val_score = -1.0
        best_state = None
        best_epoch = 0
        epochs_no_improve = 0
        history: List[Dict[str, float]] = []

        # Track memory and runtime
        process = psutil.Process()
        mem_before = process.memory_info().rss
        t0_train = time.perf_counter()

        for epoch in range(1, self.max_epochs + 1):
            t_epoch_start = time.perf_counter()
            train_loss, train_auprc = self.train_epoch(model, train_data, optimizer, criterion)
            val_loss, val_auprc, val_auroc, _, _ = self.evaluate(model, val_data, criterion)
            epoch_time = time.perf_counter() - t_epoch_start

            scheduler.step(val_auprc)

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_auprc": round(train_auprc, 4),
                "val_loss": round(val_loss, 4),
                "val_auprc": round(val_auprc, 4),
                "val_auroc": round(val_auroc, 4),
                "epoch_time_seconds": round(epoch_time, 3),
            })

            # Check for validation improvement
            if val_auprc > best_val_score:
                best_val_score = val_auprc
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        training_time = time.perf_counter() - t0_train
        mem_after = process.memory_info().rss
        mem_used_mb = (mem_after - mem_before) / (1024 * 1024)

        # Restore best model checkpoint
        if best_state is not None:
            model.load_state_dict(best_state)

        # 1. Validation evaluation & decision threshold selection strictly on validation data
        t0_val = time.perf_counter()
        val_loss, val_auprc, val_auroc, y_val, val_probs = self.evaluate(model, val_data, criterion)
        val_infer_time = time.perf_counter() - t0_val

        chosen_threshold = select_decision_threshold(
            y_val=y_val,
            y_val_score=val_probs,
            method=self.threshold_method,
            target_recall=self.target_recall,
        )

        val_metrics = compute_comprehensive_metrics(
            y_true=y_val,
            y_score=val_probs,
            decision_threshold=chosen_threshold,
        )

        # 2. Test evaluation using the frozen validation threshold
        t0_test = time.perf_counter()
        test_loss, test_auprc, test_auroc, y_test, test_probs = self.evaluate(model, test_data, criterion)
        test_infer_time = time.perf_counter() - t0_test

        test_metrics = compute_comprehensive_metrics(
            y_true=y_test,
            y_score=test_probs,
            decision_threshold=chosen_threshold,
        )

        num_test_edges = test_data.edge_index.size(1)
        test_throughput = num_test_edges / max(1e-6, test_infer_time)

        return {
            "model_name": model_name,
            "best_epoch": best_epoch,
            "total_epochs": len(history),
            "chosen_threshold": float(chosen_threshold),
            "threshold_selection_method": self.threshold_method,
            "training_time_seconds": round(training_time, 4),
            "memory_used_mb": round(mem_used_mb, 2),
            "val_inference_time_seconds": round(val_infer_time, 4),
            "test_inference_time_seconds": round(test_infer_time, 4),
            "test_throughput_samples_per_sec": round(test_throughput, 1),
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "history": history,
            "test_predictions": {
                "y_true": y_test.tolist(),
                "test_probs": test_probs.tolist(),
                "test_preds": (test_probs >= chosen_threshold).astype(int).tolist(),
            },
        }

