"""Experiment execution engine for baseline machine learning models in TraceWeaver."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.evaluation.metrics import (
    compute_comprehensive_metrics,
    select_decision_threshold,
)
from src.experiments.config import BaselineExperimentConfig
from src.models.base import BaseDetector
from src.models.baselines import (
    DummyDetector,
    LogisticRegressionDetector,
    RandomForestDetector,
    XGBoostDetector,
)


def instantiate_detector(config: BaselineExperimentConfig, pos_weight: float = 1.0) -> BaseDetector:
    """Factory creating detector instance from configuration."""
    m_type = config.model_type.lower()
    seed = config.random_seed
    p = dict(config.model_params)

    if m_type == "dummy":
        strategy = p.get("strategy", "stratified")
        return DummyDetector(strategy=strategy, random_seed=seed, params=p)

    elif m_type == "logistic_regression":
        c_val = p.get("C", 1.0)
        c_weight = "balanced" if config.class_weight_strategy == "balanced" else None
        max_iter = p.get("max_iter", 1000)
        return LogisticRegressionDetector(C=c_val, class_weight=c_weight, max_iter=max_iter, random_seed=seed, params=p)

    elif m_type == "random_forest":
        n_est = p.get("n_estimators", 100)
        max_d = p.get("max_depth", 12)
        c_weight = "balanced" if config.class_weight_strategy == "balanced" else None
        return RandomForestDetector(n_estimators=n_est, max_depth=max_d, class_weight=c_weight, random_seed=seed, params=p)

    elif m_type == "xgboost":
        n_est = p.get("n_estimators", 100)
        max_d = p.get("max_depth", 6)
        lr = p.get("learning_rate", 0.1)
        scale_pos = pos_weight if config.class_weight_strategy in ["scale_pos_weight", "balanced"] else 1.0
        return XGBoostDetector(
            n_estimators=n_est,
            max_depth=max_d,
            learning_rate=lr,
            scale_pos_weight=scale_pos,
            random_seed=seed,
            params=p,
        )

    else:
        raise ValueError(f"Unsupported model_type: {config.model_type}")


class BaselineExperimentRunner:
    """Executes baseline model training, validation-based threshold tuning, and test evaluation."""

    def run_experiment(
        self,
        config: BaselineExperimentConfig,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: List[str],
        output_dir: str | Path,
    ) -> Dict[str, Any]:
        """Execute complete lifecycle of an experiment run.

        1. Instantiates detector.
        2. Fits detector on (X_train, y_train) and records training runtime.
        3. Generates validation predictions and selects decision threshold on validation set strictly.
        4. Evaluates on test set using the chosen validation threshold and records inference runtime.
        5. Computes comprehensive classification and ranking metrics.
        6. Extracts feature importances if supported.
        7. Serializes configurations, predictions, metrics, and runtime statistics.
        """
        out_dir = Path(output_dir) / config.experiment_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Compute positive class ratio for class weighting
        pos_count = int(np.sum(y_train > 0.5))
        neg_count = int(len(y_train) - pos_count)
        pos_weight = float(neg_count / max(1, pos_count))

        detector = instantiate_detector(config, pos_weight=pos_weight)

        # 2. Train model and measure training runtime
        t0_train = time.perf_counter()
        detector.fit(X_train, y_train)
        training_time = time.perf_counter() - t0_train

        # 3. Validation evaluation and threshold selection (TEST SET IS UNTOUCHED)
        t0_val = time.perf_counter()
        val_probs = detector.predict_proba(X_val)
        val_infer_time = time.perf_counter() - t0_val

        chosen_threshold = select_decision_threshold(
            y_val=y_val,
            y_val_score=val_probs,
            method=config.threshold_method,
            target_recall=config.target_recall,
        )

        val_metrics = compute_comprehensive_metrics(
            y_true=y_val,
            y_score=val_probs,
            decision_threshold=chosen_threshold,
        )

        # 4. Test evaluation using the validation-selected threshold
        t0_test = time.perf_counter()
        test_probs = detector.predict_proba(X_test)
        test_infer_time = time.perf_counter() - t0_test

        test_metrics = compute_comprehensive_metrics(
            y_true=y_test,
            y_score=test_probs,
            decision_threshold=chosen_threshold,
        )

        # 5. Extract feature importances if available
        feature_importance = {}
        if hasattr(detector, "get_feature_importance"):
            try:
                feature_importance = detector.get_feature_importance(feature_names)
            except Exception:
                feature_importance = {}

        # 6. Assemble complete results
        results = {
            "experiment_id": config.experiment_id,
            "model_type": config.model_type,
            "config": config.to_dict(),
            "chosen_threshold": float(chosen_threshold),
            "threshold_selection_method": config.threshold_method,
            "training_time_seconds": round(training_time, 4),
            "val_inference_time_seconds": round(val_infer_time, 4),
            "test_inference_time_seconds": round(test_infer_time, 4),
            "test_throughput_samples_per_sec": round(len(X_test) / max(1e-6, test_infer_time), 1),
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "feature_importance": feature_importance,
        }

        # 7. Save artifacts to disk
        # Config
        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config.to_dict(), f, indent=2)

        # Metrics
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        # Predictions (npz)
        np.savez_compressed(
            out_dir / "predictions.npz",
            y_test=y_test,
            test_probs=test_probs,
            test_preds=(test_probs >= chosen_threshold).astype(int),
            y_val=y_val,
            val_probs=val_probs,
        )

        # Feature importance
        if feature_importance:
            with open(out_dir / "feature_importance.json", "w", encoding="utf-8") as f:
                json.dump(feature_importance, f, indent=2)

        # Runtime stats
        runtime_stats = {
            "training_time_sec": training_time,
            "test_infer_time_sec": test_infer_time,
            "test_samples": len(X_test),
            "test_samples_per_sec": len(X_test) / max(1e-6, test_infer_time),
        }
        with open(out_dir / "runtime_stats.json", "w", encoding="utf-8") as f:
            json.dump(runtime_stats, f, indent=2)

        return results

