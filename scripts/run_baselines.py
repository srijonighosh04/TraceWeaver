#!/usr/bin/env python3
"""CLI utility to execute traditional machine-learning baseline experiments for TraceWeaver.

Benchmarks Dummy, Logistic Regression, Random Forest, and XGBoost models on lateral-movement
detection using strict chronological temporal partitions, validation-based model selection,
and comprehensive error metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.loader import generate_synthetic_auth_events
from src.data.preprocessor import DataPreprocessor
from src.data.features import (
    CausalFeatureExtractor,
    TabularFeatureTransformer,
    extract_features_from_events,
    FEATURE_NAMES,
)
from src.data.splits import (
    ChronologicalSplitter,
    verify_chronological_leakage,
)
from src.experiments.config import BaselineExperimentConfig
from src.experiments.baseline_runner import BaselineExperimentRunner


def print_comparison_table(results_list: List[Dict[str, Any]]):
    """Print markdown and terminal comparison table of baseline models."""
    print("=" * 115)
    print(f"{'Model':<20} | {'Thresh':<6} | {'PR-AUC':<8} | {'ROC-AUC':<8} | {'Precision':<9} | {'Recall':<8} | {'F1':<8} | {'FPR':<8} | {'FN':<5} | {'Train(s)':<8}")
    print("-" * 115)
    for res in results_list:
        m_name = res["model_type"]
        th = res["chosen_threshold"]
        tm = res["test_metrics"]
        pr_auc = f"{tm['auprc']:.4f}" if not np.isnan(tm['auprc']) else "N/A"
        roc_auc = f"{tm['auroc']:.4f}" if not np.isnan(tm['auroc']) else "N/A"
        prec = f"{tm['precision']:.4f}"
        rec = f"{tm['recall']:.4f}"
        f1 = f"{tm['f1_score']:.4f}"
        fpr = f"{tm['false_positive_rate']:.4f}"
        fn = f"{tm['false_negatives']}"
        t_train = f"{res['training_time_seconds']:.2f}s"
        print(f"{m_name:<20} | {th:<6.3f} | {pr_auc:<8} | {roc_auc:<8} | {prec:<9} | {rec:<8} | {f1:<8} | {fpr:<8} | {fn:<5} | {t_train:<8}")
    print("=" * 115)


def prepare_benchmark_data(
    input_file: Optional[Path] = None,
    redteam_file: Optional[Path] = None,
    pilot: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Preprocess, split chronologically, and extract standardized features."""
    preprocessor = DataPreprocessor(filter_machine_accounts=True, deduplicate_events=True)

    if pilot or input_file is None or not input_file.exists():
        print("[*] Generating synthetic pilot fixture with injected multi-hop lateral movement...")
        rng = random.Random(42)
        users = [f"U{i}@DOM1" for i in range(1, 15)]
        computers = [f"C{i}" for i in range(1, 10)]
        auth_types = ["Kerberos", "NTLM", "Negotiate"]
        logon_types = ["Network", "Interactive", "Service"]
        orientations = ["LogOn", "LogOff"]
        results = ["Success", "Success", "Success", "Failure"]

        raw_events = []
        # 1. Benign background across 28 days
        for d in range(1, 29):
            base_t = (d - 1) * 86400
            for _ in range(100):
                t = base_t + rng.randint(1, 86390)
                u = rng.choice(users[:-2])
                src_c = rng.choice(computers)
                dst_c = rng.choice(computers)
                raw_events.append({
                    "time": t,
                    "src_u": u,
                    "dst_u": u,
                    "src_c": src_c,
                    "dst_c": dst_c,
                    "auth_type": rng.choice(auth_types),
                    "logon_type": rng.choice(logon_types),
                    "orientation": rng.choice(orientations),
                    "result": rng.choice(results),
                    "is_attack": False,
                })

        # 2. Injected multi-hop lateral movement across train, val, and test splits
        # Attacker user U99 moves across computers C1 -> C2 -> C5 -> C7
        attacker = "U99@DOM1"
        attack_days = [3, 7, 11, 16, 19, 23, 26]
        hops = ["C1", "C2", "C5", "C7"]
        for ad in attack_days:
            base_t = (ad - 1) * 86400 + 3600
            for h_idx in range(len(hops) - 1):
                hop_t = base_t + h_idx * 300
                raw_events.append({
                    "time": hop_t,
                    "src_u": attacker,
                    "dst_u": attacker,
                    "src_c": hops[h_idx],
                    "dst_c": hops[h_idx + 1],
                    "auth_type": "Kerberos",
                    "logon_type": "Network",
                    "orientation": "LogOn",
                    "result": "Success",
                    "is_attack": True,
                })

        # Sort raw events chronologically
        raw_events.sort(key=lambda x: x["time"])

        # Populate redteam_lookup
        from src.data.schema import RedTeamEvent
        for ev in raw_events:
            if ev["is_attack"]:
                preprocessor.redteam_lookup[(ev["time"], ev["src_u"], ev["src_c"], ev["dst_c"])] = RedTeamEvent(
                    time=ev["time"], user=ev["src_u"], source_computer=ev["src_c"], dest_computer=ev["dst_c"]
                )

        processed_events = []
        for idx, ev in enumerate(raw_events, start=1):
            line = f"{ev['time']},{ev['src_u']},{ev['dst_u']},{ev['src_c']},{ev['dst_c']},{ev['auth_type']},{ev['logon_type']},{ev['orientation']},{ev['result']}"
            p_ev = preprocessor.process_raw_line(idx, line, "pilot_stream")
            if p_ev is not None:
                processed_events.append(p_ev)

    else:
        if redteam_file and redteam_file.exists():
            preprocessor.load_redteam_ground_truth(redteam_file)
        processed_events = list(preprocessor.stream_preprocess(input_file))

    # Chronological partition
    splitter = ChronologicalSplitter(train_days=(1, 14), val_days=(15, 21), test_days=(22, 58))
    splits = splitter.split(processed_events)
    verify_chronological_leakage(splits)

    print(f"[*] Partitions: Train={len(splits.train_events):,}, Val={len(splits.val_events):,}, Test={len(splits.test_events):,}")

    # Feature extraction & transformer fitted strictly on train
    extractor = CausalFeatureExtractor()
    transformer = TabularFeatureTransformer()

    X_train, y_train, _ = extract_features_from_events(
        splits.train_events, extractor=extractor, transformer=transformer, fit_transformer=True
    )
    X_val, y_val, _ = extract_features_from_events(
        splits.val_events, extractor=extractor, transformer=transformer, fit_transformer=False
    )
    X_test, y_test, _ = extract_features_from_events(
        splits.test_events, extractor=extractor, transformer=transformer, fit_transformer=False
    )

    return X_train, y_train, X_val, y_val, X_test, y_test, FEATURE_NAMES


def main():
    parser = argparse.ArgumentParser(
        description="Run Traditional ML Baseline Benchmarks for TraceWeaver"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to authentication log file",
    )
    parser.add_argument(
        "--redteam",
        type=str,
        default=None,
        help="Path to redteam.txt.gz ground truth file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/baselines",
        help="Directory to save experiment outputs and metrics",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Execute small fast pilot verification",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()

    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input) if args.input else None
    redteam_path = Path(args.redteam) if args.redteam else None

    # Prepare data
    X_train, y_train, X_val, y_val, X_test, y_test, feat_names = prepare_benchmark_data(
        input_file=input_path, redteam_file=redteam_path, pilot=args.pilot
    )

    runner = BaselineExperimentRunner()
    all_results = []

    print("\n" + "=" * 72)
    print("Executing TraceWeaver Baseline Model Evaluation Suite")
    print("=" * 72)

    # 1. Baseline 1: DummyClassifier (Sanity)
    dummy_cfg = BaselineExperimentConfig(
        experiment_id="exp_01_dummy",
        model_type="dummy",
        random_seed=args.seed,
        threshold_method="optimal_f1",
        description="Stratified DummyClassifier sanity check",
    )
    print("\n[1/4] Running DummyClassifier Baseline...")
    res_dummy = runner.run_experiment(
        dummy_cfg, X_train, y_train, X_val, y_val, X_test, y_test, feat_names, output_dir
    )
    all_results.append(res_dummy)

    # 2. Baseline 2: Logistic Regression (Hyperparameter grid on C)
    print("\n[2/4] Running Logistic Regression Baseline (Tuning C on Validation Set)...")
    best_lr_score = -1.0
    best_lr_c = 1.0
    for c_candidate in [0.01, 0.1, 1.0, 10.0]:
        cand_cfg = BaselineExperimentConfig(
            experiment_id=f"lr_tune_C_{c_candidate}",
            model_type="logistic_regression",
            random_seed=args.seed,
            model_params={"C": c_candidate, "max_iter": 500},
        )
        # Quick validation evaluation
        from src.models.baselines import LogisticRegressionDetector
        m = LogisticRegressionDetector(C=c_candidate, max_iter=500, random_seed=args.seed)
        m.fit(X_train, y_train)
        val_p = m.predict_proba(X_val)
        from src.evaluation.metrics import compute_auprc
        score = compute_auprc(y_val, val_p)
        if not np.isnan(score) and score > best_lr_score:
            best_lr_score = score
            best_lr_c = c_candidate

    lr_cfg = BaselineExperimentConfig(
        experiment_id="exp_02_logistic_regression",
        model_type="logistic_regression",
        random_seed=args.seed,
        model_params={"C": best_lr_c, "max_iter": 1000},
        class_weight_strategy="balanced",
        threshold_method="optimal_f1",
        description=f"Logistic Regression with C={best_lr_c} selected via validation AUPRC",
    )
    res_lr = runner.run_experiment(
        lr_cfg, X_train, y_train, X_val, y_val, X_test, y_test, feat_names, output_dir
    )
    all_results.append(res_lr)

    # 3. Baseline 3: Random Forest (Hyperparameter grid on max_depth)
    print("\n[3/4] Running Random Forest Baseline (Tuning max_depth on Validation Set)...")
    best_rf_depth = 12
    best_rf_score = -1.0
    for depth in [6, 12]:
        from src.models.baselines import RandomForestDetector
        rf_m = RandomForestDetector(n_estimators=50, max_depth=depth, random_seed=args.seed)
        rf_m.fit(X_train, y_train)
        val_p = rf_m.predict_proba(X_val)
        from src.evaluation.metrics import compute_auprc
        score = compute_auprc(y_val, val_p)
        if not np.isnan(score) and score > best_rf_score:
            best_rf_score = score
            best_rf_depth = depth

    rf_cfg = BaselineExperimentConfig(
        experiment_id="exp_03_random_forest",
        model_type="random_forest",
        random_seed=args.seed,
        model_params={"n_estimators": 100, "max_depth": best_rf_depth},
        class_weight_strategy="balanced",
        threshold_method="optimal_f1",
        description=f"Random Forest with max_depth={best_rf_depth} selected via validation AUPRC",
    )
    res_rf = runner.run_experiment(
        rf_cfg, X_train, y_train, X_val, y_val, X_test, y_test, feat_names, output_dir
    )
    all_results.append(res_rf)

    # 4. Baseline 4: XGBoost (Hyperparameter grid on max_depth)
    print("\n[4/4] Running XGBoost Baseline (Tuning max_depth on Validation Set)...")
    best_xgb_depth = 6
    best_xgb_score = -1.0
    for depth in [4, 6]:
        from src.models.baselines import XGBoostDetector
        xgb_m = XGBoostDetector(n_estimators=50, max_depth=depth, random_seed=args.seed)
        xgb_m.fit(X_train, y_train)
        val_p = xgb_m.predict_proba(X_val)
        from src.evaluation.metrics import compute_auprc
        score = compute_auprc(y_val, val_p)
        if not np.isnan(score) and score > best_xgb_score:
            best_xgb_score = score
            best_xgb_depth = depth

    xgb_cfg = BaselineExperimentConfig(
        experiment_id="exp_04_xgboost",
        model_type="xgboost",
        random_seed=args.seed,
        model_params={"n_estimators": 100, "max_depth": best_xgb_depth, "learning_rate": 0.1},
        class_weight_strategy="scale_pos_weight",
        threshold_method="optimal_f1",
        description=f"XGBoost with max_depth={best_xgb_depth} selected via validation AUPRC",
    )
    res_xgb = runner.run_experiment(
        xgb_cfg, X_train, y_train, X_val, y_val, X_test, y_test, feat_names, output_dir
    )
    all_results.append(res_xgb)

    # Display comparison table
    print("\n" + "=" * 72)
    print("FINAL BASELINE BENCHMARK COMPARISON TABLE (TEST SET EVALUATION)")
    print("=" * 72)
    print_comparison_table(all_results)

    # Save summary JSON
    summary_path = output_dir / "baseline_summary_comparison.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[+] Full experiment logs, predictions, and metrics saved to: {output_dir}")
    print(f"[+] Summary comparison exported to: {summary_path}")


if __name__ == "__main__":
    main()
