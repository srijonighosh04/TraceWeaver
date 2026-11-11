#!/usr/bin/env python3
"""Primary controlled comparison between Random Forest, XGBoost, GCN, and GAT.

Executes a unified evaluation pipeline over identical chronological partitions:
- Same prediction target (binary event-level lateral movement detection)
- Same temporal splits (Train: Days 1-14, Val: Days 15-21, Test: Days 22-28)
- Same evaluation metrics and validation-selected decision thresholds
- Detailed error breakdown and publication-quality figures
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
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import precision_recall_curve, roc_curve, auc
import torch

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessor import DataPreprocessor
from src.data.features import (
    CausalFeatureExtractor,
    TabularFeatureTransformer,
    extract_features_from_events,
    FEATURE_NAMES,
)
from src.graphs.builder import HostGraphBuilder
from src.graphs.snapshot import TemporalGraphSnapshot
from src.evaluation.metrics import (
    compute_auprc,
    compute_auroc,
    compute_comprehensive_metrics,
    select_decision_threshold,
)
from src.models.baselines import RandomForestDetector, XGBoostDetector
from src.models.gnn import (
    GCNEdgeDetector,
    GATEdgeDetector,
    GNNTrainer,
    compute_class_pos_weight,
    snapshot_to_pyg_data,
)


def generate_pilot_events(preprocessor: DataPreprocessor) -> List[Any]:
    """Generate multi-hop synthetic pilot traffic across 28 days."""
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

    raw_events.sort(key=lambda x: x["time"])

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

    return processed_events


def prepare_aligned_dataset(
    input_file: Optional[Path] = None,
    redteam_file: Optional[Path] = None,
    pilot: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Any]]:
    """Build aligned tabular matrices and graph snapshots over identical events."""
    preprocessor = DataPreprocessor(filter_machine_accounts=True, deduplicate_events=True)

    if pilot or input_file is None or not input_file.exists():
        print("[*] Generating synthetic pilot authentication stream with injected multi-hop attacks...")
        events = generate_pilot_events(preprocessor)
    else:
        if redteam_file and redteam_file.exists():
            preprocessor.load_redteam_ground_truth(redteam_file)
        events = list(preprocessor.stream_preprocess(input_file))

    t_train_end = 14 * 86400
    t_val_start = 14 * 86400 + 1
    t_val_end = 21 * 86400
    t_test_start = 21 * 86400 + 1
    t_test_end = 28 * 86400

    train_ev = [e for e in events if e.time_seconds <= t_train_end]
    val_ev = [e for e in events if t_val_start <= e.time_seconds <= t_val_end]
    test_ev = [e for e in events if t_test_start <= e.time_seconds <= t_test_end]

    print(f"[*] Chronological Partitions: Train={len(train_ev):,} | Val={len(val_ev):,} | Test={len(test_ev):,}")

    # 1. Tabular Feature Extraction (Fitted strictly on train)
    extractor = CausalFeatureExtractor()
    transformer = TabularFeatureTransformer()

    X_train, y_train, _ = extract_features_from_events(
        train_ev, extractor=extractor, transformer=transformer, fit_transformer=True
    )
    X_val, y_val, _ = extract_features_from_events(
        val_ev, extractor=extractor, transformer=transformer, fit_transformer=False
    )
    X_test, y_test, _ = extract_features_from_events(
        test_ev, extractor=extractor, transformer=transformer, fit_transformer=False
    )

    tabular_data = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": FEATURE_NAMES,
    }

    # 2. Graph Snapshot Construction
    builder = HostGraphBuilder()
    train_snap = builder.build_snapshot(train_ev, window_start=1, window_end=t_train_end, window_name="train_d1_d14")
    val_snap = builder.build_snapshot(val_ev, window_start=t_val_start, window_end=t_val_end, window_name="val_d15_d21")
    test_snap = builder.build_snapshot(test_ev, window_start=t_test_start, window_end=t_test_end, window_name="test_d22_d28")

    train_pyg = snapshot_to_pyg_data(train_snap)
    val_pyg = snapshot_to_pyg_data(val_snap)
    test_pyg = snapshot_to_pyg_data(test_snap)

    graph_data = {
        "train": train_pyg,
        "val": val_pyg,
        "test": test_pyg,
        "pos_weight": compute_class_pos_weight(train_pyg.y),
    }

    # Alignment verification: exact 1:1 match of test examples
    assert len(X_test) == test_pyg.edge_index.size(1), "Tabular test size != Graph test edge count"
    assert np.array_equal(y_test, test_pyg.y.numpy()), "Tabular test labels != Graph test edge labels"
    print(f"[+] Verified 1:1 event alignment across tabular and graph test representations ({len(test_ev)} events).")

    return tabular_data, graph_data, test_ev


def train_and_eval_tabular(
    model_name: str,
    model: Any,
    tabular_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Train tabular baseline, select threshold on validation, and evaluate on test set."""
    process = psutil.Process()
    mem_before = process.memory_info().rss
    t0_train = time.perf_counter()

    model.fit(tabular_data["X_train"], tabular_data["y_train"])
    train_time = time.perf_counter() - t0_train
    mem_after = process.memory_info().rss
    mem_mb = (mem_after - mem_before) / (1024 * 1024)

    # Validation threshold tuning
    val_probs = model.predict_proba(tabular_data["X_val"])
    chosen_threshold = select_decision_threshold(
        y_val=tabular_data["y_val"],
        y_val_score=val_probs,
        method="optimal_f1",
        target_recall=0.95,
    )

    # Test evaluation
    t0_test = time.perf_counter()
    test_probs = model.predict_proba(tabular_data["X_test"])
    test_time = time.perf_counter() - t0_test
    test_throughput = len(tabular_data["X_test"]) / max(1e-6, test_time)

    test_metrics = compute_comprehensive_metrics(
        y_true=tabular_data["y_test"],
        y_score=test_probs,
        decision_threshold=chosen_threshold,
    )

    return {
        "model_name": model_name,
        "chosen_threshold": float(chosen_threshold),
        "train_time_sec": round(train_time, 4),
        "memory_mb": round(max(0.1, mem_mb), 2),
        "test_throughput": round(test_throughput, 1),
        "test_probs": test_probs,
        "test_preds": (test_probs >= chosen_threshold).astype(int),
        "metrics": test_metrics,
    }


def generate_comparison_figures(
    results: Dict[str, Dict[str, Any]],
    y_test: np.ndarray,
    output_dir: Path,
):
    """Generate reproducible publication-quality figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "Random Forest": "#2b5c8f",
        "XGBoost": "#d95f02",
        "GCN": "#7570b3",
        "GAT": "#1b9e77",
    }
    line_styles = {
        "Random Forest": "--",
        "XGBoost": "-.",
        "GCN": ":",
        "GAT": "-",
    }

    # 1. Figure 1: Precision-Recall Curves
    plt.figure(figsize=(8, 6))
    prevalence = np.mean(y_test)
    plt.axhline(
        y=prevalence,
        color="grey",
        linestyle=":",
        label=f"Class Prevalence ({prevalence*100:.2f}%)",
    )

    for m_name, res in results.items():
        precision, recall, _ = precision_recall_curve(y_test, res["test_probs"])
        score = res["metrics"]["auprc"]
        label = f"{m_name} (AUPRC = {score:.4f})"
        plt.plot(recall, precision, label=label, color=colors[m_name], linestyle=line_styles[m_name], linewidth=2.2)

    plt.title("Primary Controlled Comparison: Precision-Recall Curves (Test Set)", fontsize=13, fontweight="bold")
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.xlim([0.0, 1.05])
    plt.ylim([0.0, 1.05])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    pr_fig_path = output_dir / "pr_curves_comparison.png"
    plt.savefig(pr_fig_path, dpi=300)
    plt.close()
    print(f"[+] Saved PR curve figure: {pr_fig_path}")

    # 2. Figure 2: ROC Curves
    plt.figure(figsize=(8, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Chance (AUROC = 0.5000)")

    for m_name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["test_probs"])
        score = res["metrics"]["auroc"]
        label = f"{m_name} (AUROC = {score:.4f})"
        plt.plot(fpr, tpr, label=label, color=colors[m_name], linestyle=line_styles[m_name], linewidth=2.2)

    plt.title("Primary Controlled Comparison: Receiver Operating Characteristic (ROC)", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.xlim([-0.02, 1.02])
    plt.ylim([0.0, 1.05])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    roc_fig_path = output_dir / "roc_curves_comparison.png"
    plt.savefig(roc_fig_path, dpi=300)
    plt.close()
    print(f"[+] Saved ROC curve figure: {roc_fig_path}")

    # 3. Figure 3: Error & Detection Breakdown
    plt.figure(figsize=(10, 5))
    model_names = list(results.keys())
    tps = [results[m]["metrics"]["true_positives"] for m in model_names]
    fps = [results[m]["metrics"]["false_positives"] for m in model_names]
    fns = [results[m]["metrics"]["false_negatives"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.25

    plt.bar(x - width, tps, width, label="True Positives (Detected Attacks)", color="#2ca02c")
    plt.bar(x, fps, width, label="False Positives (Benign False Alarms)", color="#d62728")
    plt.bar(x + width, fns, width, label="False Negatives (Missed Attacks)", color="#ff7f0e")

    plt.xticks(x, model_names, fontsize=11, fontweight="bold")
    plt.ylabel("Event Count", fontsize=11)
    plt.title("Confusion Matrix Quantities on Test Split (6 True Attacks / 700 Benign)", fontsize=13, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    err_fig_path = output_dir / "error_distribution_breakdown.png"
    plt.savefig(err_fig_path, dpi=300)
    plt.close()
    print(f"[+] Saved error breakdown figure: {err_fig_path}")

    # 4. Figure 4: Operational Trade-offs (FPR vs Recall)
    plt.figure(figsize=(8, 6))
    for m_name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["test_probs"])
        plt.plot(tpr, fpr, label=m_name, color=colors[m_name], linestyle=line_styles[m_name], linewidth=2.2)

    plt.title("Operational Security Trade-off: False Positive Rate vs. Recall", fontsize=13, fontweight="bold")
    plt.xlabel("Recall Target (Detection Coverage)", fontsize=11)
    plt.ylabel("False Positive Rate (SOC Alert Burden)", fontsize=11)
    plt.yscale("log")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend(loc="upper left", fontsize=10)
    plt.tight_layout()
    op_fig_path = output_dir / "operational_tradeoffs_recall_fpr.png"
    plt.savefig(op_fig_path, dpi=300)
    plt.close()
    print(f"[+] Saved operational trade-offs figure: {op_fig_path}")


def analyze_errors_and_disagreements(
    results: Dict[str, Dict[str, Any]],
    y_test: np.ndarray,
    test_events: List[Any],
) -> Dict[str, Any]:
    """Identify intersections of errors, unique detections, and pairwise agreement."""
    rf_preds = results["Random Forest"]["test_preds"]
    xgb_preds = results["XGBoost"]["test_preds"]
    gcn_preds = results["GCN"]["test_preds"]
    gat_preds = results["GAT"]["test_preds"]

    is_attack = y_test > 0.5
    is_benign = y_test <= 0.5

    # 1. Missed by all models
    missed_by_all_mask = is_attack & (rf_preds == 0) & (xgb_preds == 0) & (gcn_preds == 0) & (gat_preds == 0)
    missed_by_all_indices = np.where(missed_by_all_mask)[0].tolist()

    # 2. Detected only by graph models
    graph_detected = (gcn_preds == 1) | (gat_preds == 1)
    tabular_detected = (rf_preds == 1) | (xgb_preds == 1)
    detected_only_graph_mask = is_attack & graph_detected & (~tabular_detected)
    detected_only_graph_indices = np.where(detected_only_graph_mask)[0].tolist()

    # 3. Detected only by tabular models
    detected_only_tabular_mask = is_attack & tabular_detected & (~graph_detected)
    detected_only_tabular_indices = np.where(detected_only_tabular_mask)[0].tolist()

    # 4. Detected by both paradigms
    detected_by_both_mask = is_attack & graph_detected & tabular_detected
    detected_by_both_indices = np.where(detected_by_both_mask)[0].tolist()

    # 5. Unique false positives per model
    unique_fp_rf = np.where(is_benign & (rf_preds == 1) & (xgb_preds == 0) & (gcn_preds == 0) & (gat_preds == 0))[0].tolist()
    unique_fp_xgb = np.where(is_benign & (rf_preds == 0) & (xgb_preds == 1) & (gcn_preds == 0) & (gat_preds == 0))[0].tolist()
    unique_fp_gcn = np.where(is_benign & (rf_preds == 0) & (xgb_preds == 0) & (gcn_preds == 1) & (gat_preds == 0))[0].tolist()
    unique_fp_gat = np.where(is_benign & (rf_preds == 0) & (xgb_preds == 0) & (gcn_preds == 0) & (gat_preds == 1))[0].tolist()

    # Pairwise probability correlation (Pearson)
    models = list(results.keys())
    corr_matrix = {}
    for m1 in models:
        corr_matrix[m1] = {}
        for m2 in models:
            c = float(np.corrcoef(results[m1]["test_probs"], results[m2]["test_probs"])[0, 1])
            corr_matrix[m1][m2] = round(c, 4)

    return {
        "total_test_events": len(y_test),
        "total_true_attacks": int(np.sum(is_attack)),
        "missed_by_all_count": len(missed_by_all_indices),
        "missed_by_all_indices": missed_by_all_indices,
        "detected_only_by_graph_count": len(detected_only_graph_indices),
        "detected_only_by_graph_indices": detected_only_graph_indices,
        "detected_only_by_tabular_count": len(detected_only_tabular_indices),
        "detected_only_by_tabular_indices": detected_only_tabular_indices,
        "detected_by_both_count": len(detected_by_both_indices),
        "detected_by_both_indices": detected_by_both_indices,
        "unique_false_positives": {
            "Random Forest": len(unique_fp_rf),
            "XGBoost": len(unique_fp_xgb),
            "GCN": len(unique_fp_gcn),
            "GAT": len(unique_fp_gat),
        },
        "pairwise_prediction_correlation": corr_matrix,
    }


def main():
    parser = argparse.ArgumentParser(description="Primary Controlled Comparison: RF vs XGBoost vs GCN vs GAT")
    parser.add_argument("--input", type=str, default=None, help="Path to auth file")
    parser.add_argument("--redteam", type=str, default=None, help="Path to red team file")
    parser.add_argument("--pilot", action="store_true", help="Run pilot benchmark")
    parser.add_argument("--epochs", type=int, default=20, help="GNN training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="results/aggregated", help="Results directory")
    parser.add_argument("--figures-dir", type=str, default="figures", help="Figures directory")

    args = parser.parse_args()

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = project_root / args.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input) if args.input else None
    redteam_path = Path(args.redteam) if args.redteam else None

    # 1. Prepare aligned data
    tabular_data, graph_data, test_events = prepare_aligned_dataset(
        input_file=input_path, redteam_file=redteam_path, pilot=args.pilot
    )

    y_test = tabular_data["y_test"]
    results: Dict[str, Dict[str, Any]] = {}

    print("\n" + "=" * 90)
    print("Executing Primary Controlled Benchmark: Random Forest | XGBoost | GCN | GAT")
    print("=" * 90)

    # 2. Model 1: Random Forest
    print("\n[1/4] Training Random Forest Baseline...")
    rf_model = RandomForestDetector(n_estimators=100, max_depth=6, class_weight="balanced", random_seed=args.seed)
    res_rf = train_and_eval_tabular("Random Forest", rf_model, tabular_data)
    results["Random Forest"] = res_rf

    # 3. Model 2: XGBoost
    print("\n[2/4] Training XGBoost Baseline...")
    pos_ratio = float((len(tabular_data["y_train"]) - np.sum(tabular_data["y_train"])) / max(1, np.sum(tabular_data["y_train"])))
    xgb_model = XGBoostDetector(n_estimators=100, max_depth=4, learning_rate=0.1, scale_pos_weight=pos_ratio, random_seed=args.seed)
    res_xgb = train_and_eval_tabular("XGBoost", xgb_model, tabular_data)
    results["XGBoost"] = res_xgb

    # 4. GNN Trainer
    trainer = GNNTrainer(
        learning_rate=0.005,
        weight_decay=1e-4,
        max_epochs=args.epochs,
        patience=5,
        device="cpu",
    )

    # 5. Model 3: GCN
    print("\n[3/4] Training Graph Convolutional Network (GCN)...")
    in_node_dim = graph_data["train"].x.size(1)
    in_edge_dim = graph_data["train"].edge_attr.size(1)

    gcn_model = GCNEdgeDetector(
        in_node_dim=in_node_dim,
        in_edge_dim=in_edge_dim,
        hidden_dim=64,
        out_node_dim=32,
        num_layers=2,
    )
    res_gcn_raw = trainer.fit_and_evaluate(
        model=gcn_model,
        train_data=graph_data["train"],
        val_data=graph_data["val"],
        test_data=graph_data["test"],
        pos_weight=graph_data["pos_weight"],
        model_name="GCN",
    )
    results["GCN"] = {
        "model_name": "GCN",
        "chosen_threshold": res_gcn_raw["chosen_threshold"],
        "train_time_sec": res_gcn_raw["training_time_seconds"],
        "memory_mb": res_gcn_raw["memory_used_mb"],
        "test_throughput": res_gcn_raw["test_throughput_samples_per_sec"],
        "test_probs": np.array(res_gcn_raw["test_predictions"]["test_probs"]),
        "test_preds": np.array(res_gcn_raw["test_predictions"]["test_preds"]),
        "metrics": res_gcn_raw["test_metrics"],
    }

    # 6. Model 4: GAT
    print("\n[4/4] Training Graph Attention Network (GAT)...")
    gat_model = GATEdgeDetector(
        in_node_dim=in_node_dim,
        in_edge_dim=in_edge_dim,
        hidden_dim=64,
        out_node_dim=32,
        num_heads=4,
    )
    res_gat_raw = trainer.fit_and_evaluate(
        model=gat_model,
        train_data=graph_data["train"],
        val_data=graph_data["val"],
        test_data=graph_data["test"],
        pos_weight=graph_data["pos_weight"],
        model_name="GAT",
    )
    results["GAT"] = {
        "model_name": "GAT",
        "chosen_threshold": res_gat_raw["chosen_threshold"],
        "train_time_sec": res_gat_raw["training_time_seconds"],
        "memory_mb": res_gat_raw["memory_used_mb"],
        "test_throughput": res_gat_raw["test_throughput_samples_per_sec"],
        "test_probs": np.array(res_gat_raw["test_predictions"]["test_probs"]),
        "test_preds": np.array(res_gat_raw["test_predictions"]["test_preds"]),
        "metrics": res_gat_raw["test_metrics"],
    }

    # 7. Print terminal summary table
    print("\n" + "=" * 125)
    print(f"{'Model':<15} | {'Thresh':<6} | {'PR-AUC':<8} | {'ROC-AUC':<8} | {'Precision':<9} | {'Recall':<8} | {'F1':<8} | {'FPR':<8} | {'FN':<4} | {'Train(s)':<8} | {'Mem(MB)':<7}")
    print("-" * 125)
    for m_name, res in results.items():
        tm = res["metrics"]
        pr = f"{tm['auprc']:.4f}"
        roc = f"{tm['auroc']:.4f}"
        p = f"{tm['precision']:.4f}"
        r = f"{tm['recall']:.4f}"
        f1 = f"{tm['f1_score']:.4f}"
        fpr = f"{tm['false_positive_rate']:.4f}"
        fn = f"{tm['false_negatives']}"
        t_tr = f"{res['train_time_sec']:.2f}s"
        mem = f"{res['memory_mb']:.1f}MB"
        print(f"{m_name:<15} | {res['chosen_threshold']:<6.3f} | {pr:<8} | {roc:<8} | {p:<9} | {r:<8} | {f1:<8} | {fpr:<8} | {fn:<4} | {t_tr:<8} | {mem:<7}")
    print("=" * 125)

    # 8. Export Model Comparison CSV
    csv_rows = []
    for m_name, res in results.items():
        m = res["metrics"]
        csv_rows.append({
            "model": m_name,
            "chosen_threshold": res["chosen_threshold"],
            "auprc": round(m["auprc"], 4),
            "auroc": round(m["auroc"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1_score": round(m["f1_score"], 4),
            "false_positive_rate": round(m["false_positive_rate"], 4),
            "false_negatives": m["false_negatives"],
            "true_positives": m["true_positives"],
            "false_positives": m["false_positives"],
            "true_negatives": m["true_negatives"],
            "train_time_sec": res["train_time_sec"],
            "test_throughput": res["test_throughput"],
            "memory_mb": res["memory_mb"],
            "precision_at_10": m.get("precision_at_10", 0.0),
            "recall_at_10": m.get("recall_at_10", 0.0),
            "precision_at_50": m.get("precision_at_50", 0.0),
            "recall_at_50": m.get("recall_at_50", 0.0),
            "fpr_at_90_recall": m.get("fpr_at_90_recall", 0.0),
            "fpr_at_95_recall": m.get("fpr_at_95_recall", 0.0),
        })

    df_comp = pd.DataFrame(csv_rows)
    csv_path = output_dir / "model_comparison.csv"
    df_comp.to_csv(csv_path, index=False)
    print(f"\n[+] Exported comparison CSV: {csv_path}")

    # 9. Export Per-Example Predictions CSV
    pred_rows = []
    for i, ev in enumerate(test_events):
        pred_rows.append({
            "example_index": i,
            "record_id": ev.record_id,
            "time_seconds": ev.time_seconds,
            "day": ev.day,
            "source_user": ev.source_user,
            "source_computer": ev.source_computer,
            "dest_computer": ev.dest_computer,
            "is_cross_host": ev.is_cross_host,
            "ground_truth_y": int(y_test[i]),
            "rf_prob": round(float(results["Random Forest"]["test_probs"][i]), 5),
            "rf_pred": int(results["Random Forest"]["test_preds"][i]),
            "xgb_prob": round(float(results["XGBoost"]["test_probs"][i]), 5),
            "xgb_pred": int(results["XGBoost"]["test_preds"][i]),
            "gcn_prob": round(float(results["GCN"]["test_probs"][i]), 5),
            "gcn_pred": int(results["GCN"]["test_preds"][i]),
            "gat_prob": round(float(results["GAT"]["test_probs"][i]), 5),
            "gat_pred": int(results["GAT"]["test_preds"][i]),
        })

    df_preds = pd.DataFrame(pred_rows)
    preds_csv_path = output_dir / "per_example_predictions.csv"
    df_preds.to_csv(preds_csv_path, index=False)
    print(f"[+] Exported per-example predictions: {preds_csv_path}")

    # 10. Perform Detailed Error and Disagreement Analysis
    error_analysis = analyze_errors_and_disagreements(results, y_test, test_events)
    err_json_path = output_dir / "error_analysis.json"
    with open(err_json_path, "w", encoding="utf-8") as f:
        json.dump(error_analysis, f, indent=2)
    print(f"[+] Exported error analysis: {err_json_path}")

    # 11. Save Summary JSON
    summary_json_path = output_dir / "summary_metrics.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(csv_rows, f, indent=2)

    # 12. Generate publication figures
    generate_comparison_figures(results, y_test, figures_dir)
    print("\n[+] Primary controlled comparison execution complete.")


if __name__ == "__main__":
    main()
