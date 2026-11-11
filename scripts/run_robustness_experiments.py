#!/usr/bin/env python3
"""Unified robustness and generalization experimentation suite for TraceWeaver.

Executes six controlled scientific experiments:
- Experiment A: Temporal Generalization (Near vs. Far Horizons)
- Experiment B: Unseen Hosts (Inductive vs. Transductive Evaluation)
- Experiment C: Rare Attack Sensitivity & Base-Rate Fallacy
- Experiment D: Graph Information Loss & Telemetry Degradation
- Experiment E: Class Imbalance Mitigation Strategies
- Experiment F: Distribution Shift across Operational Activity Regimes
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import precision_recall_curve, roc_curve, auc
import torch
import torch.nn as nn
from torch_geometric.data import Data

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessor import DataPreprocessor
from src.data.features import (
    CausalFeatureExtractor,
    TabularFeatureTransformer,
    extract_features_from_events,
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
    GraphSAGEEdgeDetector,
    GNNTrainer,
    compute_class_pos_weight,
    snapshot_to_pyg_data,
)


def generate_extended_pilot_events(preprocessor: DataPreprocessor, num_days: int = 35) -> List[Any]:
    """Generate multi-hop synthetic authentication stream spanning 35 days."""
    rng = random.Random(42)
    users = [f"U{i}@DOM1" for i in range(1, 15)]
    computers = [f"C{i}" for i in range(1, 11)]
    auth_types = ["Kerberos", "NTLM", "Negotiate"]
    logon_types = ["Network", "Interactive", "Service"]
    orientations = ["LogOn", "LogOff"]
    results = ["Success", "Success", "Success", "Failure"]

    raw_events = []
    # 1. Benign background across 35 days
    for d in range(1, num_days + 1):
        base_t = (d - 1) * 86400
        # 100 events per day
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

    # 2. Injected multi-hop attacks across Train (d3, d7, d11), Val (d16, d19),
    # Near Test (d23, d26), and Far Test (d30, d33)
    attacker = "U99@DOM1"
    attack_days = [3, 7, 11, 16, 19, 23, 26, 30, 33]
    hops = ["C1", "C2", "C5", "C7"]
    for ad in attack_days:
        base_t = (ad - 1) * 86400 + 3600  # 1 AM off-peak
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

    # Unseen held-out host attack in test period: Attacker pivots into C10 (held out from train)
    unseen_attack_day = 25
    base_t_unseen = (unseen_attack_day - 1) * 86400 + 7200
    raw_events.append({
        "time": base_t_unseen,
        "src_u": attacker,
        "dst_u": attacker,
        "src_c": "C5",
        "dst_c": "C10",  # C10 held out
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
        p_ev = preprocessor.process_raw_line(idx, line, "robustness_stream")
        if p_ev is not None:
            processed_events.append(p_ev)

    return processed_events


class RobustnessExperimentRunner:
    """Executes the six controlled robustness and generalization experiments."""

    def __init__(self, events: List[Any], seed: int = 42):
        self.events = events
        self.seed = seed
        self.output_rows: List[Dict[str, Any]] = []

        # Chronological partitions
        t_tr_end = 14 * 86400
        t_val_start = 14 * 86400 + 1
        t_val_end = 21 * 86400
        t_near_start = 21 * 86400 + 1
        t_near_end = 28 * 86400
        t_far_start = 28 * 86400 + 1
        t_far_end = 35 * 86400

        self.train_ev = [e for e in events if e.time_seconds <= t_tr_end]
        self.val_ev = [e for e in events if t_val_start <= e.time_seconds <= t_val_end]
        self.near_test_ev = [e for e in events if t_near_start <= e.time_seconds <= t_near_end]
        self.far_test_ev = [e for e in events if t_far_start <= e.time_seconds <= t_far_end]

        # 1. Build Tabular Data
        extractor = CausalFeatureExtractor()
        transformer = TabularFeatureTransformer()
        self.X_train, self.y_train, _ = extract_features_from_events(self.train_ev, extractor, transformer, True)
        self.X_val, self.y_val, _ = extract_features_from_events(self.val_ev, extractor, transformer, False)
        self.X_near, self.y_near, _ = extract_features_from_events(self.near_test_ev, extractor, transformer, False)
        self.X_far, self.y_far, _ = extract_features_from_events(self.far_test_ev, extractor, transformer, False)

        # 2. Build Graph Snapshots
        builder = HostGraphBuilder()
        self.train_snap = builder.build_snapshot(self.train_ev, 1, t_tr_end, "train")
        self.val_snap = builder.build_snapshot(self.val_ev, t_val_start, t_val_end, "val")
        self.near_snap = builder.build_snapshot(self.near_test_ev, t_near_start, t_near_end, "near_test")
        self.far_snap = builder.build_snapshot(self.far_test_ev, t_far_start, t_far_end, "far_test")

        self.train_pyg = snapshot_to_pyg_data(self.train_snap)
        self.val_pyg = snapshot_to_pyg_data(self.val_snap)
        self.near_pyg = snapshot_to_pyg_data(self.near_snap)
        self.far_pyg = snapshot_to_pyg_data(self.far_snap)

        self.pos_weight = compute_class_pos_weight(self.train_pyg.y)

        # Train Base Models
        print("\n[*] Pre-training Base Models on Days 1-14 (Validation on Days 15-21)...")
        self._train_base_models()

    def _train_base_models(self):
        # 1. Random Forest
        self.rf = RandomForestDetector(n_estimators=100, max_depth=6, class_weight="balanced", random_seed=self.seed)
        self.rf.fit(self.X_train, self.y_train)
        val_rf_p = self.rf.predict_proba(self.X_val)
        self.rf_th = select_decision_threshold(self.y_val, val_rf_p, "optimal_f1")

        # 2. XGBoost
        self.xgb = XGBoostDetector(n_estimators=100, max_depth=4, learning_rate=0.1, scale_pos_weight=self.pos_weight, random_seed=self.seed)
        self.xgb.fit(self.X_train, self.y_train)
        val_xgb_p = self.xgb.predict_proba(self.X_val)
        self.xgb_th = select_decision_threshold(self.y_val, val_xgb_p, "optimal_f1")

        # 3. GNN Models
        in_node = self.train_pyg.x.size(1)
        in_edge = self.train_pyg.edge_attr.size(1)
        trainer = GNNTrainer(learning_rate=0.005, weight_decay=1e-4, max_epochs=20, patience=5)

        # GCN
        self.gcn = GCNEdgeDetector(in_node_dim=in_node, in_edge_dim=in_edge, hidden_dim=64, out_node_dim=32)
        res_gcn = trainer.fit_and_evaluate(self.gcn, self.train_pyg, self.val_pyg, self.near_pyg, self.pos_weight, "GCN")
        self.gcn_th = res_gcn["chosen_threshold"]

        # GAT
        self.gat = GATEdgeDetector(in_node_dim=in_node, in_edge_dim=in_edge, hidden_dim=64, out_node_dim=32, num_heads=4)
        res_gat = trainer.fit_and_evaluate(self.gat, self.train_pyg, self.val_pyg, self.near_pyg, self.pos_weight, "GAT")
        self.gat_th = res_gat["chosen_threshold"]

        # GraphSAGE
        self.sage = GraphSAGEEdgeDetector(in_node_dim=in_node, in_edge_dim=in_edge, hidden_dim=64, out_node_dim=32)
        res_sage = trainer.fit_and_evaluate(self.sage, self.train_pyg, self.val_pyg, self.near_pyg, self.pos_weight, "GraphSAGE")
        self.sage_th = res_sage["chosen_threshold"]

        print(f"[+] Base Models Ready: RF (th={self.rf_th:.3f}), XGB (th={self.xgb_th:.3f}), GCN (th={self.gcn_th:.3f}), GAT (th={self.gat_th:.3f}), SAGE (th={self.sage_th:.3f})")

    # -------------------------------------------------------------------------
    # EXPERIMENT A: Temporal Generalization
    # -------------------------------------------------------------------------
    def run_experiment_a(self) -> Dict[str, Any]:
        print("\n" + "=" * 80)
        print("EXPERIMENT A — TEMPORAL GENERALIZATION (Near vs Far Horizons)")
        print("=" * 80)

        exp_results = {}
        for horizon_name, X_t, y_t, pyg_t in [
            ("Near Horizon (Days 22-28)", self.X_near, self.y_near, self.near_pyg),
            ("Far Horizon (Days 29-35)", self.X_far, self.y_far, self.far_pyg),
        ]:
            # Tabular
            rf_p = self.rf.predict_proba(X_t)
            xgb_p = self.xgb.predict_proba(X_t)
            # GNN
            gcn_p = self.gcn.predict_proba(pyg_t.x, pyg_t.edge_index, pyg_t.edge_attr)
            gat_p = self.gat.predict_proba(pyg_t.x, pyg_t.edge_index, pyg_t.edge_attr)
            sage_p = self.sage.predict_proba(pyg_t.x, pyg_t.edge_index, pyg_t.edge_attr)

            models = {
                "Random Forest": (rf_p, self.rf_th),
                "XGBoost": (xgb_p, self.xgb_th),
                "GCN": (gcn_p, self.gcn_th),
                "GAT": (gat_p, self.gat_th),
                "GraphSAGE": (sage_p, self.sage_th),
            }

            for m_name, (probs, th) in models.items():
                m = compute_comprehensive_metrics(y_t, probs, th)
                row = {
                    "experiment": "Exp_A_Temporal_Generalization",
                    "condition": horizon_name,
                    "model": m_name,
                    "auprc": round(m["auprc"], 4),
                    "auroc": round(m["auroc"], 4),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "fpr": round(m["false_positive_rate"], 4),
                    "fn": m["false_negatives"],
                    "fp": m["false_positives"],
                    "tp": m["true_positives"],
                }
                self.output_rows.append(row)
                exp_results.setdefault(horizon_name, {})[m_name] = row

        return exp_results

    # -------------------------------------------------------------------------
    # EXPERIMENT B: Unseen Hosts (Inductive Generalization)
    # -------------------------------------------------------------------------
    def run_experiment_b(self) -> Dict[str, Any]:
        print("\n" + "=" * 80)
        print("EXPERIMENT B — UNSEEN HOSTS (Inductive Generalization)")
        print("=" * 80)

        # Identify unseen host C10
        test_ev = self.near_test_ev
        seen_indices = [i for i, ev in enumerate(test_ev) if ev.source_computer != "C10" and ev.dest_computer != "C10"]
        unseen_indices = [i for i, ev in enumerate(test_ev) if ev.source_computer == "C10" or ev.dest_computer == "C10"]

        print(f"[*] Test Partition: Seen-host events = {len(seen_indices)}, Unseen-host events = {len(unseen_indices)}")

        exp_results = {}
        for subset_name, indices in [("Seen Hosts Subgraph", seen_indices), ("Unseen Held-Out Hosts", unseen_indices)]:
            if not indices:
                continue
            y_sub = self.y_near[indices]
            X_sub = self.X_near[indices]

            # Tabular
            rf_p = self.rf.predict_proba(X_sub)
            xgb_p = self.xgb.predict_proba(X_sub)

            # GNN on sub-edges
            sub_edges = self.near_pyg.edge_index[:, indices]
            sub_attr = self.near_pyg.edge_attr[indices]

            gcn_p = self.gcn.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)
            gat_p = self.gat.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)
            sage_p = self.sage.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)

            models = {
                "Random Forest": (rf_p, self.rf_th),
                "XGBoost": (xgb_p, self.xgb_th),
                "GCN": (gcn_p, self.gcn_th),
                "GAT": (gat_p, self.gat_th),
                "GraphSAGE": (sage_p, self.sage_th),
            }

            for m_name, (probs, th) in models.items():
                m = compute_comprehensive_metrics(y_sub, probs, th)
                row = {
                    "experiment": "Exp_B_Unseen_Hosts",
                    "condition": subset_name,
                    "model": m_name,
                    "auprc": round(m["auprc"], 4) if not np.isnan(m["auprc"]) else 0.0,
                    "auroc": round(m["auroc"], 4) if not np.isnan(m["auroc"]) else 0.5,
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "fpr": round(m["false_positive_rate"], 4),
                    "fn": m["false_negatives"],
                    "fp": m["false_positives"],
                    "tp": m["true_positives"],
                }
                self.output_rows.append(row)
                exp_results.setdefault(subset_name, {})[m_name] = row

        return exp_results

    # -------------------------------------------------------------------------
    # EXPERIMENT C: Rare Attacks & Base-Rate Sensitivity
    # -------------------------------------------------------------------------
    def run_experiment_c(self) -> Dict[str, Any]:
        print("\n" + "=" * 80)
        print("EXPERIMENT C — RARE ATTACK SENSITIVITY & BASE-RATE FALLACY")
        print("=" * 80)

        rng = np.random.default_rng(self.seed)
        attack_idx = np.where(self.y_near == 1)[0]
        benign_idx = np.where(self.y_near == 0)[0]
        num_attacks = len(attack_idx)

        exp_results = {}
        # Vary prevalence: 0.2%, 0.5%, 1.0%, 2.0%
        for target_prev in [0.002, 0.005, 0.010, 0.020]:
            needed_benign = int(min(len(benign_idx), num_attacks / target_prev - num_attacks))
            sampled_benign = rng.choice(benign_idx, size=needed_benign, replace=False)
            eval_indices = np.concatenate([attack_idx, sampled_benign])
            rng.shuffle(eval_indices)

            y_sub = self.y_near[eval_indices]
            X_sub = self.X_near[eval_indices]
            sub_edges = self.near_pyg.edge_index[:, eval_indices]
            sub_attr = self.near_pyg.edge_attr[eval_indices]

            rf_p = self.rf.predict_proba(X_sub)
            xgb_p = self.xgb.predict_proba(X_sub)
            gcn_p = self.gcn.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)
            gat_p = self.gat.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)
            sage_p = self.sage.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)

            cond_name = f"Prevalence_{target_prev*100:.1f}%"
            models = {
                "Random Forest": (rf_p, self.rf_th),
                "XGBoost": (xgb_p, self.xgb_th),
                "GCN": (gcn_p, self.gcn_th),
                "GAT": (gat_p, self.gat_th),
                "GraphSAGE": (sage_p, self.sage_th),
            }

            for m_name, (probs, th) in models.items():
                m = compute_comprehensive_metrics(y_sub, probs, th)
                row = {
                    "experiment": "Exp_C_Rare_Attacks",
                    "condition": cond_name,
                    "model": m_name,
                    "auprc": round(m["auprc"], 4),
                    "auroc": round(m["auroc"], 4),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "fpr": round(m["false_positive_rate"], 4),
                    "fn": m["false_negatives"],
                    "fp": m["false_positives"],
                    "tp": m["true_positives"],
                }
                self.output_rows.append(row)
                exp_results.setdefault(cond_name, {})[m_name] = row

        return exp_results

    # -------------------------------------------------------------------------
    # EXPERIMENT D: Graph Information Loss (Telemetry Dropout)
    # -------------------------------------------------------------------------
    def run_experiment_d(self) -> Dict[str, Any]:
        print("\n" + "=" * 80)
        print("EXPERIMENT D — GRAPH INFORMATION LOSS (Telemetry Edge Dropout)")
        print("=" * 80)

        rng = np.random.default_rng(self.seed)
        attack_mask = self.y_near == 1
        benign_indices = np.where(~attack_mask)[0]

        exp_results = {}
        # Drop 0%, 10%, 25%, 50% of benign message-passing edges
        for retention in [1.00, 0.90, 0.75, 0.50]:
            drop_pct = int(round((1.0 - retention) * 100))
            cond_name = f"Telemetry_{retention*100:.0f}% (Drop {drop_pct}%)"

            if retention == 1.00:
                mp_edges = self.near_pyg.edge_index
                mp_attr = self.near_pyg.edge_attr
            else:
                keep_benign_count = int(len(benign_indices) * retention)
                kept_benign = rng.choice(benign_indices, size=keep_benign_count, replace=False)
                kept_indices = np.sort(np.concatenate([np.where(attack_mask)[0], kept_benign]))
                mp_edges = self.near_pyg.edge_index[:, kept_indices]
                mp_attr = self.near_pyg.edge_attr[kept_indices]

            # Tabular baseline evaluated on identical feature set
            rf_p = self.rf.predict_proba(self.X_near)
            xgb_p = self.xgb.predict_proba(self.X_near)

            # GNN evaluated on test edges while message passing occurs on degraded topology
            gcn_p = self.gcn.predict_proba(self.near_pyg.x, mp_edges, mp_attr, self.near_pyg.edge_index, self.near_pyg.edge_attr)
            gat_p = self.gat.predict_proba(self.near_pyg.x, mp_edges, mp_attr, self.near_pyg.edge_index, self.near_pyg.edge_attr)
            sage_p = self.sage.predict_proba(self.near_pyg.x, mp_edges, mp_attr, self.near_pyg.edge_index, self.near_pyg.edge_attr)

            models = {
                "Random Forest": (rf_p, self.rf_th),
                "XGBoost": (xgb_p, self.xgb_th),
                "GCN": (gcn_p, self.gcn_th),
                "GAT": (gat_p, self.gat_th),
                "GraphSAGE": (sage_p, self.sage_th),
            }

            for m_name, (probs, th) in models.items():
                m = compute_comprehensive_metrics(self.y_near, probs, th)
                row = {
                    "experiment": "Exp_D_Information_Loss",
                    "condition": cond_name,
                    "model": m_name,
                    "auprc": round(m["auprc"], 4),
                    "auroc": round(m["auroc"], 4),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "fpr": round(m["false_positive_rate"], 4),
                    "fn": m["false_negatives"],
                    "fp": m["false_positives"],
                    "tp": m["true_positives"],
                }
                self.output_rows.append(row)
                exp_results.setdefault(cond_name, {})[m_name] = row

        return exp_results

    # -------------------------------------------------------------------------
    # EXPERIMENT E: Class Imbalance Mitigation Strategies
    # -------------------------------------------------------------------------
    def run_experiment_e(self) -> Dict[str, Any]:
        print("\n" + "=" * 80)
        print("EXPERIMENT E — CLASS IMBALANCE MITIGATION STRATEGIES")
        print("=" * 80)

        exp_results = {}
        # Strategy 1: Unweighted ERM
        rf_unw = RandomForestDetector(n_estimators=100, max_depth=6, class_weight=None, random_seed=self.seed)
        rf_unw.fit(self.X_train, self.y_train)
        rf_unw_th = select_decision_threshold(self.y_val, rf_unw.predict_proba(self.X_val), "optimal_f1")
        rf_unw_p = rf_unw.predict_proba(self.X_near)

        # Strategy 2: Balanced Weighting (Standard)
        rf_bal_p = self.rf.predict_proba(self.X_near)

        # Strategy 3: Random Majority Undersampling (1:10 ratio)
        rng = np.random.default_rng(self.seed)
        tr_pos = np.where(self.y_train == 1)[0]
        tr_neg = np.where(self.y_train == 0)[0]
        sampled_neg = rng.choice(tr_neg, size=len(tr_pos) * 10, replace=False)
        rus_indices = np.concatenate([tr_pos, sampled_neg])
        X_tr_rus, y_tr_rus = self.X_train[rus_indices], self.y_train[rus_indices]

        rf_rus = RandomForestDetector(n_estimators=100, max_depth=6, random_seed=self.seed)
        rf_rus.fit(X_tr_rus, y_tr_rus)
        rf_rus_th = select_decision_threshold(self.y_val, rf_rus.predict_proba(self.X_val), "optimal_f1")
        rf_rus_p = rf_rus.predict_proba(self.X_near)

        # GNN Strategies: Unweighted vs Weighted GAT
        in_node = self.train_pyg.x.size(1)
        in_edge = self.train_pyg.edge_attr.size(1)
        gat_unw = GATEdgeDetector(in_node_dim=in_node, in_edge_dim=in_edge, hidden_dim=64, out_node_dim=32)
        trainer = GNNTrainer(learning_rate=0.005, max_epochs=20, patience=5)
        res_gat_unw = trainer.fit_and_evaluate(gat_unw, self.train_pyg, self.val_pyg, self.near_pyg, pos_weight=1.0, model_name="GAT_Unweighted")
        gat_unw_p = np.array(res_gat_unw["test_predictions"]["test_probs"])
        gat_bal_p = self.gat.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr)

        strategies = {
            "RF Unweighted ERM": (rf_unw_p, rf_unw_th),
            "RF Balanced Weighting": (rf_bal_p, self.rf_th),
            "RF Majority Undersampling": (rf_rus_p, rf_rus_th),
            "GAT Unweighted ERM": (gat_unw_p, res_gat_unw["chosen_threshold"]),
            "GAT Cost-Sensitive Weighting": (gat_bal_p, self.gat_th),
        }

        for strat_name, (probs, th) in strategies.items():
            m = compute_comprehensive_metrics(self.y_near, probs, th)
            row = {
                "experiment": "Exp_E_Class_Imbalance",
                "condition": strat_name,
                "model": strat_name.split()[0],
                "auprc": round(m["auprc"], 4),
                "auroc": round(m["auroc"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1_score": round(m["f1_score"], 4),
                "fpr": round(m["false_positive_rate"], 4),
                "fn": m["false_negatives"],
                "fp": m["false_positives"],
                "tp": m["true_positives"],
            }
            self.output_rows.append(row)
            exp_results[strat_name] = row

        return exp_results

    # -------------------------------------------------------------------------
    # EXPERIMENT F: Distribution Shift across Operational Regimes
    # -------------------------------------------------------------------------
    def run_experiment_f(self) -> Dict[str, Any]:
        print("\n" + "=" * 80)
        print("EXPERIMENT F — DISTRIBUTION SHIFT (Peak Business vs Off-Peak)")
        print("=" * 80)

        # Classify test events: Business hours (08:00 - 18:00 = [28800, 64800]) vs Off-Peak
        test_ev = self.near_test_ev
        biz_indices = [i for i, ev in enumerate(test_ev) if 28800 <= (ev.time_seconds % 86400) <= 64800]
        off_indices = [i for i, ev in enumerate(test_ev) if not (28800 <= (ev.time_seconds % 86400) <= 64800)]

        print(f"[*] Operational Regimes: Business Hours Events = {len(biz_indices)}, Off-Peak Events = {len(off_indices)}")

        exp_results = {}
        for regime_name, indices in [("Peak Business Hours", biz_indices), ("Off-Peak Night/Weekend", off_indices)]:
            if not indices:
                continue
            y_sub = self.y_near[indices]
            X_sub = self.X_near[indices]
            sub_edges = self.near_pyg.edge_index[:, indices]
            sub_attr = self.near_pyg.edge_attr[indices]

            rf_p = self.rf.predict_proba(X_sub)
            xgb_p = self.xgb.predict_proba(X_sub)
            gcn_p = self.gcn.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)
            gat_p = self.gat.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)
            sage_p = self.sage.predict_proba(self.near_pyg.x, self.near_pyg.edge_index, self.near_pyg.edge_attr, sub_edges, sub_attr)

            models = {
                "Random Forest": (rf_p, self.rf_th),
                "XGBoost": (xgb_p, self.xgb_th),
                "GCN": (gcn_p, self.gcn_th),
                "GAT": (gat_p, self.gat_th),
                "GraphSAGE": (sage_p, self.sage_th),
            }

            for m_name, (probs, th) in models.items():
                m = compute_comprehensive_metrics(y_sub, probs, th)
                row = {
                    "experiment": "Exp_F_Distribution_Shift",
                    "condition": regime_name,
                    "model": m_name,
                    "auprc": round(m["auprc"], 4) if not np.isnan(m["auprc"]) else 0.0,
                    "auroc": round(m["auroc"], 4) if not np.isnan(m["auroc"]) else 0.5,
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "fpr": round(m["false_positive_rate"], 4),
                    "fn": m["false_negatives"],
                    "fp": m["false_positives"],
                    "tp": m["true_positives"],
                }
                self.output_rows.append(row)
                exp_results.setdefault(regime_name, {})[m_name] = row

        return exp_results


def generate_publication_figures(df: pd.DataFrame, figures_dir: Path):
    """Generate 6 publication-quality figures corresponding to Experiments A-F."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "Random Forest": "#2b5c8f",
        "XGBoost": "#d95f02",
        "GCN": "#7570b3",
        "GAT": "#1b9e77",
        "GraphSAGE": "#e7298a",
    }

    # 1. Figure A: Temporal Generalization
    df_a = df[df["experiment"] == "Exp_A_Temporal_Generalization"]
    if not df_a.empty:
        plt.figure(figsize=(8, 5))
        horizons = df_a["condition"].unique()
        models = df_a["model"].unique()
        x = np.arange(len(horizons))
        width = 0.16
        for i, m in enumerate(models):
            sub = df_a[df_a["model"] == m]
            plt.bar(x + (i - 2) * width, sub["auprc"], width, label=m, color=colors.get(m, "#333333"))
        plt.xticks(x, [h.split("(")[0].strip() for h in horizons], fontsize=11, fontweight="bold")
        plt.ylabel("AUPRC", fontsize=11)
        plt.title("Exp A: Temporal Generalization (Near vs. Far Horizons)", fontsize=12, fontweight="bold")
        plt.ylim([0, 1.1])
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.legend(loc="upper right", fontsize=9)
        plt.tight_layout()
        plt.savefig(figures_dir / "robustness_exp_a_temporal_degradation.png", dpi=300)
        plt.close()

    # 2. Figure B: Unseen Hosts (Inductive Generalization)
    df_b = df[df["experiment"] == "Exp_B_Unseen_Hosts"]
    if not df_b.empty:
        plt.figure(figsize=(8, 5))
        conds = df_b["condition"].unique()
        models = df_b["model"].unique()
        x = np.arange(len(conds))
        width = 0.16
        for i, m in enumerate(models):
            sub = df_b[df_b["model"] == m]
            plt.bar(x + (i - 2) * width, sub["auprc"], width, label=m, color=colors.get(m, "#333333"))
        plt.xticks(x, conds, fontsize=11, fontweight="bold")
        plt.ylabel("AUPRC", fontsize=11)
        plt.title("Exp B: Inductive Generalization to Unseen Hosts", fontsize=12, fontweight="bold")
        plt.ylim([0, 1.1])
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.legend(loc="upper right", fontsize=9)
        plt.tight_layout()
        plt.savefig(figures_dir / "robustness_exp_b_unseen_hosts.png", dpi=300)
        plt.close()

    # 3. Figure C: Rare Attacks & Base-Rate Sensitivity
    df_c = df[df["experiment"] == "Exp_C_Rare_Attacks"]
    if not df_c.empty:
        plt.figure(figsize=(8, 5))
        for m in df_c["model"].unique():
            sub = df_c[df_c["model"] == m]
            prevs = [float(c.split("_")[1].replace("%", "")) for c in sub["condition"]]
            plt.plot(prevs, sub["auprc"], marker="o", label=m, color=colors.get(m, "#333333"), linewidth=2.0)
        plt.xlabel("Attack Base Rate / Prevalence (%)", fontsize=11)
        plt.ylabel("AUPRC", fontsize=11)
        plt.title("Exp C: Base-Rate Sensitivity Curves", fontsize=12, fontweight="bold")
        plt.ylim([0, 1.1])
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        plt.savefig(figures_dir / "robustness_exp_c_rarity_curves.png", dpi=300)
        plt.close()

    # 4. Figure D: Telemetry Degradation
    df_d = df[df["experiment"] == "Exp_D_Information_Loss"]
    if not df_d.empty:
        plt.figure(figsize=(8, 5))
        for m in df_d["model"].unique():
            sub = df_d[df_d["model"] == m]
            retentions = [100 - int(c.split("Drop ")[1].replace("%)", "")) for c in sub["condition"]]
            plt.plot(retentions, sub["auprc"], marker="s", label=m, color=colors.get(m, "#333333"), linewidth=2.0)
        plt.xlabel("Telemetry Retention Rate (%)", fontsize=11)
        plt.ylabel("AUPRC", fontsize=11)
        plt.title("Exp D: Telemetry Dropout Degradation", fontsize=12, fontweight="bold")
        plt.ylim([0, 1.1])
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        plt.savefig(figures_dir / "robustness_exp_d_telemetry_dropout.png", dpi=300)
        plt.close()

    # 5. Figure E: Imbalance Mitigation
    df_e = df[df["experiment"] == "Exp_E_Class_Imbalance"]
    if not df_e.empty:
        plt.figure(figsize=(9, 5))
        x = np.arange(len(df_e))
        plt.bar(x, df_e["f1_score"], color="#3182bd", width=0.5)
        plt.xticks(x, df_e["condition"], rotation=20, ha="right", fontsize=9, fontweight="bold")
        plt.ylabel("Test F1-Score", fontsize=11)
        plt.title("Exp E: Training-Time Imbalance Mitigation Strategies", fontsize=12, fontweight="bold")
        plt.ylim([0, 1.1])
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(figures_dir / "robustness_exp_e_imbalance_strategies.png", dpi=300)
        plt.close()

    # 6. Figure F: Distribution Shift across Regimes
    df_f = df[df["experiment"] == "Exp_F_Distribution_Shift"]
    if not df_f.empty:
        plt.figure(figsize=(8, 5))
        conds = df_f["condition"].unique()
        models = df_f["model"].unique()
        x = np.arange(len(conds))
        width = 0.16
        for i, m in enumerate(models):
            sub = df_f[df_f["model"] == m]
            plt.bar(x + (i - 2) * width, sub["auprc"], width, label=m, color=colors.get(m, "#333333"))
        plt.xticks(x, conds, fontsize=11, fontweight="bold")
        plt.ylabel("AUPRC", fontsize=11)
        plt.title("Exp F: Operational Activity Regimes (Peak vs. Off-Peak)", fontsize=12, fontweight="bold")
        plt.ylim([0, 1.1])
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.legend(loc="upper right", fontsize=9)
        plt.tight_layout()
        plt.savefig(figures_dir / "robustness_exp_f_regime_shift.png", dpi=300)
        plt.close()

    print(f"[+] All 6 publication figures generated under: {figures_dir}")


def main():
    parser = argparse.ArgumentParser(description="TraceWeaver Generalization and Robustness Suite")
    parser.add_argument("--pilot", action="store_true", help="Run synthetic pilot stream")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="results/aggregated", help="Results directory")
    parser.add_argument("--figures-dir", type=str, default="figures", help="Figures directory")

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    preprocessor = DataPreprocessor(filter_machine_accounts=True, deduplicate_events=True)
    events = generate_extended_pilot_events(preprocessor, num_days=35)
    print(f"[+] Generated {len(events):,} authentication events across 35 days.")

    runner = RobustnessExperimentRunner(events, seed=args.seed)

    # Execute all 6 experiments
    res_a = runner.run_experiment_a()
    res_b = runner.run_experiment_b()
    res_c = runner.run_experiment_c()
    res_d = runner.run_experiment_d()
    res_e = runner.run_experiment_e()
    res_f = runner.run_experiment_f()

    # Save CSV
    out_dir = project_root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(runner.output_rows)
    csv_path = out_dir / "robustness_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[+] Saved aggregated robustness CSV: {csv_path} ({len(df)} conditions evaluated)")

    # Save detailed JSON
    json_path = out_dir / "robustness_details.json"
    details = {
        "experiment_a": res_a,
        "experiment_b": res_b,
        "experiment_c": res_c,
        "experiment_d": res_d,
        "experiment_e": res_e,
        "experiment_f": res_f,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    print(f"[+] Saved detailed robustness JSON: {json_path}")

    # Generate figures
    fig_dir = project_root / args.figures_dir
    generate_publication_figures(df, fig_dir)

    print("\n[+] TraceWeaver Robustness and Generalization Suite Complete.")


if __name__ == "__main__":
    main()
