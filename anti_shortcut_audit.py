"""
M1: Six-Rule Pre-GPU Anti-Shortcut & Benchmark Integrity Audit Suite
====================================================================
Lightweight, zero-GPU diagnostic checks to run BEFORE training any model.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from typing import Any, Callable

import numpy as np


def check_witness_copy_balance(witness_bits: list[bool], gold_labels: list[bool], tol: float = 0.05) -> dict[str, Any]:
    """Rule 1: Ensures naive witness-copying stays near 50% chance."""
    assert len(witness_bits) == len(gold_labels) and len(witness_bits) > 0
    p_copy = sum(int(bool(w) == bool(y)) for w, y in zip(witness_bits, gold_labels)) / len(witness_bits)
    passed = abs(p_copy - 0.5) <= tol
    return {"rule": "R1_witness_copy_balance", "p_copy": round(p_copy, 4), "tolerance": tol, "passed": passed}


def check_surface_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    max_acc: float = 0.60,
) -> dict[str, Any]:
    """Rule 2: Ridge linear probe + 1D decision stump ceiling on surface features."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_te = np.asarray(X_test, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    y_te = np.asarray(y_test, dtype=np.float64)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Z_tr = np.hstack([(X_tr - mu) / sd, np.ones((len(X_tr), 1))])
    Z_te = np.hstack([(X_te - mu) / sd, np.ones((len(X_te), 1))])
    w = np.linalg.solve(Z_tr.T @ Z_tr + 1.0 * np.eye(Z_tr.shape[1]), Z_tr.T @ (2.0 * y_tr - 1.0))
    lin_acc = float(np.mean((Z_te @ w >= 0.0) == (y_te > 0.5)))

    best_stump = 0.5
    for j in range(X_tr.shape[1]):
        for thr in np.unique(X_tr[:, j]):
            for sign in (1, -1):
                acc_tr = float(np.mean(((X_tr[:, j] >= thr) if sign > 0 else (X_tr[:, j] < thr)) == (y_tr > 0.5)))
                if acc_tr > 0.5:
                    acc_te = float(np.mean(((X_te[:, j] >= thr) if sign > 0 else (X_te[:, j] < thr)) == (y_te > 0.5)))
                    best_stump = max(best_stump, acc_te)
    passed = (lin_acc <= max_acc) and (best_stump <= max_acc)
    return {
        "rule": "R2_surface_probe_ceiling",
        "linear_probe_test_acc": round(lin_acc, 4),
        "best_stump_test_acc": round(best_stump, 4),
        "max_allowed_acc": max_acc,
        "passed": passed,
    }


def check_sentinel_leakage(token_lists: list[list[str]], labels: list[bool], max_purity: float = 0.85, min_freq: int = 5) -> dict[str, Any]:
    """Rule 3: Detects high-purity sentinel tokens/values (e.g., `-999`) predictive of labels."""
    pos_c: Counter[str] = Counter()
    tot_c: Counter[str] = Counter()
    for toks, y in zip(token_lists, labels):
        for t in set(toks):
            tot_c[t] += 1
            if y:
                pos_c[t] += 1
    leaks = []
    for t, n in tot_c.items():
        if n >= min_freq:
            p = pos_c[t] / n
            purity = max(p, 1.0 - p)
            if purity > max_purity:
                leaks.append({"token": t, "freq": n, "purity": round(purity, 4)})
    leaks.sort(key=lambda d: (-d["purity"], -d["freq"]))
    return {"rule": "R3_sentinel_leakage", "leaking_tokens": leaks[:10], "passed": (len(leaks) == 0)}


def check_dual_semantic_dedup(
    train_evals_q: list[tuple[bool, ...]],
    test_evals_q: list[tuple[bool, ...]],
    train_evals_indep: list[tuple[bool, ...]],
    test_evals_indep: list[tuple[bool, ...]],
) -> dict[str, Any]:
    """Rule 4: Dual behavioral deduplication on both query pool and independent witness universe."""
    def hset(vecs: list[tuple[bool, ...]]) -> set[str]:
        return {hashlib.sha256("".join("1" if b else "0" for b in v).encode()).hexdigest()[:16] for v in vecs}

    c_q = len(hset(train_evals_q) & hset(test_evals_q))
    c_i = len(hset(train_evals_indep) & hset(test_evals_indep))
    return {
        "rule": "R4_dual_semantic_dedup",
        "collisions_query_pool": c_q,
        "collisions_independent_universe": c_i,
        "passed": (c_q == 0 and c_i == 0),
    }


def check_shuffle_invariance(
    selector_fn: Callable[[list[Any]], Any],
    items: list[Any],
    n_trials: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Rule 5: Verifies a candidate/query selector does not suffer from index-0 positional bias."""
    rng = random.Random(seed)
    picks = []
    for _ in range(n_trials):
        perm = list(items)
        rng.shuffle(perm)
        picks.append(repr(selector_fn(perm)))
    unique_picks = len(set(picks))
    # For a deterministic value-based selector with unique optimum, unique_picks==1;
    # for tie-breaking, positional index 0 must not always win!
    first_slot_wins = 0
    for _ in range(n_trials):
        perm = list(items)
        rng.shuffle(perm)
        if repr(selector_fn(perm)) == repr(perm[0]):
            first_slot_wins += 1
    index0_rate = first_slot_wins / max(n_trials, 1)
    expected_random = 1.0 / max(len(items), 1)
    suspicious_index0 = (len(items) >= 4) and (index0_rate > max(0.5, 3.0 * expected_random)) and (unique_picks > 1)
    return {
        "rule": "R5_shuffle_invariance",
        "unique_picks": unique_picks,
        "index0_win_rate": round(index0_rate, 3),
        "passed": (not suspicious_index0),
    }


def check_neighbor_refutation_coverage(
    true_outputs: list[bool],
    neighbor_outputs_list: list[list[bool]],
) -> dict[str, Any]:
    """Rule 6: Verifies 100% of semantically distinct 1-clause neighbors are refuted by test cases."""
    total = len(neighbor_outputs_list)
    refuted = sum(1 for nb in neighbor_outputs_list if nb != true_outputs)
    return {
        "rule": "R6_neighbor_refutation_coverage",
        "total_distinct_neighbors": total,
        "refuted_neighbors": refuted,
        "coverage_pct": round(100.0 * refuted / max(total, 1), 2),
        "passed": (refuted == total),
    }
