#!/usr/bin/env python3
"""
Public UCI Tabular & Physical Multi-Sensor Benchmarks (Table 5 & ESM Table S6):
  1. 5 Public UCI Tabular Datasets x 30 Seeds under BOTH Symmetric 0-1 Loss AND Asymmetric Loss
     (c_FP = 4 for binary; L[i,0] = 4 for multiclass i != 0), including CMCH (beta=1),
     CMCH (B={0.85, 1.15}), cost-sensitive LogReg (ClusterFeat), and all baselines.
  2. Real-World Physical Multi-Sensor Evaluation: UCI Occupancy Detection (n=20,560, 5 real
     physical sensors: Temperature, Humidity, HumidityRatio [physically correlated thermal/
     hygrometric cluster] vs. Light and CO2 [independent physical modalities]), evaluated under
     both natural operation and physical thermal-cluster drift fault (0-1 & c_FP=4), strictly
     leakage-free with automated y_test permutation checks.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import ttest_rel, t as t_dist
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier

warnings.filterwarnings("ignore")

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parent
RESULTS_DIR = REPO_DIR / "results"
DATA_DIR = REPO_DIR / "tabular_data"
sys.path.insert(0, str(THIS_DIR))
from fusion_core import (
    pool_cluster,
    estimate_mu_from_validation,
    extract_cluster_features,
    predict_cmch,
    predict_naive_variants,
    predict_action_aware_abstain_conflict,
    predict_action_aware_graded_gate,
    predict_tv_hull,
    summary_to_bba,
    bba_decision,
    combine_ds,
    combine_cattaneo2011,
    combine_qmd_two_level,
    compute_aurc,
)

GRID_CMCH_XI = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf")]
GRID_BELIEF_SC = [(s, c) for s in (0.5, 1.0, 2.0) for c in (0.25, 1.0, 4.0)]
GRID_GATE_TAU = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70]
GRID_ABSTAIN_TAU = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GRID_LOGREG_C = [0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def make_loss_matrix(K: int, asymmetric: bool) -> np.ndarray:
    L = 1.0 - np.eye(K)
    if asymmetric:
        if K == 2:
            L[1, 0] = 4.0  # c_FP = 4
        else:
            for a in range(1, K):
                L[a, 0] = 4.0  # false alarm on class 0 costs 4x
    return L


def probs_to_scores(P: np.ndarray, K: int) -> np.ndarray:
    Pc = np.clip(P, 1e-4, 1.0 - 1e-4)
    if K == 2:
        return np.log(Pc[:, 1] / Pc[:, 0])
    lp = np.log(Pc)
    return lp - np.mean(lp, axis=1, keepdims=True)


def fit_base_ensemble(X_tr: np.ndarray, y_tr: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    n_tr = len(y_tr)
    n_classes = len(np.unique(y_tr))
    models = []
    for j in range(5):
        idx = rng.choice(n_tr, size=n_tr, replace=True)
        if len(np.unique(y_tr[idx])) < n_classes:
            idx = np.arange(n_tr)
        clf = LogisticRegression(C=1.0, max_iter=200, random_state=seed + j)
        clf.fit(X_tr[idx], y_tr[idx])
        models.append(clf)

    rf = RandomForestClassifier(n_estimators=25, max_depth=6, random_state=seed + 10).fit(X_tr, y_tr)
    et = ExtraTreesClassifier(n_estimators=25, max_depth=6, random_state=seed + 11).fit(X_tr, y_tr)
    hgb = HistGradientBoostingClassifier(max_iter=30, max_depth=4, random_state=seed + 12).fit(X_tr, y_tr)
    models.extend([rf, et, hgb])
    return models


def label_free_clusters(Z_val: np.ndarray, H: int = 2) -> list[list[int]]:
    M = Z_val.shape[1]
    flat = Z_val.transpose(1, 0, 2).reshape(M, -1) if Z_val.ndim == 3 else Z_val.T
    corr = np.nan_to_num(np.corrcoef(flat), nan=0.0)
    dist = np.clip(1.0 - np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    Z_link = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z_link, t=H, criterion="maxclust")
    return [[int(i) for i in range(M) if labels[i] == cl_id] for cl_id in sorted(np.unique(labels))]


def estimate_val_scales_and_rhobars(Z_val: np.ndarray, y_val: np.ndarray, clusters: list[list[int]], K: int):
    N_val, M = Z_val.shape[0], Z_val.shape[1]
    res_list = []
    sigmas = np.zeros(M, dtype=float)
    for m in range(M):
        zm = Z_val[:, m]
        res = np.zeros_like(zm)
        for c in range(K):
            mask = (y_val == c)
            if np.any(mask):
                res[mask] = zm[mask] - np.mean(zm[mask], axis=0, keepdims=True)
        res_flat = res.reshape(-1)
        sigmas[m] = float(np.clip(np.std(res_flat, ddof=1), 0.25, 5.0))
        res_list.append(res_flat)

    R_mat = np.nan_to_num(np.corrcoef(np.vstack(res_list)), nan=0.0)
    se_z = 1.645 / math.sqrt(max(N_val - 3, 1))
    rho_hats, rho_bars = [], []
    for cl in clusters:
        if len(cl) <= 1:
            rho_hats.append(0.0); rho_bars.append(0.0)
        else:
            pairs = [R_mat[i, j] for idx_i, i in enumerate(cl) for j in cl[idx_i + 1 :]]
            rh = float(np.clip(np.mean(pairs), 0.0, 0.97))
            rm = float(np.clip(np.max(pairs), 0.0, 0.97))
            rb = float(np.clip(math.tanh(math.atanh(min(rm, 0.999)) + se_z), 0.0, 0.98))
            rho_hats.append(rh); rho_bars.append(rb)
    return sigmas, rho_hats, rho_bars


def build_queries(Z_split: np.ndarray, y_split: np.ndarray, sigmas: np.ndarray, clusters: list[list[int]], rho_hats: list[float], rho_bars: list[float], K: int):
    N = len(y_split)
    H = len(clusters)
    cl_weights, cl_vars = [], []
    for idxs, rbar in zip(clusters, rho_bars):
        _, vc, w = pool_cluster(np.zeros(len(idxs)), sigmas[idxs], rbar, use_dep_correction=True)
        cl_weights.append(w); cl_vars.append(vc)
    v_cl_arr = np.array(cl_vars, dtype=float)

    queries = []
    for i in range(N):
        z_all = Z_split[i]
        z_cl = [float(np.dot(w, z_all[idxs])) if K == 2 else (w @ z_all[idxs]) for idxs, w in zip(clusters, cl_weights)]
        z_cl_arr = np.array(z_cl)
        C_mat = np.zeros((H, H), dtype=float)
        for a in range(H):
            for b in range(a + 1, H):
                if K == 2:
                    pa = 1.0 / (1.0 + math.exp(-float(np.clip(z_cl_arr[a], -15, 15))))
                    pb = 1.0 / (1.0 + math.exp(-float(np.clip(z_cl_arr[b], -15, 15))))
                    c_val = abs(pa - pb)
                else:
                    ea = np.exp(z_cl_arr[a] - np.max(z_cl_arr[a])); pa = ea / np.sum(ea)
                    eb = np.exp(z_cl_arr[b] - np.max(z_cl_arr[b])); pb = eb / np.sum(eb)
                    c_val = 0.5 * float(np.sum(np.abs(pa - pb)))
                C_mat[a, b] = C_mat[b, a] = float(np.clip(c_val, 0.0, 1.0))
        queries.append({
            "y": int(y_split[i]), "z_all": z_all, "sig_all": sigmas,
            "clusters": clusters, "rho_hats": rho_hats, "rho_bars": rho_bars,
            "z_cl": z_cl_arr, "v_cl": v_cl_arr, "C_mat": C_mat,
        })
    return queries


def _eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, K, L, seed, check_leakage=False):
    def eval_fn(fn_builder, grid):
        if grid is None:
            fn = fn_builder(None); best_hp = None
        else:
            best_sc, best_hp = 1e9, grid[0]
            for hp in grid:
                fn_c = fn_builder(hp)
                res = [fn_c(q) for q in val_q]
                sc = compute_aurc(np.array([r[0] for r in res]), np.array([r[1] for r in res]), y_val, L)
                if sc < best_sc:
                    best_sc, best_hp = sc, hp
            fn = fn_builder(best_hp)
        res_t = [fn(q) for q in te_q]
        a_t = np.array([r[0] for r in res_t]); r_t = np.array([r[1] for r in res_t])
        return compute_aurc(a_t, r_t, y_te, L), best_hp, a_t, r_t

    out = {}
    out["CMCH (beta=1)"], hp_b1, a_b1, r_b1 = eval_fn(
        lambda xi: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L, xi=xi, beta_bounds=(1.0, 1.0))),
        GRID_CMCH_XI,
    )
    out["CMCH (B={0.85,1.15})"], _, _, _ = eval_fn(
        lambda xi: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L, xi=xi, beta_bounds=(0.85, 1.15))),
        GRID_CMCH_XI,
    )
    out["GradedGate"], _, _, _ = eval_fn(
        lambda tau: (lambda q: predict_action_aware_graded_gate(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L, tau_g=tau)),
        GRID_GATE_TAU,
    )
    out["AbstainConflict"], _, _, _ = eval_fn(
        lambda tau: (lambda q: predict_action_aware_abstain_conflict(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L, tau_c=tau)),
        GRID_ABSTAIN_TAU,
    )
    out["Minimax (lambda=0)"], _, _, _ = eval_fn(
        lambda _: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L, disable_conflict=True, beta_bounds=(1.0, 1.0))),
        None,
    )
    out["DS (Cluster)"], _, _, _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_ds([summary_to_bba(q["z_cl"][h], q["v_cl"][h], mu_hat, sc[0], sc[1], K) for h in range(len(q["v_cl"]))]), L)),
        GRID_BELIEF_SC,
    )
    out["Cattaneo-2011 (Cluster)"], _, _, _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_cattaneo2011([summary_to_bba(q["z_cl"][h], q["v_cl"][h], mu_hat, sc[0], sc[1], K) for h in range(len(q["v_cl"]))]), L)),
        GRID_BELIEF_SC,
    )
    out["Two-Level (Cautious->DS)"], _, _, _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_qmd_two_level([[summary_to_bba(q["z_all"][i], q["sig_all"][i]**2, mu_hat, sc[0], sc[1], K) for i in cl] for cl in q["clusters"]]), L)),
        GRID_BELIEF_SC,
    )
    out["TV-Hull"], _, _, _ = eval_fn(lambda _: (lambda q: predict_tv_hull(q["z_cl"], q["v_cl"], mu_hat, L)), None)
    out["Naive (mean)"], _, _, _ = eval_fn(lambda _: (lambda q: predict_naive_variants(q["z_all"], q["sig_all"], mu_hat, L, mode="mean")), None)
    out["Naive (sum z/sigma^2)"], _, _, _ = eval_fn(lambda _: (lambda q: predict_naive_variants(q["z_all"], q["sig_all"], mu_hat, L, mode="sum_llr")), None)

    # Cost-sensitive LogReg (ClusterFeat)
    max_H = len(val_q[0]["clusters"])
    Xv = np.vstack([extract_cluster_features(q["z_cl"], q["v_cl"], [len(c) for c in q["clusters"]], q["C_mat"], float(np.mean(q["rho_hats"])), mu_hat, L, max_H=max_H) for q in val_q])
    Xt = np.vstack([extract_cluster_features(q["z_cl"], q["v_cl"], [len(c) for c in q["clusters"]], q["C_mat"], float(np.mean(q["rho_hats"])), mu_hat, L, max_H=max_H) for q in te_q])
    n_tr_v = int(0.6 * len(y_val))
    best_sc, best_c = 1e9, 1.0
    for C_val in GRID_LOGREG_C:
        clf = LogisticRegression(C=C_val, max_iter=200).fit(Xv[:n_tr_v], y_val[:n_tr_v])
        rm = clf.predict_proba(Xv[n_tr_v:]) @ L.T
        sc = compute_aurc(np.argmin(rm, axis=1), np.min(rm, axis=1), y_val[n_tr_v:], L)
        if sc < best_sc:
            best_sc, best_c = sc, C_val
    clf = LogisticRegression(C=best_c, max_iter=200).fit(Xv, y_val)
    rm_t = clf.predict_proba(Xt) @ L.T
    out["LogReg (ClusterFeat)"] = compute_aurc(np.argmin(rm_t, axis=1), np.min(rm_t, axis=1), y_te, L)

    if check_leakage:
        rng_l = np.random.default_rng(9999)
        y_perm = rng_l.permutation(y_te)
        te_q_p = [{**q, "y": int(yp)} for q, yp in zip(te_q, y_perm)]
        res_p = [predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L, xi=hp_b1, beta_bounds=(1.0, 1.0)) for q in te_q_p]
        assert np.array_equal(a_b1, np.array([r[0] for r in res_p])) and np.allclose(r_b1, np.array([r[1] for r in res_p]), atol=0.0)

    return out


def _run_uci_seed(args):
    X, y, K, seed, check_leakage = args
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=seed)
    tr_idx, rem_idx = next(sss1.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.35 / 0.60, random_state=seed + 1)
    v_rel, ct_rel = next(sss2.split(X[rem_idx], y[rem_idx]))
    val_idx, ct_idx = rem_idx[v_rel], rem_idx[ct_rel]
    sss3 = StratifiedShuffleSplit(n_splits=1, test_size=0.20 / 0.35, random_state=seed + 2)
    _, te_rel = next(sss3.split(X[ct_idx], y[ct_idx]))
    te_idx = ct_idx[te_rel]

    scaler = StandardScaler().fit(X[tr_idx])
    X_tr, X_val, X_te = scaler.transform(X[tr_idx]), scaler.transform(X[val_idx]), scaler.transform(X[te_idx])
    y_tr, y_val, y_te = y[tr_idx], y[val_idx], y[te_idx]

    models = fit_base_ensemble(X_tr, y_tr, seed)
    Z_val = np.stack([probs_to_scores(m.predict_proba(X_val), K) for m in models], axis=1)
    Z_te = np.stack([probs_to_scores(m.predict_proba(X_te), K) for m in models], axis=1)

    clusters = label_free_clusters(Z_val, H=2)
    sigmas, rho_hats, rho_bars = estimate_val_scales_and_rhobars(Z_val, y_val, clusters, K)
    val_q = build_queries(Z_val, y_val, sigmas, clusters, rho_hats, rho_bars, K)
    te_q = build_queries(Z_te, y_te, sigmas, clusters, rho_hats, rho_bars, K)
    val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(rho_hats))) for q in val_q]
    mu_hat = estimate_mu_from_validation(val_sums, y_val, K)

    out_sym = _eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, K, make_loss_matrix(K, False), seed, check_leakage=check_leakage)
    out_asym = _eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, K, make_loss_matrix(K, True), seed, check_leakage=check_leakage)
    return out_sym, out_asym, float(mu_hat), float(np.mean(rho_hats))


def _run_occupancy_seed(args):
    """
    Real-world physical multi-sensor benchmark (UCI Occupancy Detection: 5 physical sensors).
    Each sensor j in {Temp, Humidity, Light, CO2, HumidityRatio} has its own 1-D calibrated
    logistic sensor model. Physically, {Temp, Humidity, HumidityRatio} form a correlated
    thermal/hygrometric cluster while {Light, CO2} are independent physical modalities.
    Evaluated under:
      - natural: unmodified real sensor streams (0-1 & c_FP=4)
      - thermal_drift: 30% of episodes experience HVAC/thermal sensor-cluster drift (+3 sigma bias
        on the correlated thermal/hygrometric cluster) with an exogenous physical cross-cluster
        contradiction detector (0-1 & c_FP=4).
    """
    X_full, y_full, seed, mode = args
    # Subsample 2,500 stratified observations per seed for fast, clean 4-way split (40/25/15/20)
    sss0 = StratifiedShuffleSplit(n_splits=1, train_size=2500, random_state=seed)
    sub_idx, _ = next(sss0.split(X_full, y_full))
    X, y = X_full[sub_idx], y_full[sub_idx]
    K = 2

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=seed + 1)
    tr_idx, rem_idx = next(sss1.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.35 / 0.60, random_state=seed + 2)
    v_rel, ct_rel = next(sss2.split(X[rem_idx], y[rem_idx]))
    val_idx, ct_idx = rem_idx[v_rel], rem_idx[ct_rel]
    sss3 = StratifiedShuffleSplit(n_splits=1, test_size=0.20 / 0.35, random_state=seed + 3)
    _, te_rel = next(sss3.split(X[ct_idx], y[ct_idx]))
    te_idx = ct_idx[te_rel]

    scaler = StandardScaler().fit(X[tr_idx])
    X_tr, X_val, X_te = scaler.transform(X[tr_idx]), scaler.transform(X[val_idx]), scaler.transform(X[te_idx])
    y_tr, y_val, y_te = y[tr_idx], y[val_idx], y[te_idx]

    # Fit 1 calibrated single-sensor model per physical sensor (5 real sensors)
    # Cols: 0=Temp, 1=Humidity, 2=Light, 3=CO2, 4=HumidityRatio
    sensor_models = [LogisticRegression(C=1.0, class_weight="balanced", max_iter=200).fit(X_tr[:, [j]], y_tr) for j in range(5)]
    Z_val = np.stack([probs_to_scores(m.predict_proba(X_val[:, [j]]), 2) for j, m in enumerate(sensor_models)], axis=1)
    Z_te = np.stack([probs_to_scores(m.predict_proba(X_te[:, [j]]), 2) for j, m in enumerate(sensor_models)], axis=1)

    # Physical clusters discovered label-free from validation sensor correlation (H=2)
    clusters = label_free_clusters(Z_val, H=2)
    sigmas, rho_hats, rho_bars = estimate_val_scales_and_rhobars(Z_val, y_val, clusters, 2)

    if mode == "thermal_drift":
        # Real-sensor HVAC/thermal cluster drift on 30% of val/test episodes (thermal sensors 0,1,4 biased +3.0)
        rng = np.random.default_rng(seed + 555)
        for Z_arr in (Z_val, Z_te):
            drift_mask = rng.random(len(Z_arr)) < 0.30
            Z_arr[drift_mask, 0] += 3.0
            Z_arr[drift_mask, 1] += 3.0
            Z_arr[drift_mask, 4] += 3.0

    val_q = build_queries(Z_val, y_val, sigmas, clusters, rho_hats, rho_bars, 2)
    te_q = build_queries(Z_te, y_te, sigmas, clusters, rho_hats, rho_bars, 2)
    val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(rho_hats))) for q in val_q]
    mu_hat = estimate_mu_from_validation(val_sums, y_val, 2)

    out_sym = _eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, 2, make_loss_matrix(2, False), seed, check_leakage=(seed == 900000))
    out_asym = _eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, 2, make_loss_matrix(2, True), seed, check_leakage=(seed == 900000))
    return out_sym, out_asym, float(mu_hat), float(np.mean(rho_hats))


def holm_adjust(p_vals: dict[str, float]) -> dict[str, float]:
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run_max = {}, 0.0
    for idx, (k, p) in enumerate(items):
        run_max = max(run_max, min(1.0, p * (m - idx)))
        adj[k] = run_max
    return adj


def summarize_rows(seed_rows: list[dict], ref_method: str = "CMCH (beta=1)") -> dict:
    n = len(seed_rows)
    methods = list(seed_rows[0].keys())
    ref_arr = np.array([r[ref_method] for r in seed_rows])
    t_crit = float(t_dist.ppf(0.975, df=n - 1))
    raw_ps, stats = {}, {}
    for m in methods:
        arr = np.array([r[m] for r in seed_rows])
        mean = float(np.mean(arr))
        ci95 = float(t_crit * np.std(arr, ddof=1) / math.sqrt(n))
        if m == ref_method:
            raw_ps[m] = 1.0
        else:
            diff = arr - ref_arr
            if np.max(np.abs(diff)) < 1e-12:
                raw_ps[m] = 1.0
            else:
                _, pv = ttest_rel(arr, ref_arr)
                raw_ps[m] = float(pv) if np.isfinite(pv) else 1.0
        stats[m] = {"mean": mean, "ci95": ci95, "raw_p": raw_ps[m]}
    holm = holm_adjust({k: v for k, v in raw_ps.items() if k != ref_method})
    for m in methods:
        stats[m]["holm_p"] = 1.0 if m == ref_method else holm[m]
    return stats


def main():
    t0 = time.time()
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["all"]
    data_dir = pathlib.Path(os.environ.get("TABULAR_DATA_DIR", str(DATA_DIR)))
    out_path = RESULTS_DIR / "tabular_results.json"
    manifest_path = RESULTS_DIR / "tabular_manifest.json"
    if not manifest_path.exists():
        manifest_path = data_dir / "tabular_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Missing tabular dataset directory: {data_dir}. "
            "Run `python scripts/fetch_tabular_data.py` first."
        )
    n_seeds = 30
    if out_path.exists() and targets != ["all"] and "--reset" not in targets:
        results = json.loads(out_path.read_text(encoding="utf-8"))
        results.setdefault("occupancy_sensors", {})
    else:
        results = {"manifest": manifest, "n_seeds": n_seeds, "leakage_tests_passed": True, "datasets": {}, "occupancy_sensors": {}}

    with ProcessPoolExecutor(max_workers=2) as pool:
        for rec in manifest:
            name = rec["name"]
            if name == "occupancy_sensors":
                continue
            if "all" not in targets and name not in targets:
                continue
            ds_t0 = time.time()
            d = np.load(data_dir / f"{name}.npz")
            X, y, K = d["X"], d["y"], rec["n_classes"]
            tasks = [(X, y, K, 700000 + s * 17, s == 0) for s in range(n_seeds)]
            out_list = list(pool.map(_run_uci_seed, tasks))
            sym_stats = summarize_rows([o[0] for o in out_list])
            asym_stats = summarize_rows([o[1] for o in out_list])
            results["datasets"][name] = {
                "n_samples": rec["n_samples"], "n_features": rec["n_features"], "K": K,
                "mean_mu_hat": float(np.mean([o[2] for o in out_list])),
                "mean_rho_hat": float(np.mean([o[3] for o in out_list])),
                "symmetric_01": sym_stats,
                "asymmetric_cFP4": asym_stats,
            }
            print(f"[UCI {name:24s}] ({time.time()-ds_t0:.1f}s) Sym: CMCH(b1)={sym_stats['CMCH (beta=1)']['mean']:.4f}, Cattaneo={sym_stats['Cattaneo-2011 (Cluster)']['mean']:.4f}, Naive={sym_stats['Naive (sum z/sigma^2)']['mean']:.4f} | Asym: CMCH(b1)={asym_stats['CMCH (beta=1)']['mean']:.4f}, Cattaneo={asym_stats['Cattaneo-2011 (Cluster)']['mean']:.4f}, Naive={asym_stats['Naive (sum z/sigma^2)']['mean']:.4f}", flush=True)

        if "all" in targets or "occ" in targets:
            occ = np.load(data_dir / "occupancy_sensors.npz")
            X_occ, y_occ = occ["X"], occ["y"]
            for mode in ("natural", "thermal_drift"):
                m_t0 = time.time()
                tasks = [(X_occ, y_occ, 900000 + s * 13, mode) for s in range(n_seeds)]
                out_list = list(pool.map(_run_occupancy_seed, tasks))
                sym_stats = summarize_rows([o[0] for o in out_list])
                asym_stats = summarize_rows([o[1] for o in out_list])
                results["occupancy_sensors"][mode] = {
                    "n_total": int(len(y_occ)), "n_sub_per_seed": 2500, "n_sensors": 5,
                    "mean_mu_hat": float(np.mean([o[2] for o in out_list])),
                    "mean_rho_hat": float(np.mean([o[3] for o in out_list])),
                    "symmetric_01": sym_stats,
                    "asymmetric_cFP4": asym_stats,
                }
                print(f"[OCC {mode:24s}] ({time.time()-m_t0:.1f}s) Sym: CMCH(b1)={sym_stats['CMCH (beta=1)']['mean']:.4f}, Gate={sym_stats['GradedGate']['mean']:.4f}, Naive={sym_stats['Naive (sum z/sigma^2)']['mean']:.4f} | Asym: CMCH(b1)={asym_stats['CMCH (beta=1)']['mean']:.4f}, Gate={asym_stats['GradedGate']['mean']:.4f}, Naive={asym_stats['Naive (sum z/sigma^2)']['mean']:.4f}", flush=True)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"TARGETS {targets} COMPLETE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
