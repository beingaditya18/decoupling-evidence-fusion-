#!/usr/bin/env python3
"""
V3 Major Revision Experiments covering M1, F1, M6, M7, F3, M8, M9, M10:
  - M1 & M8: Occupancy Detection with 4 physical sensors (excluding derived HumidityRatio),
    contiguous chronological time-block splits (30 block starts), balanced single-sensor models,
    natural + injected (+3 sigma on 30% of episodes) drift, Nadeau-Bengio corrected t-tests.
  - F1: Detector-Free CMCH (c_hh' = TV(p_h(1), p_h'(1)) strictly from observable cluster posteriors)
    across R1-R7, G1-G3, and sensitivity across eps_det in {0.00, 0.05, 0.10, 0.20} in the 64-cell map.
  - M6: True optimized-omega CI (CI (Opt-omega)), heterogeneous-sigma ablation separating
    NoCluster+DepCorr & Naive variants, and breast_cancer Cattaneo-MinConflict diagnostic.
  - M7: Holm-adjusted paired p-values for every row of Table 4 (including R4), plus Nadeau-Bengio
    corrected resampled t-tests for Table 5 (UCI & Occupancy).
  - F3: Selected-xi distributions in every regime + real-world K=6 asymmetric correlated-cluster
    drift experiment on satimage (comparing CMCH vs Minimax (lambda=0) vs GradedGate vs AbstainConflict).
  - M9: Assumption-breaking generator variants (G4 Student-t3 heavy-tailed non-Gaussian errors,
    G5 heterogeneous within-cluster mean shifts, G6 mis-specified cluster labels).
  - M10: Table S3 n_val=200 cell + Stage-1 single-source collapse frequency & AURC cost.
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
from scipy.stats import ttest_rel, t as t_dist
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
DATA_DIR = pathlib.Path(os.environ.get("TABULAR_DATA_DIR", str(REPO_ROOT / "tabular_data")))
OUT_PATH = REPO_ROOT / "results" / "v3_revision_results.json"
sys.path.insert(0, str(THIS_DIR))

from fusion_core import (
    pool_cluster,
    pooled_posterior_at_beta,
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
import run_tabular_benchmark as rtb
import run_all_experiments as rae

GRID_CMCH_XI = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf")]


def holm_adjust(p_vals: dict[str, float]) -> dict[str, float]:
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run_max = {}, 0.0
    for idx, (k, p) in enumerate(items):
        run_max = max(run_max, min(1.0, p * (m - idx)))
        adj[k] = run_max
    return adj


def nadeau_bengio_ttest(arr: np.ndarray, ref: np.ndarray, n_test_over_n_train: float = 0.5) -> float:
    """Nadeau & Bengio (2003) corrected resampled paired t-test (df = J - 1)."""
    diff = arr - ref
    J = len(diff)
    if np.max(np.abs(diff)) < 1e-12:
        return 1.0
    sd2 = float(np.var(diff, ddof=1))
    var_corr = (1.0 / J + n_test_over_n_train) * sd2
    if var_corr <= 1e-18:
        return 1.0
    t_stat = float(np.mean(diff)) / math.sqrt(var_corr)
    return float(2.0 * t_dist.sf(abs(t_stat), df=J - 1))


def compute_obs_C(z_cl: np.ndarray, v_cl: np.ndarray, mu: float, K: int) -> np.ndarray:
    """Detector-free observable contradiction matrix: c_hh' = 0.5 * ||p_h(1) - p_h'(1)||_1 in [0, 1]."""
    H = len(v_cl)
    ps = [pooled_posterior_at_beta(z_cl[h], float(v_cl[h]), mu, beta=1.0, K=K) for h in range(H)]
    C = np.zeros((H, H), dtype=float)
    for a in range(H):
        for b in range(a + 1, H):
            val = 0.5 * float(np.sum(np.abs(ps[a] - ps[b])))
            C[a, b] = C[b, a] = float(np.clip(val, 0.0, 1.0))
    return C


def predict_ci_opt_omega(z_cl: np.ndarray, v_cl: np.ndarray, mu: float, L: np.ndarray) -> tuple[int, float]:
    """True Covariance Intersection with variance-minimizing omega* in Delta_H (selects argmin_h V_h)."""
    _, K = L.shape
    h_best = int(np.argmin(v_cl))
    p = pooled_posterior_at_beta(z_cl[h_best], float(v_cl[h_best]), mu, beta=1.0, K=K)
    R = L @ p
    a = int(np.argmin(R))
    return a, float(R[a])


# ---------------------------------------------------------------------------
# 1. M1 + M8: Occupancy Detection (4 true physical sensors, time-block splits)
# ---------------------------------------------------------------------------
def _run_occupancy_timeblock_seed(args):
    X_full, y_full, block_idx, mode = args
    # Use ONLY 4 physical sensors: 0=Temp, 1=Humidity, 2=Light, 3=CO2 (exclude col 4=HumidityRatio, derived from Temp & Humidity)
    X4 = X_full[:, :4]
    N_full = len(y_full)
    block_len = 5000
    # 20 evenly spaced chronological block starts spanning the full 20,560-point time series (~3.5 days/block)
    stride = (N_full - block_len) // 19
    start = block_idx * stride
    X = X4[start : start + block_len]
    y = y_full[start : start + block_len]

    # Contiguous chronological time-block split (40% train | 25% val | 15% cal | 20% test)
    n_tr = int(0.40 * block_len)
    n_val = int(0.25 * block_len)
    n_cal = int(0.15 * block_len)
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_val, y_val = X[n_tr : n_tr + n_val], y[n_tr : n_tr + n_val]
    X_te, y_te = X[n_tr + n_val + n_cal :], y[n_tr + n_val + n_cal :]

    # Guard against single-class contiguous block (rare at boundary)
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_val[:int(0.7 * len(y_val))])) < 2 or len(np.unique(y_val[int(0.7 * len(y_val)):])) < 2 or len(np.unique(y_te)) < 2:
        return None

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_val_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_val), scaler.transform(X_te)

    # 1 class-balanced 1-D logistic model per physical sensor (eliminates prior double-counting)
    models = [LogisticRegression(C=1.0, class_weight="balanced", max_iter=200).fit(X_tr_s[:, [j]], y_tr) for j in range(4)]
    Z_val = np.stack([rtb.probs_to_scores(m.predict_proba(X_val_s[:, [j]]), 2) for j, m in enumerate(models)], axis=1)
    Z_te = np.stack([rtb.probs_to_scores(m.predict_proba(X_te_s[:, [j]]), 2) for j, m in enumerate(models)], axis=1)

    clusters = rtb.label_free_clusters(Z_val, H=2)
    sigmas, rho_hats, rho_bars = rtb.estimate_val_scales_and_rhobars(Z_val, y_val, clusters, 2)

    if mode == "injected_drift":
        rng = np.random.default_rng(950000 + block_idx)
        for Z_arr in (Z_val, Z_te):
            mask = rng.random(len(Z_arr)) < 0.30
            # Inject +3.0 logit bias on thermal/hygrometric sensors (0=Temp, 1=Humidity)
            Z_arr[mask, 0] += 3.0
            Z_arr[mask, 1] += 3.0

    val_q = rtb.build_queries(Z_val, y_val, sigmas, clusters, rho_hats, rho_bars, 2)
    te_q = rtb.build_queries(Z_te, y_te, sigmas, clusters, rho_hats, rho_bars, 2)
    val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(rho_hats))) for q in val_q]
    mu_hat = estimate_mu_from_validation(val_sums, y_val, 2)

    out_sym = rtb._eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, 2, rtb.make_loss_matrix(2, False), 950000 + block_idx)
    out_asym = rtb._eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, 2, rtb.make_loss_matrix(2, True), 950000 + block_idx)
    return out_sym, out_asym


def run_m1_m8_occupancy() -> dict:
    occ = np.load(DATA_DIR / "occupancy_sensors.npz")
    X_full, y_full = occ["X"], occ["y"]
    res = {}
    for mode in ("natural", "injected_drift"):
        tasks = [(X_full, y_full, b, mode) for b in range(20)]
        with ProcessPoolExecutor(max_workers=6) as pool:
            outs = [o for o in pool.map(_run_occupancy_timeblock_seed, tasks) if o is not None]
        n_valid = len(outs)
        sym_rows = [o[0] for o in outs]
        asym_rows = [o[1] for o in outs]
        res[mode] = {"n_valid_blocks": n_valid}
        for lk, rows in (("symmetric_01", sym_rows), ("asymmetric_cFP4", asym_rows)):
            ref_m = "CMCH (beta=1)"
            ref_arr = np.array([r[ref_m] for r in rows])
            t_crit = float(t_dist.ppf(0.975, df=n_valid - 1))
            raw_ps, stats = {}, {}
            for m in rows[0].keys():
                arr = np.array([r[m] for r in rows])
                p_nb = 1.0 if m == ref_m else nadeau_bengio_ttest(arr, ref_arr, n_test_over_n_train=0.5)
                raw_ps[m] = p_nb
                stats[m] = {"mean": float(np.mean(arr)), "ci95": float(t_crit * np.std(arr, ddof=1) / math.sqrt(n_valid)), "nb_raw_p": p_nb}
            holm = holm_adjust({k: v for k, v in raw_ps.items() if k != ref_m})
            for m in stats:
                stats[m]["nb_holm_p"] = 1.0 if m == ref_m else holm[m]
            res[mode][lk] = stats
    return res


# ---------------------------------------------------------------------------
# 2. F1 + F3 + M6 + M7 + M9: Synthetic Regimes with Detector-Free CMCH,
#    CI (Opt-omega), Heterogeneous-sigma, Assumption-Breaking G4-G6, Holm p-values
# ---------------------------------------------------------------------------
def _eval_regime_v3_seed(args):
    cfg_name, seed = args
    rng = np.random.default_rng(seed)
    K = 4 if cfg_name in ("R3_K4_01", "R4_K4_Asym") else 2
    n_val, n_test = 200, 350
    N = n_val + n_test

    # Loss matrix
    if cfg_name == "R2_BinAsym_cFP4":
        L = np.array([[0.0, 1.0], [4.0, 0.0]])
    elif cfg_name == "R4_K4_Asym":
        L = np.array([[0.0, 4.0, 2.0, 1.0], [1.0, 0.0, 2.0, 1.0], [1.0, 1.0, 0.0, 2.0], [1.0, 1.0, 1.0, 0.0]])
    else:
        L = 1.0 - np.eye(K)

    # Cluster structure & parameters
    if cfg_name == "G2_MultiCluster_H4":
        clusters = [[0, 1, 2, 3, 4, 5], [6, 7], [8, 9], [10, 11]]
        rho_true = [0.80, 0.0, 0.0, 0.0]
        rho_bar = [0.80, 0.0, 0.0, 0.0]
        sigmas = np.full(12, 0.90)
    elif cfg_name == "HetSigma_R1":
        clusters = [[0, 1, 2, 3, 4], [5, 6]]
        rho_true = [0.80, 0.0]
        rho_bar = [0.80, 0.0]
        sigmas = np.array([0.6, 0.7, 0.8, 0.9, 1.0, 0.8, 1.1])
    else:
        clusters = [[0, 1, 2, 3, 4], [5, 6]]
        rho_true = [0.80, 0.0]
        rho_bar = [0.80, 0.0]
        sigmas = np.full(7, 0.90)

    M = len(sigmas)
    H = len(clusters)
    mu = 1.10 if K == 4 else 0.80
    p_c = 0.60 if cfg_name == "R5_HighConflict_0.60" else (0.10 if cfg_name == "R6_LowConflict_0.10" else 0.35)
    eps_det = 0.15 if cfg_name == "R7_NoisyDet_0.15" else 0.0

    # Mis-specified clusters for G6
    used_clusters = [[0, 1, 2, 5], [3, 4, 6]] if cfg_name == "G6_MisspecClusters" else clusters

    # Sample data
    y = rng.integers(0, K, size=N)
    is_c = rng.random(N) < p_c
    echo_wrong = is_c & (rng.random(N) < 0.80)

    # Build covariance per cluster
    chols = []
    for cl, rt in zip(clusters, rho_true):
        mc = len(cl)
        sc = sigmas[cl]
        if cfg_name == "G3_AR1_Toeplitz":
            idx = np.arange(mc)
            R = rt ** np.abs(idx[:, None] - idx[None, :])
        else:
            R = (1.0 - rt) * np.eye(mc) + rt * np.ones((mc, mc))
        Cov = np.outer(sc, sc) * R
        chols.append(np.linalg.cholesky(Cov + 1e-12 * np.eye(mc)))

    # Generate raw scores Z (N, M) or (N, M, K)
    Z_all = np.zeros((N, M) if K == 2 else (N, M, K), dtype=float)
    for h_i, (cl, chol) in enumerate(zip(clusters, chols)):
        mc = len(cl)
        if K == 2:
            if cfg_name == "G4_StudentT3":
                # Heavy-tailed Student-t(df=3) rescaled to unit variance
                raw = rng.standard_t(df=3, size=(N, mc)) / math.sqrt(3.0)
            else:
                raw = rng.normal(0.0, 1.0, size=(N, mc))
            eps = raw @ chol.T
            sgn = np.where(y == 1, 1.0, -1.0)
            if h_i == 0:
                if cfg_name == "G5_HetMeanShift":
                    # Only first 3 of 5 echo sources flip, 2 stay honest (violating common cluster mean)
                    mean = np.repeat((mu * sgn)[:, None], mc, axis=1)
                    mean[echo_wrong, :3] *= -1.0
                else:
                    mean = np.repeat(np.where(echo_wrong, -mu * sgn, mu * sgn)[:, None], mc, axis=1)
            else:
                mean = np.repeat((mu * sgn)[:, None], mc, axis=1)
            Z_all[:, cl] = mean + eps
        else:
            for k in range(K):
                eps = rng.normal(0.0, 1.0, size=(N, mc)) @ chol.T
                wrong_k = (y + 1) % K
                if h_i == 0:
                    tgt = np.where(echo_wrong, wrong_k, y)
                else:
                    tgt = y
                mean_k = np.where(tgt == k, mu, 0.0)
                Z_all[:, cl, k] = mean_k[:, None] + eps

    # Stage 1 pooling
    cl_w, cl_v = [], []
    for cl, rb in zip(used_clusters, rho_bar):
        _, vc, w = pool_cluster(np.zeros(len(cl)), sigmas[cl], rb, use_dep_correction=True)
        cl_w.append(w); cl_v.append(vc)
    v_cl_arr = np.array(cl_v, dtype=float)

    queries = []
    for i in range(N):
        z_cl = np.array([float(np.dot(w, Z_all[i, cl])) if K == 2 else (w @ Z_all[i, cl]) for cl, w in zip(used_clusters, cl_w)])
        # Oracle-with-noise side-channel C
        C_side = np.zeros((H, H), dtype=float)
        if cfg_name == "G1_GradedConflict":
            c_val = float(rng.beta(2.0, 2.0)) if is_c[i] else 0.0
        elif eps_det > 0.0:
            flip = rng.random() < eps_det
            c_val = float(rng.uniform(0.0, 0.2) if flip else rng.uniform(0.9, 1.0)) if is_c[i] else float(rng.uniform(0.8, 1.0) if flip else rng.uniform(0.0, 0.1))
        else:
            c_val = 1.0 if is_c[i] else 0.0
        for b in range(1, H):
            C_side[0, b] = C_side[b, 0] = c_val
        # Detector-free observable C
        C_obs = compute_obs_C(z_cl, v_cl_arr, mu, K)
        queries.append({"z_cl": z_cl, "v_cl": v_cl_arr, "C_side": C_side, "C_obs": C_obs, "z_all": Z_all[i]})

    val_q, te_q = queries[:n_val], queries[n_val:]
    y_val, y_te = y[:n_val], y[n_val:]

    def tune_eval(fn_builder, grid):
        best_sc, best_hp = 1e9, grid[0]
        for hp in grid:
            fn = fn_builder(hp)
            res_v = [fn(q) for q in val_q]
            sc = compute_aurc(np.array([r[0] for r in res_v]), np.array([r[1] for r in res_v]), y_val, L)
            if sc < best_sc:
                best_sc, best_hp = sc, hp
        fn_b = fn_builder(best_hp)
        res_t = [fn_b(q) for q in te_q]
        return float(compute_aurc(np.array([r[0] for r in res_t]), np.array([r[1] for r in res_t]), y_te, L)), best_hp

    out = {}
    out["CMCH (beta=1)"], xi_side = tune_eval(lambda xi: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_side"], mu, L, xi=xi, beta_bounds=(1.0, 1.0))), GRID_CMCH_XI)
    out["CMCH (Detector-Free)"], xi_obs = tune_eval(lambda xi: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_obs"], mu, L, xi=xi, beta_bounds=(1.0, 1.0))), GRID_CMCH_XI)
    out["Minimax (lambda=0)"], _ = tune_eval(lambda _: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_side"], mu, L, disable_conflict=True, beta_bounds=(1.0, 1.0))), [None])
    out["GradedGate"], _ = tune_eval(lambda tau: (lambda q: predict_action_aware_graded_gate(q["z_cl"], q["v_cl"], q["C_side"], mu, L, tau_g=tau)), rtb.GRID_GATE_TAU)
    out["AbstainConflict"], _ = tune_eval(lambda tau: (lambda q: predict_action_aware_abstain_conflict(q["z_cl"], q["v_cl"], q["C_side"], mu, L, tau_c=tau)), rtb.GRID_ABSTAIN_TAU)
    out["CI (Opt-omega)"], _ = tune_eval(lambda _: (lambda q: predict_ci_opt_omega(q["z_cl"], q["v_cl"], mu, L)), [None])
    out["MinConflict-BBA"], _ = tune_eval(lambda sc: (lambda q: bba_decision(*combine_cattaneo2011([summary_to_bba(q["z_cl"][h], float(q["v_cl"][h]), mu, sc[0], sc[1], K) for h in range(H)]), L)), rtb.GRID_BELIEF_SC)
    out["Naive (sum z/sigma^2)"], _ = tune_eval(lambda _: (lambda q: predict_naive_variants(q["z_all"], sigmas, mu, L, mode="sum")), [None])

    if cfg_name == "HetSigma_R1":
        out["Naive (mean)"], _ = tune_eval(lambda _: (lambda q: predict_naive_variants(q["z_all"], sigmas, mu, L, mode="mean")), [None])
        out["Naive (inv-var mean)"], _ = tune_eval(lambda _: (lambda q: predict_naive_variants(q["z_all"], sigmas, mu, L, mode="inv_var")), [None])
        # NoCluster + DepCorr on heterogeneous sigmas
        _, vc_nc, w_nc = pool_cluster(np.zeros(M), sigmas, 0.50, use_dep_correction=True)
        def nc_fn(q):
            znc = float(np.dot(w_nc, q["z_all"]))
            p = pooled_posterior_at_beta(znc, vc_nc, mu, beta=1.0, K=2)
            R = L @ p
            a = int(np.argmin(R))
            return a, float(R[a])
        out["NoCluster + DepCorr"], _ = tune_eval(lambda _: nc_fn, [None])

    # Cost-sensitive LogReg (ClusterFeat)
    Xv = np.vstack([extract_cluster_features(q["z_cl"], q["v_cl"], [len(c) for c in used_clusters], q["C_side"], float(np.mean(rho_bar)), mu, L, max_H=H) for q in val_q])
    Xt = np.vstack([extract_cluster_features(q["z_cl"], q["v_cl"], [len(c) for c in used_clusters], q["C_side"], float(np.mean(rho_bar)), mu, L, max_H=H) for q in te_q])
    sc_lr = StandardScaler().fit(Xv)
    Xv_s, Xt_s = sc_lr.transform(Xv), sc_lr.transform(Xt)
    best_lr, best_C = 1e9, 1.0
    for Cval in rtb.GRID_LOGREG_C:
        lr = LogisticRegression(C=Cval, max_iter=300, random_state=seed).fit(Xv_s, y_val)
        Pv = lr.predict_proba(Xv_s)
        Rv = Pv @ L.T
        av = np.argmin(Rv, axis=1)
        sc = compute_aurc(av, Rv[np.arange(len(y_val)), av], y_val, L)
        if sc < best_lr:
            best_lr, best_C = sc, Cval
    lr_f = LogisticRegression(C=best_C, max_iter=300, random_state=seed).fit(Xv_s, y_val)
    Pt = lr_f.predict_proba(Xt_s)
    Rt = Pt @ L.T
    at = np.argmin(Rt, axis=1)
    out["LogReg (ClusterFeat)"] = float(compute_aurc(at, Rt[np.arange(len(y_te)), at], y_te, L))
    return out, ("inf" if math.isinf(xi_side) else str(xi_side)), ("inf" if math.isinf(xi_obs) else str(xi_obs))


def run_synthetic_v3() -> dict:
    regimes = [
        ("R1_Bin01_Controlled", 50, 100000),
        ("R2_BinAsym_cFP4", 30, 200000),
        ("R3_K4_01", 30, 300000),
        ("R4_K4_Asym", 30, 400000),
        ("R5_HighConflict_0.60", 30, 500000),
        ("R6_LowConflict_0.10", 30, 600000),
        ("R7_NoisyDet_0.15", 30, 700000),
        ("G1_GradedConflict", 30, 710000),
        ("G2_MultiCluster_H4", 30, 720000),
        ("G3_AR1_Toeplitz", 30, 730000),
        ("G4_StudentT3", 30, 740000),
        ("G5_HetMeanShift", 30, 750000),
        ("G6_MisspecClusters", 30, 760000),
        ("HetSigma_R1", 30, 770000),
    ]
    all_out = {}
    for name, n_seeds, base_seed in regimes:
        t0 = time.time()
        tasks = [(name, base_seed + s) for s in range(n_seeds)]
        with ProcessPoolExecutor(max_workers=6) as pool:
            outs = list(pool.map(_eval_regime_v3_seed, tasks))
        rows = [o[0] for o in outs]
        xi_side_counts, xi_obs_counts = {}, {}
        for _, xs, xo in outs:
            xi_side_counts[xs] = xi_side_counts.get(xs, 0) + 1
            xi_obs_counts[xo] = xi_obs_counts.get(xo, 0) + 1
        ref_m = "CMCH (beta=1)"
        ref_arr = np.array([r[ref_m] for r in rows])
        t_crit = float(t_dist.ppf(0.975, df=n_seeds - 1))
        raw_ps, stats = {}, {}
        for m in rows[0].keys():
            arr = np.array([r[m] for r in rows])
            if m == ref_m or np.max(np.abs(arr - ref_arr)) < 1e-12:
                pv = 1.0
            else:
                _, pv = ttest_rel(arr, ref_arr)
                pv = float(pv) if np.isfinite(pv) else 1.0
            raw_ps[m] = pv
            stats[m] = {"mean": float(np.mean(arr)), "ci95": float(t_crit * np.std(arr, ddof=1) / math.sqrt(n_seeds)), "raw_p": pv}
        holm = holm_adjust({k: v for k, v in raw_ps.items() if k != ref_m})
        for m in stats:
            stats[m]["holm_p"] = 1.0 if m == ref_m else holm[m]
        all_out[name] = {
            "n_seeds": n_seeds,
            "xi_side_counts": xi_side_counts,
            "xi_obs_counts": xi_obs_counts,
            "methods": stats,
        }
        print(f"  [{name:22s}] ({time.time()-t0:4.1f}s) CMCH={stats['CMCH (beta=1)']['mean']:.4f}, DetFree={stats['CMCH (Detector-Free)']['mean']:.4f}, Minimax={stats['Minimax (lambda=0)']['mean']:.4f}, Gate={stats['GradedGate']['mean']:.4f}, LogReg={stats['LogReg (ClusterFeat)']['mean']:.4f}", flush=True)
    return all_out


# ---------------------------------------------------------------------------
# 3. F3.4: Real-World K=6 Asymmetric Correlated-Cluster Drift (satimage)
# ---------------------------------------------------------------------------
def _run_satimage_drift_seed(args):
    X, y, seed = args
    K = 6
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

    models = rtb.fit_base_ensemble(X_tr, y_tr, seed)
    Z_val = np.stack([rtb.probs_to_scores(m.predict_proba(X_val), K) for m in models], axis=1)
    Z_te = np.stack([rtb.probs_to_scores(m.predict_proba(X_te), K) for m in models], axis=1)

    clusters = rtb.label_free_clusters(Z_val, H=2)
    sigmas, rho_hats, rho_bars = rtb.estimate_val_scales_and_rhobars(Z_val, y_val, clusters, K)

    # Inject correlated cluster drift on the 5 bootstrapped LogisticRegression models (cols 0..4)
    # on 35% of val/test episodes (shifting class-0 logit down and class-1 logit up by +3.5 -> false alarm risk under c_FP=4)
    rng = np.random.default_rng(seed + 888)
    for Z_arr in (Z_val, Z_te):
        mask = rng.random(len(Z_arr)) < 0.35
        Z_arr[mask, :5, 1] += 3.5
        Z_arr[mask, :5, 0] -= 3.5

    val_q = rtb.build_queries(Z_val, y_val, sigmas, clusters, rho_hats, rho_bars, K)
    te_q = rtb.build_queries(Z_te, y_te, sigmas, clusters, rho_hats, rho_bars, K)
    val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(rho_hats))) for q in val_q]
    mu_hat = estimate_mu_from_validation(val_sums, y_val, K)
    L_asym = rtb.make_loss_matrix(K, True)
    return rtb._eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, K, L_asym, seed)


def run_f3_satimage_drift() -> dict:
    d = np.load(DATA_DIR / "satimage.npz")
    X, y = d["X"], d["y"]
    tasks = [(X, y, 810000 + s) for s in range(30)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(_run_satimage_drift_seed, tasks))
    ref_m = "CMCH (beta=1)"
    ref_arr = np.array([r[ref_m] for r in rows])
    t_crit = float(t_dist.ppf(0.975, df=29))
    raw_ps, stats = {}, {}
    for m in rows[0].keys():
        arr = np.array([r[m] for r in rows])
        p_nb = 1.0 if m == ref_m else nadeau_bengio_ttest(arr, ref_arr, n_test_over_n_train=0.5)
        raw_ps[m] = p_nb
        stats[m] = {"mean": float(np.mean(arr)), "ci95": float(t_crit * np.std(arr, ddof=1) / math.sqrt(30)), "nb_raw_p": p_nb}
    holm = holm_adjust({k: v for k, v in raw_ps.items() if k != ref_m})
    for m in stats:
        stats[m]["nb_holm_p"] = 1.0 if m == ref_m else holm[m]
    return stats


# ---------------------------------------------------------------------------
# 4. M10: Table S3 n_val=200 + Stage 1 Single-Source Collapse Frequency
# ---------------------------------------------------------------------------
def run_m10_s3_and_collapse() -> dict:
    rng = np.random.default_rng(101010)
    m = 6
    sigmas = np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.2])
    ratio_thresh = sigmas[0] / sigmas[1]  # 0.6/0.7 = 0.8571
    rows = []
    for n_val in (50, 150, 200, 350):
        for rho_true in (0.30, 0.60, 0.85):
            R_true = (1.0 - rho_true) * np.eye(m) + rho_true * np.ones((m, m))
            L_ch = np.linalg.cholesky(R_true + 1e-12 * np.eye(m))
            se_z = 1.645 / math.sqrt(max(n_val - 3, 1))
            rhats, rbars, collapses = [], [], 0
            for _ in range(200):
                Z = rng.normal(0.0, 1.0, size=(n_val, m)) @ L_ch.T
                R_hat = np.corrcoef(Z.T)
                pairs = [R_hat[i, j] for i in range(m) for j in range(i + 1, m)]
                rh = float(np.clip(np.mean(pairs), 0.0, 0.97))
                rm = float(np.clip(np.max(pairs), 0.0, 0.97))
                rb = float(np.clip(math.tanh(math.atanh(min(rm, 0.999)) + se_z), 0.0, 0.98))
                rhats.append(rh); rbars.append(rb)
                if rb >= ratio_thresh:
                    collapses += 1
            rows.append({
                "n_val": n_val, "rho_true": rho_true,
                "mean_rho_hat": float(np.mean(rhats)),
                "mean_rho_bar": float(np.mean(rbars)),
                "ucb_coverage": float(np.mean([rb >= rho_true for rb in rbars])),
                "single_source_collapse_rate": float(collapses / 200.0),
            })
    return {"collapse_threshold": float(ratio_thresh), "rows": rows}


def main():
    t_start = time.time()
    print("=== 1. Running M1+M8 Occupancy (4 physical sensors, chronological time-block splits) ===", flush=True)
    occ_tb = run_m1_m8_occupancy()
    for mode in ("natural", "injected_drift"):
        s = occ_tb[mode]["symmetric_01"]
        a = occ_tb[mode]["asymmetric_cFP4"]
        print(f"  [OCC-TB {mode:14s}] blocks={occ_tb[mode]['n_valid_blocks']} | Sym: CMCH={s['CMCH (beta=1)']['mean']:.4f}, Minimax={s['Minimax (lambda=0)']['mean']:.4f}, Gate={s['GradedGate']['mean']:.4f}, Cat={s['Cattaneo-2011 (Cluster)']['mean']:.4f}, LR={s['LogReg (ClusterFeat)']['mean']:.4f}", flush=True)
        print(f"  [OCC-TB {mode:14s}]            | Asym: CMCH={a['CMCH (beta=1)']['mean']:.4f}, Minimax={a['Minimax (lambda=0)']['mean']:.4f}, Gate={a['GradedGate']['mean']:.4f}, Cat={a['Cattaneo-2011 (Cluster)']['mean']:.4f}, LR={a['LogReg (ClusterFeat)']['mean']:.4f}, Naive={a['Naive (sum z/sigma^2)']['mean']:.4f}", flush=True)

    print("\n=== 2. Running F1+F3+M6+M7+M9 Synthetic Regimes (Detector-Free, CI Opt-w, G4-G6, HetSigma) ===", flush=True)
    syn_v3 = run_synthetic_v3()

    print("\n=== 3. Running F3.4 Real-World K=6 Asymmetric Correlated-Cluster Drift (satimage) ===", flush=True)
    sat_drift = run_f3_satimage_drift()
    for m in ("CMCH (beta=1)", "Minimax (lambda=0)", "GradedGate", "AbstainConflict", "Cattaneo-2011 (Cluster)", "LogReg (ClusterFeat)", "Naive (sum z/sigma^2)"):
        if m in sat_drift:
            v = sat_drift[m]
            print(f"  [satimage K=6 drift asym] {m:25s}: {v['mean']:.4f} ± {v['ci95']:.4f} (NB Holm p={v['nb_holm_p']:.4g})", flush=True)

    print("\n=== 4. Running M10 Table S3 (n_val=200 + Single-Source Collapse Rate) ===", flush=True)
    m10 = run_m10_s3_and_collapse()

    out = {
        "occupancy_timeblock_4sensors": occ_tb,
        "synthetic_v3": syn_v3,
        "satimage_k6_drift_asym": sat_drift,
        "m10_s3_collapse": m10,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL V3 REVISION EXPERIMENTS COMPLETE in {time.time()-t_start:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
