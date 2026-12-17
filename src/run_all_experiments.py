#!/usr/bin/env python3
"""
Master Reproducibility Script for the IJAR Submission:
  "Decoupling Statistical Dependence from Semantic Contradiction in Evidence Fusion"

Executes every numerical experiment, table, figure, and statistical check from fixed seeds:
  - Tables 1 & 2: Worked analytical examples (mu=0.5, rho_-=0, rho_bar=1.0 boundary, attainable risk check)
  - Stress Tests S1-S3:
      * S1: Equicorrelation variance bound vs true variance & naive pooling (heterogeneous sigma)
      * S2: 4-regime non-equicorrelated / misspecified variance check with HETEROGENEOUS
            sigma=[0.6, 0.7, 0.8, 0.9, 1.0, 1.2] (so w* != w_naive), reporting BOTH
            (a) one-sided test of E[e^2] <= V_bound and (b) paired t-test of w* vs w_naive
      * S3: Residual-based rho_hat estimation with Fisher-z 95% UCB
  - Table 3 (and ESM S4-S5): 50-seed Controlled & Non-Oracle Binary 0-1 benchmarks (28 methods,
    extended 9-point xi grid including xi=inf so no artificial truncation at xi=12)
  - Table 4: 7-regime stress benchmark (R1=50 seeds aligned with Table 3; R2-R7=30 seeds) +
    3 pre-declared generator variants (G1-G3, 30 seeds each), including cost-sensitive
    LogReg (ClusterFeat) and CMCH (beta=1) with mean +- 95% CI and Holm-adjusted p-values
  - 64-Cell Regime Map (50 seeds/cell = 3,200 cell-seeds): Exact GradedGate formula matching
    fusion_core.py, reporting overall Holm wins (X/64) AND asymmetric c_FP=4 Holm wins (Y/32)
  - Table 6 (LTT 10^6 Population-Risk Verification): Evaluated on BOTH R1 (Binary 0-1, Clopper-Pearson)
    and R2 (Asymmetric bounded loss c_FP=4, L_max=4.0, Hoeffding-Bentkus UCB)
  - Figures 1-3 (300 DPI PNGs)
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import ttest_rel, ttest_1samp, t as t_dist, beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parent
RESULTS_DIR = REPO_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(THIS_DIR))
from fusion_core import (
    pool_cluster,
    pool_cluster_shrinkage,
    compute_lambda1,
    estimate_mu_from_validation,
    extract_summary_features,
    extract_cluster_features,
    predict_cmch,
    predict_naive_variants,
    predict_oracle_bayes,
    predict_action_aware_abstain_conflict,
    predict_action_aware_graded_gate,
    predict_tv_hull,
    predict_credal_meu,
    predict_ci_clusteravg,
    summary_to_bba,
    bba_decision,
    combine_ds,
    combine_sl,
    combine_cautious,
    combine_florea,
    combine_cattaneo2011,
    combine_qmd_two_level,
    compute_aurc,
    clopper_pearson_ucb,
    hoeffding_bentkus_ucb,
)

# Extended 9-point xi grid (equal tuning budget; includes xi=inf -> lambda_inf = 1{lambda_1 == 1})
GRID_CMCH_XI = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf")]
GRID_BELIEF_SC = [(s, c) for s in (0.5, 1.0, 2.0) for c in (0.25, 1.0, 4.0)]
GRID_GATE_TAU = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70]
GRID_ABSTAIN_TAU = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GRID_LOGREG_C = [0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
GRID_GBM_CFG = [(d, lr) for d in (2, 3, 4) for lr in (0.05, 0.1, 0.2)]


def holm_adjust(p_vals: dict[str, float]) -> dict[str, float]:
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run_max = {}, 0.0
    for idx, (k, p) in enumerate(items):
        run_max = max(run_max, min(1.0, p * (m - idx)))
        adj[k] = run_max
    return adj


def bh_fdr_adjust(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        val = min(prev, p_vals[i] * m / (rank_idx + 1))
        q[i] = val
        prev = val
    return [float(x) for x in q]


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _sample_equicorr_noise(rng, m: int, sigmas: np.ndarray, rho: float, d: int = 1) -> np.ndarray:
    if m == 1 or rho <= 0.0:
        eps = rng.normal(0.0, 1.0, size=(m, d))
    else:
        common = rng.normal(0.0, 1.0, size=(1, d))
        indiv = rng.normal(0.0, 1.0, size=(m, d))
        eps = math.sqrt(rho) * common + math.sqrt(max(1.0 - rho, 0.0)) * indiv
    out = eps * sigmas[:, None]
    return out[:, 0] if d == 1 else out


def _sample_ar1_noise(rng, m: int, sigmas: np.ndarray, rho: float, d: int = 1) -> np.ndarray:
    idx = np.arange(m)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    Cov = np.outer(sigmas, sigmas) * R
    L = np.linalg.cholesky(Cov + 1e-12 * np.eye(m))
    z = rng.normal(0.0, 1.0, size=(m, d))
    out = L @ z
    return out[:, 0] if d == 1 else out


# ==============================================================================
# PART 1: TABLES 1 & 2 (WORKED ANALYTICAL EXAMPLES)
# ==============================================================================

def run_tables_1_2() -> dict:
    mu = 0.5
    L01 = np.array([[0.0, 1.0], [1.0, 0.0]])

    t1_rows = []
    for rbar in (0.0, 0.2, 0.5, 0.8, 0.9, 1.0):
        z_p, v_p, _ = pool_cluster(np.ones(5), np.ones(5), rbar, use_dep_correction=True)
        z_m, v_m, _ = pool_cluster(np.array([-1.0]), np.array([1.0]), 0.0, use_dep_correction=True)
        lam_p, lam_m = 1.0 / v_p, 1.0 / v_m
        w_p = lam_p / (lam_p + lam_m)
        w_m = lam_m / (lam_p + lam_m)
        C_mat = np.array([[0.0, 1.0], [1.0, 0.0]])
        lam1 = compute_lambda1(np.array([w_p, w_m]), C_mat)
        lam2 = lam1 ** 2
        lam4 = lam1 ** 4
        _, r_xi1 = predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, xi=1.0, beta_bounds=(0.85, 1.15))
        _, r_xi2 = predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, xi=2.0, beta_bounds=(0.85, 1.15))
        _, r_xi4 = predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, xi=4.0, beta_bounds=(0.85, 1.15))
        _, r_b1 = predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, xi=1.0, beta_bounds=(1.0, 1.0))

        # Single-source beta=1 limit at rho_bar=1.0 is sigmoid(2 * 1.0 * 0.5) = 0.731059
        single_source_limit = 1.0 / (1.0 + math.exp(-2.0 * 1.0 * mu * 1.0 / 1.0))
        assert r_xi1 <= single_source_limit + 1e-9, f"Exceeds single-source beta=1 limit: {r_xi1} > {single_source_limit}"
        t1_rows.append({
            "rho_bar": rbar,
            "v_plus": float(v_p),
            "omega_plus": float(w_p),
            "lambda1": float(lam1),
            "lambda2": float(lam2),
            "lambda4": float(lam4),
            "min_R_xi1": float(r_xi1),
            "min_R_xi2": float(r_xi2),
            "min_R_xi4": float(r_xi4),
            "min_R_xi1_beta1": float(r_b1),
        })

    z_all = np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
    sig_all = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 1.1])
    z_p, v_p, _ = pool_cluster(z_all[:5], sig_all[:5], 0.85, use_dep_correction=True)
    z_m, v_m, _ = pool_cluster(z_all[5:], sig_all[5:], 0.0, use_dep_correction=True)
    lam_p, lam_m = 1.0 / v_p, 1.0 / v_m
    w_p = lam_p / (lam_p + lam_m)
    w_m = lam_m / (lam_p + lam_m)
    C_mat = np.array([[0.0, 1.0], [1.0, 0.0]])
    lam1 = compute_lambda1(np.array([w_p, w_m]), C_mat)

    t2 = {
        "mu": mu,
        "v_plus": float(v_p),
        "v_minus": float(v_m),
        "omega_plus": float(w_p),
        "omega_minus": float(w_m),
        "lambda1": float(lam1),
        "z_pool_sum": float(lam_p * z_p + lam_m * z_m),
        "z_pool_norm": float(w_p * z_p + w_m * z_m),
        "rows": {},
    }
    for name, fn in [
        ("Naive (sum z/sigma^2)", lambda: predict_naive_variants(z_all, sig_all, mu, L01, mode="sum_llr")),
        ("Naive (inv-var mean)", lambda: predict_naive_variants(z_all, sig_all, mu, L01, mode="inv_var_mean")),
        ("Naive (mean)", lambda: predict_naive_variants(z_all, sig_all, mu, L01, mode="mean")),
        ("Minimax (lambda=0)", lambda: predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, disable_conflict=True, beta_bounds=(1.0, 1.0))),
        ("CMCH (xi=1, B={0.85,1.15})", lambda: predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, xi=1.0, beta_bounds=(0.85, 1.15))),
        ("CMCH (xi=2, B={0.85,1.15})", lambda: predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, xi=2.0, beta_bounds=(0.85, 1.15))),
        ("CMCH (xi=1, beta=1)", lambda: predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, xi=1.0, beta_bounds=(1.0, 1.0))),
        ("GradedGate (tau_g=0.15)", lambda: predict_action_aware_graded_gate(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, tau_g=0.15)),
        ("AbstainConflict (tau_c=0.5)", lambda: predict_action_aware_abstain_conflict(np.array([z_p, z_m]), np.array([v_p, v_m]), C_mat, mu, L01, tau_c=0.5)),
        ("TV-Hull", lambda: predict_tv_hull(np.array([z_p, z_m]), np.array([v_p, v_m]), mu, L01)),
        ("Credal-MEU", lambda: predict_credal_meu(np.array([z_p, z_m]), np.array([v_p, v_m]), mu, L01)),
    ]:
        act, rsk = fn()
        t2["rows"][name] = {"action": int(act), "risk": float(rsk)}

    return {"table1": t1_rows, "table2": t2}


# ==============================================================================
# PART 2: STRESS TESTS S1-S3 (ESM TABLES S1-S3)
# ==============================================================================

def run_stress_tests() -> dict:
    m = 6
    sigmas = np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.2])
    s1_rows = []
    for rho_true, rho_bar in [(0.0, 0.0), (0.3, 0.5), (0.5, 0.5), (0.5, 0.8), (0.8, 0.8), (0.8, 0.9), (0.9, 0.95)]:
        _, v_bound, w_star = pool_cluster(np.zeros(m), sigmas, rho_bar, use_dep_correction=True)
        _, v_naive, w_naive = pool_cluster(np.zeros(m), sigmas, 0.0, use_dep_correction=False)
        R_true = (1.0 - rho_true) * np.eye(m) + rho_true * np.ones((m, m))
        Cov = np.outer(sigmas, sigmas) * R_true
        v_true_star = float(w_star @ Cov @ w_star)
        v_true_naive = float(w_naive @ Cov @ w_naive)
        s1_rows.append({
            "rho_true": rho_true, "rho_bar": rho_bar,
            "v_bound": float(v_bound), "v_true_star": v_true_star,
            "v_naive_est": float(v_naive), "v_true_naive": v_true_naive,
            "ratio_bound_over_true": float(v_bound / v_true_star),
            "ratio_naive_over_true": float(v_naive / v_true_naive),
            "conservative": bool(v_bound >= v_true_star - 1e-12),
        })

    # S2: Heterogeneous sigmas = [0.6, 0.7, 0.8, 0.9, 1.0, 1.2] (so w* != w_naive)
    # Reports BOTH: (a) one-sided test of E[e^2] <= V_bound, and (b) paired t-test of w* vs w_naive
    rng2 = np.random.default_rng(2002)
    N2 = 2000
    idx = np.arange(m)
    regimes_s2 = [
        ("Equicorrelated (rho=0.60, rho_bar=0.70)", (1 - 0.6) * np.eye(m) + 0.6 * np.ones((m, m)), 0.70),
        ("AR(1) Toeplitz (rho=0.75, rho_bar=0.75)", 0.75 ** np.abs(idx[:, None] - idx[None, :]), 0.75),
        ("2-Block (0.80 within, 0.20 between, rho_bar=0.80)", np.where((idx[:, None] // 3) == (idx[None, :] // 3), 0.80, 0.20) * (1 - np.eye(m)) + np.eye(m), 0.80),
        ("Misspecified bound (true rho=0.85 > rho_bar=0.60)", (1 - 0.85) * np.eye(m) + 0.85 * np.ones((m, m)), 0.60),
    ]
    s2_rows = []
    for label, R_mat, rbar in regimes_s2:
        Cov = np.outer(sigmas, sigmas) * R_mat
        L_chol = np.linalg.cholesky(Cov + 1e-12 * np.eye(m))
        _, v_bound, w_star = pool_cluster(np.zeros(m), sigmas, rbar, use_dep_correction=True)
        _, v_naive, w_naive = pool_cluster(np.zeros(m), sigmas, 0.0, use_dep_correction=False)
        assert not np.allclose(w_star, w_naive, atol=1e-4), "Expected w* != w_naive under heterogeneous sigma!"

        Z = rng2.normal(0.0, 1.0, size=(N2, m)) @ L_chol.T
        sq_err_star = (Z @ w_star) ** 2
        sq_err_naive = (Z @ w_naive) ** 2
        emp_var_star = float(np.mean(sq_err_star))
        emp_var_naive = float(np.mean(sq_err_naive))

        # (a) One-sided test of H0: E[e^2] <= V_bound vs H1: E[e^2] > V_bound
        t_bound, p_bound_two = ttest_1samp(sq_err_star, popmean=v_bound)
        p_bound_gt = float(p_bound_two / 2.0) if t_bound > 0 else float(1.0 - p_bound_two / 2.0)

        # (b) Paired t-test of w* squared error vs w_naive squared error (with machine-eps guard)
        diff = sq_err_star - sq_err_naive
        if np.max(np.abs(diff)) < 1e-12:
            t_pair, p_pair = 0.0, 1.0
        else:
            t_pair, p_pair = ttest_rel(sq_err_star, sq_err_naive)
            t_pair = float(t_pair) if np.isfinite(t_pair) else 0.0
            p_pair = float(p_pair) if np.isfinite(p_pair) else 1.0

        s2_rows.append({
            "regime": label, "m": m, "sigmas": sigmas.tolist(), "N": N2, "rho_bar": rbar,
            "v_bound": float(v_bound), "emp_var_star": emp_var_star,
            "v_naive_est": float(v_naive), "emp_var_naive": emp_var_naive,
            "t_vs_vbound": float(t_bound), "p_exceeds_vbound": p_bound_gt,
            "t_star_vs_naive": t_pair, "p_star_vs_naive": p_pair,
            "bound_holds": bool(p_bound_gt >= 0.05),
        })

    # S3: Residual-based rho_hat estimation with Fisher-z 95% UCB
    rng3 = np.random.default_rng(3003)
    sigs3 = np.full(m, 0.8)
    s3_rows = []
    for n_val in (50, 150, 350):
        for rho_true in (0.3, 0.6, 0.85):
            r_hats, r_bars, covered = [], [], []
            for _ in range(200):
                Z = _sample_equicorr_noise(rng3, m, sigs3, rho_true, d=n_val)
                C_emp = np.corrcoef(Z)
                pairs = [C_emp[i, j] for i in range(m) for j in range(i + 1, m)]
                rh = float(np.clip(np.mean(pairs), 0.0, 0.98))
                rm = float(np.clip(np.max(pairs), 0.0, 0.98))
                rb = float(np.clip(np.tanh(np.arctanh(min(rm, 0.999)) + 1.645 / math.sqrt(max(n_val - 3, 1))), 0.0, 0.98))
                r_hats.append(rh); r_bars.append(rb); covered.append(rb >= rho_true)
            s3_rows.append({
                "n_val": n_val, "rho_true": rho_true,
                "mean_rho_hat": float(np.mean(r_hats)),
                "mean_rho_bar": float(np.mean(r_bars)),
                "ucb_coverage": float(np.mean(covered)),
            })

    return {"s1": s1_rows, "s2": s2_rows, "s3": s3_rows}


# ==============================================================================
# PART 3: SYNTHETIC DATA GENERATOR (STANDARD + G1/G2/G3 VARIANTS)
# ==============================================================================

def generate_dataset(
    n: int,
    seed: int,
    K: int = 2,
    m_echo: int = 5,
    m_ind: int = 2,
    rho_echo: float = 0.80,
    rho_ind: float = 0.0,
    conflict_rate: float = 0.35,
    echo_wrong_rate: float = 0.80,
    mu: float = 0.80,
    sig_echo_val: float = 0.90,
    sig_ind_val: float = 0.90,
    det_err_rate: float = 0.0,
    noisy_cluster_swap: float = 0.0,
    est_rho_bar: bool = False,
    variant: str = "standard",
    n_val_est: int = 200,
) -> list[dict]:
    rng = np.random.default_rng(seed)

    if variant == "G2_H4":
        clusters_true = [list(range(0, 6)), [6, 7], [8, 9], [10, 11]]
        sig_all = np.array([sig_echo_val] * 6 + [sig_ind_val] * 6, dtype=float)
        rho_true_list = [rho_echo, 0.0, 0.0, 0.0]
    else:
        clusters_true = [list(range(0, m_echo)), list(range(m_echo, m_echo + m_ind))]
        sig_all = np.array([sig_echo_val] * m_echo + [sig_ind_val] * m_ind, dtype=float)
        rho_true_list = [rho_echo, rho_ind]

    M = len(sig_all)
    H = len(clusters_true)

    if est_rho_bar:
        rng_est = np.random.default_rng(seed + 7777)
        rho_bars, rho_hats = [], []
        for cl, rt in zip(clusters_true, rho_true_list):
            if len(cl) <= 1:
                rho_hats.append(0.0); rho_bars.append(0.0)
            else:
                Z_res = _sample_equicorr_noise(rng_est, len(cl), sig_all[cl], rt, d=n_val_est)
                C_emp = np.corrcoef(Z_res)
                pairs = [C_emp[a, b] for a in range(len(cl)) for b in range(a + 1, len(cl))]
                rh = float(np.clip(np.mean(pairs), 0.0, 0.97))
                rm = float(np.clip(np.max(pairs), 0.0, 0.97))
                rb = float(np.clip(np.tanh(np.arctanh(min(rm, 0.999)) + 1.645 / math.sqrt(max(n_val_est - 3, 1))), 0.0, 0.98))
                rho_hats.append(rh); rho_bars.append(rb)
    else:
        rho_hats = list(rho_true_list)
        rho_bars = list(rho_true_list)

    clusters_used = [list(c) for c in clusters_true]
    if noisy_cluster_swap > 0.0 and H == 2 and len(clusters_used[0]) >= 2 and len(clusters_used[1]) >= 1:
        if rng.random() < noisy_cluster_swap:
            s0 = clusters_used[0].pop()
            s1 = clusters_used[1].pop()
            clusters_used[0].append(s1)
            clusters_used[1].append(s0)

    w_corr, v_corr, w_uncorr, v_uncorr, w_shr, v_shr = [], [], [], [], [], []
    for cl, rb, rh in zip(clusters_used, rho_bars, rho_hats):
        _, vc, wc = pool_cluster(np.zeros(len(cl)), sig_all[cl], rb, use_dep_correction=True)
        _, vu, wu = pool_cluster(np.zeros(len(cl)), sig_all[cl], 0.0, use_dep_correction=False)
        _, vs, ws = pool_cluster_shrinkage(np.zeros(len(cl)), sig_all[cl], rh, shrinkage_alpha=0.25)
        w_corr.append(wc); v_corr.append(vc)
        w_uncorr.append(wu); v_uncorr.append(vu)
        w_shr.append(ws); v_shr.append(vs)

    mean_rb = float(np.mean(rho_bars))
    _, v_nocl_corr, w_nocl_corr = pool_cluster(np.zeros(M), sig_all, mean_rb, use_dep_correction=True)
    _, v_nocl_uncorr, w_nocl_uncorr = pool_cluster(np.zeros(M), sig_all, 0.0, use_dep_correction=False)

    queries = []
    for _ in range(n):
        y = int(rng.integers(0, K))
        is_conflict = bool(rng.random() < conflict_rate)
        severity = float(rng.beta(2.0, 2.0)) if (is_conflict and variant == "G1_graded") else (1.0 if is_conflict else 0.0)

        if K == 2:
            sign_y = 1.0 if y == 1 else -1.0
            z_all = np.zeros(M, dtype=float)
            for h_idx, (cl, rt) in enumerate(zip(clusters_true, rho_true_list)):
                if h_idx == 0 and is_conflict and rng.random() < echo_wrong_rate:
                    mean_h = (1.0 - 2.0 * severity) * mu * sign_y
                else:
                    mean_h = mu * sign_y
                eps = _sample_ar1_noise(rng, len(cl), sig_all[cl], rt, d=1) if variant == "G3_ar1" else _sample_equicorr_noise(rng, len(cl), sig_all[cl], rt, d=1)
                z_all[cl] = mean_h + eps
        else:
            z_all = np.zeros((M, K), dtype=float)
            wrong_y = (y + int(rng.integers(1, K))) % K
            for h_idx, (cl, rt) in enumerate(zip(clusters_true, rho_true_list)):
                mean_vec = np.zeros(K, dtype=float)
                if h_idx == 0 and is_conflict and rng.random() < echo_wrong_rate:
                    mean_vec[wrong_y] = mu * severity
                    mean_vec[y] = mu * (1.0 - severity)
                else:
                    mean_vec[y] = mu
                eps = _sample_ar1_noise(rng, len(cl), sig_all[cl], rt, d=K) if variant == "G3_ar1" else _sample_equicorr_noise(rng, len(cl), sig_all[cl], rt, d=K)
                z_all[cl] = mean_vec[None, :] + eps

        C_mat = np.zeros((H, H), dtype=float)
        for a in range(H):
            for b in range(a + 1, H):
                true_c = severity if (a == 0 and is_conflict) else 0.0
                if det_err_rate > 0.0:
                    if true_c > 0.5:
                        obs_c = float(rng.uniform(0.0, 0.2)) if rng.random() < det_err_rate else float(np.clip(true_c - rng.uniform(0.0, 0.1), 0.0, 1.0))
                    else:
                        obs_c = float(rng.uniform(0.8, 1.0)) if rng.random() < det_err_rate else float(rng.uniform(0.0, 0.1))
                else:
                    obs_c = true_c
                C_mat[a, b] = C_mat[b, a] = obs_c

        if K == 2:
            z_cl = np.array([float(np.dot(w, z_all[cl])) for cl, w in zip(clusters_used, w_corr)])
            z_cl_u = np.array([float(np.dot(w, z_all[cl])) for cl, w in zip(clusters_used, w_uncorr)])
            z_cl_s = np.array([float(np.dot(w, z_all[cl])) for cl, w in zip(clusters_used, w_shr)])
            z_nocl_c = np.array([float(np.dot(w_nocl_corr, z_all))])
            z_nocl_u = np.array([float(np.dot(w_nocl_uncorr, z_all))])
        else:
            z_cl = np.array([w @ z_all[cl] for cl, w in zip(clusters_used, w_corr)])
            z_cl_u = np.array([w @ z_all[cl] for cl, w in zip(clusters_used, w_uncorr)])
            z_cl_s = np.array([w @ z_all[cl] for cl, w in zip(clusters_used, w_shr)])
            z_nocl_c = np.array([w_nocl_corr @ z_all])
            z_nocl_u = np.array([w_nocl_uncorr @ z_all])

        queries.append({
            "y": y, "is_conflict": is_conflict, "z_all": z_all, "sig_all": sig_all,
            "clusters": clusters_used, "clusters_true": clusters_true,
            "rho_hats": rho_hats, "rho_bars": rho_bars,
            "z_cl": z_cl, "v_cl": np.array(v_corr, dtype=float),
            "z_cl_uncorr": z_cl_u, "v_cl_uncorr": np.array(v_uncorr, dtype=float),
            "z_cl_shr": z_cl_s, "v_cl_shr": np.array(v_shr, dtype=float),
            "z_nocl_c": z_nocl_c, "v_nocl_c": np.array([v_nocl_corr], dtype=float),
            "z_nocl_u": z_nocl_u, "v_nocl_u": np.array([v_nocl_uncorr], dtype=float),
            "C_mat": C_mat,
        })
    return queries


# ==============================================================================
# PART 4: FULL BENCHMARK EVALUATOR (TABLES 3, 4, G1-G3)
# ==============================================================================

def _eval_one_seed_full(args):
    seed, cfg = args
    K = cfg["K"]
    L = np.array(cfg["loss_matrix"], dtype=float)
    mu = cfg["mu"]

    val_q = generate_dataset(
        n=cfg.get("n_val", 200), seed=seed * 100 + 1, K=K,
        m_echo=cfg.get("m_echo", 5), m_ind=cfg.get("m_ind", 2),
        rho_echo=cfg.get("rho_echo", 0.80), rho_ind=cfg.get("rho_ind", 0.0),
        conflict_rate=cfg.get("conflict_rate", 0.35), echo_wrong_rate=cfg.get("echo_wrong_rate", 0.80),
        mu=mu, sig_echo_val=cfg.get("sig_echo", 0.90), sig_ind_val=cfg.get("sig_ind", 0.90),
        det_err_rate=cfg.get("det_err_rate", 0.0), noisy_cluster_swap=cfg.get("noisy_swap", 0.0),
        est_rho_bar=cfg.get("est_rho_bar", False), variant=cfg.get("variant", "standard"),
    )
    te_q = generate_dataset(
        n=cfg.get("n_test", 350), seed=seed * 100 + 2, K=K,
        m_echo=cfg.get("m_echo", 5), m_ind=cfg.get("m_ind", 2),
        rho_echo=cfg.get("rho_echo", 0.80), rho_ind=cfg.get("rho_ind", 0.0),
        conflict_rate=cfg.get("conflict_rate", 0.35), echo_wrong_rate=cfg.get("echo_wrong_rate", 0.80),
        mu=mu, sig_echo_val=cfg.get("sig_echo", 0.90), sig_ind_val=cfg.get("sig_ind", 0.90),
        det_err_rate=cfg.get("det_err_rate", 0.0), noisy_cluster_swap=cfg.get("noisy_swap", 0.0),
        est_rho_bar=cfg.get("est_rho_bar", False), variant=cfg.get("variant", "standard"),
    )
    y_val = np.array([q["y"] for q in val_q])
    y_te = np.array([q["y"] for q in te_q])

    val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(q["rho_hats"]))) for q in val_q]
    mu_hat = estimate_mu_from_validation(val_sums, y_val, K)

    def eval_fn(fn_builder, grid):
        if grid is None:
            fn = fn_builder(None)
            best_hp = None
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
        return compute_aurc(np.array([r[0] for r in res_t]), np.array([r[1] for r in res_t]), y_te, L), best_hp

    out = {}
    out["CMCH"], hp_xi = eval_fn(
        lambda xi: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu, L, xi=xi, beta_bounds=(0.85, 1.15))),
        GRID_CMCH_XI,
    )
    out["CMCH (beta=1)"], hp_xi_b1 = eval_fn(
        lambda xi: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu, L, xi=xi, beta_bounds=(1.0, 1.0))),
        GRID_CMCH_XI,
    )
    out["CMCH (est. mu_hat)"], _ = eval_fn(
        lambda xi: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L, xi=xi, beta_bounds=(0.85, 1.15))),
        GRID_CMCH_XI,
    )
    out["CMCH (beta=1, est. mu_hat)"], _ = eval_fn(
        lambda xi: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L, xi=xi, beta_bounds=(1.0, 1.0))),
        GRID_CMCH_XI,
    )
    out["CMCH (HardGate)"], _ = eval_fn(
        lambda tau: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu, L, xi=2.0, beta_bounds=(0.85, 1.15), hard_gate_tau=tau)),
        GRID_ABSTAIN_TAU,
    )
    out["Minimax (lambda=0)"], _ = eval_fn(
        lambda _: (lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu, L, disable_conflict=True, beta_bounds=(1.0, 1.0))),
        None,
    )
    out["GradedGate"], _ = eval_fn(
        lambda tau: (lambda q: predict_action_aware_graded_gate(q["z_cl"], q["v_cl"], q["C_mat"], mu, L, tau_g=tau)),
        GRID_GATE_TAU,
    )
    out["AbstainConflict"], _ = eval_fn(
        lambda tau: (lambda q: predict_action_aware_abstain_conflict(q["z_cl"], q["v_cl"], q["C_mat"], mu, L, tau_c=tau)),
        GRID_ABSTAIN_TAU,
    )

    out["Shrinkage + CMCH"], _ = eval_fn(
        lambda xi: (lambda q: predict_cmch(q["z_cl_shr"], q["v_cl_shr"], q["C_mat"], mu, L, xi=xi, beta_bounds=(0.85, 1.15))),
        GRID_CMCH_XI,
    )
    out["Cluster + NoDepCorr + CMCH"], _ = eval_fn(
        lambda xi: (lambda q: predict_cmch(q["z_cl_uncorr"], q["v_cl_uncorr"], q["C_mat"], mu, L, xi=xi, beta_bounds=(0.85, 1.15))),
        GRID_CMCH_XI,
    )
    out["NoCluster + DepCorr"], _ = eval_fn(
        lambda _: (lambda q: predict_cmch(q["z_nocl_c"], q["v_nocl_c"], np.zeros((1, 1)), mu, L, disable_conflict=True, beta_bounds=(1.0, 1.0))),
        None,
    )
    out["NoCluster + NoDepCorr"], _ = eval_fn(
        lambda _: (lambda q: predict_cmch(q["z_nocl_u"], q["v_nocl_u"], np.zeros((1, 1)), mu, L, disable_conflict=True, beta_bounds=(1.0, 1.0))),
        None,
    )

    out["Naive (sum z/sigma^2)"], _ = eval_fn(lambda _: (lambda q: predict_naive_variants(q["z_all"], q["sig_all"], mu, L, mode="sum_llr")), None)
    out["Naive (inv-var mean)"], _ = eval_fn(lambda _: (lambda q: predict_naive_variants(q["z_all"], q["sig_all"], mu, L, mode="inv_var_mean")), None)
    out["Naive (mean)"], _ = eval_fn(lambda _: (lambda q: predict_naive_variants(q["z_all"], q["sig_all"], mu, L, mode="mean")), None)

    out["TV-Hull"], _ = eval_fn(lambda _: (lambda q: predict_tv_hull(q["z_cl"], q["v_cl"], mu, L)), None)
    out["Credal-MEU"], _ = eval_fn(lambda _: (lambda q: predict_credal_meu(q["z_cl"], q["v_cl"], mu, L)), None)
    out["CI (Cluster-Avg)"], _ = eval_fn(lambda _: (lambda q: predict_ci_clusteravg(q["z_cl"], q["v_cl"], mu, L)), None)
    out["DS (Cluster)"], _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_ds([summary_to_bba(q["z_cl"][h], q["v_cl"][h], mu, sc[0], sc[1], K) for h in range(len(q["v_cl"]))]), L)),
        GRID_BELIEF_SC,
    )
    out["SL (Cluster)"], _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_sl([summary_to_bba(q["z_cl"][h], q["v_cl"][h], mu, sc[0], sc[1], K) for h in range(len(q["v_cl"]))]), L)),
        GRID_BELIEF_SC,
    )
    out["Cautious (Cluster)"], _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_cautious([summary_to_bba(q["z_cl"][h], q["v_cl"][h], mu, sc[0], sc[1], K) for h in range(len(q["v_cl"]))]), L)),
        GRID_BELIEF_SC,
    )
    out["Florea (Cluster)"], _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_florea([summary_to_bba(q["z_cl"][h], q["v_cl"][h], mu, sc[0], sc[1], K) for h in range(len(q["v_cl"]))]), L)),
        GRID_BELIEF_SC,
    )
    out["Cattaneo-2011 (Cluster)"], _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_cattaneo2011([summary_to_bba(q["z_cl"][h], q["v_cl"][h], mu, sc[0], sc[1], K) for h in range(len(q["v_cl"]))]), L)),
        GRID_BELIEF_SC,
    )
    out["QMD-2011 (Cautious->DS)"], _ = eval_fn(
        lambda sc: (lambda q: bba_decision(*combine_qmd_two_level([[summary_to_bba(q["z_all"][i], q["sig_all"][i]**2, mu, sc[0], sc[1], K) for i in cl] for cl in q["clusters"]]), L)),
        GRID_BELIEF_SC,
    )

    if K == 2 and cfg.get("variant", "standard") == "standard":
        res_ob = [
            predict_oracle_bayes(
                q["z_all"][q["clusters_true"][0]], q["sig_all"][q["clusters_true"][0]], cfg.get("rho_echo", 0.80),
                q["z_all"][q["clusters_true"][1]], q["sig_all"][q["clusters_true"][1]], cfg.get("rho_ind", 0.0),
                q["is_conflict"], mu, cfg.get("echo_wrong_rate", 0.80), L,
            )
            for q in te_q
        ]
        out["Oracle Bayes"] = compute_aurc(np.array([r[0] for r in res_ob]), np.array([r[1] for r in res_ob]), y_te, L)

    # Cost-sensitive LogReg (ClusterFeat) ALWAYS included in Table 4 & Table 3!
    max_H = len(val_q[0]["clusters"])
    X_val_c = np.vstack([extract_cluster_features(q["z_cl"], q["v_cl"], [len(c) for c in q["clusters"]], q["C_mat"], float(np.mean(q["rho_hats"])), mu, L, max_H=max_H) for q in val_q])
    X_te_c = np.vstack([extract_cluster_features(q["z_cl"], q["v_cl"], [len(c) for c in q["clusters"]], q["C_mat"], float(np.mean(q["rho_hats"])), mu, L, max_H=max_H) for q in te_q])
    n_tr_v = int(0.6 * len(y_val))

    best_sc, best_c = 1e9, 1.0
    for C_val in GRID_LOGREG_C:
        clf = LogisticRegression(C=C_val, max_iter=200).fit(X_val_c[:n_tr_v], y_val[:n_tr_v])
        P = clf.predict_proba(X_val_c[n_tr_v:])
        rm = P @ L.T
        sc = compute_aurc(np.argmin(rm, axis=1), np.min(rm, axis=1), y_val[n_tr_v:], L)
        if sc < best_sc:
            best_sc, best_c = sc, C_val
    clf = LogisticRegression(C=best_c, max_iter=200).fit(X_val_c, y_val)
    P_t = clf.predict_proba(X_te_c)
    rm_t = P_t @ L.T
    out["LogReg (ClusterFeat)"] = compute_aurc(np.argmin(rm_t, axis=1), np.min(rm_t, axis=1), y_te, L)

    if cfg.get("include_full_learned", False):
        X_val_s = np.vstack([extract_summary_features(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(q["rho_hats"])), mu, L) for q in val_q])
        X_te_s = np.vstack([extract_summary_features(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(q["rho_hats"])), mu, L) for q in te_q])

        # LogReg (Summary)
        best_sc, best_c = 1e9, 1.0
        for C_val in GRID_LOGREG_C:
            clf = LogisticRegression(C=C_val, max_iter=200).fit(X_val_s[:n_tr_v], y_val[:n_tr_v])
            rm = clf.predict_proba(X_val_s[n_tr_v:]) @ L.T
            sc = compute_aurc(np.argmin(rm, axis=1), np.min(rm, axis=1), y_val[n_tr_v:], L)
            if sc < best_sc:
                best_sc, best_c = sc, C_val
        clf = LogisticRegression(C=best_c, max_iter=200).fit(X_val_s, y_val)
        rm_t = clf.predict_proba(X_te_s) @ L.T
        out["LogReg (Summary)"] = compute_aurc(np.argmin(rm_t, axis=1), np.min(rm_t, axis=1), y_te, L)

        # GBM (Summary) & GBM (ClusterFeat)
        for tag, Xv, Xt in [("Summary", X_val_s, X_te_s), ("ClusterFeat", X_val_c, X_te_c)]:
            best_sc, best_cfg = 1e9, GRID_GBM_CFG[0]
            for d_max, lr in GRID_GBM_CFG:
                clf = HistGradientBoostingClassifier(max_depth=d_max, learning_rate=lr, max_iter=40, random_state=seed).fit(Xv[:n_tr_v], y_val[:n_tr_v])
                rm = clf.predict_proba(Xv[n_tr_v:]) @ L.T
                sc = compute_aurc(np.argmin(rm, axis=1), np.min(rm, axis=1), y_val[n_tr_v:], L)
                if sc < best_sc:
                    best_sc, best_cfg = sc, (d_max, lr)
            clf = HistGradientBoostingClassifier(max_depth=best_cfg[0], learning_rate=best_cfg[1], max_iter=40, random_state=seed).fit(Xv, y_val)
            rm_t = clf.predict_proba(Xt) @ L.T
            out[f"GBM ({tag})"] = compute_aurc(np.argmin(rm_t, axis=1), np.min(rm_t, axis=1), y_te, L)

    return out, ("inf" if np.isinf(hp_xi) else str(hp_xi)), ("inf" if np.isinf(hp_xi_b1) else str(hp_xi_b1)), float(mu_hat)


def summarize_benchmark(seed_outputs: list, n_seeds: int, ref_method: str = "CMCH") -> dict:
    rows = [o[0] for o in seed_outputs]
    xis = [o[1] for o in seed_outputs]
    xis_b1 = [o[2] for o in seed_outputs]
    mus = [o[3] for o in seed_outputs]
    methods = list(rows[0].keys())
    ref_arr = np.array([r[ref_method] for r in rows])
    t_crit = float(t_dist.ppf(0.975, df=n_seeds - 1))
    stats = {}
    raw_ps = {}
    for m in methods:
        arr = np.array([r[m] for r in rows])
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        ci95 = float(t_crit * sd / math.sqrt(n_seeds))
        if m == ref_method:
            raw_ps[m] = 1.0
            delta = 0.0
        else:
            diff = arr - ref_arr
            delta = float(np.mean(diff))
            if np.max(np.abs(diff)) < 1e-12:
                raw_ps[m] = 1.0
            else:
                _, pv = ttest_rel(arr, ref_arr)
                raw_ps[m] = float(pv) if np.isfinite(pv) else 1.0
        stats[m] = {"mean": mean, "sd": sd, "ci95": ci95, "delta_vs_ref": delta, "raw_p": raw_ps[m]}
    holm = holm_adjust({k: v for k, v in raw_ps.items() if k != ref_method})
    for m in methods:
        stats[m]["holm_p"] = 1.0 if m == ref_method else holm[m]

    xi_counts = {}
    for x in xis:
        xi_counts[x] = xi_counts.get(x, 0) + 1
    xi_b1_counts = {}
    for x in xis_b1:
        xi_b1_counts[x] = xi_b1_counts.get(x, 0) + 1
    return {
        "n_seeds": n_seeds,
        "ref_method": ref_method,
        "mean_mu_hat": float(np.mean(mus)),
        "selected_xi_counts": xi_counts,
        "selected_xi_b1_counts": xi_b1_counts,
        "methods": stats,
    }


def run_tables_3_4_and_variants(pool: ProcessPoolExecutor) -> dict:
    L01 = [[0.0, 1.0], [1.0, 0.0]]
    L_asym = [[0.0, 4.0], [1.0, 0.0]]
    L_k4 = (1.0 - np.eye(4)).tolist()
    L_k4_asym = [[0.0, 4.0, 2.0, 1.0], [1.0, 0.0, 2.0, 1.0], [1.0, 1.0, 0.0, 2.0], [1.0, 1.0, 1.0, 0.0]]

    out = {}
    t0 = time.time()
    cfg4 = {"K": 2, "loss_matrix": L01, "mu": 0.80, "rho_echo": 0.80, "conflict_rate": 0.35, "echo_wrong_rate": 0.80, "include_full_learned": True}
    res4 = list(pool.map(_eval_one_seed_full, [(1000 + s, cfg4) for s in range(50)]))
    out["table4_controlled_binary"] = summarize_benchmark(res4, 50)
    print(f"[Table 3 Controlled Binary (50 seeds)] done in {time.time()-t0:.1f}s | CMCH={out['table4_controlled_binary']['methods']['CMCH']['mean']:.4f}, CMCH(b=1)={out['table4_controlled_binary']['methods']['CMCH (beta=1)']['mean']:.4f}, xi={out['table4_controlled_binary']['selected_xi_counts']}", flush=True)

    t0 = time.time()
    cfg5 = {**cfg4, "est_rho_bar": True, "noisy_swap": 0.35, "det_err_rate": 0.10}
    res5 = list(pool.map(_eval_one_seed_full, [(2000 + s, cfg5) for s in range(50)]))
    out["table5_non_oracle_binary"] = summarize_benchmark(res5, 50)
    print(f"[Table 3 Non-Oracle Binary (50 seeds)] done in {time.time()-t0:.1f}s | CMCH={out['table5_non_oracle_binary']['methods']['CMCH']['mean']:.4f}, CMCH(b=1)={out['table5_non_oracle_binary']['methods']['CMCH (beta=1)']['mean']:.4f}", flush=True)

    # Table 4: R1 reuses exact 50-seed Controlled Binary; R2-R7 use 30 seeds each
    out["table6_regimes"] = {"R1_Bin01_Controlled": out["table4_controlled_binary"]}
    regimes6 = {
        "R2_BinAsym_cFP4": {"K": 2, "loss_matrix": L_asym, "mu": 0.80, "rho_echo": 0.80, "conflict_rate": 0.35, "echo_wrong_rate": 0.80},
        "R3_K4_01": {"K": 4, "loss_matrix": L_k4, "mu": 1.10, "rho_echo": 0.80, "conflict_rate": 0.35, "echo_wrong_rate": 0.80},
        "R4_K4_Asym": {"K": 4, "loss_matrix": L_k4_asym, "mu": 1.10, "rho_echo": 0.80, "conflict_rate": 0.35, "echo_wrong_rate": 0.80},
        "R5_HighConflict_0.60": {"K": 2, "loss_matrix": L01, "mu": 0.80, "rho_echo": 0.85, "conflict_rate": 0.60, "echo_wrong_rate": 0.85},
        "R6_LowConflict_0.10": {"K": 2, "loss_matrix": L01, "mu": 0.80, "rho_echo": 0.80, "conflict_rate": 0.10, "echo_wrong_rate": 0.80},
        "R7_NoisyDet_0.15": {"K": 2, "loss_matrix": L01, "mu": 0.80, "rho_echo": 0.80, "conflict_rate": 0.35, "echo_wrong_rate": 0.80, "det_err_rate": 0.15, "est_rho_bar": True},
    }
    for idx_r, (rname, rcfg) in enumerate(regimes6.items(), start=1):
        t0 = time.time()
        res_r = list(pool.map(_eval_one_seed_full, [(3000 + idx_r * 100 + s, rcfg) for s in range(30)]))
        out["table6_regimes"][rname] = summarize_benchmark(res_r, 30)
        m = out["table6_regimes"][rname]["methods"]
        print(f"  [{rname:22s}] ({time.time()-t0:.1f}s) CMCH={m['CMCH']['mean']:.4f}, b=1={m['CMCH (beta=1)']['mean']:.4f}, LogRegCF={m['LogReg (ClusterFeat)']['mean']:.4f}, Gate={m['GradedGate']['mean']:.4f}, Cattaneo={m['Cattaneo-2011 (Cluster)']['mean']:.4f}", flush=True)

    variants = {
        "G1_GradedConflict": {**cfg4, "include_full_learned": False, "variant": "G1_graded"},
        "G2_MultiCluster_H4": {**cfg4, "include_full_learned": False, "variant": "G2_H4"},
        "G3_AR1_Toeplitz": {**cfg4, "include_full_learned": False, "variant": "G3_ar1"},
    }
    out["generator_variants"] = {}
    for idx_v, (vname, vcfg) in enumerate(variants.items()):
        t0 = time.time()
        res_v = list(pool.map(_eval_one_seed_full, [(5000 + idx_v * 100 + s, vcfg) for s in range(30)]))
        out["generator_variants"][vname] = summarize_benchmark(res_v, 30)
        m = out["generator_variants"][vname]["methods"]
        print(f"  [{vname:22s}] ({time.time()-t0:.1f}s) CMCH={m['CMCH']['mean']:.4f}, b=1={m['CMCH (beta=1)']['mean']:.4f}, LogRegCF={m['LogReg (ClusterFeat)']['mean']:.4f}, Gate={m['GradedGate']['mean']:.4f}", flush=True)

    return out


# ==============================================================================
# PART 5: 64-CELL REGIME MAP (50 SEEDS/CELL, EXACT GRADEDGATE FORMULA)
# ==============================================================================

def _vectorized_aurc_binary(a: np.ndarray, r: np.ndarray, y: np.ndarray, c_fp: float) -> float:
    losses = np.where(a == y, 0.0, np.where((a == 1) & (y == 0), c_fp, 1.0))
    order = np.argsort(r, kind="mergesort")
    cum = np.cumsum(losses[order])
    return float(np.mean(cum / np.arange(1, len(y) + 1)))


def _run_regime_cell(args):
    cell_idx, c_fp, rho_echo, p_c, eps_det = args
    n_seeds = 50
    n_val, n_test = 200, 350
    m_echo, m_ind = 5, 2
    sig_e, sig_i, mu = 0.90, 0.90, 0.80
    _, v_e, _ = pool_cluster(np.zeros(m_echo), np.full(m_echo, sig_e), rho_echo, use_dep_correction=True)
    _, v_i, _ = pool_cluster(np.zeros(m_ind), np.full(m_ind, sig_i), 0.0, use_dep_correction=True)
    lam_e, lam_i = 1.0 / v_e, 1.0 / v_i
    lam_tot = lam_e + lam_i
    w_om_e, w_om_i = lam_e / lam_tot, lam_i / lam_tot
    v_pool = 1.0 / lam_tot
    c_scale = 4.0 * w_om_e * w_om_i

    # L_max per action: action 0 max loss = 1.0, action 1 max loss = c_fp
    L_max0, L_max1 = 1.0, float(c_fp)

    deltas = np.zeros(n_seeds, dtype=float)
    cmch_vals = np.zeros(n_seeds, dtype=float)
    gate_vals = np.zeros(n_seeds, dtype=float)

    for s in range(n_seeds):
        rng = np.random.default_rng(800000 + cell_idx * 1000 + s)
        N_tot = n_val + n_test
        y = rng.integers(0, 2, size=N_tot)
        sgn = np.where(y == 1, 1.0, -1.0)
        is_c = rng.random(N_tot) < p_c
        echo_wrong = is_c & (rng.random(N_tot) < 0.80)

        mean_e = np.where(echo_wrong, -mu * sgn, mu * sgn)
        mean_i = mu * sgn
        z_e = mean_e + rng.normal(0.0, math.sqrt(v_e), size=N_tot)
        z_i = mean_i + rng.normal(0.0, math.sqrt(v_i), size=N_tot)

        if eps_det > 0.0:
            flip = rng.random(N_tot) < eps_det
            obs_c = np.where(is_c, np.where(flip, rng.uniform(0.0, 0.2, N_tot), rng.uniform(0.9, 1.0, N_tot)),
                             np.where(flip, rng.uniform(0.8, 1.0, N_tot), rng.uniform(0.0, 0.1, N_tot)))
        else:
            obs_c = np.where(is_c, 1.0, 0.0)

        lam1 = np.minimum(1.0, c_scale * obs_c)
        z_pool = w_om_e * z_e + w_om_i * z_i

        # Exact beta=1 and B={0.85, 1.15}
        p_085 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * 0.85 * mu * z_pool / v_pool, -30.0, 30.0)))
        p_115 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * 1.15 * mu * z_pool / v_pool, -30.0, 30.0)))
        p_100 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * 1.00 * mu * z_pool / v_pool, -30.0, 30.0)))
        p_e = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * z_e / v_e, -30.0, 30.0)))
        p_i = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * z_i / v_i, -30.0, 30.0)))

        # CMCH (beta=1) vs CMCH (B={0.85, 1.15}) — use canonical B={0.85, 1.15} here (matches Table 3)
        RA0 = np.maximum(p_085, p_115)
        RA1 = c_fp * np.maximum(1.0 - p_085, 1.0 - p_115)
        RB0 = np.maximum(RA0, np.maximum(p_e, p_i))
        RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - p_e, 1.0 - p_i))

        yv, yt = y[:n_val], y[n_val:]

        # Tune CMCH xi on extended 9-point grid
        best_sc, best_xi = 1e9, GRID_CMCH_XI[0]
        for xi in GRID_CMCH_XI:
            lxi = np.where(lam1[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lam1[:n_val] ** xi)
            R0 = (1.0 - lxi) * RA0[:n_val] + lxi * RB0[:n_val]
            R1 = (1.0 - lxi) * RA1[:n_val] + lxi * RB1[:n_val]
            sc = _vectorized_aurc_binary(np.where(R1 < R0, 1, 0), np.minimum(R0, R1), yv, c_fp)
            if sc < best_sc:
                best_sc, best_xi = sc, xi
        lxi_t = np.where(lam1[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lam1[n_val:] ** best_xi)
        R0_t = (1.0 - lxi_t) * RA0[n_val:] + lxi_t * RB0[n_val:]
        R1_t = (1.0 - lxi_t) * RA1[n_val:] + lxi_t * RB1[n_val:]
        cmch_aurc = _vectorized_aurc_binary(np.where(R1_t < R0_t, 1, 0), np.minimum(R0_t, R1_t), yt, c_fp)

        # EXACT GradedGate matching fusion_core.predict_action_aware_graded_gate:
        # if lam1 > tau_g: w_pen = 0.5 * lam1; R_a = (1 - w_pen) * R_pool_a + w_pen * L_max_a else R_pool_a
        R_pool0 = p_100
        R_pool1 = c_fp * (1.0 - p_100)
        best_sc, best_tau = 1e9, GRID_GATE_TAU[0]
        for tau in GRID_GATE_TAU:
            trig = lam1[:n_val] > tau
            w_pen = np.where(trig, 0.5 * lam1[:n_val], 0.0)
            G0 = (1.0 - w_pen) * R_pool0[:n_val] + w_pen * L_max0
            G1 = (1.0 - w_pen) * R_pool1[:n_val] + w_pen * L_max1
            sc = _vectorized_aurc_binary(np.where(G1 < G0, 1, 0), np.minimum(G0, G1), yv, c_fp)
            if sc < best_sc:
                best_sc, best_tau = sc, tau
        trig_t = lam1[n_val:] > best_tau
        w_pen_t = np.where(trig_t, 0.5 * lam1[n_val:], 0.0)
        G0_t = (1.0 - w_pen_t) * R_pool0[n_val:] + w_pen_t * L_max0
        G1_t = (1.0 - w_pen_t) * R_pool1[n_val:] + w_pen_t * L_max1
        gate_aurc = _vectorized_aurc_binary(np.where(G1_t < G0_t, 1, 0), np.minimum(G0_t, G1_t), yt, c_fp)

        cmch_vals[s] = cmch_aurc
        gate_vals[s] = gate_aurc
        deltas[s] = gate_aurc - cmch_aurc

    mean_d = float(np.mean(deltas))
    sd_d = float(np.std(deltas, ddof=1))
    se_d = sd_d / math.sqrt(n_seeds)
    cohen_d = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0
    _, raw_p = ttest_rel(gate_vals, cmch_vals)
    raw_p = float(raw_p) if np.isfinite(raw_p) else 1.0

    margin = 0.005
    if se_d > 1e-12:
        t_lo = (mean_d - (-margin)) / se_d
        t_hi = (margin - mean_d) / se_d
        p_tost = float(max(1.0 - t_dist.cdf(t_lo, df=n_seeds - 1), 1.0 - t_dist.cdf(t_hi, df=n_seeds - 1)))
    else:
        p_tost = 0.0 if abs(mean_d) < margin else 1.0

    return {
        "c_fp": c_fp, "rho_echo": rho_echo, "conflict_rate": p_c, "det_err_rate": eps_det,
        "cmch_mean": float(np.mean(cmch_vals)),
        "gate_mean": float(np.mean(gate_vals)),
        "delta_gate_minus_cmch": mean_d,
        "sd_delta": sd_d,
        "cohen_d": cohen_d,
        "raw_p": raw_p,
        "tost_p_0.005": p_tost,
        "equivalent_at_0.005": bool(p_tost < 0.05),
    }


def run_64_cell_regime_map(pool: ProcessPoolExecutor) -> dict:
    t0 = time.time()
    cells = []
    idx = 0
    for c_fp in (1.0, 4.0):
        for rho_echo in (0.50, 0.80):
            for p_c in (0.10, 0.25, 0.40, 0.60):
                for eps_det in (0.00, 0.05, 0.10, 0.20):
                    cells.append((idx, c_fp, rho_echo, p_c, eps_det))
                    idx += 1
    res = list(pool.map(_run_regime_cell, cells))
    raw_ps = [r["raw_p"] for r in res]
    q_fdr = bh_fdr_adjust(raw_ps)
    holm_map = holm_adjust({str(i): p for i, p in enumerate(raw_ps)})
    for i, r in enumerate(res):
        r["fdr_q"] = q_fdr[i]
        r["holm_p"] = holm_map[str(i)]

    n_cmch_win_fdr = sum(1 for r in res if r["delta_gate_minus_cmch"] > 0 and r["fdr_q"] < 0.05)
    n_gate_win_fdr = sum(1 for r in res if r["delta_gate_minus_cmch"] < 0 and r["fdr_q"] < 0.05)
    n_cmch_win_holm = sum(1 for r in res if r["delta_gate_minus_cmch"] > 0 and r["holm_p"] < 0.05)
    n_gate_win_holm = sum(1 for r in res if r["delta_gate_minus_cmch"] < 0 and r["holm_p"] < 0.05)
    n_cmch_asym_holm = sum(1 for r in res if r["c_fp"] == 4.0 and r["delta_gate_minus_cmch"] > 0 and r["holm_p"] < 0.05)
    n_cmch_asym_fdr = sum(1 for r in res if r["c_fp"] == 4.0 and r["delta_gate_minus_cmch"] > 0 and r["fdr_q"] < 0.05)
    n_equiv = sum(1 for r in res if r["equivalent_at_0.005"])
    print(f"[64-Cell Regime Map (EXACT GradedGate, 50 seeds/cell)] done in {time.time()-t0:.1f}s | FDR: CMCH={n_cmch_win_fdr}/64, Gate={n_gate_win_fdr}/64 | Holm: CMCH={n_cmch_win_holm}/64 (Asym c_FP=4: {n_cmch_asym_holm}/32), Gate={n_gate_win_holm}/64 | TOST equiv={n_equiv}/64", flush=True)
    return {
        "n_cells": len(res), "n_seeds_per_cell": 50, "tost_margin": 0.005,
        "n_cmch_win_fdr": n_cmch_win_fdr, "n_gate_win_fdr": n_gate_win_fdr,
        "n_cmch_win_holm": n_cmch_win_holm, "n_gate_win_holm": n_gate_win_holm,
        "n_cmch_asym_holm": n_cmch_asym_holm, "n_cmch_asym_fdr": n_cmch_asym_fdr,
        "n_equivalent_tost": n_equiv, "cells": res,
    }


# ==============================================================================
# PART 6: LTT 10^6 POPULATION-RISK VERIFICATION (R1 BINARY 0-1 & R2 ASYMMETRIC)
# ==============================================================================

def run_ltt_population_verification() -> dict:
    t0 = time.time()
    n_pop = 1_000_000
    n_seeds = 50
    delta = 0.05
    m_echo, m_ind, rho_echo, sig_e, sig_i, mu, p_c = 5, 2, 0.80, 0.90, 0.90, 0.80, 0.35
    _, v_e, _ = pool_cluster(np.zeros(m_echo), np.full(m_echo, sig_e), rho_echo, use_dep_correction=True)
    _, v_i, _ = pool_cluster(np.zeros(m_ind), np.full(m_ind, sig_i), 0.0, use_dep_correction=True)
    lam_e, lam_i = 1.0 / v_e, 1.0 / v_i
    lam_tot = lam_e + lam_i
    w_e, w_i = lam_e / lam_tot, lam_i / lam_tot
    v_pool = 1.0 / lam_tot
    c_scale = 4.0 * w_e * w_i
    xi = 2.0

    def sample_scores_and_losses(n_pts: int, rng, c_fp: float):
        y = rng.integers(0, 2, size=n_pts)
        sgn = np.where(y == 1, 1.0, -1.0)
        is_c = rng.random(n_pts) < p_c
        echo_wrong = is_c & (rng.random(n_pts) < 0.80)
        z_e = np.where(echo_wrong, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=n_pts)
        z_i = mu * sgn + rng.normal(0.0, math.sqrt(v_i), size=n_pts)
        lam1 = np.where(is_c, min(1.0, c_scale), 0.0)
        lxi = lam1 ** xi
        z_pool = w_e * z_e + w_i * z_i
        p_085 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * 0.85 * mu * z_pool / v_pool, -30.0, 30.0)))
        p_115 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * 1.15 * mu * z_pool / v_pool, -30.0, 30.0)))
        p_e = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * z_e / v_e, -30.0, 30.0)))
        p_i = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * z_i / v_i, -30.0, 30.0)))
        RA0, RA1 = np.maximum(p_085, p_115), c_fp * np.maximum(1.0 - p_085, 1.0 - p_115)
        RB0, RB1 = np.maximum(RA0, np.maximum(p_e, p_i)), np.maximum(RA1, c_fp * np.maximum(1.0 - p_e, 1.0 - p_i))
        R0 = (1.0 - lxi) * RA0 + lxi * RB0
        R1 = (1.0 - lxi) * RA1 + lxi * RB1
        a = np.where(R1 < R0, 1, 0)
        r = np.minimum(R0, R1)
        loss = np.where(a == y, 0.0, np.where((a == 1) & (y == 0), c_fp, 1.0))
        return r, loss

    all_rows = []
    regimes_ltt = [
        ("R1_Binary_01", 1.0, 1.0, (0.05, 0.10, 0.25), "Clopper-Pearson", np.linspace(0.05, 0.70, 20)),
        ("R2_Asym_cFP4", 4.0, 4.0, (0.10, 0.25, 0.50), "Hoeffding-Bentkus", np.linspace(0.05, 1.20, 20)),
    ]

    for reg_name, c_fp, l_max, alphas, ucb_type, tau_grid in regimes_ltt:
        M_grid = len(tau_grid)
        delta_bonf = delta / M_grid
        rng_pop = np.random.default_rng(990001 if c_fp == 1.0 else 990002)
        r_pop, loss_pop = sample_scores_and_losses(n_pop, rng_pop, c_fp)
        pop_order = np.argsort(r_pop)
        r_pop_sorted = r_pop[pop_order]
        loss_pop_cumsum = np.cumsum(loss_pop[pop_order])

        for n_cal in (150, 350, 500, 1000, 2000):
            for alpha in alphas:
                # Zero-error feasibility threshold k_min
                if ucb_type == "Clopper-Pearson":
                    k_min_bonf = int(math.ceil(math.log(delta_bonf) / math.log(1.0 - alpha)))
                else:
                    # Bentkus zero-error threshold on normalized alpha/l_max
                    a_norm = alpha / l_max
                    k_min_bonf = int(math.ceil(math.log(delta_bonf / math.e) / math.log(1.0 - a_norm)))

                pop_exceed, fin_exceed, n_nonempty = 0, 0, 0
                covs, pop_risks = [], []

                for s in range(n_seeds):
                    rng_s = np.random.default_rng(950000 + int(c_fp * 100000) + n_cal * 10 + int(alpha * 100) * 1000 + s)
                    r_cal, loss_cal = sample_scores_and_losses(n_cal, rng_s, c_fp)
                    r_fin, loss_fin = sample_scores_and_losses(350, rng_s, c_fp)

                    chosen_tau = -1.0
                    for tau in tau_grid:
                        mask = r_cal <= tau
                        n_acc = int(np.sum(mask))
                        if n_acc == 0:
                            continue
                        if ucb_type == "Clopper-Pearson":
                            ucb = clopper_pearson_ucb(int(np.sum(loss_cal[mask])), n_acc, delta_bonf)
                        else:
                            ucb = hoeffding_bentkus_ucb(loss_cal[mask], l_max, delta_bonf)
                        if ucb <= alpha:
                            chosen_tau = float(tau)

                    if chosen_tau < 0.0:
                        covs.append(0.0); pop_risks.append(0.0)
                    else:
                        n_nonempty += 1
                        idx_pop = int(np.searchsorted(r_pop_sorted, chosen_tau, side="right"))
                        pop_cov = idx_pop / n_pop
                        pop_r = float(loss_pop_cumsum[idx_pop - 1] / idx_pop) if idx_pop > 0 else 0.0
                        covs.append(pop_cov); pop_risks.append(pop_r)
                        if pop_r > alpha:
                            pop_exceed += 1
                        m_f = r_fin <= chosen_tau
                        if np.any(m_f) and float(np.mean(loss_fin[m_f])) > alpha:
                            fin_exceed += 1

                cp_pop = clopper_pearson_ci(pop_exceed, n_seeds)
                cp_fin = clopper_pearson_ci(fin_exceed, n_seeds)
                t_crit = float(t_dist.ppf(0.975, df=n_seeds - 1))
                cov_ci = float(t_crit * np.std(covs, ddof=1) / math.sqrt(n_seeds))
                all_rows.append({
                    "regime": reg_name, "ucb_type": ucb_type, "l_max": l_max,
                    "n_cal": n_cal, "alpha": alpha, "delta": delta, "M_grid": M_grid,
                    "k_min_bonferroni": k_min_bonf, "n_seeds": n_seeds,
                    "nonempty_rate": float(n_nonempty / n_seeds),
                    "mean_pop_coverage": float(np.mean(covs)), "cov_ci95": cov_ci,
                    "mean_pop_risk": float(np.mean(pop_risks)),
                    "pop_exceed_count": pop_exceed, "pop_exceed_rate": float(pop_exceed / n_seeds),
                    "pop_exceed_ci95": [cp_pop[0], cp_pop[1]],
                    "finite350_exceed_count": fin_exceed, "finite350_exceed_rate": float(fin_exceed / n_seeds),
                    "finite350_exceed_ci95": [cp_fin[0], cp_fin[1]],
                })
                print(f"  [LTT {reg_name:12s} n_cal={n_cal:4d} alpha={alpha:.2f}] cov={np.mean(covs):.3f}+-{cov_ci:.3f} | pop_risk={np.mean(pop_risks):.4f} | pop_exc={pop_exceed}/50 | fin350_exc={fin_exceed}/50", flush=True)

    print(f"[LTT 10^6 Population Verification (R1 + R2)] done in {time.time()-t0:.1f}s", flush=True)
    return {"n_pop": n_pop, "n_seeds": n_seeds, "delta": delta, "rows": all_rows}


# ==============================================================================
# PART 7: PUBLICATION FIGURES (300 DPI)
# ==============================================================================

def generate_figures(all_res: dict):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    })

    # Figure 1: Controlled Binary 0-1 AURC
    t4 = all_res["table4_controlled_binary"]["methods"]
    sel_f1 = [
        ("Oracle Bayes", "Oracle Bayes"),
        ("LogReg (ClusterFeat)", "LogReg (ClusterFeat)"),
        ("Cattaneo-2011 (Cluster)", "Cattaneo-2011 (Cluster)"),
        ("DS (Cluster)", "DS (Cluster)"),
        ("GradedGate", "GradedGate"),
        ("CMCH (beta=1)", "CMCH (β = 1)"),
        ("CMCH (est. mu_hat)", "CMCH (est. μ̂)"),
        ("CMCH", "CMCH"),
        ("AbstainConflict", "AbstainConflict"),
        ("Shrinkage + CMCH", "Shrinkage + CMCH"),
        ("Minimax (lambda=0)", "Minimax (λ = 0)"),
        ("QMD-2011 (Cautious->DS)", "QMD-2011 (Cautious→DS)"),
        ("Naive (sum z/sigma^2)", "Naive (sum z/σ²)"),
    ]
    sel_f1 = [(k, lbl) for k, lbl in sel_f1 if k in t4]
    sel_f1.sort(key=lambda pair: t4[pair[0]]["mean"])
    means = [t4[k]["mean"] for k, _ in sel_f1]
    cis = [t4[k]["ci95"] for k, _ in sel_f1]
    labels = [lbl for _, lbl in sel_f1]
    colors = ["#2E7D32" if k == "Oracle Bayes" else ("#1565C0" if k.startswith("CMCH") else "#607D8B") for k, _ in sel_f1]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    y_pos = np.arange(len(sel_f1))
    ax.barh(y_pos, means, xerr=cis, color=colors, height=0.65, capsize=3, alpha=0.92)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("AURC (lower is better; mean ± 95% CI, 50 seeds)")
    ax.set_title("Controlled Binary 0–1 Benchmark (R1): Selective Risk (AURC)")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (mv, cv) in enumerate(zip(means, cis)):
        ax.text(mv + cv + 0.002, i, f"{mv:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(means) + max(cis) + 0.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure1_Controlled_Binary.png", dpi=300)
    plt.close(fig)

    # Figure 2: K=4 Asymmetric Regime AURC
    r4 = all_res["table6_regimes"]["R4_K4_Asym"]["methods"]
    sel_f2 = [
        ("CMCH", "CMCH"),
        ("CMCH (beta=1)", "CMCH (β = 1)"),
        ("CMCH (est. mu_hat)", "CMCH (est. μ̂)"),
        ("LogReg (ClusterFeat)", "LogReg (ClusterFeat)"),
        ("Minimax (lambda=0)", "Minimax (λ = 0)"),
        ("DS (Cluster)", "DS (Cluster)"),
        ("GradedGate", "GradedGate"),
        ("Cattaneo-2011 (Cluster)", "Cattaneo-2011 (Cluster)"),
        ("AbstainConflict", "AbstainConflict"),
        ("QMD-2011 (Cautious->DS)", "QMD-2011 (Cautious→DS)"),
        ("Naive (sum z/sigma^2)", "Naive (sum z/σ²)"),
    ]
    sel_f2 = [(k, lbl) for k, lbl in sel_f2 if k in r4]
    sel_f2.sort(key=lambda pair: r4[pair[0]]["mean"])
    means2 = [r4[k]["mean"] for k, _ in sel_f2]
    cis2 = [r4[k]["ci95"] for k, _ in sel_f2]
    labels2 = [lbl for _, lbl in sel_f2]
    colors2 = ["#1565C0" if k.startswith("CMCH") else "#546E7A" for k, _ in sel_f2]

    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=300)
    y_pos = np.arange(len(sel_f2))
    ax.barh(y_pos, means2, xerr=cis2, color=colors2, height=0.65, capsize=3, alpha=0.92)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels2); ax.invert_yaxis()
    ax.set_xlabel("AURC (lower is better; mean ± 95% CI, 30 seeds)")
    ax.set_title("Multiclass Asymmetric Regime (R4, K = 4): Selective Risk (AURC)")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (mv, cv) in enumerate(zip(means2, cis2)):
        ax.text(mv + cv + 0.004, i, f"{mv:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(means2) + max(cis2) + 0.06)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure2_K4_Asymmetric.png", dpi=300)
    plt.close(fig)

    # Figure 3: 64-Cell Regime Map
    cells = all_res["regime_map_64"]["cells"]
    p_cs = [0.10, 0.25, 0.40, 0.60]
    errs = [0.00, 0.05, 0.10, 0.20]
    panels = [(1.0, 0.50), (1.0, 0.80), (4.0, 0.50), (4.0, 0.80)]
    vmax = max(max(abs(c["delta_gate_minus_cmch"]) for c in cells), 0.01)

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.8), dpi=300)
    for ax, (cfp, rho) in zip(axes.flat, panels):
        mat = np.zeros((4, 4))
        ann = [["" for _ in range(4)] for _ in range(4)]
        for c in cells:
            if c["c_fp"] == cfp and c["rho_echo"] == rho:
                i = p_cs.index(c["conflict_rate"])
                j = errs.index(c["det_err_rate"])
                d = c["delta_gate_minus_cmch"]
                mat[i, j] = d
                star = "**" if c["holm_p"] < 0.05 else ("*" if c["fdr_q"] < 0.05 else "")
                ann[i][j] = f"{d:+.3f}{star}"
        im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{e:.2f}" for e in errs])
        ax.set_yticks(range(4)); ax.set_yticklabels([f"{p:.2f}" for p in p_cs])
        ax.set_xlabel("Contradiction-detector error rate (FP = FN)")
        ax.set_ylabel("Conflict rate $p_c$")
        ax.set_title(f"$c_{{FP}}={cfp:.0f},\\ \\rho_{{echo}}={rho:.2f}$", fontsize=10.5)
        for i in range(4):
            for j in range(4):
                txt_col = "white" if abs(mat[i, j]) > 0.55 * vmax else "black"
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold")

    fig.subplots_adjust(right=0.86, hspace=0.40, wspace=0.28, top=0.90)
    cbar_ax = fig.add_axes([0.89, 0.15, 0.025, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Δ AURC = GradedGate − CMCH (+ favors CMCH)")
    fig.suptitle("64-Cell Regime Map (50 seeds/cell; * BH-FDR < 0.05, ** Holm < 0.05)", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG_DIR / "Figure3_Regime_Map.png", dpi=300)
    plt.close(fig)
    print(f"[Figures] Saved 3 crisp 300-DPI PNGs to {FIG_DIR}", flush=True)


def main():
    t_start = time.time()
    all_res = {}
    all_res["tables_1_2"] = run_tables_1_2()
    all_res["stress_tests"] = run_stress_tests()
    with ProcessPoolExecutor(max_workers=2) as pool:
        bench = run_tables_3_4_and_variants(pool)
        all_res.update(bench)
        all_res["regime_map_64"] = run_64_cell_regime_map(pool)
    all_res["ltt_population"] = run_ltt_population_verification()
    generate_figures(all_res)

    out_path = RESULTS_DIR / "all_results.json"
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nALL EXPERIMENTS COMPLETE in {time.time()-t_start:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
