"""
Core Evidence-Fusion Library.

Implements:
  - Stage 1: Equicorrelation-bound minimum-variance QP (including exact rho_bar=1 boundary),
    componentwise d=K pooling with shared weights w*, and Ledoit-Wolf shrinkage pooling.
  - Stage 2: Canonical CMCH with factor-4 lambda_1, lambda_xi = lambda_1^xi, Gaussian LLR
    precision-scaled logits, exact 2-point beta set {0.85, 1.15} for all K>=2, and
    augmented disagreement credal set P_B = conv(P_A union {p_1(1),...,p_H(1)}).
  - Baselines: Published Cattaneo (2011) minimum-conflict joint-BBA rule, Quost-Masson-Denoeux
    (2011) two-level Cautious->DS, cluster/source DS, SL, Cautious, Florea, TV-Hull, Credal MEU,
    CI (ClusterAvg), three Naive pooling variants (mean, inv-var mean, sum z/sigma^2),
    action-aware GradedGate & AbstainConflict, summary-feature & cluster-feature LogReg/GBM,
    validation-estimated mu_hat CMCH, and Oracle Bayes ceiling.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize, linprog
from scipy.special import expit, softmax


# ---------------------------------------------------------------------------
# 1. Stage 1: Within-Cluster Equicorrelation-Bound Minimum-Variance QP
# ---------------------------------------------------------------------------

def solve_equicorr_minvar_qp(sigmas: np.ndarray, rho_bar: float) -> tuple[np.ndarray, float]:
    """
    Solve min_{w in Delta^{n-1}} w^T D ((1 - rho_bar) I + rho_bar 1 1^T) D w.
    Exact active-set convex QP solution on the probability simplex.

    Boundary cases handled explicitly without division by (1 - rho_bar):
      - rho_bar <= 0: inverse-variance weights w_i proportional to 1 / sigma_i^2.
      - rho_bar >= 1: rank-1 objective (sum_i w_i sigma_i)^2 minimized by placing all
        weight on argmin_i sigma_i (split uniformly across ties; unique iff argmin is unique).
    """
    sigmas = np.asarray(sigmas, dtype=float)
    n = len(sigmas)
    if n == 1:
        return np.array([1.0]), float(sigmas[0] ** 2)

    rho = float(np.clip(rho_bar, 0.0, 1.0))

    if rho <= 1e-12:
        inv_v = 1.0 / (sigmas ** 2)
        w = inv_v / np.sum(inv_v)
        return w, float(1.0 / np.sum(inv_v))

    if rho >= 1.0 - 1e-12:
        min_s = float(np.min(sigmas))
        ties = np.isclose(sigmas, min_s, rtol=1e-12, atol=1e-12)
        w = np.zeros(n, dtype=float)
        w[ties] = 1.0 / float(np.sum(ties))
        return w, float(min_s ** 2)

    order = np.argsort(sigmas)
    s_ord = sigmas[order]
    for k in range(1, n + 1):
        sk = s_ord[:k]
        inv_s2 = 1.0 / (sk ** 2)
        inv_s = 1.0 / sk
        S2 = float(np.sum(inv_s2))
        S1 = float(np.sum(inv_s))
        denom = S2 * (1.0 - rho + k * rho) - rho * (S1 ** 2)
        if denom <= 1e-15:
            continue
        lam = (1.0 - rho) * (1.0 - rho + k * rho) / denom
        A = (1.0 - rho) * S1 / denom
        wk = (lam - rho * A * sk) / ((1.0 - rho) * (sk ** 2))
        if np.all(wk >= -1e-12):
            if k == n or np.all(rho * A * s_ord[k:] >= lam - 1e-10):
                wk = np.maximum(wk, 0.0)
                wk /= np.sum(wk)
                w = np.zeros(n, dtype=float)
                w[order[:k]] = wk
                v_ub = float((1.0 - rho) * np.sum((sigmas * w) ** 2) + rho * (np.sum(sigmas * w) ** 2))
                return w, v_ub

    # Fallback generic SLSQP solver (should never trigger for valid sigma > 0, rho in (0, 1))
    D = np.diag(sigmas)
    R = (1.0 - rho) * np.eye(n) + rho * np.ones((n, n))
    S = D @ R @ D
    w0 = np.ones(n) / n
    res = minimize(
        lambda w: float(w @ S @ w),
        w0,
        jac=lambda w: 2.0 * (S @ w),
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.maximum(res.x, 0.0)
    w /= np.sum(w)
    return w, float(w @ S @ w)


def pool_cluster(
    z_vec: np.ndarray,
    sigmas: np.ndarray,
    rho_bar: float,
    use_dep_correction: bool = True,
) -> tuple[np.ndarray | float, float, np.ndarray]:
    """
    Pool a cluster of observations z_vec (shape (n,) for K=2 or (n, K) for K>=3).
    For d=K, pools componentwise with shared optimal weights w*.
    """
    if use_dep_correction:
        w, v = solve_equicorr_minvar_qp(sigmas, rho_bar)
    else:
        inv_v = 1.0 / (sigmas ** 2)
        w = inv_v / np.sum(inv_v)
        v = float(1.0 / np.sum(inv_v))
    z_c = float(w @ z_vec) if z_vec.ndim == 1 else (w @ z_vec)
    return z_c, v, w


def pool_cluster_shrinkage(
    z_vec: np.ndarray,
    sigmas: np.ndarray,
    rho_hat: float,
    shrinkage_alpha: float = 0.25,
) -> tuple[np.ndarray | float, float, np.ndarray]:
    """
    Linear-shrinkage correlation baseline (Ledoit-Wolf style toward I):
      R_shrunk = (1 - alpha) * R_bar(rho_hat) + alpha * I = R_bar((1 - alpha) * rho_hat).
    """
    rho_eff = float(np.clip((1.0 - shrinkage_alpha) * max(0.0, rho_hat), 0.0, 0.9999))
    return pool_cluster(z_vec, sigmas, rho_eff, use_dep_correction=True)


# ---------------------------------------------------------------------------
# 2. Gaussian LLR Posterior Mapping & Exact 2-Point Agreement Risk R_A
# ---------------------------------------------------------------------------

def cluster_posteriors(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    mu: float,
    beta: float = 1.0,
    K: int = 2,
) -> np.ndarray:
    """
    Map cluster summaries to class probability vectors P_h of shape (H, K)
    under Gaussian LLR calibration:
      - K=2: logit_h = 2 * beta * mu * z_bar_h / V_h
      - K>=3: logit_{h,k} = beta * (mu / V_h) * z_bar_{h,k}
    """
    if K == 2:
        logits = np.clip(2.0 * beta * mu * z_clusters / np.maximum(v_clusters, 1e-8), -30.0, 30.0)
        p1 = expit(logits)
        return np.stack([1.0 - p1, p1], axis=-1)
    else:
        logits = beta * (mu / np.maximum(v_clusters[:, None], 1e-8)) * z_clusters
        logits = np.clip(logits, -30.0, 30.0)
        return softmax(logits, axis=-1)


def pooled_posterior_at_beta(
    z_pool: np.ndarray | float,
    v_pool: float,
    mu: float,
    beta: float,
    K: int = 2,
) -> np.ndarray:
    """Return length-K posterior vector p_agree(· | z_pool, V_pool; beta)."""
    if K == 2:
        logit = float(np.clip(2.0 * beta * mu * float(z_pool) / max(v_pool, 1e-8), -30.0, 30.0))
        p1 = float(expit(logit))
        return np.array([1.0 - p1, p1])
    else:
        logits = np.clip(beta * (mu / max(v_pool, 1e-8)) * np.asarray(z_pool), -30.0, 30.0)
        return softmax(logits)


def max_agreement_risk(
    z_pool: np.ndarray | float,
    v_pool: float,
    mu: float,
    loss_matrix: np.ndarray,
    beta_bounds: tuple[float, float] = (0.85, 1.15),
) -> np.ndarray:
    """
    Exact upper expectation over the 2-point agreement credal set
      P_A = conv{p_agree(beta_lo), p_agree(beta_hi)}
    for ALL K >= 2 (exact attainment at the two extreme points by linearity of expectation).
    """
    _, K = loss_matrix.shape
    b_lo, b_hi = beta_bounds
    if abs(b_hi - b_lo) < 1e-12:
        p = pooled_posterior_at_beta(z_pool, v_pool, mu, b_lo, K=K)
        return loss_matrix @ p

    p_lo = pooled_posterior_at_beta(z_pool, v_pool, mu, b_lo, K=K)
    p_hi = pooled_posterior_at_beta(z_pool, v_pool, mu, b_hi, K=K)
    return np.maximum(loss_matrix @ p_lo, loss_matrix @ p_hi)


def compute_lambda1(omegas: np.ndarray, C_mat: np.ndarray) -> float:
    """Graded pairwise conflict index lambda_1 = min(1, 4 * sum_{h<h'} omega_h omega_{h'} c_{h,h'})."""
    H = len(omegas)
    if H <= 1:
        return 0.0
    s = 0.0
    for m in range(H):
        for r in range(m + 1, H):
            s += omegas[m] * omegas[r] * C_mat[m, r]
    return float(min(1.0, 4.0 * s))


def estimate_mu_from_validation(val_summaries: list, val_y: np.ndarray, K: int) -> float:
    """
    Validation-only signal-scale estimator mu_hat (zero test-label access).
      - K=2: mean((2*y - 1) * z_pool), clipped to [0.05, 5.0].
      - K>=3: mean(z_pool[y] - mean_{k!=y} z_pool[k]) * ((K-1)/K), clipped to [0.05, 5.0].
    """
    vals = []
    for (zc, vc, _, _), y in zip(val_summaries, val_y):
        inv_v = 1.0 / np.maximum(vc, 1e-8)
        om = inv_v / np.sum(inv_v)
        zp = float(om @ zc) if K == 2 else (om @ zc)
        if K == 2:
            sgn = 1.0 if int(y) == 1 else -1.0
            vals.append(sgn * zp)
        else:
            yi = int(y)
            other = (float(np.sum(zp)) - float(zp[yi])) / (K - 1)
            vals.append((float(zp[yi]) - other) * ((K - 1.0) / K))
    return float(np.clip(np.mean(vals), 0.05, 5.0))


# ---------------------------------------------------------------------------
# 3. Canonical CMCH & Single-Switch Ablations
# ---------------------------------------------------------------------------

def predict_cmch(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    C_mat: np.ndarray,
    mu: float,
    loss_matrix: np.ndarray,
    xi: float = 2.0,
    beta_bounds: tuple[float, float] = (0.85, 1.15),
    hard_gate_tau: float | None = None,
    disable_conflict: bool = False,
) -> tuple[int, float]:
    """
    Canonical CMCH with exact 2-point beta set {0.85, 1.15} and augmented disagreement
    credal set P_B = conv(P_A union {p_1(1), ..., p_H(1)}):
      R_A(a) = max_{beta in {b_lo, b_hi}} E_{p_agree(beta)}[L(a, Y)]
      R_B(a) = max(R_A(a), max_h E_{p_h(1)}[L(a, Y)])
      lambda_xi = lambda_1^xi
      R_mix(a) = (1 - lambda_xi) R_A(a) + lambda_xi R_B(a).
    """
    _, K = loss_matrix.shape
    inv_v = 1.0 / np.maximum(v_clusters, 1e-8)
    omegas = inv_v / np.sum(inv_v)
    v_pool = float(1.0 / np.sum(inv_v))
    z_pool = float(omegas @ z_clusters) if K == 2 else (omegas @ z_clusters)

    R_A = max_agreement_risk(z_pool, v_pool, mu, loss_matrix, beta_bounds=beta_bounds)
    if disable_conflict or len(v_clusters) <= 1:
        a = int(np.argmin(R_A))
        return a, float(R_A[a])

    P_cl = cluster_posteriors(z_clusters, v_clusters, mu, beta=1.0, K=K)
    R_cl = P_cl @ loss_matrix.T
    R_B = np.maximum(R_A, np.max(R_cl, axis=0))

    lam1 = compute_lambda1(omegas, C_mat)
    if hard_gate_tau is not None:
        lam = 1.0 if lam1 >= hard_gate_tau else 0.0
    else:
        if np.isinf(xi):
            lam = 1.0 if lam1 >= 1.0 - 1e-12 else 0.0
        else:
            lam = float(lam1 ** xi) if lam1 > 0.0 else 0.0

    R_mix = (1.0 - lam) * R_A + lam * R_B
    a = int(np.argmin(R_mix))
    return a, float(R_mix[a])


# ---------------------------------------------------------------------------
# 4. Three Explicit Naive Pooling Variants
# ---------------------------------------------------------------------------

def predict_naive_variants(
    z_all: np.ndarray,
    sig_all: np.ndarray,
    mu: float,
    loss_matrix: np.ndarray,
    mode: str = "sum_llr",
) -> tuple[int, float]:
    """
    Three distinct naive pooling baselines:
      - 'mean': uniform average z_bar = mean(z_i), unscaled unit-variance LLR (V=1.0).
      - 'inv_var_mean': inverse-variance weighted mean z_bar = sum w_i z_i, unscaled LLR (V=1.0).
      - 'sum_llr': independence Gaussian LLR z_pool/V_pool = sum z_i / sigma_i^2.
    """
    _, K = loss_matrix.shape
    if mode == "mean":
        z_bar = float(np.mean(z_all)) if K == 2 else np.mean(z_all, axis=0)
        p = pooled_posterior_at_beta(z_bar, 1.0, mu, beta=1.0, K=K)
    elif mode == "inv_var_mean":
        inv_v = 1.0 / (sig_all ** 2)
        w = inv_v / np.sum(inv_v)
        z_bar = float(w @ z_all) if K == 2 else (w @ z_all)
        p = pooled_posterior_at_beta(z_bar, 1.0, mu, beta=1.0, K=K)
    else:  # sum_llr (independence pooling)
        z_c, v_c, _ = pool_cluster(z_all, sig_all, 0.0, use_dep_correction=False)
        p = pooled_posterior_at_beta(z_c, v_c, mu, beta=1.0, K=K)
    R = loss_matrix @ p
    a = int(np.argmin(R))
    return a, float(R[a])


# ---------------------------------------------------------------------------
# 5. Belief-Function Rules: DS, SL, Cautious, Florea, Cattaneo (2011), QMD (2011)
# ---------------------------------------------------------------------------

def summary_to_bba(z: np.ndarray | float, v: float, mu: float, s: float, c: float, K: int) -> tuple[np.ndarray, float]:
    """Discounted Bayesian singleton+Omega BBA: m({k}) = d * p_k, m(Omega) = 1 - d, d = 1 / (1 + c * v)."""
    p = pooled_posterior_at_beta(z, v, mu, beta=s, K=K)
    d = float(np.clip(1.0 / (1.0 + c * max(v, 1e-8)), 1e-6, 1.0 - 1e-6))
    return d * p, 1.0 - d


def bba_decision(m_sing: np.ndarray, m_omega: float, loss_matrix: np.ndarray, use_pignistic: bool = False) -> tuple[int, float]:
    """Evaluate action and risk from singleton+Omega BBA (upper expected loss by default)."""
    if use_pignistic:
        K = len(m_sing)
        p_bet = m_sing + m_omega / K
        risks = loss_matrix @ p_bet
    else:
        max_l = np.max(loss_matrix, axis=1)
        risks = (loss_matrix @ m_sing) + m_omega * max_l
    a = int(np.argmin(risks))
    return a, float(risks[a])


def combine_ds_pair(m1: np.ndarray, u1: float, m2: np.ndarray, u2: float) -> tuple[np.ndarray, float]:
    m_s = m1 * m2 + m1 * u2 + u1 * m2
    u = u1 * u2
    norm = float(np.sum(m_s) + u)
    if norm <= 1e-12:
        return np.zeros_like(m1), 1.0
    return m_s / norm, u / norm


def combine_ds(bbas: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, float]:
    m, u = bbas[0]
    for m2, u2 in bbas[1:]:
        m, u = combine_ds_pair(m, u, m2, u2)
    return m, u


def combine_sl(bbas: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, float]:
    """Josang's cumulative fusion for multinomial Subjective Logic opinions."""
    b, u = bbas[0]
    for b2, u2 in bbas[1:]:
        denom = u + u2 - u * u2
        if denom <= 1e-12:
            b = 0.5 * (b + b2)
            u = 0.0
        else:
            b = (b * u2 + b2 * u) / denom
            u = (u * u2) / denom
    return b, float(u)


def combine_cautious(bbas: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, float]:
    """Denoeux (2008) cautious conjunctive rule (normalized) on simple-support BBAs."""
    K = len(bbas[0][0])
    w_min = np.ones(K)
    for m_s, _ in bbas:
        k_star = int(np.argmax(m_s))
        s_val = float(np.clip(m_s[k_star], 0.0, 1.0 - 1e-6))
        w_min[k_star] = min(w_min[k_star], 1.0 - s_val)

    m_cur = np.zeros(K)
    u_cur = 1.0
    for k in range(K):
        if w_min[k] < 1.0 - 1e-12:
            mk = np.zeros(K)
            mk[k] = 1.0 - w_min[k]
            m_cur, u_cur = combine_ds_pair(m_cur, u_cur, mk, w_min[k])
    return m_cur, u_cur


def combine_florea(bbas: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, float]:
    """Florea et al. (2009) robust combination rule."""
    m, u = bbas[0]
    for m2, u2 in bbas[1:]:
        m_conj = m * m2 + m * u2 + u * m2
        u_conj = u * u2
        k = float(max(0.0, 1.0 - np.sum(m_conj) - u_conj))
        m_disj = m * m2
        u_disj = float(1.0 - np.sum(m_disj))
        denom = 1.0 - k + k * k
        alpha = (1.0 - k) / denom
        beta = k / denom
        m_new = alpha * m_conj + beta * m_disj
        u_new = alpha * u_conj + beta * u_disj
        tot = float(np.sum(m_new) + u_new)
        if tot > 1e-12:
            m, u = m_new / tot, u_new / tot
        else:
            m, u = np.zeros_like(m), 1.0
    return m, float(u)


def combine_cattaneo2011_pair(m1: np.ndarray, u1: float, m2: np.ndarray, u2: float) -> tuple[np.ndarray, float]:
    """Exact closed-form Cattaneo (2011) minimum-conflict joint-BBA rule on singleton+Omega BBAs."""
    diag = np.minimum(m1, m2)
    a_rem = m1 - diag
    b_rem = m2 - diag
    A_rem = float(np.sum(a_rem))
    B_rem = float(np.sum(b_rem))

    if A_rem <= u2 + 1e-12:
        m_out = diag + a_rem + b_rem
        u_out = max(0.0, u2 - A_rem)
        tot = float(np.sum(m_out) + u_out)
        return m_out / tot, u_out / tot
    else:
        j_k_om = (u2 / A_rem) * a_rem if A_rem > 1e-12 else np.zeros_like(a_rem)
        j_om_k = (u1 / B_rem) * b_rem if B_rem > 1e-12 else np.zeros_like(b_rem)
        m_out = diag + j_k_om + j_om_k
        u_out = 0.0
        tot = float(np.sum(m_out))
        if tot <= 1e-12:
            return np.zeros_like(m1), 1.0
        return m_out / tot, u_out


def combine_cattaneo2011_lp_reference(m1: np.ndarray, u1: float, m2: np.ndarray, u2: float) -> tuple[float, float]:
    """Reference LP solver returning (min_conflict, max_J_omega_omega) to verify closed-form Cattaneo (2011)."""
    K = len(m1)
    M = K + 1
    r = np.append(m1, u1)
    c = np.append(m2, u2)
    A_eq = np.zeros((2 * M - 1, M * M))
    b_eq = np.zeros(2 * M - 1)
    for i in range(M):
        A_eq[i, i * M : (i + 1) * M] = 1.0
        b_eq[i] = r[i]
    for j in range(M - 1):
        A_eq[M + j, j :: M] = 1.0
        b_eq[M + j] = c[j]
    c_conf = np.zeros(M * M)
    for i in range(K):
        for j in range(K):
            if i != j:
                c_conf[i * M + j] = 1.0
    c_obj = c_conf.copy()
    c_obj[K * M + K] = -1e-4
    res = linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    J = res.x.reshape(M, M)
    min_conf = float(np.sum(J[:K, :K]) - np.trace(J[:K, :K]))
    return min_conf, float(J[K, K])


def combine_cattaneo2011(bbas: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, float]:
    m, u = bbas[0]
    for m2, u2 in bbas[1:]:
        m, u = combine_cattaneo2011_pair(m, u, m2, u2)
    return m, float(u)


def combine_qmd_two_level(
    cluster_source_bbas: list[list[tuple[np.ndarray, float]]],
) -> tuple[np.ndarray, float]:
    """Quost, Masson & Denoeux (2011) two-level scheme: within-cluster Cautious -> between-cluster DS."""
    cluster_bbas = [combine_cautious(src_list) for src_list in cluster_source_bbas]
    return combine_ds(cluster_bbas)


# ---------------------------------------------------------------------------
# 6. Credal, Action-Aware Gate, and CI Baselines
# ---------------------------------------------------------------------------

def predict_tv_hull(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    mu: float,
    loss_matrix: np.ndarray,
) -> tuple[int, float]:
    """Total-Variation-Discounted Credal Hull (0 hyperparams)."""
    _, K = loss_matrix.shape
    inv_v = 1.0 / np.maximum(v_clusters, 1e-8)
    omegas = inv_v / np.sum(inv_v)
    P_cl = cluster_posteriors(z_clusters, v_clusters, mu, beta=1.0, K=K)
    p_pool = omegas @ P_cl
    H = len(v_clusters)
    k_tv = 0.0
    for m in range(H):
        for r in range(m + 1, H):
            k_tv = max(k_tv, 0.5 * float(np.sum(np.abs(P_cl[m] - P_cl[r]))))
    R_pool = loss_matrix @ p_pool
    R_max = np.max(P_cl @ loss_matrix.T, axis=0)
    R = (1.0 - k_tv) * R_pool + k_tv * R_max
    a = int(np.argmin(R))
    return a, float(R[a])


def predict_credal_meu(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    mu: float,
    loss_matrix: np.ndarray,
) -> tuple[int, float]:
    """Credal Gamma-maximin over conv({p_h(1)}) (0 hyperparams)."""
    _, K = loss_matrix.shape
    P_cl = cluster_posteriors(z_clusters, v_clusters, mu, beta=1.0, K=K)
    R = np.max(P_cl @ loss_matrix.T, axis=0)
    a = int(np.argmin(R))
    return a, float(R[a])


def predict_action_aware_abstain_conflict(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    C_mat: np.ndarray,
    mu: float,
    loss_matrix: np.ndarray,
    tau_c: float = 0.50,
) -> tuple[int, float]:
    """Action-aware Abstain-on-Conflict gate."""
    _, K = loss_matrix.shape
    inv_v = 1.0 / np.maximum(v_clusters, 1e-8)
    omegas = inv_v / np.sum(inv_v)
    v_pool = float(1.0 / np.sum(inv_v))
    z_pool = float(omegas @ z_clusters) if K == 2 else (omegas @ z_clusters)
    p_pool = pooled_posterior_at_beta(z_pool, v_pool, mu, beta=1.0, K=K)
    R_pool = loss_matrix @ p_pool
    L_max = np.max(loss_matrix, axis=1)

    H = len(v_clusters)
    c_max = float(np.max(C_mat - np.diag(np.diag(C_mat)))) if H > 1 else 0.0
    R = (0.5 * R_pool + 0.5 * L_max) if c_max > tau_c else R_pool
    a = int(np.argmin(R))
    return a, float(R[a])


def predict_action_aware_graded_gate(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    C_mat: np.ndarray,
    mu: float,
    loss_matrix: np.ndarray,
    tau_g: float = 0.15,
) -> tuple[int, float]:
    """Action-aware Graded Conflict Gate."""
    _, K = loss_matrix.shape
    inv_v = 1.0 / np.maximum(v_clusters, 1e-8)
    omegas = inv_v / np.sum(inv_v)
    v_pool = float(1.0 / np.sum(inv_v))
    z_pool = float(omegas @ z_clusters) if K == 2 else (omegas @ z_clusters)
    p_pool = pooled_posterior_at_beta(z_pool, v_pool, mu, beta=1.0, K=K)
    R_pool = loss_matrix @ p_pool
    L_max = np.max(loss_matrix, axis=1)

    lam1 = compute_lambda1(omegas, C_mat)
    if lam1 > tau_g:
        w_pen = 0.5 * lam1
        R = (1.0 - w_pen) * R_pool + w_pen * L_max
    else:
        R = R_pool
    a = int(np.argmin(R))
    return a, float(R[a])


def predict_ci_clusteravg(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    mu: float,
    loss_matrix: np.ndarray,
) -> tuple[int, float]:
    """
    Uniform-weight Covariance Intersection across H clusters: V_CI = H / sum_h V_h^{-1}.
    Note: When H is constant across queries (e.g., controlled binary 0-1 where H=2),
    scaling logit by 1/H is strictly monotone in |logit| so AURC equals Minimax (lambda=0).
    """
    _, K = loss_matrix.shape
    H = len(v_clusters)
    inv_v = 1.0 / np.maximum(v_clusters, 1e-8)
    omegas = inv_v / np.sum(inv_v)
    z_ci = float(omegas @ z_clusters) if K == 2 else (omegas @ z_clusters)
    v_ci = float(H / np.sum(inv_v))
    p = pooled_posterior_at_beta(z_ci, v_ci, mu, beta=1.0, K=K)
    R = loss_matrix @ p
    a = int(np.argmin(R))
    return a, float(R[a])


# ---------------------------------------------------------------------------
# 7. Learned Selectors: Summary-Feature & Full Cluster-Feature LogReg / GBM
# ---------------------------------------------------------------------------

def extract_summary_features(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    C_mat: np.ndarray,
    rho_hat_mean: float,
    mu: float,
    loss_matrix: np.ndarray,
) -> np.ndarray:
    """Pooled summary feature vector (K + 6 features)."""
    _, K = loss_matrix.shape
    H = len(v_clusters)
    inv_v = 1.0 / np.maximum(v_clusters, 1e-8)
    omegas = inv_v / np.sum(inv_v)
    v_pool = float(1.0 / np.sum(inv_v))
    z_pool = float(omegas @ z_clusters) if K == 2 else (omegas @ z_clusters)
    p_pool = pooled_posterior_at_beta(z_pool, v_pool, mu, beta=1.0, K=K)
    lam1 = compute_lambda1(omegas, C_mat)
    c_max = float(np.max(C_mat - np.diag(np.diag(C_mat)))) if H > 1 else 0.0
    return np.concatenate([p_pool, [v_pool, float(np.max(omegas)), lam1, rho_hat_mean, float(H), c_max]])


def extract_cluster_features(
    z_clusters: np.ndarray,
    v_clusters: np.ndarray,
    cluster_sizes: list[int],
    C_mat: np.ndarray,
    rho_hat_mean: float,
    mu: float,
    loss_matrix: np.ndarray,
    max_H: int = 2,
) -> np.ndarray:
    """
    Rich cluster-level feature vector for supervised baselines:
    includes pooled summary features PLUS top-max_H clusters sorted by size
    (z_bar_h, V_h, cluster size |C_h|, and cluster posterior p_h).
    """
    base = extract_summary_features(z_clusters, v_clusters, C_mat, rho_hat_mean, mu, loss_matrix)
    _, K = loss_matrix.shape
    H = len(v_clusters)
    P_cl = cluster_posteriors(z_clusters, v_clusters, mu, beta=1.0, K=K)
    order = np.argsort([-sz for sz in cluster_sizes])
    extras = []
    for slot in range(max_H):
        if slot < H:
            idx = int(order[slot])
            z_feat = [float(z_clusters[idx])] if K == 2 else list(np.asarray(z_clusters[idx], dtype=float))
            extras.extend(z_feat)
            extras.extend([float(v_clusters[idx]), float(cluster_sizes[idx])])
            extras.extend(list(P_cl[idx]))
        else:
            z_dim = 1 if K == 2 else K
            extras.extend([0.0] * (z_dim + 2 + K))
    return np.concatenate([base, np.asarray(extras, dtype=float)])


class CalibratedLogRegSelector:
    def __init__(self, C: float = 1.0, sample_weight_mode: str = "unweighted"):
        self.C = C
        self.sample_weight_mode = sample_weight_mode
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.K: int = 2

    def fit(self, X: np.ndarray, y: np.ndarray, loss_matrix: np.ndarray) -> "CalibratedLogRegSelector":
        N, D = X.shape
        _, self.K = loss_matrix.shape
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        Xs = (X - self.mean_) / self.std_

        if self.sample_weight_mode == "cost_weighted":
            class_max_cost = np.max(loss_matrix, axis=0)
            sw = class_max_cost[y]
            sw = sw / np.mean(sw)
        else:
            sw = np.ones(N)

        lam = 1.0 / (self.C * N)

        def loss_and_grad(params: np.ndarray):
            W = params[: self.K * D].reshape(self.K, D)
            b = params[self.K * D :]
            logits = Xs @ W.T + b
            probs = softmax(logits, axis=1)
            log_p = np.log(np.clip(probs[np.arange(N), y], 1e-12, 1.0))
            nll = -float(np.mean(sw * log_p)) + 0.5 * lam * float(np.sum(W * W))
            diff = probs.copy()
            diff[np.arange(N), y] -= 1.0
            diff *= sw[:, None] / N
            gW = diff.T @ Xs + lam * W
            gb = np.sum(diff, axis=0)
            return nll, np.concatenate([gW.ravel(), gb])

        p0 = np.zeros(self.K * D + self.K)
        res = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", options={"maxiter": 100})
        self.W = res.x[: self.K * D].reshape(self.K, D)
        self.b = res.x[self.K * D :]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.std_
        return softmax(Xs @ self.W.T + self.b, axis=1)

    def predict_actions_and_risks(self, X: np.ndarray, loss_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = self.predict_proba(X)
        R = P @ loss_matrix.T
        a = np.argmin(R, axis=1)
        r = R[np.arange(len(X)), a]
        return a, r


class CalibratedGBMSelector:
    """Fast vectorized Gradient Boosted Decision Stumps (multiclass log-loss)."""

    def __init__(self, n_estimators: int = 30, lr: float = 0.1, sample_weight_mode: str = "unweighted"):
        self.n_estimators = n_estimators
        self.lr = lr
        self.sample_weight_mode = sample_weight_mode
        self.K = 2
        self.init_logits: np.ndarray | None = None
        self.stumps: list[list[tuple[int, float, float, float]]] = []

    def fit(self, X: np.ndarray, y: np.ndarray, loss_matrix: np.ndarray) -> "CalibratedGBMSelector":
        N, D = X.shape
        _, self.K = loss_matrix.shape
        if self.sample_weight_mode == "cost_weighted":
            class_max_cost = np.max(loss_matrix, axis=0)
            sw = class_max_cost[y]
            sw = sw / np.mean(sw)
        else:
            sw = np.ones(N)

        split_meta = []
        masks = []
        for d in range(D):
            for t in np.unique(np.quantile(X[:, d], np.linspace(0.15, 0.85, 7))):
                split_meta.append((d, float(t)))
                masks.append((X[:, d] <= t).astype(float))
        M_mat = np.array(masks)

        Y_onehot = np.eye(self.K)[y]
        prior = np.clip(np.mean(Y_onehot * sw[:, None], axis=0), 1e-4, 1.0)
        self.init_logits = np.log(prior)
        F = np.tile(self.init_logits, (N, 1))
        self.stumps = []

        for _ in range(self.n_estimators):
            P = softmax(F, axis=1)
            grad = (Y_onehot - P) * sw[:, None]
            hess = np.maximum(P * (1.0 - P) * sw[:, None], 1e-4)

            G_l = M_mat @ grad
            H_l = M_mat @ hess + 1.0
            G_tot = np.sum(grad, axis=0, keepdims=True)
            H_tot = np.sum(hess, axis=0, keepdims=True)
            G_r = G_tot - G_l
            H_r = H_tot - H_l + 2.0
            gains = (G_l * G_l) / H_l + (G_r * G_r) / H_r

            round_stumps = []
            for k in range(self.K):
                best_s = int(np.argmax(gains[:, k]))
                d, t = split_meta[best_s]
                v_l = float(G_l[best_s, k] / H_l[best_s, k])
                v_r = float(G_r[best_s, k] / H_r[best_s, k])
                F[:, k] += self.lr * np.where(X[:, d] <= t, v_l, v_r)
                round_stumps.append((d, t, v_l, v_r))
            self.stumps.append(round_stumps)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        N = len(X)
        F = np.tile(self.init_logits, (N, 1))
        for round_stumps in self.stumps:
            for k, (d, t, v_l, v_r) in enumerate(round_stumps):
                F[:, k] += self.lr * np.where(X[:, d] <= t, v_l, v_r)
        return softmax(F, axis=1)

    def predict_actions_and_risks(self, X: np.ndarray, loss_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = self.predict_proba(X)
        R = P @ loss_matrix.T
        a = np.argmin(R, axis=1)
        r = R[np.arange(len(X)), a]
        return a, r


# ---------------------------------------------------------------------------
# 8. Selective-Risk Metric (AURC) & Oracle Bayes Ceiling
# ---------------------------------------------------------------------------

def compute_aurc(actions: np.ndarray, risks: np.ndarray, y_true: np.ndarray, loss_matrix: np.ndarray) -> float:
    losses = loss_matrix[actions, y_true]
    order = np.argsort(risks, kind="mergesort")
    sorted_losses = losses[order]
    cum_risk = np.cumsum(sorted_losses) / np.arange(1, len(losses) + 1)
    return float(np.mean(cum_risk))


def predict_oracle_bayes(
    z_echo: np.ndarray,
    sig_echo: np.ndarray,
    rho_echo: float,
    z_ind: np.ndarray,
    sig_ind: np.ndarray,
    rho_ind: float,
    is_conflict: bool,
    mu: float,
    echo_wrong_rate: float,
    loss_matrix: np.ndarray,
) -> tuple[int, float]:
    """
    Oracle Bayes ceiling for the 2-cluster Gaussian/Student-t generator:
    computes exact Gaussian log-likelihood of each candidate class y in {0..K-1}
    marginalizing over the known conflict/stance prior (echo_wrong_rate).
    """
    _, K = loss_matrix.shape
    ze, ve, _ = pool_cluster(z_echo, sig_echo, rho_echo, use_dep_correction=True)
    zi, vi, _ = pool_cluster(z_ind, sig_ind, rho_ind, use_dep_correction=True)

    log_liks = np.zeros(K, dtype=float)
    for y in range(K):
        if K == 2:
            s_y = 1.0 if y == 1 else -1.0
            s_w = -s_y
            if not is_conflict:
                log_liks[y] = -0.5 * ((ze - s_y * mu) ** 2 / ve + (zi - s_y * mu) ** 2 / vi)
            else:
                ll_ew = np.log(max(echo_wrong_rate, 1e-9)) - 0.5 * ((ze - s_w * mu) ** 2 / ve + (zi - s_y * mu) ** 2 / vi)
                ll_ec = np.log(max(1.0 - echo_wrong_rate, 1e-9)) - 0.5 * ((ze - s_y * mu) ** 2 / ve + (zi - s_w * mu) ** 2 / vi)
                m_ll = max(ll_ew, ll_ec)
                log_liks[y] = m_ll + np.log(np.exp(ll_ew - m_ll) + np.exp(ll_ec - m_ll))
        else:
            proto_y = np.full(K, -mu / (K - 1))
            proto_y[y] = mu
            if not is_conflict:
                log_liks[y] = -0.5 * (float(np.sum((ze - proto_y) ** 2)) / ve + float(np.sum((zi - proto_y) ** 2)) / vi)
            else:
                terms = []
                for yw in range(K):
                    if yw == y:
                        continue
                    proto_w = np.full(K, -mu / (K - 1))
                    proto_w[yw] = mu
                    p_branch = 1.0 / (K - 1)
                    ll_ew = np.log(max(echo_wrong_rate * p_branch, 1e-9)) - 0.5 * (
                        float(np.sum((ze - proto_w) ** 2)) / ve + float(np.sum((zi - proto_y) ** 2)) / vi
                    )
                    ll_ec = np.log(max((1.0 - echo_wrong_rate) * p_branch, 1e-9)) - 0.5 * (
                        float(np.sum((ze - proto_y) ** 2)) / ve + float(np.sum((zi - proto_w) ** 2)) / vi
                    )
                    terms.extend([ll_ew, ll_ec])
                m_ll = max(terms)
                log_liks[y] = m_ll + np.log(sum(np.exp(t - m_ll) for t in terms))
    p = softmax(log_liks)
    R = loss_matrix @ p
    a = int(np.argmin(R))
    return a, float(R[a])


# ---------------------------------------------------------------------------
# 9. Finite-Sample LTT Bounded-Loss UCB (Clopper-Pearson & Hoeffding-Bentkus)
# ---------------------------------------------------------------------------

def clopper_pearson_ucb(k_err: int, n_acc: int, delta_bonf: float) -> float:
    """Exact one-sided Clopper-Pearson UCB for binary loss L in {0, 1}."""
    from scipy.stats import beta as beta_dist
    if n_acc <= 0:
        return 1.0
    if k_err >= n_acc:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta_bonf, k_err + 1, n_acc - k_err))


def hoeffding_bentkus_ucb(losses: np.ndarray, l_max: float, delta_bonf: float) -> float:
    """
    Valid finite-sample upper confidence bound for any bounded loss L in [0, l_max]
    using the minimum of Hoeffding (1963) and Bentkus (Angelopoulos et al. 2025) bounds
    on normalized losses U_i = L_i / l_max in [0, 1].
    """
    import math
    from scipy.stats import beta as beta_dist
    n = len(losses)
    if n <= 0:
        return float(l_max)
    u = np.clip(np.asarray(losses, dtype=float) / float(l_max), 0.0, 1.0)
    r_hat = float(np.mean(u))
    # Hoeffding bound
    u_hoeff = min(1.0, r_hat + math.sqrt(math.log(1.0 / delta_bonf) / (2.0 * n)))
    # Bentkus bound: e * P(Bin(n, mu) <= ceil(n * r_hat)) >= delta_bonf
    k_ceil = int(math.ceil(n * r_hat - 1e-12))
    if k_ceil >= n:
        u_bent = 1.0
    else:
        p_adj = min(1.0, delta_bonf / math.e)
        u_bent = float(beta_dist.ppf(1.0 - p_adj, k_ceil + 1, n - k_ceil))
    return float(l_max) * min(u_hoeff, u_bent)
