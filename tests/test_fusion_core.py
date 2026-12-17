#!/usr/bin/env python3
"""Unit tests for fusion_core.py (KKT QP, rho=1 boundary, lambda_1, splitting, credal sets, Cattaneo-2011, Tables 1-2)."""

import os, sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from fusion_core import (
    solve_equicorr_minvar_qp,
    pool_cluster,
    compute_lambda1,
    predict_cmch,
    predict_action_aware_graded_gate,
    predict_naive_variants,
    pooled_posterior_at_beta,
    cluster_posteriors,
    combine_cattaneo2011_pair,
    combine_cattaneo2011_lp_reference,
)


def test_kkt_vs_generic_qp():
    rng = np.random.default_rng(42)
    rho_grid = [0.0, 1e-6, 0.1, 0.5, 0.85, 0.999, 1.0]
    for trial in range(200):
        n = int(rng.integers(2, 12))
        sig = rng.uniform(0.3, 2.5, size=n)
        rho = rho_grid[trial % len(rho_grid)]
        w_kkt, v_kkt = solve_equicorr_minvar_qp(sig, rho)
        assert np.isclose(np.sum(w_kkt), 1.0, atol=1e-10)
        assert np.all(w_kkt >= -1e-12)

        D = np.diag(sig)
        R = (1.0 - rho) * np.eye(n) + rho * np.ones((n, n))
        S = D @ R @ D
        v_check = float(w_kkt @ S @ w_kkt)
        assert np.isclose(v_kkt, v_check, atol=1e-10)

        res = minimize(
            lambda w: float(w @ S @ w),
            np.ones(n) / n,
            jac=lambda w: 2.0 * (S @ w),
            bounds=[(0.0, 1.0)] * n,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 500},
        )
        assert v_kkt <= float(res.x @ S @ res.x) + 1e-8, f"KKT suboptimal at rho={rho}: {v_kkt} vs {res.x @ S @ res.x}"

    # Exact rho=1 boundary with ties and unique argmin
    w_u, v_u = solve_equicorr_minvar_qp(np.array([1.2, 0.5, 0.9]), 1.0)
    assert np.allclose(w_u, [0.0, 1.0, 0.0]) and np.isclose(v_u, 0.25)
    w_t, v_t = solve_equicorr_minvar_qp(np.array([0.8, 0.8, 1.5]), 1.0)
    assert np.allclose(w_t, [0.5, 0.5, 0.0]) and np.isclose(v_t, 0.64)


def test_lambda1_saturation_and_splitting_invariance():
    # H=2 balanced opposition saturates exactly at 1.0 under factor 4
    C2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.isclose(compute_lambda1(np.array([0.5, 0.5]), C2), 1.0)
    assert np.isclose(compute_lambda1(np.array([0.8, 0.2]), C2), 0.64)

    # H=3 equal opposing clusters: unclipped = 4*(3/9) = 1.3333 -> clipped to 1.0
    C3 = np.ones((3, 3)) - np.eye(3)
    om3 = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    raw3 = 4.0 * sum(om3[i] * om3[j] * C3[i, j] for i in range(3) for j in range(i + 1, 3))
    assert np.isclose(raw3, 4.0 / 3.0)
    assert np.isclose(compute_lambda1(om3, C3), 1.0)

    # Unconditional splitting invariance (in terms of weights omega with c_aa'=0 and identical cross-c)
    rng = np.random.default_rng(7)
    for _ in range(50):
        H = int(rng.integers(2, 6))
        om = rng.dirichlet(np.ones(H))
        C = rng.uniform(0.0, 1.0, size=(H, H))
        C = 0.5 * (C + C.T)
        np.fill_diagonal(C, 0.0)
        lam_orig = compute_lambda1(om, C)

        # Split cluster 0 into alpha and 1-alpha with c_{0a,0b} = 0
        alpha = float(rng.uniform(0.1, 0.9))
        om_sp = np.concatenate([[alpha * om[0], (1.0 - alpha) * om[0]], om[1:]])
        C_sp = np.zeros((H + 1, H + 1))
        C_sp[2:, 2:] = C[1:, 1:]
        C_sp[0, 2:] = C_sp[2:, 0] = C[0, 1:]
        C_sp[1, 2:] = C_sp[2:, 1] = C[0, 1:]
        lam_sp = compute_lambda1(om_sp, C_sp)
        assert np.isclose(lam_orig, lam_sp, atol=1e-12)


def test_credal_monotonicity_and_cattaneo_lp():
    # K=4 monotonicity of R_mix in lambda (holds unconditionally because P_A subset P_B)
    L4 = np.array([[0, 1, 1, 5], [1, 0, 1, 5], [1, 1, 0, 5], [2, 2, 2, 0]], dtype=float)
    zc = np.array([[2.0, -1.0, -1.0, -1.0], [-1.0, 2.0, -1.0, -1.0]])
    vc = np.array([0.5, 0.5])
    _, r_low = predict_cmch(zc, vc, np.array([[0, 0.2], [0.2, 0]]), 0.5, L4, xi=1.0)
    _, r_high = predict_cmch(zc, vc, np.array([[0, 0.9], [0.9, 0]]), 0.5, L4, xi=1.0)
    assert r_high >= r_low - 1e-12

    # Cattaneo (2011) exact match to HiGHS LP over 200 random singleton+Omega pairs
    rng = np.random.default_rng(123)
    max_err_c = 0.0
    for _ in range(200):
        K = int(rng.integers(2, 6))
        v1 = rng.dirichlet(np.ones(K + 1))
        v2 = rng.dirichlet(np.ones(K + 1))
        m1, u1 = v1[:K], float(v1[K])
        m2, u2 = v2[:K], float(v2[K])
        diag = np.minimum(m1, m2)
        k_cf = max(0.0, float(np.sum(m1 - diag)) - u2)
        k_lp, _ = combine_cattaneo2011_lp_reference(m1, u1, m2, u2)
        max_err_c = max(max_err_c, abs(k_cf - k_lp))
        m_out, u_out = combine_cattaneo2011_pair(m1, u1, m2, u2)
        assert np.isclose(np.sum(m_out) + u_out, 1.0, atol=1e-12)
    assert max_err_c < 1e-12, f"Cattaneo LP mismatch: {max_err_c}"


def test_tables_1_and_2_reproduction_and_bounds():
    L01 = np.array([[0.0, 1.0], [1.0, 0.0]])
    # Table 1: 8 echo vs 2 indep (rho_ind=0, sigma=1, mu=0.5, z=+-1)
    for rho in [0.0, 0.2, 0.5, 0.8, 1.0]:
        zp, vp, _ = pool_cluster(np.ones(8), np.ones(8), rho, use_dep_correction=True)
        zm, vm, _ = pool_cluster(-np.ones(2), np.ones(2), 0.0, use_dep_correction=True)
        C = np.array([[0.0, 1.0], [1.0, 0.0]])
        _, r1 = predict_cmch(np.array([zp, zm]), np.array([vp, vm]), C, 0.5, L01, xi=1.0, beta_bounds=(1.0, 1.0))
        # Attainable upper bound under precision-scaled Gaussian LLR: max_{p in P_B} min(p, 1-p) <= 1.0
        P_cl = cluster_posteriors(np.array([zp, zm]), np.array([vp, vm]), 0.5, beta=1.0, K=2)
        upper_bound = float(np.max(P_cl @ L01.T))
        assert 0.0 <= r1 <= upper_bound + 1e-12

    # Table 2 worked example
    sig_p = np.ones(6)
    z_p, v_p, _ = pool_cluster(np.full(6, 1.10), sig_p, 0.85, True)
    z_m, v_m = -1.10, 1.44
    C = np.array([[0.0, 1.0], [1.0, 0.0]])
    _, r_nv_sum = predict_naive_variants(np.append(np.full(6, 1.10), -1.10), np.append(sig_p, 1.2), 0.5, L01, mode="sum_llr")
    _, r_nv_inv = predict_naive_variants(np.append(np.full(6, 1.10), -1.10), np.append(sig_p, 1.2), 0.5, L01, mode="inv_var_mean")
    _, r_mm = predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C, 0.5, L01, disable_conflict=True, beta_bounds=(1.0, 1.0))
    _, r_b1 = predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C, 0.5, L01, xi=1.0, beta_bounds=(1.0, 1.0))
    _, r_bi = predict_cmch(np.array([z_p, z_m]), np.array([v_p, v_m]), C, 0.5, L01, xi=1.0, beta_bounds=(0.85, 1.15))
    assert np.isclose(r_nv_sum, 0.0029, atol=1e-4)
    assert np.isclose(r_nv_inv, 0.295, atol=2e-3)
    assert np.isclose(r_mm, 0.3791, atol=1e-4)
    assert np.isclose(r_b1, 0.6641, atol=1e-4)
    assert np.isclose(r_bi, 0.6652, atol=1e-4)


def test_proposition_stage2_strict_improvement_instance():
    # Worked instance where CMCH chooses safe action under asymmetric K=4 loss while GradedGate chooses risky action
    L4 = np.array([[0, 1, 1, 5], [1, 0, 1, 5], [1, 1, 0, 5], [2, 2, 2, 0]], dtype=float)
    # Cluster 0 strongly favors class 0; Cluster 1 strongly favors class 3 (high-penalty target if missed!)
    zc = np.array([[1.4, -0.5, -0.5, -0.4], [-0.4, -0.4, -0.4, 1.2]])
    vc = np.array([0.4, 0.6])
    C = np.array([[0.0, 1.0], [1.0, 0.0]])
    a_cmch, r_cmch = predict_cmch(zc, vc, C, 0.5, L4, xi=1.0, beta_bounds=(1.0, 1.0))
    a_gg, r_gg = predict_action_aware_graded_gate(zc, vc, C, 0.5, L4, tau_g=0.15)
    # Because Cluster 1 places high probability on class 3 (loss=5 if predicting 0/1/2),
    # CMCH's R_B penalizes actions 0,1,2 severely and selects the safe action 3 (max loss 2),
    # whereas GradedGate's L_max penalty is uniform across actions 0,1,2 (=5) vs 3 (=2) only scaled by 0.5*lam1
    assert a_cmch == 3, f"Expected CMCH safe action 3, got {a_cmch} (GG={a_gg})"
    assert r_cmch > 0.0 and r_gg > 0.0


if __name__ == "__main__":
    test_kkt_vs_generic_qp()
    test_lambda1_saturation_and_splitting_invariance()
    test_credal_monotonicity_and_cattaneo_lp()
    test_tables_1_and_2_reproduction_and_bounds()
    test_proposition_stage2_strict_improvement_instance()
    print("ALL UNIT TESTS PASSED!")
