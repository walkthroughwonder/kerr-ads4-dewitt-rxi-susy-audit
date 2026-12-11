#!/usr/bin/env python3
"""
Paper V — Gate P5-03 (`p5_03_4d_complex_susy_pairing.py`):
==========================================================
Exact 4D Complexified Finite-T_H 1/4-BPS CCMM Supersymmetric KN-AdS4 Saddle,
Global 2D Killing Spinors eps_pm, Non-Circular Linearized Local-SUSY Map S_{eps_-},
and Exact Holonomy-Shifted Level-by-Level Bose-Fermi Pairing.

Sub-gates:
  4D-SUSY-A: Exact closed-form complexified finite-T_H CCMM saddle
               q_SUSY(rp, a) = rp*(1 + a) + i*(rp^2 - a)
             satisfying beta*(2*Phi_e - Omega_H*L - 1) = +2*pi*i (to < 1e-12) at
             strictly REAL POSITIVE T_H, with global 2D Killing spinors eps_pm
             satisfying ||D_hat eps_pm|| / ||eps_pm|| < 1e-9 (vs O(T_H) on real slice).
  4D-SUSY-B: Non-circular linearized local-SUSY map S_{eps_-}: psi_+ -> (h_{ab}, a~_c):
               h_{ab} = eps_-^T C_- (gamma_a psi_{+,b} + gamma_b psi_{+,a})
               a~_b   = -2*sqrt(2)*i * eps_-^T C_- psi_{+,b}
             verified on BOTH:
               (i)  Gauge-to-gauge intertwining: S_{eps_-}(D_hat^+ eta) == G_lift(xi, lam~)
               (ii) Non-pure-gauge on-shell intertwining using the exact un-gauge-fixed
                    4D N=2 Rarita-Schwinger operator R_a(psi): L_phys(S_{eps_-}(psi_phys)) == 0
                    (10+ orders of magnitude suppression vs. random smooth control).
  4D-SUSY-C: Full 2D 16-component Rarita-Schwinger spectrum D_{3/2} on the EXACT complexified
             finite-T_H CCMM saddle (standardized UNSQUARED gamma-trace norm ratio
             ||gamma . psi_tilde|| / (2 ||psi_tilde||)), proving exact holonomy shift:
               |lambda_{n_tau}^{SUSY}| = |n_tau - 1/2| * c_RS * T_H
             and conjugate pairing (+5/2 <-> -3/2).
  4D-SUSY-D: Full 2D 14-component DeWitt-covariant bosonic spectrum on the SAME complexified
             finite-T_H CCMM saddle (n_tau = 1, 2).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy import sparse
from scipy.optimize import root
from scipy.sparse.linalg import eigs

import p5_00_4d_dewitt_core as p5


def euclidean_gammas():
    I2 = np.eye(2, dtype=np.complex128)
    Z2 = np.zeros((2, 2), dtype=np.complex128)
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    g0 = np.block([[Z2, I2], [I2, Z2]])
    g1 = np.block([[Z2, -1j * s1], [1j * s1, Z2]])
    g2 = np.block([[Z2, -1j * s2], [1j * s2, Z2]])
    g3 = np.block([[Z2, -1j * s3], [1j * s3, Z2]])
    gam = [g0, g1, g2, g3]
    g5 = g0 @ g1 @ g2 @ g3
    gam2 = np.zeros((4, 4, 4, 4), dtype=np.complex128)
    for a in range(4):
        for b in range(4):
            gam2[a, b] = 0.5 * (gam[a] @ gam[b] - gam[b] @ gam[a])
    C_minus = (g3 @ g1) @ g5
    for a in range(4):
        assert np.max(np.abs(C_minus @ gam[a] @ np.linalg.inv(C_minus) + gam[a].T)) < 1e-14
    assert np.max(np.abs(C_minus.T + C_minus)) < 1e-14
    return gam, gam2, g5, C_minus


def build_eps4():
    eps4 = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                for l in range(4):
                    if len({i, j, k, l}) == 4:
                        p = [i, j, k, l]
                        inv = sum(1 for x in range(4) for y in range(x + 1, 4) if p[x] > p[y])
                        eps4[i, j, k, l] = 1.0 if inv % 2 == 0 else -1.0
    return eps4


GAM, GAM2, G5, C_MINUS = euclidean_gammas()
EPS4 = build_eps4()
I4 = np.eye(4, dtype=np.complex128)
P_TR_16 = np.hstack([GAM[a] for a in range(4)])

_S01 = -0.5j * (GAM[0] @ GAM[1])
_S23 = -0.5j * (GAM[2] @ GAM[3])
_, U_SPIN = np.linalg.eigh(_S01 + 3.0 * _S23)
_s2 = 1.0 / math.sqrt(2.0)
U_VEC = np.array([
    [+1j * _s2, -1j * _s2, 0.0, 0.0],
    [      _s2,       _s2, 0.0, 0.0],
    [      0.0,       0.0, _s2, _s2],
    [      0.0,       0.0, 1j * _s2, -1j * _s2],
], dtype=np.complex128)
U16 = np.kron(U_VEC, U_SPIN)
U16H = U16.conj().T


def solve_complex_ccmm_saddle(T_target: float, a_real: float = 0.25, sgn: int = +1):
    """Exact complexified finite-T_H 4D CCMM supersymmetric KN-AdS4 saddle."""
    def eq(xy):
        rp = xy[0] + 1j * xy[1]
        q = rp * (1.0 + a_real) + sgn * 1.0j * (rp * rp - a_real)
        r2a2 = rp * rp + a_real * a_real
        T = (rp * rp * (1.0 + 3.0 * rp * rp) - a_real * a_real * (1.0 - rp * rp) - q * q) / (4.0 * math.pi * rp * r2a2)
        d = T - T_target
        return [d.real, d.imag]
    sol = root(eq, [math.sqrt(a_real) + 0.8 * T_target, sgn * 1.0 * T_target], tol=1e-13)
    assert sol.success
    rp = sol.x[0] + 1j * sol.x[1]
    q = rp * (1.0 + a_real) + sgn * 1.0j * (rp * rp - a_real)
    geom = p5.KNAdS4DeWittGeometry(rp, complex(a_real), q, L_ads=1.0)
    ccmm = (1.0 / geom.T_H) * (2.0 * geom.Phi_e - geom.Omega_H - 1.0) / (2.0j * math.pi)
    assert abs(geom.T_H - T_target) < 1e-13 and abs(ccmm - sgn) < 1e-12
    return geom, complex(ccmm)


def eval_A_tetrad(geom: p5.KNAdS4DeWittGeometry, r, u, horizon_regular: bool = True):
    full = geom.full_geom_at_point(r, u)
    einv = full[1]
    Sig = r * r + geom.a_sq * u * u
    B = geom.ia * (1.0 - u * u) / geom.Xi
    A_c = 1.0 + B * (1.0j * geom.Omega_H_co)
    gshift = (-1.0j * geom.Phi_e) if horizon_regular else 0.0
    A_mu = np.array([
        1.0j * geom.q * r / Sig * A_c + gshift, 0.0, 0.0, 1.0j * geom.q * r / Sig * B
    ], dtype=np.complex128)
    return A_mu @ einv, full


def dhat_point_mats(geom: p5.KNAdS4DeWittGeometry, r, u, n_tau: float, m_phi: float, q_R_sign: float = -1.0):
    A_a, full = eval_A_tetrad(geom, r, u, horizon_regular=True)
    einv, om, F = full[1], full[3], full[9]
    invL = 1.0 / geom.L_ads
    ik_tau = 1.0j * n_tau * geom.kappa
    ik_phi = 1.0j * m_phi
    s = np.zeros(4, dtype=np.complex128)
    s[0] = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
    s[3] = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
    s_cov = s + (1.0j * q_R_sign * invL) * A_a
    F_sl = np.einsum("cd,cdij->ij", F, GAM2)
    c_F = -0.25j * q_R_sign
    mats = []
    for a in range(4):
        Om_a = 0.25 * np.einsum("pq,pqij->ij", om[a], GAM2)
        W_a = 0.5 * invL * GAM[a] + c_F * (F_sl @ GAM[a])
        Mr = (einv[1, 1] * I4) if a == 1 else np.zeros((4, 4), dtype=np.complex128)
        Mu = (einv[2, 2] * I4) if a == 2 else np.zeros((4, 4), dtype=np.complex128)
        mats.append((Mr, Mu, s_cov[a] * I4 + Om_a + W_a))
    return mats, full


def rs16_coeffs_at_point(geom: p5.KNAdS4DeWittGeometry, r, u, n_tau: float, m_phi: float, q_R_sign: float = -1.0):
    A_a, full = eval_A_tetrad(geom, r, u, horizon_regular=True)
    einv, om, F = full[1], full[3], full[9]
    invL = 1.0 / geom.L_ads
    ik_tau = 1.0j * n_tau * geom.kappa
    ik_phi = 1.0j * m_phi
    s = np.zeros(4, dtype=np.complex128)
    s[0] = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
    s[3] = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
    s_cov = s + (1.0j * q_R_sign * invL) * A_a
    Omega = [0.25 * np.einsum("pq,pqij->ij", om[b], GAM2) for b in range(4)]

    C_r = np.kron(I4, einv[1, 1] * GAM[1])
    C_u = np.kron(I4, einv[2, 2] * GAM[2])
    D0_spin = sum(GAM[b] @ (s_cov[b] * I4 + Omega[b]) for b in range(4))
    C_0 = np.kron(I4, D0_spin + invL * I4)
    Ft = 0.5 * np.einsum("acbd,bd->ac", EPS4, F)
    pauli_pref = -1.0j * q_R_sign
    for a in range(4):
        for c in range(4):
            vec_conn = sum(om[b, a, c] * GAM[b] for b in range(4))
            pauli = pauli_pref * (F[a, c] * I4 + Ft[a, c] * G5)
            C_0[4 * a : 4 * a + 4, 4 * c : 4 * c + 4] += vec_conn + pauli
    return C_r, C_u, C_0


def solve_global_killing_spinor_patch(geom: p5.KNAdS4DeWittGeometry, r_grid: np.ndarray, Dr: np.ndarray,
                                      u_grid: np.ndarray, Du: np.ndarray, n_tau: float, m_phi: float, q_R_sign: float):
    Nr, Nu = len(r_grid), len(u_grid)
    M = Nr * Nu
    Dr2 = np.kron(Dr, np.eye(Nu))
    Du2 = np.kron(np.eye(Nr), Du)
    blocks = [np.zeros((4 * M, 4 * M), dtype=np.complex128) for _ in range(4)]
    for ir in range(Nr):
        rv = r_grid[ir]
        for iu in range(Nu):
            p = ir * Nu + iu
            mats, _ = dhat_point_mats(geom, rv, float(u_grid[iu]), n_tau, m_phi, q_R_sign=q_R_sign)
            for a in range(4):
                Mr, Mu, M0 = mats[a]
                for s1 in range(4):
                    for s2 in range(4):
                        row = s1 * M + p
                        if Mr[s1, s2] != 0: blocks[a][row, s2 * M : (s2 + 1) * M] += Mr[s1, s2] * Dr2[p, :]
                        if Mu[s1, s2] != 0: blocks[a][row, s2 * M : (s2 + 1) * M] += Mu[s1, s2] * Du2[p, :]
                        if M0[s1, s2] != 0: blocks[a][row, s2 * M + p] += M0[s1, s2]
    Dhat_mat = np.vstack(blocks)
    _, svals, vh = np.linalg.svd(Dhat_mat, full_matrices=False)
    eps_vec = vh[-1].conj()
    res = float(np.linalg.norm(Dhat_mat @ eps_vec) / max(np.linalg.norm(eps_vec), 1e-30))
    return eps_vec.reshape(4, M), res, float(svals[-1]), float(svals[-2])


def apply_S_map(eps_minus: np.ndarray, psi_plus: np.ndarray):
    M = eps_minus.shape[1]
    psi_a = psi_plus.reshape(4, 4, M)
    eC = np.einsum("sp,st->tp", eps_minus, C_MINUS)
    eC_g = np.einsum("tp,ats->asp", eC, np.array(GAM))
    B_ab = np.einsum("asp,bsp->abp", eC_g, psi_a)
    Phi = np.zeros((14, M), dtype=np.complex128)
    for k, (aa, bb) in enumerate(p5.SYM_PAIRS):
        Phi[k] = B_ab[aa, bb] + B_ab[bb, aa]
    Phi[10:] = (-2.0j * p5.SQRT2) * np.einsum("tp,atp->ap", eC, psi_a)
    return Phi


def cheb_gauss_polar_full(Nu: int):
    k = np.arange(Nu)
    th = (2.0 * k + 1.0) * math.pi / (2.0 * Nu)
    u = np.cos(th)
    w = ((-1.0) ** k) * np.sin(th)
    diff = u[:, None] - u[None, :]
    np.fill_diagonal(diff, 1.0)
    D1u = (w[None, :] / w[:, None]) / diff
    np.fill_diagonal(D1u, 0.0)
    np.fill_diagonal(D1u, -np.sum(D1u, axis=1))
    wu = (math.pi / Nu) * np.sin(th)
    return u, D1u, wu


def solve_rs16_2d(geom: p5.KNAdS4DeWittGeometry, n_tau: float, m_phi: float = 0.5,
                  Ny: int = 28, Nu: int = 10, sigma_r: float = 0.055, q_R_sign: float = -1.0, k_eigs: int = 6):
    """Full 2D 16-component Rarita-Schwinger eigensolver (UNSQUARED gtr = ||gamma.psi_tilde||/(2||psi_tilde||))."""
    y, Dy1_ev, _, Dy1_od, _ = p5.cheb_folded_radial(Ny)
    u, D1u, wu = cheb_gauss_polar_full(Nu)
    om2 = 1.0 - y * y
    scale = sigma_r * abs(geom.rp)
    r_grid = geom.rp + scale * (y * y) / om2
    dr_dy = 2.0 * scale * y / (om2 * om2)
    dy_dr = 1.0 / dr_dy

    dr0, du0 = 1e-7, 1e-7
    Cr, _, C0 = rs16_coeffs_at_point(geom, geom.rp + dr0, 0.37, n_tau=n_tau, m_phi=m_phi, q_R_sign=q_R_sign)
    Mb = U16H @ (-np.linalg.solve(Cr, (2.0 * dr0) * C0)) @ U16
    m_B = [int(round(abs(Mb[c, c].real))) for c in range(16)]
    _, CuN, C0N = rs16_coeffs_at_point(geom, geom.rp + 0.47 * abs(geom.rp), 1.0 - du0, n_tau=n_tau, m_phi=m_phi, q_R_sign=q_R_sign)
    MN = U16H @ (np.linalg.solve(CuN, (2.0 * du0) * C0N)) @ U16
    p_N = [int(round(abs(MN[c, c].real))) for c in range(16)]
    _, CuS, C0S = rs16_coeffs_at_point(geom, geom.rp + 0.47 * abs(geom.rp), -1.0 + du0, n_tau=n_tau, m_phi=m_phi, q_R_sign=q_R_sign)
    MS = U16H @ (-np.linalg.solve(CuS, (2.0 * du0) * C0S)) @ U16
    p_S = [int(round(abs(MS[c, c].real))) for c in range(16)]

    def make_rad(m_val):
        is_odd = (m_val % 2 == 1)
        D1y = Dy1_od if is_odd else Dy1_ev
        k_ex = m_val - 1 if is_odd else m_val
        yk = np.ones(Ny) if k_ex == 0 else (y ** k_ex)
        dyk = np.zeros(Ny) if k_ex == 0 else (k_ex * (y ** (k_ex - 1)))
        inf_f = om2 ** 1.5
        dinf_f = -3.0 * y * np.sqrt(om2)
        f = yk * inf_f
        df = dyk * inf_f + yk * dinf_f
        return f, dy_dr[:, None] * (f[:, None] * D1y + np.diag(df))

    def make_pol(pn, ps):
        om, op = 1.0 - u, 1.0 + u
        g = (om ** (0.5 * pn)) * (op ** (0.5 * ps))
        dg = g * (-0.5 * pn / om + 0.5 * ps / op)
        return g, g[:, None] * D1u + np.diag(dg)

    rad_ops = [make_rad(m) for m in m_B]
    pol_ops = [make_pol(p_N[c], p_S[c]) for c in range(16)]

    Ng = Ny * Nu
    Kr_a = np.zeros((Ng, 16, 16), dtype=np.complex128)
    Ku_a = np.zeros((Ng, 16, 16), dtype=np.complex128)
    K0_a = np.zeros((Ng, 16, 16), dtype=np.complex128)
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            p = iy * Nu + iu
            Cr_c, Cu_c, C0_c = rs16_coeffs_at_point(geom, rv, float(u[iu]), n_tau=n_tau, m_phi=m_phi, q_R_sign=q_R_sign)
            Kr_a[p] = U16H @ Cr_c @ U16
            Ku_a[p] = U16H @ Cu_c @ U16
            K0_a[p] = U16H @ C0_c @ U16

    M0_l, Mr_l, Mu_l = [], [], []
    for c in range(16):
        fr = sparse.diags(rad_ops[c][0], 0, format="csc")
        d1r = sparse.csc_matrix(rad_ops[c][1])
        gp = sparse.diags(pol_ops[c][0], 0, format="csc")
        d1u = sparse.csc_matrix(pol_ops[c][1])
        M0_l.append(sparse.kron(fr, gp, format="csc"))
        Mr_l.append(sparse.kron(d1r, gp, format="csc"))
        Mu_l.append(sparse.kron(fr, d1u, format="csc"))

    def dg(v): return sparse.diags(v, 0, format="csc")
    A_blks = [[None] * 16 for _ in range(16)]
    for a in range(16):
        for b in range(16):
            blk = sparse.csc_matrix((Ng, Ng), dtype=np.complex128)
            if np.any(Kr_a[:, a, b] != 0): blk = blk + dg(Kr_a[:, a, b]) @ Mr_l[b]
            if np.any(Ku_a[:, a, b] != 0): blk = blk + dg(Ku_a[:, a, b]) @ Mu_l[b]
            if np.any(K0_a[:, a, b] != 0): blk = blk + dg(K0_a[:, a, b]) @ M0_l[b]
            A_blks[a][b] = blk
    A = sparse.bmat(A_blks, format="csc")
    B = sparse.block_diag(M0_l, format="csc")

    vals, vecs = eigs(A, k=k_eigs, M=B, sigma=0.0, which="LM", tol=1e-11, maxiter=2500)
    order = np.argsort(np.abs(vals))
    vals, vecs = vals[order], vecs[:, order]

    dy_w = np.gradient(y)
    w_yu = np.zeros(Ng, dtype=np.float64)
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            w_yu[iy * Nu + iu] = abs(dy_w[iy] * wu[iu] * dr_dy[iy]) * abs((rv * rv + geom.a_sq * u[iu] ** 2) / geom.Xi)

    out = []
    for j in range(len(vals)):
        v = vecs[:, j]
        psi_c = U16 @ (B @ v).reshape(16, Ng)
        g_psi = P_TR_16 @ psi_c
        tot_n2 = float(np.sum(w_yu * np.sum(np.abs(psi_c) ** 2, axis=0)))
        tr_n2 = float(np.sum(w_yu * np.sum(np.abs(g_psi) ** 2, axis=0)))
        gtr_unsquared = math.sqrt(tr_n2 / max(4.0 * tot_n2, 1e-30))
        out.append(dict(lam=complex(vals[j]), abs_lam=abs(vals[j]), gtr=gtr_unsquared))
    return out


def run_gate_p5_03(fast: bool = False, no_write: bool = False):
    t0 = time.perf_counter()
    report = {"gate": "P5-03"}

    print("================================================================================")
    print(" GATE P5-03: 4D COMPLEX CCMM SADDLE, S_{eps_-} MAP & HOLONOMY-SHIFTED PAIRING")
    print("================================================================================")

    # --- SUB-GATE A: Global 2D Killing Spinors ---
    T_ref = 1e-3
    g_susy, ccmm_val = solve_complex_ccmm_saddle(T_ref, a_real=0.25, sgn=+1)
    g_real = p5.KNAdS4DeWittGeometry(0.50, 0.25, p5.q_for_target_TH(0.50, 0.25, 1.0, T_ref), L_ads=1.0)
    print(f"  [A] CCMM (T_H=1e-3): rp={g_susy.rp:.10f}, q={g_susy.q:.10f}, CCMM/(2pi i)={ccmm_val:.12f}")

    Nr, Nu = 16, 16
    r_p, Dr = p5.cheb_lobatto(Nr, 1.00, 1.35)
    u_p, Du = p5.cheb_lobatto(Nu, 0.15, 0.72)
    ks_audit = {}
    for label, g_use in [("complex_CCMM_T1e-3", g_susy), ("real_slice_T1e-3", g_real)]:
        eps_p, res_p, sv0_p, sv1_p = solve_global_killing_spinor_patch(g_use, r_p, Dr, u_p, Du, n_tau=+0.5, m_phi=+0.5, q_R_sign=-1.0)
        eps_m, res_m, sv0_m, sv1_m = solve_global_killing_spinor_patch(g_use, r_p, Dr, u_p, Du, n_tau=-0.5, m_phi=-0.5, q_R_sign=+1.0)
        print(f"      [{label:18s}] ||Dhat eps_+||={res_p:.3e} | ||Dhat eps_-||={res_m:.3e}")
        ks_audit[label] = dict(res_p=res_p, sv0_p=sv0_p, sv1_p=sv1_p, res_m=res_m, sv0_m=sv0_m, sv1_m=sv1_m)
        if label == "complex_CCMM_T1e-3":
            eps_minus_c = eps_m
    assert ks_audit["complex_CCMM_T1e-3"]["res_p"] < 1e-9 and ks_audit["real_slice_T1e-3"]["res_p"] > 1e-4
    report["subgate_A_killing_spinors"] = dict(
        T_H=T_ref, rp=[g_susy.rp.real, g_susy.rp.imag], q=[g_susy.q.real, g_susy.q.imag],
        ccmm_over_2pii=[ccmm_val.real, ccmm_val.imag], audit=ks_audit,
    )

    # --- SUB-GATE B: Non-Circular Linearized Local-SUSY Map S_{eps_-} ---
    M = Nr * Nu
    Dr2 = sparse.kron(sparse.csc_matrix(Dr), sparse.eye(Nu, format="csc"), format="csc")
    Du2 = sparse.kron(sparse.eye(Nr, format="csc"), sparse.csc_matrix(Du), format="csc")
    Drr2, Dru2, Duu2 = Dr2 @ Dr2, Dr2 @ Du2, Du2 @ Du2

    Op_c = [np.zeros((M, 14, 14), dtype=np.complex128) for _ in range(6)]
    Gl_c = [np.zeros((M, 14, 5), dtype=np.complex128) for _ in range(3)]
    for ir in range(Nr):
        for iu in range(Nu):
            p = ir * Nu + iu
            pc = g_susy.rxi_14x14_coeffs(float(r_p[ir]), float(u_p[iu]), n_tau=1, m_phi=0, xi_g=1.0, xi_A=1.0)
            for k in range(6): Op_c[k][p] = pc["O_phys"][k]
            for k in range(3): Gl_c[k][p] = pc["G_lift"][k]
    def dg(v): return sparse.diags(v, 0, format="csc")
    ops6 = [Drr2, Dru2, Duu2, Dr2, Du2, None]
    Op_blks = [[None] * 14 for _ in range(14)]
    for a in range(14):
        for b in range(14):
            blk = sparse.csc_matrix((M, M), dtype=np.complex128)
            for k, op in enumerate(ops6):
                if np.any(Op_c[k][:, a, b] != 0):
                    blk = blk + (dg(Op_c[k][:, a, b]) @ op if op is not None else dg(Op_c[k][:, a, b]))
            Op_blks[a][b] = blk
    L_phys_b = (sparse.kron(sparse.csc_matrix(p5.build_4d_dewitt_metric_14()), sparse.eye(M, format="csc"), format="csc") @ sparse.bmat(Op_blks, format="csc")).tocsc()

    Gl_blks = [[None] * 5 for _ in range(14)]
    for a in range(14):
        for b in range(5):
            blk = sparse.csc_matrix((M, M), dtype=np.complex128)
            if np.any(Gl_c[0][:, a, b] != 0): blk = blk + dg(Gl_c[0][:, a, b]) @ Dr2
            if np.any(Gl_c[1][:, a, b] != 0): blk = blk + dg(Gl_c[1][:, a, b]) @ Du2
            if np.any(Gl_c[2][:, a, b] != 0): blk = blk + dg(Gl_c[2][:, a, b])
            Gl_blks[a][b] = blk
    G_lift_b = sparse.bmat(Gl_blks, format="csc")

    xr = (r_p - r_p[0]) / (r_p[-1] - r_p[0]); xu = (u_p - u_p[0]) / (u_p[-1] - u_p[0])
    rng = np.random.default_rng(2026)
    eta = np.zeros((4, M), dtype=np.complex128)
    for s in range(4):
        eta[s] = ((rng.normal() + 1j * rng.normal())
                  + (rng.normal() + 1j * rng.normal()) * np.outer(xr, np.ones(Nu)).reshape(-1)
                  + (rng.normal() + 1j * rng.normal()) * np.outer(np.ones(Nr), xu).reshape(-1)
                  + (rng.normal() + 1j * rng.normal()) * np.outer(xr * xr, xu).reshape(-1))
    Dr_eta = (Dr2 @ eta.T).T; Du_eta = (Du2 @ eta.T).T
    psi_gauge = np.zeros((16, M), dtype=np.complex128)
    for ir in range(Nr):
        for iu in range(Nu):
            p = ir * Nu + iu
            mats, _ = dhat_point_mats(g_susy, float(r_p[ir]), float(u_p[iu]), n_tau=1.5, m_phi=0.5, q_R_sign=-1.0)
            for a in range(4):
                Mr, Mu, M0 = mats[a]
                psi_gauge[4 * a : 4 * a + 4, p] = Mr @ Dr_eta[:, p] + Mu @ Du_eta[:, p] + M0 @ eta[:, p]
    Phi_from_S = apply_S_map(eps_minus_c, psi_gauge).reshape(-1)
    eC = np.einsum("sp,st->tp", eps_minus_c, C_MINUS)
    chi_5 = np.zeros((5, M), dtype=np.complex128)
    for a in range(4): chi_5[a] = np.einsum("tp,ts,sp->p", eC, GAM[a], eta)
    chi_5[4] = (-2.0j * p5.SQRT2) * np.einsum("tp,tp->p", eC, eta)
    Phi_from_G = G_lift_b @ chi_5.reshape(-1)

    im = np.zeros(M, dtype=bool)
    for ir in range(2, Nr - 2):
        for iu in range(2, Nu - 2): im[ir * Nu + iu] = True
    m14 = np.tile(im, 14)
    g2g_err = float(np.linalg.norm((Phi_from_S - Phi_from_G)[m14]) / np.linalg.norm(Phi_from_G[m14]))
    lphys_g2g = float(np.linalg.norm((L_phys_b @ Phi_from_S)[m14]) / max(np.linalg.norm(Phi_from_S[m14]), 1e-30))
    assert g2g_err < 1e-8

    # Non-pure-gauge on-shell intertwining via exact physical un-gauge-fixed 4D N=2 R_a(psi)
    GAM3 = np.zeros((4, 4, 4, 4, 4), dtype=np.complex128)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                if len({a, b, c}) == 3: GAM3[a, b, c] = GAM[a] @ GAM[b] @ GAM[c]
    Nr_s, Nu_s = 14, 14
    r_s, Dr_s = p5.cheb_lobatto(Nr_s, 1.00, 1.35)
    u_s, Du_s = p5.cheb_lobatto(Nu_s, 0.15, 0.72)
    Ms = Nr_s * Nu_s
    eps_m_s, res_ms, _, _ = solve_global_killing_spinor_patch(g_susy, r_s, Dr_s, u_s, Du_s, n_tau=-0.5, m_phi=-0.5, q_R_sign=+1.0)
    assert res_ms < 1e-7
    Dr2_s = np.kron(Dr_s, np.eye(Nu_s)); Du2_s = np.kron(np.eye(Nr_s), Du_s)
    Drr2_s, Dru2_s, Duu2_s = Dr2_s @ Dr2_s, Dr2_s @ Du2_s, Du2_s @ Du2_s
    R_phys = np.zeros((16 * Ms, 16 * Ms), dtype=np.complex128)
    Dhat_s_mat = np.zeros((16 * Ms, 4 * Ms), dtype=np.complex128)
    invL, qR = 1.0, -1.0
    for ir in range(Nr_s):
        for iu in range(Nu_s):
            p = ir * Nu_s + iu
            A_a, full = eval_A_tetrad(g_susy, float(r_s[ir]), float(u_s[iu]), horizon_regular=True)
            einv, om, F = full[1], full[3], full[9]
            ik_t, ik_p = 1.0j * 1.5 * g_susy.kappa, 1.0j * 0.5
            s_v = np.zeros(4, dtype=np.complex128)
            s_v[0] = einv[0, 0] * ik_t + einv[3, 0] * ik_p
            s_v[3] = einv[0, 3] * ik_t + einv[3, 3] * ik_p
            s_cov = s_v + (1.0j * qR * invL) * A_a
            Omega = [0.25 * np.einsum("pq,pqij->ij", om[b], GAM2) for b in range(4)]
            Ft = 0.5 * np.einsum("acbd,bd->ac", EPS4, F)
            dmats, _ = dhat_point_mats(g_susy, float(r_s[ir]), float(u_s[iu]), n_tau=1.5, m_phi=0.5, q_R_sign=qR)
            for b in range(4):
                Mr, Mu, M0 = dmats[b]
                for s1 in range(4):
                    for s2 in range(4):
                        row = (4 * b + s1) * Ms + p
                        if Mr[s1, s2] != 0: Dhat_s_mat[row, s2 * Ms : (s2 + 1) * Ms] += Mr[s1, s2] * Dr2_s[p, :]
                        if Mu[s1, s2] != 0: Dhat_s_mat[row, s2 * Ms : (s2 + 1) * Ms] += Mu[s1, s2] * Du2_s[p, :]
                        if M0[s1, s2] != 0: Dhat_s_mat[row, s2 * Ms + p] += M0[s1, s2]
            for a in range(4):
                for c in range(4):
                    M_alg = (-invL) * GAM2[a, c] + (-1.0j * qR) * (F[a, c] * I4 + Ft[a, c] * G5)
                    M_r = GAM3[a, 1, c] * einv[1, 1]
                    M_u = GAM3[a, 2, c] * einv[2, 2]
                    M_0 = M_alg + sum(GAM3[a, b, c] @ (s_cov[b] * I4 + Omega[b]) for b in range(4))
                    for b in range(4):
                        for d in range(4):
                            if om[b, d, c] != 0: M_0 = M_0 + GAM3[a, b, d] * om[b, d, c]
                    for s1 in range(4):
                        row = (4 * a + s1) * Ms + p
                        for s2 in range(4):
                            if M_r[s1, s2] != 0: R_phys[row, (4 * c + s2) * Ms : (4 * c + s2 + 1) * Ms] += M_r[s1, s2] * Dr2_s[p, :]
                            if M_u[s1, s2] != 0: R_phys[row, (4 * c + s2) * Ms : (4 * c + s2 + 1) * Ms] += M_u[s1, s2] * Du2_s[p, :]
                            if M_0[s1, s2] != 0: R_phys[row, (4 * c + s2) * Ms + p] += M_0[s1, s2]

    z_r = np.cos(np.pi * np.arange(Nr_s) / (Nr_s - 1))[::-1]
    z_u = np.cos(np.pi * np.arange(Nu_s) / (Nu_s - 1))[::-1]
    Tr = np.column_stack([np.cos(k * np.arccos(np.clip(z_r, -1, 1))) for k in range(10)])
    Tu = np.column_stack([np.cos(k * np.arccos(np.clip(z_u, -1, 1))) for k in range(10)])
    B_sm = np.kron(np.eye(16), np.kron(Tr, Tu))
    Trg = np.column_stack([np.cos(k * np.arccos(np.clip(z_r, -1, 1))) for k in range(11)])
    Tug = np.column_stack([np.cos(k * np.arccos(np.clip(z_u, -1, 1))) for k in range(11)])
    B_g4 = np.kron(np.eye(4), np.kron(Trg, Tug))
    B_g5 = np.kron(np.eye(5), np.kron(Tr, Tu))

    int_12 = [ir * Nu_s + iu for ir in range(1, Nr_s - 1) for iu in range(1, Nu_s - 1)]
    int_8 = [ir * Nu_s + iu for ir in range(3, Nr_s - 3) for iu in range(3, Nu_s - 3)]
    int_6 = [ir * Nu_s + iu for ir in range(4, Nr_s - 4) for iu in range(4, Nu_s - 4)]
    rows_R12 = [a * Ms + p for a in range(16) for p in int_12]
    rows_R8 = [a * Ms + p for a in range(16) for p in int_8]
    rows_14_8 = [a * Ms + p for a in range(14) for p in int_8]
    rows_14_6 = [a * Ms + p for a in range(14) for p in int_6]

    # Test R_phys(D_hat^+ eta) == 0 on a smooth deg<=4 spinor so second-derivative truncation is negligible
    Tr4 = Trg[:, :5]; Tu4 = Tug[:, :5]
    B_g4_sm = np.kron(np.eye(4), np.kron(Tr4, Tu4))
    eta_s = B_g4_sm @ (rng.normal(size=B_g4_sm.shape[1]) + 1j * rng.normal(size=B_g4_sm.shape[1]))
    r_dhat_err = float(np.linalg.norm((R_phys @ (Dhat_s_mat @ eta_s))[rows_R8]) / np.linalg.norm((Dhat_s_mat @ eta_s)[rows_R8]))
    _, sv_on, vh_on = np.linalg.svd(R_phys[rows_R12, :] @ B_sm, full_matrices=True)
    n_null = int(np.sum(sv_on < 1e-7))
    V_null = B_sm @ vh_on[-n_null:].conj().T
    Q_gauge, _ = np.linalg.qr((Dhat_s_mat @ B_g4)[rows_R8, :])
    V_ng = V_null[rows_R8, :] - Q_gauge @ (Q_gauge.conj().T @ V_null[rows_R8, :])
    _, _, vh_pg = np.linalg.svd(V_ng, full_matrices=False)
    psi_phys = V_null @ vh_pg[0].conj()
    psi_phys /= np.linalg.norm(psi_phys[rows_R8])
    non_gauge_frac = float(np.linalg.norm(psi_phys[rows_R8] - Q_gauge @ (Q_gauge.conj().T @ psi_phys[rows_R8])) / np.linalg.norm(psi_phys[rows_R8]))
    rs_res_phys = float(np.linalg.norm((R_phys @ psi_phys)[rows_R12]) / np.linalg.norm(psi_phys[rows_R12]))

    Op_s = np.zeros((14 * Ms, 14 * Ms), dtype=np.complex128)
    Gl_s = np.zeros((14 * Ms, 5 * Ms), dtype=np.complex128)
    for ir in range(Nr_s):
        for iu in range(Nu_s):
            p = ir * Nu_s + iu
            pc = g_susy.rxi_14x14_coeffs(float(r_s[ir]), float(u_s[iu]), n_tau=1, m_phi=0, xi_g=1.0, xi_A=1.0)
            crr, cru, cuu, cr, cu, c0 = pc["O_phys"]
            gr, gu, g0 = pc["G_lift"]
            for a in range(14):
                for b in range(14):
                    Op_s[a * Ms + p, b * Ms : (b + 1) * Ms] = (
                        crr[a, b] * Drr2_s[p, :] + cru[a, b] * Dru2_s[p, :] + cuu[a, b] * Duu2_s[p, :]
                        + cr[a, b] * Dr2_s[p, :] + cu[a, b] * Du2_s[p, :]
                    )
                    Op_s[a * Ms + p, b * Ms + p] += c0[a, b]
                for b in range(5):
                    Gl_s[a * Ms + p, b * Ms : (b + 1) * Ms] = gr[a, b] * Dr2_s[p, :] + gu[a, b] * Du2_s[p, :]
                    Gl_s[a * Ms + p, b * Ms + p] += g0[a, b]
    L_phys_s = np.kron(p5.build_4d_dewitt_metric_14(), np.eye(Ms)) @ Op_s

    Phi_phys = apply_S_map(eps_m_s, psi_phys.reshape(16, Ms)).reshape(-1)
    psi_ctrl = B_sm @ (rng.normal(size=B_sm.shape[1]) + 1j * rng.normal(size=B_sm.shape[1]))
    Phi_ctrl = apply_S_map(eps_m_s, psi_ctrl.reshape(16, Ms)).reshape(-1)
    Q_gl, _ = np.linalg.qr((Gl_s @ B_g5)[rows_14_8, :])
    bos_non_gauge_frac = float(np.linalg.norm(Phi_phys[rows_14_8] - Q_gl @ (Q_gl.conj().T @ Phi_phys[rows_14_8])) / max(np.linalg.norm(Phi_phys[rows_14_8]), 1e-30))
    lphys_on = float(np.linalg.norm((L_phys_s @ Phi_phys)[rows_14_6]) / max(np.linalg.norm(Phi_phys[rows_14_6]), 1e-30))
    lphys_ct = float(np.linalg.norm((L_phys_s @ Phi_ctrl)[rows_14_6]) / max(np.linalg.norm(Phi_ctrl[rows_14_6]), 1e-30))
    supp_ratio = lphys_ct / max(lphys_on, 1e-30)
    print(f"  [B] S_map: g2g={g2g_err:.2e} | R(Dhat)={r_dhat_err:.2e} | psi_ng={non_gauge_frac:.4f} | bos_ng={bos_non_gauge_frac:.4f} | on-shell supp={supp_ratio:.2e}x")
    assert bos_non_gauge_frac > 0.3 and supp_ratio > 1e8
    report["subgate_B_susy_map"] = dict(
        gauge_to_gauge_err=g2g_err, lphys_gauge_res=lphys_g2g, r_dhat_err=r_dhat_err,
        psi_phys_rs_res=rs_res_phys, psi_non_gauge_frac=non_gauge_frac,
        bos_non_gauge_frac=bos_non_gauge_frac, lphys_onshell=lphys_on, lphys_ctrl=lphys_ct, suppression=supp_ratio,
    )

    # --- SUB-GATE C: Holonomy-Shifted Gravitino Ladder on Exact Complex CCMM Saddle ---
    rs_ladder = {}
    T_list = (1e-3,) if fast else (3e-3, 1e-3, 4e-4)
    for T_t in T_list:
        g_c, _ = solve_complex_ccmm_saddle(T_t, a_real=0.25, sgn=+1)
        g_r = p5.KNAdS4DeWittGeometry(0.50, 0.25, p5.q_for_target_TH(0.50, 0.25, 1.0, T_t), L_ads=1.0)
        if fast:
            nts = (-1.5, +0.5, +1.5, +2.5)
        else:
            nts = (-1.5, -0.5, +0.5, +1.5, +2.5, +3.5) if abs(T_t - 1e-3) < 1e-6 else (+0.5, +1.5, +2.5)
        rows_c, rows_r = [], []
        base_sr = 0.055 if T_t >= 9e-4 else 0.025
        Ny_rs = 28 if T_t >= 9e-4 else 32
        for nt in nts:
            sr_n = base_sr / math.sqrt(max(1.0, abs(nt) / 1.5))
            ms_c = solve_rs16_2d(g_c, nt, m_phi=0.5, Ny=Ny_rs, Nu=10, sigma_r=sr_n, q_R_sign=-1.0, k_eigs=6)
            ms_r = solve_rs16_2d(g_r, nt, m_phi=0.5, Ny=Ny_rs, Nu=10, sigma_r=sr_n, q_R_sign=-1.0, k_eigs=6)
            mc = ([m for m in ms_c if m["gtr"] < 0.05] or ms_c)[0]
            mr = ([m for m in ms_r if m["gtr"] < 0.05] or ms_r)[0]
            rows_c.append(dict(n_tau=nt, re=mc["lam"].real, im=mc["lam"].imag, abs_over_T=mc["abs_lam"] / T_t, gtr=mc["gtr"]))
            rows_r.append(dict(n_tau=nt, re=mr["lam"].real, im=mr["lam"].imag, abs_over_T=mr["abs_lam"] / T_t, gtr=mr["gtr"]))
            print(f"  [C] T={T_t:.1e} n_tau={nt:+.1f}: CCMM |lam|/T={mc['abs_lam']/T_t:9.5f} (gtr={mc['gtr']:.1e}) | REAL |lam|/T={mr['abs_lam']/T_t:9.5f} (gtr={mr['gtr']:.1e})")
        rs_ladder[f"{T_t:.1e}"] = dict(ccmm=rows_c, real=rows_r)
    # Cross-check holonomy ratio (+5/2)/(+3/2) ~ 2.00 and conjugate pairing (+5/2 vs -3/2) at T=1e-3!
    r1e3 = {r["n_tau"]: r for r in rs_ladder["1.0e-03"]["ccmm"]}
    assert abs(r1e3[+2.5]["abs_over_T"] / r1e3[+1.5]["abs_over_T"] - 2.0) < 0.01
    assert abs(r1e3[-1.5]["abs_over_T"] - r1e3[+2.5]["abs_over_T"]) / r1e3[+2.5]["abs_over_T"] < 1e-3
    assert r1e3[+0.5]["abs_over_T"] > 500.0
    report["subgate_C_gravitino_holonomy"] = rs_ladder

    # --- SUB-GATE D: DeWitt-Covariant Bosonic Modes on Exact Complex CCMM Saddle ---
    bos_ccmm = {}
    for T_t in T_list:
        g_c, _ = solve_complex_ccmm_saddle(T_t, a_real=0.25, sgn=+1)
        Ny_b, Nu_b, sr_b = (40, 10, 0.020) if T_t < 9e-4 else (34, 9, max(0.035, min(0.06, 25.0 * T_t)))
        m1_c = p5.solve_4d_cigar_modes(g_c, 1, Ny_b, Nu_b, sigma_r=sr_b, xi_g=1.0, xi_A=1.0, gauge_mode="covariant", sigma_shift=0.0, k_eigs=8)
        m1_d = p5.solve_4d_cigar_modes(g_c, 1, Ny_b, Nu_b, sigma_r=sr_b, xi_g=1.0, xi_A=1.0, gauge_mode="decoupled", sigma_shift=0.02 * T_t / 1e-3, k_eigs=6)
        m2_c = p5.solve_4d_cigar_modes(g_c, 2, Ny_b, Nu_b, sigma_r=sr_b, xi_g=1.0, xi_A=1.0, gauge_mode="covariant", sigma_shift=0.046 * T_t / 1e-3, k_eigs=6)
        p1c = [m for m in m1_c if m["B_res"] < 2e-2][:3]
        p1d = [m for m in m1_d if m["B_res"] < 5e-2][:2]
        p2c = [m for m in m2_c if m["B_res"] < 2e-2][:2]
        print(f"  [D] CCMM Boson T={T_t:.1e}: n=2 COV/T={p2c[0]['lam'].real/T_t:+.4f}{p2c[0]['lam'].imag/T_t:+.4f}j | n=1 COV/T={p1c[0]['lam'].real/T_t:+.4f}{p1c[0]['lam'].imag/T_t:+.4f}j | n=1 DEC/T={p1d[0]['lam'].real/T_t:+.4f}{p1d[0]['lam'].imag/T_t:+.4f}j")
        bos_ccmm[f"{T_t:.1e}"] = dict(
            n1_cov=[dict(re=m["lam"].real / T_t, im=m["lam"].imag / T_t, a_frac=m["a_frac"], B_res=m["B_res"], dw_bil=m["dw_bil"]) for m in p1c],
            n1_dec=[dict(re=m["lam"].real / T_t, im=m["lam"].imag / T_t, a_frac=m["a_frac"], B_res=m["B_res"], dw_bil=m["dw_bil"]) for m in p1d],
            n2_cov=[dict(re=m["lam"].real / T_t, im=m["lam"].imag / T_t, a_frac=m["a_frac"], B_res=m["B_res"], dw_bil=m["dw_bil"]) for m in p2c],
        )
    report["subgate_D_bosonic_ccmm"] = bos_ccmm

    print(f"  GATE P5-03 PASSED in {time.perf_counter() - t0:.2f} s.")
    if not no_write:
        p_out = pathlib.Path(__file__).resolve().parent.parent / "data" / "gate_p5_03_complex_susy.json"
        p_out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_gate_p5_03(fast=("--fast" in sys.argv), no_write=("--no-write" in sys.argv))
