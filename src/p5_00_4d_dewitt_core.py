#!/usr/bin/env python3
"""
Paper V Core Module (`p5_core_4d_dewitt.py`):
=============================================
100% standalone, zero-FD, cancellation-free, complex-saddle-capable 14-component
4D Kerr-Newman-AdS4 / Flat-Kerr DeWitt-Metric Two-Parameter R_xi Operator Core.

Key engineering upgrades over Paper II's decoupled harmonic+Lorenz solver:
  1. Exact cancellation-free u = r - r_+ factored Delta_r(r_+ + u), supporting both
     real (r_+, a, q) (AdS4 and flat L=inf) and complex (r_+, a, q) CCMM SUSY saddles.
  2. Exact analytical pointwise 2nd-order composition of:
       O_phys             = O_14 + G_tilde B_dec
       O_dec(xi_g, xi_A)  = O_phys - G_tilde Xi B_dec
       O_cov(xi_g, xi_A)  = O_phys - G_lift  Xi B_cov
     via exact forward-mode ComplexDual derivatives (C_rr, C_ru, C_uu, C_r, C_u, C_0),
     eliminating 100% of discrete D1@D1 boundary errors and M0_5^{-1} bolt amplification.
  3. Exact normalizable AdS4 Maxwell UV envelope O((1 - y^2)^2) = O(1/r^2), enforcing
     delta A_tau(infinity) = 0 and eliminating non-normalizable chemical-potential modes.
  4. Exact 4D DeWitt supermetric G_DW and S_dual bilinear norm <Phi(-k), G_DW Phi(k)>.
"""
from __future__ import annotations

import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

SYM_PAIRS = [
    (0, 0), (1, 1), (2, 2), (3, 3),
    (1, 2), (0, 3), (0, 1),
    (0, 2), (1, 3), (2, 3),
]
PAIR_TO_SYM = {}
for _idx, (_a, _b) in enumerate(SYM_PAIRS):
    PAIR_TO_SYM[(_a, _b)] = _idx
    PAIR_TO_SYM[(_b, _a)] = _idx

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2


class ComplexDual:
    """First-order forward-mode dual number over C (zero-FD exact derivatives)."""
    __slots__ = ("v", "d")

    def __init__(self, v, d=0.0):
        self.v = complex(v)
        self.d = complex(d)

    def __add__(self, o):
        return ComplexDual(self.v + o.v, self.d + o.d) if isinstance(o, ComplexDual) else ComplexDual(self.v + o, self.d)

    def __radd__(self, o):
        return ComplexDual(o + self.v, self.d)

    def __sub__(self, o):
        return ComplexDual(self.v - o.v, self.d - o.d) if isinstance(o, ComplexDual) else ComplexDual(self.v - o, self.d)

    def __rsub__(self, o):
        return ComplexDual(o - self.v, -self.d)

    def __neg__(self):
        return ComplexDual(-self.v, -self.d)

    def __mul__(self, o):
        return ComplexDual(self.v * o.v, self.d * o.v + self.v * o.d) if isinstance(o, ComplexDual) else ComplexDual(self.v * o, self.d * o)

    def __rmul__(self, o):
        return ComplexDual(o * self.v, o * self.d)

    def __truediv__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))
        return ComplexDual(self.v / o, self.d / o)

    def __rtruediv__(self, o):
        return ComplexDual(o / self.v, -o * self.d / (self.v * self.v))

    def sqrt(self):
        sv = np.sqrt(self.v)
        return ComplexDual(sv, self.d / (2.0 * sv))


def cheb_lobatto(N: int, lo: float, hi: float):
    j = np.arange(N)
    z = np.cos(np.pi * j / (N - 1))
    c = np.ones(N); c[0] = 2.0; c[-1] = 2.0
    c = c * ((-1.0) ** j)
    X = z[:, None]
    D = (c[:, None] / c[None, :]) / (X - X.T + np.eye(N))
    D = D - np.diag(np.sum(D, axis=1))
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * z
    idx = np.argsort(x)
    x = x[idx]
    D = D[np.ix_(idx, idx)] * (2.0 / (hi - lo))
    return x, D


def cheb_folded_radial(Ny: int):
    """Folded radial Chebyshev-Lobatto grid on y in (0, 1) with exact parity at y=0 and Dirichlet at y=1."""
    M_full = 2 * Ny + 1
    k = np.arange(M_full + 1)
    x = np.cos(np.pi * k / M_full)
    c = np.ones(M_full + 1); c[0] = c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(x, (M_full + 1, 1)).T
    D1 = np.outer(c, 1.0 / c) / (X - X.T + np.eye(M_full + 1))
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1
    pos = np.arange(Ny, 0, -1)
    neg = M_full - pos
    y = x[pos]
    D1_ev = D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)]
    D2_ev = D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)]
    D1_od = D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)]
    D2_od = D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)]
    return y, D1_ev, D2_ev, D1_od, D2_od


def cheb_folded_polar(Nu: int):
    """Folded polar Chebyshev-Gauss grid on u = cos(theta) in (0, 1)."""
    M = 2 * Nu
    k = np.arange(M)
    u_full = np.cos(np.pi * (2 * k + 1) / (2 * M))
    w = ((-1.0) ** k) * np.sin(np.pi * (2 * k + 1) / (2 * M))
    U = np.tile(u_full, (M, 1)).T
    D1 = (w[None, :] / w[:, None]) / (U - U.T + np.eye(M))
    np.fill_diagonal(D1, 0.0)
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1
    pos = np.arange(Nu - 1, -1, -1)
    neg = M - 1 - pos
    u = u_full[pos]
    D1_ev = D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)]
    D2_ev = D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)]
    D1_od = D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)]
    D2_od = D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)]
    return u, D1_ev, D2_ev, D1_od, D2_od


def build_P_mix_14():
    """Spin-weighted 14x14 real PT-symmetric basis for (h_{ab}[10], a~_c[4]) at m_phi = 0."""
    P = np.zeros((14, 14), dtype=np.complex128)
    P[0, 0] = 1.0; P[1, 0] = -1.0; P[6, 0] = -1.0j
    P[0, 1] = 1.0; P[1, 1] = -1.0; P[6, 1] = +1.0j
    P[0, 2] = 1.0; P[1, 2] = +1.0
    P[2, 3] = 1.0; P[3, 3] = +1.0
    P[2, 4] = 1.0; P[3, 4] = -1.0
    P[9, 5] = 1.0
    P[4, 6] = 1.0; P[7, 6] = -1.0j
    P[4, 7] = 1.0; P[7, 7] = +1.0j
    P[8, 8] = 1.0; P[5, 8] = -1.0j
    P[8, 9] = 1.0; P[5, 9] = +1.0j
    P[11, 10] = 1.0; P[10, 10] = -1.0j
    P[11, 11] = 1.0; P[10, 11] = +1.0j
    P[12, 12] = 1.0
    P[13, 13] = 1.0
    return P


def build_P_mix_5():
    """Spin-weighted 5x5 real PT-symmetric basis for gauge parameters (xi_0..3, lam~)."""
    P = np.zeros((5, 5), dtype=np.complex128)
    P[1, 0] = 1.0; P[0, 0] = -1.0j
    P[1, 1] = 1.0; P[0, 1] = +1.0j
    P[2, 2] = 1.0
    P[3, 3] = 1.0
    P[4, 4] = 1.0
    return P


def build_4d_dewitt_metric_14():
    """Exact 14x14 DeWitt supermetric G_DW in SYM_PAIRS + a~_c ordering."""
    G = np.zeros((14, 14), dtype=np.float64)
    G[:4, :4] = np.eye(4) - 0.5 * np.ones((4, 4))
    for k in range(4, 10):
        G[k, k] = 2.0
    for k in range(10, 14):
        G[k, k] = 1.0
    return G


def build_S_dual_14():
    """Exact tau-reflection / k->-k bilinear pairing sign matrix S_dual on raw14 (SYM_PAIRS + a~_c):
    Under k_tau -> -k_tau (holding F_{01} = i q ... and a_E = i a fixed!):
      Even (+1): h00, h11, h22, h33, h12, h03, h23, a~0, a~3
      Odd  (-1): h01, h02, h13, a~1, a~2
    (Verified: S_dual O(k) S_dual = O(-k) at m_phi = 0!)
    """
    # SYM_PAIRS: 0:(0,0), 1:(1,1), 2:(2,2), 3:(3,3), 4:(1,2), 5:(0,3), 6:(0,1), 7:(0,2), 8:(1,3), 9:(2,3)
    # a~: 10:a0, 11:a1, 12:a2, 13:a3
    return np.diag([
        +1.0, +1.0, +1.0, +1.0,
        +1.0, +1.0, -1.0,
        -1.0, -1.0, +1.0,
        +1.0, -1.0, -1.0, +1.0,
    ])


def q_ext_kn_ads4(rp: float, a: float, L: float | None = 1.0) -> float:
    invL2 = 0.0 if (L is None or np.isinf(L)) else 1.0 / (L * L)
    q2 = rp * rp * (1.0 + 3.0 * rp * rp * invL2) - a * a * (1.0 - rp * rp * invL2)
    return math.sqrt(max(0.0, q2))


def q_for_target_TH(rp: float, a: float, L: float | None, T_target: float) -> float:
    kap = 2.0 * math.pi * T_target
    invL2 = 0.0 if (L is None or np.isinf(L)) else 1.0 / (L * L)
    q2 = (
        rp * rp * (1.0 + 3.0 * rp * rp * invL2)
        - a * a * (1.0 - rp * rp * invL2)
        - 2.0 * rp * (rp * rp + a * a) * kap
    )
    assert q2 >= -1e-14, f"Unreachable T={T_target}: q2={q2}"
    return math.sqrt(max(0.0, q2))


def a_for_q_and_TH(rp: float, q: float, T_target: float, L: float | None = 1.0) -> float:
    invL2 = 0.0 if (L is None or np.isinf(L)) else 1.0 / (L * L)
    kap = 2.0 * math.pi * T_target
    num = rp * rp * (1.0 + 3.0 * rp * rp * invL2) - q * q - 2.0 * (rp ** 3) * kap
    den = (1.0 - rp * rp * invL2) + 2.0 * rp * kap
    assert num >= -1e-14, f"Unreachable (q={q}, T={T_target}): num={num}"
    return math.sqrt(max(0.0, num / den))


class KNAdS4DeWittGeometry:
    """Cancellation-free Euclidean 4D Kerr-Newman-AdS4 / Flat-Kerr geometry supporting
    BOTH real (r_+, a, q) and complex CCMM supersymmetric saddles (r_+, a, q in C)!"""

    def __init__(self, rp, a, q, L_ads: float | None = 1.0):
        self.is_complex = any(isinstance(x, complex) or (isinstance(x, np.complexfloating)) for x in (rp, a, q))
        if self.is_complex:
            self.rp = complex(rp); self.a = complex(a); self.q = complex(q)
        else:
            self.rp = float(rp); self.a = float(a); self.q = float(q)
        self.L_ads = None if (L_ads is None or np.isinf(L_ads)) else float(L_ads)
        self.invL2 = 0.0 if self.L_ads is None else 1.0 / (self.L_ads * self.L_ads)
        self.Lambda = -3.0 * self.invL2

        self.a_sq = self.a * self.a
        self.q_sq = self.q * self.q
        self.ia = 1.0j * self.a
        self.Xi = 1.0 - self.a_sq * self.invL2

        self.M = ((self.rp * self.rp + self.a_sq) * (1.0 + self.rp * self.rp * self.invL2) + self.q_sq) / (2.0 * self.rp)
        # Exact cancellation-free surface gravity kappa:
        self.dDr_rp = (
            self.rp * self.rp * (1.0 + 3.0 * self.rp * self.rp * self.invL2)
            - self.a_sq * (1.0 - self.rp * self.rp * self.invL2)
            - self.q_sq
        ) / self.rp
        self.kappa = self.dDr_rp / (2.0 * (self.rp * self.rp + self.a_sq))
        self.T_H = self.kappa / (2.0 * math.pi)
        self.Omega_H_co = self.a * self.Xi / (self.rp * self.rp + self.a_sq)
        # Physical boundary-frame Omega_H = a*(1 + rp^2/L^2)/(rp^2 + a^2)
        self.Omega_H = self.a * (1.0 + self.rp * self.rp * self.invL2) / (self.rp * self.rp + self.a_sq)
        self.Phi_e = self.q * self.rp / (self.rp * self.rp + self.a_sq)
        self.S_BH = math.pi * (self.rp * self.rp + self.a_sq) / self.Xi
        self.J_adm = self.M * self.a / (self.Xi * self.Xi)
        self.Q_adm = self.q / self.Xi

    def _geom_and_F_dual(self, r_d: ComplexDual, u_d: ComplexDual):
        """Evaluate e, einv, gam, om, F and one exact directional derivative via ComplexDual.
        Uses exact u_rad = r - r_+ factored Delta_r to eliminate near-horizon float64 cancellation!"""
        a_sq = self.a_sq
        ia = self.ia
        invL2 = self.invL2
        Xi = self.Xi
        rp = self.rp
        OmH = self.Omega_H_co

        u_rad = r_d - rp
        # Exact cancellation-free factored Delta_r(rp + u_rad):
        Dr = u_rad * (
            self.dDr_rp
            + (1.0 + (a_sq + 6.0 * rp * rp) * invL2) * u_rad
            + (4.0 * rp * invL2) * u_rad * u_rad
            + invL2 * u_rad * u_rad * u_rad
        )
        Du = (1.0 - u_d * u_d) * (1.0 - a_sq * invL2 * u_d * u_d)
        Sig = r_d * r_d + a_sq * u_d * u_d
        r2pa2 = r_d * r_d + a_sq
        om_u2 = 1.0 - u_d * u_d

        f0 = (Dr / Sig).sqrt()
        f1 = (Sig / Dr).sqrt()
        f2 = (Sig / Du).sqrt()
        f3 = (Du / Sig).sqrt()

        # Co-rotating Carter tetrad with exact horizon-factored C = (ia/(r_+^2+a^2)) u (2 r_+ + u):
        iOm = 1.0j * OmH
        B = (ia / Xi) * om_u2
        A = 1.0 + B * iOm
        D = r2pa2 / Xi
        C = (ia / (rp * rp + a_sq)) * u_rad * (2.0 * rp + u_rad)

        e00 = f0 * A; e03 = f0 * B
        e30 = f3 * C; e33 = f3 * D

        # Exact derivatives of e^a_mu w.r.t. r and u (for spin connection omega):
        dDr_dr = (
            self.dDr_rp
            + 2.0 * (1.0 + (a_sq + 6.0 * rp * rp) * invL2) * u_rad
            + 12.0 * rp * invL2 * u_rad * u_rad
            + 4.0 * invL2 * u_rad * u_rad * u_rad
        )
        dDu_du = -2.0 * u_d * (1.0 + a_sq * invL2 * (1.0 - 2.0 * u_d * u_d))
        dSig_dr = 2.0 * r_d
        dSig_du = 2.0 * a_sq * u_d

        df0_dr = 0.5 * f0 * (dDr_dr / Dr - dSig_dr / Sig)
        df0_du = -0.5 * f0 * (dSig_du / Sig)
        df1_dr = -0.5 * f1 * (dDr_dr / Dr - dSig_dr / Sig)
        df1_du = 0.5 * f1 * (dSig_du / Sig)
        df2_dr = 0.5 * f2 * (dSig_dr / Sig)
        df2_du = 0.5 * f2 * (dSig_du / Sig - dDu_du / Du)
        df3_dr = -0.5 * f3 * (dSig_dr / Sig)
        df3_du = 0.5 * f3 * (dDu_du / Du - dSig_du / Sig)

        dB_du = -2.0 * (ia / Xi) * u_d
        dA_du = dB_du * iOm
        dD_dr = (2.0 / Xi) * r_d
        dC_dr = dD_dr * iOm

        def set_d(mv, md, i, j, val):
            mv[i, j] = val.v; md[i, j] = val.d

        e_v = np.zeros((4, 4), dtype=np.complex128); e_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(e_v, e_d, 0, 0, e00); set_d(e_v, e_d, 0, 3, e03)
        set_d(e_v, e_d, 1, 1, f1);  set_d(e_v, e_d, 2, 2, f2)
        set_d(e_v, e_d, 3, 0, e30); set_d(e_v, e_d, 3, 3, e33)

        der_v = np.zeros((4, 4), dtype=np.complex128); der_d = np.zeros((4, 4), dtype=np.complex128)
        deu_v = np.zeros((4, 4), dtype=np.complex128); deu_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(der_v, der_d, 0, 0, df0_dr * A);              set_d(der_v, der_d, 0, 3, df0_dr * B)
        set_d(der_v, der_d, 1, 1, df1_dr);                  set_d(der_v, der_d, 2, 2, df2_dr)
        set_d(der_v, der_d, 3, 0, df3_dr * C + f3 * dC_dr); set_d(der_v, der_d, 3, 3, df3_dr * D + f3 * dD_dr)

        set_d(deu_v, deu_d, 0, 0, df0_du * A + f0 * dA_du); set_d(deu_v, deu_d, 0, 3, df0_du * B + f0 * dB_du)
        set_d(deu_v, deu_d, 1, 1, df1_du);                  set_d(deu_v, deu_d, 2, 2, df2_du)
        set_d(deu_v, deu_d, 3, 0, df3_du * C);              set_d(deu_v, deu_d, 3, 3, df3_du * D)

        det03 = e00 * e33 - e03 * e30
        ei_v = np.zeros((4, 4), dtype=np.complex128); ei_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(ei_v, ei_d, 0, 0,  e33 / det03); set_d(ei_v, ei_d, 0, 3, -e03 / det03)
        set_d(ei_v, ei_d, 1, 1,  1.0 / f1);    set_d(ei_v, ei_d, 2, 2,  1.0 / f2)
        set_d(ei_v, ei_d, 3, 0, -e30 / det03); set_d(ei_v, ei_d, 3, 3,  e00 / det03)

        de_v = np.zeros((4, 4, 4), dtype=np.complex128); de_d = np.zeros((4, 4, 4), dtype=np.complex128)
        de_v[1] = der_v; de_d[1] = der_d
        de_v[2] = deu_v; de_d[2] = deu_d

        curl_v = de_v - np.transpose(de_v, (2, 1, 0))
        curl_d = de_d - np.transpose(de_d, (2, 1, 0))

        gam_v = -np.einsum("man,mb,nc->bca", curl_v, ei_v, ei_v)
        gam_d = -(
            np.einsum("man,mb,nc->bca", curl_d, ei_v, ei_v)
            + np.einsum("man,mb,nc->bca", curl_v, ei_d, ei_v)
            + np.einsum("man,mb,nc->bca", curl_v, ei_v, ei_d)
        )

        om_v = 0.5 * (np.transpose(gam_v, (0, 2, 1)) + np.transpose(gam_v, (1, 0, 2)) - np.transpose(gam_v, (2, 1, 0)))
        om_d = 0.5 * (np.transpose(gam_d, (0, 2, 1)) + np.transpose(gam_d, (1, 0, 2)) - np.transpose(gam_d, (2, 1, 0)))

        Sig2 = Sig * Sig
        F01 = (1.0j * self.q) * (r_d * r_d - a_sq * u_d * u_d) / Sig2
        F23 = (2.0 * self.a * self.q) * r_d * u_d / Sig2
        F_v = np.zeros((4, 4), dtype=np.complex128); F_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(F_v, F_d, 0, 1, F01); set_d(F_v, F_d, 1, 0, -F01)
        set_d(F_v, F_d, 2, 3, F23); set_d(F_v, F_d, 3, 2, -F23)

        return e_v, ei_v, ei_d, gam_v, om_v, om_d, F_v, F_d

    def full_geom_at_point(self, r, u):
        """Return exact e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du, R, F, dF_dr, dF_du, nabla_F, T_em."""
        e, einv, deinv_dr, gam, om, dom_dr, F, dF_dr = self._geom_and_F_dual(ComplexDual(r, 1.0), ComplexDual(u, 0.0))
        _, _,    deinv_du, _,   _,  dom_du, _, dF_du = self._geom_and_F_dual(ComplexDual(r, 0.0), ComplexDual(u, 1.0))

        ec_om = np.zeros((4, 4, 4, 4), dtype=np.complex128)
        ec_om[1] = einv[1, 1] * dom_dr
        ec_om[2] = einv[2, 2] * dom_du
        R = (
            np.transpose(ec_om, (2, 3, 0, 1))
            - np.transpose(ec_om, (2, 3, 1, 0))
            + np.einsum("cae,deb->abcd", om, om)
            - np.einsum("dae,ceb->abcd", om, om)
            - np.einsum("cde,eab->abcd", gam, om)
        )
        ec_F = np.zeros((4, 4, 4), dtype=np.complex128)
        ec_F[1] = einv[1, 1] * dF_dr
        ec_F[2] = einv[2, 2] * dF_du
        nabla_F = ec_F + np.einsum("cad,db->cab", om, F) + np.einsum("cbd,ad->cab", om, F)
        F2 = np.einsum("cd,cd->", F, F)
        T_em = 2.0 * np.einsum("ac,bc->ab", F, F) - 0.5 * F2 * np.eye(4, dtype=np.complex128)
        return e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du, R, F, dF_dr, dF_du, nabla_F, T_em

    def rxi_14x14_coeffs(self, r, u, n_tau: int, m_phi: int = 0, xi_g: float = 1.0, xi_A: float = 1.0):
        """Return exact analytically-composed 14x14 PDE coefficients (C_rr, C_ru, C_uu, C_r, C_u, C_0)
        for O_14, O_phys, O_dec(xi_g, xi_A), and O_cov(xi_g, xi_A), plus first-order B_dec, B_cov, G_lift!
        ZERO numerical differentiation of background coefficients!"""
        (e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du,
         R, F, dF_dr, dF_du, nabla_F, T_em) = self.full_geom_at_point(r, u)

        ik_tau = 1.0j * n_tau * self.kappa
        ik_phi = 1.0j * m_phi

        s = np.zeros(4, dtype=np.complex128)
        ds_dr = np.zeros(4, dtype=np.complex128)
        ds_du = np.zeros(4, dtype=np.complex128)
        s[0] = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
        s[3] = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
        ds_dr[0] = deinv_dr[0, 0] * ik_tau + deinv_dr[3, 0] * ik_phi
        ds_dr[3] = deinv_dr[0, 3] * ik_tau + deinv_dr[3, 3] * ik_phi
        ds_du[0] = deinv_du[0, 0] * ik_tau + deinv_du[3, 0] * ik_phi
        ds_du[3] = deinv_du[0, 3] * ik_tau + deinv_du[3, 3] * ik_phi

        e1r, e2u = einv[1, 1], einv[2, 2]
        de1r_dr, de1r_du = deinv_dr[1, 1], deinv_du[1, 1]
        de2u_dr, de2u_du = deinv_dr[2, 2], deinv_du[2, 2]

        div_vec = np.einsum("cce->e", om)
        Ric = np.einsum("abad->bd", R)
        F2 = np.einsum("cd,cd->", F, F)

        def build_W2(om_c):
            W = np.zeros((10, 10), dtype=np.complex128)
            for row, (aa, bb) in enumerate(SYM_PAIRS):
                for dd in range(4):
                    if om_c[aa, dd] != 0.0:
                        W[row, PAIR_TO_SYM[(dd, bb)]] += om_c[aa, dd]
                    if om_c[bb, dd] != 0.0:
                        W[row, PAIR_TO_SYM[(aa, dd)]] += om_c[bb, dd]
            return W

        W2 = [build_W2(om[c]) for c in range(4)]
        dW2_1_dr = build_W2(dom_dr[1])
        dW2_2_du = build_W2(dom_du[2])
        W1 = [om[c].copy() for c in range(4)]
        dW1_1_dr = dom_dr[1].copy()
        dW1_2_du = dom_du[2].copy()

        # --- 1. Exact O_14 (matching Paper II to machine precision) ---
        Crr_14 = np.zeros((14, 14), dtype=np.complex128)
        Cuu_14 = np.zeros((14, 14), dtype=np.complex128)
        Cr_14  = np.zeros((14, 14), dtype=np.complex128)
        Cu_14  = np.zeros((14, 14), dtype=np.complex128)
        C0_14  = np.zeros((14, 14), dtype=np.complex128)

        I10 = np.eye(10, dtype=np.complex128)
        Crr_14[:10, :10] = -(e1r * e1r) * I10
        Cuu_14[:10, :10] = -(e2u * e2u) * I10
        Cr_14[:10, :10]  = -((e1r * de1r_dr + div_vec[1] * e1r) * I10 + 2.0 * e1r * W2[1])
        Cu_14[:10, :10]  = -((e2u * de2u_du + div_vec[2] * e2u) * I10 + 2.0 * e2u * W2[2])

        D2_0 = s[0] * I10 + W2[0]
        D2_3 = s[3] * I10 + W2[3]
        C0_hh = -(D2_0 @ D2_0 + D2_3 @ D2_3 + e1r * dW2_1_dr + W2[1] @ W2[1] + e2u * dW2_2_du + W2[2] @ W2[2])
        for c_i in range(4):
            C0_hh -= div_vec[c_i] * (s[c_i] * I10 + W2[c_i])

        for col, (c0, d0) in enumerate(SYM_PAIRS):
            mult = 1.0 if c0 == d0 else 2.0
            H_basis = np.zeros((4, 4), dtype=np.complex128)
            H_basis[c0, d0] = 1.0; H_basis[d0, c0] = 1.0
            trH = H_basis[0, 0] + H_basis[1, 1] + H_basis[2, 2] + H_basis[3, 3]
            TH_tr = np.einsum("cd,cd->", T_em, H_basis)
            M_hh = (
                -2.0 * np.einsum("acbd,cd->ab", R, H_basis)
                + (T_em @ H_basis + H_basis @ T_em)
                + F2 * H_basis
                + 4.0 * np.einsum("ac,bd,cd->ab", F, F, H_basis)
                - np.eye(4, dtype=np.complex128) * (TH_tr + 0.5 * trH * F2)
            )
            for row, (aa, bb) in enumerate(SYM_PAIRS):
                C0_hh[row, col] += M_hh[aa, bb]
        C0_14[:10, :10] = C0_hh

        I4 = np.eye(4, dtype=np.complex128)
        Crr_14[10:, 10:] = -(e1r * e1r) * I4
        Cuu_14[10:, 10:] = -(e2u * e2u) * I4
        Cr_14[10:, 10:]  = -((e1r * de1r_dr + div_vec[1] * e1r) * I4 + 2.0 * e1r * W1[1])
        Cu_14[10:, 10:]  = -((e2u * de2u_du + div_vec[2] * e2u) * I4 + 2.0 * e2u * W1[2])

        D1_0 = s[0] * I4 + W1[0]
        D1_3 = s[3] * I4 + W1[3]
        C0_aa = -(D1_0 @ D1_0 + D1_3 @ D1_3 + e1r * dW1_1_dr + W1[1] @ W1[1] + e2u * dW1_2_du + W1[2] @ W1[2])
        for c_i in range(4):
            C0_aa -= div_vec[c_i] * (s[c_i] * I4 + W1[c_i])
        C0_aa += Ric
        C0_14[10:, 10:] = C0_aa

        # O_ha:
        def build_Oha_from_f(f_ab):
            F_dot_f = np.einsum("cd,cd->", F, f_ab)
            mat = INV_SQRT2 * (-2.0 * (F @ f_ab.T + f_ab @ F.T) + np.eye(4, dtype=np.complex128) * F_dot_f)
            return np.array([mat[aa, bb] for (aa, bb) in SYM_PAIRS], dtype=np.complex128)

        for k in range(4):
            # d_r piece: f_{1,k} = +e1r, f_{k,1} = -e1r
            fr = np.zeros((4, 4), dtype=np.complex128); fr[1, k] += e1r; fr[k, 1] -= e1r
            Cr_14[:10, 10 + k] = build_Oha_from_f(fr)
            fu = np.zeros((4, 4), dtype=np.complex128); fu[2, k] += e2u; fu[k, 2] -= e2u
            Cu_14[:10, 10 + k] = build_Oha_from_f(fu)
            f0 = np.zeros((4, 4), dtype=np.complex128)
            for aa in range(4):
                for bb in range(4):
                    f0[aa, bb] = (s[aa] if bb == k else 0.0) + om[aa, bb, k] - (s[bb] if aa == k else 0.0) - om[bb, aa, k]
            C0_14[:10, 10 + k] = build_Oha_from_f(f0)

        # O_ah: (O_ah H)_b = (1/sqrt(2)) [ 4 (nabla_c hbar_{dc}) F_{db} + 4 H_{dc} (nabla_c F_{db}) - 4 (nabla_c H_{db}) F_{dc} ]
        # Build nabla_c H_{pq} = Hr[c,p,q,k] d_r + Hu[c,p,q,k] d_u + H0[c,p,q,k] (AND its exact r/u derivatives for B_dec/B_cov!)
        Hr = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        Hu = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        H0 = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dHr_dr = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dHr_du = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dHu_dr = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dHu_du = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dH0_dr = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dH0_du = np.zeros((4, 4, 4, 10), dtype=np.complex128)

        for pp in range(4):
            for qq in range(4):
                col = PAIR_TO_SYM[(pp, qq)]
                Hr[1, pp, qq, col] += e1r
                dHr_dr[1, pp, qq, col] += de1r_dr
                dHr_du[1, pp, qq, col] += de1r_du
                Hu[2, pp, qq, col] += e2u
                dHu_dr[2, pp, qq, col] += de2u_dr
                dHu_du[2, pp, qq, col] += de2u_du
                H0[0, pp, qq, col] += s[0]; dH0_dr[0, pp, qq, col] += ds_dr[0]; dH0_du[0, pp, qq, col] += ds_du[0]
                H0[3, pp, qq, col] += s[3]; dH0_dr[3, pp, qq, col] += ds_dr[3]; dH0_du[3, pp, qq, col] += ds_du[3]
                for cc in range(4):
                    for ee in range(4):
                        c_eq = PAIR_TO_SYM[(ee, qq)]
                        c_pe = PAIR_TO_SYM[(pp, ee)]
                        if om[cc, pp, ee] != 0.0:      H0[cc, pp, qq, c_eq] += om[cc, pp, ee]
                        if om[cc, qq, ee] != 0.0:      H0[cc, pp, qq, c_pe] += om[cc, qq, ee]
                        if dom_dr[cc, pp, ee] != 0.0:  dH0_dr[cc, pp, qq, c_eq] += dom_dr[cc, pp, ee]
                        if dom_dr[cc, qq, ee] != 0.0:  dH0_dr[cc, pp, qq, c_pe] += dom_dr[cc, qq, ee]
                        if dom_du[cc, pp, ee] != 0.0:  dH0_du[cc, pp, qq, c_eq] += dom_du[cc, pp, ee]
                        if dom_du[cc, qq, ee] != 0.0:  dH0_du[cc, pp, qq, c_pe] += dom_du[cc, qq, ee]

        def build_Oah_part(dH):
            # dH: (4, 4, 4, 10) for nabla_c H_{pq}
            div_hbar = np.einsum("cdck->dk", dH) - 0.5 * np.einsum("dcck->dk", dH)  # (4, 10)
            term1 = 4.0 * np.einsum("dk,db->bk", div_hbar, F)
            term3 = -4.0 * np.einsum("cdbk,dc->bk", dH, F)
            return INV_SQRT2 * (term1 + term3)

        Cr_14[10:, :10] = build_Oah_part(Hr)
        Cu_14[10:, :10] = build_Oah_part(Hu)
        C0_ah = build_Oah_part(H0)
        for col, (p0, q0) in enumerate(SYM_PAIRS):
            H_b = np.zeros((4, 4), dtype=np.complex128); H_b[p0, q0] = 1.0; H_b[q0, p0] = 1.0
            C0_ah[:, col] += INV_SQRT2 * 4.0 * np.einsum("dc,cdb->b", H_b, nabla_F)
        C0_14[10:, :10] = C0_ah

        # --- 2. Exact first-order B_dec, B_cov (5 x 14) and their EXACT r/u derivatives ---
        Bdec_r = np.zeros((5, 14), dtype=np.complex128)
        Bdec_u = np.zeros((5, 14), dtype=np.complex128)
        Bdec_0 = np.zeros((5, 14), dtype=np.complex128)
        dBdec_r_dr = np.zeros((5, 14), dtype=np.complex128); dBdec_r_du = np.zeros((5, 14), dtype=np.complex128)
        dBdec_u_dr = np.zeros((5, 14), dtype=np.complex128); dBdec_u_du = np.zeros((5, 14), dtype=np.complex128)
        dBdec_0_dr = np.zeros((5, 14), dtype=np.complex128); dBdec_0_du = np.zeros((5, 14), dtype=np.complex128)

        def div_hbar_mat(dH):
            return np.einsum("abak->bk", dH) - 0.5 * np.einsum("baak->bk", dH)

        Bdec_r[:4, :10] = div_hbar_mat(Hr); dBdec_r_dr[:4, :10] = div_hbar_mat(dHr_dr); dBdec_r_du[:4, :10] = div_hbar_mat(dHr_du)
        Bdec_u[:4, :10] = div_hbar_mat(Hu); dBdec_u_dr[:4, :10] = div_hbar_mat(dHu_dr); dBdec_u_du[:4, :10] = div_hbar_mat(dHu_du)
        Bdec_0[:4, :10] = div_hbar_mat(H0); dBdec_0_dr[:4, :10] = div_hbar_mat(dH0_dr); dBdec_0_du[:4, :10] = div_hbar_mat(dH0_du)

        # Row 4: div a~ = e_c(a~_c) + om[c, c, d] a~_d
        Bdec_r[4, 11] = e1r; dBdec_r_dr[4, 11] = de1r_dr; dBdec_r_du[4, 11] = de1r_du
        Bdec_u[4, 12] = e2u; dBdec_u_dr[4, 12] = de2u_dr; dBdec_u_du[4, 12] = de2u_du
        Bdec_0[4, 10] = s[0]; dBdec_0_dr[4, 10] = ds_dr[0]; dBdec_0_du[4, 10] = ds_du[0]
        Bdec_0[4, 13] = s[3]; dBdec_0_dr[4, 13] = ds_dr[3]; dBdec_0_du[4, 13] = ds_du[3]
        Bdec_0[4, 10:] += div_vec
        dBdec_0_dr[4, 10:] += np.einsum("cce->e", dom_dr)
        dBdec_0_du[4, 10:] += np.einsum("cce->e", dom_du)

        # Extra covariant coupling in B_cov: -sqrt(2) F_{bc} a~_c
        Bcov_r, dBcov_r_dr, dBcov_r_du = Bdec_r, dBdec_r_dr, dBdec_r_du
        Bcov_u, dBcov_u_dr, dBcov_u_du = Bdec_u, dBdec_u_dr, dBdec_u_du
        Bcov_0 = Bdec_0.copy(); Bcov_0[:4, 10:] += -SQRT2 * F
        dBcov_0_dr = dBdec_0_dr.copy(); dBcov_0_dr[:4, 10:] += -SQRT2 * dF_dr
        dBcov_0_du = dBdec_0_du.copy(); dBcov_0_du[:4, 10:] += -SQRT2 * dF_du

        # --- 3. Exact first-order G_tilde, G_lift (14 x 5) ---
        Gtil_r = np.zeros((14, 5), dtype=np.complex128)
        Gtil_u = np.zeros((14, 5), dtype=np.complex128)
        Gtil_0 = np.zeros((14, 5), dtype=np.complex128)
        Vr = np.zeros((4, 4, 4), dtype=np.complex128)
        Vu = np.zeros((4, 4, 4), dtype=np.complex128)
        V0 = np.zeros((4, 4, 4), dtype=np.complex128)
        for bb in range(4):
            Vr[1, bb, bb] += e1r; Vu[2, bb, bb] += e2u
            V0[0, bb, bb] += s[0]; V0[3, bb, bb] += s[3]
            for aa in range(4):
                V0[aa, bb, :] += om[aa, bb, :]
        for row, (aa, bb) in enumerate(SYM_PAIRS):
            Gtil_r[row, :4] = Vr[aa, bb] + Vr[bb, aa]
            Gtil_u[row, :4] = Vu[aa, bb] + Vu[bb, aa]
            Gtil_0[row, :4] = V0[aa, bb] + V0[bb, aa]
        Gtil_r[11, 4] = e1r; Gtil_u[12, 4] = e2u
        Gtil_0[10, 4] = s[0]; Gtil_0[13, 4] = s[3]

        Glft_r = Gtil_r.copy(); Glft_u = Gtil_u.copy(); Glft_0 = Gtil_0.copy()
        Glft_0[10:, :4] += 2.0 * SQRT2 * F.T

        # --- 4. Exact analytical 2D operator composition (A_r d_r + A_u d_u + A_0)(B_r d_r + B_u d_u + B_0) ---
        def compose_2d(Ar, Au, A0, Br, dBr_dr, dBr_du, Bu, dBu_dr, dBu_du, B0, dB0_dr, dB0_du):
            c_rr = Ar @ Br
            c_ru = Ar @ Bu + Au @ Br
            c_uu = Au @ Bu
            c_r  = Ar @ dBr_dr + Au @ dBr_du + Ar @ B0 + A0 @ Br
            c_u  = Ar @ dBu_dr + Au @ dBu_du + Au @ B0 + A0 @ Bu
            c_0  = Ar @ dB0_dr + Au @ dB0_du + A0 @ B0
            return c_rr, c_ru, c_uu, c_r, c_u, c_0

        Xi5 = np.diag([xi_g, xi_g, xi_g, xi_g, xi_A])
        p_rr, p_ru, p_uu, p_r, p_u, p_0 = compose_2d(
            Gtil_r, Gtil_u, Gtil_0, Bdec_r, dBdec_r_dr, dBdec_r_du, Bdec_u, dBdec_u_dr, dBdec_u_du, Bdec_0, dBdec_0_dr, dBdec_0_du
        )
        O_phys = (Crr_14 + p_rr, p_ru, Cuu_14 + p_uu, Cr_14 + p_r, Cu_14 + p_u, C0_14 + p_0)

        d_rr, d_ru, d_uu, d_r, d_u, d_0 = compose_2d(
            Gtil_r @ Xi5, Gtil_u @ Xi5, Gtil_0 @ Xi5,
            Bdec_r, dBdec_r_dr, dBdec_r_du, Bdec_u, dBdec_u_dr, dBdec_u_du, Bdec_0, dBdec_0_dr, dBdec_0_du
        )
        O_dec = (O_phys[0] - d_rr, O_phys[1] - d_ru, O_phys[2] - d_uu, O_phys[3] - d_r, O_phys[4] - d_u, O_phys[5] - d_0)

        c_rr, c_ru, c_uu, c_r, c_u, c_0 = compose_2d(
            Glft_r @ Xi5, Glft_u @ Xi5, Glft_0 @ Xi5,
            Bcov_r, dBcov_r_dr, dBcov_r_du, Bcov_u, dBcov_u_dr, dBcov_u_du, Bcov_0, dBcov_0_dr, dBcov_0_du
        )
        O_cov = (O_phys[0] - c_rr, O_phys[1] - c_ru, O_phys[2] - c_uu, O_phys[3] - c_r, O_phys[4] - c_u, O_phys[5] - c_0)

        return dict(
            O_14=(Crr_14, np.zeros((14, 14), dtype=np.complex128), Cuu_14, Cr_14, Cu_14, C0_14),
            O_phys=O_phys, O_dec=O_dec, O_cov=O_cov,
            B_dec=(Bdec_r, Bdec_u, Bdec_0), B_cov=(Bcov_r, Bcov_u, Bcov_0),
            G_tilde=(Gtil_r, Gtil_u, Gtil_0), G_lift=(Glft_r, Glft_u, Glft_0),
        )


def assemble_4d_cigar_analytic(
    geom: KNAdS4DeWittGeometry,
    n_tau: int,
    Ny: int,
    Nu: int,
    sigma_r: float = 0.08,
    xi_g: float = 1.0,
    xi_A: float = 1.0,
    gauge_mode: str = "covariant",
    uv2_ads4: bool = True,
    flat_map: tuple[float, float] | None = None,
):
    """Assemble exact 14-component 2D (y, u) compactified cigar pencil (A, B) using
    ANALYTICAL pointwise operator composition (ZERO discrete D1@D1 or M0_5^{-1} errors!).

    When uv2_ads4=True (and flat_map is None), applies the extra (1 - y^2) UV decay envelope
    on all 14 fields so photon components satisfy normalizable AdS4 BC a~_c = O(1/r^2)
    (forbidding non-normalizable delta A_tau(infinity) != 0) and gravitons satisfy O(1/r^2).
    """
    rp = geom.rp
    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = cheb_folded_radial(Ny)
    u, Du1_ev, Du2_ev, Du1_od, Du2_od = cheb_folded_polar(Nu)

    if flat_map is None:
        s0 = sigma_r * rp
        om_y2 = 1.0 - y * y
        u_rad = s0 * (y * y) / om_y2
        r_grid = rp + u_rad
        dr_dy = 2.0 * s0 * y / (om_y2 ** 2)
        d2r_dy2 = 2.0 * s0 * (1.0 + 3.0 * y * y) / (om_y2 ** 3)
        use_uv2 = uv2_ads4
    else:
        L0, gamma = flat_map
        eg = np.exp(gamma * y * y)
        u_rad = L0 * (eg - 1.0)
        r_grid = rp + u_rad
        dr_dy = 2.0 * L0 * gamma * y * eg
        d2r_dy2 = 2.0 * L0 * gamma * (1.0 + 2.0 * gamma * y * y) * eg
        use_uv2 = False

    dy_dr = 1.0 / dr_dy
    d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    P14 = build_P_mix_14()
    P14_inv = np.linalg.inv(P14)
    P5 = build_P_mix_5()
    P5_inv = np.linalg.inv(P5)

    def rad_ops_for_m(m_val: int):
        D1y, D2y = (Dy1_od, Dy2_od) if (m_val % 2 == 1) else (Dy1_ev, Dy2_ev)
        if not use_uv2:
            if m_val >= 2:
                f = y * y; df = 2.0 * y; d2f = 2.0 * np.ones(Ny)
            else:
                f = np.ones(Ny); df = np.zeros(Ny); d2f = np.zeros(Ny)
        else:
            if m_val >= 2:
                f = y * y - y ** 4; df = 2.0 * y - 4.0 * y ** 3; d2f = 2.0 - 12.0 * y * y
            else:
                f = 1.0 - y * y; df = -2.0 * y; d2f = -2.0 * np.ones(Ny)
        M0 = np.diag(f)
        fy1 = f[:, None] * D1y + np.diag(df)
        fy2 = f[:, None] * D2y + 2.0 * df[:, None] * D1y + np.diag(d2f)
        return M0, dy_dr[:, None] * fy1, (dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1

    def pol_ops_f(g, dg, d2g, D1u, D2u):
        return np.diag(g), g[:, None] * D1u + np.diag(dg), g[:, None] * D2u + 2.0 * dg[:, None] * D1u + np.diag(d2g)

    ou, zu = np.ones(Nu), np.zeros(Nu)
    su = np.sqrt(1.0 - u * u)
    pe1  = pol_ops_f(ou, zu, zu, Du1_ev, Du2_ev)
    pes2 = pol_ops_f(1.0 - u * u, -2.0 * u, -2.0 * ou, Du1_ev, Du2_ev)
    pos2 = pol_ops_f(1.0 - u * u, -2.0 * u, -2.0 * ou, Du1_od, Du2_od)
    pos1 = pol_ops_f(su, -u / su, -1.0 / (su ** 3), Du1_od, Du2_od)
    pes1 = pol_ops_f(su, -u / su, -1.0 / (su ** 3), Du1_ev, Du2_ev)

    bolt_m14 = [
        abs(n_tau - 2), n_tau + 2, n_tau, n_tau, n_tau, n_tau,
        n_tau + 1, abs(n_tau - 1), n_tau + 1, abs(n_tau - 1),
        n_tau + 1, abs(n_tau - 1), n_tau, n_tau,
    ]
    r_ops14 = [rad_ops_for_m(m) for m in bolt_m14]
    p_ops14 = [pe1, pe1, pe1, pe1, pes2, pos2, pos1, pos1, pes1, pes1, pe1, pe1, pos1, pes1]

    Ng = Ny * Nu
    M0_14, Mr_14, Mu_14, Mrr_14, Mru_14, Muu_14 = [], [], [], [], [], []
    for c in range(14):
        fr = sparse.csc_matrix(r_ops14[c][0]); d1r = sparse.csc_matrix(r_ops14[c][1]); d2r = sparse.csc_matrix(r_ops14[c][2])
        gp = sparse.csc_matrix(p_ops14[c][0]); d1u = sparse.csc_matrix(p_ops14[c][1]); d2u = sparse.csc_matrix(p_ops14[c][2])
        M0_14.append(sparse.kron(fr, gp, format="csc"))
        Mr_14.append(sparse.kron(d1r, gp, format="csc"))
        Mu_14.append(sparse.kron(fr, d1u, format="csc"))
        Mrr_14.append(sparse.kron(d2r, gp, format="csc"))
        Mru_14.append(sparse.kron(d1r, d1u, format="csc"))
        Muu_14.append(sparse.kron(fr, d2u, format="csc"))

    op_key = "O_cov" if gauge_mode == "covariant" else "O_dec"
    b_key = "B_cov" if gauge_mode == "covariant" else "B_dec"
    dtype_op = np.complex128 if geom.is_complex else np.float64

    K_rr = np.zeros((Ng, 14, 14), dtype=dtype_op)
    K_ru = np.zeros((Ng, 14, 14), dtype=dtype_op)
    K_uu = np.zeros((Ng, 14, 14), dtype=dtype_op)
    K_r  = np.zeros((Ng, 14, 14), dtype=dtype_op)
    K_u  = np.zeros((Ng, 14, 14), dtype=dtype_op)
    K_0  = np.zeros((Ng, 14, 14), dtype=dtype_op)
    B_r  = np.zeros((Ng, 5, 14), dtype=dtype_op)
    B_u  = np.zeros((Ng, 5, 14), dtype=dtype_op)
    B_0  = np.zeros((Ng, 5, 14), dtype=dtype_op)

    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            uv = float(u[iu])
            p = iy * Nu + iu
            pc = geom.rxi_14x14_coeffs(rv, uv, n_tau=n_tau, m_phi=0, xi_g=xi_g, xi_A=xi_A)
            crr, cru, cuu, cr, cu, c0 = pc[op_key]
            br, bu, b0 = pc[b_key]
            if geom.is_complex:
                K_rr[p] = P14_inv @ crr @ P14
                K_ru[p] = P14_inv @ cru @ P14
                K_uu[p] = P14_inv @ cuu @ P14
                K_r[p]  = P14_inv @ cr  @ P14
                K_u[p]  = P14_inv @ cu  @ P14
                K_0[p]  = P14_inv @ c0  @ P14
                B_r[p]  = P5_inv @ br @ P14
                B_u[p]  = P5_inv @ bu @ P14
                B_0[p]  = P5_inv @ b0 @ P14
            else:
                K_rr[p] = (P14_inv @ crr @ P14).real
                K_ru[p] = (P14_inv @ cru @ P14).real
                K_uu[p] = (P14_inv @ cuu @ P14).real
                K_r[p]  = (P14_inv @ cr  @ P14).real
                K_u[p]  = (P14_inv @ cu  @ P14).real
                K_0[p]  = (P14_inv @ c0  @ P14).real
                B_r[p]  = (P5_inv @ br @ P14).real
                B_u[p]  = (P5_inv @ bu @ P14).real
                B_0[p]  = (P5_inv @ b0 @ P14).real

    def dg(v):
        return sparse.diags(v, 0, format="csc")

    A_blks = [[None for _ in range(14)] for _ in range(14)]
    for a in range(14):
        for b in range(14):
            blk = sparse.csc_matrix((Ng, Ng), dtype=dtype_op)
            if np.any(K_rr[:, a, b] != 0): blk = blk + dg(K_rr[:, a, b]) @ Mrr_14[b]
            if np.any(K_ru[:, a, b] != 0): blk = blk + dg(K_ru[:, a, b]) @ Mru_14[b]
            if np.any(K_uu[:, a, b] != 0): blk = blk + dg(K_uu[:, a, b]) @ Muu_14[b]
            if np.any(K_r[:, a, b] != 0):  blk = blk + dg(K_r[:, a, b])  @ Mr_14[b]
            if np.any(K_u[:, a, b] != 0):  blk = blk + dg(K_u[:, a, b])  @ Mu_14[b]
            if np.any(K_0[:, a, b] != 0):  blk = blk + dg(K_0[:, a, b])  @ M0_14[b]
            A_blks[a][b] = blk
    A_mat = sparse.bmat(A_blks, format="csc")
    B_mat = sparse.block_diag(M0_14, format="csc")

    Bchk_blks = [[None for _ in range(14)] for _ in range(5)]
    for a in range(5):
        for b in range(14):
            blk = sparse.csc_matrix((Ng, Ng), dtype=dtype_op)
            if np.any(B_r[:, a, b] != 0): blk = blk + dg(B_r[:, a, b]) @ Mr_14[b]
            if np.any(B_u[:, a, b] != 0): blk = blk + dg(B_u[:, a, b]) @ Mu_14[b]
            if np.any(B_0[:, a, b] != 0): blk = blk + dg(B_0[:, a, b]) @ M0_14[b]
            Bchk_blks[a][b] = blk
    B_chk = sparse.bmat(Bchk_blks, format="csc")

    return A_mat, B_mat, B_chk, dict(
        y=y, u=u, r_grid=r_grid, dr_dy=dr_dy, P14=P14, P5=P5, Ny=Ny, Nu=Nu, geom=geom,
    )


def solve_4d_cigar_modes(
    geom: KNAdS4DeWittGeometry,
    n_tau: int,
    Ny: int,
    Nu: int,
    sigma_r: float = 0.08,
    xi_g: float = 1.0,
    xi_A: float = 1.0,
    gauge_mode: str = "covariant",
    sigma_shift: complex = 0.0,
    k_eigs: int = 8,
    uv2_ads4: bool = True,
    flat_map: tuple[float, float] | None = None,
    return_vecs: bool = False,
):
    A, B, B_chk, meta = assemble_4d_cigar_analytic(
        geom, n_tau, Ny, Nu, sigma_r=sigma_r, xi_g=xi_g, xi_A=xi_A,
        gauge_mode=gauge_mode, uv2_ads4=uv2_ads4, flat_map=flat_map,
    )
    vals, vecs = eigs(A, k=k_eigs, M=B, sigma=sigma_shift, which="LM", tol=1e-12, maxiter=1500)
    order = np.argsort(np.abs(vals - sigma_shift))
    vals, vecs = vals[order], vecs[:, order]

    Ng = Ny * Nu
    P14 = meta["P14"]; P5 = meta["P5"]
    dy_w = np.gradient(meta["y"]); du_w = np.gradient(meta["u"])
    w_yu = np.zeros(Ng, dtype=np.float64)
    for iy in range(Ny):
        rv = meta["r_grid"][iy]
        for iu in range(Nu):
            w_yu[iy * Nu + iu] = abs(dy_w[iy] * du_w[iu] * meta["dr_dy"][iy]) * abs((rv * rv + geom.a_sq * meta["u"][iu] ** 2) / geom.Xi)
    sym_mult = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=float)
    G_DW_14 = build_4d_dewitt_metric_14()
    G_bil = build_S_dual_14() @ G_DW_14
    m5_mult = np.array([2.0, 2.0, 2.0, 2.0, 1.0])

    out = []
    for j in range(len(vals)):
        v = vecs[:, j]
        phys_p14 = (B @ v).reshape(14, Ng)
        Psi = P14 @ phys_p14
        H_n2 = float(np.sum(w_yu * np.einsum("k,kp->p", sym_mult, np.abs(Psi[:10]) ** 2)))
        A_n2 = float(np.sum(w_yu * np.sum(np.abs(Psi[10:]) ** 2, axis=0)))
        tr_n2 = float(np.sum(w_yu * np.abs(Psi[0] + Psi[1] + Psi[2] + Psi[3]) ** 2))
        dw_bil = complex(np.sum(w_yu * np.einsum("ap,ab,bp->p", Psi, G_bil, Psi))) / max(H_n2 + A_n2, 1e-30)

        bv_p5 = (B_chk @ v).reshape(5, Ng)
        bv_raw = P5 @ bv_p5
        b_n2 = float(np.sum(w_yu * np.einsum("k,kp->p", m5_mult, np.abs(bv_raw) ** 2)))
        b_res = math.sqrt(b_n2 / max(H_n2 + A_n2, 1e-30))
        rec = dict(
            lam=complex(vals[j]),
            a_frac=A_n2 / max(H_n2 + A_n2, 1e-30),
            tr_frac=math.sqrt(tr_n2 / max(4.0 * H_n2, 1e-30)),
            B_res=b_res,
            dw_bil=dw_bil.real,
        )
        if return_vecs:
            rec["v_p14"] = v
            rec["Psi_raw"] = Psi
        out.append(rec)
    return (out, (A, B, B_chk, meta)) if return_vecs else out


def run_gate_p5_00(no_write: bool = False):
    """Gate P5-00: Pointwise Einstein-Maxwell-Bianchi (real, flat Kerr, complex CCMM) +
    all 7 analytically-composed 2D DeWitt R_xi algebraic oracles (1A-1E)."""
    import json
    import pathlib
    import time

    t0 = time.perf_counter()
    print("================================================================================")
    print(" GATE P5-00: 4D DEWITT-METRIC TWO-PARAMETER R_xi CORE & 7 ALGEBRAIC ORACLES")
    print("================================================================================")

    geom_checks = []
    test_geoms = [
        ("Flat_Kerr_chi0.985", KNAdS4DeWittGeometry(1.0 + math.sqrt(1.0 - 0.985**2), 0.985, 0.0, L_ads=None), 1.85, 0.38),
        ("KN_AdS4_generic",    KNAdS4DeWittGeometry(0.50, 0.35, 0.42, L_ads=1.0), 0.73, 0.38),
        ("KN_AdS4_near_hor",   KNAdS4DeWittGeometry(0.50, 0.25, q_for_target_TH(0.50, 0.25, 1.0, 1e-4), L_ads=1.0), 0.50 + 1e-9, 0.41),
        ("KN_AdS4_CCMM_cpx",   KNAdS4DeWittGeometry(0.5007672081 + 0.0009602141j, 0.25 + 0j, 0.6249973226 + 0.0019671423j, L_ads=1.0), 0.85, 0.38),
    ]
    for name, g, rv, uv in test_geoms:
        _, _, _, _, _, _, _, _, R, _, _, _, nabla_F, T_em = g.full_geom_at_point(rv, uv)
        Ric = np.einsum("abad->bd", R)
        ein_err = float(np.max(np.abs(Ric - g.Lambda * np.eye(4) - T_em)))
        max_err = float(np.max(np.abs(np.einsum("ccb->b", nabla_F))))
        bia_err = float(max(abs(nabla_F[a, b, c] + nabla_F[b, c, a] + nabla_F[c, a, b])
                            for a in range(4) for b in range(4) for c in range(4)))
        print(f"  [{name:18s}] Einstein={ein_err:.2e}  Maxwell={max_err:.2e}  Bianchi={bia_err:.2e}")
        assert ein_err < 1e-9 and max_err < 1e-11 and bia_err < 1e-12
        geom_checks.append(dict(name=name, einstein_err=ein_err, maxwell_err=max_err, bianchi_err=bia_err))

    geom = KNAdS4DeWittGeometry(0.50, 0.35, 0.42, L_ads=1.0)
    Nr, Nu = 28, 28
    r_g, Dr = cheb_lobatto(Nr, 0.70, 1.30)
    u_g, Du = cheb_lobatto(Nu, 0.15, 0.80)
    M = Nr * Nu
    Dr2 = sparse.kron(sparse.csc_matrix(Dr), sparse.eye(Nu, format="csc"), format="csc")
    Du2 = sparse.kron(sparse.eye(Nr, format="csc"), sparse.csc_matrix(Du), format="csc")
    Drr2, Dru2, Duu2 = Dr2 @ Dr2, Dr2 @ Du2, Du2 @ Du2

    def build_patch(nt, mp, xg, xa):
        Op_c = [np.zeros((M, 14, 14), dtype=np.complex128) for _ in range(6)]
        Oc_c = [np.zeros((M, 14, 14), dtype=np.complex128) for _ in range(6)]
        Bc_c = [np.zeros((M, 5, 14), dtype=np.complex128) for _ in range(3)]
        Gl_c = [np.zeros((M, 14, 5), dtype=np.complex128) for _ in range(3)]
        sqg = np.zeros(M, dtype=np.complex128)
        for ir in range(Nr):
            rv = float(r_g[ir])
            for iu in range(Nu):
                uv = float(u_g[iu]); p = ir * Nu + iu
                sqg[p] = (rv * rv + geom.a_sq * uv * uv) / geom.Xi
                pc = geom.rxi_14x14_coeffs(rv, uv, n_tau=nt, m_phi=mp, xi_g=xg, xi_A=xa)
                for k in range(6): Op_c[k][p] = pc["O_phys"][k]; Oc_c[k][p] = pc["O_cov"][k]
                for k in range(3): Bc_c[k][p] = pc["B_cov"][k];  Gl_c[k][p] = pc["G_lift"][k]
        def dg(v): return sparse.diags(v, 0, format="csc")
        def mk2(C_list):
            blks = [[None] * 14 for _ in range(14)]
            ops = [Drr2, Dru2, Duu2, Dr2, Du2, None]
            for a in range(14):
                for b in range(14):
                    blk = sparse.csc_matrix((M, M), dtype=np.complex128)
                    for k, op in enumerate(ops):
                        if np.any(C_list[k][:, a, b] != 0):
                            blk = blk + (dg(C_list[k][:, a, b]) @ op if op is not None else dg(C_list[k][:, a, b]))
                    blks[a][b] = blk
            return sparse.bmat(blks, format="csc")
        def mk1(C_list, nr_c, nc_c):
            blks = [[None] * nc_c for _ in range(nr_c)]
            for a in range(nr_c):
                for b in range(nc_c):
                    blk = sparse.csc_matrix((M, M), dtype=np.complex128)
                    if np.any(C_list[0][:, a, b] != 0): blk = blk + dg(C_list[0][:, a, b]) @ Dr2
                    if np.any(C_list[1][:, a, b] != 0): blk = blk + dg(C_list[1][:, a, b]) @ Du2
                    if np.any(C_list[2][:, a, b] != 0): blk = blk + dg(C_list[2][:, a, b])
                    blks[a][b] = blk
            return sparse.bmat(blks, format="csc")
        return mk2(Op_c), mk2(Oc_c), mk1(Bc_c, 5, 14), mk1(Gl_c, 14, 5), sqg

    Op_p, Oc_p, Bc_p, Gl_p, sqg = build_patch(2, 1, 0.4, 2.5)
    Op_m, Oc_m, _,    Gl_m, _   = build_patch(-2, -1, 0.4, 2.5)
    G_DW = sparse.kron(sparse.csc_matrix(build_4d_dewitt_metric_14()), sparse.eye(M, format="csc"), format="csc")
    Xi5 = sparse.diags(np.concatenate([np.full(4 * M, 0.4), np.full(M, 2.5)]), format="csc")
    Lp_p, Lc_p = G_DW @ Op_p, G_DW @ Oc_p
    Lp_m, Lc_m = G_DW @ Op_m, G_DW @ Oc_m
    Kc_p = -Bc_p @ Gl_p

    def cc_w(N, lo, hi):
        th = np.pi * np.arange(N) / (N - 1)
        w = np.array([(1.0 - sum((1.0 if 2 * j == N - 1 else 2.0) * np.cos(2 * j * th[k]) / (4 * j * j - 1)
                                 for j in range(1, (N - 1) // 2 + 1))) * (2.0 / (N - 1)) for k in range(N)])
        w[0] *= 0.5; w[-1] *= 0.5
        return w * 0.5 * (hi - lo)
    W = np.outer(cc_w(Nr, r_g[0], r_g[-1]), cc_w(Nu, u_g[0], u_g[-1])).reshape(-1) * sqg
    xr = (r_g - r_g[0]) / (r_g[-1] - r_g[0]); xu = (u_g - u_g[0]) / (u_g[-1] - u_g[0])
    B2 = np.outer((4 * xr * (1 - xr)) ** 4, (4 * xu * (1 - xu)) ** 4).reshape(-1)
    rng = np.random.default_rng(123)
    def rf(nc):
        out = np.zeros(nc * M, dtype=np.complex128)
        for c in range(nc):
            poly = ((rng.normal() + 1j * rng.normal())
                    + (rng.normal() + 1j * rng.normal()) * np.outer(xr, np.ones(Nu)).reshape(-1)
                    + (rng.normal() + 1j * rng.normal()) * np.outer(np.ones(Nr), xu).reshape(-1))
            out[c * M : (c + 1) * M] = B2 * poly
        return out
    chi, p1, p2 = rf(5), rf(14), rf(14)
    im = np.zeros(M, dtype=bool)
    for ir in range(3, Nr - 3):
        for iu in range(3, Nu - 3): im[ir * Nu + iu] = True
    m14, m5 = np.tile(im, 14), np.tile(im, 5)
    W14, W5 = np.tile(W, 14), np.tile(W, 5)
    M5 = np.concatenate([np.full(4 * M, 2.0), np.full(M, 1.0)])

    e1a = float(np.linalg.norm((Lp_p @ (Gl_p @ chi))[m14]) / np.linalg.norm((Lc_p @ (Gl_p @ chi))[m14]))
    ip1, ip2 = np.sum(W14 * p1 * (Lp_p @ p2)), np.sum(W14 * p2 * (Lp_m @ p1))
    e1bp = float(abs(ip1 - ip2) / max(abs(ip1), abs(ip2)))
    ic1, ic2 = np.sum(W14 * p1 * (Lc_p @ p2)), np.sum(W14 * p2 * (Lc_m @ p1))
    e1bc = float(abs(ic1 - ic2) / max(abs(ic1), abs(ic2)))
    rhs1c = G_DW @ (Gl_p @ (Xi5 @ (Kc_p @ chi)))
    e1c = float(np.linalg.norm((Lc_p @ (Gl_p @ chi) - rhs1c)[m14]) / np.linalg.norm(rhs1c[m14]))
    rhs1d = Kc_p @ (Xi5 @ (Bc_p @ p1))
    e1d = float(np.linalg.norm((Bc_p @ (Oc_p @ p1) - rhs1d)[m5]) / np.linalg.norm(rhs1d[m5]))
    e1d0 = float(np.linalg.norm((Bc_p @ (Op_p @ p1))[m5]) / np.linalg.norm(rhs1d[m5]))
    al = np.sum(W5 * M5 * chi * (Bc_p @ p1)); ar = -np.sum(W14 * (Gl_m @ chi) * (G_DW @ p1))
    e1e = float(abs(al - ar) / max(abs(al), abs(ar)))
    print(f"  2D Oracles (28x28, n_tau=2, m_phi=1, xi_g=0.4, xi_A=2.5):")
    print(f"    1A={e1a:.3e}  1B(p/c)={e1bp:.3e}/{e1bc:.3e}  1C={e1c:.3e}  1D={e1d:.3e}  1D0={e1d0:.3e}  1E={e1e:.3e}")
    assert max(e1a, e1bp, e1bc, e1c, e1d, e1d0, e1e) < 1e-10
    print(f"  GATE P5-00 PASSED in {time.perf_counter() - t0:.2f} s.")

    out = dict(
        gate="P5-00",
        pointwise_geometries=geom_checks,
        oracles_2d=dict(
            grid=[Nr, Nu], n_tau=2, m_phi=1, xi_g=0.4, xi_A=2.5,
            err_1A=e1a, err_1B_phys=e1bp, err_1B_cov=e1bc,
            err_1C=e1c, err_1D=e1d, err_1D0=e1d0, err_1E=e1e,
        ),
    )
    if not no_write:
        p_out = pathlib.Path(__file__).resolve().parent.parent / "data" / "gate_p5_00_oracles.json"
        p_out.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import sys
    run_gate_p5_00(no_write=("--no-write" in sys.argv))
