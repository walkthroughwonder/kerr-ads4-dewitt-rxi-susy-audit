#!/usr/bin/env python3
"""
Paper V — Gate P5-02 (`p5_02_pt_ep_cross_dim_audit.py`):
========================================================
Cross-Dimensional DeWitt-Metric Two-Parameter R_xi Audit of 4D PT-EPs,
Falsification of Paper II's Decoupled 1/4-BPS Termination, and Spin-a Tracking
Across Both the 1/4-BPS Susceptibility Pole and the Bilinear-Norm Null Surface.

Parts:
  1. Vacuum Flat 4D Kerr (L=inf, M=1): 5-value xi_g in [0.4, 2.5], exact
     sqrt(chi_EP - chi) monodromy fit, & diverging biorthogonal Petermann K.
  2. Vacuum 4D Kerr-AdS4 (q=0, r_+/L=0.50, n_tau=1): 5-value xi_g in [0.4, 2.5].
  3. Charged 4D KN-AdS4 (r_+/L=0.50, n_tau=1): Full covariant vs. decoupled
     phase curve T_EP^cov(q) vs. T_EP^dec(q) across q in [0, 0.646] plus
     deep sub-BPS extremal complex phase (q in [0.650, 0.6614]), 5-corner
     (xi_g, xi_A) invariance, monodromy & Petermann right at q = q_BPS = 0.625.
  4. Continuous spin-a tracking (a in [0, 0.32]) revealing the two distinct
     poles: (i) the physical Mode-2 susceptibility pole at a = 0.25 (1/4-BPS)
     and (ii) the covariant bilinear-norm null surface of Mode 1 at a_null ~ 0.272;
     plus 5-corner invariance at a = 0.16 and 2-grid convergence at 1/4-BPS.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy.sparse.linalg import eigs

import p5_00_4d_dewitt_core as p5


def petermann_factor_at_pair(A, B, lam_target: complex):
    """Exact scale-invariant biorthogonal Petermann factor K = ||B^{1/2} v_L|| ||B^{1/2} v_R|| / |v_L^T B v_R|."""
    vr_vals, vr_vecs = eigs(A, k=4, M=B, sigma=lam_target, which="LM", tol=1e-12, maxiter=1500)
    vl_vals, vl_vecs = eigs(A.T, k=4, M=B.T, sigma=lam_target, which="LM", tol=1e-12, maxiter=1500)
    ir = int(np.argmin(np.abs(vr_vals - lam_target)))
    il = int(np.argmin(np.abs(vl_vals - vr_vals[ir])))
    sqb = np.sqrt(np.abs(B.diagonal()))
    ur = sqb * vr_vecs[:, ir]
    ul = sqb * vl_vecs[:, il]
    return float(np.linalg.norm(ul) * np.linalg.norm(ur) / max(abs(np.dot(ul, ur)), 1e-30)), complex(vr_vals[ir])


def find_ep_pair_for_q(q_v: float, T_t: float, gmode: str, Ny: int = 24, Nu: int = 9,
                       sr: float = 0.12, xi_g: float = 1.0, xi_A: float = 1.0, sig_s: complex = -2.2):
    """Return the two colliding negative-real-part modes at (q_v, T_t)."""
    a_v = p5.a_for_q_and_TH(0.50, q_v, T_t, L=1.0)
    geom = p5.KNAdS4DeWittGeometry(0.50, a_v, q_v, L_ads=1.0)
    ms, mats = p5.solve_4d_cigar_modes(
        geom, 1, Ny, Nu, sigma_r=sr, xi_g=xi_g, xi_A=xi_A,
        gauge_mode=gmode, sigma_shift=sig_s, k_eigs=8, return_vecs=True,
    )
    b_cut = 0.05 if gmode == "covariant" else 1.5
    cands = [m for m in ms if m["lam"].real < -0.4 and m["B_res"] < b_cut]
    cpx = [m for m in cands if abs(m["lam"].imag) > 1e-4]
    if len(cpx) >= 2:
        cpx.sort(key=lambda m: abs(m["lam"].real - sig_s.real))
        pair = cpx[:2]
    else:
        cands.sort(key=lambda m: abs(m["lam"].real - sig_s.real))
        pair = cands[:2]
    return pair, mats, a_v


def bisect_T_EP(q_v: float, T_lo: float, T_hi: float, gmode: str, sig_s: float,
                Ny: int = 24, Nu: int = 9, sr: float = 0.12, n_iter: int = 11):
    """Bisect exact PT-EP temperature T_EP(q) between T_lo (real) and T_hi (complex)
    with mandatory endpoint bracket validation (v1.1 erratum fix)."""
    lo, hi = T_lo, T_hi
    # Explicit endpoint bracket verification: lo MUST be real split pair, hi MUST be complex pair
    pair_lo, _, _ = find_ep_pair_for_q(q_v, lo, gmode, Ny=Ny, Nu=Nu, sr=sr, sig_s=sig_s)
    is_cpx_lo = (len(pair_lo) >= 2 and abs(pair_lo[0]["lam"].imag) > 1e-3)
    assert len(pair_lo) >= 2 and not is_cpx_lo, (
        f"bisect_T_EP lower bracket FAILED ({gmode}, q={q_v}, T_lo={lo}): pair={[m['lam'] for m in pair_lo]}"
    )
    pair_hi, _, _ = find_ep_pair_for_q(q_v, hi, gmode, Ny=Ny, Nu=Nu, sr=sr, sig_s=sig_s)
    is_cpx_hi = (len(pair_hi) >= 2 and abs(pair_hi[0]["lam"].imag) > 1e-3)
    assert is_cpx_hi, (
        f"bisect_T_EP upper bracket FAILED ({gmode}, q={q_v}, T_hi={hi}): pair={[m['lam'] for m in pair_hi]}"
    )

    last_hi_pair = pair_hi
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pair, _, _ = find_ep_pair_for_q(q_v, mid, gmode, Ny=Ny, Nu=Nu, sr=sr, sig_s=sig_s)
        is_cpx = (len(pair) >= 2 and abs(pair[0]["lam"].imag) > 1e-3)
        if is_cpx:
            hi = mid
            last_hi_pair = pair
            sig_s = pair[0]["lam"].real
        else:
            lo = mid
            if len(pair) >= 2:
                sig_s = 0.5 * (pair[0]["lam"].real + pair[1]["lam"].real)
    return 0.5 * (lo + hi), hi - lo, sig_s, last_hi_pair


def run_gate_p5_02(fast: bool = False, no_write: bool = False):
    t0 = time.perf_counter()
    report = {"gate": "P5-02"}
    print("================================================================================")
    print(" GATE P5-02: CROSS-DIMENSIONAL 4D DEWITT R_xi PT-EP & SPIN-a NULL-SURFACE AUDIT")
    print("================================================================================")

    # ------------------------------------------------------------------
    # PART 1: Vacuum Flat 4D Kerr (L=inf, M=1)
    # ------------------------------------------------------------------
    flat_rxi = {}
    flat_tags = [(0.9850, "post_EP")] if fast else [(0.9870, "pre_EP"), (0.9850, "post_EP")]
    for chi, tag in flat_tags:
        rp_f = 1.0 + math.sqrt(1.0 - chi * chi)
        g_f = p5.KNAdS4DeWittGeometry(rp_f, chi, 0.0, L_ads=None)
        rows = []
        for xg in (0.4, 0.7, 1.0, 1.6, 2.5):
            ms = p5.solve_4d_cigar_modes(
                g_f, 1, 24, 10, xi_g=xg, xi_A=1.0, gauge_mode="covariant",
                sigma_shift=-0.133, k_eigs=6, flat_map=(0.4, 4.5),
            )
            neg = [m for m in ms if m["lam"].real < -0.05 and m["a_frac"] < 0.01][:2]
            if tag == "post_EP":
                # Canonicalize complex conjugate ordering using +abs(imag)
                z_rep = complex(neg[0]["lam"].real, abs(neg[0]["lam"].imag))
                l_pair = [[z_rep.real, +z_rep.imag], [z_rep.real, -z_rep.imag]]
            else:
                neg.sort(key=lambda m: -m["lam"].real)
                l_pair = [[m["lam"].real, m["lam"].imag] for m in neg]
            rows.append(dict(xi_g=xg, lams=l_pair, B_max=max(m["B_res"] for m in neg), tr_max=max(m["tr_frac"] for m in neg)))
        l0s = [complex(r["lams"][0][0], abs(r["lams"][0][1])) for r in rows]
        spread = max(abs(z - l0s[2]) for z in l0s) / abs(l0s[2])
        print(f"  Flat Kerr {tag:7s} chi={chi:.4f}: lam={l0s[2].real:+.8f}{l0s[2].imag:+.8f}j | 5-xi_g spread={spread:.3e} | B={rows[2]['B_max']:.1e}")
        assert spread < 1e-6, f"Flat Kerr spread {spread}"
        flat_rxi[tag] = dict(chi=chi, spread_rel=spread, rows=rows)

    flat_chis = (0.98540, 0.98585, 0.98604) if fast else (0.98500, 0.98540, 0.98570, 0.98590, 0.98604)
    flat_mono = []
    for chi in flat_chis:
        rp_f = 1.0 + math.sqrt(1.0 - chi * chi)
        g_f = p5.KNAdS4DeWittGeometry(rp_f, chi, 0.0, L_ads=None)
        ms, (A, B, _, _) = p5.solve_4d_cigar_modes(
            g_f, 1, 24, 10, xi_g=1.0, xi_A=1.0, gauge_mode="covariant",
            sigma_shift=-0.133, k_eigs=6, flat_map=(0.4, 4.5), return_vecs=True,
        )
        cpx = [m for m in ms if m["lam"].real < -0.05 and m["a_frac"] < 0.01 and abs(m["lam"].imag) > 1e-5]
        lam0 = complex(cpx[0]["lam"].real, abs(cpx[0]["lam"].imag))
        K_pet, _ = petermann_factor_at_pair(A, B, lam0)
        flat_mono.append(dict(chi=chi, re=lam0.real, im=lam0.imag, im2=lam0.imag ** 2, K_pet=K_pet, K_times_im=K_pet * lam0.imag))
        print(f"    Flat Kerr mono chi={chi:.5f}: lam={lam0.real:+.7f}+/-{lam0.imag:.7f}j | K_Pet={K_pet:7.2f} | K*|Im|={K_pet*lam0.imag:.4f}")
    chis_a = np.array([x["chi"] for x in flat_mono])
    im2s_a = np.array([x["im2"] for x in flat_mono])
    sl_f, in_f = np.polyfit(chis_a, im2s_a, 1)
    chi_ep_fit = float(-in_f / sl_f)
    r2_f = float(1.0 - np.sum((im2s_a - (sl_f * chis_a + in_f)) ** 2) / np.sum((im2s_a - np.mean(im2s_a)) ** 2))
    print(f"    -> Flat Kerr sqrt monodromy: chi_EP={chi_ep_fit:.6f}, R^2={r2_f:.6f}")
    assert r2_f > 0.998 and flat_mono[-1]["K_pet"] > 2.5 * flat_mono[0]["K_pet"]
    report["flat_kerr"] = dict(rxi=flat_rxi, monodromy=flat_mono, chi_EP_fit=chi_ep_fit, R2_sqrt=r2_f)

    # ------------------------------------------------------------------
    # PART 2: Vacuum 4D Kerr-AdS4 (q=0, r_+/L=0.50, n_tau=1)
    # ------------------------------------------------------------------
    kads_rxi = {}
    kads_tags = [(0.0180, "post_EP")] if fast else [(0.0176, "pre_EP"), (0.0180, "post_EP")]
    for T_t, tag in kads_tags:
        a_v = p5.a_for_q_and_TH(0.50, 0.0, T_t, L=1.0)
        g_k = p5.KNAdS4DeWittGeometry(0.50, a_v, 0.0, L_ads=1.0)
        rows = []
        for xg in (0.4, 0.7, 1.0, 1.6, 2.5):
            ms = p5.solve_4d_cigar_modes(
                g_k, 1, 24, 10, sigma_r=0.16, xi_g=xg, xi_A=1.0,
                gauge_mode="covariant", sigma_shift=-3.25, k_eigs=6,
            )
            neg = [m for m in ms if m["lam"].real < -1.0 and m["a_frac"] < 0.01][:2]
            if tag == "post_EP":
                z_rep = complex(neg[0]["lam"].real, abs(neg[0]["lam"].imag))
                l_pair = [[z_rep.real, +z_rep.imag], [z_rep.real, -z_rep.imag]]
            else:
                neg.sort(key=lambda m: -m["lam"].real)
                l_pair = [[m["lam"].real, m["lam"].imag] for m in neg]
            rows.append(dict(xi_g=xg, lams=l_pair, B_max=max(m["B_res"] for m in neg)))
        l0s = [complex(r["lams"][0][0], abs(r["lams"][0][1])) for r in rows]
        spread = max(abs(z - l0s[2]) for z in l0s) / abs(l0s[2])
        print(f"  Kerr-AdS4 {tag:7s} T={T_t:.4f}: lam={l0s[2].real:+.7f}{l0s[2].imag:+.7f}j | 5-xi_g spread={spread:.3e} | B={rows[2]['B_max']:.1e}")
        assert spread < 5e-4
        kads_rxi[tag] = dict(T_H=T_t, spread_rel=spread, rows=rows)
    report["kerr_ads4_vac"] = kads_rxi

    # ------------------------------------------------------------------
    # PART 3: Charged KN-AdS4 Phase Boundary T_EP^cov(q) vs T_EP^dec(q)
    #   (v1.1 erratum: explicitly compute ALL 10 rows for decoupled gauge —
    #    bisected with bracket checks where T_EP^dec > 0 [q <= 0.635], and
    #    explicitly verified complex at T_H = 5e-5 where q > q_c^dec ~ 0.637!)
    # ------------------------------------------------------------------
    if fast:
        q_specs = [
            (0.000, 0.01760, 0.01800, -3.25, 0.01760, 0.01800, -3.25),
            (0.625, 0.00420, 0.00550, -2.10, 0.00160, 0.00220, -2.00),
        ]
    else:
        q_specs = [
            (0.000, 0.01760, 0.01800, -3.25, 0.01760, 0.01800, -3.25),
            (0.200, 0.01750, 0.01820, -3.15, 0.01720, 0.01810, -3.10),
            (0.400, 0.01650, 0.01760, -2.85, 0.01540, 0.01660, -2.80),
            (0.550, 0.01200, 0.01340, -2.40, 0.00910, 0.01040, -2.10),
            (0.605, 0.00720, 0.00850, -2.15, 0.00400, 0.00520, -2.20),
            (0.625, 0.00420, 0.00550, -2.10, 0.00160, 0.00220, -2.00),
            (0.635, 0.00200, 0.00380, -2.10, 0.00025, 0.00075, -1.70),
            (0.640, 0.00100, 0.00260, -2.10, None,    None,    -1.3 + 1.3j),
            (0.644, 0.00070, 0.00120, -2.10, None,    None,    -0.7 + 1.9j),
            (0.646, 0.00035, 0.00080, -2.10, None,    None,    -0.3 + 2.2j),
        ]
    phase_curve = []
    for (q_v, c_lo, c_hi, c_sig, d_lo, d_hi, d_sig) in q_specs:
        sr_q = 0.14 if q_v <= 0.605 else (0.10 if q_v <= 0.635 else 0.045)
        Ny_q = 24 if q_v <= 0.635 else 28
        T_cov, err_cov, sig_c, pair_c = bisect_T_EP(q_v, c_lo, c_hi, "covariant", c_sig, Ny=Ny_q, Nu=9, sr=sr_q, n_iter=11)
        a_ep_c = p5.a_for_q_and_TH(0.50, q_v, T_cov, L=1.0)
        dec_T5e5_lam = None
        if d_lo is not None:
            sr_d = sr_q if q_v <= 0.605 else 0.06
            T_dec, err_dec, _, _ = bisect_T_EP(q_v, d_lo, d_hi, "decoupled", d_sig, Ny=24, Nu=9, sr=sr_d, n_iter=11)
            dec_status = "bisected"
            dec_bracket_ok = True
        else:
            # Explicitly probe decoupled gauge at T_H = 5e-5 to verify it is already in the complex phase
            T_probe = 5e-5
            a_pr = p5.a_for_q_and_TH(0.50, q_v, T_probe, L=1.0)
            g_pr = p5.KNAdS4DeWittGeometry(0.50, a_pr, q_v, L_ads=1.0)
            ms_pr = p5.solve_4d_cigar_modes(
                g_pr, 1, 26, 9, sigma_r=0.025, gauge_mode="decoupled", sigma_shift=d_sig, k_eigs=8
            )
            cpx_pr = [m for m in ms_pr if abs(m["lam"].imag) > 0.5 and m["B_res"] < 1.5]
            assert len(cpx_pr) >= 2, f"Expected decoupled complex pair at q={q_v}, T={T_probe}"
            m_pr = min(cpx_pr, key=lambda x: abs(complex(x["lam"].real, abs(x["lam"].imag)) - d_sig))
            dec_T5e5_lam = [float(m_pr["lam"].real), float(abs(m_pr["lam"].imag))]
            T_dec, err_dec = None, None
            dec_status = "complex_at_T0"
            dec_bracket_ok = False
        af_c = pair_c[0]["a_frac"] if pair_c else float("nan")
        b_c = pair_c[0]["B_res"] if pair_c else float("nan")
        if T_dec is not None and T_dec > 0:
            shift_pct = 100.0 * (T_cov - T_dec) / T_dec
            dec_str = f"T_EP^dec={T_dec:.6f} ({shift_pct:+.1f}%)"
        else:
            dec_str = f"complex@T=5e-5 ({dec_T5e5_lam[0]:+.3f}+/-{dec_T5e5_lam[1]:.3f}j)"
        print(f"  Phase q={q_v:.3f}: T_EP^cov={T_cov:.6f} (a={a_ep_c:.4f}, af={af_c:.3f}, B={b_c:.1e}) | {dec_str}")
        phase_curve.append(dict(
            q=q_v, T_EP_cov=T_cov, T_EP_cov_err=err_cov, T_EP_cov_bracket_verified=True,
            a_EP_cov=a_ep_c, lam_EP_cov=sig_c, a_frac_cov=af_c, B_res_cov=b_c,
            T_EP_dec=T_dec, T_EP_dec_err=err_dec, T_EP_dec_bracket_verified=dec_bracket_ok,
            dec_status=dec_status, dec_T5e5_lam=dec_T5e5_lam,
        ))
    report["kn_ads4_phase_curve"] = phase_curve

    # Deep sub-BPS complex-pair persistence at T_H=1e-3 all the way to static RN-AdS4 (a -> 0)!
    sub_bps_cpx = []
    if not fast:
        for q_v, T_t, sig_cpx in [
            (0.650, 1e-3, -1.9 + 2.0j),
            (0.656, 1e-3, -1.3 + 2.8j),
            (0.660, 1e-3, -0.7 + 3.4j),
        ]:
            a_v = p5.a_for_q_and_TH(0.50, q_v, T_t, L=1.0)
            g_sb = p5.KNAdS4DeWittGeometry(0.50, a_v, q_v, L_ads=1.0)
            ms_sb = p5.solve_4d_cigar_modes(g_sb, 1, 30, 9, sigma_r=0.05, gauge_mode="covariant", sigma_shift=sig_cpx, k_eigs=6)
            cpx_sb = [m for m in ms_sb if abs(m["lam"].imag) > 0.5 and m["B_res"] < 0.05]
            m0 = min(cpx_sb, key=lambda x: abs(complex(x["lam"].real, abs(x["lam"].imag)) - sig_cpx))
            z0 = complex(m0["lam"].real, abs(m0["lam"].imag))
            print(f"    Sub-BPS complex phase q={q_v:.3f} T={T_t:.4f} (a={a_v:.4f}): lam={z0.real:+.5f}+/-{z0.imag:.5f}j (af={m0['a_frac']:.3f}, B={m0['B_res']:.1e})")
            sub_bps_cpx.append(dict(q=q_v, T_H=T_t, a=a_v, re=z0.real, im=z0.imag, a_frac=m0["a_frac"], B_res=m0["B_res"]))
    report["sub_bps_complex_phase"] = sub_bps_cpx

    # Exact 5-corner (xi_g, xi_A) + monodromy + Petermann RIGHT AT 1/4-BPS charge q = 0.625!
    T_ep_625 = [r["T_EP_cov"] for r in phase_curve if abs(r["q"] - 0.625) < 1e-6][0]
    assert 0.0046 < T_ep_625 < 0.0051, f"Unexpected T_EP(0.625)={T_ep_625}"
    T_post_625 = round(T_ep_625 + 0.0004, 5)
    a_625 = p5.a_for_q_and_TH(0.50, 0.625, T_post_625, L=1.0)
    g_625 = p5.KNAdS4DeWittGeometry(0.50, a_625, 0.625, L_ads=1.0)
    bps_ep_rxi = []
    for xg, xa in [(1.0, 1.0), (0.4, 2.5), (2.5, 0.4), (0.4, 0.4), (2.5, 2.5)]:
        ms = p5.solve_4d_cigar_modes(
            g_625, 1, 26, 10, sigma_r=0.10, xi_g=xg, xi_A=xa,
            gauge_mode="covariant", sigma_shift=-2.10, k_eigs=6,
        )
        cpx = [m for m in ms if m["lam"].real < -1.0 and abs(m["lam"].imag) > 1e-3 and m["B_res"] < 0.02]
        z0 = complex(cpx[0]["lam"].real, abs(cpx[0]["lam"].imag))
        bps_ep_rxi.append(dict(xi_g=xg, xi_A=xa, re=z0.real, im=z0.imag, a_frac=cpx[0]["a_frac"], B_res=cpx[0]["B_res"]))
    z_ref = complex(bps_ep_rxi[0]["re"], bps_ep_rxi[0]["im"])
    spr_625 = max(abs(complex(r["re"], r["im"]) - z_ref) for r in bps_ep_rxi) / abs(z_ref)
    print(f"  q=0.625 (1/4-BPS charge) T={T_post_625:.5f}: lam={z_ref.real:+.7f}+/-{z_ref.imag:.7f}j | 5-corner spread={spr_625:.3e} | af={bps_ep_rxi[0]['a_frac']:.4f} | B={bps_ep_rxi[0]['B_res']:.1e}")
    assert spr_625 < 5e-4

    dTs = (0.00050, 0.00012, 0.00002) if fast else (0.00050, 0.00025, 0.00012, 0.00005, 0.00002)
    bps_ep_mono = []
    for dT in dTs:
        T_m = T_ep_625 + dT
        a_m = p5.a_for_q_and_TH(0.50, 0.625, T_m, L=1.0)
        g_m = p5.KNAdS4DeWittGeometry(0.50, a_m, 0.625, L_ads=1.0)
        ms, (A, B, _, _) = p5.solve_4d_cigar_modes(
            g_m, 1, 26, 10, sigma_r=0.10, xi_g=1.0, xi_A=1.0,
            gauge_mode="covariant", sigma_shift=-2.10, k_eigs=6, return_vecs=True,
        )
        cpx = [m for m in ms if m["lam"].real < -1.0 and abs(m["lam"].imag) > 1e-4 and m["B_res"] < 0.02]
        lam0 = complex(cpx[0]["lam"].real, abs(cpx[0]["lam"].imag))
        K_pet, _ = petermann_factor_at_pair(A, B, lam0)
        bps_ep_mono.append(dict(T_H=T_m, re=lam0.real, im=lam0.imag, im2=lam0.imag ** 2, K_pet=K_pet, K_times_im=K_pet * lam0.imag, a_frac=cpx[0]["a_frac"]))
        print(f"    q=0.625 mono T={T_m:.6f}: lam={lam0.real:+.7f}+/-{lam0.imag:.7f}j | K_Pet={K_pet:7.2f} | K*|Im|={K_pet*lam0.imag:.2f}")
    Ts_a = np.array([x["T_H"] for x in bps_ep_mono])
    im2s_6 = np.array([x["im2"] for x in bps_ep_mono])
    sl_6, in_6 = np.polyfit(Ts_a, im2s_6, 1)
    T_ep_fit = float(-in_6 / sl_6)
    r2_6 = float(1.0 - np.sum((im2s_6 - (sl_6 * Ts_a + in_6)) ** 2) / np.sum((im2s_6 - np.mean(im2s_6)) ** 2))
    print(f"    -> q=0.625 sqrt monodromy: T_EP={T_ep_fit:.6f}, R^2={r2_6:.6f}")
    assert r2_6 > 0.998 and bps_ep_mono[-1]["K_pet"] > 3.0 * bps_ep_mono[0]["K_pet"]
    report["q625_cov_ep"] = dict(
        T_post=T_post_625, rxi_5corner=bps_ep_rxi, spread_rel=spr_625,
        monodromy=bps_ep_mono, T_EP_fit=T_ep_fit, R2_sqrt=r2_6,
    )

    # ------------------------------------------------------------------
    # PART 4: Continuous Spin-a Tracking Across a_BPS = 0.25 & a_null ~ 0.272
    # ------------------------------------------------------------------
    a_list = (0.00, 0.16, 0.25, 0.30) if fast else (0.00, 0.08, 0.16, 0.20, 0.23, 0.24, 0.25, 0.26, 0.268, 0.276, 0.29, 0.32)
    spin_track = []
    T_tr = 1e-3
    for a_v in a_list:
        q_v = p5.q_for_target_TH(0.50, a_v, 1.0, T_tr)
        g_s = p5.KNAdS4DeWittGeometry(0.50, a_v, q_v, L_ads=1.0)
        mc = [m for m in p5.solve_4d_cigar_modes(g_s, 1, 32, 9, sigma_r=0.05, gauge_mode="covariant", sigma_shift=0.0, k_eigs=10)
              if m["B_res"] < 2e-2 and abs(m["lam"].imag) < 1e-3]
        md = [m for m in p5.solve_4d_cigar_modes(g_s, 1, 32, 9, sigma_r=0.05, gauge_mode="decoupled", sigma_shift=0.0, k_eigs=10)
              if m["B_res"] < 6e-2 and abs(m["lam"].imag) < 1e-3]
        mc.sort(key=lambda m: abs(m["lam"]))
        md.sort(key=lambda m: abs(m["lam"]))
        # Mode 1 = dominant U(1)_R (finite at a=0.25); Mode 2 = orthogonal U(1) (diverges at a=0.25)
        m1c = mc[0]
        m2c = mc[1] if len(mc) > 1 else None
        m1d = md[0]
        m2d = md[1] if len(md) > 1 else None
        row = dict(
            a=a_v, q=q_v, T_H=T_tr,
            cov_m1_over_T=m1c["lam"].real / T_tr, cov_m1_af=m1c["a_frac"], cov_m1_dw=m1c["dw_bil"], cov_m1_B=m1c["B_res"],
            cov_m2_over_T=(m2c["lam"].real / T_tr) if m2c else None,
            dec_m1_over_T=m1d["lam"].real / T_tr,
            dec_m2_over_T=(m2d["lam"].real / T_tr) if m2d else None,
        )
        spin_track.append(row)
        print(f"  Spin a={a_v:.3f} (q={q_v:.4f}): COV m1/T={row['cov_m1_over_T']:+9.3f} (<DW>={row['cov_m1_dw']:+.4f}, af={row['cov_m1_af']:.3f}, B={row['cov_m1_B']:.1e}) | "
              f"DEC m1/T={row['dec_m1_over_T']:+8.3f}" + (f" | DEC m2/T={row['dec_m2_over_T']:+9.2f}" if row["dec_m2_over_T"] is not None else ""))
    report["spin_a_tracking_T1e3"] = spin_track

    # 5-corner invariance of rotating Mode 1 at a = 0.16, T = 1e-3
    q_16 = p5.q_for_target_TH(0.50, 0.16, 1.0, 1e-3)
    g_16 = p5.KNAdS4DeWittGeometry(0.50, 0.16, q_16, L_ads=1.0)
    rxi_a16 = []
    for xg, xa in [(1.0, 1.0), (0.4, 2.5), (2.5, 0.4), (0.4, 0.4), (2.5, 2.5)]:
        ms = [m for m in p5.solve_4d_cigar_modes(g_16, 1, 32, 9, sigma_r=0.05, xi_g=xg, xi_A=xa, gauge_mode="covariant", sigma_shift=-0.011, k_eigs=6)
              if m["B_res"] < 1e-2]
        m0 = min(ms, key=lambda x: abs(x["lam"].real + 0.011))
        rxi_a16.append(dict(xi_g=xg, xi_A=xa, lam_over_T=m0["lam"].real / 1e-3, a_frac=m0["a_frac"], dw_bil=m0["dw_bil"], B_res=m0["B_res"]))
    lref_16 = rxi_a16[0]["lam_over_T"]
    spr_16 = max(abs(r["lam_over_T"] - lref_16) for r in rxi_a16) / abs(lref_16)
    print(f"  Rotating a=0.16 (T=1e-3) 5-corner: lam/T={lref_16:+.5f} | spread={spr_16:.3e} | B={rxi_a16[0]['B_res']:.1e}")
    assert spr_16 < 1e-2
    report["rotating_a16_rxi_5corner"] = dict(a=0.16, q=q_16, T_H=1e-3, spread_rel=spr_16, rows=rxi_a16)

    # High-res 2-grid convergence right at 1/4-BPS (a = 0.25, T = 1e-3)
    q_25 = p5.q_for_target_TH(0.50, 0.25, 1.0, 1e-3)
    g_25 = p5.KNAdS4DeWittGeometry(0.50, 0.25, q_25, L_ads=1.0)
    grids_25 = [(36, 10)] if fast else [(36, 10), (44, 12)]
    conv_25 = []
    for Ny_g, Nu_g in grids_25:
        ms = [m for m in p5.solve_4d_cigar_modes(g_25, 1, Ny_g, Nu_g, sigma_r=0.05, gauge_mode="covariant", sigma_shift=-0.0012, k_eigs=6)
              if m["B_res"] < 2e-2]
        m0 = ms[0]
        conv_25.append(dict(Ny=Ny_g, Nu=Nu_g, lam_over_T=m0["lam"].real / 1e-3, a_frac=m0["a_frac"], dw_bil=m0["dw_bil"], B_res=m0["B_res"]))
        print(f"  1/4-BPS a=0.25 ({Ny_g}x{Nu_g}): lam/T={m0['lam'].real/1e-3:+.6f} | <DW>={m0['dw_bil']:+.5f} | af={m0['a_frac']:.4f} | B={m0['B_res']:.2e}")
    report["bps_a25_n1_convergence"] = conv_25

    print(f"  GATE P5-02 PASSED in {time.perf_counter() - t0:.2f} s.")
    if not no_write:
        p_out = pathlib.Path(__file__).resolve().parent.parent / "data" / "gate_p5_02_ptep_audit.json"
        p_out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_gate_p5_02(fast=("--fast" in sys.argv), no_write=("--no-write" in sys.argv))
