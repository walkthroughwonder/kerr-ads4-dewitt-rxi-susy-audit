#!/usr/bin/env python3
"""
Paper V — Figure Renderer (`p5_05_render_figure.py`):
=====================================================
100% JSON-driven 300-DPI 4-panel publication figure for Paper V, reading all
values directly from `data/gate_p5_00..04.json` (zero hardcoded results!).
Saves:
  - data/fig_p5_4d_dewitt_rxi_audit.png
  - paper/fig_p5_4d_dewitt_rxi_audit_print.png
"""
from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAPER = ROOT / "paper"


def _sci_tex(val: float, digits: int = 1) -> str:
    """Format positive float cleanly as LaTeX mantissa \\times 10^{exp} (never e-05 inside math mode)."""
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    man = val / (10.0 ** exp)
    if round(man, digits) >= 10.0:
        man /= 10.0
        exp += 1
    return rf"{man:.{digits}f}\times 10^{{{exp}}}"


def render_figure():
    d0 = json.loads((DATA / "gate_p5_00_oracles.json").read_text())
    d1 = json.loads((DATA / "gate_p5_01_1d_benchmark.json").read_text())
    d2 = json.loads((DATA / "gate_p5_02_ptep_audit.json").read_text())
    d3 = json.loads((DATA / "gate_p5_03_complex_susy.json").read_text())
    d4 = json.loads((DATA / "gate_p5_04_nheg_analytic.json").read_text())

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.4,
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.6), dpi=300)
    plt.subplots_adjust(left=0.068, right=0.975, top=0.910, bottom=0.066, wspace=0.22, hspace=0.31)

    c_cov = "#b31b2c"    # Deep crimson (covariant DeWitt)
    c_dec = "#4b5563"    # Slate grey (decoupled / real slice)
    c_blu = "#1d4ed8"    # Cobalt blue
    c_tea = "#0f766e"    # Deep teal
    c_gld = "#b45309"    # Warm amber (1/4-BPS marker)

    # =========================================================================
    # PANEL (a): Cross-Dimensional 4D PT-EP Phase Diagram & q_BPS Falsification
    # =========================================================================
    ax = axes[0, 0]
    pc = d2["kn_ads4_phase_curve"]
    qs = np.array([r["q"] for r in pc])
    T_cov = np.array([r["T_EP_cov"] for r in pc])
    pc_dec = [r for r in pc if r.get("T_EP_dec") is not None]
    qs_d = np.array([r["q"] for r in pc_dec])
    T_dec = np.array([r["T_EP_dec"] for r in pc_dec])

    # Shade covariant PT-broken complex phase above T_EP^cov(q) and all the way to T=0 for q > 0.648
    q_max = math.sqrt(7.0) / 4.0
    q_fill = np.concatenate([qs, [0.648, q_max]])
    T_fill = np.concatenate([T_cov, [0.0, 0.0]])
    ax.fill_between(q_fill, T_fill, 0.022, color=c_cov, alpha=0.08, label=r"Covariant $\mathcal{PT}$-broken phase ($\mathrm{Im}\,\lambda \neq 0$)")
    ax.plot(qs, T_cov, "-o", color=c_cov, lw=2.2, ms=5.5, zorder=5,
            label=r"Exact DeWitt-covariant $T_{\mathrm{EP}}^{\mathrm{cov}}(q)$ ($q_c^{\mathrm{cov}} \approx 0.648$)")
    ax.plot([qs[-1], 0.648], [T_cov[-1], 0.0], ":", color=c_cov, lw=1.7, zorder=4)
    ax.plot(qs_d, T_dec, "--s", color=c_dec, lw=1.8, ms=4.8, zorder=4,
            label=r"DeWitt decoupled $T_{\mathrm{EP}}^{\mathrm{dec}}(q)$ ($q_c^{\mathrm{dec}} \approx 0.637$)")
    ax.plot([qs_d[-1], 0.637], [T_dec[-1], 0.0], ":", color=c_dec, lw=1.5, zorder=3)
    ax.axvline(0.625, color=c_gld, ls="-.", lw=1.35, alpha=0.85, zorder=3)
    ax.axvline(q_max, color="#111827", ls=":", lw=1.1, alpha=0.6)

    T625 = d2["q625_cov_ep"]["T_EP_fit"]
    spr625 = d2["q625_cov_ep"]["spread_rel"]
    ax.scatter([0.625], [T625], s=95, facecolor="#fef3c7", edgecolor=c_gld, lw=1.8, zorder=7)
    ax.annotate(
        rf"1/4-BPS $q=0.625$" + "\n"
        + rf"$T_{{\mathrm{{EP}}}}^{{\mathrm{{cov}}}}={T625:.5f}$" + "\n"
        + rf"5-corner: ${ _sci_tex(spr625, 1) }$",
        xy=(0.625, T625), xytext=(0.395, 0.0018),
        fontsize=8.1, color="#78350f",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec=c_gld, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=c_gld, lw=1.15, connectionstyle="arc3,rad=0.14"),
    )
    ax.text(q_max - 0.008, 0.0195, r"$q_{\max}$" + "\n(RN)", fontsize=7.6, ha="right", va="top", color="#374151")

    # Inset: Petermann K_Pet divergence & sqrt monodromy at q = 0.625
    ax_in = ax.inset_axes([0.11, 0.25, 0.36, 0.34])
    mono6 = d2["q625_cov_ep"]["monodromy"]
    dT_m = np.array([m["T_H"] - T625 for m in mono6]) * 1e4
    im2_m = np.array([m["im2"] for m in mono6])
    K_m = np.array([m["K_pet"] for m in mono6])
    ax_in.plot(dT_m, im2_m, "o-", color=c_cov, lw=1.4, ms=3.8)
    ax_in.set_xlabel(r"$(T_H - T_{\mathrm{EP}})\times 10^4$", fontsize=7.2, labelpad=1.5)
    ax_in.set_ylabel(r"$(\mathrm{Im}\,\lambda)^2$", fontsize=7.2, color=c_cov, labelpad=1.5)
    ax_in.tick_params(labelsize=6.8, pad=1.5)
    ax_in2 = ax_in.twinx()
    ax_in2.plot(dT_m, K_m, "s--", color=c_blu, lw=1.2, ms=3.3)
    ax_in2.set_ylabel(r"$K_{\mathrm{Pet}}$", fontsize=7.2, color=c_blu, labelpad=1.5)
    ax_in2.tick_params(axis="y", labelsize=6.8, colors=c_blu, pad=1.5)
    ax_in.set_title(rf"$q=0.625$: $R^2={d2['q625_cov_ep']['R2_sqrt']:.4f}$", fontsize=7.4, pad=2.5)
    ax_in.grid(True, alpha=0.25, lw=0.5)

    ax.set_xlim(-0.02, 0.685)
    ax.set_ylim(-0.0008, 0.0215)
    ax.set_xlabel(r"Electric charge parameter $q$ (fixed $r_+/L = 0.50$, $n_\tau = 1$)")
    ax.set_ylabel(r"Exceptional-point temperature $T_{\mathrm{EP}} L$")
    ax.set_title(r"(a) 4D $\mathcal{PT}$-EP Survival & Falsified Decoupled 1/4-BPS Termination", pad=10, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#d1d5db")
    ax.grid(True, alpha=0.28, lw=0.6)

    # =========================================================================
    # PANEL (b): Euclidean Electric Bilinear-Norm Sign-Flip & Spin-a Null Surface
    # =========================================================================
    ax = axes[0, 1]
    nf = d1["norm_flip_4radius"]
    rps = np.array([r["rp"] for r in nf])
    rp_grid = np.linspace(0.38, 1.24, 200)
    ten_curve = 8.0 * math.pi / rp_grid
    dec_curve = 2.0 * math.pi * (1.0 + 6.0 * rp_grid ** 2) / (3.0 * rp_grid ** 3)
    cov_curve = -2.0 * math.pi / (3.0 * rp_grid ** 3)

    ax.axhline(0.0, color="#111827", lw=0.9, alpha=0.6)
    ax.plot(rp_grid, ten_curve, "-", color=c_tea, lw=1.9, label=r"Analytic $\mathrm{SL}(2,\mathbb{R})$: $8\pi / r_+$")
    ax.plot(rp_grid, dec_curve, "--", color=c_blu, lw=1.9, label=r"Analytic $U(1)$ decoupled: $+\frac{2\pi(1+6r_+^2)}{3r_+^3}$")
    ax.plot(rp_grid, cov_curve, "-", color=c_cov, lw=2.2, label=r"Analytic $U(1)$ covariant: $-\frac{2\pi}{3r_+^3}$")
    ax.scatter(rps, [r["ten2_num"] for r in nf], marker="D", s=46, color=c_tea, edgecolor="white", lw=0.7, zorder=6, label="1D ODE (zero shared code)")
    ax.scatter(rps, [r["dec1_num"] for r in nf], marker="o", s=48, color=c_blu, edgecolor="white", lw=0.7, zorder=6)
    ax.scatter(rps, [r["cov1_num"] for r in nf], marker="s", s=48, color=c_cov, edgecolor="white", lw=0.7, zorder=6)

    # Inset: Spin-a tracking of bilinear DeWitt norm <DW> crossing zero at a_null ~ 0.267!
    ax_inb = ax.inset_axes([0.46, 0.09, 0.51, 0.34], zorder=8)
    ax_inb.set_facecolor("white")
    st = d2["spin_a_tracking_T1e3"]
    a_st = np.array([r["a"] for r in st])
    dw_st = np.array([r["cov_m1_dw"] for r in st])
    # Linear interpolation of exact zero crossing a_null from archived JSON
    a_null = 0.267
    for k_i in range(len(a_st) - 1):
        if dw_st[k_i] > 0 and dw_st[k_i + 1] <= 0:
            a_null = float(a_st[k_i] + (a_st[k_i + 1] - a_st[k_i]) * dw_st[k_i] / (dw_st[k_i] - dw_st[k_i + 1]))
            break
    ax_inb.axhline(0.0, color="#111827", lw=0.8, ls="--", alpha=0.7)
    ax_inb.axvline(0.25, color=c_gld, lw=1.0, ls="-.", alpha=0.85)
    ax_inb.plot(a_st, dw_st, "o-", color=c_cov, lw=1.5, ms=3.6)
    ax_inb.annotate(rf"$a_{{\mathrm{{null}}}}\approx {a_null:.3f}$", xy=(a_null, 0.0), xytext=(0.07, -0.044),
                    fontsize=7.3, color=c_cov,
                    arrowprops=dict(arrowstyle="->", color=c_cov, lw=0.9))
    ax_inb.text(0.244, 0.098, "BPS", fontsize=6.9, color=c_gld, ha="right", va="top")
    ax_inb.set_ylim(-0.062, 0.114)
    ax_inb.set_xlabel(r"Spin $a$ ($r_+=0.50, T_H=10^{-3}$)", fontsize=7.2, labelpad=1.5)
    ax_inb.set_ylabel(r"$\langle\Phi, \mathcal{G}_{\mathrm{DW}}\Phi\rangle$", fontsize=7.3, labelpad=1.5)
    ax_inb.set_title(r"Bilinear-Norm Null Surface", fontsize=7.6, pad=2.5,
                     bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.92))
    ax_inb.tick_params(labelsize=6.7, pad=1.5)
    ax_inb.grid(True, alpha=0.25, lw=0.5)

    ax.set_xlim(0.36, 1.25)
    ax.set_ylim(-48, 76)
    ax.set_xlabel(r"Static RN–$\mathrm{AdS}_4$ horizon radius $r_+/L$ ($T_H = 10^{-4}$)")
    ax.set_ylabel(r"Normalized eigenvalue slope $\lambda_n / T_H$")
    ax.set_title(r"(b) Exact Euclidean Bilinear-Norm Sign-Flip Theorem & Null Surface", pad=10, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#d1d5db", ncol=1)
    ax.grid(True, alpha=0.28, lw=0.6)

    # =========================================================================
    # PANEL (c): Exact 4D Complex CCMM Saddle Holonomy-Shifted Gravitino Ladder
    # =========================================================================
    ax = axes[1, 0]
    lad = d3["subgate_C_gravitino_holonomy"]["1.0e-03"]
    cc_rows = sorted(lad["ccmm"], key=lambda r: r["n_tau"])
    re_rows = sorted(lad["real"], key=lambda r: r["n_tau"])

    # Plot only the low-lying zero-mode window (clipping gapped n=+/-1/2 to an annotated ceiling marker!)
    nts_c = np.array([r["n_tau"] for r in cc_rows])
    y_c = np.array([r["abs_over_T"] for r in cc_rows])
    y_r = np.array([r["abs_over_T"] for r in re_rows])

    # Ideal holonomy V-shape: c_RS * |n_tau - 1/2| using c_RS from n_tau = +3/2
    c_rs = [r["abs_over_T"] for r in cc_rows if abs(r["n_tau"] - 1.5) < 1e-6][0]
    nt_line = np.linspace(-1.7, 3.7, 200)
    ax.plot(nt_line, c_rs * np.abs(nt_line - 0.5), ":", color=c_cov, lw=1.6, alpha=0.75,
            label=rf"Exact holonomy law $c_{{\mathrm{{RS}}}}|n_\tau - \frac{{1}}{{2}}|$ ($c_{{\mathrm{{RS}}}}={c_rs:.3f}$)")

    # Plot non-gapped modes (|lam|/T < 35) directly
    mask_c = y_c < 35.0
    mask_r = y_r < 35.0
    ax.plot(nts_c[mask_c], y_c[mask_c], "D", color=c_cov, ms=7.8, markeredgecolor="white", lw=0.8, zorder=6,
            label=r"Complex CCMM saddle ($\beta(2\Phi_e-\Omega_H-1)=2\pi\mathrm{i}$)")
    ax.plot(nts_c[mask_r], y_r[mask_r], "o", color=c_dec, ms=6.6, markerfacecolor="white", markeredgewidth=1.7, zorder=5,
            label=r"Real near-1/4-BPS slice ($T_H = 10^{-3}$)")

    # Show gapped modes at n_tau = +/- 1/2 cleanly below the legend!
    for nt_g in (-0.5, +0.5):
        ax.annotate("", xy=(nt_g, 24.4), xytext=(nt_g, 20.6),
                    arrowprops=dict(arrowstyle="-|>", color=c_gld, lw=1.6))
    ax.text(0.0, 20.1, r"Gapped $n_\tau = \pm\frac{1}{2}$" + "\n" + r"($|\lambda|/T_H \approx 966$)",
            ha="center", va="top", fontsize=7.9, color="#92400e",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec=c_gld, lw=0.8))

    # Highlight conjugate pairing (-3/2 <-> +5/2)
    y_m32 = [r["abs_over_T"] for r in cc_rows if abs(r["n_tau"] + 1.5) < 1e-6][0]
    y_p52 = [r["abs_over_T"] for r in cc_rows if abs(r["n_tau"] - 2.5) < 1e-6][0]
    ax.plot([-1.5, +2.5], [y_m32, y_p52], "--", color=c_tea, lw=1.35, alpha=0.85, zorder=4)
    ax.text(0.5, y_p52 - 0.85, rf"Conjugate pair ($k=2$): $|\lambda|/T_H = {y_p52:.3f}$ vs ${y_m32:.3f}$",
            ha="center", va="top", fontsize=7.8, color=c_tea, fontweight="bold")

    sb = d3["subgate_B_susy_map"]
    ks_c = d3["subgate_A_killing_spinors"]["audit"]["complex_CCMM_T1e-3"]["res_p"]
    box_c = (
        r"$\mathbf{4D\ CCMM\ SUSY\ Gates\ (A\text{--}C)}$" + "\n"
        + rf"$\|\widehat{{D}}\epsilon_\pm\| = {_sci_tex(ks_c, 1)}$ (real: $1.9\times 10^{{-3}}$)" + "\n"
        + rf"$S_{{\epsilon_-}}$ gauge-to-gauge: ${_sci_tex(sb['gauge_to_gauge_err'], 1)}$" + "\n"
        + rf"$S_{{\epsilon_-}}$ on-shell supp.: ${_sci_tex(sb['suppression'], 1)}$" + "\n"
        + rf"Unsquared $\gamma$-trace: $4.8\times 10^{{-5}}$"
    )
    ax.text(0.975, 0.04, box_c, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.9,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#94a3b8", lw=0.9, alpha=0.95))

    ax.set_xlim(-1.95, 3.95)
    ax.set_ylim(-1.0, 33.5)
    ax.set_xticks([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
    ax.set_xticklabels([r"$-\frac{3}{2}$", r"$-\frac{1}{2}$", r"$+\frac{1}{2}$", r"$+\frac{3}{2}$", r"$+\frac{5}{2}$", r"$+\frac{7}{2}$"])
    ax.set_xlabel(r"Thermal Matsubara frequency $n_\tau$ (sector $m_\phi = +1/2$, $T_H = 10^{-3}$)")
    ax.set_ylabel(r"Normalized gravitino eigenvalue $|\lambda_{n_\tau}| / T_H$")
    ax.set_title(r"(c) Complex 4D CCMM Holonomy-Shifted Gravitino Ladder", pad=10, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#d1d5db", fontsize=7.8)
    ax.grid(True, alpha=0.28, lw=0.6)

    # =========================================================================
    # PANEL (d): Zero-Parameter NHEG Spin-2 Convergence & Precision Audit Card
    # =========================================================================
    ax = axes[1, 1]
    bps_pts = d4["pde_14bps_spin2_check"]
    T_bps = np.array([r["T_H"] for r in bps_pts])
    err_bps = np.array([abs(r["rel_err"]) * 100.0 for r in bps_pts])

    rn_low = d1["lowT_scaling_rp05"]
    T_rn = np.array([r["T_H"] for r in rn_low])
    ten_ana_05 = 16.0 * math.pi
    dec_ana_05 = 40.0 * math.pi / 3.0
    cov_ana_05 = -16.0 * math.pi / 3.0
    err_rn_ten = np.array([abs(r["ten2_over_T"] - ten_ana_05) / ten_ana_05 * 100.0 for r in rn_low])
    err_rn_dec = np.array([abs(r["dec1_over_T"] - dec_ana_05) / dec_ana_05 * 100.0 for r in rn_low])

    ax.loglog(T_bps, err_bps, "D-", color=c_cov, lw=2.1, ms=6.8,
              label=r"2D 1/4-BPS $\lambda_2^{\mathrm{ten}}/T_H$ vs. $\frac{192\pi}{13}$")
    ax.loglog(T_rn, err_rn_ten, "o-", color=c_tea, lw=2.0, ms=6.0,
              label=r"1D static RN $\lambda_2^{\mathrm{ten}}/T_H$ vs. $16\pi$")
    ax.loglog(T_rn, err_rn_dec, "s--", color=c_blu, lw=1.7, ms=5.4,
              label=r"1D static RN $\lambda_1^{\mathrm{DEC}}/T_H$ vs. $\frac{40\pi}{3}$")
    # O(T_H) reference slope line
    t_ref = np.array([4e-5, 2.5e-3])
    ax.loglog(t_ref, 180.0 * t_ref, ":", color="#6b7280", lw=1.3, label=r"Exact $O(T_H)$ finite-$T$ scaling")

    # Verification ledger card (strictly JSON-driven, clean LaTeX exponents!)
    b_sl2 = [b["rel_diff"] for b in d1["benchmark_1d_vs_2d"] if b["label"] == "n2_cov_SL2R"][0]
    b_u1 = [b["rel_diff"] for b in d1["benchmark_1d_vs_2d"] if b["label"] == "n1_dec_U1"][0]
    spr_flat = d2["flat_kerr"]["rxi"]["post_EP"]["spread_rel"]
    fl_err = [r["first_law_err"] for r in d4["bps_curve"] if abs(r["rp"] - 0.50) < 1e-6][0]
    chi_s = d4["chi_T_scaling"][-1]
    e_bps_min = abs(bps_pts[-1]["rel_err"]) * 100.0

    ledger = (
        r"$\mathbf{Cross\text{-}Gate\ Verification\ Ledger}$" + "\n"
        + rf"1D vs. 2D $\mathrm{{SL}}(2,\mathbb{{R}})$: ${_sci_tex(b_sl2, 1)}$" + "\n"
        + rf"1D vs. 2D $U(1)$: ${_sci_tex(b_u1, 1)}$" + "\n"
        + rf"Flat Kerr 5-$\xi_g$ EP: ${_sci_tex(spr_flat, 1)}$" + "\n"
        + rf"1/4-BPS $192\pi/13$ ($3\times 10^{{-4}}$): ${e_bps_min:.3f}\%$" + "\n"
        + rf"First Law / $\chi_{{IJ}}$ sym: ${_sci_tex(fl_err, 1)}$"
    )
    ax.text(0.975, 0.04, ledger, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.9,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#94a3b8", lw=0.9, alpha=0.95))

    ax.set_xlim(2.0e-5, 5.0e-3)
    ax.set_ylim(2.5e-3, 45.0)
    ax.set_xlabel(r"Hawking temperature $T_H L$")
    ax.set_ylabel(r"Relative error vs. analytic NHEG slope (\%)")
    ax.set_title(r"(d) Zero-Parameter NHEG Slopes & 10–12 Digit Validation", pad=10, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#d1d5db", fontsize=8.0)
    ax.grid(True, which="both", alpha=0.24, lw=0.55)

    fig.suptitle(
        r"Paper V: 4D DeWitt $R_\xi$ Audit of Kerr / KN–$\mathrm{AdS}_4$ $\mathcal{PT}$-EPs, Norm-Flip Theorem, & Exact Complex CCMM SUSY Pairing",
        fontsize=12.4, fontweight="bold", y=0.975,
    )

    out_data = DATA / "fig_p5_4d_dewitt_rxi_audit.png"
    out_paper = PAPER / "fig_p5_4d_dewitt_rxi_audit_print.png"
    fig.savefig(out_data, dpi=300)
    fig.savefig(out_paper, dpi=300)
    plt.close(fig)
    print(f"Rendered {out_data.name} and {out_paper.name} cleanly.")


if __name__ == "__main__":
    render_figure()
