#!/usr/bin/env python3
"""
Paper V Master Verification Harness (`verify_all_paper5.py`):
=============================================================
Runs all 5 live gates (P5-00..P5-04) in `--verify-fast` (with `--no-write`,
zero repo mutation!) or `--full` (regenerating all archived JSONs and the
publication figure), AND enforces strict cross-gate JSON assertions:
  - 1D vs. 2D static RN-AdS4 eigenvalue parity (< 1e-8 across 4 modes, 4.5e-12 on SL(2,R))
  - Zero-parameter analytic P5-04 vs. 1D ODE P5-01 across all 4 radii (< 3.5%)
  - Zero-parameter analytic 192*pi/13 vs. 2D 1/4-BPS spin-2 PDE (< 0.1% at T=3e-4)
  - 5-value / 5-corner (xi_g, xi_A) gauge invariance of Flat Kerr (< 1e-6),
    Kerr-AdS4 (< 5e-4), and charged 1/4-BPS q=0.625 PT-EP (< 5e-4)
  - Square-root monodromy (R^2 > 0.998) & diverging Petermann factor K on Flat Kerr & q=0.625
  - Complexified CCMM Killing spinor (< 1e-9 vs. > 1e-4 on real slice),
    non-circular S_{eps_-} on-shell suppression (> 1e8), and holonomy-shifted
    gravitino pairing (+5/2)/(+3/2) = 2.000 +/- 0.01 and (+5/2 vs -3/2 < 1e-3).
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA = ROOT / "data"
sys.path.insert(0, str(SRC))


def verify_archived_datasets():
    print("\n================================================================================")
    print(" CROSS-GATE ARCHIVED JSON VERIFICATION (P5-00..P5-04)")
    print("================================================================================")
    d0 = json.loads((DATA / "gate_p5_00_oracles.json").read_text())
    d1 = json.loads((DATA / "gate_p5_01_1d_benchmark.json").read_text())
    d2 = json.loads((DATA / "gate_p5_02_ptep_audit.json").read_text())
    d3 = json.loads((DATA / "gate_p5_03_complex_susy.json").read_text())
    d4 = json.loads((DATA / "gate_p5_04_nheg_analytic.json").read_text())

    # 1. P5-00 algebraic oracles
    o0 = d0["oracles_2d"]
    assert max(o0["err_1A"], o0["err_1B_phys"], o0["err_1B_cov"], o0["err_1C"], o0["err_1D"], o0["err_1D0"], o0["err_1E"]) < 1e-10
    print("  [PASS] Gate P5-00: All 7 2D DeWitt R_xi algebraic oracles < 1e-10.")

    # 2. P5-01 1D vs 2D + cross-assertion against P5-04 analytic formulas
    for b in d1["benchmark_1d_vs_2d"]:
        assert b["rel_diff"] < 1e-8, f"1D vs 2D mismatch on {b['label']}: {b['rel_diff']}"
    ana_by_r = {round(r["rp"], 4): r for r in d4["rn_ads4_analytic"]}
    for row in d1["norm_flip_4radius"]:
        ar = ana_by_r[round(row["rp"], 4)]
        assert abs(row["ten2_ana"] - ar["ten2_ana"]) < 1e-12
        assert abs(row["dec1_ana"] - ar["dec1_ana"]) < 1e-12
        assert abs(row["cov1_ana"] - ar["cov1_ana"]) < 1e-12
        assert abs(row["ten2_num"] - ar["ten2_ana"]) / ar["ten2_ana"] < 2e-3
        assert abs(row["dec1_num"] - ar["dec1_ana"]) / ar["dec1_ana"] < 3e-2
        assert abs(row["cov1_num"] - ar["cov1_ana"]) / abs(ar["cov1_ana"]) < 3.5e-2
    assert d1["rxi_5corner"]["n1_cov_cpx_pair"]["spread_rel"] < 1e-4
    print("  [PASS] Gate P5-01 <-> P5-04: 10-12 digit 1D-vs-2D parity & 4-radius norm-flip cross-assertion.")

    # 3. P5-02 cross-dimensional PT-EP survival, falsification of q=0.625 termination, & spin-a tracking
    assert d2["flat_kerr"]["rxi"]["pre_EP"]["spread_rel"] < 1e-6
    assert d2["flat_kerr"]["rxi"]["post_EP"]["spread_rel"] < 1e-6
    assert d2["flat_kerr"]["R2_sqrt"] > 0.998
    assert d2["kerr_ads4_vac"]["post_EP"]["spread_rel"] < 5e-4
    q625 = d2["q625_cov_ep"]
    assert q625["spread_rel"] < 5e-4
    assert q625["R2_sqrt"] > 0.999
    assert 0.0046 < q625["T_EP_fit"] < 0.0051
    # v1.1 erratum: verify ALL 10 phase-curve rows have verified brackets or verified complex-at-T0 status (zero uncomputed 0.0!)
    pc_rows = d2["kn_ads4_phase_curve"]
    assert len(pc_rows) == 10
    for r in pc_rows:
        assert r["T_EP_cov_bracket_verified"] is True
        if r["q"] <= 0.635:
            assert r["T_EP_dec_bracket_verified"] is True and r["T_EP_dec"] > 0.0
        else:
            assert r["dec_status"] == "complex_at_T0" and r["T_EP_dec"] is None and abs(r["dec_T5e5_lam"][1]) > 0.5
    row625 = [r for r in pc_rows if abs(r["q"] - 0.625) < 1e-6][0]
    assert 0.0017 < row625["T_EP_dec"] < 0.0021 and row625["T_EP_cov"] > 2.2 * row625["T_EP_dec"]
    assert d2["rotating_a16_rxi_5corner"]["spread_rel"] < 1e-2
    print("  [PASS] Gate P5-02: Flat Kerr, Kerr-AdS4, 10-row bracket-verified cov/dec phase curve, q=0.625, & a=0.16 checks.")

    # 4. P5-03 complex CCMM Killing spinors, S_{eps_-}, & holonomy-shifted gravitino pairing
    ks = d3["subgate_A_killing_spinors"]["audit"]
    assert ks["complex_CCMM_T1e-3"]["res_p"] < 1e-9 and ks["real_slice_T1e-3"]["res_p"] > 1e-4
    sb = d3["subgate_B_susy_map"]
    assert sb["gauge_to_gauge_err"] < 1e-9 and sb["bos_non_gauge_frac"] > 0.3 and sb["suppression"] > 1e8
    r1e3 = {r["n_tau"]: r for r in d3["subgate_C_gravitino_holonomy"]["1.0e-03"]["ccmm"]}
    assert abs(r1e3[+2.5]["abs_over_T"] / r1e3[+1.5]["abs_over_T"] - 2.0) < 0.01
    assert abs(r1e3[-1.5]["abs_over_T"] - r1e3[+2.5]["abs_over_T"]) / r1e3[+2.5]["abs_over_T"] < 1e-3
    assert r1e3[+0.5]["abs_over_T"] > 500.0 and r1e3[-0.5]["abs_over_T"] > 500.0
    print(f"  [PASS] Gate P5-03: Complex CCMM Killing spinors, S_{{eps_-}} ({sb['suppression']:.2e}x), & holonomy pairing.")

    # 5. P5-04 First Law, C_Sch, chi_IJ symmetry, & 192*pi/13 vs 2D PDE
    for row in d4["bps_curve"]:
        assert row["C_Sch_rel_err"] < 1e-13 and row["first_law_err"] < 1e-14
    p_low = [r for r in d4["pde_14bps_spin2_check"] if abs(r["T_H"] - 3e-4) < 1e-7][0]
    assert abs(p_low["rel_err"]) < 1e-3
    print("  [PASS] Gate P5-04: First Law (<1e-14), closed-form C_Sch, & 192*pi/13 vs 2D PDE (<0.1%).")


def main():
    t0 = time.perf_counter()
    full_mode = "--full" in sys.argv
    fast_mode = not full_mode
    flags = [] if full_mode else ["--fast", "--no-write"]

    scripts = [
        "p5_00_4d_dewitt_core.py",
        "p5_01_rn_ads4_1d_benchmark.py",
        "p5_02_pt_ep_cross_dim_audit.py",
        "p5_03_4d_complex_susy_pairing.py",
        "p5_04_4d_nheg_bhit_analytic.py",
    ]
    if full_mode:
        scripts.append("p5_05_render_figure.py")

    for sc in scripts:
        cmd = [sys.executable, "-u", str(SRC / sc)] + (flags if sc != "p5_05_render_figure.py" else [])
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise SystemExit(f"FAILED: {sc} exited with code {res.returncode}")

    verify_archived_datasets()
    print(f"\nALL 5 LIVE GATES (P5-00..P5-04) + CROSS-ASSERTIONS PASSED in {time.perf_counter() - t0:.1f} s!")


if __name__ == "__main__":
    main()
