# Paper V: Cross-Dimensional DeWitt $R_\xi$ Gauge-Invariance Audit of 4D Kerr and Kerr–Newman–$\mathrm{AdS}_4$ One-Loop Quantum Gravity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25170311.svg)](https://doi.org/10.5281/zenodo.25170311)

**Author:** Edwin Rosero (Independent Researcher; computational engineering, symbolic derivations, and verification assisted by Google Gemini)  
**Zenodo Archive (`v1.1.0`):** DOI [`10.5281/zenodo.25170311`](https://doi.org/10.5281/zenodo.25170311) (Concept DOI: [`10.5281/zenodo.25145409`](https://doi.org/10.5281/zenodo.25145409))  
**Companion Papers:**
- **Paper I (4D Vacuum Kerr & Kerr–$\mathrm{AdS}_4$):** Zenodo DOI `10.5281/zenodo.24717016`
- **Paper II (4D Coupled KN–$\mathrm{AdS}_4$):** Zenodo DOI `10.5281/zenodo.24738198`
- **Paper III (4D Spin-3/2 Rarita–Schwinger Gravitino):** Zenodo DOI `10.5281/zenodo.24760109`
- **Paper IV (5D 1/16-BPS CCLP & DeWitt $R_\xi$ Audit, v2.1):** Zenodo DOI `10.5281/zenodo.25169652` (Concept `10.5281/zenodo.25087060`)
- **Paper VI (5D 3-Charge Unequal-Spin STU, $32_B + 28_F$):** Zenodo DOI `10.5281/zenodo.25143345`
- **Paper VII (4D Non-Axisymmetric $m_\phi \neq 0$ QG):** Zenodo DOI `10.5281/zenodo.25169477`

---

## Overview & Epistemological Framing

In Paper IV, upgrading 5D rotating charged $\mathrm{AdS}_5$ CCLP black holes to an exact DeWitt-supermetric two-parameter covariant $R_\xi$ gauge-invariance audit $(\xi_g, \xi_A)$ **falsified** the apparent 5D $n_\tau = 3$ re-entrant $\mathcal{PT}$-EP bubble as a decoupled-gauge artifact. Paper V applies that exact same DeWitt-covariant $R_\xi$ standard retroactively to four-dimensional minimal $\mathcal{N}=2$ gauged supergravity (flat 4D Kerr, vacuum Kerr–$\mathrm{AdS}_4$, static RN–$\mathrm{AdS}_4$, and rotating charged KN–$\mathrm{AdS}_4$), combining **decisive survivals** with an **explicit self-correction of Paper II**.

All findings below are presented strictly as reproducible symbolic and numerical results open to independent peer critique and verification.

---

## Principal Verified Results (Gates `P5-00`–`P5-04`)

1. **Exact 4D DeWitt-Metric Two-Parameter $R_\xi$ Core & 9–12 Digit Zero-Shared-Code 1D Validation (`src/p5_00_4d_dewitt_core.py`, `src/p5_01_rn_ads4_1d_benchmark.py`):**
   - Analytically composed 14-component 4D covariant operator $\mathcal{L}_{\mathrm{cov}}(\xi_g, \xi_A) = \mathcal{L}_{\mathrm{phys}} - \mathcal{G}_{\mathrm{DW}} G_{\mathrm{lift}}\,\mathrm{diag}(\xi_g I_4, \xi_A)\,B_{\mathrm{cov}}$ with horizon-factored $\Delta_r(r_+ + u_{\mathrm{rad}})$, exact holomorphic `ComplexDual` / `ComplexJet2` differentiation, and normalizable $O(1/r^2)$ $\mathrm{AdS}_4$ Maxwell compactification.
   - All 7 2D algebraic gauge/self-adjointness/BRST oracles (`1A`–`1E`, $\xi_g=0.4, \xi_A=2.5$): **`5.40 × 10⁻¹⁶`–`4.00 × 10⁻¹²`**.
   - Zero-shared-code 6-component 1D static RN–$\mathrm{AdS}_4$ ODE reproduces the full 2D 14-component PDE to **`4.45 × 10⁻¹²`** ($n_\tau=2$ $\mathrm{SL}(2,\mathbb{R})$, 12 digits) and **`8.02 × 10⁻¹⁰`–`5.63 × 10⁻⁹`** ($U(1)$ modes, 9–10 digits).

2. **Cross-Dimensional $\mathcal{PT}$-EP Audit: Genuine 4D Survival AND Falsification of Paper II's 1/4-BPS Termination (`src/p5_02_pt_ep_cross_dim_audit.py`):**
   - **Vacuum Flat 4D Kerr ($L=\infty, M=1$):** Strictly $\xi_g$-invariant across $\xi_g \in [0.4, 2.5]$ (a $6.25\times$ sweep, $+525\%$ from $0.4$ to $2.5$) to **`3.81 × 10⁻⁸`** (pre-EP $\chi=0.9870$) and **`9.43 × 10⁻⁹`** (post-EP $\chi=0.9850$, $\lambda = -0.11251353 \pm 0.07733059\mathrm{i}$), with exact square-root monodromy ($\chi_{\mathrm{EP}} = 0.986104, R^2 = 0.99899$) and diverging biorthogonal Petermann factor $K_{\mathrm{Pet}} = 74.92 \to 350.96$ ($K_{\mathrm{Pet}}|\mathrm{Im}\,\lambda| = 5.79$–$5.82$).
   - **Vacuum 4D Kerr–$\mathrm{AdS}_4$ ($q=0, r_+/L=0.50$):** $T_{\mathrm{EP}}(0) = 0.017800$, $\xi_g$-invariant to `1.36 × 10⁻⁴`–`2.13 × 10⁻⁴`.
   - **Charged 4D KN–$\mathrm{AdS}_4$ ($r_+/L=0.50, n_\tau=1$):** The charged $\mathcal{PT}$-EP **survives** in exact DeWitt-covariant gauge, **falsifying Paper II's claim that $T_{\mathrm{EP}}(q)$ terminates at the 1/4-BPS charge $q_{\mathrm{BPS}} = 0.625$**: right at $q = 0.625$, $T_{\mathrm{EP}}^{\mathrm{cov}}(0.625) = \mathbf{0.004815}$ (vs. DeWitt decoupled $T_{\mathrm{EP}}^{\mathrm{dec}} = 0.001914$, $+151.6\%$ shift, and $T_{\mathrm{EP}}^{\mathrm{dec}} = 0.000443$ at $q = 0.635$, $+544.7\%$; verified complex down to $T_H=5\times 10^{-5}$ for $q \ge 0.640$ with $q_c^{\mathrm{dec}} \approx 0.637$ — `v1.1` erratum replaces the 5 uncomputed `0.0` placeholders of `v1.0` and adds mandatory endpoint bracket checks in `bisect_T_EP`), with 5-corner $(\xi_g, \xi_A) \in [0.4, 2.5]^2$ spread **`2.16 × 10⁻⁴`**, monodromy $R^2 = 0.99973$, and diverging Petermann factor $K_{\mathrm{Pet}} = 71.31 \to 339.05$. Covariant $T_{\mathrm{EP}}^{\mathrm{cov}}(q)$ reaches $T_H=0$ only in the sub-BPS window near $q_c^{\mathrm{cov}} \approx 0.648$, and for $q \in (0.648, q_{\max}]$ the complex pair persists to $T_H=0$ all the way into static RN–$\mathrm{AdS}_4$ ($a=0$: $\lambda = -0.64201 \pm 3.43974\mathrm{i}$, 1D 5-corner spread **`7.47 × 10⁻⁶`**).

3. **Exact 4D Euclidean Electric Bilinear-Norm Sign-Flip Theorem & Spin-$a$ Null Surface (`src/p5_01`, `src/p5_02`):**
   - Exact closed-form $\mathrm{AdS}_2 \times S^2$ derivation proves $\lambda_n^{\mathrm{DEC}}/T_H = +\frac{2\pi|n|(1+6r_+^2)}{3r_+^3}$ and $\lambda_n^{\mathrm{COV}}/T_H = -\frac{2\pi|n|}{3r_+^3} = -(L_2^2/r_+^2)\,\lambda_n^{\mathrm{DEC}}/T_H$, verified across $r_+ \in \{0.40, 0.50, 0.80, 1.20\}$ and down to $T_H = 3\times 10^{-5}$ (`-0.005%` on spin-2 $16\pi$, `-0.092%` on decoupled $U(1)$, `-0.58%` on covariant $U(1)$).
   - Continuous spin-$a$ tracking ($a \in [0, 0.32]$) separates the physical 1/4-BPS susceptibility pole ($a = 0.25$) from the covariant bilinear-norm null surface $\langle\Phi_{\mathrm{cov}}, \mathcal{G}_{\mathrm{DW}}\Phi_{\mathrm{cov}}\rangle = 0$ at $a_{\mathrm{null}} \approx 0.267$ ($T_H=10^{-3}$).

4. **Exact 4D Complexified Finite-$T_H$ CCMM Saddle, $S_{\epsilon_-}$ Map, & Holonomy-Shifted Pairing (`src/p5_03_4d_complex_susy_pairing.py`):**
   - On $q_{\mathrm{SUSY}}(r_+, a) = r_+(1+a) + \mathrm{i}(r_+^2 - a)$ satisfying $\beta(2\Phi_e - \Omega_H L - 1) = 2\pi\mathrm{i}$: global 2D Killing spinors $\|\widehat{D}\epsilon_\pm\| = \mathbf{2.62 \times 10^{-10}}$ (vs. `1.93 × 10⁻³` real slice); non-circular $S_{\epsilon_-}$ gauge-to-gauge intertwining **`1.56 × 10⁻¹⁰`** and non-pure-gauge on-shell intertwining suppression **`2.02 × 10¹⁰×`** (`53.7%` non-gauge bosonic output).
   - Full 2D 16-component $\mathcal{D}_{3/2}$ (standardized unsquared $\gamma$-trace ratio $\|\gamma\cdot\tilde{\psi}\|/(2\|\tilde{\psi}\|) \sim 5\times 10^{-5}$) proves $|\lambda_{n_\tau}^{\mathrm{SUSY}}| = |n_\tau - \frac{1}{2}|\cdot c_{\mathrm{RS}}\,T_H$ ($c_{\mathrm{RS}} = 7.7140 \to 7.7239 \to 7.7280$, $n_\tau = \pm\frac{1}{2}$ gapped at $|\lambda|/T_H \approx 966$, $+\frac{5}{2} \leftrightarrow -\frac{3}{2}$ conjugate pairing to `1.3 × 10⁻⁴`), yielding literal level-by-level $T_H^0$ index cancellation.

5. **Zero-Free-Parameter 4D Analytic NHEG/BHIT Slopes & $2\times 2$ $\chi_{IJ}$ Proof (`src/p5_04_4d_nheg_bhit_analytic.py`):**
   - Exact closed forms $C_{\mathrm{Sch}}(r_+) = \frac{4\pi^2 r_+^3}{(1-r_+^2)(1+6r_+^2+r_+^4)}$ (First Law `1.1 × 10⁻¹⁶`) and $\lambda_n^{\mathrm{ten}}/T_H = \frac{4\pi n r_+}{r_+^2 + a^2/3}$, predicting $\frac{192\pi}{13} = 46.398907$ at 1/4-BPS $(r_+, a) = (0.50, 0.25)$ vs.\ live 2D PDE `46.1390 -> 46.3136 -> 46.3718` (**`-0.0584%`** at $T_H = 3\times 10^{-4}$).
   - Exact $2\times 2$ susceptibility matrix $\chi_{IJ}$ (`sym = 9.9 × 10⁻¹⁷`) proves $U(1)^2 \to U(1)_R$ via $\chi_{\mathrm{fin}} = +0.277495$, $T_H\chi_{\mathrm{div}} = -1.290196$.

---

## Reproducing All Results

Requirements: Python 3.10+, `numpy`, `scipy`, `matplotlib`.

```bash
# Fast 5-gate live verification (P5-00..P5-04 in --fast --no-write mode) + cross-assertions + SHA-256 check (~2-3 min):
bash reproduce_all.sh --verify-fast

# Full recomputation of all archived JSON datasets & 300-DPI 4-panel figure from scratch:
bash reproduce_all.sh --full
```

---

## Repository Layout

- `src/p5_00_4d_dewitt_core.py` — Gate `P5-00`: Exact 14-component 4D DeWitt $R_\xi$ core & 7 algebraic oracles
- `src/p5_01_rn_ads4_1d_benchmark.py` — Gate `P5-01`: Zero-shared-code 1D RN–$\mathrm{AdS}_4$ ODE, 10–12 digit benchmark & norm-flip theorem
- `src/p5_02_pt_ep_cross_dim_audit.py` — Gate `P5-02`: Cross-dimensional $\mathcal{PT}$-EP audit, Paper II falsification & spin-$a$ null surface
- `src/p5_03_4d_complex_susy_pairing.py` — Gate `P5-03`: Complexified 4D CCMM saddle, $S_{\epsilon_-}$ map & holonomy-shifted pairing
- `src/p5_04_4d_nheg_bhit_analytic.py` — Gate `P5-04`: Zero-parameter 4D NHEG/BHIT slopes & $2\times 2$ $\chi_{IJ}$ proof
- `src/p5_05_render_figure.py` — 100% JSON-driven 300-DPI 4-panel figure renderer
- `src/verify_all_paper5.py` — Master 5-gate verification & cross-assertion harness
- `data/gate_p5_00..04.json` & `data/fig_p5_4d_dewitt_rxi_audit.png` — Archived datasets & figure
- `paper/paper.tex`, `paper/references.bib`, `paper/kerr_ads4_dewitt_rxi_paper5_2026.pdf` — Manuscript sources & compiled PDF
- `MANIFEST_SHA256.txt` — Cryptographic SHA-256 manifest of all tracked repository files
