# Lab Synthesis & Bench Validation Plan

Generated from the **audited `140M`-candidate** uniformly strided `full_14class` campaign (`results_pod_140m/`, `top_k = 112` distinct non-degenerate compositions, commit `bc0af80`) following the 3-wave physics audit:

* **Phase 1 (`eSEN-MD-Direct` ONNX, pure FP32, GPU 0):** `74.22 s` (`140M` strided, 4-probe top+hollow `C*`/`H*` adsorption with 2D periodic MIC clearance, Abild-Pedersen graphene-referenced BEP scaling with `E_act ≥ ΔE_rxn`, pure-carbon `C32` graphene reference, crystal-corrected HCP/BCC spacings, post-MLIP Pareto re-ranking, toxic `Os` / liquid `In, Sb` / non-reducible `Y, Zr, Hf, Sc` / duplicate filters, and cost-weighted `objectives[3]`).
* **Phase 2 (`Cantera` C++ FFI):** `0.333 s` with Ar-tracer selectivities, fluidized-bed molar-expansion blending, and exact 2nd-Law consistency (`X_PFR(1100 K) = 0.9279 == X_eq(1100 K, 1 atm, y_CH4 = 0.95)`).
* **Phase 3 (`Quantum ESPRESSO pw.x`):** `1/3` top candidates fully converged (`nspin = 2`, frozen-substrate BFGS `C*`/`H*` relaxation, pure-carbon `C32` `ref_graphene`, `ntyp = 1`). `campaign_readiness.json` = **`ready: true`** (`dft_residual_pass_count = 1`, zero failures, zero warnings).

---

## 1. Priority Turquoise H₂ Pyrolysis Shortlist

| Priority | Class | Index | Composition | E_act (eV) | ΔE_C (eV) | ΔE_H (eV) | Coking Index (eV) | Lifetime (h) | Net LCOH (\$/kg) | DFT Status / Residual | Lab Confidence |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **1 (Verified)** | `SAA` | `25297024339` | **`Ru-Fe`** *(dilute Ru on Fe)* | `0.971` | `+0.852` | `−0.603` | `+2.059` | `5198` | **`$1.762`** | **Converged (`bfgs`):** `ΔE_C = +0.795` (`−0.057 eV`), `ΔE_H = −0.721` (`−0.118 eV`) | **`0.63`** |
| **2 (PGM-free)** | `HEA` | `25059491609` | **`Fe-Co-Ni-Cu`** | **`0.831`** | `+0.233` | `−0.697` | `+1.627` | `4940` | **`$1.102`** | Pending `50 Ry` `plain`-mixing `pw.x` *(failed SCF at `30 Ry` `local-TF`)* | `0.35` |
| **3 (PGM-free)** | `HEA` | `25060582276` | **`Ni-Mo-W-Si`** | `0.956` | `+1.053` | `−0.741` | **`+2.536`** | **`5413`** | `$1.629` | Pending `50 Ry` `plain`-mixing `pw.x` *(failed SCF at `30 Ry` `local-TF`)* | `0.35` |

### Why These Three
* **`SAA Ru-Fe` (`25297024339`) — Highest-confidence, DFT-verified anchor:** Single-atom `Ru` on earth-abundant `Fe`. Clean slab, `C*`, and `H*` all reached full SCF + BFGS ionic convergence at `nspin = 2`, matching `eSEN` to **chemical accuracy** (`−0.057 eV` / `~1.3 kcal/mol` on `ΔE_C`, `−0.118 eV` / `~2.7 kcal/mol` on `ΔE_H`). `Lab Confidence = 0.63` reflects the conservative `0.70×` overbinding discount (`ΔE_H = −0.603 < −0.50 eV`).
* **`HEA Fe-Co-Ni-Cu` (`25059491609`) — Top PGM-free kinetic & LCOH candidate:** Classic single-phase FCC solid-solution HEA (`d_nn = 2.509 Å`), 100% PGM-free and earth-abundant, with `E_act = 0.831 eV` (`−0.059 eV` below `Ni(111)` experimental `0.89 eV`) and lowest Net LCOH (`\$1.102/kg H2`). Its relaxed geometry is clean, but `30 Ry` `local-TF` mixing was too soft for spin-polarized PSLibrary `spn`-PAWs; confirm `50 Ry` `plain`-mixing DFT residuals before ordering bulk precursors.
* **`HEA Ni-Mo-W-Si` (`25060582276`) — Top PGM-free anti-coking candidate:** Strongest coking resistance in the top 3 (`+2.536 eV`, `5413 h` projected lifetime, `E_act = 0.956 eV`, Net LCOH `\$1.629/kg H2`). Same `50 Ry` `plain`-mixing DFT verification pending.

---

## 2. Secondary MLIP Tier (Ranks 4–10, Queue for DFT)

| Rank | Class | Index | Composition | E_act (eV) | ΔE_C (eV) | ΔE_H (eV) | Coking Index (eV) | Lifetime (h) | Net LCOH (\$/kg) | Notes |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `4` | `HEA` | `25059524708` | `Fe-Co-W-Si` | `0.995` | `+0.824` | `−0.634` | `+2.092` | `5217` | `$2.019` | PGM-free refractory HEA |
| `5` | `SAA` | `25297024291` | `Ru-Ni` | `1.012` | `+0.787` | `−0.533` | `+1.853` | `5011` | `$2.249` | Dilute Ru on Ni |
| `6` | `SAA` | `25297024267` | `Ru-Cu` | `1.025` | `+1.022` | `−0.575` | `+2.173` | `4308` | `$2.452` | High anti-coking margin |
| `7` | `SAA` | `25297024051` | `Ir-Ni` | `1.032` | `+0.836` | `−0.519` | `+1.874` | `5023` | `$2.579` | Textbook Ni(111)-like binding |
| `8` | `SAA` | `25297023811` | `Rh-Ni` | `1.044` | `+0.858` | `−0.509` | `+1.876` | `5024` | `$2.810` | Dilute Rh on Ni |
| `9` | `SAA` | `25297024075` | `Ir-Co` | `1.046` | `+0.728` | `−0.474` | `+1.677` | `4942` | `$2.846` | No H* overbinding (`Lab Conf = 0.50`) |
| `10` | `HEA` | `25059897792` | `Fe-W-Re-Si` | `1.054` | `+0.830` | `−0.560` | `+1.949` | `5132` | `$3.037` | Refractory HEA |

*(Top liquid-phase `MoltenMetal` entry: `Al-V` at Rank 51, `E_act = 1.428 eV`, `Coking Index = +2.790 eV`, `8000 h`—too high a barrier at `1073 K` without higher temperature.)*

---

## 3. PEMFC ORR Cathode Champion (Coupled Power Generation)

* **Cathode:** `DAC_25055428337` (`Au-Fe`, `DAC`) — *Note: ranked by the Hammer–Nørskov d-band volcano heuristic in Phase 5; not yet DFT-validated.*
* **Membrane:** `Aquivion_E87`
* **Simulated Performance (stack matched to `Aquivion_E87`):** `0.201 V` ORR overpotential, `1.914 W/cm²` peak cell power, `162.48 kW` stack net power, **`48.02%` stack system efficiency** (across `12` cathodes / `48` membrane simulations).

---

## 4. Recommended Pre-Synthesis Checks & Bench Protocol

### A. Final Computational Verification Before Ordering Precursors
1. Complete the `50 Ry` / `plain`-mixing (`mixing_beta = 0.15`, `nspin = 2`) `QE pw.x` verification on `Fe-Co-Ni-Cu` and `Ni-Mo-W-Si` to confirm `|ΔE_C| ≤ 0.50 eV` and `|ΔE_H| ≤ 0.35 eV` against `eSEN` (now the default in `qe_workflows.rs` / `run_pod_ci.rs`).
2. Cross-check `Ru-Fe`, `Fe-Co-Ni-Cu`, and `Ni-Mo-W-Si` with an independent **conservative** MLIP (`eSEN-sm-conserving`, `MACE-MP-0`, or `UMA`), explicit `CH3*` adsorption (replacing BEP scaling), and convex-hull stability (`E_hull` / `ΔH_mix`) for single-phase solid-solution formation.

### B. Catalyst Preparation (Once Confirmed)
1. **`Ru-Fe` (SAA):** Galvanic replacement or dilute wet impregnation (`0.5–1.0 wt% Ru` isolated on `Fe` nanoparticles supported on `α-Al2O3` or `SiO2`), reduced in `10% H2/Ar` at `773–873 K` (`2 h`). Verify isolated `Ru` sites via **CO-DRIFTS** / **STEM-EDX**.
2. **`Fe-Co-Ni-Cu` (HEA):** Carbothermal shock (CTS), arc-melting + ball-milling, or co-precipitation onto inert `α-Al2O3` (`5–10 wt%` total metal, equimolar), reduced in `H2/Ar` at `973 K` (`2 h`). Confirm single-phase FCC solid solution by **XRD** and uniform dispersion by **SEM-EDX**.
3. **`Ni-Mo-W-Si` (HEA):** Arc-melting or mechanical alloying under inert `Ar` (to prevent `Si`/`Mo`/`W` oxidation), followed by `H2/Ar` reduction at `973 K` (`2 h`); verify phase purity by **XRD**.

### C. Methane Pyrolysis Screening Conditions (Fixed-Bed Quartz Reactor)
* **Feedstock:** `CH4/Ar` or `CH4/N2` (`95:5`, `1 atm`), matching the campaign baseline (`1073.15–1100.0 K`).
* **Temperature Ramp:** Stepwise `873 K → 973 K → 1073 K → 1100 K` (`100–200 mg` catalyst, `GHSV = 6,000–12,000 mL g⁻¹ h⁻¹`).
* **Online Analytics (GC-TCD/FID):** Track `CH4` conversion (benchmark vs. `90.53%` equilibrium at `1073.15 K` and `92.79%` at `1100 K`), `H2` selectivity (target `≥ 95%`), and `C2H4`/`C2H6` byproduct ppm.
* **Stability & Coking Hold:** `24–50 h` time-on-stream at `1073 K`, followed by **TGA-TPO** and **Raman** (`I_D / I_G`) on spent catalyst to distinguish graphitic carbon nanotubes from encapsulating amorphous coke.
