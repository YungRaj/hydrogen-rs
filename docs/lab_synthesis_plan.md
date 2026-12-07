# Lab Synthesis & Bench Validation Plan

Generated from the `1.4M`-candidate `full_14class` campaign (`results_pod_14m/`) with live `eSEN` ONNX thermochemistry (`ΔG` at `1073.15 K`), `Cantera` C++ FFI reactor kinetics, `Quantum ESPRESSO pw.x` (`3/3` DFT SCF + adsorption runs converged), and `CUDA-Q` VQE.

## 1. Priority Turquoise H₂ Pyrolysis Shortlist

| Priority | Class | Index | Composition | E_act (eV) | ΔE_C (eV) | ΔE_H (eV) | Coking Index (eV) | Lifetime (h) | Net LCOH ($/kg) | Lab Confidence |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `HEA` | `25056985627` | `Ti-V-Cr-Ag` | `0.839` | `1.245` | `0.485` | `+0.275` | `4165` | **`$1.062`** | **`0.90`** |
| **2** | `SolidCatalyst` | `188928` | `Ti-Al-Fe` | `1.620` | `2.652` | `1.249` | `+0.154` | `1535` | `$1.205` | **`0.97`** |
| **3** | `SAA` | `25297023379` | `Pt-Fe` | `1.610` | `3.048` | `1.691` | `-0.333` | `2681` | `$1.240` | **`0.90`** |
| **4 (Backup)** | `MoltenMetal` | `2160` | `Sn-Y` | `0.892` | `3.309` | `0.700` | `+1.908` | `8000` | `$1.206` | `0.58` |

### Why These Three
- **`HEA Ti-V-Cr-Ag` (`25056985627`)** — Best overall techno-economic and kinetic pick: lowest barrier (`0.839 eV`), positive coking resistance (`+0.275 eV`), `4165 h` projected lifetime, lowest Net LCOH (`$1.062/kg H2`), and `0.90` Lab Confidence (DFT + VQE + MLIP).
- **`SolidCatalyst Ti-Al-Fe` (`188928`)** — Highest validation confidence (`0.97`), earth-abundant non-PGM formulation, positive coking index (`+0.154 eV`), and `QE pw.x` single-point `ΔE_H = +0.679 eV` (lowest H-binding among the top 3 in DFT).
- **`SAA Pt-Fe` (`25297023379`)** — High-stability single-atom-alloy reference (`2681 h`, `0.90` Lab Confidence) to benchmark PGM-promoted activity vs. PGM-free `Ti-Al-Fe` and `Ti-V-Cr-Ag`.

## 2. PEMFC ORR Cathode Champion (Coupled Power Generation)
- **Cathode:** `MXene_25297017049` (`Ti-N-Pd`, `MXene`)
- **Membrane:** `Aquivion_E87`
- **Simulated Performance:** `0.202 V` ORR overpotential, `1.876 W/cm²` cell power (`121.27 kW` stack net power, `35.85%` stack efficiency across `12` cathodes / `48` membrane simulations).

## 3. Bench Synthesis & Characterization Protocol

### A. Catalyst Preparation
1. **`Ti-V-Cr-Ag` (HEA):** Arc-melting or wet-impregnation / carbothermal shock onto inert `α-Al2O3` or `SiC` support (`5–10 wt%` total metal, equimolar `Ti:V:Cr:Ag`), followed by `H2/Ar` reduction at `973 K` (`2 h`). Confirm single-phase FCC/BCC solid solution by **XRD** and uniform elemental dispersion by **SEM-EDX**.
2. **`Ti-Al-Fe` (SolidCatalyst):** Co-precipitation or incipient wetness impregnation (`Ti:Al:Fe` equimolar) on high-surface-area `Al2O3`, calcine at `823 K` (`4 h`), reduce in `10% H2/N2` at `973 K` (`2 h`). Verify active `Fe`/`Ti-Al` phases via **XRD** and **BET** surface area.
3. **`Pt-Fe` (SAA):** Galvanic replacement or dilute wet impregnation (`0.5–1.0 wt% Pt` isolated on `Fe` nanoparticles supported on `SiO2`/`Al2O3`), reduced at `773 K`. Verify isolated Pt sites via **CO-DRIFTS** / **STEM**.

### B. Methane Pyrolysis Screening Conditions (Fixed-Bed Quartz Reactor)
- **Feedstock:** Pure `CH4` or `CH4/N2` (`90:10`, `1 bar`), matching the campaign baseline (`973.15–1073.15 K`).
- **Temperature Ramp:** Stepwise `873 K -> 973 K -> 1073 K` (`100–200 mg` catalyst, `GHSV = 6,000–12,000 mL g⁻¹ h⁻¹`).
- **Online Analytics (GC-TCD/FID):** Track `CH4` conversion (benchmark vs. `80.18%` equilibrium at `973.15 K`), `H2` selectivity (target `>= 95%`), and `C2H4`/`C2H6` byproduct ppm (PSA tolerance target `< 3 ppm` `C2H4`, `0 ppm` `CO`).
- **Stability & Coking Hold:** `24–50 h` time-on-stream at `1023 K`, followed by **TGA-TPO** (temperature-programmed oxidation) and **Raman** (`I_D / I_G`) on spent catalyst to quantify carbon morphology (graphitic nanotubes vs. encapsulating amorphous coke).
