# Lab Synthesis & Bench Validation Plan

> [!WARNING]
> **Pending Physics-Audit Re-Run:** The numbers below were produced prior to the physics audit that caught and fixed the `C28N4` graphene reference bug, HCP/BCC lattice compression (`build_fcc111_slab`), inverted Phase 1 coking sign, non-Arrhenius `conv_est`, and permissive readiness/confidence gates. **Do not order precursors or synthesize these candidates until the updated `140M` re-run completes.**

Generated from the **`140M`-candidate** uniformly strided `full_14class` campaign (`results_pod_140m/`, `top_k = 112` distinct compositions) with live batched `eSEN-MD-Direct` ONNX thermochemistry (`ΔG` at `1073.15 K`, `mlip_neb_converged = true`), live `Cantera` C++ FFI reactor kinetics (`best_conversion = 0.9852`), and parallel `Quantum ESPRESSO pw.x` DFT (`3/3` clean slabs + frozen-substrate BFGS-relaxed `C*`/`H*` adsorption runs, `nstep = 15`, `forc_conv_thr = 2.0e-3 Ry/bohr`).

## 1. Priority Turquoise H₂ Pyrolysis Shortlist (DFT-Validated Tier)

| Priority | Class | Index | Composition | E_act (eV) | ΔE_C (eV) | ΔE_H (eV) | Coking Index (eV) | Lifetime (h) | Net LCOH ($/kg) | Lab Confidence |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `HEA` | `25057403474` | `Ti-Zr-Ag-Hf` | `0.951` | `2.766` | `0.248` | `+2.269` | **`5361`** | **`$1.064`** | **`0.90`** |
| **2** | `SAA` | `25297023379` | `Pt-Fe` | `1.436` | `2.839` | `0.936` | `+0.967` | `4580` | `$1.152` | **`0.90`** |
| **3** | `SolidCatalyst` | `11837270543` | `Hf-Y-In` | `2.122` *(NEB)* | `4.888` | `1.754` | `+1.379` | `1810` | `$1.279` | **`0.97`** |
| **4 (Liquid)** | `MoltenMetal` | `66960` | `Sb-Y` | **`0.569`** | `2.592` | `0.341` | `+1.910` | **`8000`** | `$1.202` | `0.58` |

### Why These Four
- **`HEA Ti-Zr-Ag-Hf` (`25057403474`)** — Top DFT-validated techno-economic and stability pick (reproduced across both the `14M` and `140M` global sweeps): PGM-free, low barrier (`0.951 eV`), strong anti-coking margin (`+2.269 eV`), `5361 h` projected lifetime, Net LCOH `$1.064/kg H2`, and relaxed `QE pw.x` `ΔE_H = +0.408 eV` (`Lab Confidence = 0.90`).
- **`SAA Pt-Fe` (`25297023379`)** — High-stability single-atom-alloy benchmark (`4580 h`, `Lab Confidence = 0.90`, `QE pw.x` `ΔE_H = +1.916 eV`) to anchor PGM-promoted activity against the PGM-free HEAs.
- **`SolidCatalyst Hf-Y-In` (`11837270543`)** — Highest validation score (`0.97`, converged `eSEN` NEB + DFT `ΔE_H = -0.160 eV`); higher kinetic barrier (`2.122 eV` from NEB) makes it a conservative control alongside `Ti-Zr-Ag-Hf`.
- **`MoltenMetal Sb-Y` (`66960`)** — Leading liquid-phase bubble-column candidate (`0.569 eV` barrier, `+1.910 eV` coking resistance, `8000 h` lifetime, `$1.202/kg H2`), outperforming earlier `Sn-Y`.

*(DFT note: all `3/3` clean slabs converged and all `C*`/`H*` runs executed frozen-substrate BFGS relaxation up to `nstep = 15` at `30 Ry / 1×1×1` k-points. Absolute `dft_de_c` carries a constant `+20–24 eV` offset relative to the small unrelaxed `ref_graphene` reference cell; relative `ΔE_H`/`ΔE_C` ordering is consistent, and relaxed `eSEN` thermochemistry anchors scoring.)*

## 2. High-Upside `140M` MLIP Tier (Queue for DFT Before Synthesis)

Striding across `140,000,000` candidates uncovered lower-barrier, lower-LCOH HEAs that scored `Lab Confidence = 0.81` (not yet in the top-3 DFT slot). Run `QE pw.x` on these before ordering final precursors:

| Rank | Class | Index | Composition | E_act (eV) | Coking Index (eV) | Lifetime (h) | Net LCOH ($/kg) | Notes |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `83` | `HEA` | `25080201439` | `Mn-Zr-Hf-Ta-Y` | `0.587` | `+2.208` | `5325` | **`$1.045`** | New lowest Net LCOH; PGM-free & Ag-free |
| `22` | `HEA` | `25073983526` | `Cr-Mn-Zr-Ag-Hf` | **`0.450`** | `+1.665` | `4999` | `$1.054` | Lowest HEA barrier discovered; PGM-free |
| `17` | `HEA` | `25080179117` | `Mn-Zr-Ag-Hf-Ta` | `0.477` | `+2.389` | `5433` | `$1.055` | Longest-lived sub-`0.5 eV` HEA; PGM-free |
| `40` | `HEA` | `25061483712` | `Zr-Nb-Ag-Hf` | `0.670` | `+2.054` | `5233` | `$1.057` | Quaternary refractory HEA |

*(Earlier `14M` `SolidCatalyst` earth-abundant picks `Cu-Co-Ta` and `Cu-Mn-Cr` remain good low-cost secondary references.)*

## 3. PEMFC ORR Cathode Champion (Coupled Power Generation)
- **Cathode:** `MXene_25297017049` (`Ti-N-Pd`, `MXene`)
- **Membrane:** `Aquivion_E87`
- **Simulated Performance:** `0.202 V` ORR overpotential, `1.876 W/cm²` cell power (`121.27 kW` stack net power, `35.85%` stack efficiency across `12` cathodes / `48` membrane simulations).

## 4. Bench Synthesis & Characterization Protocol

### A. Catalyst Preparation
1. **`Ti-Zr-Ag-Hf` (and `Mn-Zr-Hf-Ta-Y` / `Cr-Mn-Zr-Ag-Hf` HEAs):** Carbothermal shock (CTS) or arc-melting + ball-milling onto inert `α-Al2O3` or `SiC` support (`5–10 wt%` total metal, equimolar), followed by `H2/Ar` reduction at `973 K` (`2 h`). Confirm single-phase solid solution by **XRD** and uniform dispersion by **SEM-EDX**.
2. **`Pt-Fe` (SAA):** Galvanic replacement or dilute wet impregnation (`0.5–1.0 wt% Pt` isolated on `Fe` nanoparticles supported on `SiO2`/`Al2O3`), reduced at `773 K`. Verify isolated Pt sites via **CO-DRIFTS** / **STEM**.
3. **`Hf-Y-In` (SolidCatalyst):** Co-precipitation or incipient wetness impregnation (equimolar) on high-surface-area `Al2O3`, calcine at `823 K` (`4 h`), reduce in `10% H2/N2` at `973 K` (`2 h`). Verify active phases via **XRD** and **BET**.
4. **`Sb-Y` (MoltenMetal):** Fuse under inert `Ar` in a quartz/alumina sparger column (`>= 1000 K`) for molten-metal bubble-column pyrolysis screening; confirm oxygen-free melt before introducing `CH4`.

### B. Methane Pyrolysis Screening Conditions (Fixed-Bed Quartz Reactor)
- **Feedstock:** Pure `CH4` or `CH4/N2` (`90:10`, `1 bar`), matching the campaign baseline (`973.15–1073.15 K`).
- **Temperature Ramp:** Stepwise `873 K -> 973 K -> 1073 K` (`100–200 mg` catalyst, `GHSV = 6,000–12,000 mL g⁻¹ h⁻¹`).
- **Online Analytics (GC-TCD/FID):** Track `CH4` conversion (benchmark vs. `80.18%` equilibrium at `973.15 K`), `H2` selectivity (target `>= 95%`), and `C2H4`/`C2H6` byproduct ppm (PSA tolerance target `< 3 ppm` `C2H4`, `0 ppm` `CO`).
- **Stability & Coking Hold:** `24–50 h` time-on-stream at `1023 K`, followed by **TGA-TPO** (temperature-programmed oxidation) and **Raman** (`I_D / I_G`) on spent catalyst to quantify carbon morphology (graphitic nanotubes vs. encapsulating amorphous coke).
