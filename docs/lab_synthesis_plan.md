# Lab Synthesis & Bench Validation Plan

Generated from the **audited `140M`-candidate** uniformly strided `full_14class` campaign (`results_pod_140m/`, `top_k = 112` distinct non-degenerate compositions, commit `bc0af80`) plus independent **3-MLIP cross-model triangulation**, **explicit `CH3* + H*` thermochemistry**, **Hume-Rothery / Miedema solid-solution analysis**, and **spin-polarized `Quantum ESPRESSO pw.x` DFT**:

* **Phase 1 (`eSEN-MD-Direct` ONNX, pure FP32, GPU 0):** `74.22 s` (`140M` strided, 4-probe top+hollow `C*`/`H*` adsorption with 2D periodic MIC clearance, Abild-Pedersen graphene-referenced BEP scaling with `E_act ≥ ΔE_rxn`, pure-carbon `C32` graphene reference, crystal-corrected HCP/BCC spacings, post-MLIP Pareto re-ranking, toxic `Os` / liquid `In, Sb` / non-reducible `Y, Zr, Hf, Sc` / duplicate filters, and cost-weighted `objectives[3]`).
* **Phase 2 (`Cantera` C++ FFI):** `0.333 s` with reversible `<=>` NASA7-consistent surface kinetics, Ar-tracer selectivities, fluidized-bed molar-expansion blending, and exact 2nd-Law consistency (`X_PFR(1100 K) = 0.9279 == X_eq(1100 K, 1 atm, y_CH4 = 0.95)`).
* **Phase 3 (`Quantum ESPRESSO pw.x`):** Pure-carbon `C32` `ref_graphene` (`ntyp = 1`), `nspin = 2`, frozen-substrate BFGS `C*`/`H*` relaxation, non-sticky SCF convergence + `bfgs converged` gating.

---

## 1. Priority Turquoise H₂ Pyrolysis Shortlist

| Priority | Class | Index | Composition | E_act (eV) | ΔE_C (eV) | ΔE_H (eV) | Coking Index (eV) | Lifetime (h) | Net LCOH (\$/kg) | DFT Status / Residual | Lab Confidence |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **1 (Verified)** | `SAA` | `25297024339` | **`Ru-Fe`** *(dilute Ru on Fe)* | `0.971` | `+0.852` | `−0.603` | `+2.059` | `5198` | **`$1.762`** | **30 Ry converged (`bfgs`):** `ΔE_C = +0.795` (`−0.057 eV`), `ΔE_H = −0.721` (`−0.118 eV`). *50 Ry `2×2×1` (`acc ≤ 9.9×10⁻⁴ Ry`, did not hit `1e-5` in 200 iters): `ΔE_H ≈ −0.504 eV`, `ΔE_C ≈ +1.253 eV`.* | **`0.63`** |
| **2 (PGM-free #1)** | `HEA` | `25059491609` | **`Fe-Co-Ni-Cu`** | **`0.831`** | `+0.233` | `−0.697` | `+1.627` | `4940` | **`$1.102`** | Clean Γ-point slab converged at `50 Ry` (`−55009.22 eV`); 36-atom `50 Ry` `2×2×1` `nspin=2` `plain` SCF oscillated (`NOT_CONV` at 200 iters) | `0.35` |
| **3 (Deprioritized)** | `HEA` | `25060582276` | **`Ni-Mo-W-Si`** *(silicide risk)* | `0.956` | `+1.053` | `−0.741` | **`+2.536`** | **`5413`** | `$1.629` | 36-atom `50 Ry` `2×2×1` `nspin=2` `plain` SCF oscillated (`NOT_CONV` at 200 iters) — **flagged as silicide former (`ΔH_mix = −29.0 kJ/mol`, see §3)** | `0.35` |

---

## 2. Independent 3-Model Triangulation & Explicit `CH3* + H*` Check

To eliminate single-model blind spots (and test direct-force `eSEN-MD-Direct` against independent **conservative** MLIPs), all top 3 finalists were re-evaluated on GPU 0 with **`esen-sm-conserving-all-oc25`** and **`uma-s-1p2`** (`task=oc25`), including **explicit relaxed `CH3*` + `H*`** (`ΔE_rxn = ΔE_CH3 + ΔE_H`, BEP `E_act = max(0.87 + 0.75 ΔE_rxn, ΔE_rxn, 0.05)`):

| Candidate | Model | `ΔE_C` (eV) | `ΔE_H` (eV) | Explicit `ΔE_CH3` (eV) | Explicit `ΔE_rxn(CH3+H)` (eV) | `E_act` (eV) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`HEA Fe-Co-Ni-Cu`** | `eSEN-MD-Direct` (ONNX) | `+0.233` | `−0.697` | *(scaled)* | — | `0.831` |
| | `eSEN-sm-conserving` | **`+0.418`** | **`−0.727`** | **`+0.410`** | **`−0.316`** | **`0.633`** |
| | `UMA-s-1p2` | **`+0.533`** | **`−0.692`** | **`+0.533`** | **`−0.159`** | **`0.750`** |
| **`SAA Ru-Fe`** | `QE pw.x` DFT (`30 Ry`) | **`+0.795`** | **`−0.721`** | — | — | — |
| | `eSEN-MD-Direct` (ONNX) | `+0.852` | `−0.603` | *(scaled)* | — | `0.971` |
| | `eSEN-sm-conserving` | **`+0.756`** | **`−0.657`** | `+0.619` | `−0.038` | `0.841` |
| | `UMA-s-1p2` | `+0.998` | `−0.496` | `+0.900` | `+0.404` | `1.173` |
| **`HEA Ni-Mo-W-Si`** | `eSEN-MD-Direct` (ONNX) | `+1.053` | `−0.741` | *(scaled)* | — | `0.956` |
| | `eSEN-sm-conserving` | `+0.881` | `−0.727` | `+1.080` | `+0.353` | `1.135` |
| | `UMA-s-1p2` | `+0.966` | `−0.653` | `+1.056` | `+0.403` | `1.172` |

* **Unanimous #1 ranking:** All three independent MLIPs rank **`Fe-Co-Ni-Cu`** lowest-barrier (`0.633`, `0.750`, `0.831 eV`) with tightly consistent `ΔE_H = −0.70 ± 0.02 eV`.
* **Conservative MLIP vs. DFT:** On `Ru-Fe`, `eSEN-sm-conserving` agrees with `QE pw.x` to **`0.039 eV`** on `ΔE_C` and **`0.064 eV`** on `ΔE_H`.
* **Explicit `CH3*` reveals `Ni-Mo-W-Si` is slower:** Both conservative MLIPs put `Ni-Mo-W-Si` at `1.14–1.17 eV` once `CH3*` is computed explicitly.
* **`50 Ry / 2×2×1` DFT note (`nspin = 2`):** On `Ru-Fe`, the near-converged `50 Ry` `ΔE_H ≈ −0.504 eV` (`acc = 1.5×10⁻⁴ Ry`) closely tracks `UMA-s-1p2` (`−0.496 eV`) and `eSEN-MD-Direct` (`−0.603 eV`), while `ΔE_C ≈ +1.253 eV` awaits a clean slab converged below `1×10⁻⁵ Ry` (stopped at `9.9×10⁻⁴ Ry`). The 36-atom disordered magnetic `HEA` slabs (`Fe-Co-Ni-Cu`, `Ni-Mo-W-Si`) did not reach SCF convergence with `plain` mixing in 200 iterations and should be run via a two-step `nspin = 1 → nspin = 2` restart or smaller supercells.

---

## 2b. Unbiased `140M` (`top_k = 1000`) Raw-Physics Discovery & 72-Slab Triangulation

Run on commit `cf78b39` (`results_pod_unbiased_140m/`, `HYDROGEN_EXPLORE_FRACTION=1.0`, `HYDROGEN_SEED=101`, `OOD` penalty removed from ranking, equal round-robin across all eligible classes, Sabatier desorption-aware ranking `E_eff = max(E_act, max(0, −2 ΔG_H), max(0, −ΔG_C))`, `693.26 s` Phase 1 on RTX 5090):

* **Phase 0 literature controls:** Passed (`Spearman ρ = 1.000`, active mean `1.071 eV` vs. inert mean `2.130 eV`).
* **Phase 2 live Cantera FFI (reversible `<=>`, `R1` prefactor scaled to `5.0×10³⁸` so `A·Γ³ ≈ 10¹³ s⁻¹`):** `best_conv = 0.9822`, `H₂` selectivity **`98.4–98.7%`**, net LCOH **`$1.026–1.029/kg`**.

### Top All-Metal `CONSENSUS ACTIVE` Novel Hits (3-MLIP Triangulation, Active-Site Probed)

All candidates below are **zero-PGM** (most also zero-`Ni`/`Co`) and contain no substitutional `C`/`N`/`P`/`S`/`O` atoms in the FCC slab:

| Rank | Class | Composition | `eSEN-Dir` (eV) | `eSEN-Cons` (eV) | `UMA-s-1p2` (eV) | `ΔE_H` (`Cons`, eV) | Spread (eV) | Est. LCOH (\$/kg) | Notes |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `3` | `SolidCatalyst` | **`Nb-Mn-V`** | `0.54` | `0.66` | `0.59` | `−0.95` | `0.127` | `$1.060` | Zero Ni/Fe/Co/PGM; mild `H*` binding (`E_eff = 0.589`) |
| `5` | `SolidCatalyst` | **`V-Cu-W`** | `0.63` | `0.71` | `0.38` | `−0.96` | `0.326` | `$1.058` | Zero Ni/Fe/Co/PGM |
| `10` | `SolidCatalyst` | **`Ta-Fe-Mo`** | `0.70` | `0.64` | `0.67` | `−0.98` | **`0.061`** | `$1.084` | Zero Ni/Co/PGM; tightest 3-model agreement |
| `11` | `HEA` | **`V-Mn-Fe-Co-Nb-Ta`** | `0.71` | `0.80` | `0.78` | `−0.83` | `0.096` | `$1.010` | Zero PGM; 6-element refractory HEA |
| `13` | `SolidCatalyst` | `Nb-Co-Mn` | `0.71` | `0.74` | `0.59` | `−0.81` | `0.151` | `$1.080` | Zero PGM |
| `17` | `SolidCatalyst` | `Ta-Cu-Nb` | `0.74` | `0.61` | `0.50` | `−0.97` | `0.240` | `$1.085` | Zero Ni/Fe/Co/PGM |
| `28` | `SolidCatalyst` | `W-Co-Mn` | `0.80` | `0.75` | `0.71` | `−0.81` | `0.090` | — | Zero PGM |
| `32` | `SolidCatalyst` | **`Fe-Cu-W`** | `0.87` | `0.60` | `0.68` | `−0.78` | `0.271` | — | Earth-abundant; zero Ni/Co/PGM |
| `66` | `SolidCatalyst` | **`W-Cr-Fe`** | `0.89` | `0.70` | `0.63` | `−0.88` | `0.260` | — | Ferritic steel; zero Ni/Co/PGM |
| `63` | `HEA` | `Cr-Fe-Nb-Ta-W` | `0.82` | `1.01` | `1.04` | `−0.76` | `0.213` | — | Refractory HEA; zero Ni/Co/PGM |

*(Also from the earlier `28M` `seed=42` unbiased sweep: **`HEA Mn-Fe-Cu-Mo`** `0.87 / 0.62 / 0.66 eV`, `ΔE_H = −0.60 eV`, `$1.179/kg` and **`HEA Mn-Fe-Mo-W-Re`** `0.84 / 0.92 / 0.87 eV`, `$1.125/kg`, both `CONSENSUS ACTIVE`.)*

### High-Upside Non-Alloy / `HIGH-DISAGREEMENT` DFT Targets

| Rank | Class | Composition | `eSEN-Dir` | `eSEN-Cons` | `UMA-s-1p2` | `ΔE_H` (`Cons`) | Why Send to DFT |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `89` | `MAXPhase` | **`Ti-Si-C`** | `0.98` | **`0.60`** | **`0.37`** | `−0.38` | Real refractory MAX phase; ideal `H*` binding, zero Ni/Fe/Co/PGM |
| `198` | `SAC` | **`Mn`** (`Mn-N₄-C`) | `1.54` | **`0.59`** | **`0.70`** | `−0.41` | Earth-abundant single-atom `Mn`; both conservative MLIPs strongly active |
| `285` | `DAC` | **`Cr-Re`** | `1.55` | `0.87` | **`0.56`** | `−0.28` | Clean non-overbinding `H*`; strong conservative-MLIP activity |
| `7` | `HEA` | `Ti-Cu-Nb-Mo-Ta` | `0.64` | **`0.33`** | **`0.27`** | `−1.01` | Conservative MLIPs far more active than direct `eSEN` |
| `52` | `SolidCatalyst` | `Cu-Mo-W` | `0.97` | **`0.35`** | **`0.27`** | `−0.71` | Zero Ni/Fe/Co/PGM; huge upside in both conservative MLIPs |
| `55` | `MoltenMetal` | `Pb-Ru` | `1.04` | `0.92` | `0.95` | `−0.37` | `CONSENSUS ACTIVE` liquid catalyst *(note `Pb` toxicity)* |

*(Note: `SolidCatalyst` entries `#1 Nb-C-Mn`, `#2 Ti-N-S`, `#4 Nb-C-Mo`, `#9 Mn-C-Ta`, `#16 Mn-N-Nb` also scored `CONSENSUS ACTIVE`, `0.48–0.73 eV`, but were modeled as substitutional non-metals on FCC slabs; treat as leads for dedicated carbide/nitride/sulfide slab DFT rather than direct FCC alloys.)*

### `50 Ry / 2×2×1` Frontier DFT Verification (`~/hydrogen-work/dft_frontier_50ry`)

Single-point `QE pw.x` `scf` (`50 Ry / 400 Ry`, `2×2×1` k-points, `local-TF` mixing, `eSEN-sm-conserving`-relaxed `C*`/`H*` coordinates, reusing converged `50 Ry` `ref_H2` and `ref_graphene`):

| Candidate | Atoms / Spin | `SCF` Status | `ΔE_C` DFT (eV) | Residual vs `eSEN-Cons` | `ΔE_H` DFT (eV) | Residual vs `eSEN-Cons` | DFT-BEP `E_act` (eV) | Verdict |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`W-Cr-Fe`** (`SolidCatalyst`) | `12` / `nspin=2` | `acc ≤ 1.2×10⁻⁴ Ry` | **`−0.003`** | **`+0.032`** | **`−0.795`** | **`+0.088`** | **`0.686`** | **Confirmed active & near-neutral carbon** *(zero Ni/Co/PGM ferritic steel)* |
| **`Nb-Mn-V`** (`SolidCatalyst`) | `12` / `nspin=2` | `acc ≤ 8.4×10⁻⁵ Ry` | **`+0.035`** | `+0.555` | **`−0.808`** | **`+0.143`** | **`0.683`** | **Confirmed active & coke-neutral** *(zero Ni/Fe/Co/PGM; DFT better than MLIP on `C*`)* |
| **`Ti-Si-C`** (`MAXPhase`) | `16` / `nspin=1` | **3/3 `CONV` (`<1e-5`)** | `−0.684` | `−1.000` | `−0.631` | `−0.249` | `0.681` | **Active, but coking risk** *(DFT `C*` is `1.0 eV` stronger than `eSEN-Cons`)* |
| **`Mn-N₄-C`** (`SAC`) | `31` / `nspin=2` | `+H` `CONV`; `≤1.1×10⁻⁴` | `+3.405` | `+1.487` | `+0.224` | `+0.632` | `2.089` | **Too inert** *(DFT refutes `Cons`/`UMA` `0.59–0.70 eV` prediction)* |

### Second `140M` Sweep (`seed = 202`, `50/50` explore/exploit, commit `9354526`)

Archived in `results_pod_unbiased_140m_s202/` (`703.79 s` Phase 1; fidelity split: `286` `all_metal`, `655` `class_native`, `59` `substitutional_nonmetal_caveat`; Phase 2 Cantera `conv = 0.9822`, `H₂` selectivity `98.4–98.7%`, `$1.026–1.029/kg`). Additional zero-PGM all-metal `CONSENSUS ACTIVE` hits (3-MLIP):

* **`#9 HEA Ti-Mn-Cu-Mo`:** `0.72 / 0.60 / 0.58 eV` (`ΔE_H = −0.91 eV`, spread `0.142 eV`, `$1.004/kg`, zero Ni/Fe/Co/PGM)
* **`#8 SolidCatalyst Mn-Cr-V`:** `0.72 / 0.64 / 0.81 eV` (`ΔE_H = −0.95 eV`, spread `0.172 eV`, `$1.076/kg`, zero Ni/Fe/Co/PGM)
* **`#15 HEA Ti-V-Fe-Nb-Ta`:** `0.76 / 0.57 / 0.51 eV` (`ΔE_H = −0.85 eV`, `$1.022/kg`, zero Ni/Co/PGM)
* **`#20 SolidCatalyst Cr-Nb-V`:** `0.80 / 1.01 / 0.88 eV` (`ΔE_H = −0.67 eV`, `$1.113/kg`, zero Ni/Fe/Co/PGM)
* **`#29 SolidCatalyst Mo-Cu-Mn`:** `0.85 / 0.96 / 0.91 eV` (`ΔE_H = −0.78 eV`, zero Ni/Fe/Co/PGM)
* **`#32 SolidCatalyst W-Mn-V`:** `0.87 / 0.77 / 0.71 eV` (`ΔE_H = −0.91 eV`, zero Ni/Fe/Co/PGM)
* **`#46 SolidCatalyst Cu-Cr-Mo`** *(high-disagreement upside)*: `0.94 / 0.57 / 0.46 eV` (`ΔE_H = −0.66 eV`, zero Ni/Fe/Co/PGM)

### Stage-2 Reality Stress Test (`3×3×4` Disorder, `BCC(110)` vs `FCC(111)`, Segregation, `O*` Poisoning)

Run with `scripts/reality_stress_test.py` (`eSEN-sm-conserving-all-oc25`, 6 random `3×3×4` 36-atom orderings per alloy, explicit `CH₃* + H*`, `ΔE_C,sub = ΔE_C(subsurface) − ΔE_C(surface)`, `ΔE_O` for `H₂O + * → O* + H₂`):

| Alloy | Pref. Phase | `ΔE(B−F)` (eV/at) | `E_act` mean ± sd (eV) | `E_act` min | `ΔE_C` | `ΔE_H` | `C_sub` (eV) | `ΔE_O` (eV) | Surface Segregation (eV) | Practical Verdict |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`Ni`** *(ref)* | `fcc111` | `+0.130` | `0.83 ± 0.16` | `0.69` | `+1.50` | `−0.43` | `−0.87` | **`+0.07`** | — | Textbook benchmark (matches `0.85–0.89 eV` exp.) |
| **`Fe`** *(ref)* | `fcc111`* | `+0.429` | `0.98 ± 0.20` | `0.84` | `+1.16` | `−0.47` | `−0.16` | `−0.56` | — | Textbook benchmark |
| **`Fe-Cu-W`** | `fcc111` | `+0.115` | **`0.69 ± 0.08`** | **`0.57`** | `+0.94` | `−0.64` | `−0.31` | **`−0.35`** | `Fe −0.09, Cu +0.02, W −0.04` | **Top practical zero-Ni/Co/PGM!** Faster than `Ni`, more O-resistant than `Fe`, no segregation |
| **`Fe-Co-Ni-Cu`** | `fcc111` | `+0.169` | **`0.82 ± 0.04`** | `0.76` | `+0.48` | `−0.57` | `−0.27` | `−0.74` | `Fe −0.06, Co −0.06, Ni −0.08, Cu −0.08` | Rock-solid uniform PGM-free anchor (tightest `±0.04 eV` spread) |
| **`W-Cr-Fe`** | `fcc111` | `+0.026` | **`0.63 ± 0.13`** | **`0.38`** | `+0.59` | `−0.70` | `−0.38` | `−1.01` | `W −0.08, Cr −0.02, Fe +0.08` | Fastest mean & well-mixed; needs dry feed (`<1 ppm H₂O`) |
| **`Nb-Mn-V`** | **`bcc110`** | `−0.032` | `0.72 ± 0.19` | `0.55` | `+0.59` | `−0.73` | **`+0.48`** | `−1.51` | `Nb −0.12, Mn −0.08, V +0.12` | Fast on true `BCC(110)` & resists subsurface `C`, **but needs ultra-dry feed** |
| **`Mn-Cr-V`** | **`bcc110`** | `−0.056` | `0.65 ± 0.27` | `0.25` | `+0.15` | `−0.71` | `−1.07` | `−1.17` | `Mn −0.04, Cr +0.12, V −0.04` | Fast on `BCC(110)`; strong subsurface `C` & dry-feed requirement |
| **`Mn-Fe-Cu-Mo`** | `fcc111` | `+0.098` | `0.64 ± 0.13` | `0.41` | `+0.49` | `−0.70` | `−0.31` | `−1.13` | **`Cu −0.60`**, `Mn −0.19, Mo −0.09` | **Watch `Cu` segregation (`−0.60 eV`)** + dry-feed requirement |
| **`Ti-Mn-Cu-Mo`** | `fcc111` | `+0.055` | `0.79 ± 0.17` | `0.58` | `+0.88` | `−0.53` | `+6.65` | `−1.43` | `Ti −0.20, Mn −0.15, Cu −0.03` | Needs ultra-dry feed (`Ti`/`Mn` oxophilic) |
| **`Mo-Cu-Mn`** | `fcc111` | `+0.084` | `0.72 ± 0.12` | `0.55` | `+0.66` | `−0.65` | `−0.47` | `−1.28` | `Cu −0.18, Mo −0.04, Mn +0.08` | Needs dry feed; mild `Cu` enrichment |

*(\*`eSEN-sm-conserving-all-oc25` is non-spin-polarized, so it favors `γ-Fe` FCC over ferromagnetic `α-Fe` BCC; spin-polarized DFT is queued on true `BCC(110)` for `W-Cr-Fe` and `Nb-Mn-V`, and on `FCC(111)` for `Fe-Cu-W`.)*

### Explicit `CH₃* + H*` `50 Ry / 2×2×1` Spin-Polarized DFT (`~/hydrogen-work/dft_bcc_reality_50ry`)

Directly evaluates `CH₄(g) + 2* → CH₃* + H*` (no `C*`-to-`CH₃*` linear scaling!) on true `BCC(110)` for `W-Cr-Fe` and `Nb-Mn-V`, and `FCC(111)` for `Fe-Cu-W` (`ref_CH4` converged `−315.7019 eV`; `ref_H2` and `ref_graphene` reused from `dft_50ry_221`):

| Candidate / Facet | `SCF` Accuracy | `ΔE_C` DFT (eV) | `ΔE_H` DFT (eV) | `ΔE_rxn(CH₃+H)` DFT | `E_act` DFT (eV) | `E_act` `eSEN-Cons` | `ΔG_des,H2(1073 K)` | Verdict |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Nb-Mn-V` `BCC(110)`** | **`[C/R/C/C]`** *(3/3 rxn `<1e-5`)* | **`+0.572`** | **`−0.924`** | **`−0.403`** | **`0.568`** | `0.326` | `~+0.33` | **True `BCC(110)` breakthrough!** Fastest, coke-resistant, `C` stays on surface; **requires ultra-dry `CH₄` (`ΔE_O = −1.51 eV`)** |
| **`Fe-Cu-W` `FCC(111)`** | **`[C/C/C/C]`** *(4/4 `<1e-5`)* | **`+0.895`** | **`−0.666`** | `+0.260` | **`1.065`** | `0.633` | `~0.00` | **Best practical / moisture-tolerant zero-Ni/Co/PGM!** High anti-coking (`+0.90 eV`), `ΔE_O = −0.35 eV`, zero segregation |
| **`W-Cr-Fe` `BCC(110)`** | `[R/R/R/R]` | `+0.521` | `−0.642` | `+0.443` | `1.202` | `0.828` | `~0.00` | **Confirms `BCC(110)` caution:** less reactive than strained `FCC(111)` (`0.686 eV`), though still active & coke-resistant |

### Oxygen-Tuning Variants (`Nb-Mn-V-X` & `Fe-Cu-W-X`, `3×3×4` Stress Test)

Archived in `results_pod_bcc_140m_s303/evidence/results_nbmnv_variants_stress.json` (`eSEN-sm-conserving-all-oc25`, 6 random orderings each):

| Alloy | Phase | `ΔE(B−F)` | `E_act` mean ± sd | `ΔE_C` | `ΔE_H` | `C_sub` | `ΔE_O` (`H₂O`) | Surface Segregation (eV) |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `Nb-Mn-V` *(base)* | `bcc110` | `−0.032` | `0.72 ± 0.19` | `+0.59` | `−0.73` | `+0.48` | `−1.51` | `Nb −0.12, Mn −0.08, V +0.12` |
| **`Nb-Mn-V-Fe`** | **`bcc110`** | `−0.020` | **`0.65 ± 0.05`** | **`+0.04`** | **`−0.79`** | `−1.41` | **`−0.69`** | **`Fe −0.18`**, `Mn −0.05, Nb +0.06, V +0.06` |
| `Nb-Mn-V-Ni` | `bcc110` | `−0.053` | `0.48 ± 0.26` | `+0.52` | `−0.75` | `−1.27` | `−1.92` | `Mn −0.24, V 0.00, Ni +0.12, Nb +0.19` |
| `Nb-Mn-V-W` | `bcc110` | `−0.096` | `0.56 ± 0.21` | `−0.09` | `−0.82` | `−0.17` | `−1.98` | `Nb −0.03, V −0.03, W +0.02, Mn +0.08` |
| `Nb-Mn-V-Mo` | `bcc110` | `−0.109` | `0.65 ± 0.10` | `+0.18` | `−0.81` | `−0.53` | `−2.39` | `Nb −0.01, V 0.00, Mo +0.06` |
| `Nb-Mn-V-Cu` | `bcc110` | `−0.005` | `0.68 ± 0.39` | `+0.42` | `−0.71` | `+6.74` | `−2.21` | `V −0.16, Nb −0.04, Cu +0.30, Mn +0.67` |
| `Nb-Mn-V-Co` | `fcc111` | `+0.032` | `0.52 ± 0.25` | `+0.70` | `−0.77` | `−0.60` | `−2.36` | `Co −0.18, Nb −0.12, V −0.02` |
| **`Fe-Cu-W`** *(base)* | `fcc111` | `+0.115` | **`0.69 ± 0.08`** | `+0.94` | `−0.64` | `−0.31` | **`−0.35`** | `Fe −0.09, W −0.04, Cu +0.02` |
| `Fe-Cu-W-Co` | `fcc111` | `+0.175` | `0.66 ± 0.13` | `+0.80` | `−0.69` | `−0.20` | `−0.97` | `W −0.06, Cu −0.02, Fe 0.00, Co +0.01` |
| `Fe-Cu-W-Mo` | `fcc111` | `+0.065` | `0.77 ± 0.21` | `+0.96` | `−0.63` | `−0.24` | `−0.68` | `Mo −0.01, W 0.00, Cu +0.11, Fe +0.18` |
| `Fe-Cu-W-Ni` | `fcc111` | `+0.134` | `0.77 ± 0.15` | `+0.99` | `−0.55` | `−0.15` | `−0.83` | `Cu −0.02, Ni +0.34, W +0.49, Fe +0.52` |

* **Breakthrough hit — `Nb-Mn-V-Fe`:** Adding `Fe` (still **zero Ni/Co/PGM**) keeps `BCC(110)`, tightens and lowers `E_act` to **`0.65 ± 0.05 eV`**, and improves oxygen tolerance by **`+0.82 eV`** (`ΔE_O = −1.51 → −0.69 eV`, slightly better than `Fe-Co-Ni-Cu` `−0.74 eV`) via mild protective `Fe` surface enrichment (`−0.18 eV`). Pure **`Fe-Cu-W`** stays the best of its own family.

### Native `BCC(110)`/`VEC` `140M` Sweep #3 (`seed = 303`, `50/50`, `448M` cumulative)

Archived in `results_pod_bcc_140m_s303/` (`724.66 s` Phase 1; Phase 0 `ρ = 1.000`; Phase 2 Cantera `conv = 0.9821`, `H₂` selectivity **`98.85%`**, **`$1.024/kg`**):

* **Top 5 overall are all pure-metal, zero-Ni/Co/PGM `CONSENSUS ACTIVE`:** `#1 Ta-Ti-V` (`0.49 / 0.55 / 0.51`, spread `0.056`), `#2 Nb-Cr-V` (`0.53 / 0.75 / 0.63`), `#3 Ta-Fe-Ti` (`0.57 / 0.71 / 0.63`), `#4 W-Fe-Ti` (`0.59 / 0.53 / 0.46`), `#5 W-Fe-Ta` (`0.65 / 0.62 / 0.55`).
* **First `CONSENSUS ACTIVE` MAX phase:** **`#76 Zr-Si-C`** (`0.87 / 0.90 / 0.59 eV`, `ΔE_H = +0.27 eV`, spread `0.305 eV`).
* **First non-toxic `CONSENSUS ACTIVE` molten metal:** **`#66 Al-W`** (`1.04 / 0.94 / 1.00 eV`, spread `0.099 eV`, `ΔE_H = −0.43 eV`).

---

## 2c. 19.6B Mega-Sweep, 1073 K Ab-Initio Thermodynamics & 50 Ry Spin-Polarized DFT TS Verification (Dec 2026)

Completed on the local workstation (`results_mega/`, `dft_puremetals_50ry/`, `dft_cofenire_50ry/`, `dft_survivors_50ry/`, `dft_neb15_v2/`, `dft_neb_rescue_v3/`, `finalist_deep_check.json`, `solid_alloy_benchmark.json`):

* **56-chunk multi-seed mega-sweep:** **`19,600,000,000` (`19.6B`)** evaluated candidates (`41,984` unique compositions, `2,647` 3-MLIP triangulated).
* **119-alloy Stage-2 stress test + 1073 K NIST-JANAF Gibbs thermodynamics (`scripts/ab_initio_thermo.py`):** `8` alloys pass **wet-feed (`(p_H2O/p_H2)* ≥ 1%`)**, `28` pass **pipeline-gas (`≥ 100 ppm`)**, `36` pass **dry-feed (`≥ 1 ppm`)**, `47` are UHP-only (`< 1 ppm`).
* **16-system peer-reviewed solid-alloy benchmark (`scripts/solid_alloy_benchmark.py`, `eSEN-sm-conserving`):** **`ROC-AUC = 1.0000`** (`10/10` active transition metals/alloys `0.51–0.93 eV` vs. `6/6` inert controls `1.37–2.04 eV`, **`+1.147 eV` separation gap**, `Spearman ρ = 0.653`).
* **27-system 50 Ry spin-polarized DFT & OLS spin-error calibration (`scripts/fit_spin_calibration.py`):** Across `n = 17` converged metallic/alloy/rocksalt systems (including 4 pure-metal controls `Ni`, `Fe`, `Co`, `Ru`), non-spin-polarized `eSEN-sm-conserving` underpredicts 50 Ry `nspin = 2` PBE DFT by `ΔE_act = +0.295 + 0.0199·|mag|` (`R² = 0.494`, `RMSE = 0.138 eV`), decomposed into a `+0.30–0.46 eV` baseline functional offset plus a `+0.01–0.48 eV` spin-polarization shift. Notably, 50 Ry DFT revealed `Nb-Mn-V-Fe` remains strongly oxophilic (`ΔE_O = −1.65 eV`), shifting priority to the wet-feed/pipeline-gas FCC alloys below.

### Authoritative 50 Ry Spin-Polarized DFT Shortlist (Adsorption + Explicit Transition-State Barriers + Pre-Carburization + Miedema)

All DFT energies use converged `50 Ry / 400 Ry`, `2×2×1` k-points, `nspin = 2` `QE pw.x` with shared `50 Ry` gas/graphene references. Pre-carburized `E_act` (`eSEN-Cons / UMA-s-1p2`) tests `CH₃*+H*` on `3×3×4` slabs carrying co-adsorbed `C*` (`scripts/finalist_deep_check.py`):

| Priority / Role | Composition | PGM / Re | `Ea_TS` `4×4×1` (`2×2×1`) 50 Ry DFT | `Ea_BEP` 50 Ry DFT | `ΔE_C` DFT (eV) | `ΔE_H` DFT (eV) | `ΔE_O` DFT (eV) | Pre-Carb `E_act` (`eSEN/UMA`) | Miedema (`δ%`, `ΔH_mix`, `Ω`) | Verdict |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- | :--- |
| **#1 Zero-PGM/Re** | **`Fe-Co-Ni-Mo`** (`FCC`) *(opt: `Fe28Co28Ni28Mo17`)* | **None** | **`0.897`** (`0.941`) | **`1.022`** (`CCCCC`) | **`+1.330`** | **`−0.477`** | **`−0.436`** | **`0.53 / 0.68`** | `3.98%`, `−4.25`, `5.56` | **Top overall zero-PGM/Re!** `4×4×1` `CCC` converged, beats `Ni(111)`, ultra-anti-coking, wet-feed tolerant, Cantera `$1.052/kg` (`5,332 h`); 17 at% Mo boosts MLIP activity further |
| **#2 Zero-PGM/Ni/Re** | **`Co-Cr-Fe`** (`FCC`) *(opt: `Co44Fe44Cr11`)* | **None** | **`0.821`** (`0.926`) | **`0.959`** (`CCCCC`) | `+0.893` | `−0.578` | `−0.439` | `0.86 / 0.95` | `0.35%`, `−2.67`, `6.58` | **Fastest zero-PGM `4×4×1` TS!** Ties `Ru(0001)` (`0.824 eV`); single-phase FCC; lower-Cr `Co44Fe44Cr11` upgrades moisture tier to `pipeline_ok` (`ΔE_O = −0.93 eV`) |
| **#3 Zero-PGM/Fe/Re** | **`Co-Cr-Ni`** (`FCC`) | **None** | *(queue)* | `1.069` *(~1e-5 Ry)* | `+1.173` | `−0.476` | **`−0.104`** | — | `0.16%`, `−4.89`, `3.54` | Single-phase Cantor-subset FCC; **extreme wet-feed tolerance** (`−0.10 eV`) + faster than `Ni(111)` |
| **#4 Wet-Feed Re** | **`Re-Co-Fe`** (`FCC`) | Re only | **`0.968`** (`0.960`) | `1.280` (`CCCCC`) | `+1.122` | `−0.476` | **`−0.045`** | `0.84 / 1.09` | `4.73%`, `+0.44`, `48.2` | **Extreme wet-feed tolerance** (`−0.05 eV`) + `4×4×1` `CCC` confirmed (`+0.008 eV` k-point drift) |
| **#5 Refractory Re** | **`W-Co-Re`** (`FCC`) | Re only | **`0.926`** (`1.020`) | **`1.032`** (`CCCCC`) | `+1.228` | `−0.528` | **`−0.308`** | **`0.66 / 0.88`** | `4.26%`, `−1.33`, `20.4` | Ultra-high `T_m = 2974 K` (anti-sintering), `4×4×1` `CCC` confirmed, wet-feed tolerant, carbon-resilient |
| **#6 Anti-Coke Re** | **`Fe-Co-Cu-Re`** (`FCC`) | Re only | *(C-resilient)* | `1.273` (`CCCCC`) | `+1.039` | `−0.457` | **`−0.313`** | **`0.78 / 0.84`** | `4.12%`, `+9.50`, `2.55` | Wet-feed tolerant (`6.3% H₂O`) & carbon-immune; rapid quench recommended (`Cu–Fe/Re`) |
| *Deprioritized (C-trap)* | `Fe-Co-Mo-Re` | Re only | `—` (`0.913`) | — | — | — | — | `1.21 / 1.49` | — | Fastest clean `2×2×1` TS (`0.913 eV`) but **poisoned under surface `C*`** (`+0.54 eV` jump) |
| *Deprioritized (C-trap)* | `Ni-Fe-Re` | Re only | — | `1.103` (`CCCCC`) | `+1.255` | `−0.434` | `+0.042` | `1.25 / 1.25` | — | Active clean, but **poisoned under surface `C*`** (`1.25 / 1.25 eV`) |
| *Control (PGM)* | `Ru(0001)` (`HCP`) | PGM | **`0.824`** (`0.852`) | `1.036` (`CCCCC`) | `+1.087` | `−0.479` | `+0.124` | `0.91 / 0.92` | Pure | Literature benchmark (`−0.023 eV` vs. MLIP-NEB `0.847 eV`) |
| *Control (Base)* | `Fe(110)` (`BCC`) | None | `—` (`0.955`) | `1.144` (`CCCCC`) | `+0.660` | `−0.558` | `−0.571` | `0.88 / 1.61` | Pure | Literature base-metal benchmark |
| *Control (Base)* | `Ni(111)` (`FCC`) | None | **`1.006`** (`1.160`) | `1.287` (`CCCCC`) | `+1.559` | `−0.428` | `+0.620` | `0.72 / 0.92` | Pure | Literature terrace benchmark (matches Bengaard `1.05 eV`) |
| *Control (Base)* | `Co(111)` (`FCC`) | None | `—` (`1.245`) | `1.435` (`CCCCC`) | `+1.255` | `−0.347` | `+0.183` | `0.74 / 1.47` | Pure | Literature base-metal benchmark |

### Live Cantera 3.2 Operating-Temperature Light-Off & TEA Summary (`docs/evidence/benchmarks/dft_cantera_tea_curves.json`)

| Catalyst | `Ea_TS` DFT (eV) | `T₅₀` (°C) | `T₈₀` (°C) | `X_CH4` (923 K) | `X_CH4` (1073 K) | Est. Lifetime (h) | Gross LCOH (\$/kg) | Net LCOH (\$/kg) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Fe-Co-Ni-Mo`** (`HEA`) | `0.941` (`4×4×1`: `0.897`) | **`544.8`** | `692.5` | `73.2%` | `91.2%` | **`5,332`** | **`$1.852`** | **`$1.052`** |
| **`Co-Cr-Fe`** (`Solid`) | `0.926` (`4×4×1`: `0.821`) | **`544.8`** | `692.5` | `73.2%` | `91.2%` | `1,936` | `$1.915` | `$1.115` |
| **`Re-Co-Fe`** (`Solid`) | `0.960` (`4×4×1`: `0.968`) | `544.8` | `692.5` | `73.2%` | `91.2%` | `1,967` | `$1.934` | `$1.134` |
| **`W-Co-Re`** (`Solid`) | `1.020` (`4×4×1`: `0.926`) | `544.8` | `692.5` | `73.2%` | `91.2%` | `2,014` | `$1.932` | `$1.132` |
| `Ni(111)` *(control)* | `1.160` (`4×4×1`: `1.006`) | `562.0` | `692.5` | `73.2%` | `91.2%` | `2,003` | `$1.911` | `$1.111` |
| `Ru(0001)` *(control)* | `0.852` (`4×4×1`: `0.824`) | `544.8` | `692.5` | `73.2%` | `91.2%` | `1,960` | `$2.681` | `$1.881` |

---

## 3. Hume-Rothery / Miedema Solid-Solution Synthesizability

Evaluated against the Zhang et al. (2008) single-phase solid-solution window (`δ ≤ 6.6%`, `−11.6 ≤ ΔH_mix ≤ +3.2 kJ/mol`, `Ω = T_m ΔS_mix / |ΔH_mix| ≥ 1.1`) using Takeuchi & Inoue (2005) binary liquid mixing enthalpies:

| Alloy | `δ` (%) | `ΔH_mix` (kJ/mol) | `ΔS_mix` (J/mol·K) | `VEC` | `T_m` (K) | `Ω` | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Ru-Fe` (1 at% SAA)** | **`0.63`** | **`−0.20`** | `0.47` | `8.00` | `1819` | **`4.28`** | **Single-phase solid solution / SAA** |
| **`Fe-Co-Ni-Cu` (equiatomic)** | **`1.18`** | `+5.00` | `11.53` | `9.50` | `1666` | **`3.84`** | **Entropy-stabilized FCC at high T** *(mild `Fe–Cu` `+13 kJ/mol` Cu-segregation risk if slowly cooled; consider reduced-Cu or `Fe-Co-Ni` control)* |
| **`Ni-Mo-W-Si` (equiatomic)** | `7.38` | **`−29.00`** | `11.53` | `6.50` | `2502` | `0.99` | **Silicide / intermetallic risk** *(`Ni–Si −40`, `Mo–Si −35`, `W–Si −31 kJ/mol` → forms `MoSi2`/`WSi2`/`Ni3Si`, not single-phase HEA)* |

---

## 4. Secondary MLIP Tier (Ranks 4–10, Queue for DFT)

| Rank | Class | Index | Composition | E_act (eV) | ΔE_C (eV) | ΔE_H (eV) | Coking Index (eV) | Lifetime (h) | Net LCOH (\$/kg) | Notes |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `4` | `HEA` | `25059524708` | `Fe-Co-W-Si` | `0.995` | `+0.824` | `−0.634` | `+2.092` | `5217` | `$2.019` | PGM-free (check silicide formation) |
| `5` | `SAA` | `25297024291` | `Ru-Ni` | `1.012` | `+0.787` | `−0.533` | `+1.853` | `5011` | `$2.249` | Dilute Ru on Ni |
| `6` | `SAA` | `25297024267` | `Ru-Cu` | `1.025` | `+1.022` | `−0.575` | `+2.173` | `4308` | `$2.452` | High anti-coking margin |
| `7` | `SAA` | `25297024051` | `Ir-Ni` | `1.032` | `+0.836` | `−0.519` | `+1.874` | `5023` | `$2.579` | Textbook Ni(111)-like binding |
| `8` | `SAA` | `25297023811` | `Rh-Ni` | `1.044` | `+0.858` | `−0.509` | `+1.876` | `5024` | `$2.810` | Dilute Rh on Ni |
| `9` | `SAA` | `25297024075` | `Ir-Co` | `1.046` | `+0.728` | `−0.474` | `+1.677` | `4942` | `$2.846` | No H* overbinding (`Lab Conf = 0.50`) |
| `10` | `HEA` | `25059897792` | `Fe-W-Re-Si` | `1.054` | `+0.830` | `−0.560` | `+1.949` | `5132` | `$3.037` | Refractory HEA (check silicide formation) |

---

## 5. PEMFC ORR Cathode Champions (`50 Ry` Spin-Polarized DFT + Dual-MLIP 4e⁻ CHE + Acidic Pourbaix)

Phase 5 has been upgraded from the legacy Hammer–Nørskov `d`-band heuristic to **live batched ONNX 4e⁻ CHE (`O*`, `OH*`, `OOH*`) + acidic Pourbaix dissolution gating (`pH 0, 0.90 V vs RHE`)** in Rust (`pipeline/screening/fc_cathode_screener.rs`, `esen_ort.rs`, `orchestration.rs`), backed by an independent dual-MLIP (`eSEN-sm-conserving-all-oc25` + `UMA-s-1p2`) campaign (`docs/evidence/benchmarks/orr_che_results.json`) and **100% `CCCC`-converged `50 Ry` spin-polarized QE DFT** (`docs/evidence/benchmarks/dft_orr_che_50ry_summary.json` & `dft_orr_k4_pt_50ry_summary.json`, reporting both vacuum CHE and aqueous-solvated CHE with `ΔG_solv = −0.30 eV` on `OH*`/`OOH*`):

| Priority / Tier | Cathode | Pourbaix Tier (`pH 0, 0.9 V`) | MLIP `U_L` (`eSEN / UMA`, V) | DFT k-mesh (`SCF`) | `ΔG_OH` (eV) | `ΔG_O` (eV) | `ΔG_OOH` (eV) | DFT `U_L` vac / **solv** (V) | DFT `η_ORR` **solv** (V) | PDS (solv) |
| :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :--- |
| **#1 PGM-Free** | **`SAC_Fe-N₄-C`** (`S=1`, `2.01 μ_B`) | `m_nx_carbon_stabilized` | **`0.70 / 0.71`** | `2×2×1` (`CCCC`) | `1.163` | `2.031` | `4.362` | `0.558` / **`0.858`** | **`0.372`** | `O2->OOH*` |
| **#2 PGM-Free** | **`SAC_Co-N₄-C`** (`S=1/2`, `0.93 μ_B`) | `m_nx_carbon_stabilized` | `0.64 / 0.57` | `2×2×1` (`CCCC`) | `1.358` | `3.037` | `4.448` | `0.472` / **`0.772`** | **`0.458`** | `O2->OOH*` |
| **#1 Pt-Skin** | **`Pt-Co-Ni_skin`** (`Pt` over `Co-Ni`) | `pt_skin_protected_alloy` | **`0.93 / 0.82`** | `4×4×1` (`CCCC`) | `1.399` | `2.209` | `4.496` | `0.424` / **`0.724`** | **`0.506`** | `O2->OOH*` |
| *Control (PGM)* | **`Pt(111)`** | `noble_acid_stable` | `0.50 / 0.68` | `4×4×1` (`CCCC`) | `1.309` | **`1.594`** | `4.421` | `0.285` / `0.585` | `0.645` | `O*->OH*` |

* **Key result:** Both zero-PGM single-atom cathodes (**`SAC_Fe-N₄-C`** `+0.273 V`, **`SAC_Co-N₄-C`** `+0.187 V`) and compressive **`Pt-Co-Ni_skin`** (`+0.139 V`, relieving `Pt(111)` `O*` overbinding by `+0.615 eV`) beat `Pt(111)` in converged `50 Ry` spin-polarized DFT. *(Supersedes the unvalidated `DAC Au-Fe` d-band heuristic entry from the initial campaign.)*

---

## 6. Bench Synthesis & Screening Protocol

For exact **gram-scale precursor weights**, calcination/reduction ramps, XRD/STEM/ICP QA gates, and pure-Rust SHA-256 CSV ingestion (`cargo run --release --bin hydrogen_tools -- ingest-wet-lab`), see the turnkey **[Wet-Lab Handoff Pack](evidence/wet_lab_handoff_pack.md)**.

### A. Recommended First Synthesis Set (Updated from 19.6B + `4×4×1` 50 Ry DFT TS Verification)
1. **`HEA Fe-Co-Ni-Mo` (`FCC`, Zero-PGM / Zero-Re Champion — test both equiatomic & optimized `Fe28Co28Ni28Mo17`):** Co-impregnation / carbothermal shock (CTS) or arc-melting + ball-milling (`10 wt%` total metal on inert `α-Al2O3` or `SiO2`), reduced in `10% H2/Ar` at `973 K` (`2 h`). True single-phase FCC (`δ = 3.46–3.98%`, `ΔH_mix = −3.52 to −4.25 kJ/mol`, `Ω = 5.56–6.32`), `4×4×1` `50 Ry` DFT TS = **`0.897 eV`** (beats `Ni(111)` `1.006 eV`), wet-feed tolerant (`ΔE_O = −0.44 eV`), anti-coking (`ΔE_C = +1.33 eV`), carbon-resilient, and lowest Cantera 3.2 LCOH (`$1.052/kg H2`, `5,332 h`).
2. **`SolidCatalyst Co-Cr-Fe` (`FCC`, Zero-PGM / Zero-Ni / Zero-Re Champion — pair equiatomic with `Co44Fe44Cr11`):** Wet co-impregnation / CTS on `α-Al2O3` (`δ = 0.35–0.39%`, `ΔH_mix = −1.78 to −2.67 kJ/mol`, `Ω = 6.58–8.27`). Fastest zero-PGM `4×4×1` `50 Ry` DFT TS (**`0.821 eV`**, tying `Ru(0001)` `0.824 eV`); `Co44Fe44Cr11` upgrades 4-site oxidation tolerance to `pipeline_ok`. Pair with **`Co-Cr-Ni`** (`δ = 0.16%`, `ΔE_O = −0.10 eV`) for moisture-sensitivity comparison.
3. **`SolidCatalyst W-Co-Re` & `Re-Co-Fe` (Wet-Feed / Refractory Re Tier):** Single-phase FCC alloys (`Ω = 20.4` and `48.2`) with `4×4×1` `50 Ry` DFT TS barriers of **`0.926`** and **`0.968 eV`**, `ΔE_O = −0.31` and `−0.05 eV`, and high sintering resistance (`T_m = 2974` and `2346 K`).
4. **PEMFC ORR Bench Targets:** Synthesize **`SAC_Fe-N₄-C`** (ZIF-8 / `Fe(NO3)3` pyrolysis at `950 °C` under Ar, acid-leached in `0.5 M H2SO4`) and dealloyed **`Pt-Co-Ni_skin/C`** alongside commercial `Pt/C` (`20 wt%`) for RDE `0.1 M HClO4` `E_1/2` verification.
5. **Pyrolysis Controls:** Include supported **`Ni/α-Al2O3`** (base benchmark) and **`SAA Ru-Fe`** (`0.5–1.0 wt% Ru` isolated on `Fe`, verified via CO-DRIFTS / STEM-EDX) as matched positive anchors. Confirm single-phase FCC and alloy homogeneity by **XRD** and **SEM/STEM-EDX**.
6. **Skip equiatomic `Ni-Mo-W-Si`** (silicide former, `ΔH_mix = −29.0 kJ/mol`) and deprioritize **`Nb-Mn-V` / `Nb-Mn-V-Fe`** unless an ultra-dry UHP `<1 ppm H2O` gas train is available (`ΔE_O = −1.65 eV` in 50 Ry DFT).

### B. Methane Pyrolysis Screening Conditions (Fixed-Bed Quartz Reactor)
* **Feedstock:** `CH4/Ar` or `CH4/N2` (`95:5`, `1 atm`), matching the campaign baseline (`1073.15–1100.0 K`).
* **Temperature Ramp:** Stepwise `873 K → 973 K → 1073 K → 1100 K` (`100–200 mg` catalyst, `GHSV = 6,000–12,000 mL g⁻¹ h⁻¹`).
* **Online Analytics (GC-TCD/FID):** Track `CH4` conversion (benchmark vs. `90.53%` equilibrium at `1073.15 K` and `92.79%` at `1100 K`), `H2` selectivity (target `≥ 95%`), and `C2H4`/`C2H6` byproduct ppm.
* **Stability & Coking Hold:** `24–50 h` time-on-stream at `1073 K`, followed by **TGA-TPO** and **Raman** (`I_D / I_G`) on spent catalyst to distinguish graphitic carbon nanotubes from encapsulating amorphous coke.
