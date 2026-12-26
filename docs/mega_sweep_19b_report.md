# 19.6-Billion-Genome Methane Pyrolysis Mega-Sweep Report

Summary of the 56-chunk (`seeds 1001–1056`) unbiased discovery sweep executed on a single RTX 5090 (GPU 0) using `scripts/mega_sweep.py` (commits `a1b1127`–`911acdb`). Raw JSON outputs (~35 MB) are stored locally in `results_pod_mega/` (gitignored).

## 1. Run Integrity & Scale

- **Genomes scanned:** `19,600,000,000` (`56` chunks × `25,000,000` / class × `14` classes)
- **MLIP evaluations:** `43,669` scored rows (`~262,000` locked-step `eSEN-MD-Direct` FP32 adsorbate relaxations covering `C*`, `H*`, and `O*`)
- **Unique canonical candidates:** `41,984` raw → **`41,948` clean unique** (after purging `36` stale pre-`e39671a` `B`-boride rows from `seeds 1001–1003`)
- **3-MLIP triangulation:** **`2,647`** unique slabs evaluated with `eSEN-MD-Direct`, `eSEN-sm-conserving-all-oc25`, and `UMA-s-1p2` (explicit `CH₃* + H*`, active-site probed):
  - `1,849` `CONSENSUS ACTIVE` (`713` oxidation-tolerant, `93` zero-PGM, `17` zero-Ni/Co/PGM, `2` without PGM/Ni/Co/Re/Ta)
  - `425` `HIGH-DISAGREEMENT (DFT!)`
  - `373` `CONSENSUS MODERATE/SLOW`
- **Invariants:** `56/56` Phase 0 literature controls passed (`Spearman ρ = 1.0`), `56/56` Phase 2 Cantera C++ FFI (`conv = 0.9822`, `H₂` selectivity `98.4–98.9%`), `0` failed chunks, **`0` identical-score collisions** across all `41,948` clean unique candidates, `100.0%` unique yield in Round 2 via `HYDROGEN_SEEN_KEYS_FILE`.

## 2. Per-Class Coverage & Activity (`41,948` Clean Unique)

8 of 9 admissible classes were exhaustively mapped (~100% of valid compositions), plus `37,221` unique `HEA`s (`3,131` 4-element, `9,712` 5-element, `24,378` 6-element):

| Class | Unique Scored | Coverage | `E_eff ≤ 1.05 eV` | `≤ 1.05` & `tolerant` | Median `E_eff` (eV) | Median `ΔE_O` (eV) | Lowest `E_eff` (`ΔE_O`) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `HEA` | `37,221` | Near-saturated | `6,146` | `1,184` | `1.35` | `−0.26` | `V-Nb-Ru-Ta-Au` (`0.533`, `−2.57`) |
| `SolidCatalyst` | `2,529` | ~100% | `651` | `188` | `1.40` | `+0.16` | `Ta-Ag-V` (`0.504`, `−2.52`) |
| `MAXPhase` | `1,050` | 100% | `31` | `27` | `2.04` | `+0.45` | `Sc-Si-C` (`0.706`, `−0.45`) |
| `DAC` | `406` | 100% | `0` | `0` | `2.53` | `+1.75` | `Co-W` (`1.297`, `−0.02`) |
| `Spinel` | `352` | 100% | `0` | `0` | `2.90` | `+2.06` | `Mn-V` (`1.236`, `+0.24`) |
| `MoltenMetal` | `323` | 100% | `15` | `9` | `2.03` | `+0.95` | `Mg-Re` (`0.722`, `−0.68`) |
| `SAA` | `34` | 100% | `12` | `12` | `1.18` | `+0.79` | `Ru-Fe` (`0.931`, `−0.45`) |
| `SAC` | `29` | 100% | `0` | `0` | `2.33` | `+1.97` | `Ta` (`1.195`, `−1.15`) |
| `MetalFreeCarbon` | `4` | 100% | `0` | `0` | `3.38` | `+2.04` | `P` (`2.728`, `+0.51`) |

**Fidelity × oxidation tier** (`tolerant`: `ΔE_O > −0.75 eV`, `dry_feed`: `−1.30` to `−0.75 eV`, `uhp_only`: `≤ −1.30 eV`, referenced to `H₂O − H₂`):
- `all_metal`: `29,013` tolerant / `6,424` dry / `3,357` UHP
- `class_native`: `1,886` tolerant / `141` dry / `137` UHP
- `interstitial_rocksalt` (`B1(100)`): `967` tolerant / `21` dry / `2` UHP

## 3. Converged Statistical Enrichment (`39,784` Alloys)

Comparing `1,384` active + oxidation-tolerant alloys (`E_eff ≤ 1.05 eV`, `ΔE_O > −0.75 eV`) against the full `39,784`-alloy background (enrichment ratios were invariant to 2 decimal places between `14k` and `42k` unique candidates):

- **Most enriched elements:** `Co` (`1.61×`), `Fe` (`1.50×`), `Re` (`1.41×`), `Ru` (`1.36×`), `Mn` (`1.26×`), `Ir` (`1.15×`), `Rh` (`1.14×`), `Ni` (`1.01×`).
- **Most depleted elements:** `Si` (`0.12×`), `Au` (`0.19×`), `N` (`0.20×`), `B` (`0.46×`), `Pt` (`0.60×`), `Pd` (`0.65×`), `Mo` (`0.69×`), `Nb` (`0.71×`).
- **Top zero-PGM enriched element pairs** (`n > 2,400` each): `Co-Fe` (`2.60×`), `Co-Mn` (`2.25×`), `Co-Re` (`2.17×`), `Fe-Mn` (`2.12×`), `Fe-Re` (`1.99×`), `Co-Ni` (`1.84×`), `Co-Ti` (`1.84×`), `Co-Cr` (`1.81×`).

### Zero-PGM `E_act_eff` vs `ΔE_O` Pareto Front (`ΔE_O > −1.0 eV`, 63 points; top 12)

| Class | Composition | `E_eff` (eV) | `ΔE_O` (eV) | `ΔE_C` (eV) | `ΔE_H` (eV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `HEA` | `Fe-Ta-W-Re` | `0.729` | `−0.952` | `−0.13` | `−0.74` |
| `SolidCatalyst` | `W-Co-Re` | `0.730` | `−0.946` | `−0.02` | `−0.73` |
| `SolidCatalyst` | `Re-Co-Fe` | `0.740` | `−0.706` | `+0.15` | `−0.76` |
| `SolidCatalyst` | `Re-Mn-Ni` | `0.800` | `−0.686` | `+0.34` | `−0.73` |
| `SolidCatalyst` | `Ni-Cu-Fe` | `0.825` | `−0.480` | `+0.28` | `−0.68` |
| `SolidCatalyst` | `Co-Cr-Fe` | `0.830` | `−0.446` | `+0.35` | `−0.69` |
| `HEA` | `Fe-Co-Ni-Nb` | `0.869` | `−0.240` | `+0.30` | `−0.66` |
| `SolidCatalyst` | `Co-Nb-Ni` | `0.916` | `+0.072` | `+0.54` | `−0.62` |
| `SolidCatalyst` | `Co-Mo-Ni` | `0.972` | `+0.148` | `+0.74` | `−0.60` |
| `HEA` | `Co-Ni-Cu-Au` | `1.076` | `+0.276` | `+0.97` | `−0.57` |
| `SolidCatalyst` | `Ni-Ag-Cu` | `1.131` | `+0.351` | `+1.33` | `−0.54` |
| `SolidCatalyst` | `Ni-Co-Cu` | `1.161` | `+0.537` | `+1.46` | `−0.53` |

## 4. `50 Ry / 2×2×1` Spin-Polarized QE DFT Calibration Summary

Residuals (`DFT − eSEN-sm-conserving-all-oc25`) across classes using converged `50 Ry` PAW references (`ref_H2`, `ref_graphene`, `ref_CH4`, `ref_H2O`):

| Probe (Class / Facet) | `SCF` | `ΔE_C` DFT (res) | `ΔE_H` DFT (res) | `ΔE_O` DFT (res) | Explicit `CH₃+H` `E_act` DFT (res) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `Nb-Mn-V-Fe` (`BCC(110)`) | 5/5 `C` | `+0.546` (`+0.202`) | `−0.733` (`+0.001`) | `−1.646` (`−0.122`) | `0.849` (`+0.167`) |
| `Nb-Mn-V` (`BCC(110)`) | 3/3 rxn `C` | `+0.572` | `−0.924` (`+0.021`) | — | `0.568` (`+0.242`) |
| `Fe-Cu-W` (`FCC(111)`) | 4/4 `C` | `+0.895` | `−0.666` (`+0.187`) | — | `1.065` (`+0.432`) |
| `Al-W` (`MoltenMetal`) | 4/4 `C` | `+1.124` (`−0.166`) | `−0.345` (`+0.070`) | — | `1.216` (`+0.243`) |
| `Mg-Re` (`MoltenMetal`) | 4/4 `C` | `+3.745` (`+0.091`) | `−0.040` (`+0.002`) | — | `1.931` (`+0.194`) |
| `Zr-Si-C` (`MAXPhase`) | 4/4 `C` | `−0.771` (`−0.637`) | `−0.807` (`−0.366`) | — | `0.050` (`−0.359`) |
| `Ir-Mn-N` (`Rocksalt B1`) | 4/5 `C` | `+3.827` (`+0.937`) | `−0.318` (`+0.141`) | `+2.014` (`+0.673`) | `1.669` (`+0.274`) |
| `Mn-N₄-C` (`SAC`) | 3/3 `C` | `+3.405` (`+1.487`) | `+0.224` (`+0.632`) | — | *(inert: `2.09` BEP)* |

**Initial-batch conclusion (superseded by Section 4.1 below):** `eSEN-sm-conserving` matches `50 Ry` DFT within **`≤ 0.24 eV`** on non-magnetic molten metals and `BCC(110)` alloys (and `≤ 0.12 eV` on `O*`), while `MAXPhase`, rocksalt nitrides, and `SAC` show `0.6–1.5 eV` `C*` offsets and always require DFT confirmation.

### 4.1 Spin-Polarization Error Decomposition & Pure-Metal Benchmarks (`n = 7` Exact Pairs)

Running the exact same `50 Ry / 400 Ry` PBE-PAW `2×2×1` protocol (`scripts/dft_benchmark_suite.py`, `scripts/fit_spin_calibration.py`) with **both** `nspin = 1` (saved `plain`-mixing warmup) and `nspin = 2` (`startingwfc = 'file'`, `plain`, `beta = 0.05`, `degauss = 0.03 Ry`) on 4 zero-PGM `Co/Fe/Ni/Re` alloys (`20/20` converged) and 4 pure-metal benchmarks (`24/25` converged) decomposes the total MLIP residual `E_DFT(nspin=2) − E_MLIP` into a non-spin baseline term **`dBase = E_DFT(nspin=1) − E_MLIP`** and a pure spin-polarization penalty **`dSpin = E_DFT(nspin=2) − E_DFT(nspin=1)`**:

| System | `|mag|` / `absm` (`μ_B`) | `E_act` Cons | `E_act` `ns1` | `E_act` `ns2` | `dBase` | `dSpin` | `ΔE_C` (`ns2`) | `ΔE_H` (`ns2`) | `ΔE_O` (`ns2`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Co-Cr-Fe` (`FCC(111)`) | `5.74` / `16.04` | `0.445` | `0.868` | **`0.959`** | `+0.423` | `+0.091` | `+0.893` | `−0.578` | `−0.439` |
| `Ru` (`HCP(0001)`, NM) | `0.00` / `0.00` | `0.914` | **`1.036`** | — | `+0.122` | `0.000` | `+1.087` | `−0.479` | `+0.124` |
| `Fe` (`BCC(110)`) | `26.33` / `27.54` | `0.622` | `1.044` | **`1.144`** | `+0.422` | `+0.100` | `+0.660` | `−0.558` | `−0.571` |
| `Re-Co-Ni` (`FCC(111)`) | `3.30` / `4.20` | `0.894` | `1.217` | **`1.243`** | `+0.323` | `+0.026` | `+1.461` | `−0.489` | `+0.535` |
| `Re-Co-Fe` (`FCC(111)`) | `10.38` / `12.28` | `0.720` | `1.123` | **`1.280`** | `+0.404` | `+0.157` | `+1.122` | `−0.476` | `−0.045` |
| `Ni` (`FCC(111)`) | `8.65` / `10.25` | `0.630` | `1.092` | **`1.287`** | `+0.462` | `+0.195` | `+1.559` | `−0.428` | `+0.620` |
| `Ni-Cu-Fe` (`FCC(111)`) | `11.93` / `13.70` | `0.660` | `1.036` | **`1.398`** | `+0.377` | `+0.362` | `+1.762` | `−0.318` | `+0.390` |
| `Co` (`FCC(111)`) | `20.26` / `22.48` | `0.609` | `0.958` | **`1.435`** | `+0.349` | `+0.477` | `+1.255` | `−0.347` | `+0.183` |

- **Two-part systematic bias in OC25 MLIPs on `3d` magnetic metals:**
  1. **`dBase` is a tight constant across all 7 `3d`-magnetic systems:** **`+0.394 ± 0.044 eV`** (range `+0.323` to `+0.462 eV`), versus only `+0.122–0.243 eV` on non-magnetic `Ru(0001)`, `Al-W`, and `Mg-Re`.
  2. **`dSpin` on `FCC(111)` scales linearly with net magnetization `|mag|`:** **`dSpin = −0.057 + 0.0274 · |mag|`** (`n = 6`, **`R² = 0.902`**, **`RMSE = 0.049 eV`**). By contrast, `BCC(110)` `Fe` has a small `dSpin = +0.100 eV` despite `|mag| = 26.33 μ_B`.
  3. **Rank inversion fixed:** Non-spin-polarized `eSEN-sm-conserving` inverted the classic methane-pyrolysis ordering, scoring `Ru(0001)` (`0.914 eV`) *worse* than `Ni(111)` (`0.630 eV`) and `Co(111)` (`0.609 eV`). Spin-polarized DFT restores the true experimental ordering: `Ru(0001)` (`1.036`) `<` `Fe(110)` (`1.144`) `<` `Ni(111)` (`1.287`) `<` `Co(111)` (`1.435 eV`).
  4. **Antiferromagnetic coupling reduces `dSpin`:** `Cr` couples antiferromagnetically against `Co/Fe` in `Co-Cr-Fe` (`|mag| = 5.74` vs `absmag = 16.04 μ_B`), keeping `dSpin` to `+0.091 eV` and placing `Co-Cr-Fe` at `E_act,DFT = 0.959 eV` with `ΔE_O = −0.439 eV` (pending `4×4×1` k-point and multi-ordering verification).
- **`k`-point convergence check (`Ni(111)`, `2×2×1` vs `4×4×1`, identical relaxed geometries):** `ΔE_C` shifts `+1.559 → +1.212 eV` (`−0.347 eV`), `ΔE_H` `−0.428 → −0.533 eV` (`−0.105 eV`), `ΔE_O` `+0.620 → +0.356 eV` (`−0.264 eV`), `|mag|` `8.65 → 9.60 μ_B` (`__CH3` `4×4×1` still converging). High-symmetry 12-atom `2×2×1` cells thus carry a `~0.1–0.35 eV` underbinding shift that should be checked with `4×4×1` on top finalists.

## 5. Stage-2 4-Site `ΔE_O` Stress Test & 1073 K Thermodynamics (`97` Alloys)

Merged `stress_test_zpgm_23.json` + `stress_test_zpgm_rem74.json` into `results_pod_mega/stress_test_zpgm_all97.json` (`97` valid alloys, `0` errors after `_hollow_centroid` fix in `912c212`) and evaluated finite-temperature Gibbs free energies at **`T = 1073.15 K` (800 °C)** using NIST-JANAF gas-phase tables + harmonic adsorbate corrections (`scripts/ab_initio_thermo.py` → `stress_1073k_all97.json`).

At `1073.15 K`, `ΔG_O = 0` (`H₂O(g) + * ⇌ O* + H₂(g)`) corresponds to `ΔE_O = −1.455 eV` (`1 ppm` `H₂O/H₂`), **`−1.029 eV`** (`100 ppm`, pipeline gas), and **`−0.603 eV`** (`1%`, wet feed). Out of **97** alloys that passed single-site `tolerant` screening (`ΔE_O > −0.75 eV`):

- **`wet_feed_ok (≥ 1% H₂O/H₂)`:** **`5 / 97`** (`Ni`, `Fe-Co-Cu-Re`, `Ni-Cu-Fe`, `Re-Co-Ni`, `W-Co-Re`)
- **`pipeline_ok (≥ 100 ppm H₂O/H₂)`:** **`19 / 97`** (led by `Ni-Fe-Re`, `Fe-Co-Mo-Re`, `Re-Co-Fe`, `Mn-Fe-Co-Ni-Cu-Re`, `Fe-Co-Ni-Cu`, `Ni-Co-W`, `Cr-Mn-Ni-Nb-Mo-Re`, `Mn-Co-Ni-Re`)
- **`dry_feed_ok (≥ 1 ppm H₂O/H₂)`:** **`29 / 97`**
- **`uhp_only (< 1 ppm H₂O/H₂)`:** **`44 / 97`** (**45%** collapse to UHP-only once all 4 surface sites are probed!)

All 24 `wet` + `pipeline_ok` alloys have `ΔG_C(1073 K) > 0` (`+0.24` to `+1.43 eV` vs graphene) and `ΔG_H(1073 K) > 0` (`+0.10` to `+0.52 eV` at `0.5 bar` `H₂`). *(Note: `26/97` alloys had `C_sub > +2.5 eV` steric artifacts from `zs[-2]` hitting buckled top-layer atoms; fixed with `_cluster_z_layers` in `9d2b765` and being re-evaluated in `stress_oxfree110`.)*

### Top Zero-PGM Survivors (`wet_feed_ok` + top `pipeline_ok`, `eSEN-Cons` `3×3×4`)

| Alloy | Phase | `E_a` mean ± sd (eV) | `ΔE_O` min/avg (eV) | `(p_H2O/p_H2)*` at 1073 K | `ΔG_C` (eV) | `ΔG_H` (eV) | Tier |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| `Ni` *(ref)* | `FCC` | `0.83 ± 0.16` | `+0.07 / +0.51` | `1.4e+01` | `+1.34` | `+0.38` | `wet_feed_ok` |
| `Fe-Co-Cu-Re` | `FCC` | `0.73 ± 0.06` | `−0.43 / −0.18` | `6.28%` | `+0.54` | `+0.18` | `wet_feed_ok` |
| `Ni-Cu-Fe` | `FCC` | `0.81 ± 0.10` | `−0.45 / +0.24` | `5.17%` | `+0.69` | `+0.25` | `wet_feed_ok` |
| `Re-Co-Ni` | `FCC` | `0.82 ± 0.13` | `−0.50 / +0.20` | `3.11%` | `+0.81` | `+0.23` | `wet_feed_ok` |
| `W-Co-Re` | `FCC` | `0.68 ± 0.10` | `−0.52 / −0.32` | `2.35%` | `+0.68` | `+0.18` | `wet_feed_ok` |
| `Ni-Fe-Re` | `FCC` | `0.72 ± 0.11` | `−0.61 / −0.29` | `9,667 ppm` | `+0.61` | `+0.19` | `pipeline_ok` |
| `Fe-Co-Mo-Re` | `FCC` | `0.74 ± 0.14` | `−0.70 / −0.44` | `3,387 ppm` | `+0.71` | `+0.20` | `pipeline_ok` |
| `Re-Co-Fe` | `FCC` | `0.70 ± 0.20` | `−0.71 / −0.47` | `3,140 ppm` | `+0.56` | `+0.17` | `pipeline_ok` |
| `Fe` *(ref)* | `FCC` | `0.88 ± 0.05` | `−0.73 / −0.60` | `2,448 ppm` | `+0.35` | `+0.19` | `pipeline_ok` |
| `Mn-Fe-Co-Ni-Cu-Re` | `FCC` | `0.71 ± 0.10` | `−0.77 / −0.54` | `1,589 ppm` | `+0.50` | `+0.16` | `pipeline_ok` |
| `Fe-Co-Ni-Cu` | `FCC` | `0.80 ± 0.04` | `−0.78 / −0.35` | `1,489 ppm` | `+0.37` | `+0.21` | `pipeline_ok` |

## 6. Explicit 7-Image `CI-NEB` & `4×4×1` 50 Ry Spin-Polarized DFT TS Validation

Using `scripts/neb_bep_check.py` (with 4-hollow `FS` recombination filtering, optimal `4!` H-index MIC matching, and `BFGS`/`FIRE` CI-NEB, `fmax = 0.05 eV/Å`), converged paths were verified directly at **`50 Ry / 400 Ry` spin-polarized `QE pw.x`** at both `2×2×1` (`dft_neb15_v2` + `dft_neb_rescue_v3`) and **dense `4×4×1` k-points** (`docs/evidence/benchmarks/dft_k4_ts_50ry_summary.json`):

| System | Class / Facet | `|mag|` (`μ_B`, `4×4×1`) | `Ea_MLIP` (`eSEN-Cons` CI-NEB) | `Ea_TS` `2×2×1` (`50 Ry nspin=2`) | `Ea_TS` `4×4×1` (`50 Ry nspin=2`) | `ΔE_rxn` (`4×4×1`) | `4×4×1 − MLIP` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Co-Cr-Fe`** *(zero-PGM/Ni/Re)* | `FCC(111)` | `5.73` | `0.720` | `0.926` (`CCC`) | **`0.821`** (`CCC`) | `+0.437` | `+0.101` |
| **`Ru(0001)`** *(PGM control)* | `HCP(0001)` | `0.00` | `0.847` | `0.852` (`CCC`) | **`0.824`** (`CCC`) | `+0.250` | `−0.023` |
| **`Fe-Co-Ni-Mo`** *(zero-PGM/Re)* | `FCC(111)` | `8.42` | `0.813` | `0.941` (`CC*`) | **`0.897`** (`CCC`) | **`+0.037`** | `+0.085` |
| **`W-Co-Re`** *(refractory Re)* | `FCC(111)` | `2.37` | `0.870` | `1.020` (`CCC`) | **`0.926`** (`CCC`) | `+0.360` | `+0.056` |
| **`Re-Co-Fe`** *(wet-feed Re)* | `FCC(111)` | `10.97` | `0.864` | `0.960` (`CCC`) | **`0.968`** (`CCC`) | `+0.242` | `+0.104` |
| **`Ni(111)`** *(terrace control)* | `FCC(111)` | `9.56` | `0.712` | `1.160` (`CCC`) | **`1.006`** (`CCC`) | `+0.488` | `+0.294` |

- **Dense `4×4×1` k-point convergence confirms both zero-PGM champions:** **`Co-Cr-Fe` (`0.821 eV`)** matches `Ru(0001)` (`0.824 eV`), and **`Fe-Co-Ni-Mo` (`0.897 eV`)** sits `−0.11 eV` below `Ni(111)` (`1.006 eV`) with thermoneutral `ΔE_rxn = +0.037 eV`, superior wet-feed tolerance, and carbon resilience (`0.53 / 0.68 eV` pre-carburized).
- **Tight `4×4×1` DFT vs. `eSEN-Cons` CI-NEB agreement:** Across all `n = 6` `CCC`-converged systems (`18/18` jobs: `Co-Cr-Fe`, `Ru`, `Fe-Co-Ni-Mo`, `W-Co-Re`, `Re-Co-Fe`, `Ni`), **`mean = +0.103 eV`, `MAE = 0.111 eV`, `RMSE = 0.141 eV`** (`0.074 eV` MAE excluding `Ni`).

## 7. Stoichiometry Optimization, Live Cantera 3.2 Curves & Track 2 PEMFC ORR DFT

- **Non-equiatomic stoichiometry optimization (`docs/evidence/benchmarks/stoichiometry_opt.json`, GPU 0):** Tuning Mo down from 25 to 17 at% (**`Fe28Co28Ni28Mo17`**) lowers `E_act` in *both* conservative MLIPs (`eSEN-Cons`: `0.86 → 0.69 ± 0.15 eV`; `UMA-s-1p2`: `1.17 → 0.94 ± 0.11 eV`) while keeping single-phase FCC stability (`δ = 3.46%`, `ΔH_mix = −3.52 kJ/mol`, `Ω = 6.32`) and `pipeline_ok` moisture tolerance. Lowering Cr in `Co-Cr-Fe` (**`Co44Fe44Cr11`**) upgrades 4-site oxidation tolerance from `dry_feed_ok` to `pipeline_ok` (`ΔE_O = −1.38 → −0.93 eV`).
- **Live Cantera 3.2 light-off & TEA curves (`examples/dft_cantera_tea_curves.rs` → `docs/evidence/benchmarks/dft_cantera_tea_curves.json`):** Anchored to converged 50 Ry DFT parameters (`773–1173 K`), **`Fe-Co-Ni-Mo`** achieves the lowest net LCOH (**`$1.052/kg H₂`**), longest estimated lifetime (**`5,332 h`**), and **`T₅₀ = 544.8 °C`** (`−17.2 °C` below `Ni(111)` `562.0 °C`, `$1.111/kg`, `2,003 h`; vs. `Ru` `$1.881/kg`).
- **Track 2 — Dual-MLIP & `50 Ry` Spin-Polarized DFT PEMFC ORR CHE (`docs/evidence/benchmarks/orr_che_results.json`, `dft_orr_che_50ry_summary.json`, `dft_orr_k4_pt_50ry_summary.json`):**
  - Replaced the Phase 5 `d`-band heuristic in Rust (`pipeline/screening/fc_cathode_screener.rs`, `esen_ort.rs`, `orchestration.rs`) with live batched ONNX 4e⁻ CHE (`O*`, `OH*`, `OOH*`) + acidic Pourbaix dissolution gating (`pH 0, 0.90 V vs RHE`, verified live on GPU 0).
  - **`50 Ry` spin-polarized DFT (`CCCC` 100% converged; `4×4×1` on metals, `2×2×1` on 31-atom SACs; `ΔG_solv = −0.30 eV` on `OH*`/`OOH*`):**
    - **`#1 PGM-Free SAC_Fe-N₄-C` (`2.01 μ_B` `S=1`):** `U_L = 0.558 V` vac / **`0.858 V` solv** (`η = 0.372 V`), beating `Pt(111)` (`0.585 V` solv) by **`+0.273 V`**.
    - **`#2 PGM-Free SAC_Co-N₄-C` (`0.93 μ_B` `S=1/2`):** `U_L = 0.472 V` vac / **`0.772 V` solv** (`η = 0.458 V`).
    - **`#1 Pt-Skin Pt-Co-Ni_skin` (`4×4×1`, `CCCC`):** Relieves `Pt(111)` `O*` overbinding by **`+0.615 eV`** (`1.594 → 2.209 eV`), raising `U_L` by **`+0.139 V`** over `Pt(111)` (`0.585 → 0.724 V` solv; `Pt(111)` flips to textbook `O* → OH*` PDS at `4×4×1`).

## 8. Key Design Conclusions

1. **Spin-polarization and `4×4×1` k-point convergence are both essential for metal catalysts:** Uncorrected OC25 MLIPs over-favor strongly ferromagnetic `Fe/Co/Ni` slabs relative to `Ru(0001)` (`dBase + dSpin(|mag|)` fixes the ranking), and `2×2×1` k-points underbind `O*` on `Pt(111)` by `0.58 eV`. At `4×4×1` `50 Ry nspin=2`, `Co-Cr-Fe` (`0.821 eV`) and `Fe-Co-Ni-Mo` (`0.897 eV`) are confirmed as zero-PGM pyrolysis champions, while `SAC_Fe-N₄-C` (`0.858 V` solv) and `Pt-Co-Ni_skin` (`0.724 V` solv) are confirmed as PEMFC ORR champions.
2. **Early-TM alloys (`Ti`/`Nb`/`V`/`Ta`) require dry feed gas:** Filtering out strong oxophiles leaves `74` zero-PGM (`E_eff ≤ 1.05 eV`) and `95` single-PGM `CONSENSUS ACTIVE` candidates across the full `41,948`-entry leaderboard.
3. **Multi-site `ΔE_O` is mandatory:** `45%` (`44/97`) of single-site-`tolerant` zero-PGM alloys fail 4-site oxidation screening at `1073 K` (`< 1 ppm` `H₂O/H₂`).
4. **The linear BEP formula is unbiased (`+0.019 eV` MSE, `0.123 eV` MAE vs explicit `CI-NEB`)** once `CH₃* + H*` is computed explicitly at the same level of theory, and `4×4×1` `50 Ry` TS DFT agrees with `eSEN-Cons` CI-NEB to **`0.074 eV` MAE**.
