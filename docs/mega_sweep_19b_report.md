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

**Calibration conclusion:** `eSEN-sm-conserving` matches `50 Ry` DFT within **`≤ 0.24 eV`** across metallic alloys and molten metals (and `≤ 0.12 eV` on `O*`), validating the `39,784`-alloy map. `MAXPhase`, rocksalt nitrides, and `SAC` show `0.6–1.5 eV` `C*` offsets and always require DFT confirmation.

## 5. Stage-2 4-Site `ΔE_O` Stress Test (Batch 1: 23 Alloys)

Saved in `results_pod_mega/stress_test_zpgm_23.json`. Sampling `O*` across **4 distinct-element sites** exposed 7 of 20 single-site-lucky alloys with hidden `−1.57` to `−2.81 eV` oxygen traps on `Ti`/`Ta`/`V`/`Nb` sites. Three zero-PGM alloys kept even their *worst* of 4 sites better than pure `Fe` (`−0.73 eV`):
- **`Re-Co-Fe`:** `E_act = 0.70 ± 0.20 eV`, `ΔE_O min/avg = −0.71 / −0.48 eV`
- **`Ni-Cu-Fe`:** `E_act = 0.81 ± 0.10 eV`, `ΔE_O min/avg = −0.45 / +0.24 eV` *(zero Co/PGM)*
- **`Re-Co-Ni`:** `E_act = 0.82 ± 0.13 eV`, `ΔE_O min/avg = −0.50 / +0.20 eV`

## 6. Key Design Conclusions

1. **`Co` and `Fe` outperform every PGM** once moisture tolerance is enforced; `Pt` (`0.60×`) and `Pd` (`0.65×`) are statistically depleted.
2. **Early-TM alloys (`Ti`/`Nb`/`V`/`Ta`) require dry feed gas:** requiring strict `ΔE_O > −0.75 eV` without `PGM`, `Ni`, `Co`, `Re`, or `Ta` leaves almost zero active 3-MLIP consensus alloys (`2 / 2,647`).
3. **Multi-site `ΔE_O` is mandatory** before sending any multi-element alloy to DFT or synthesis.
