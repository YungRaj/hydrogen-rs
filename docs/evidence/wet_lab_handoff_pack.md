# Turnkey Wet-Lab Synthesis, Testing & Data-Ingestion Handoff Pack

Ready-to-execute bench specification for the **50 Ry spin-polarized DFT-verified zero-PGM turquoise hydrogen shortlist** (plus matched positive controls). Completing 3 calibration + 3 holdout reactor runs per catalyst and ingesting raw instrument CSVs via [`scripts/hydrogen_tools.rs`](../../scripts/hydrogen_tools.rs) (`cargo run --release --bin hydrogen_tools -- ingest-wet-lab`) satisfies the final experimental claim gate in [`pipeline/evidence/experimental_dataset.rs`](../../pipeline/evidence/experimental_dataset.rs).

---

## 1. Exact Precursor Batch Recipes (`1.00 g` Catalyst, `10 wt%` Total Metal on `α-Al₂O₃`)

Use high-purity (`≥99.9%`) metal precursors dissolved in deionized water (`5 mL` per `0.90 g` pre-calcined low-surface-area `α-Al₂O₃`, `5–15 m²/g`, calcined at `1173 K` for `4 h`), followed by incipient-wetness co-impregnation (or carbothermal shock / rapid-quenched arc-melt for HEA verification):

| Catalyst (Atomic Ratio) | Total Metal (`100 mg`) Composition | Precursor Salts (`mg` per `1.00 g` final catalyst) | Calcination (`Air`) | Reduction (`10% H₂/Ar`) | Feed Moisture Spec |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Fe-Co-Ni-Mo`** *(1:1:1:1, #1 Zero-PGM/Re)* | `20.8 mg Fe`, `21.9 mg Co`, `21.8 mg Ni`, `35.5 mg Mo` | `Fe(NO₃)₃·9H₂O`: **`150.5 mg`** · `Co(NO₃)₂·6H₂O`: **`108.2 mg`** · `Ni(NO₃)₂·6H₂O`: **`108.0 mg`** · `(NH₄)₆Mo₇O₂₄·4H₂O`: **`65.3 mg`** *(add citric acid 1.2:1 molar chelant to prevent MoO₃ precipitation)* | `773 K`, `4 h` (`2 K/min`) | `973 K`, `2 h` (`5 K/min`) | Pipeline / wet feed OK (`≤1% H₂O`) |
| **`Co-Cr-Fe`** *(1:1:1, #2 Zero-PGM/Ni/Re)* | `35.3 mg Co`, `31.2 mg Cr`, `33.5 mg Fe` | `Co(NO₃)₂·6H₂O`: **`174.4 mg`** · `Cr(NO₃)₃·9H₂O`: **`240.0 mg`** · `Fe(NO₃)₃·9H₂O`: **`242.4 mg`** | `773 K`, `4 h` (`2 K/min`) | `1023 K`, `2 h` (`5 K/min`) | Dried `CH₄` (`<10 ppm H₂O`, protects Cr) |
| **`Co-Cr-Ni`** *(1:1:1, #3 Wet-Feed Zero-Fe)* | `34.7 mg Co`, `30.7 mg Cr`, `34.6 mg Ni` | `Co(NO₃)₂·6H₂O`: **`171.4 mg`** · `Cr(NO₃)₃·9H₂O`: **`236.1 mg`** · `Ni(NO₃)₂·6H₂O`: **`171.5 mg`** | `773 K`, `4 h` (`2 K/min`) | `1023 K`, `2 h` (`5 K/min`) | Wet feed OK (`ΔE_O = −0.10 eV`) |
| **`Re-Co-Fe`** *(1:1:1, #4 Wet-Feed Re)* | `61.9 mg Re`, `19.6 mg Co`, `18.5 mg Fe` | `NH₄ReO₄`: **`89.2 mg`** · `Co(NO₃)₂·6H₂O`: **`96.8 mg`** · `Fe(NO₃)₃·9H₂O`: **`133.9 mg`** | `673 K`, `3 h` *(avoid Re₂O₇ volatilization >700 K)* | `923 K`, `2 h` (`5 K/min`) | Extreme wet feed OK (`ΔE_O = −0.05 eV`) |
| **`Ni/α-Al₂O₃`** *(Matched Positive Control)* | `100.0 mg Ni` | `Ni(NO₃)₂·6H₂O`: **`495.6 mg`** | `773 K`, `4 h` | `873 K`, `2 h` | Benchmark anchor (`X_eq` & TOS ref) |

---

## 2. Pre-Reaction Characterization QA Gates

Before loading into the pyrolysis reactor, each reduced catalyst batch must pass:
1. **Powder XRD:** Single-phase `FCC` reflection (`2θ ≈ 43–44° (111)` shifted smoothly by Vegard's law) with `<5%` secondary oxide or intermetallic peaks (`MoO₂`, `Cr₂O₃`, `σ`-phase).
2. **SEM-EDX / STEM-EDX Mapping:** Elemental composition within `±3 at%` of target stoichiometry and uniform multi-element overlap across `≥5` nanoparticles (`d ≈ 8–20 nm`).
3. **ICP-OES:** Actual total metal loading (`9.0–11.0 wt%`) for normalizing space-time yield (`mmol H₂ g⁻¹ h⁻¹`).

---

## 3. Fixed-Bed Quartz-Tube Pyrolysis SOP

* **Reactor:** Vertical quartz tube (`ID = 8–10 mm`), quartz wool bed, **`100 mg` catalyst** diluted `1:5` with inert SiC (`100–200 μm`) to eliminate radial/axial hot/cold spots, K-type thermocouple centered in bed.
* **Feed Gas:** `95% CH₄ / 5% Ar` (Ar internal tracer for exact molar-expansion conversion: `X = 1 − (y_CH4/y_Ar)/(y_CH4,0/y_Ar,0)`), `P = 1.0 atm`, `GHSV = 12,000 mL g⁻¹ h⁻¹` (`20 mL/min` total).
* **Protocol A — Light-Off Curve (Apparent `E_act` & `T₅₀`/`T₈₀`):**
  - Hold `45 min` at each step: `823 K (550 °C) → 873 K → 923 K → 973 K → 1023 K → 1073 K (800 °C) → 1123 K`.
  - Sample online **GC-TCD (`H₂`, `Ar`, `CH₄`) + GC-FID (`C₂H₄`, `C₂H₆`, `C₂H₂`)** every `10 min`.
  - Compare directly against the DFT-anchored Cantera 3.2 light-off curves (`examples/dft_cantera_tea_curves.rs`).
* **Protocol B — Time-on-Stream (TOS) Stability & Carbon Co-Product Audit:**
  - Fresh `100 mg` charge ramped to **`1073 K (800 °C)`**, held for **`24–50 h`** (or until `X_CH4` drops below `50%` of initial conversion or `ΔP > 0.5 bar`).
  - Post-run **TGA-TPO** (air, `10 K/min` to `1173 K`, mass yield `g_C / g_cat`), **Raman (`532 nm`, `I_D/I_G`)** to classify graphitic nanotubes (`I_D/I_G < 0.8`) vs. amorphous encapsulating coke (`I_D/I_G > 1.2`), and **spent XRD** to verify metallic vs. carbide phase retention.

---

## 4. Automated Ingestion & Readiness Gate Verification

Save each GC time-series CSV under `results/experimental/raw/` and ingest with SHA-256 verification:

```bash
cargo run --release --bin hydrogen_tools -- ingest-wet-lab \
  --raw-csv results/experimental/raw/feconimo_cal01.csv \
  --catalyst Fe-Co-Ni-Mo --reactor PBR --split calibration \
  --temp-k 1073.15 --conversion 0.84 --h2-sel 0.985 --c-sel 0.980 \
  --c-closure 0.992 --h-closure 0.995 --raman-id-ig 0.65 --tos-h 24.0 \
  --doi lab:run-2026-001

# Enforce repository experimental data contract
cargo test --test test_experimental_data_contract
```

Once `≥3` blinded `calibration` and `≥3` `holdout` replicates pass atom-balance closure (`0.95–1.05`) for each finalist, the catalyst graduates from computational prediction to experimentally validated evidence.
