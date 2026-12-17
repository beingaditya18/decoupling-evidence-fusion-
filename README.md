# Equicorrelation-Bound Evidence Pooling and Empirical Regime Boundaries for Conflict-Aware Fusion

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25322840.svg)](https://doi.org/10.5281/zenodo.25322840)

> **Decoupling Statistical Dependence from Semantic Contradiction in Evidence Fusion: Equicorrelation-Bound Pooling, Exact Conflict-Modulated Credal Hulls, and Regime Boundaries**

**Zenodo Release (V1):** [`10.5281/zenodo.25322840`](https://doi.org/10.5281/zenodo.25322840)

## Authors

- **Aditya Mandloi** *(First & Corresponding Author)* — School of Data Science and Forecasting, Devi Ahilya Vishwavidyalaya (DAVV), Indore, India ([`adityamandloi10@gmail.com`](mailto:adityamandloi10@gmail.com))
- **Ashok Kumar Gupta** — School of Data Science and Forecasting, Devi Ahilya Vishwavidyalaya (DAVV), Indore, India ([`ashok_kumarg@yahoo.com`](mailto:ashok_kumarg@yahoo.com))

## Repository Structure

```text
.
├── .github/workflows/
│   └── ci.yml                             # Automated GitHub Actions CI running unit tests on Python 3.11
├── scripts/
│   └── fetch_tabular_data.py              # Downloads 5 UCI datasets + UCI Occupancy Detection & verifies SHA-256 checksums
├── src/
│   ├── fusion_core.py                     # Stage 1 exact KKT pooling, Stage 2 CMCH (β=1 & B={0.85,1.15}), 28 baselines, Clopper–Pearson & Hoeffding–Bentkus UCBs
│   ├── run_all_experiments.py             # Tables 1–4, 6, ESM Tables S1–S5, 64-cell regime map (50 seeds/cell), 10^6 LTT verification, Figures 1–3
│   ├── run_tabular_benchmark.py           # Table 5 & ESM Table S6: 5 UCI datasets (symmetric & asymmetric c_FP=4) + UCI Occupancy Detection physical sensors
│   └── run_v3_revision_experiments.py     # v2.0.0 revision ablations (detector-free CMCH, G4–G6, HetSigma_R1, drifted satimage, chronological Occupancy)
├── tests/
│   ├── test_fusion_core.py                # Unit tests (KKT vs SLSQP, ρ̄=1 boundary, Cattaneo-2011 LP, splitting invariance, Tables 1–2, UCBs)
│   └── verify_manuscript_consistency.py   # Automated checker verifying every manuscript/ESM/Highlights figure & citation against JSON outputs
├── results/
│   ├── all_results.json                   # Executed deterministic outputs for all synthetic, stress-test, regime-map, and LTT experiments
│   ├── tabular_results.json               # Executed deterministic outputs for 5 UCI datasets + Occupancy sensors (30 seeds each, symmetric & asymmetric)
│   ├── v3_revision_results.json           # Executed deterministic outputs for v2.0.0 revision experiments
│   ├── tabular_manifest.json              # Dataset sources, licenses, sample counts, and SHA-256 checksums
│   └── figures/                           # 300-DPI publication figures (Figure1_Controlled_Binary.png, Figure2_K4_Asymmetric.png, Figure3_Regime_Map.png)
├── requirements.txt                       # Pinned Python dependencies
├── SHA256SUMS.txt                         # SHA-256 checksums for all tracked source files, scripts, workflows, and executed results
├── CITATION.cff                           # Citation metadata (includes Zenodo DOI)
├── .zenodo.json                           # Zenodo V1 release metadata
├── LICENSE                                # MIT License
└── .gitignore
```

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

*(On Windows PowerShell: `python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt`.)*

### 1. Run Unit Tests
Verifies exact KKT optimality against SLSQP, boundary $\bar{\rho} = 1$, Cattaneo-2011 LP, splitting invariance, Tables 1–2 analytical values, $\xi = \infty$ handling, and Clopper–Pearson / Hoeffding–Bentkus UCBs:

```bash
python3 tests/test_fusion_core.py
```

### 2. Reproduce All Synthetic Experiments, 64-Cell Regime Map & LTT Verification
Regenerates `results/all_results.json` and the 300-DPI figures in `results/figures/` (Tables 1–4, Table 6 for both R1 binary 0–1 and R2 asymmetric bounded loss on $10^6$ test points, ESM Tables S1–S5, and Figures 1–3):

```bash
python3 src/run_all_experiments.py
```

### 3. Reproduce Public UCI & Physical Sensor Benchmarks (Table 5 & ESM Table S6)
Downloads the 5 UCI datasets (`breast_cancer_wisconsin`, `ionosphere`, `spambase`, `satimage`, `waveform`) and UCI Occupancy Detection (`occupancy_sensors.npz`, UCI ID 357) into `tabular_data/`, verifies every `.npz` SHA-256 checksum against `results/tabular_manifest.json`, and runs the leakage-free 4-way split benchmark (30 seeds per dataset, symmetric 0–1 and asymmetric $c_{\text{FP}} = 4$ / multiclass asymmetric loss, with automated `y_test` permutation leakage checks):

```bash
python3 scripts/fetch_tabular_data.py
python3 src/run_tabular_benchmark.py
```

### 4. Reproduce Revision Experiments (v2.0.0)
Reproduces the detector-free CMCH ablations, assumption-breaking variants (G4–G6, `HetSigma_R1`), drifted $K = 6$ `satimage`, 4-sensor chronological Occupancy splits, Nadeau–Bengio tests, and Table S3 collapse rates into `results/v3_revision_results.json`:

```bash
python3 src/run_v3_revision_experiments.py
```

### 5. Verify Manuscript Consistency Against JSON Outputs
If you have the submission `.docx` files (`IJAR_Manuscript.docx`, `IJAR_ESM.docx`, `IJAR_Highlights.docx`) in `DOCX_DIR`:

```bash
IJAR_OUTPUT_DIR=/path/to/DOCX_DIR python3 tests/verify_manuscript_consistency.py
```

### 6. Verify Tracked File Checksums
```bash
sha256sum -c SHA256SUMS.txt
```

## Key Headline Findings (From `results/all_results.json` & `results/tabular_results.json`)
- **Stage 1 + Stage 2 Controlled Binary (50 seeds):** Stage 1 minimax pooling cuts echo-chamber AURC **4.1×** (`0.1636` Naive → `0.0397`); full Stage 1+2 `CMCH (β = 1)` cuts it **4.7×** (`0.0346`, matching validation-estimated $\hat{\mu}$ at `0.0345`).
- **Multiclass Asymmetric Loss ($K = 4$, R4):** `CMCH (β = 1)` achieves `0.1016` (validation-estimated $\hat{\mu}$: `0.1036`), outperforming `LogReg (ClusterFeat)` (`0.1113`), `GradedGate` (`0.1161`), and `Cattaneo-2011` (`0.1162`).
- **64-Cell Regime Map (50 seeds/cell):** `CMCH (β = 1)` achieves **27/64** Holm-significant wins overall (**11/32** under $c_{\text{FP}} = 4$) vs. **3/64** for `GradedGate` (**31/64** vs. **5/64** under BH-FDR; **35/64** TOST-equivalent within $\pm 0.005$).
- **LTT $10^6$-Point Population Risk ($\delta = 0.05$):** $\le 1/50$ (`2.0%`) population exceedance across all 15 R1 binary cells (Clopper–Pearson) and **0/50** (`0.0%`) across all 15 R2 asymmetric bounded-loss cells (Hoeffding–Bentkus).
- **Asymmetric UCI & Physical Occupancy Sensors:** `CMCH (β = 1)` beats `Cattaneo-2011` on **5/5** asymmetric UCI datasets and `Naive (sum)` on **3/5**, and beats `Cattaneo-2011` on **3/4** occupancy regimes and cuts asymmetric risk **2.9×** on drifted physical occupancy sensors (`1.7751` → `0.6151`).

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@software{mandloi2026decoupling,
  author       = {Mandloi, Aditya and Gupta, Ashok Kumar},
  title        = {Equicorrelation-Bound Evidence Pooling and Empirical Regime Boundaries for Conflict-Aware Fusion},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {2.0.0},
  doi          = {10.5281/zenodo.25322840},
  url          = {https://doi.org/10.5281/zenodo.25322840}
}
```

## License
Released under the MIT License — Copyright (c) 2026 Aditya Mandloi and Authors (see [`LICENSE`](LICENSE)).
