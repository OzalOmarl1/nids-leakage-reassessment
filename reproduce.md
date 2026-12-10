# Reproducing the Experiments

This guide provides the exact environment setup, upstream repository pinning, execution order, and verification commands used to produce all 67 complete protocol cells (`5` seeds each, `s in {0, 1, 2, 3, 4}`) and the derived evidence records in `evidence/`.

---

## 1. Tested Environment & Hardware

| Component | Tested configuration |
|---|---|
| Operating system | Windows 11 (x64) |
| GPU | NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) |
| System memory & CPU | 32 GB RAM, 16 logical CPU cores |
| Primary environment (`.venv-gpu`, GraphIDS + baselines + evidence) | Python `3.12.15`, PyTorch `2.8.0+cu128`, PyTorch Geometric `2.7.0`, scikit-learn `1.9.1`, XGBoost `3.4.1`, pandas `3.1.2`, numpy `2.5.5`, matplotlib `3.11.2`, pytest `9.2.0` |
| Secondary environment (`.venv-negsc-gpu`, NEGSC only) | Python `3.10.22`, PyTorch `2.2.2+cu121`, DGL `2.2.1+cu121`, scikit-learn `1.7.2`, pandas `2.2.3`, numpy `1.26.4` |

> **Why two virtual environments?** Upstream GraphIDS targets PyTorch Geometric (`torch>=2.8`), whereas upstream NEGSC relies on DGL `2.2.1`, whose official CUDA 12.1 wheels require Python `3.10` and PyTorch `2.2.2`.

---

## 2. Quick Verification Without Full Datasets (CPU, < 10 s)

Verify Python syntax, all `evidence/*.csv` tables, the 55-column NetFlow-v3 schema in `sample_data/`, and regenerate the README figures:

```bash
python -m pytest -q tests
python -B scripts/make_readme_figures.py
```

---

## 3. Obtaining Datasets & Pinned Upstream Targets

### 3.1 NetFlow-v3 Datasets (University of Queensland)
Download both CSV files from their official DOIs (see [`sample_data/README.md`](sample_data/README.md) for non-commercial attribution terms):

- **NF-UNSW-NB15-v3** (`doi:10.48610/6e0eda1`) -> `data/NF-UNSW-NB15-v3.csv` (`2,365,424` flows)
- **NF-CSE-CIC-IDS2018-v3** (`doi:10.48610/ece9b83`) -> `data/NF-CSE-CIC-IDS2018-v3.csv` (`20,115,529` flows)

### 3.2 Pinned Target T1: GraphIDS (Apache-2.0)
Clone at commit `bf4efdd` and apply our opt-in patch (`patches/graphids_optin.patch`):

```bash
git clone https://github.com/lorenzo9uerra/GraphIDS.git repos/GraphIDS
git -C repos/GraphIDS checkout bf4efdd
git -C repos/GraphIDS apply ../../patches/graphids_optin.patch
```

The patch preserves default upstream behaviour when no environment flags are set and adds opt-in controls for DataLoader worker capping (`GRAPHIDS_NUM_WORKERS`), within-day temporal splits (`P3b`), attack-label-free validation thresholding (`P5`), checkpoint isolation across protocol rungs, and raw anomaly-score export.

### 3.3 Pinned Target T2: NEGSC (Unlicensed Upstream — Local Only)
Upstream `renj-xu/NEGSC` (commit `11791e7`) carries no software licence and is **not** redistributed here. Obtain a local copy directly from its original repository into `repos/NEGSC/`, then run our assertion-checked converter to produce the patched runner locally:

```bash
python scripts/negsc_convert.py
```

`scripts/negsc_convert.py` asserts exact upstream cell anchors before applying minimal patches `E1`–`E10` (seed control, NetFlow-v3 column mapping, within-day split support, multi-class report label fix `E9`, and degenerate `<2`-subgraph batch guard `E10`).

---

## 4. Full Experiment Execution Order

Source `env.sh` first to set deterministic seeds, thread caps, and cache paths:

```bash
source env.sh
```

1. **Dataset duplication & shortcut audits (CPU):**
   ```bash
   python scripts/dup_audit.py
   python scripts/shortcut_check.py
   ```
2. **Tree baselines — Depth-1, Depth-3, RF(100), XGBoost(300) (5 seeds each):**
   ```bash
   bash scripts/run_xgb_baselines.sh
   python scripts/baseline_rf.py
   ```
3. **GraphIDS on NF-UNSW-NB15-v3 (8 protocol cells, 5 seeds each):**
   ```bash
   bash scripts/run_graphids_unsw.sh
   bash scripts/run_graphids_p0w1.sh
   ```
4. **GraphIDS on NF-CSE-CIC-IDS2018-v3 (data prep + 7 protocol cells, 5 seeds each):**
   ```bash
   bash scripts/run_prep_cic18.sh
   bash scripts/run_graphids_cic18.sh
   bash scripts/run_graphids_q2.sh
   ```
5. **NEGSC on NF-CSE-CIC-IDS2018-v3 (seeded 3% per-class presample + 4 cells, 5 seeds each; run in `.venv-negsc-gpu`):**
   ```bash
   python scripts/negsc_presample.py
   bash scripts/run_negsc_gpu.sh
   ```
6. **Cross-dataset transfer (`P6`) for GraphIDS & tree baselines (10 cells, 5 seeds each):**
   ```bash
   bash scripts/run_cross.sh
   ```
7. **Per-class diagnostics & counterfactual re-weighting (`CIC18`):**
   ```bash
   bash scripts/run_diag.sh
   bash scripts/run_diag_late.sh
   python scripts/diag_wday_cic18.py
   python scripts/diag_composition_counterfactual.py
   ```
8. **Rebuild evidence ledger & README figures:**
   ```bash
   python evidence/build_evidence.py
   python -B scripts/make_readme_figures.py
   ```

---

## 5. Preregistration & Deviations

All protocol rungs, replication-gate thresholds (`±2 pp` / `±5 pp`), primary metrics, and dated deviations are recorded verbatim in [`PREREG.md`](PREREG.md). The 9-repository target screening table is in [`candidates.csv`](candidates.csv).
