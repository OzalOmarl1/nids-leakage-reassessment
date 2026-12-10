# Where do the scores come from? A factor-wise re-evaluation of released graph-based network intrusion detectors

[![Code licence: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Records licence: CC BY 4.0](https://img.shields.io/badge/records-CC%20BY%204.0-lightgrey.svg)](#licence)
[![Python 3.12 | 3.10](https://img.shields.io/badge/python-3.12%20%7C%203.10-blue.svg)](requirements.txt)
[![PyTorch 2.8.0 | 2.2.2](https://img.shields.io/badge/pytorch-2.8.0%20%7C%202.2.2-orange.svg)](reproduce.md)
[![Preregistration: internally frozen](https://img.shields.io/badge/preregistration-internally%20frozen-informational.svg)](PREREG.md)
[![Status: manuscript in preparation](https://img.shields.io/badge/status-manuscript%20in%20preparation-yellow.svg)](#citation)

An internally preregistered, single-factor empirical audit that separates **data leakage**, **attack novelty**, **class-composition shift**, **threshold calibration**, and **dataset shortcuts** in released graph neural network (GNN) network intrusion detectors. We re-ran the pinned released code of **GraphIDS** (NeurIPS 2025) and **NEGSC** (*Computer Networks*, 2024) alongside shallow and ensemble tree baselines across **67 complete protocol cells** (`5` seeds per cell) on **NF-UNSW-NB15-v3** and **NF-CSE-CIC-IDS2018-v3**.

> **Where do the scores come from? A factor-wise re-evaluation of released graph-based network intrusion detectors**<br>
> Ozal OMARLI ([ORCID: 0009-0009-4351-6481](https://orcid.org/0009-0009-4351-6481)), Ilker YONCACI ([ORCID: 0009-0005-4263-9632](https://orcid.org/0009-0005-4263-9632))<br>
> Ostim Technical University, Ankara, Türkiye · Manuscript in preparation. Türkçe: [README.tr.md](README.tr.md)

![Protocol-ladder macro-F1 across NetFlow-v3 benchmarks](figures/fig_protocol_ladder.png)

*Protocol-ladder attribution across NF-UNSW-NB15-v3 (left) and NF-CSE-CIC-IDS2018-v3 (right) showing 5-seed means with 95% t-intervals generated directly from `evidence/aggregates.csv` via `scripts/make_readme_figures.py`. Each rung modifies one evaluation factor relative to the published baseline (`P0`): deduplication (`P1`), within-day temporal split (`P3b`), global temporal split (`P3a`), attack-label-free validation thresholding (`P5`), cumulative clean protocols (`P1+P3b`, `P1+P3b+P5`), and cross-dataset transfer (`P6`).*

---

## The study in brief

- **Single-factor protocol ladder.** Every rung changes one evaluation factor at a time (`P0 -> P1, P3b, P1+P3b, P3a, P5, P1+P3b+P5, P6`), paired across 5 identical seeds (`s in {0, 1, 2, 3, 4}`) with Holm–Bonferroni multiplicity control. All protocol rules, replication-gate thresholds (`±2 pp` / `±5 pp`), and dated deviations were frozen internally in [`PREREG.md`](PREREG.md).
- **NF-UNSW-NB15-v3 ceiling & threshold drift.** A depth-1 decision tree already achieves `0.9981` macro-F1 at `P0` (above GraphIDS `0.9855`) and remains `0.9980`–`0.9989` on every within-dataset rung because the `MAX_TTL` shortcut (`0.998` single-feature ROC-AUC) persists in NetFlow-v3. Combining deduplication, within-day splitting, and attack-label-free thresholding (`P1+P3b+P5`) causes GraphIDS's largest within-dataset drop (`0.6018`, `Δ = -0.3837`) due to benign threshold drift (`0.210`–`0.357` test benign FPR against a `1%` target), even though flow ranking stays intact (`TPR@1%FPR = 1.000`, `PR-AUC = 0.9838`).
- **NF-CSE-CIC-IDS2018-v3 novelty vs. opposite-direction composition shift.** Global temporal splitting (`P3a`) puts `100%` unseen attack classes in test, dropping XGBoost from `0.9840` to `0.4831`, while benign-only GraphIDS preserves ranking (`PR-AUC = 0.7762`, `Δ = -0.0040`). Within-day splitting shifts test class mixes in opposite directions depending on split fraction: GraphIDS's `80/10/10` tail strips volumetric attacks (`99.5%` Bot + Infilteration, dropping macro-F1 to `0.5507` / `0.5045`), whereas NEGSC's `70/30` tail concentrates `DDOS_attack-HOIC` and `SSH-Bruteforce` (`46.9% -> 77.5% -> 87.1%` of test attacks), keeping binary macro-F1 at `0.9127` / `0.9323` even while NEGSC scores `0.000` on Bot and Infilteration under `P1+P3b`.
- **Cross-dataset collapse & 13 released-code defects.** No evaluated model transfers between UNSW and CIC18 without retraining (`Δ <= -0.399` macro-F1 in both directions; GraphIDS `0.1171` UNSW->CIC18 and `0.0512` CIC18->UNSW). We document 13 concrete defects in the released repositories—including silent cross-protocol checkpoint auto-resume (`5/5` invalid runs discarded), DataLoader worker-count sensitivity (`0.9936` vs. `0.9358` at fixed seed 0 and identical `0.9981` PR-AUC), and NEGSC's `sub_loss_batch` sparsity crash (`6/10` deduplicated runs pre-patch; `323` degenerate batches guarded by patch `E10`).

---

## Replication gate (P0 vs. published headline scores)

| Target | Dataset | Metric | Published | Our P0 (5-seed mean, SD) | Gap | Gate verdict (`±2` / `±5 pp`) |
|---|---|---|---:|---:|---:|---|
| GraphIDS | NF-UNSW-NB15-v3 | Macro-F1 | `0.9961` | `0.9855` (`0.0280`) | `-1.06 pp` | Reproduced |
| GraphIDS | NF-UNSW-NB15-v3 | PR-AUC | `0.9998` | `0.9987` (`0.0013`) | `-0.11 pp` | Reproduced |
| GraphIDS | NF-CSE-CIC-IDS2018-v3 | Macro-F1 | `0.9447` | `0.8810` (`0.0727`) | `-6.37 pp` | Not reproduced |
| GraphIDS | NF-CSE-CIC-IDS2018-v3 | PR-AUC | `0.8819` | `0.7802` (`0.0836`) | `-10.17 pp` | Not reproduced |
| NEGSC | NF-CSE-CIC-IDS2018-v3 | Weighted Multi-F1 | `0.9743` (v2) | `0.9381` (`0.0217`, v3) | `-3.62 pp` | Partial (v2->v3 adaptation) |

![Replication gate comparison](figures/fig_replication_gate.png)

*Published headline metrics compared against our pinned-commit `P0` reproductions (`5` seeds, `95%` t-CI) from `evidence/aggregates.csv`.*

---

## Main protocol-ladder results (`evidence/aggregates.csv` & `evidence/paired_diffs.csv`)

### NF-UNSW-NB15-v3 (5-seed means; GraphIDS Δ paired against `P0w1`)

| Protocol rung | GraphIDS Macro-F1 (`Δ` vs. P0) | GraphIDS PR-AUC | Depth-1 Tree Macro-F1 | XGBoost Macro-F1 |
|---|---:|---:|---:|---:|
| `P0` (published split) | `0.9855` (ref) | `0.9987` | `0.9981` | `1.0000` |
| `P1` (dedup) | `0.9988` (`+0.0133`) | `0.9975` | `0.9986` | `0.9999` |
| `P3b` (within-day) | `0.9944` (`+0.0090`) | `0.9954` | `0.9982` | `1.0000` |
| `P1+P3b` (dedup + within-day) | `0.9731` (`-0.0124`) | `0.9935` | `0.9989` | `1.0000` |
| `P3a` (global temporal) | `0.8912` (`-0.0942`) | `0.9216` | `0.9980` | `1.0000` |
| `P5` (attack-label-free thr.) | `0.9513` (`-0.0342`) | `0.9916` | — | — |
| `P1+P3b+P5` (cumulative clean) | `0.6018` (`-0.3837`) | `0.9838` | — | — |
| `P6` (CIC18 -> UNSW) | `0.0512` (`-0.9343`) | `0.3035` | `0.4375` | `0.4799` |

### NF-CSE-CIC-IDS2018-v3 (5-seed means; GraphIDS Δ vs. `P0w2`, NEGSC Δ vs. `P0`)

| Protocol rung | GraphIDS Macro-F1 (`Δ`) | GraphIDS PR-AUC | NEGSC Bin. Macro-F1 (`Δ`) | NEGSC Multi-Macro-F1 | Depth-1 Tree | XGBoost |
|---|---:|---:|---:|---:|---:|---:|
| `P0` (published split) | `0.8810` (ref) | `0.7802` | `0.8983` (ref) | `0.4391` | `0.8318` | `0.9840` |
| `P1` (dedup) | `0.8754` (`-0.0056`) | `0.5857` | `0.9201` (`+0.0218`) | `0.5236` | `0.7452` | `0.9719` |
| `P3b` (within-day) | `0.5507` (`-0.3303`) | `0.1787` | `0.9127` (`+0.0145`) | `0.2544` | `0.8249` | `0.9792` |
| `P1+P3b` (dedup + within-day) | `0.5045` (`-0.3765`) | `0.0058` | `0.9323` (`+0.0340`) | `0.3028` | `0.8267` | `0.9648` |
| `P3a` (global temporal) | `0.6887` (`-0.1923`) | `0.7762` | — | — | `0.4858` | `0.4831` |
| `P5` (attack-label-free thr.) | `0.7411` (`-0.1400`) | `0.7312` | — | — | — | — |
| `P1+P3b+P5` (cumulative clean) | `0.4988` (`-0.3822`) | `0.0061` | — | — | — | — |
| `P6` (UNSW -> CIC18) | `0.1171` (`-0.7639`) | `0.4039` | — | — | `0.4324` | `0.4657` |

![Seed-paired macro-F1 contrasts vs P0](figures/fig_paired_deltas.png)

*Seed-paired macro-F1 differences vs. `P0` (`5` seeds, `95%` t-intervals) from `evidence/paired_diffs.csv`. Orange markers indicate contrasts whose `95%` CI excludes zero.*

---

## Repository layout

| Folder / File | Contents |
|---|---|
| `scripts/` | Audit, baseline, cross-dataset, diagnostic, NEGSC converter, README figure generator, and bash runners (`15` `.py` + `11` `.sh`) |
| `evidence/` | Evidence pipeline (`build_evidence.py`, `valchk.py`, `evchk.py`, `citechk.py`) and complete derived tables (`aggregates.csv`, `paired_diffs.csv`, `long_table.csv`) |
| `patches/` | Minimal opt-in diff for upstream GraphIDS (`graphids_optin.patch`) |
| `sample_data/` | 20-row schema samples for both NetFlow-v3 datasets (`55` identical columns) and download instructions |
| `figures/` | Publication-quality PNG figures embedded in this README (generated by `scripts/make_readme_figures.py`) |
| `tests/` | Lightweight CPU `pytest` smoke suite (`test_smoke.py`) |
| `PREREG.md` | Internally frozen preregistration, replication-gate rules, and dated deviation log |
| `reproduce.md` | Step-by-step dual-environment installation, upstream pinning, and full experiment run order |
| `candidates.csv` | 9-repository target screening matrix (`C1`–`C8`, `X1`) |
| `env.sh`, `requirements.txt` | Deterministic runtime defaults and primary Python package requirements |
| `LICENSE`, `CITATION.cff`, `.gitattributes` | Apache-2.0 licence text, machine-readable citation metadata, and LF/Linguist attributes |

---

## Installation

Tested on Windows 11, Python `3.12.15` + PyTorch `2.8.0+cu128` + PyG `2.7.0` (GraphIDS, tree baselines, evidence pipeline) and Python `3.10.22` + PyTorch `2.2.2+cu121` + DGL `2.2.1+cu121` (NEGSC), on one NVIDIA RTX 4050 Laptop GPU (`6 GB` VRAM).

```bash
git clone https://github.com/OzalOmarl1/nids-leakage-reassessment.git
cd nids-leakage-reassessment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

---

## Reproducing the experiments

Full step-by-step commands, dual-environment setup, upstream commit pinning (`GraphIDS @ bf4efdd`, local-only `NEGSC @ 11791e7`), and execution order are documented in [reproduce.md](reproduce.md). To regenerate the three README figures from `evidence/*.csv` only (CPU, seconds):

```bash
python -B scripts/make_readme_figures.py
```

---

## Data

Both datasets are published by **The University of Queensland** under non-commercial research terms with attribution (no full datasets are redistributed in this repository; see [`sample_data/README.md`](sample_data/README.md)):

- **NF-UNSW-NB15-v3** (`doi:10.48610/6e0eda1`): `2,365,424` flows (`5.4%` attacks, `9` attack classes, `47` flow features); deduplication leaves `1,230,871` flows (`7.9%` attacks, `0` binary label conflicts).
- **NF-CSE-CIC-IDS2018-v3** (`doi:10.48610/ece9b83`): `20,115,529` flows (`12.9%` attacks, `14` attack classes, `47` flow features); deduplication removes `413,164` binary-conflicting rows and `5,202,867` further duplicates, leaving `14,499,498` flows (`5.6%` attacks).

---

## Licence

- **Code** (`scripts/`, `evidence/*.py`, `patches/`, `tests/`, `env.sh`): **Apache-2.0** (see [`LICENSE`](LICENSE)).
- **Derived evidence records & documentation** (`evidence/*.csv`, `PREREG.md`, `candidates.csv`, `figures/`, `README*.md`, `reproduce.md`): **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>).
- **Schema samples** (`sample_data/*.csv`): retain **The University of Queensland** non-commercial dataset terms (`doi:10.48610/6e0eda1`, `doi:10.48610/ece9b83`).
- **Upstream targets:** GraphIDS (`lorenzo9uerra/GraphIDS @ bf4efdd`) is Apache-2.0 and referenced via a clean diff (`patches/graphids_optin.patch`). Upstream **NEGSC** (`renj-xu/NEGSC @ 11791e7`) carries no software licence and is **not redistributed** in this repository; only our assertion-checked local converter (`scripts/negsc_convert.py`) is provided.

---

## Citation

The manuscript is currently in preparation. Publication citation metadata (DOI, journal volume, and pages) will be added after publication; for software and evidence records, see [`CITATION.cff`](CITATION.cff).
