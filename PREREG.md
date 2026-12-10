# PREREG — Leakage-attribution re-evaluation of recent flow-based DL NIDS (v1, 2026-12-03)
Frozen BEFORE any real run. Changes after the first full run go to a dated "Deviations" section, never silently.

## 1. Targets (released code, pinned commits)
| ID | Repo@commit | Paper | Published protocol (P0) |
|---|---|---|---|
| T1 | lorenzo9uerra/GraphIDS@bf4efdd (Apache-2.0) | NeurIPS 2025, arXiv 2509.16625 | `stratified` random split, benign-only training, threshold by `validation_f1` |
| T2 | renj-xu/NEGSC@11791e7 (no licence: local use only) | arXiv 2403.01501 | 3% stratified sample, random 70/30, random dst-IP rewrite |
| T3 | ghosh64/transferability@17bd40d (no licence: local use only) | ICMLCN 2024, arXiv 2401.03560 | global MinMax on full data, random 80/10/10 |
| T4 (optional, only if Linux/WSL toolchain works) | koukipp/contrastive_transformers_ids@940c5c6 | IFIP Networking 2025 | flow-grouped random split, Youden threshold |
Reference baselines (same splits, same features): RandomForest, XGBoost, 2-layer MLP. Sanity control: zachmocz/temporal-ids-bench@4684a45.

## 2. Data
- D1 NF-UNSW-NB15-v3, D2 NF-CSE-CIC-IDS2018-v3 (UQ RDM; timestamped -> temporal split possible).
- D3 CIC-IDS2017 original CSVs (UNB) for T3; D3c corrected/improved CIC-IDS2017 (Engelen/Liu) if obtainable, else LYCOS-IDS2017.
- Every file: source URL, licence, SHA256 in data/MANIFEST.md before use.

## 3. Hypotheses (directional, falsifiable)
- H1 (drop): for each target, macro-F1 under P_clean is lower than under its reproduced P0 by >= 5 pp (paired over 5 seeds; 95% CI of the difference excludes 0).
- H2 (attribution): among the single-factor fixes (dedup, train-only scaling, temporal split, host-disjoint split, label-free threshold), the split protocol accounts for the largest share of the P0 -> P_clean drop.
- H3 (cross-dataset): training on D1 and testing on D2 (and reverse, shared NetFlow v3 features) lowers attack-class PR-AUC by >= 20 pp vs in-dataset P_clean.
- H4 (ranking): under P_clean, no DL target beats the best tuned tree baseline by more than its 95% CI.
- Null results are reported as such. A drop < 3 pp for a target is reported as "robust to this leakage".

## 4. Protocol ladder (one factor at a time, cumulative where marked)
- P0 Reproduce as published (repo defaults, published config). REPLICATION GATE: within ±2 pp of the paper's headline metric = reproduced; ±2–5 pp = partially; > 5 pp = not reproduced (reported, and P-ladder still run from our P0).
- P1 = P0 + exact-duplicate removal (identical feature vectors after dropping IDs/timestamps) + removal of label-conflicting duplicates; dedup done BEFORE splitting.
- P2 = P1 + all scalers/encoders fit on train only (only changes T3 and any global fit found).
- P3 = P2 + temporal split: sort by FLOW_START_MILLISECONDS (D1/D2) or by day (D3); train 60% / val 20% / test 20% in time order; no overlap of time windows; for D2 also the authors' `temporal_shift_aware` split as a secondary analysis.
- P4 = P2 + host-disjoint split: group by IPV4_SRC_ADDR (GroupKFold-style 60/20/20 by groups); reported separately from P3 (not cumulative) because attackers are few hosts.
- P5 = P3 + threshold chosen without attack labels (benign-only val, MAD/quantile at fixed 1% benign FPR).
- P6 = cross-dataset: train D1 P5-style, test D2 (and reverse) on shared features.
- P7 = labels: D3 vs D3c with the P5 protocol (T3 and baselines).
- P_clean := P5 (+P6, P7 reported as separate axes).

## 5. Metrics
Primary: macro-F1. Secondary: attack-class PR-AUC (sklearn average_precision_score), TPR at FPR = 1%, FPR at TPR = 95%. Also: reproduction gap at P0, wall-clock, peak VRAM.

## 6. Statistics
- 5 seeds (0–4) per cell; report mean ± 95% CI (t, df = 4).
- Drop significance: paired difference over seeds + paired bootstrap over test flows (1,000 resamples, seed 0) for one representative seed; Holm correction across targets × factors.
- No metric or threshold is ever tuned on the test set; model selection = val only.

## 7. Compute rules (RTX 4050 6 GB, 32 GB RAM)
- Smoke test per target <= 15 min (record time + peak VRAM via torch.cuda.max_memory_allocated).
- A batch of experiments must finish in <= 3 days; if a target exceeds, reduce batch size / train on a fixed stratified-by-time 25% subsample, applied identically to all protocols, logged as a deviation.
- Until the user's GPU-release message: CUDA_VISIBLE_DEVICES="" everywhere.

## 8. Decision rules (kill / pivot)
- K1: if P0 cannot be run for >= 2 of T1–T3 by end of week 1 -> pivot to "reproducibility failure audit" (still workshop material) or stop.
- K2: if all targets show < 3 pp drop at P5 -> write a short negative-result note; do not inflate.
- K3: if data access for D1/D2 is not obtained within 3 days -> run T3 + baselines on D3 only and reconsider scope.
- K4: if a 2026 paper appears that re-runs released code of T1-type DL NIDS with this ladder -> stop and reposition.

## Deviations
- 2026-12-03 (before any target run): added a TRIVIAL-BASELINE FLOOR to every protocol cell: depth-1 and depth-3 decision trees and RF(100) on the same split; every target score is reported next to the floor. Reason: CPU baseline showed NF-UNSW-NB15-v3 binary is separable by a single MAX_TTL threshold (macro-F1 0.998, temporal split). Also added feature-ablation axis 'minus TTL features' for NF-UNSW-NB15-v3.
- 2026-12-03: NF-CICIDS2018-v3 CPU baselines use a fixed uniform 20% row subsample (random_state=0), identical across protocols, for RAM/time (compute rule §7).
- 2026-12-03 (before any target run): P3 split into P3a GLOBAL temporal (reported as 'unseen-attack / novelty' axis, because on NF-CICIDS2018-v3 the last 30% contains only Bot+Infilteration = 100% unseen classes) and P3b WITHIN-DAY temporal (each capture day split chronologically 70/30, pooled) as the leakage axis. P_clean uses P3b. Also report test attack prevalence per cell and prevalence-normalised PR-AUC.
- 2026-12-03: GraphIDS DataLoader workers capped to 1 per loader via env (engineering patch, no model/protocol change). P0 re-run with the same cap (P0w1) to rule out any worker-count effect.
- 2026-12-03: P5 implemented as GRAPHIDS_LABELFREE=1: model selection by lowest mean benign-val error, threshold = 99th pct benign-val error (no attack labels before test). P3b implemented as split_mode=within_day (per UTC day 80/10/10 chronological, matching GraphIDS fractions).
