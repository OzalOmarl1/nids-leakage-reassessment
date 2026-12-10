#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_evidence.py — nids-sizinti-atfi kanıt defteri + tablolar + figür verisi (artımlı, yeniden koşulabilir).

Koşum (proje kökünden, CPU, hafif):
    research/.venv/Scripts/python.exe -I makale_workspace/nids-sizinti-atfi/evidence/build_evidence.py

Okuduğu dosyalar (YALNIZ bunlar): research/results/** ve research/data/graphids_cic18/prep_stats.json.
Literatür değerleri (GraphIDS makale skorları) aşağıdaki LIT sözlüğünde künyesiyle sabittir (kaynak="literatur").

Yazdıkları (çalışma alanına göre):
    evidence/evidence.json          kanıt defteri (evidence-contract.md şeması + ek alanlar)
    evidence/long_table.csv         hedef x veri x hücre x seed x metrik
    evidence/aggregates.csv         hücre başına n, ort, sd, t-%95 GA (df=n-1), durum
    evidence/paired_diffs.csv       aynı hedef/veri P0 referansına karşı seed-eşleştirilmiş fark (ort + t-%95 GA)
    evidence/SANITY_ALERT.md        otomatik kırmızı/sarı bulgular (sonuc-tahlili.md §4)
    evidence/figures.md             float envanteri + gövdede anlatılacak ana mesaj
    paper/figures/data/*.csv        pgfplots veri dosyaları
    paper/figures/fig_*.tex         figür floatları (pgfplots/TikZ; figür içi metin İngilizce)
    paper/tables/tab_*.tex          tablo floatları (tam genişlik, booktabs, başlık üstte) + _macros.tex
    evidence/tables/tab_*.tex       aynı tabloların kopyası (scripts/tablo_duzen.py bu dizini tarar)

Kurallar (görev tanımı + STATE.md):
  * GraphIDS hücre kimliği = dosya adı (graphids_<unsw|cic18>_<hücre>_s<seed>.log) + kuyruk; q2/cic18 meta satırı varsa doğrulanır.
  * results/gpu/invalid/* ve NEGSC smoke*.json HARİÇ (yalnız teşhis).
  * UNSW karşılaştırma tabanı P0w1 (1 işçi); P0 (6 işçi) yalnız işçi-sayısı sapması (D27) olarak P0w1'e karşı raporlanır.
  * UNSW GraphIDS P5_clean: D36 alarmı ÇÖZÜLDÜ (D38, skor dosyalarıyla ölçüldü) -> gecerli; mekanizma D.mech.P5.* kayıtlarında.
  * D40 alarmı D43 ile GraphIDS için ÇÖZÜLDÜ (test dilimi bileşimi, sızıntı değil): GraphIDS CIC18 gün-içi hücreleri
    gecerli + görünür \\cmp{} işareti (tablo) ve ayrı işaretçi (figür); taban gün-içi hücreleri gecerli (başlık notu);
    NEGSC gün-içi hücreleri sonuç yok -> beklemede (boşken \\tbd{}, veri gelirse \\inc{} ve inceleme).
  * D43 teşhisleri: results/diag/perclass_<hücre>_s<seed>.json, perclass_late_P0w2_s<seed>.json,
    composition_counterfactual.csv -> V.diag.perclass.*, V.diag.late.*, D.mech.wday.CIC18.counterfactual.*;
    tab:perclass-cic18 yalnız bu kayıtlardan.
  * Kısmi hücreler: yalnız BİTMİŞ koşumlar toplanır; n<5 olan hücre tabloda \\prt{} ile işaretlenir.
  * Skor dosyaları (*.scores.npz, D34 yaması) karıştırılmış yükleyici sırasındadır -> satır düzeyinde birleştirme YOK;
    yalnız sıra-bağımsız metrikler (FPR/TPR/kantiller) hesaplanır.
  * Holm / bootstrap YOK (onaylanmadı).
  * Önceki evidence.json'da şefin koyduğu "durum": "terk" (+ paradigma) aynı id için korunur.
  * Çıktı dili: makale İngilizce (P-004) -> tüm tablo/figür başlıkları, notlar ve sayı biçimi İngilizce.
  * SANITY_ALERT.md'deki elle yazılmış "## ..." bölümleri yeniden üretimde korunur ("## [AUTO]" bölümleri yeniden yazılır).
"""
import csv
import datetime as dt
import glob
import json
import math
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent          # evidence/
WS = HERE.parent                                 # makale_workspace/nids-sizinti-atfi
ROOT = WS.parent.parent                          # proje kökü
R = ROOT / "research"
RES = R / "results"
PREP = R / "data" / "graphids_cic18" / "prep_stats.json"
FIGDIR = WS / "paper" / "figures"
FIGDATA = FIGDIR / "data"
TABDIR = WS / "paper" / "tables"
TABMIRROR = WS / "evidence" / "tables"

SEEDS = [0, 1, 2, 3, 4]
N_FULL = len(SEEDS)
DS_LONG = {"UNSW": "NF-UNSW-NB15-v3", "CIC18": "NF-CSE-CIC-IDS2018-v3", "CIC18v2": "NF-CSE-CIC-IDS2018-v2"}
DIAG = RES / "diag"
LITNOTE = WS / "notes" / "literature.md"
PREREG_F = R / "PREREG.md"
PRACTICAL_PP = 0.03   # PREREG §3: "drop < 3 pp reported as robust" -> renk eşiği (GA sıfırı dışlamalı VE |Δ| >= 3 puan)

# --------------------------------------------------------------------------------------------
# Literatür (kaynak="literatur"): GraphIDS yazarlarının bildirdiği skorlar (DGL dalı, çoklu seed ortalaması)
LIT = [
    ("GraphIDS", "UNSW", "macro_f1", 0.9961, "research/repos/GraphIDS/README.md", "satir 168 (Macro F1 99.61%)"),
    ("GraphIDS", "UNSW", "pr_auc", 0.9998, "research/repos/GraphIDS/README.md", "satir 168 (PR-AUC 99.98%)"),
    ("GraphIDS", "CIC18", "macro_f1", 0.9447, "research/repos/GraphIDS/README.md", "satir 174 (Macro F1 94.47%)"),
    ("GraphIDS", "CIC18", "pr_auc", 0.8819, "research/repos/GraphIDS/README.md", "satir 174 (PR-AUC 88.19%)"),
]
LIT_ATIF = "guerra2025self"

# --------------------------------------------------------------------------------------------
# Hücre kayıtları. rung = merdiven basamağı (figür ekseni); meta = (LABELFREE, data, split) beklenen meta satırı.
RUNG_ORDER = ["P0", "P1", "P3a", "P3b", "P13b", "P13a", "P5only", "P5clean"]
RUNG_X = {"P0": 0, "P1": 1, "P3a": 2, "P3b": 3, "P13b": 4, "P5only": 5, "P5clean": 6}
RUNG_SHORT = {"P0": "P0", "P1": "P1", "P3a": "P3a", "P3b": "P3b", "P13b": "P1+P3b", "P13a": "P1+P3a", "P5only": "P5", "P5clean": "P1+P3b+P5", "P6": "P6"}
RUNG_TR = {"P0": "P0", "P1": "P1 (deduplication)", "P3a": "P3a (global temporal)", "P3b": "P3b (within-day temporal)",
           "P13b": "P1+P3b", "P13a": "P1+P3a", "P5only": "P5 (label-free threshold)", "P5clean": "P1+P3b+P5 (clean)",
           "P6": "P6 (cross-dataset)"}

G_CELLS = {
    "UNSW": [
        ("P0w1", "P0", 1, None, "ref"),
        ("P0", "P0", 6, None, "worker_dev"),
        ("P1dedup", "P1", 1, None, ""),
        ("P3a_temporal", "P3a", 1, ("0", "orig", "temporal"), ""),
        ("P3b_wday", "P3b", 1, ("0", "orig", "within_day"), ""),
        ("P3b_dedup_wday", "P13b", 1, ("0", "dedup", "within_day"), ""),
        ("P5only_labelfree", "P5only", 1, ("1", "orig", "stratified"), ""),
        ("P5_clean", "P5clean", 1, ("1", "dedup", "within_day"), ""),
    ],
    "CIC18": [
        ("P0w2", "P0", 2, ("0", "orig", "stratified"), "ref"),
        ("P1dedup", "P1", 2, ("0", "dedup", "stratified"), ""),
        ("P3a_temporal", "P3a", 2, ("0", "orig", "temporal"), ""),
        ("P3b_wday", "P3b", 2, ("0", "orig", "within_day"), ""),
        ("P3b_dedup_wday", "P13b", 2, ("0", "dedup", "within_day"), ""),
        ("P5only_labelfree", "P5only", 2, ("1", "orig", "stratified"), ""),
        ("P5_clean", "P5clean", 2, ("1", "dedup", "within_day"), ""),
    ],
}
XGB_CELLS = [("P0_random", "P0"), ("P1_dedup_rand", "P1"), ("P3a_temporal", "P3a"), ("P3b_withinday", "P3b"),
             ("P13b_dedup_wday", "P13b")]
RF_CELLS = [("P0_random", "P0"), ("P1_dedup_rand", "P1"), ("P3_temporal", "P3a"), ("P13_dedup_temp", "P13a")]
NEGSC_CELLS = [("P0", "P0"), ("P1dedup", "P1"), ("P3b_wday", "P3b"), ("P13b_dedup_wday", "P13b")]
CROSS_DIRS = {"unsw2cic18": ("UNSW", "CIC18"), "cic182unsw": ("CIC18", "UNSW")}
MODEL_NAME = {"tree1": "tree1", "tree3": "tree3", "xgb": "XGBoost", "rf": "RF"}

REF_CELL = {("GraphIDS", "UNSW"): "P0w1", ("GraphIDS", "CIC18"): "P0w2", ("NEGSC", "CIC18"): "P0"}
for _m in ("tree1", "tree3", "XGBoost", "RF"):
    for _d in ("UNSW", "CIC18"):
        REF_CELL[(_m, _d)] = "P0_random"

_D40 = ("STATE D40 OPEN ALARM (principle 11/14): CIC18 within-day cells are NOT reportable. GraphIDS CIC18 P3b_wday "
        "collapses (macro-F1 ~0.5, AP 0.10-0.30) while the within-day test slices hold only Bot/Infilteration/tiny web "
        "attacks (prevalence ~0.022, V.diag.wday.*); per-class detection (V.diag.perclass.*) is being measured. "
        "Do not use in text until the mechanism is measured.")
_D40_BASE = ("STATE D40 OPEN ALARM: CIC18 within-day split; the test-slice attack composition under within-day splitting "
             "is under investigation (different 70/30 ratio than GraphIDS, but same day-tail mechanism may apply). "
             "Value shown only with a visible marker; do not interpret until D40 is resolved.")
# D43 (2026-12-06 10:40): D40 RESOLVED for GraphIDS — the CIC18 within-day collapse is test-slice composition, not leakage.
_D43 = ("D40 -> RESOLVED by D43 (2026-12-06): within-day splitting on NF-CSE-CIC-IDS2018-v3 moves the test slice onto "
        "(i) Bot, which GraphIDS separates only in some seeds even under P0, and (ii) late-day Infilteration flows, which "
        "GraphIDS misses under any split; all volumetric classes leave the test slice (V.diag.wday.*, V.diag.perclass.*, "
        "V.diag.late.*). Re-weighting P0 per-class rates of late-day flows to the within-day attack mix reproduces the "
        "collapse (D.mech.wday.CIC18.counterfactual.*). Reportable WITH the composition mechanism, never as a leakage "
        "effect; n=3 within-day seeds cannot exclude a small leakage effect.")
_D43_BASE = ("D40 -> lifted by D43 (2026-12-06) for the baseline within-day cells: their 70/30 day-tail test slice also "
             "differs in class composition from P0 (different ratio than GraphIDS' 80/10/10); values reportable, the text "
             "must state the composition difference.")
_D49_NEGSC = ("D40 -> RESOLVED by D49 (2026-12-10) for NEGSC CIC18 within-day cells (5/5 each): unlike GraphIDS's 80/10/10 "
              "late-day tail (0% volumetric attacks), NEGSC's 70/30 within-day test slice retains DDOS_attack-HOIC and "
              "SSH-Bruteforce, raising their combined share of test attacks from 46.9% (P0) to 77.5% (P3b) and 87.1% "
              "(P1+P3b) while dropping harder DoS classes; NEGSC scores high on HOIC/SSH and 0.000 on Bot/Infilteration "
              "under P1+P3b (V.diag.negsc.*). Reportable WITH the composition mechanism.")
UNDER_INVESTIGATION = {}
UI_MARK_ONLY = set()   # değer gösterilir + \uinv{} işareti (D43 sonrası boş; makro metinde kullanıldığı için korunur)
# D43/D49: reportable only with the composition mechanism -> visible \cmp{} mark in tables
COMPOSITION = {("GraphIDS", "CIC18", _c): _D43 for _c in ("P3b_wday", "P3b_dedup_wday", "P5_clean")}
for _c in ("P3b_wday", "P13b_dedup_wday"):
    COMPOSITION[("NEGSC", "CIC18", _c)] = _D49_NEGSC
BASE_COMPOSITION = {(_m, "CIC18", _c): _D43_BASE for _m in ("tree1", "tree3", "XGBoost")
                    for _c in ("P3b_withinday", "P13b_dedup_wday")}
# Çözülen alarmlar (SANITY_ALERT [AUTO] Resolved bölümüne yazılır)
RESOLVED = [("GraphIDS", "UNSW", "P5_clean",
             "D36 -> RESOLVED by D38 (2026-12-05): P5only_labelfree keeps benign test FPR near the 1% target while P5_clean "
             "reaches 21-36%; within-day drift mis-calibrates the benign-val q99 threshold, ranking intact "
             "(D.mech.P5.*). Reportable with the mechanism, never the bare macro-F1.")]
RESOLVED += [(t, d, c, msg) for (t, d, c), msg in sorted(COMPOSITION.items())]
RESOLVED += [(t, d, c, msg) for (t, d, c), msg in sorted(BASE_COMPOSITION.items())]
# Saldırı sınıfı grupları (tab:perclass-cic18; havuzlama n-ağırlıklı)
CLASS_GROUPS = [
    ("bot", "Bot", ["Bot"]),
    ("infil", "Infilteration", ["Infilteration"]),
    ("dos_bf", "Volumetric", ["DDOS_attack-HOIC", "DDOS_attack-LOIC-UDP", "DDoS_attacks-LOIC-HTTP",
                                                  "DoS_attacks-GoldenEye", "DoS_attacks-Hulk", "DoS_attacks-SlowHTTPTest",
                                                  "DoS_attacks-Slowloris", "FTP-BruteForce", "SSH-Bruteforce"]),
    ("web", "Web attacks", ["Brute_Force_-Web", "Brute_Force_-XSS", "SQL_Injection"]),
]
COMP_PROTO = {"P0w2": "stratified", "P3b_wday": "within_day"}   # perclass hücresi -> composition CSV protokolü
PERCLASS = {}      # (cell, seed) -> dict(js=..., src=..., L=...)
LATE = {}          # seed -> dict(js=..., src=...)
POOL = {}          # (kind, cell, group, period) -> {seed: (rate, n)}  kind in {"pc", "late"}
CF = {}            # counterfactual sütun -> [(p0_seed, wday_seed, value, line)]
COMP_TEST_N = {}   # (proto, seed) -> split_n (test)
COMP_CLASS_N = {}  # (proto, seed, class) -> n (test)
GATE_HYPOTHESES = {("GraphIDS", "CIC18"):
                   "Candidate contributors are UNMEASURED hypotheses (STATE D40): 2 DataLoader workers vs the default 6 "
                   "(worker count moves macro-F1, D27), PyG main branch vs the DGL branch used for the paper, seed "
                   "variance (s0, s4 low). Do not state any of them as a cause."}

DL_CACHE = []      # dataset_level() çıktısı (ev_raw için)

DIFF_METRICS = ["macro_f1", "pr_auc", "tpr_at_fpr1", "binary_macro_f1", "multi_macro_f1"]

# --------------------------------------------------------------------------------------------
rows = []          # long-table satırları
cellmeta = {}      # (target, ds, cell) -> dict(rung, workers, role, status_extra)
flags = []         # (seviye, kod, mesaj)
evid = []          # kanıt kayıtları
running = []       # tamamlanmamış log'lar
excluded = []
NFEAT = {}         # (hedef, veri) -> [(n_features, kaynak, satir)]
NPZ_SEEN = []      # işlenen skor dosyaları
extra_ev = []      # V.diag / C. / D.mech / G.gate kayıtları (tam sözlük)
NEGSC_EPOCHS = []  # (epochs, kaynak) NEGSC sonuç JSON'larından
PERCLASS_FILES = []


def rel(p):
    return Path(p).resolve().relative_to(ROOT.resolve()).as_posix()


def flag(level, code, msg):
    flags.append({"seviye": level, "kod": code, "mesaj": msg})


def add_row(target, ds, cell, rung, seed, metric, value, src, loc, how, unit=""):
    rows.append(dict(target=target, dataset=ds, cell=cell, rung=rung, seed=seed, metric=metric,
                     value=float(value), unit=unit, source_file=src, source_loc=loc, how=how))


def tcrit(n):
    return float(stats.t.ppf(0.975, n - 1)) if n >= 2 else float("nan")


# ============================================================================================ GraphIDS
def parse_graphids():
    for ds_key, ds in (("unsw", "UNSW"), ("cic18", "CIC18")):
        reg = {c[0]: c for c in G_CELLS[ds]}
        for c in G_CELLS[ds]:
            cellmeta[("GraphIDS", ds, c[0])] = dict(rung=c[1], workers=c[2], role=c[4])
        for p in sorted(glob.glob(str(RES / "gpu" / f"graphids_{ds_key}_*_s[0-9].log"))):
            m = re.match(rf"graphids_{ds_key}_(.+)_s(\d)\.log$", os.path.basename(p))
            cell, seed = m.group(1), int(m.group(2))
            src = rel(p)
            if cell not in reg:
                flag("SARI", "kayitsiz_hucre", f"{src}: kayıtlı olmayan GraphIDS hücresi '{cell}' — atlandı")
                continue
            _, rung, workers, meta_exp, _ = reg[cell]
            lines = Path(p).read_bytes().decode("utf-8", errors="replace").split(chr(10))  # LF satirlari = grep -n (tqdm CR icerir)
            got = {}
            for i, ln in enumerate(lines, 1):
                for key, pat in (("macro_f1", r"Test macro F1-score:\s*([0-9.]+)"), ("pr_auc", r"Test PR-AUC/AP:\s*([0-9.]+)"),
                                 ("peak_gpu_mb", r"Peak GPU memory usage:\s*([0-9.]+)\s*MB"),
                                 ("n_features", r"Number of features:\s*(\d+)")):
                    mm = re.search(pat, ln)
                    if mm and key not in got:
                        got[key] = (float(mm.group(1)), i)
                if "Loading model from checkpoint" in ln:
                    flag("KIRMIZI", "ckpt_devam", f"{src}:{i}: geçerli dizinde checkpoint'ten devam (D20 tehlikesi) — hücre geçersiz olabilir")
                mm = re.match(r"GRAPHIDS_LABELFREE=(\d) data=(\w+) split=(\w+)(?: lane=\w+)?(?: workers=(\d+))?", ln.strip())
                if mm:
                    got["_meta"] = (mm.groups(), i)
            if "n_features" in got:
                NFEAT.setdefault(("GraphIDS", ds), []).append((int(got["n_features"][0]), src, got["n_features"][1]))
            if "macro_f1" not in got:
                running.append(src)
                continue
            if "_meta" in got and meta_exp is not None:
                g, li = got["_meta"]
                if tuple(g[:3]) != meta_exp:
                    flag("KIRMIZI", "meta_uyusmaz", f"{src}:{li}: meta {g[:3]} != beklenen {meta_exp} — hücre kimliği şüpheli")
                if g[3] is not None and int(g[3]) != workers:
                    flag("KIRMIZI", "isci_uyusmaz", f"{src}:{li}: workers={g[3]} != beklenen {workers}")
            for key in ("macro_f1", "pr_auc", "peak_gpu_mb"):
                if key in got:
                    v, li = got[key]
                    add_row("GraphIDS", ds, cell, rung, seed, key, v, src, f"satir {li}",
                            "log satırı regex (main.py:278-283 çıktısı; 4 ondalık)", "MB" if key == "peak_gpu_mb" else "")
            # skor dosyası (D34 yaması) -> ikincil metrikler
            pref = "" if ds == "UNSW" else "cic18_"
            npz = RES / "gpu" / "ckpt" / f"{pref}{cell}_s{seed}.scores.npz"
            if npz.exists():
                secondary_from_npz("GraphIDS", ds, cell, rung, seed, npz, log_vals=got)


def secondary_from_npz(target, ds, cell, rung, seed, npz, log_vals=None):
    """Skor dosyasından sıra-bağımsız metrikler. npz hataları karıştırılmış yükleyici sırasında -> satır birleştirme yok.
    Aynı (hedef, veri, hücre, seed, metrik) zaten bir JSON/log'dan geldiyse yinelenmez; tutarlılığı denetlenir."""
    from sklearn.metrics import roc_curve, f1_score, average_precision_score
    d = np.load(npz)
    e = d["errors"].astype(np.float64).ravel()
    y = d["labels"].astype(np.int64).ravel()
    thr = float(np.asarray(d["threshold"]).ravel()[0])
    src = rel(npz)
    NPZ_SEEN.append(src)
    fpr, tpr, _ = roc_curve(y, e)
    pred = (e > thr).astype(np.int64)     # GraphIDS tahmin kuralı: errors > threshold (trainers.py:244-248)
    ben, att = y == 0, y == 1
    eb, ea = e[ben], e[att]
    q99b = float(np.quantile(eb, 0.99)) if ben.any() else float("nan")
    q50b = float(np.median(eb)) if ben.any() else float("nan")
    vals = [
        ("tpr_at_fpr1", float(np.interp(0.01, fpr, tpr)), "errors,labels",
         "np.interp(0.01, fpr, tpr) on sklearn roc_curve(labels, errors)"),
        ("tpr_at_testbenign_q99", float((ea > q99b).mean()) if att.any() else float("nan"), "errors,labels",
         "oracle threshold = 99th pct of TEST benign errors (FPR=1%); mean(errors > q99_benign | labels==1)"),
        ("tpr_at_thr", float(pred[att].mean()) if att.any() else float("nan"), "errors,labels,threshold",
         "mean(errors>threshold | labels==1) at the deployed threshold"),
        ("test_benign_fpr_at_thr", float(pred[ben].mean()) if ben.any() else float("nan"), "errors,labels,threshold",
         "mean(errors>threshold | labels==0) at the deployed threshold"),
        ("test_attack_frac", float(y.mean()), "labels", "prevalence = mean(labels==1)"),
        ("threshold", thr, "threshold", "stored deployed threshold"),
        ("n_test", float(len(y)), "labels", "len(labels)"),
        ("benign_err_q50", q50b, "errors,labels", "median(errors | labels==0)"),
        ("benign_err_q99", q99b, "errors,labels", "quantile(errors | labels==0, 0.99)"),
        ("attack_err_q50", float(np.median(ea)) if att.any() else float("nan"), "errors,labels", "median(errors | labels==1)"),
        ("benign_q50_over_thr", q50b / thr if thr else float("nan"), "errors,labels,threshold",
         "median(test benign errors) / deployed threshold (scale-shift indicator)"),
        ("benign_q99_over_thr", q99b / thr if thr else float("nan"), "errors,labels,threshold",
         "q99(test benign errors) / deployed threshold (threshold drift indicator; 1.0 = calibrated)"),
    ]
    have = {(r["target"], r["dataset"], r["cell"], r["seed"], r["metric"]): r["value"] for r in rows}
    for key, v, loc, how in vals:
        k = (target, ds, cell, seed, key)
        if k in have:
            if not (math.isnan(v) or math.isnan(have[k])) and abs(v - have[k]) > max(1.5e-4, 1e-3 * abs(have[k])):
                flag("KIRMIZI", "npz_json_uyusmaz", f"{src}: {key} from npz {v:.6g} != reported {have[k]:.6g}")
            continue
        add_row(target, ds, cell, rung, seed, key, v, src, loc, how)
    if log_vals:
        f1 = f1_score(y, pred, average="macro")
        ap = average_precision_score(y, e)
        for key, v in (("macro_f1", f1), ("pr_auc", ap)):
            if key in log_vals and abs(round(v, 4) - log_vals[key][0]) > 1.5e-4:
                flag("KIRMIZI", "npz_log_uyusmaz", f"{src}: npz'den yeniden hesaplanan {key}={v:.5f} log değeri "
                     f"{log_vals[key][0]:.4f} ile uyuşmuyor")
    if cell.startswith("P5") and ben.any() and pred[ben].mean() > 0.03:
        flag("BILGI" if (target, ds, cell) not in UNDER_INVESTIGATION else "KIRMIZI-ACIK", "p5_fpr_kalibrasyon",
             f"{src}: label-free threshold gives test benign FPR={pred[ben].mean():.4f} (target 1%, benign-val q99) — "
             f"D36/D38 mechanism (resolved for UNSW)")


# ============================================================================================ Tabanlar
def read_csv_rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_baselines():
    specs = [("xgb_nf_unsw_v3.csv", "UNSW", "xgbfam"), ("xgb_nf_cic18_v3_f20.csv", "CIC18", "xgbfam"),
             ("rf_nf_unsw_v3.csv", "UNSW", "rf"), ("rf_nf_cic18_v3.csv", "CIC18", "rf")]
    for fn, ds, fam in specs:
        p = RES / fn
        if not p.exists():
            flag("KIRMIZI", "eksik_dosya", f"{rel(p)} yok")
            continue
        src = rel(p)
        cells = dict(XGB_CELLS if fam == "xgbfam" else RF_CELLS)
        models = ("tree1", "tree3", "xgb") if fam == "xgbfam" else ("rf",)
        for mk in models:
            for c, rg in cells.items():
                cellmeta[(MODEL_NAME[mk], ds, c)] = dict(rung=rg, workers=None, role="ref" if c == "P0_random" else "")
        metrics = ["macro_f1", "pr_auc", "tpr_at_fpr1", "test_attack_frac", "n_train", "n_test", "fit_s"]
        if fam == "xgbfam":
            metrics.append("unseen_attack_share")
        else:
            metrics.append("fpr_at_tpr95")
        for idx, r in enumerate(read_csv_rows(p)):
            line = idx + 2
            mk = r.get("model", "rf")
            target = MODEL_NAME[mk]
            cell = r["protocol"]
            if cell not in cells:
                flag("SARI", "kayitsiz_hucre", f"{src} satir {line}: bilinmeyen protokol {cell}")
                continue
            for k in metrics:
                if r.get(k, "") != "":
                    add_row(target, ds, cell, cells[cell], int(r["seed"]), k, float(r[k]), src, f"satir {line}, sutun {k}",
                            "CSV hücresi (doğrudan)", "s" if k == "fit_s" else "")


# ============================================================================================ NEGSC
def parse_negsc():
    for c, rg in NEGSC_CELLS:
        cellmeta[("NEGSC", "CIC18", c)] = dict(rung=rg, workers=None, role="ref" if c == "P0" else "")
    for p in sorted(glob.glob(str(RES / "negsc" / "*.json"))):
        bn = os.path.basename(p)
        if bn.startswith("smoke"):
            excluded.append(rel(p) + " (NEGSC duman testi — yalnız teşhis)")
            continue
        m = re.match(r"cic18_(.+)_s(\d)\.json$", bn)
        if not m:
            flag("SARI", "kayitsiz_dosya", f"{rel(p)}: NEGSC adı tanınmadı")
            continue
        cell, seed = m.group(1), int(m.group(2))
        if cell not in dict(NEGSC_CELLS):
            flag("SARI", "kayitsiz_hucre", f"{rel(p)}: bilinmeyen NEGSC hücresi {cell}")
            continue
        js = json.loads(Path(p).read_text(encoding="utf-8"))
        if "epochs" in js:
            NEGSC_EPOCHS.append((int(js["epochs"]), rel(p)))
        txt = Path(p).read_text(encoding="utf-8").splitlines()
        dev = str(js.get("device", ""))
        if not dev.startswith("cuda"):
            flag("KIRMIZI", "negsc_cpu", f"{rel(p)}: device={dev!r} — CPU koşumu GPU koşumlarıyla aynı hücrede karıştırılamaz")
        for k in ("binary_macro_f1", "multi_macro_f1", "multi_weighted_f1", "accuracy", "n_train", "n_test", "seconds"):
            if k in js:
                li = next((i for i, ln in enumerate(txt, 1) if f'"{k}"' in ln), None)
                add_row("NEGSC", "CIC18", cell, dict(NEGSC_CELLS)[cell], seed, k, float(js[k]), rel(p),
                        f"satir {li}, anahtar {k}", "JSON alanı (doğrudan)", "s" if k == "seconds" else "")
    # JSON'u olmayan NEGSC log'ları = sürüyor (kısmi hücre)
    for p in sorted(glob.glob(str(RES / "negsc" / "cic18_*_s[0-9].log"))):
        if not Path(p[:-4] + ".json").exists():
            running.append(rel(p))


# ============================================================================================ P6
def parse_cross():
    p = RES / "cross_baselines.csv"
    for d, (s_ds, t_ds) in CROSS_DIRS.items():
        for m in ("tree1", "tree3", "XGBoost", "RF", "GraphIDS"):
            cellmeta[(m, t_ds, f"P6_{d}")] = dict(rung="P6", workers=None, role="cross")
    if p.exists():
        src = rel(p)
        for idx, r in enumerate(read_csv_rows(p)):
            line = idx + 2
            d = r["direction"]
            if d not in CROSS_DIRS:
                flag("SARI", "kayitsiz_yon", f"{src} satir {line}: {d}")
                continue
            t_ds = CROSS_DIRS[d][1]
            target = MODEL_NAME.get(r["model"], r["model"])
            seed = int(r["seed"])
            for k in ("macro_f1", "pr_auc", "tpr_at_fpr1", "test_attack_frac", "n_test", "src_test_macro_f1", "src_test_pr_auc"):
                if r.get(k, "") not in ("", None):
                    add_row(target, t_ds, f"P6_{d}", "P6", seed, k, float(r[k]), src, f"satir {line}, sutun {k}",
                            "CSV hücresi (doğrudan)")
    gdir = RES / "gpu" / "cross"
    for jp in sorted(glob.glob(str(gdir / "*_s[0-9].json"))):
        m = re.match(r"(unsw2cic18|cic182unsw)_s(\d)\.json$", os.path.basename(jp))
        if not m:
            continue
        d, seed = m.group(1), int(m.group(2))
        t_ds = CROSS_DIRS[d][1]
        js = json.loads(Path(jp).read_text(encoding="utf-8"))
        txt = Path(jp).read_text(encoding="utf-8").splitlines()
        if not str(js.get("device", "")).startswith("cuda"):
            flag("KIRMIZI", "cross_cpu", f"{rel(jp)}: device={js.get('device')!r}")
        for k in ("macro_f1", "pr_auc", "tpr_at_fpr1", "test_attack_frac", "pred_attack_frac", "n_test", "threshold"):
            if k in js:
                li = next((i for i, ln in enumerate(txt, 1) if f'"{k}"' in ln), None)
                add_row("GraphIDS", t_ds, f"P6_{d}", "P6", seed, k, float(js[k]), rel(jp), f"satir {li}, anahtar {k}",
                        "JSON alanı (doğrudan)")
        npz = gdir / f"{d}_s{seed}.scores.npz"
        if npz.exists():
            lv = {k: (float(js[k]), None) for k in ("macro_f1", "pr_auc") if k in js}
            secondary_from_npz("GraphIDS", t_ds, f"P6_{d}", "P6", seed, npz, log_vals=lv)


def check_cross_replication():
    """P6 taban satırlarındaki src_test_* kaynak P0 testinin yeniden skorlanmasıdır -> mevcut P0 satırlarını vermeli."""
    idx = {(r["target"], r["dataset"], r["cell"], r["seed"], r["metric"]): r["value"] for r in rows}
    for r in rows:
        if r["cell"].startswith("P6_") and r["metric"] in ("src_test_macro_f1", "src_test_pr_auc") and r["target"] != "GraphIDS":
            s_ds = CROSS_DIRS[r["cell"][3:]][0]
            ref = idx.get((r["target"], s_ds, "P0_random", r["seed"], r["metric"].replace("src_test_", "")))
            if ref is not None and abs(ref - r["value"]) > 1e-6:
                flag("KIRMIZI", "p6_replikasyon", f"{r['source_file']} {r['source_loc']}: {r['target']} kaynak P0 yeniden "
                     f"skoru {r['value']:.6f} != mevcut P0 {ref:.6f}")


# ============================================================================================ Veri düzeyi
def json_line(lines, key, parent=None):
    start = 0
    if parent:
        start = next((i for i, ln in enumerate(lines) if f'"{parent}"' in ln), 0)
    for i in range(start, len(lines)):
        if f'"{key}"' in lines[i]:
            return i + 1
    return None


def dataset_level():
    out = []
    for fn, ds in (("dup_nf_unsw_v3.json", "UNSW"), ("dup_nf_cic18_v3.json", "CIC18")):
        p = RES / fn
        js = json.loads(p.read_text(encoding="utf-8"))
        L = p.read_text(encoding="utf-8").splitlines()
        src = rel(p)
        for k in ("rows", "n_feature_cols", "attack_frac", "exact_dup_rows_allcols", "dup_rows_featvec", "dup_frac_featvec",
                  "rows_in_binary_label_conflict_groups", "rows_in_multiclass_label_conflict_groups",
                  "dup_frac_featvec_benign", "dup_frac_featvec_attack"):
            out.append((f"V.{ds}.{k}", k, ds, js[k], src, f"satir {json_line(L, k)}, anahtar {k}", "JSON alanı (doğrudan)"))
        for par in ("random_70_30", "temporal_70_30"):
            for k in ("test_in_train_frac", "test_attack_in_train_frac", "test_benign_in_train_frac", "test_attack_frac"):
                out.append((f"V.{ds}.{par}.{k}", f"{par}.{k}", ds, js[par][k], src,
                            f"satir {json_line(L, k, par)}, anahtar {par}.{k}", "JSON alanı (doğrudan)"))
        out.append((f"V.{ds}.n_classes_attack", "n_attack_classes", ds, len(js["class_counts"]) - 1, src,
                    f"satir {json_line(L, 'class_counts')}", "len(class_counts) - 1 (Benign hariç)"))
        for cls, n in js["class_counts"].items():
            out.append((f"V.{ds}.class_count.{cls}", f"class_count.{cls}", ds, n, src, f"satir {json_line(L, cls)}",
                        "JSON alanı (doğrudan)"))
        if ds == "UNSW" and js["rows_in_binary_label_conflict_groups"] == 0:
            kept_n = js["rows"] - js["dup_rows_featvec"]
            kept_att_n = js["rows"] * js["attack_frac"] * (1.0 - js["dup_frac_featvec_attack"])
            out.append(("V.UNSW.kept_rows_derived", "kept_rows", ds, kept_n, src,
                        f"satir {json_line(L, 'rows')} - satir {json_line(L, 'dup_rows_featvec')}",
                        "türetilmiş: rows - dup_rows_featvec (ikili çelişki=0 olduğundan dedup kuralı yalnız kopya siler; "
                        "STATE D30 dosya sayımı 1.230.871 ile karşılaştırılmalı)"))
            out.append(("V.UNSW.kept_frac_derived", "kept_frac", ds, kept_n / js["rows"], src,
                        "rows, dup_rows_featvec", "türetilmiş: (rows - dup_rows_featvec)/rows"))
            out.append(("V.UNSW.kept_attack_frac_derived", "kept_attack_frac", ds, kept_att_n / kept_n, src,
                        "rows, attack_frac, dup_frac_featvec_attack, dup_rows_featvec",
                        "türetilmiş: rows*attack_frac*(1-dup_frac_featvec_attack)/(rows-dup_rows_featvec); "
                        "matches graphids_dedup CSV 97627/1230871=0.079315"))
    p = PREP
    js = json.loads(p.read_text(encoding="utf-8"))
    L = p.read_text(encoding="utf-8").splitlines()
    for k in ("rows", "conflict_rows", "dup_rows_nonconflict", "kept_rows", "kept_attack_frac", "orig_attack_frac"):
        out.append((f"V.CIC18.prep.{k}", f"prep.{k}", "CIC18", js[k], rel(p), f"satir {json_line(L, k)}, anahtar {k}",
                    "JSON alanı (doğrudan)"))
    out.append(("V.CIC18.prep.kept_frac", "prep.kept_frac", "CIC18", js["kept_rows"] / js["rows"], rel(p),
                "kept_rows, rows", "türetilmiş: kept_rows/rows"))
    out.append(("V.CIC18.prep.removed_rows", "prep.removed_rows", "CIC18", js["rows"] - js["kept_rows"], rel(p),
                "rows, kept_rows", "türetilmiş: rows - kept_rows"))
    # kısayol (tek-özellik katlanmış ROC-AUC)
    for fn, ds in (("shortcut_nf_unsw_v3.csv", "UNSW"), ("shortcut_nf_cic18_v3.csv", "CIC18")):
        p = RES / fn
        for idx, r in enumerate(read_csv_rows(p)):
            out.append((f"S.{ds}.auc.{r['feature']}", f"auc_folded.{r['feature']}", ds, float(r["auc_folded"]), rel(p),
                        f"satir {idx + 2} (sıra {idx + 1})", "CSV hücresi (doğrudan; dosya AUC'ye göre azalan sıralı)"))
    p = RES / "shortcut_nf_cic18_v3.log"
    if p.exists():
        for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
            mm = re.match(r"temporal split \| features=(\S+)\s+depth=(\d): macro-F1=([0-9.]+)", ln.strip())
            if mm:
                out.append((f"S.CIC18.tree.{mm.group(1)}.d{mm.group(2)}", f"shortcut_tree_macro_f1.{mm.group(1)}.depth{mm.group(2)}",
                            "CIC18", float(mm.group(3)), rel(p), f"satir {i}", "log satırı regex (küresel zamansal 70/30)"))
    inv = sorted(glob.glob(str(RES / "gpu" / "invalid" / "*.log")))
    n_resume = sum(1 for f in inv if "Loading model from checkpoint" in Path(f).read_text(encoding="utf-8", errors="replace"))
    for f in inv:
        excluded.append(rel(f) + " (P-003/D20: P0 checkpoint'inden devam — GEÇERSİZ)")
    out.append(("K.GraphIDS.invalid_logs", "n_invalid_logs", "UNSW", len(inv), rel(RES / "gpu" / "invalid"),
                "dizindeki *.log sayısı", "dosya sayımı"))
    out.append(("K.GraphIDS.invalid_logs_resumed", "n_invalid_logs_with_ckpt_resume", "UNSW", n_resume,
                rel(RES / "gpu" / "invalid"), "'Loading model from checkpoint' içeren log sayısı", "metin araması"))
    return out


# ============================================================================================ Faz 2 artımı: teşhis, ayar, mekanizma, kapı
def xev(id_, metrik, yontem, ds, deger, src, loc, how, birim="", kaynak="yazilim", atif=None, durum="gecerli",
        uyari=None, **kw):
    extra_ev.append(dict(id=id_, metrik=metrik, yontem=yontem, veri_seti=DS_LONG.get(ds, ds) if ds else None,
                         deger=deger, birim=birim, kaynak=kaynak, kaynak_dosya=src, kaynak_konum=loc, nasil=how,
                         atif=atif, durum=durum, uyari=uyari, **kw))


def find_line(path, pattern, flags=0):
    """(satır_no, eşleşme) — ilk regex eşleşmesi; yoksa (None, None)."""
    for i, ln in enumerate(Path(path).read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        m = re.search(pattern, ln, flags)
        if m:
            return i, m
    return None, None


def diag_wday():
    """D40: GraphIDS CIC18 bölmelerinin saldırı-sınıfı bileşimi (scripts/diag_wday_cic18.py çıktısı)."""
    p = DIAG / "wday_cic18_composition.csv"
    if not p.exists():
        flag("SARI", "diag_yok", f"{rel(p)} missing — D40 composition evidence not ingested")
        return
    src = rel(p)
    rr = read_csv_rows(p)
    groups = defaultdict(list)
    for idx, r in enumerate(rr):
        line = idx + 2
        s, proto, sp, att, n = int(r["seed"]), r["protocol"], r["split"], r["attack"], int(r["n"])
        groups[(s, proto, sp)].append((att, n, line, int(r["split_n"])))
        if sp == "test":
            COMP_CLASS_N[(proto, s, att)] = (n, line)
            COMP_TEST_N[(proto, s)] = (int(r["split_n"]), line)
        ui = False  # 2026-12-06 lead: split composition is a verified measurement (prevalence == score files) -> reportable; D40 covers model scores only
        xev(f"V.diag.wday.CIC18.s{s}.{proto}.{sp}.{att}.n", "class_count", "veri-denetimi", "CIC18", n, src,
            f"satir {line}, sutun n", "CSV cell (direct); GraphIDS split rebuilt read-only (scripts/diag_wday_cic18.py)",
            durum="UNDER_INVESTIGATION" if ui else "gecerli", uyari=_D40 if ui else None, seed=s)
    prev = {}
    for (s, proto, sp), L in sorted(groups.items()):
        if proto == "within_day_test_by_day":
            continue
        split_n = L[0][3]
        tot = sum(n for _, n, _, _ in L)
        att_n = sum(n for a, n, _, _ in L if a != "Benign")
        bi = sum(n for a, n, _, _ in L if a in ("Bot", "Infilteration"))
        loc = f"satir {L[0][2]}-{L[-1][2]} (seed={s}, protocol={proto}, split={sp})"
        ui = False  # 2026-12-06 lead: split composition is a verified measurement (prevalence == score files) -> reportable; D40 covers model scores only
        kw = dict(durum="UNDER_INVESTIGATION" if ui else "gecerli", uyari=_D40 if ui else None, seed=s)
        if tot != split_n:
            flag("KIRMIZI", "diag_toplam", f"{src} {loc}: sum(n)={tot} != split_n={split_n}")
        base = f"V.diag.wday.CIC18.s{s}.{proto}.{sp}"
        xev(f"{base}.split_n", "split_n", "veri-denetimi", "CIC18", split_n, src, loc, "CSV column split_n", **kw)
        xev(f"{base}.attack_n", "attack_n", "veri-denetimi", "CIC18", att_n, src, loc, "derived: sum(n | attack != Benign)", **kw)
        xev(f"{base}.attack_prevalence", "attack_prevalence", "veri-denetimi", "CIC18", att_n / split_n, src, loc,
            "derived: attack_n / split_n", **kw)
        xev(f"{base}.n_attack_classes", "n_attack_classes", "veri-denetimi", "CIC18",
            sum(1 for a, _, _, _ in L if a != "Benign"), src, loc, "derived: count(attack classes with n>0)", **kw)
        if att_n:
            xev(f"{base}.bot_infil_share_of_attacks", "bot_infil_share", "veri-denetimi", "CIC18", bi / att_n, src, loc,
                "derived: (n_Bot + n_Infilteration) / attack_n", **kw)
        prev[(s, proto, sp)] = att_n / split_n
    # skor dosyasıyla çapraz denetim (aynı satırlar -> aynı prevalans)
    idx = {(r["cell"], r["seed"]): r["value"] for r in rows
           if r["target"] == "GraphIDS" and r["dataset"] == "CIC18" and r["metric"] == "test_attack_frac"}
    for (s, proto, sp), v in prev.items():
        if sp != "test":
            continue
        cell = {"within_day": "P3b_wday", "stratified": "P0w2"}.get(proto)
        if (cell, s) in idx:
            ok = abs(idx[(cell, s)] - v) < 1e-9
            flag("BILGI" if ok else "KIRMIZI", "diag_npz_prevalans",
                 f"composition {proto} test s{s} prevalence {v:.6f} vs {cell} score file {idx[(cell, s)]:.6f} -> "
                 f"{'identical (split rebuild verified)' if ok else 'MISMATCH (split rebuild not identical)'}")


def _cell_kw(cell, seed):
    t = ("GraphIDS", "CIC18", cell)
    ui = t in UNDER_INVESTIGATION
    kw = dict(durum="UNDER_INVESTIGATION" if ui else "gecerli", uyari=UNDER_INVESTIGATION.get(t), seed=seed, hucre=cell)
    if t in COMPOSITION:
        kw["rapor_kosulu"] = COMPOSITION[t]
    return kw


def diag_perclass():
    """D43: sınıf başına GraphIDS tespiti (scripts/diag_perclass_eval.py -> results/diag/perclass_<cell>_s<seed>.json).
    perclass_late_* dosyaları diag_late() tarafından okunur."""
    files = sorted(f for f in glob.glob(str(DIAG / "perclass_*_s[0-9].json"))
                   if not os.path.basename(f).startswith("perclass_late_"))
    logged = {(r["cell"], r["seed"]): (r["value"], r["source_file"], r["source_loc"]) for r in rows
              if r["target"] == "GraphIDS" and r["dataset"] == "CIC18" and r["metric"] == "macro_f1"}
    f1_ok, f1_bad, n_ok, n_bad = [], [], 0, []
    for fp in files:
        m = re.match(r"perclass_(.+)_s(\d)\.json$", os.path.basename(fp))
        if not m:
            continue
        cell, seed = m.group(1), int(m.group(2))
        if ("GraphIDS", "CIC18", cell) not in cellmeta:
            flag("SARI", "perclass_kayitsiz", f"{rel(fp)}: unknown GraphIDS CIC18 cell '{cell}' — skipped")
            continue
        js = json.loads(Path(fp).read_text(encoding="utf-8"))
        L = Path(fp).read_text(encoding="utf-8").splitlines()
        src = rel(fp)
        PERCLASS[(cell, seed)] = dict(js=js, src=src, L=L)
        kw = _cell_kw(cell, seed)
        base = f"V.diag.perclass.CIC18.{cell}.s{seed}"
        for k in ("threshold", "n_test", "test_attack_frac", "macro_f1", "pr_auc", "benign_fpr"):
            if k in js:
                xev(f"{base}.{k}", k, "GraphIDS", "CIC18", js[k], src, f"satir {json_line(L, k)}, anahtar {k}",
                    "JSON field (direct); checkpoint re-scored with attack-class codes as edge labels "
                    "(scripts/diag_perclass_eval.py); loader order differs from the original run", **kw)
        mname = {"n": "perclass_n", "flagged_at_thr": "perclass_tpr_at_thr", "frac_above_benign_q99": "perclass_tpr_at_1pct_fpr",
                 "q50": "perclass_err_q50"}
        how = {"n": "JSON field (direct): test flows of this class",
               "flagged_at_thr": "JSON field (direct): mean(error > run threshold | class) (benign: FPR at threshold)",
               "frac_above_benign_q99": "JSON field (direct) = TPR at 1% benign FPR: mean(error > q99 of the run's benign "
                                        "TEST errors | class); threshold- and validation-free",
               "q50": "JSON field (direct): median reconstruction error of the class"}
        for cls, d in js.get("per_class", {}).items():
            for k in ("n", "flagged_at_thr", "frac_above_benign_q99", "q50"):
                if k in d:
                    xev(f"{base}.{cls}.{k}", mname[k], "GraphIDS", "CIC18", d[k], src,
                        f"satir {json_line(L, k, cls)}, anahtar per_class.{cls}.{k}", how[k], **kw)
        # eşik, orijinal koşumun skor dosyasındakiyle aynı olmalı (aynı checkpoint)
        thr0 = next((r["value"] for r in rows if (r["target"], r["dataset"], r["cell"], r["seed"], r["metric"]) ==
                     ("GraphIDS", "CIC18", cell, seed, "threshold")), None)
        if thr0 is not None and "threshold" in js and abs(thr0 - js["threshold"]) > 1e-6 * max(1e-9, abs(thr0)):
            flag("KIRMIZI", "perclass_esik", f"{src}: threshold {js['threshold']} != score file {thr0}")
        # yeniden skorlama orijinal koşumu vermeli: macro-F1 log değerine 0.002 içinde
        if (cell, seed) in logged and "macro_f1" in js:
            v0, s0, l0 = logged[(cell, seed)]
            (f1_ok if abs(js["macro_f1"] - v0) <= 0.002 else f1_bad).append(
                f"{cell} s{seed} {js['macro_f1']:.4f} vs {v0:.4f}")
        elif "macro_f1" in js:
            flag("SARI", "perclass_f1_logsuz", f"{src}: no logged GraphIDS macro-F1 for {cell} s{seed} to cross-check")
        # sınıf sayıları, bölme yeniden kurulumu (composition CSV) ile aynı olmalı
        proto = COMP_PROTO.get(cell)
        if proto and (proto, seed) in COMP_TEST_N:
            for cls, d in js.get("per_class", {}).items():
                ref = COMP_CLASS_N.get((proto, seed, cls), (0, None))[0]
                if int(d["n"]) == ref:
                    n_ok += 1
                else:
                    n_bad.append(f"{cell} s{seed} {cls}: {d['n']} vs {ref}")
            if js.get("n_test") != COMP_TEST_N[(proto, seed)][0]:
                n_bad.append(f"{cell} s{seed} n_test {js.get('n_test')} vs {COMP_TEST_N[(proto, seed)][0]}")
    PERCLASS_FILES.extend(files)
    flag("BILGI" if not f1_bad else "KIRMIZI", "perclass_f1_replikasyon",
         f"per-class re-score macro-F1 vs logged GraphIDS value (tolerance 0.002): {len(f1_ok)} OK [{'; '.join(f1_ok)}]"
         + (f"; MISMATCH [{'; '.join(f1_bad)}]" if f1_bad else ""))
    flag("BILGI" if not n_bad else "KIRMIZI", "perclass_sinif_sayisi",
         f"per-class test counts vs split rebuild (wday_cic18_composition.csv): {n_ok} class counts identical"
         + (f"; MISMATCH {n_bad}" if n_bad else ""))
    flag("BILGI", "perclass_durum", f"D43 per-class diagnostics ingested: {len(PERCLASS)} file(s) "
         f"({', '.join(f'{c}_s{s}' for c, s in sorted(PERCLASS)) or 'none'})")


def diag_late():
    """D43: P0 test akışları, gün-içi bölmenin TEST diliminde olup olmadığına göre (early/late) — perclass_late_P0w2_s*.json."""
    files = sorted(glob.glob(str(DIAG / "perclass_late_*_s[0-9].json")))
    chk_ok, chk_bad, chk_na = [], [], []
    for fp in files:
        m = re.match(r"perclass_late_(.+)_s(\d)\.json$", os.path.basename(fp))
        cell, seed = m.group(1), int(m.group(2))
        js = json.loads(Path(fp).read_text(encoding="utf-8"))
        L = Path(fp).read_text(encoding="utf-8").splitlines()
        src = rel(fp)
        LATE[(cell, seed)] = dict(js=js, src=src)
        kw = _cell_kw(cell, seed)
        base = f"V.diag.late.CIC18.{cell}.s{seed}"
        for k in ("threshold", "n_test", "n_late_in_sample", "benign_q99_all", "benign_q99_late"):
            if k in js:
                xev(f"{base}.{k}", k, "GraphIDS", "CIC18", js[k], src, f"satir {json_line(L, k)}, anahtar {k}",
                    "JSON field (direct); scripts/diag_perclass_late.py (late = last 10% of each UTC day, exact "
                    "reproduction of dataloaders._split_within_day)", **kw)
        how = {"n": "JSON field (direct): P0 test flows of this class and day position",
               "flagged_at_thr": "JSON field (direct): mean(error > run threshold | group)",
               "tpr_at_benign_q99_all": "JSON field (direct) = TPR at 1% benign FPR with the q99 of ALL benign P0 test errors",
               "tpr_at_benign_q99_late": "JSON field (direct): TPR with the q99 of LATE-day benign P0 test errors",
               "q50": "JSON field (direct): median error of the group"}
        tot = 0
        for grp, d in js.get("groups", {}).items():
            cls, per = grp.rsplit("|", 1)
            tot += int(d.get("n", 0))
            for k in ("n", "flagged_at_thr", "tpr_at_benign_q99_all", "tpr_at_benign_q99_late", "q50"):
                if k in d:
                    xev(f"{base}.{cls}.{per}.{k}", f"late_{k}", "GraphIDS", "CIC18", d[k], src,
                        f"satir {json_line(L, k, grp)}, anahtar groups.{grp}.{k}", how[k], periyot=per, **kw)
        if tot != js.get("n_test"):
            flag("KIRMIZI", "late_toplam", f"{src}: sum of group n {tot} != n_test {js.get('n_test')}")
        # erken+geç sınıf sayıları = perclass dosyası sınıf sayıları (aynı checkpoint, aynı test bölmesi)
        pc = PERCLASS.get((cell, seed))
        if pc:
            for cls, d in pc["js"]["per_class"].items():
                n_el = sum(int(g["n"]) for k, g in js["groups"].items() if k.rsplit("|", 1)[0] == cls)
                if n_el != int(d["n"]):
                    flag("KIRMIZI", "late_sinif_sayisi", f"{src}: {cls} early+late n {n_el} != per-class n {d['n']}")
        # n_late_in_sample == gün-içi bölmenin test n'i (composition CSV, aynı seed)
        ref = COMP_TEST_N.get(("within_day", seed))
        if ref is None:
            chk_na.append(f"s{seed}")
        elif int(js.get("n_late_in_sample", -1)) == ref[0]:
            chk_ok.append(f"s{seed} {ref[0]}")
        else:
            chk_bad.append(f"s{seed} {js.get('n_late_in_sample')} vs {ref[0]}")
    if files:
        flag("BILGI" if not chk_bad else "KIRMIZI", "late_n_test_esit",
             f"n_late_in_sample == within-day test n (wday_cic18_composition.csv): OK [{', '.join(chk_ok)}]"
             + (f"; MISMATCH [{', '.join(chk_bad)}]" if chk_bad else "")
             + (f"; not checkable (no composition rows for this seed) [{', '.join(chk_na)}]" if chk_na else ""))


def diag_counterfactual():
    """D43: bileşim karşı-olgusu (scripts/diag_composition_counterfactual.py) -> D.mech.wday.CIC18.counterfactual.*"""
    p = DIAG / "composition_counterfactual.csv"
    if not p.exists():
        flag("SARI", "diag_yok", f"{rel(p)} missing — D43 counterfactual not ingested")
        return
    src = rel(p)
    how = {"p0_native": "CSV cell: attack TPR at 1% benign FPR of the P0 model on its own test mix",
           "p0_reweight": "CSV cell: P0 per-class TPR@1%FPR (all flows) re-weighted to the within-day test attack mix",
           "p0_reweight_late": "CSV cell: P0 per-class TPR@1%FPR of LATE-day flows re-weighted to the within-day attack mix "
                               "(classes without late flows fall back to the all-flow rate; column late_fallback)",
           "wday_actual": "CSV cell: attack TPR at 1% benign FPR of the within-day model on its own test slice",
           "wday_attack_n": "CSV cell: attack flows in the within-day test slice",
           "wday_bot_share": "CSV cell: Bot share of within-day test attacks",
           "wday_infil_share": "CSV cell: Infilteration share of within-day test attacks"}
    base = "D.mech.wday.CIC18.counterfactual"
    for idx, r in enumerate(read_csv_rows(p)):
        line = idx + 2
        a, b = int(r["p0_seed"]), int(r["wday_seed"])
        for col in how:
            v = float(r[col])
            CF.setdefault(col, []).append((a, b, v, line))
            xev(f"{base}.p{a}_w{b}.{col}", f"counterfactual_{col}", "GraphIDS", "CIC18", v, src, f"satir {line}, sutun {col}",
                how[col], hucre="P0w2 x P3b_wday", p0_seed=a, wday_seed=b, late_fallback=r.get("late_fallback") or None)
    for col in ("p0_native", "p0_reweight", "p0_reweight_late", "wday_actual"):
        L = CF.get(col, [])
        if not L:
            continue
        v = np.array([x[2] for x in L])
        loc = f"satir {L[0][3]}-{L[-1][3]}, sutun {col} ({len(L)} P0 x within-day seed pairs)"
        for stat, val in (("mean", float(v.mean())), ("median", float(np.median(v))), ("min", float(v.min())),
                          ("max", float(v.max())), ("n", len(v))):
            xev(f"{base}.{col}.{stat}", f"counterfactual_{col}", "GraphIDS", "CIC18", val, src, loc,
                f"{stat} over pairs (p0_native repeats once per within-day seed and wday_actual once per P0 seed, "
                f"so their mean equals the mean over distinct seeds)", hucre="P0w2 x P3b_wday")
    # P0 seed başına geç-akış karşı-olgusu aralığı (D43: '4/5 P0 seeds 0.001-0.070; s4 0.427')
    for a in sorted({x[0] for x in CF.get("p0_reweight_late", [])}):
        L = [x for x in CF["p0_reweight_late"] if x[0] == a]
        v = np.array([x[2] for x in L])
        for stat, val in (("min", float(v.min())), ("max", float(v.max()))):
            xev(f"{base}.p0_reweight_late.by_p0.s{a}.{stat}", "counterfactual_p0_reweight_late", "GraphIDS", "CIC18", val,
                src, f"satir {', '.join(str(x[3]) for x in L)}, sutun p0_reweight_late (p0_seed={a})",
                f"{stat} over within-day seeds for P0 seed {a}", hucre="P0w2 x P3b_wday", p0_seed=a)


def _pool_rate(items):
    """items: [(n, rate)] -> (n-ağırlıklı oran, toplam n); toplam n=0 ise (None, 0)."""
    n = sum(x[0] for x in items)
    return ((sum(x[0] * x[1] for x in items) / n) if n else None), n


def diag_pool():
    """D43: n-ağırlıklı havuzlanmış sınıf-grubu oranları (türetilmiş kayıt + formül) ve karşı-olgu çapraz denetimi."""
    known = {c for _, _, cs in CLASS_GROUPS for c in cs}
    groups = CLASS_GROUPS + [("all", "All attacks", None)]
    unk = set()
    # perclass: hücre x seed
    for (cell, seed), P in sorted(PERCLASS.items()):
        pcls = {c: d for c, d in P["js"]["per_class"].items() if c != "Benign"}
        unk |= set(pcls) - known
        att_n = sum(int(d["n"]) for d in pcls.values())
        kw = _cell_kw(cell, seed)
        for g, _, cs in groups:
            members = [c for c in pcls if (cs is None or c in cs)]
            rate, n = _pool_rate([(int(pcls[c]["n"]), float(pcls[c]["frac_above_benign_q99"])) for c in members])
            POOL.setdefault(("pc", cell, g, "all"), {})[seed] = (rate, n)
            idb = f"V.diag.perclass.CIC18.{cell}.s{seed}.pool.{g}"
            srcids = ", ".join(f"V.diag.perclass.CIC18.{cell}.s{seed}.{c}.{{n,frac_above_benign_q99}}" for c in members) or "none"
            xev(f"{idb}.n", "pool_n", "GraphIDS", "CIC18", n, P["src"], srcids, "derived: sum_c n_c over the group's classes",
                **kw)
            if att_n:
                xev(f"{idb}.share_of_attacks", "pool_share_of_test_attacks", "GraphIDS", "CIC18", n / att_n, P["src"],
                    f"{idb}.n / sum of attack-class n", "derived: n_group / n_attacks (test slice)", **kw)
            if rate is not None:
                xev(f"{idb}.tpr_at_1pct_fpr", "pool_tpr_at_1pct_fpr", "GraphIDS", "CIC18", rate, P["src"], srcids,
                    "derived (n-weighted pooling): sum_c n_c * frac_above_benign_q99_c / sum_c n_c", **kw)
    # late: hücre x seed x periyot
    for (cell, seed), Lt in sorted(LATE.items()):
        kw = _cell_kw(cell, seed)
        gr = {}
        for k, d in Lt["js"]["groups"].items():
            cls, per = k.rsplit("|", 1)
            if cls != "Benign":
                gr.setdefault(per, {})[cls] = d
                unk |= {cls} - known
        for per in ("early", "late"):
            pcls = gr.get(per, {})
            for g, _, cs in groups:
                members = [c for c in pcls if (cs is None or c in cs)]
                rate, n = _pool_rate([(int(pcls[c]["n"]), float(pcls[c]["tpr_at_benign_q99_all"])) for c in members])
                POOL.setdefault(("late", cell, g, per), {})[seed] = (rate, n)
                idb = f"V.diag.late.CIC18.{cell}.s{seed}.pool.{g}.{per}"
                srcids = ", ".join(f"V.diag.late.CIC18.{cell}.s{seed}.{c}.{per}.{{n,tpr_at_benign_q99_all}}" for c in members) or "none"
                xev(f"{idb}.n", "pool_n", "GraphIDS", "CIC18", n, Lt["src"], srcids, "derived: sum_c n_c", periyot=per, **kw)
                if rate is not None:
                    xev(f"{idb}.tpr_at_1pct_fpr", "pool_tpr_at_1pct_fpr", "GraphIDS", "CIC18", rate, Lt["src"], srcids,
                        "derived (n-weighted pooling): sum_c n_c * tpr_at_benign_q99_all_c / sum_c n_c", periyot=per, **kw)
    if unk:
        flag("SARI", "perclass_bilinmeyen_sinif", f"attack classes outside CLASS_GROUPS (counted only in 'all'): {sorted(unk)}")
    # seed'ler üzerinde özet (tab:perclass-cic18 hücreleri)
    for (kind, cell, g, per), sv in sorted(POOL.items()):
        vals = [(s, r) for s, (r, n) in sorted(sv.items()) if r is not None]
        pref = (f"V.diag.perclass.CIC18.{cell}.agg.pool.{g}" if kind == "pc" else f"V.diag.late.CIC18.{cell}.agg.pool.{g}.{per}")
        kw = _cell_kw(cell, None)
        kw.pop("seed")
        if vals:
            v = np.array([x[1] for x in vals])
            seeds = [x[0] for x in vals]
            if kind == "pc":
                loc = "; ".join(f"V.diag.perclass.CIC18.{cell}.s{s}.pool.{g}.tpr_at_1pct_fpr" for s in seeds)
            else:
                loc = "; ".join(f"V.diag.late.CIC18.{cell}.s{s}.pool.{g}.{per}.tpr_at_1pct_fpr" for s in seeds)
            for stat, val in (("mean", float(v.mean())), ("min", float(v.min())), ("max", float(v.max())), ("n", len(v))):
                xev(f"{pref}.tpr_at_1pct_fpr.{stat}", "pool_tpr_at_1pct_fpr", "GraphIDS", "CIC18", val, "evidence/evidence.json",
                    loc, f"{stat} over seeds {seeds} of the n-weighted pooled rate", seeds=seeds, **kw)
        if kind == "pc":
            sh = [(s, ev_x(f"V.diag.perclass.CIC18.{cell}.s{s}.pool.{g}.share_of_attacks")) for s in sorted(sv)]
            sh = [x for x in sh if x[1] is not None]
            if sh:
                xev(f"{pref}.share_of_attacks.mean", "pool_share_of_test_attacks", "GraphIDS", "CIC18",
                    float(np.mean([x[1] for x in sh])), "evidence/evidence.json",
                    "; ".join(f"V.diag.perclass.CIC18.{cell}.s{s}.pool.{g}.share_of_attacks" for s, _ in sh),
                    f"mean over seeds {[x[0] for x in sh]}", seeds=[x[0] for x in sh], **kw)
    # karşı-olgu çapraz denetimi: CSV sütunları, defterdeki sınıf kayıtlarından yeniden hesaplanır
    worst = defaultdict(float)
    nchk = 0
    for (a, b, v, line) in CF.get("p0_native", []):
        P, W, Lt = PERCLASS.get(("P0w2", a)), PERCLASS.get(("P3b_wday", b)), LATE.get(("P0w2", a))
        if not (P and W and Lt):
            continue
        Pc, Wc, G = P["js"]["per_class"], W["js"]["per_class"], Lt["js"]["groups"]
        att = {c: int(d["n"]) for c, d in Wc.items() if c != "Benign"}
        N = sum(att.values())
        def lr(c):
            g = G.get(c + "|late")
            return g["tpr_at_benign_q99_all"] if g and g.get("n", 0) > 0 else Pc[c]["frac_above_benign_q99"]
        mine = {"p0_native": POOL[("pc", "P0w2", "all", "all")][a][0],
                "wday_actual": POOL[("pc", "P3b_wday", "all", "all")][b][0],
                "p0_reweight": sum(att[c] / N * Pc[c]["frac_above_benign_q99"] for c in att),
                "p0_reweight_late": sum(att[c] / N * lr(c) for c in att),
                "wday_bot_share": att.get("Bot", 0) / N, "wday_infil_share": att.get("Infilteration", 0) / N,
                "wday_attack_n": N}
        for col, val in mine.items():
            ref = next(x[2] for x in CF[col] if x[0] == a and x[1] == b)
            worst[col] = max(worst[col], abs(ref - val))
        nchk += 1
    if nchk:
        bad = {k: v for k, v in worst.items() if v > 1e-9}
        flag("BILGI" if not bad else "KIRMIZI", "counterfactual_yeniden_hesap",
             f"composition_counterfactual.csv recomputed from per-class records for {nchk} pairs; max |diff| per column: "
             + ", ".join(f"{k} {v:.1e}" for k, v in sorted(worst.items())) + (f" -> MISMATCH {sorted(bad)}" if bad else " -> identical"))


def defect_e9():
    """D42: NEGSC yayımlanmış rapor hücresi target_names'i yalnız test etiketlerinden kurar -> gün-içi bölmede ValueError (E9)."""
    lp = RES / "negsc" / "cic18_P3b_wday_s0.log"
    found_e9 = False
    if lp.exists():
        li, m = find_line(lp, r"ValueError: Number of classes, (\d+), does not match size of target_names, (\d+)")
        if m:
            found_e9 = True
            xev("K.NEGSC.E9.n_classes_in_report", "n_classes_true_or_pred", "NEGSC", "CIC18", int(m.group(1)), rel(lp),
                f"satir {li}", "log line regex (traceback of the published report cell, P3b_wday s0, before patch E9)")
            xev("K.NEGSC.E9.n_target_names", "n_target_names", "NEGSC", "CIC18", int(m.group(2)), rel(lp), f"satir {li}",
                "log line regex: target_names = classes present in the within-day TEST labels only")
    if not found_e9:
        st = R / "STATE.md"
        li, m = find_line(st, r"(\d+) classes vs (\d+) target names") if st.exists() else (None, None)
        if m:
            xev("K.NEGSC.E9.n_classes_in_report", "n_classes_true_or_pred", "NEGSC", "CIC18", int(m.group(1)), rel(st),
                f"satir {li}", "STATE D42 record of pre-E9 P3b_wday s0 ValueError (live log overwritten by post-E9 rerun)")
            xev("K.NEGSC.E9.n_target_names", "n_target_names", "NEGSC", "CIC18", int(m.group(2)), rel(st), f"satir {li}",
                "STATE D42 record: target_names = classes present in the within-day TEST labels only")
        else:
            flag("SARI", "e9_iz_yok", f"{rel(lp)}: E9 ValueError line not found in log or STATE.md")
    nb = R / "repos" / "NEGSC" / "NEGSC.ipynb"
    li, m = find_line(nb, r'^\s*"target_names = np\.unique\(test_lbls\)\\n"')
    if m:
        xev("K.NEGSC.E9.notebook_line", "notebook_line", "NEGSC", None, li, rel(nb), f"satir {li}",
            "line of 'target_names = np.unique(test_lbls)' in the released report cell (cell 38; classification_report on the next line)")
    cp = R / "scripts" / "negsc_convert.py"
    li, m = find_line(cp, r'patch\(38, "target_names = np\.unique\(test_lbls\)"')
    if m:
        xev("K.NEGSC.E9.patch_line", "patch_line", "NEGSC", None, li, rel(cp), f"satir {li}",
            "patch E9: target_names = np.unique(list(test_lbls) + list(preds)) (print-only cell; metrics unchanged)")
    else:
        flag("SARI", "e9_yama_yok", f"{rel(cp)}: patch E9 not found")


def defect_e10():
    """D45/D46: NEGSC sub_loss_batch crashes with RuntimeError when P1 deduplication yields <2 sampled subgraphs."""
    arch = RES / "negsc" / "pre_E10_crashes"
    crashes_p1, crashes_p13b, crashes_all = [], [], []
    if arch.exists():
        for p in sorted(arch.glob("cic18_*.log")):
            li, m = find_line(p, r"RuntimeError: random_ expects 'from' to be less than 'to', but got from=0 >= to=0")
            if m:
                crashes_all.append(p.name)
                if "_P1dedup_" in p.name:
                    crashes_p1.append(p.name)
                elif "_P13b_dedup_wday_" in p.name:
                    crashes_p13b.append(p.name)
    if crashes_all:
        xev("K.NEGSC.E10.n_crashes_total", "n_crashes_dedup", "NEGSC", "CIC18", len(crashes_all), rel(arch),
            f"{len(crashes_all)} logs", "pre-E10 logs matching sub_loss_batch RuntimeError (from=0 >= to=0)")
        xev("K.NEGSC.E10.n_crashes_p1dedup", "n_crashes_p1dedup", "NEGSC", "CIC18", len(crashes_p1), rel(arch),
            ", ".join(crashes_p1), "pre-E10 P1dedup seeds failing in sub_loss_batch")
        xev("K.NEGSC.E10.n_crashes_p13b", "n_crashes_p13b", "NEGSC", "CIC18", len(crashes_p13b), rel(arch),
            ", ".join(crashes_p13b), "pre-E10 P13b_dedup_wday seeds failing in sub_loss_batch")
    else:
        flag("SARI", "e10_iz_yok", f"{rel(arch)}: no pre-E10 sub_loss_batch RuntimeError logs found")
    nb = R / "repos" / "NEGSC" / "NEGSC.ipynb"
    li, m = find_line(nb, r'th\.randint\(0,\s*len\(sub_g1\)-1')
    if m:
        xev("K.NEGSC.E10.notebook_line", "notebook_line", "NEGSC", None, li, rel(nb), f"satir {li}",
            "line of 'th.randint(0, len(sub_g1)-1, ...)' in sub_loss_batch (crashes when len(sub_g1) < 2)")
    cp = R / "scripts" / "negsc_convert.py"
    li, m = find_line(cp, r'if len\(node_neighbor_cen\) < 2:.*# E10')
    if m:
        xev("K.NEGSC.E10.patch_line", "patch_line", "NEGSC", None, li, rel(cp), f"satir {li}",
            "patch E10: skip degenerate contrastive-loss batch when sub_sam returns <2 subgraphs")
    else:
        flag("SARI", "e10_yama_yok", f"{rel(cp)}: patch E10 not found")
    # Post-E10 skip counts from completed NEGSC logs
    skips_by_cell = {}
    for cell, _ in NEGSC_CELLS:
        cnts = []
        for s in range(5):
            lp = RES / "negsc" / f"cic18_{cell}_s{s}.log"
            if lp.exists():
                cnts.append(len(re.findall(r"\[E10\]", lp.read_text(encoding="utf-8", errors="replace"))))
        skips_by_cell[cell] = cnts
    tot_skips = sum(sum(v) for v in skips_by_cell.values())
    if tot_skips > 0:
        xev("K.NEGSC.E10.post_patch_skips_total", "n_e10_skips_total", "NEGSC", "CIC18", tot_skips,
            rel(RES / "negsc"), "cic18_*_s*.log", "total [E10] degenerate-batch skips across all 20 completed NEGSC logs")
        p1_sk = skips_by_cell.get("P1dedup", [])
        if p1_sk:
            xev("K.NEGSC.E10.post_patch_skips_p1dedup", "n_e10_skips_p1dedup", "NEGSC", "CIC18", sum(p1_sk),
                rel(RES / "negsc"), f"P1dedup s0-s4: {p1_sk}", "total [E10] skips in P1dedup (5 seeds)")
            xev("K.NEGSC.E10.post_patch_skips_p1dedup_min", "n_e10_skips_min", "NEGSC", "CIC18", min(p1_sk),
                rel(RES / "negsc"), f"P1dedup s0-s4: {p1_sk}", "min per-seed [E10] skips in P1dedup")
            xev("K.NEGSC.E10.post_patch_skips_p1dedup_max", "n_e10_skips_max", "NEGSC", "CIC18", max(p1_sk),
                rel(RES / "negsc"), f"P1dedup s0-s4: {p1_sk}", "max per-seed [E10] skips in P1dedup")
        p13_sk = skips_by_cell.get("P13b_dedup_wday", [])
        if p13_sk:
            xev("K.NEGSC.E10.post_patch_skips_p13b", "n_e10_skips_p13b", "NEGSC", "CIC18", sum(p13_sk),
                rel(RES / "negsc"), f"P13b_dedup_wday s0-s4: {p13_sk}", "total [E10] skips in P13b_dedup_wday (5 seeds)")


def diag_negsc_composition():
    """D49: Per-class test composition and class F1s parsed from completed NEGSC classification reports."""
    row_re = re.compile(r"^\s*([A-Za-z0-9_\-\s]+?)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)\s*$")
    for cell, _ in NEGSC_CELLS:
        hs_sh, att_sh, hoic_f1, ssh_f1, bot_f1, inf_f1 = [], [], [], [], [], []
        for s in range(5):
            lp = RES / "negsc" / f"cic18_{cell}_s{s}.log"
            if not lp.exists():
                continue
            lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
            hdrs = [i for i, l in enumerate(lines) if "precision" in l and "support" in l]
            if not hdrs:
                continue
            cls = {}
            for l in lines[hdrs[-1] + 1:]:
                if "accuracy" in l:
                    break
                m = row_re.match(l)
                if m:
                    cls[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)))
            tot = sum(v[3] for v in cls.values())
            ben = cls.get("Benign", (0, 0, 0, 0))[3]
            att = tot - ben
            if tot <= 0 or att <= 0:
                continue
            att_sh.append(att / tot)
            hs = cls.get("DDOS_attack-HOIC", (0, 0, 0, 0))[3] + cls.get("SSH-Bruteforce", (0, 0, 0, 0))[3]
            hs_sh.append(hs / att)
            for nm, lst in (("DDOS_attack-HOIC", hoic_f1), ("SSH-Bruteforce", ssh_f1),
                            ("Bot", bot_f1), ("Infilteration", inf_f1)):
                if nm in cls and cls[nm][3] > 0:
                    lst.append(cls[nm][2])
        if hs_sh:
            src = rel(RES / "negsc")
            for k, arr, desc in (
                ("test_attack_frac", att_sh, "mean directed-edge attack share in NEGSC test classification report"),
                ("hoic_ssh_share", hs_sh, "mean share of DDOS_attack-HOIC + SSH-Bruteforce among NEGSC test attacks"),
                ("hoic_f1", hoic_f1, "mean DDOS_attack-HOIC F1 across seeds"),
                ("ssh_f1", ssh_f1, "mean SSH-Bruteforce F1 across seeds"),
                ("bot_f1", bot_f1, "mean Bot F1 across seeds"),
                ("infil_f1", inf_f1, "mean Infilteration F1 across seeds"),
            ):
                if arr:
                    xev(f"V.diag.negsc.CIC18.{cell}.{k}.mean", k, "NEGSC", "CIC18", float(np.mean(arr)),
                        src, f"cic18_{cell}_s0..s4.log (n={len(arr)})", desc, hucre=cell)


def defect_worker_s0():
    """M3: Extract wandb threshold and val_loss for UNSW P0 (6 workers) vs P0w1 (1 worker) seed 0."""
    for tag, key_pref in (("P0", "w6"), ("P0w1", "w1")):
        lp = RES / "gpu" / f"graphids_unsw_{tag}_s0.log"
        if not lp.exists():
            continue
        for fld in ("test_threshold", "val_loss", "train_loss", "val_pr_auc"):
            li, m = find_line(lp, rf"wandb:\s+{fld}\s+([0-9.eE+-]+)")
            if m:
                xev(f"K.GraphIDS.worker_s0.{key_pref}.{fld}", fld, "GraphIDS", "UNSW", float(m.group(1)),
                    rel(lp), f"satir {li}", f"wandb summary for UNSW {tag} seed 0 ({key_pref})")


def _yaml_flat(path):
    """GraphIDS YAML'ı ('key:\\n  value: X') -> {key: (value, satir)} (pyyaml gerektirmez)."""
    out, key = {}, None
    for i, ln in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        m = re.match(r"^(\w+):\s*$", ln)
        if m:
            key = m.group(1)
            continue
        m = re.match(r"^\s+value:\s*(.*)$", ln)
        if m and key:
            raw = m.group(1).strip()
            try:
                v = int(raw)
            except ValueError:
                try:
                    v = float(raw)
                except ValueError:
                    v = None if raw in ("null", "None", "~") else raw
            out[key] = (v, i)
            key = None
    return out


def config_entries():
    """setup.tex'in kullandığı ayar/sürüm sayıları (C.*) — her biri kaynak dosya + satırla."""
    # NEGSC ön-örneklem boyutları
    p = RES / "negsc" / "presample.log"
    if p.exists():
        blk, cur = {}, None
        for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
            m = re.match(r"read (\d+) rows", ln)
            if m:
                n = int(m.group(1))
                cur = "orig" if n == ev_raw("V.CIC18.prep.rows") else ("dedup" if n == ev_raw("V.CIC18.prep.kept_rows") else f"src{n}")
                blk[cur] = dict(src_rows=(n, i), seeds=[])
                continue
            m = re.match(r"seed (\d+): (\d+) rows, attack share ([0-9.]+)", ln)
            if m and cur:
                blk[cur]["seeds"].append((int(m.group(1)), int(m.group(2)), float(m.group(3)), i))
        for kind, b in blk.items():
            ns = {x[1] for x in b["seeds"]}
            sh = {x[2] for x in b["seeds"]}
            loc = f"satir {b['seeds'][0][3]}-{b['seeds'][-1][3]} (seeds {[x[0] for x in b['seeds']]})"
            if len(ns) != 1:
                flag("SARI", "presample_degisken", f"{rel(p)} {kind}: seed-dependent sizes {sorted(ns)}")
            xev(f"C.NEGSC.presample.{kind}.rows", "presample_rows", "NEGSC", "CIC18", max(ns), rel(p), loc,
                "log line regex; identical for every seed" if len(ns) == 1 else "max over seeds (sizes differ!)")
            xev(f"C.NEGSC.presample.{kind}.attack_share", "presample_attack_share", "NEGSC", "CIC18", max(sh), rel(p), loc,
                "log line regex (4 decimals)")
            xev(f"C.NEGSC.presample.{kind}.source_rows", "presample_source_rows", "NEGSC", "CIC18", b["src_rows"][0], rel(p),
                f"satir {b['src_rows'][1]}", "log line regex ('read N rows')")
        # NEGSC sonuç JSON'ları: n_train + n_test = ön-örneklem
        for kind, cells in (("orig", ("P0", "P3b_wday")), ("dedup", ("P1dedup", "P13b_dedup_wday"))):
            if kind not in blk:
                continue
            tot = {}
            for r in rows:
                if r["target"] == "NEGSC" and r["cell"] in cells and r["metric"] in ("n_train", "n_test"):
                    tot[(r["cell"], r["seed"])] = tot.get((r["cell"], r["seed"]), 0) + r["value"]
            if not tot:
                continue
            ref = max(x[1] for x in blk[kind]["seeds"])
            bad = [k for k, v in tot.items() if int(v) != ref]
            flag("BILGI" if not bad else "KIRMIZI", "negsc_presample_tutarli",
                 f"NEGSC {kind}-data runs: n_train+n_test == presample size {ref} for {len(tot) - len(bad)}/{len(tot)} runs {bad or ''}")
    # GraphIDS öznitelik sayısı (log 'Number of features')
    for (t, ds), L in sorted(NFEAT.items()):
        vals = {x[0] for x in L}
        if len(vals) != 1:
            flag("KIRMIZI", "nfeat_degisken", f"GraphIDS {ds}: n_features differs across logs {sorted(vals)}")
        xev(f"C.GraphIDS.{ds}.n_features", "n_features", "GraphIDS", ds, L[0][0], L[0][1], f"satir {L[0][2]}",
            f"log line 'Number of features: N' (identical in all {len(L)} {ds} logs)" if len(vals) == 1 else "first log")
    # NEGSC sabit öznitelik genişliği (v2) + atılan IAT sütunları
    nb = R / "repos" / "NEGSC" / "NEGSC.ipynb"
    li, m = find_line(nb, r"MultiHeadGATLayer\(\s*in_dim,\s*e_dim,\s*(\d+)")
    if m:
        xev("C.NEGSC.feature_width_hardcoded", "feature_width", "NEGSC", None, int(m.group(1)), rel(nb), f"satir {li}",
            "hard-coded layer width in the released notebook (= v2 NetFlow feature count; also used at lines 788, 814-815)")
    hdr_f = R / "data" / "negsc" / "cic18_orig_s0.csv"
    if hdr_f.exists():
        with open(hdr_f, encoding="utf-8") as f:
            hdr = f.readline().strip().split(",")
        iat = [i + 1 for i, c in enumerate(hdr) if "_IAT_" in c]
        xev("C.NEGSC.n_iat_cols_dropped", "n_iat_cols", "NEGSC", "CIC18", len(iat), rel(hdr_f),
            f"header row, columns {iat[0]}-{iat[-1]}" if iat else "header row",
            "count of v3 columns containing '_IAT_' (dropped by patch E7, scripts/negsc_convert.py)")
        xev("C.NEGSC.csv_n_columns", "n_columns", "NEGSC", "CIC18", len(hdr), rel(hdr_f), "header row",
            "number of columns in the pre-sampled v3 csv (incl. IDs, timestamps, labels)")
    # GraphIDS YAML ayarları
    for ds, fn in (("UNSW", "NF-UNSW-NB15-v3.yaml"), ("CIC18", "NF-CSE-CIC-IDS2018-v3.yaml")):
        yp = R / "repos" / "GraphIDS" / "configs" / fn
        if not yp.exists():
            continue
        y = _yaml_flat(yp)
        for k in ("num_epochs", "patience", "learning_rate", "batch_size", "fanout", "window_size", "mask_ratio",
                  "fraction", "weight_decay", "edim_out", "num_layers", "ae_embedding_dim", "dropout", "ae_dropout"):
            if k in y:
                xev(f"C.GraphIDS.{ds}.yaml.{k}", f"yaml.{k}", "GraphIDS", ds, y[k][0], rel(yp), f"satir {y[k][1]}",
                    "published YAML value (unchanged)" + ("; null = full dataset" if y[k][0] is None else ""))
    # İşçi varsayılanı
    mp = R / "repos" / "GraphIDS" / "main.py"
    li, m = find_line(mp, r"recommended_workers\s*=\s*min\(cpu_count,\s*(\d+)\)")
    if m:
        cores = os.cpu_count()
        xev("C.GraphIDS.default_workers_cap", "default_workers_cap", "GraphIDS", None, int(m.group(1)), rel(mp), f"satir {li}",
            "released default: min(os.cpu_count(), cap)")
        xev("C.host.logical_cores", "logical_cores", "host", None, cores, "os.cpu_count()", "build-time call on the run host",
            "os.cpu_count() (same machine as all runs)")
        xev("C.GraphIDS.default_workers", "default_workers", "GraphIDS", None, min(cores, int(m.group(1))), rel(mp),
            f"satir {li} + C.host.logical_cores", "derived: min(logical cores, cap)")
    # NEGSC seed eşlemesi + epoch
    cp = R / "scripts" / "negsc_convert.py"
    for key, pat in (("sample", r"random_state=(\d+) \+ ARGS\.seed\)\", \"E5 frac/seed\""),
                     ("split", r"random_state=(\d+) \+ ARGS\.seed,stratify")):
        li, m = find_line(cp, pat)
        if m:
            xev(f"C.NEGSC.seed_offset.{key}", f"seed_offset_{key}", "NEGSC", None, int(m.group(1)), rel(cp), f"satir {li}",
                f"random_state = {m.group(1)} + s (s=0 reproduces the released constant)")
        else:
            flag("SARI", "negsc_seed_yok", f"{rel(cp)}: seed offset '{key}' not found")
    li, m = find_line(cp, r'"--epochs", type=int, default=(\d+)')
    if m:
        xev("C.NEGSC.epochs", "epochs", "NEGSC", None, int(m.group(1)), rel(cp), f"satir {li}",
            "default epochs (= released notebook num_epochs)")
        bad = [s for e, s in NEGSC_EPOCHS if e != int(m.group(1))]
        flag("BILGI" if not bad else "KIRMIZI", "negsc_epoch", f"NEGSC result JSONs with epochs={m.group(1)}: "
             f"{len(NEGSC_EPOCHS) - len(bad)}/{len(NEGSC_EPOCHS)} {bad or ''}")
    # XGB / RF ayarları
    xp = R / "scripts" / "baseline_xgb_gpu.py"
    li, m = find_line(xp, r'n_estimators=(\d+), max_depth=(\d+), learning_rate=([0-9.]+), tree_method="(\w+)"')
    if m:
        for k, v in (("n_estimators", int(m.group(1))), ("max_depth", int(m.group(2))), ("learning_rate", float(m.group(3))),
                     ("tree_method", m.group(4))):
            xev(f"C.XGBoost.{k}", k, "XGBoost", None, v, rel(xp), f"satir {li}", "source code literal")
    rp = R / "scripts" / "baseline_rf.py"
    li, m = find_line(rp, r'def main\(.*n_trees="(\d+)".*n_jobs="(\d+)"')
    if m:
        xev("C.RF.n_estimators", "n_estimators", "RF", None, int(m.group(1)), rel(rp), f"satir {li}", "default argument n_trees")
        xev("C.RF.n_jobs", "n_jobs", "RF", None, int(m.group(2)), rel(rp), f"satir {li}", "default argument n_jobs")
    li, m = find_line(rp, r'max_features="(\w+)"')
    if m:
        xev("C.RF.max_features", "max_features", "RF", None, m.group(1), rel(rp), f"satir {li}", "source code literal")
    # Yazılım sürümleri (kurulu paket meta verisi)
    for env, tag, pkg in ((".venv-gpu", "graphids_baselines", "torch"), (".venv-gpu", "graphids_baselines", "torch_geometric"),
                          (".venv-gpu", "graphids_baselines", "scikit_learn"), (".venv-gpu", "graphids_baselines", "xgboost"),
                          (".venv-negsc-gpu", "negsc", "torch"), (".venv-negsc-gpu", "negsc", "dgl"),
                          (".venv-negsc-gpu", "negsc", "scikit_learn")):
        sp = R / env / "Lib" / "site-packages"
        cands = sorted(glob.glob(str(sp / f"{pkg}-*.dist-info" / "METADATA"))) + \
            sorted(glob.glob(str(sp / f"{pkg}-*.egg-info" / "PKG-INFO")))
        if not cands:
            flag("SARI", "surum_yok", f"{env}: {pkg} metadata not found")
            continue
        li, m = find_line(cands[0], r"^Version:\s*(\S+)")
        if m:
            xev(f"C.sw.{tag}.{pkg}", "version", pkg, None, m.group(1), rel(cands[0]), f"satir {li}",
                f"installed package metadata in research/{env} (environment used by the runs)", birim="version")
    # Hedef commit'leri + lisans (PREREG §1; çalışma kopyası HEAD salt-okunur denetlendi)
    for tgt, pat in (("GraphIDS", r"lorenzo9uerra/GraphIDS@(\w+) \(([^)]+)\)"), ("NEGSC", r"renj-xu/NEGSC@(\w+) \(([^)]+)\)")):
        li, m = find_line(PREREG_F, pat)
        if m:
            xev(f"C.target.{tgt}.commit", "commit", tgt, None, m.group(1), rel(PREREG_F), f"satir {li}",
                "pinned commit (PREREG §1); working-copy HEAD equals it (git log -1, read-only, 2026-12-06)")
            xev(f"C.target.{tgt}.licence", "licence", tgt, None, m.group(2), rel(PREREG_F), f"satir {li}", "PREREG §1")
    # PREREG kapı eşikleri
    li, m = find_line(PREREG_F, r"within ±(\d+) pp.*±\d+[–-](\d+) pp = partially")
    if m:
        xev("C.gate.reproduced_max_pp", "gate_reproduced_max_pp", "PREREG", None, int(m.group(1)), rel(PREREG_F), f"satir {li}",
            "PREREG §4 replication gate")
        xev("C.gate.partial_max_pp", "gate_partial_max_pp", "PREREG", None, int(m.group(2)), rel(PREREG_F), f"satir {li}",
            "PREREG §4 replication gate (> this = not reproduced)")


def ev_raw(id_):
    for x in DL_CACHE:
        if x[0] == id_:
            return x[3]
    return None


def lit_negsc():
    """NEGSC yayımlanmış değerleri (NF-CSE-CIC-IDS2018-v2!) — notes/literature.md (arXiv v1 tabloları) -> L.NEGSC.*"""
    if not LITNOTE.exists():
        return
    li, m = find_line(LITNOTE, r"NEGSC, Tablo V \(arXiv v1\).*\|\s*([0-9.]+) / ([0-9.]+) / ([0-9.]+) / ([0-9.]+) \(%\)")
    if m:
        xev("L.NEGSC.CIC18v2.binary_f1", "binary_f1", "NEGSC", "CIC18v2", round(float(m.group(4)) / 100, 6), rel(LITNOTE),
            f"satir {li} (arXiv 2403.01501 v1 Table V, F1 {m.group(4)}%)",
            "authors' reported value on NF-CSE-CIC-IDS2018-v2 (NOT v3); context only, never in a numeric comparison table",
            kaynak="literatur", atif="xu2024applying")
    li, m = find_line(LITNOTE, r"NEGSC, Tablo VIII.*\|\s*([0-9.]+) / ([0-9.]+) \(%\)")
    if m:
        xev("L.NEGSC.CIC18v2.multi_weighted_f1", "multi_weighted_f1", "NEGSC", "CIC18v2", round(float(m.group(2)) / 100, 6),
            rel(LITNOTE), f"satir {li} (arXiv 2403.01501 v1 Table VIII, weighted F1 {m.group(2)}%)",
            "authors' reported value on NF-CSE-CIC-IDS2018-v2 (NOT v3); context only", kaynak="literatur",
            atif="xu2024applying")


MECH = [("P5", "GraphIDS", "UNSW", "P5_clean"), ("P5", "GraphIDS", "UNSW", "P5only_labelfree"),
        ("P6", "GraphIDS", "CIC18", "P6_unsw2cic18"), ("P6", "GraphIDS", "UNSW", "P6_cic182unsw"),
        ("P0", "GraphIDS", "CIC18", "P0w2"), ("P3b", "GraphIDS", "UNSW", "P3b_wday"),
        ("wday", "GraphIDS", "CIC18", "P3b_wday"), ("wday", "GraphIDS", "CIC18", "P3b_dedup_wday"),
        ("wday", "GraphIDS", "CIC18", "P5_clean")]
MECH_METRICS = ["test_benign_fpr_at_thr", "tpr_at_thr", "tpr_at_fpr1", "tpr_at_testbenign_q99", "test_attack_frac",
                "benign_q50_over_thr", "benign_q99_over_thr", "benign_err_q50", "threshold", "pred_attack_frac"]


def mech_entries():
    """D38 (P5 eşik kayması) ve D39 (P6 ölçek kayması) mekanizma sayıları: skor dosyası olan seed'ler üzerinde min/ort/maks."""
    for grp, t, ds, c in MECH:
        ui = (t, ds, c) in UNDER_INVESTIGATION
        for met in MECH_METRICS:
            rs = sorted((r for r in rows if (r["target"], r["dataset"], r["cell"], r["metric"]) == (t, ds, c, met)),
                        key=lambda r: r["seed"])
            if not rs:
                continue
            v = np.array([r["value"] for r in rs])
            seeds = [r["seed"] for r in rs]
            srcs = sorted({r["source_file"] for r in rs})
            base = f"D.mech.{grp}.{ds}.{c}.{met}"
            kw = dict(durum="UNDER_INVESTIGATION" if ui else "gecerli", uyari=UNDER_INVESTIGATION.get((t, ds, c)),
                      hucre=c, seeds=seeds)
            if (t, ds, c) in COMPOSITION:
                kw["rapor_kosulu"] = COMPOSITION[(t, ds, c)]
            loc =f"R.{t}.{ds}.{c}.s*.{met} for seeds {seeds}"
            for stat, val in (("min", float(v.min())), ("max", float(v.max())), ("mean", float(v.mean())), ("n", len(v))):
                xev(f"{base}.{stat}", met, t, ds, val, "; ".join(srcs) if len(srcs) <= 2 else f"{srcs[0]} … ({len(srcs)} files)",
                    loc, f"{stat} over seeds with a score file / JSON", **kw)
    # türetilmiş karşıtlık: P5_clean / P5only benign FPR
    a = [r["value"] for r in rows if (r["target"], r["dataset"], r["cell"], r["metric"]) ==
         ("GraphIDS", "UNSW", "P5_clean", "test_benign_fpr_at_thr")]
    b = [r["value"] for r in rows if (r["target"], r["dataset"], r["cell"], r["metric"]) ==
         ("GraphIDS", "UNSW", "P5only_labelfree", "test_benign_fpr_at_thr")]
    if a and b:
        xev("D.mech.P5.UNSW.fpr_ratio_clean_over_labelfree", "fpr_ratio", "GraphIDS", "UNSW", float(np.mean(a) / np.mean(b)),
            "evidence/evidence.json",
            "D.mech.P5.UNSW.P5_clean.test_benign_fpr_at_thr.mean / D.mech.P5.UNSW.P5only_labelfree.test_benign_fpr_at_thr.mean",
            "derived ratio of mean benign FPR at the label-free threshold (within-day drift vs no drift)")


def gate_entries():
    """PREREG §4 replikasyon kapısı: kategori + (CIC18) ölçülmemiş katkı hipotezleri uyarısı."""
    rmax = ev_x("C.gate.reproduced_max_pp")
    pmax = ev_x("C.gate.partial_max_pp")
    if rmax is None or pmax is None:
        flag("KIRMIZI", "kapi_esik_yok", "PREREG gate thresholds not parsed")
        return
    for t, ds, met, val, src, loc in LIT:
        ref = REF_CELL.get((t, ds))
        ag = AGG.get((t, ds, ref, met))
        if not ag:
            continue
        gap = ag["mean"] - val
        cat = ("reproduced" if abs(gap) <= rmax / 100 else
               ("partially reproduced" if abs(gap) <= pmax / 100 else "not reproduced"))
        cs = cell_status(t, ds, ref)
        if cs != "COMPLETE":
            cat += " (provisional, n<5)"
        role = "headline (PREREG gate)" if met == "macro_f1" else "secondary (informative only)"
        xev(f"G.{t}.{ds}.{met}.gate", f"replication_gate_{met}", t, ds, cat, "evidence/evidence.json",
            f"G.{t}.{ds}.{met}.replication_gap vs C.gate.reproduced_max_pp / C.gate.partial_max_pp",
            f"PREREG §4 category from |gap|; metric role: {role}; our cell {ref} (n={ag['n']}), paper value L.{t}.{ds}.{met}",
            atif=LIT_ATIF, uyari=GATE_HYPOTHESES.get((t, ds)) if cat.startswith("not") else None, hucre=ref,
            hucre_durumu=cs)
        flag("BILGI", "replikasyon_kapisi_kayit", f"G.{t}.{ds}.{met}.gate = {cat} (gap {gap * 100:+.2f} pp)")


def ev_x(id_):
    return next((e["deger"] for e in extra_ev if e["id"] == id_), None)


# ============================================================================================ Toplama
def aggregate():
    by = defaultdict(dict)
    for r in rows:
        by[(r["target"], r["dataset"], r["cell"], r["metric"])][r["seed"]] = r["value"]
    agg = {}
    for key, sv in by.items():
        vals = np.array([sv[s] for s in sorted(sv)])
        n = len(vals)
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if n >= 2 else float("nan")
        half = tcrit(n) * sd / math.sqrt(n) if n >= 2 else float("nan")
        agg[key] = dict(n=n, seeds=sorted(sv), mean=mean, sd=sd, ci_half=half, ci_lo=mean - half, ci_hi=mean + half)
    return by, agg


def cell_status(target, ds, cell):
    if (target, ds, cell) in UNDER_INVESTIGATION:
        return "UNDER_INVESTIGATION"
    n = max((a["n"] for k, a in AGG.items() if k[:3] == (target, ds, cell)), default=0)
    if n == 0:
        return "PENDING"
    return "COMPLETE" if n >= N_FULL else "PARTIAL"


def t_p_two_sided(t_val, df):
    """Exact two-sided Student-t p-value for small integer df (no scipy dependency)."""
    t = abs(t_val)
    if df == 4:
        x = t / math.sqrt(t * t + 4.0)
        return max(0.0, 1.0 - x * (1.0 + 2.0 / (t * t + 4.0)))
    if df == 3:
        return max(0.0, 1.0 - (2.0 / math.pi) * (math.atan(t / math.sqrt(3.0)) + t * math.sqrt(3.0) / (t * t + 3.0)))
    if df == 2:
        return max(0.0, 1.0 - t / math.sqrt(t * t + 2.0))
    if df == 1:
        return max(0.0, 1.0 - (2.0 / math.pi) * math.atan(t))
    c = math.gamma((df + 1) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))
    N = 1000
    h = t / N
    s = sum((1 if i in (0, N) else (4 if i % 2 else 2)) * ((1.0 + (i * h) ** 2 / df) ** (-(df + 1) / 2.0))
            for i in range(N + 1))
    return max(0.0, 1.0 - 2.0 * c * s * h / 3.0)


def paired_diffs(by):
    out = {}
    for (target, ds, cell), meta in cellmeta.items():
        if meta["role"] == "ref":
            continue
        if cell.startswith("P6_"):
            ref_ds = ds
            ref_cell = REF_CELL.get((target, ds))
        else:
            ref_ds, ref_cell = ds, REF_CELL.get((target, ds))
        if ref_cell is None:
            continue
        for met in DIFF_METRICS:
            a = by.get((target, ds, cell, met))
            b = by.get((target, ref_ds, ref_cell, met))
            if not a or not b:
                continue
            common = sorted(set(a) & set(b))
            if not common:
                continue
            d = np.array([a[s] - b[s] for s in common])
            n = len(d)
            mean = float(d.mean())
            sd = float(d.std(ddof=1)) if n >= 2 else float("nan")
            half = tcrit(n) * sd / math.sqrt(n) if n >= 2 else float("nan")
            sig = bool(n >= 2 and not math.isnan(half) and (mean - half > 0 or mean + half < 0))
            if n >= 2:
                se = sd / math.sqrt(n)
                pval = (0.0 if abs(mean) > 1e-12 else 1.0) if se <= 1e-15 else t_p_two_sided(abs(mean) / se, n - 1)
            else:
                pval = float("nan")
            out[(target, ds, cell, met)] = dict(ref=ref_cell, n=n, seeds=common, mean=mean, sd=sd, ci_half=half,
                                                ci_lo=mean - half, ci_hi=mean + half, sig=sig, p_val=pval,
                                                p_holm=pval, sig_holm=sig,
                                                note="işçi-sayısı sapması (D27)" if meta["role"] == "worker_dev" else "")
    # Holm-Bonferroni adjustment within each (target, dataset, metric) family (excluding worker_dev)
    fams = defaultdict(list)
    for k, v in out.items():
        target, ds, cell, met = k
        if cellmeta.get((target, ds, cell), {}).get("role") == "worker_dev":
            continue
        if v["n"] >= 2 and not math.isnan(v["p_val"]):
            fams[(target, ds, met)].append(k)
    for fam_keys in fams.values():
        m = len(fam_keys)
        order = sorted(fam_keys, key=lambda k: out[k]["p_val"])
        rmax = 0.0
        for rank, k in enumerate(order):
            rmax = max(rmax, min(1.0, out[k]["p_val"] * (m - rank)))
            out[k]["p_holm"] = rmax
            out[k]["sig_holm"] = bool(rmax < 0.05)
    return out


# ============================================================================================ Bayraklar
def sanity(by):
    for key, sv in by.items():
        target, ds, cell, met = key
        if target == "GraphIDS" and met == "macro_f1":
            pa = by.get((target, ds, cell, "pr_auc"), {})
            for s, v in sv.items():
                if s in pa and pa[s] - v > 0.2 and pa[s] > 0.9:
                    resolved = any((target, ds, cell) == tuple(x[:3]) for x in RESOLVED)
                    flag("BILGI" if resolved else ("KIRMIZI" if (target, ds, cell) not in UNDER_INVESTIGATION else "KIRMIZI-ACIK"),
                         "f1_prauc_ayrisma", f"GraphIDS {ds} {cell} s{s}: macro-F1 {v:.4f} vs PR-AUC {pa[s]:.4f} "
                         f"(sıralama sağlam, eşik/kalibrasyon şüpheli)")
            a = AGG[key]
            if a["n"] >= 2 and a["sd"] > 0.1:
                flag("SARI", "yuksek_varyans", f"GraphIDS {ds} {cell}: seed sd={a['sd']:.3f} (n={a['n']}) — model seçimi/eşik kararsızlığı")
    # P0 (6 işçi) vs P0w1 (1 işçi): bit-düzeyi özdeş seed'ler
    a = by.get(("GraphIDS", "UNSW", "P0", "macro_f1"), {})
    b = by.get(("GraphIDS", "UNSW", "P0w1", "macro_f1"), {})
    pa = by.get(("GraphIDS", "UNSW", "P0", "pr_auc"), {})
    pb = by.get(("GraphIDS", "UNSW", "P0w1", "pr_auc"), {})
    same = [s for s in sorted(set(a) & set(b)) if a[s] == b[s] and pa.get(s) == pb.get(s)]
    diff = [s for s in sorted(set(a) & set(b)) if s not in same]
    if a and b:
        flag("BILGI", "isci_ozdeslik", f"UNSW P0(6 işçi) vs P0w1(1 işçi): log düzeyinde özdeş seed'ler {same}, farklı {diff} (D27)")
    # hedef önemsiz tabanın altında mı (aynı basamak, aynı veri)
    for (target, ds, cell, met), ag in AGG.items():
        if target != "GraphIDS" or met != "macro_f1" or (target, ds, cell) in UNDER_INVESTIGATION:
            continue
        rung = cellmeta.get((target, ds, cell), {}).get("rung")
        if cellmeta.get((target, ds, cell), {}).get("role") == "worker_dev":
            continue
        for (t2, d2, c2, m2), ag2 in AGG.items():
            if t2 == "tree1" and d2 == ds and m2 == "macro_f1" and cellmeta.get((t2, d2, c2), {}).get("rung") == rung:
                if ag["mean"] < ag2["mean"]:
                    flag("BULGU", "hedef_taban_alti", f"GraphIDS {ds} {cell} (n={ag['n']}) ort. macro-F1 {ag['mean']:.4f} < "
                         f"derinlik-1 ağaç {c2} {ag2['mean']:.4f} (bölme oranları farklı: 80/10/10 vs 70/30)")
    # mükemmel skorlar
    for r in rows:
        if r["metric"] in ("macro_f1", "pr_auc") and r["value"] >= 1.0 and r["target"] in ("GraphIDS", "NEGSC"):
            flag("BILGI", "mukemmel_skor", f"{r['target']} {r['dataset']} {r['cell']} s{r['seed']} {r['metric']}=1.0000 "
                 f"({r['source_file']} {r['source_loc']}) — UNSW TTL ayrılabilirliğiyle uyumlu")
    # replikasyon kapısı
    for target, ds, met, val, *_ in LIT:
        ref = REF_CELL[(target, ds)]
        ag = AGG.get((target, ds, ref, met))
        if ag:
            gap = ag["mean"] - val
            cat = "yeniden üretildi" if abs(gap) <= 0.02 else ("kısmen" if abs(gap) <= 0.05 else "üretilemedi")
            flag("BILGI", "replikasyon_kapisi", f"{target} {ds} {ref} {met}: ort {ag['mean']:.4f} (n={ag['n']}) vs makale "
                 f"{val:.4f} -> fark {gap * 100:+.2f} puan -> {cat} (PREREG §4 ±2/±5 puan)")
    # skor dosyası olmayan bitmiş GraphIDS koşumları
    have = {(r["dataset"], r["cell"], r["seed"]) for r in rows if r["target"] == "GraphIDS" and r["metric"] == "tpr_at_fpr1"}
    fin = sorted({(r["dataset"], r["cell"], r["seed"]) for r in rows if r["target"] == "GraphIDS" and r["metric"] == "macro_f1"
                  and not r["cell"].startswith("P6_")})
    miss = [f"{d}:{c}:s{s}" for d, c, s in fin if (d, c, s) not in have]
    flag("BILGI", "npz_yok", f"Bitmiş {len(fin)} GraphIDS koşumundan {len(fin) - len(miss)} tanesinde skor dosyası var "
         f"(TPR@FPR=1%, prevalans, benign FPR yalnız bunlarda)")


# ============================================================================================ Biçim
def fnum(x, d=3):
    """Türkçe ondalık virgül, metin kipinde (\\iyi/\\kotu kalın/eğik yedek kodlaması çalışsın diye)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{abs(x):.{d}f}"       # İngilizce ondalık nokta (P-004)
    return ("$-$" if x < 0 and round(abs(x), d) != 0 else "") + s


def fint(n):
    return f"{int(n):,}"        # İngilizce binlik virgül


def marks(target, ds, cell, n=None):
    """Görünür işaretler: uinv = inceleniyor (değer gösterilir, taban modeller); prt = n<5 (koşum sürüyor)."""
    m = ""
    if (target, ds, cell) in UI_MARK_ONLY:
        m += "\\uinv{}"
    if n is not None and n < N_FULL:
        m += "\\prt{}"
    return m


def hidden(target, ds, cell):
    return (target, ds, cell) in UNDER_INVESTIGATION and (target, ds, cell) not in UI_MARK_ONLY


def fpct(x, d=1):
    return fnum(100 * x, d)


def agg_str(target, ds, cell, met, d=3):
    a = AGG.get((target, ds, cell, met))
    if hidden(target, ds, cell):
        return r"\inc{}" if a else r"\tbd{}"   # D43: empty pending cells show \tbd, not \inc
    if not a:
        return r"\tbd{}"
    mk = marks(target, ds, cell, a["n"])
    if a["n"] < 2:
        return fnum(a["mean"], d) + mk
    return f"{fnum(a['mean'], d)}\\,$\\pm$\\,{fnum(a['ci_half'], d)}{mk}"


def diff_str(target, ds, cell, met, d=3, yon="yuksek", ci=True):
    if hidden(target, ds, cell):
        return r"\inc{}" if DIFFS.get((target, ds, cell, met)) else r"\tbd{}"
    if cellmeta.get((target, ds, cell), {}).get("role") == "ref":
        return "ref."
    p = DIFFS.get((target, ds, cell, met))
    if not p:
        return r"\tbd{}"
    s = fnum(p["mean"], d) if (p["n"] < 2 or not ci) else f"{fnum(p['mean'], d)}\\,$\\pm$\\,{fnum(p['ci_half'], d)}"
    if (target, ds, cell) in UNDER_INVESTIGATION:   # işaretli (taban) hücre: renk yok
        return s + marks(target, ds, cell)
    return color(s, p, yon)


def color(s, p, yon="yuksek"):
    """S8: renk metrik yönünden kodla atanır; yalnız Holm-düzeltmeli anlamlı (p_holm<0.05) VE |Δ| >= 3 puan ise."""
    if not p or not p.get("sig_holm", p["sig"]) or abs(p["mean"]) < PRACTICAL_PP:
        return s
    better = p["mean"] > 0 if yon == "yuksek" else p["mean"] < 0
    return f"\\iyi{{{s}}}" if better else f"\\kotu{{{s}}}"


def mean_colored(target, ds, cell, met, d=3):
    a = AGG.get((target, ds, cell, met))
    if hidden(target, ds, cell):
        return r"\inc{}" if a else r"\tbd{}"
    if not a:
        return r"\tbd{}"
    s = fnum(a["mean"], d)
    mk = marks(target, ds, cell, a["n"])
    if cellmeta.get((target, ds, cell), {}).get("role") == "ref" or (target, ds, cell) in UNDER_INVESTIGATION:
        return s + mk
    return color(s, DIFFS.get((target, ds, cell, met))) + mk


def nstr(target, ds, cell):
    a = AGG.get((target, ds, cell, "macro_f1")) or AGG.get((target, ds, cell, "binary_macro_f1"))
    return str(a["n"]) if a else "0"


# ============================================================================================ Tablolar
TAB_HEAD = "% AUTO-GENERATED by evidence/build_evidence.py ({ts}) -- do not edit by hand; cells come from evidence/evidence.json.\n"


def write_tab(name, body):
    TABDIR.mkdir(parents=True, exist_ok=True)
    TABMIRROR.mkdir(parents=True, exist_ok=True)
    txt = TAB_HEAD.format(ts=NOW) + body
    (TABDIR / f"{name}.tex").write_text(txt, encoding="utf-8")
    (TABMIRROR / f"{name}.tex").write_text(txt, encoding="utf-8")


def tab_macros():
    (TABDIR / "_macros.tex").parent.mkdir(parents=True, exist_ok=True)
    (TABDIR / "_macros.tex").write_text(r"""% Table/figure macros (the final editor may move them to the preamble; \providecommand -> no clash)
\providecommand{\iyi}[1]{\textcolor[RGB]{0,84,159}{\textbf{#1}}}   % significant improvement (blue, bold)
\providecommand{\kotu}[1]{\textcolor[RGB]{178,24,43}{\textit{#1}}}  % significant degradation (red, italic)
\providecommand{\tbd}[1]{\textcolor{gray}{--}}                      % pending cell (run in progress)
\providecommand{\inc}[1]{\textcolor{gray}{\textit{inv.}}}           % under investigation: value withheld, not reportable
\providecommand{\uinv}[1]{\textsuperscript{\S}}                     % under investigation: value shown, do not interpret
\providecommand{\prt}[1]{\textsuperscript{\dag}}                    % fewer than five seeds (run in progress)
\providecommand{\cmp}[1]{\textsuperscript{\ddag}}                   % composition-driven change (STATE D43), see tab:perclass-cic18
\providecommand{\botrule}{\bottomrule}
""", encoding="utf-8")


def tab_main(ds):
    blocks = [("GraphIDS", [c[0] for c in G_CELLS[ds]])]
    if ds == "CIC18":
        blocks.append(("NEGSC", [c for c, _ in NEGSC_CELLS]))
    lab = {"P0w1": "P0 (1 worker)", "P0": "P0 (6 workers)$^{a}$", "P0w2": "P0 (2 workers)"}
    out = []
    for tgt, cells in blocks:
        out.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{tgt}}}}}\\\\")
        cells = sorted(cells, key=lambda c: (RUNG_ORDER.index(cellmeta[(tgt, ds, c)]["rung"]), c != REF_CELL[(tgt, ds)]))
        for c in cells:
            f1 = "binary_macro_f1" if tgt == "NEGSC" else "macro_f1"
            name = lab.get(c, RUNG_SHORT[cellmeta[(tgt, ds, c)]["rung"]]) if tgt == "GraphIDS" else \
                ("P0" if c == "P0" else RUNG_SHORT[dict(NEGSC_CELLS)[c]])
            if (tgt, ds, c) in COMPOSITION and any(kk[:3] == (tgt, ds, c) for kk in AGG):
                name += "\\cmp{}"   # D43 mark on the row label (keeps the value columns within the text width)
            pr = agg_str(tgt, ds, c, "pr_auc") if tgt == "GraphIDS" else "--"
            dpr = diff_str(tgt, ds, c, "pr_auc") if tgt == "GraphIDS" else "--"
            out.append(f"\\quad {name} & {nstr(tgt, ds, c)} & {agg_str(tgt, ds, c, f1)} & {diff_str(tgt, ds, c, f1)} & {pr} & {dpr} \\\\")
        out.append("\\midrule")
    out = out[:-1]
    dsname = DS_LONG[ds]
    allc = [(tgt, ds, c) for tgt, cells in blocks for c in cells]
    any_inc = any(hidden(*k) and any(kk[:3] == k for kk in AGG) for k in allc)
    any_cmp = any(k in COMPOSITION and any(kk[:3] == k for kk in AGG) for k in allc)
    any_pend = any(hidden(*k) and not any(kk[:3] == k for kk in AGG) for k in allc)
    legend = "P1 = deduplication; P3a/P3b = global/within-day temporal split; P5 = attack-label-free model selection and threshold. "
    note = legend + ("$^{a}$ Released default of six DataLoader workers (worker-count deviation); $\\Delta$ relative to P0 (1 worker). "
            if ds == "UNSW" else
            "NEGSC F1 = binary (benign vs.\\ attack) macro-F1; NEGSC outputs class decisions only, hence no PR-AUC. "
            "PR-AUC changes under P1 and P1+P3b coincide with a halved test attack prevalence. ")
    if any_cmp:
        note += ("\\cmp{}~Within-day test slices shift attack-class composition: GraphIDS's 80/10/10 tail holds almost only "
                 "Bot and Infilteration (Table~\\ref{tab:perclass-cic18}), whereas NEGSC's 70/30 tail concentrates "
                 "DDOS\\_attack-HOIC and SSH-Bruteforce (77.5\\%--87.1\\% of attacks). ")
    if any_pend:
        note += "NEGSC within-day runs pending. "
    joined_out = "\n".join(out)
    keys = []
    if r"\tbd{" in joined_out:
        keys.append("\\tbd{} = run in progress")
    if r"\inc{" in joined_out:
        keys.append("\\inc{} = under investigation, value withheld")
    if r"\prt{" in joined_out:
        keys.append("\\prt{} = fewer than five seeds")
    key_str = ("; ".join(keys) + ".") if keys else ""
    cap_cmp = "; \\cmp{}~composition-driven (Table~\\ref{tab:perclass-cic18})" if any_cmp else ""
    body = f"""\\begin{{table}}[!htbp]
\\centering\\small\\setlength{{\\tabcolsep}}{{2pt}}
\\caption{{{dsname}: mean $\\pm$ 95\\% CI over seeds; $\\Delta$ = seed-paired difference to P0. Colour: Holm-adjusted significant change ($p_{{\\mathrm{{Holm}}}}<0.05$) of $\\geq$3\\,pp (\\iyi{{increase}}/\\kotu{{decrease}}){cap_cmp}.}}\\label{{tab:ana-{ds.lower()}}}
\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}lccccc}}
\\toprule
Cell & $n$ & macro-F1 & $\\Delta$macro-F1 & PR-AUC & $\\Delta$PR-AUC \\\\
\\midrule
{joined_out}
\\botrule
\\end{{tabular*}}
\\par\\smallskip\\parbox{{\\textwidth}}{{{note}{key_str}}}
\\end{{table}}
"""
    write_tab(f"tab_ana_{ds.lower()}", body)


def tab_baselines():
    out = []
    for ds in ("UNSW", "CIC18"):
        out.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{DS_LONG[ds]}}}}}\\\\")
        for rung in ("P0", "P1", "P3a", "P3b", "P13b"):
            cx = {rg: c for c, rg in XGB_CELLS}.get(rung)
            cr = {rg: c for c, rg in RF_CELLS}.get(rung)
            def g(t, c, m, d=3):
                return mean_colored(t, ds, c, m, d) if c else "--"
            att = fpct(AGG[("XGBoost", ds, cx, "test_attack_frac")]["mean"]) if cx and ("XGBoost", ds, cx, "test_attack_frac") in AGG else \
                (fpct(AGG[("RF", ds, cr, "test_attack_frac")]["mean"]) if cr and ("RF", ds, cr, "test_attack_frac") in AGG else "--")
            uns = fpct(AGG[("XGBoost", ds, cx, "unseen_attack_share")]["mean"], 0) if cx and ("XGBoost", ds, cx, "unseen_attack_share") in AGG else "--"
            out.append(f"\\quad {RUNG_SHORT[rung]} & {g('tree1', cx, 'macro_f1')} & {g('tree3', cx, 'macro_f1')} & "
                       f"{g('XGBoost', cx, 'macro_f1')} & {g('XGBoost', cx, 'pr_auc')} & {g('RF', cr, 'macro_f1')} & {att} & {uns} \\\\")
        out.append("\\midrule")
    out = out[:-1]
    body = f"""\\begin{{table}}[!htbp]
\\centering\\small\\setlength{{\\tabcolsep}}{{3pt}}
\\caption{{Baseline models: mean over five seeds. Colour: Holm-adjusted significant change ($p_{{\\mathrm{{Holm}}}}<0.05$) of $\\geq$3\\,pp against P0 (\\iyi{{increase}}/\\kotu{{decrease}}); -- = not run.}}\\label{{tab:tabanlar}}
\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}lccccccc}}
\\toprule
Cell & \\multicolumn{{3}}{{c}}{{macro-F1}} & XGB & RF & Test & Unseen \\\\
\\cmidrule{{2-4}}
 & Tree-1 & Tree-3 & XGB & PR-AUC & macro-F1 & attacks [\\%] & classes [\\%] \\\\
\\midrule
{chr(10).join(out)}
\\botrule
\\end{{tabular*}}
\\par\\smallskip\\parbox{{\\textwidth}}{{70/30 split; NF-CSE-CIC-IDS2018-v3 on a fixed 20\\% subsample (seed SD $<0.002$ in every cell). RF was descoped for P3b (preregistration deviation). Tree-$k$ = depth-$k$ decision tree. On NF-CSE-CIC-IDS2018-v3, P1/P1+P3b PR-AUC changes coincide with reduced test attack prevalence, and the 70/30 within-day test slice differs in class composition from P0.}}
\\end{{table}}
"""
    write_tab("tab_tabanlar", body)


def ev(id_):
    return next(e for e in evid if e["id"] == id_)["deger"]


def tab_leakage():
    def v(ds, k):
        try:
            return ev(f"V.{ds}.{k}")
        except StopIteration:
            return None
    def unseen(ds):
        a = AGG.get(("XGBoost", ds, "P3a_temporal", "unseen_attack_share"))
        return fpct(a["mean"], 0) if a else r"\tbd{}"
    def top(ds):
        best = max((e for e in evid if e["id"].startswith(f"S.{ds}.auc.")), key=lambda e: e["deger"])
        return (r"\texttt{" + best["id"].split(".auc.")[1].replace("_", r"\_\allowbreak{}") + "}"), fnum(best["deger"])
    tu, tc = top("UNSW"), top("CIC18")
    kept_u = v("UNSW", "kept_rows_derived")
    kept_c = v("CIC18", "prep.kept_rows")
    R_ = [
        ("Rows", fint(v("UNSW", "rows")), fint(v("CIC18", "rows"))),
        ("Attack share [\\%]", fpct(v("UNSW", "attack_frac")), fpct(v("CIC18", "attack_frac"))),
        ("Feature-vector duplicates [\\%]", fpct(v("UNSW", "dup_frac_featvec")), fpct(v("CIC18", "dup_frac_featvec"))),
        ("\\quad benign / attack [\\%]", f"{fpct(v('UNSW', 'dup_frac_featvec_benign'))} / {fpct(v('UNSW', 'dup_frac_featvec_attack'))}",
         f"{fpct(v('CIC18', 'dup_frac_featvec_benign'))} / {fpct(v('CIC18', 'dup_frac_featvec_attack'))}"),
        ("Rows in binary label-conflict groups", fint(v("UNSW", "rows_in_binary_label_conflict_groups")),
         fint(v("CIC18", "rows_in_binary_label_conflict_groups"))),
        ("Rows after deduplication", fint(kept_u) + "$^{b}$", fint(kept_c)),
        ("Attack share after deduplication [\\%]", fpct(v("UNSW", "kept_attack_frac_derived")) + "$^{b}$",
         fpct(v("CIC18", "prep.kept_attack_frac"))),
        ("Random 70/30: test attacks also in training [\\%]", fpct(v("UNSW", "random_70_30.test_attack_in_train_frac")),
         fpct(v("CIC18", "random_70_30.test_attack_in_train_frac"))),
        ("Temporal 70/30: test attacks also in training [\\%]", fpct(v("UNSW", "temporal_70_30.test_attack_in_train_frac")),
         fpct(v("CIC18", "temporal_70_30.test_attack_in_train_frac"))),
        ("P3a test attacks from unseen classes [\\%]", unseen("UNSW"), unseen("CIC18")),
        ("Best single-feature ROC-AUC (feature)", f"{tu[1]} ({tu[0]})", f"{tc[1]} ({tc[0]})"),
    ]
    body_rows = "\n".join(f"{a} & {b} & {c} \\\\" for a, b, c in R_)
    body = f"""\\begin{{table}}[!htbp]
\\centering\\small\\setlength{{\\tabcolsep}}{{3pt}}
\\caption{{Data-level leakage statistics on the full datasets (duplicate = identical feature vector excluding IP, port, timestamp and label).}}\\label{{tab:sizinti}}
\\begin{{tabularx}}{{\\textwidth}}{{@{{}}>{{\\raggedright\\arraybackslash}}X>{{\\centering\\arraybackslash}}X>{{\\centering\\arraybackslash}}X@{{}}}}
\\toprule
Statistic & \\mbox{{NF-UNSW-NB15-v3}} & \\mbox{{NF-CSE-CIC-IDS2018-v3}} \\\\
\\midrule
{body_rows}
\\botrule
\\end{{tabularx}}
\\par\\smallskip\\parbox{{\\textwidth}}{{$^{{b}}$ Derived: rows $-$ duplicate rows (no binary label conflicts). P3a row from the XGBoost global temporal split (mean over five seeds).}}
\\end{{table}}
"""
    write_tab("tab_sizinti", body)


def tab_defects():
    def g(ds, cell, s, met):
        r = next((x for x in rows if (x["target"], x["dataset"], x["cell"], x["seed"], x["metric"]) ==
                  ("GraphIDS", ds, cell, s, met)), None)
        return fnum(r["value"], 4) if r else r"\tbd{}"
    n_inv = int(ev("K.GraphIDS.invalid_logs_resumed"))
    D = [
        ("GraphIDS", "Checkpoint auto-resume keyed only by (dataset name, seed)",
         f"Cross-protocol leakage: P1 runs silently resumed from P0 models ({n_inv}/5 runs invalid)", "main.py:95--108, 162--166"),
        ("GraphIDS", "DataLoader worker default $\\min(\\mathrm{cores},6)$",
         f"Same seed, 6 vs.\\ 1 workers: macro-F1 {g('UNSW', 'P0', 0, 'macro_f1')} vs.\\ {g('UNSW', 'P0w1', 0, 'macro_f1')}; PR-AUC {g('UNSW', 'P0', 0, 'pr_auc')} vs.\\ {g('UNSW', 'P0w1', 0, 'pr_auc')}",
         "main.py:179--180"),
        ("GraphIDS", "Labelled validation set drives the threshold, model selection and early stopping",
         "Attack labels leak into model selection (tested by P5)", "trainers.py:78--105"),
        ("GraphIDS", "Default split is random stratified; no deduplication", "Evaluation exposed to duplicate and temporal leakage",
         "parser.py:108--113"),
        ("GraphIDS", "Graph cache keyed by name[\\_fraction][\\_split]; cached scaler reused",
         "Stale-scaler collisions across protocols or parallel runs", "dataloaders.py:96--108, 335--340"),
        ("NEGSC", "Syntax error in the released notebook", "Notebook does not run as released", "NEGSC.ipynb:474"),
        ("NEGSC", "Feature width hard-coded to 39 (v2); positional \\texttt{iloc[:,2:]} selection",
         "Fails on v3 unless the eight IAT columns are dropped; assumes v2 column order", "NEGSC.ipynb:511, 632, 788"),
        ("NEGSC", "v3 $\\pm\\infty$ values not handled", "Training breaks numerically", "(v3 data)"),
        ("NEGSC", "Dense $N\\times N$ adjacency matrix (\\texttt{toarray})", "Memory quadratic in node count; CSR gives identical values",
         "NEGSC.ipynb:1056"),
        ("NEGSC", "Destination IPs randomly rewritten to 172.16--172.31 (protocol element)",
         "Graph structure is synthetic and seed-dependent", "NEGSC.ipynb:64"),
        ("NEGSC", "Undirected multigraph converted via \\texttt{to\\_directed()} (protocol element)",
         "Each test flow is scored twice (per directed edge; support $= 2\\,n_{\\mathrm{test}}$)", "NEGSC.ipynb (cells 23, 27)"),
    ]
    try:
        e9n, e9t = int(ev("K.NEGSC.E9.n_classes_in_report")), int(ev("K.NEGSC.E9.n_target_names"))
        e9l = int(ev("K.NEGSC.E9.notebook_line"))
        D.append(("NEGSC", "Report cell takes \\texttt{target\\_names} from the test labels only",
                  f"\\texttt{{ValueError}} ({e9n} classes vs.\\ {e9t} names) when a predicted class is absent from the "
                  f"test split: absent under stratified random splits, triggered in every CIC18 within-day run",
                  f"NEGSC.ipynb:{e9l} (cell 38)"))
    except StopIteration:
        flag("SARI", "e9_kayit_yok", "K.NEGSC.E9.* records missing — tab:kusurlar E9 row omitted")
    try:
        e10_tot = int(ev("K.NEGSC.E10.n_crashes_total"))
        e10_p1 = int(ev("K.NEGSC.E10.n_crashes_p1dedup"))
        e10_p13 = int(ev("K.NEGSC.E10.n_crashes_p13b"))
        e10l = int(ev("K.NEGSC.E10.notebook_line"))
        D.append(("NEGSC", "Unchecked \\texttt{randint(0, len(sub\\_g1)-1)} in \\texttt{sub\\_loss\\_batch}",
                  f"\\texttt{{RuntimeError}} when deduplication yields $<2$ sampled subgraphs in a chunk ({e10_tot}/10 deduplicated runs: {e10_p1}/5 P1, {e10_p13}/5 P1+P3b; 0/10 without P1)",
                  f"NEGSC.ipynb:{e10l} (cell 21)"))
    except StopIteration:
        flag("SARI", "e10_kayit_yok", "K.NEGSC.E10.* records missing — tab:kusurlar E10 row omitted")
    # D43: target as block header rows (as in tab:ana-*) instead of a column -> wider text columns, the table with the
    # E9 row still fits on one page (a target column made the float 96 pt too tall).
    out = []
    for i, (a, b, c, d) in enumerate(D):
        if i == 0 or D[i - 1][0] != a:
            if i:
                out.append("\\midrule")
            out.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{a}}}}}\\\\")
        out.append(f"{b} & {c} & {d} \\\\")
    body_rows = "\n".join(out)
    body = f"""\\begin{{table}}[!htbp]
\\centering\\small\\setlength{{\\tabcolsep}}{{3pt}}
\\caption{{Portability and leakage defects found in the released code (pinned commits; location = file:line).}}\\label{{tab:kusurlar}}
\\begin{{tabularx}}{{\\textwidth}}{{@{{}}>{{\\raggedright\\arraybackslash}}X>{{\\raggedright\\arraybackslash}}X>{{\\raggedright\\arraybackslash}}p{{3.3cm}}@{{}}}}
\\toprule
Defect & Consequence / hazard & Location \\\\
\\midrule
{body_rows}
\\botrule
\\end{{tabularx}}
\\end{{table}}
"""
    write_tab("tab_kusurlar", body)


def tab_p6():
    out = []
    for d, (s_ds, t_ds) in CROSS_DIRS.items():
        out.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{DS_LONG[s_ds]} $\\rightarrow$ {DS_LONG[t_ds]}}}}}\\\\")
        for m in ("tree1", "tree3", "XGBoost", "RF", "GraphIDS"):
            c = f"P6_{d}"
            refc = REF_CELL[(m, t_ds)]
            label = {"tree1": "Tree-1", "tree3": "Tree-3", "XGBoost": "XGBoost", "RF": "RF", "GraphIDS": "GraphIDS"}[m]
            out.append(f"\\quad {label} & {agg_str(m, t_ds, refc, 'macro_f1')} & {agg_str(m, t_ds, c, 'macro_f1')} & "
                       f"{diff_str(m, t_ds, c, 'macro_f1', ci=True)} & {agg_str(m, t_ds, c, 'pr_auc')} & {diff_str(m, t_ds, c, 'pr_auc', ci=True)} \\\\")
        out.append("\\midrule")
    out = out[:-1]
    body = f"""\\begin{{table}}[!htbp]
\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{2pt}}
\\caption{{Cross-dataset transfer (P6): source P0 model on the target's P0 test split; $\\Delta$ paired against the target's own P0. Colour as in Table~\\ref{{tab:ana-unsw}}.}}\\label{{tab:p6}}
\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}lccccc}}
\\toprule
Model & Target P0 & \\multicolumn{{2}}{{c}}{{P6 macro-F1}} & \\multicolumn{{2}}{{c}}{{P6 PR-AUC}} \\\\
\\cmidrule{{3-4}}\\cmidrule{{5-6}}
 & macro-F1 & value & $\\Delta$ & value & $\\Delta$ \\\\
\\midrule
{chr(10).join(out)}
\\botrule
\\end{{tabular*}}
\\par\\smallskip\\parbox{{\\textwidth}}{{Mean $\\pm$ 95\\% CI over five seeds; $\\Delta$ = seed-paired difference $\\pm$ 95\\% CI. GraphIDS keeps the source scaler and threshold; its CIC18$\\to$UNSW PR-AUC spans 0.028--0.796 across seeds (hence the wide symmetric $t$-interval and non-significant Holm $p$). Tree-$k$ = depth-$k$ decision tree.}}
\\end{{table}}
"""
    write_tab("tab_p6", body)


def tab_targets():
    """tab:targets (method.tex) — hedefler, sabitlenmiş commit, yayın, lisans, P0, yamalarımız, yayımlanmış manşet metrik.
    Sayılar ve commit/lisans dizgeleri kanıt defterinden (C.target.*, C.NEGSC.*, L.*); nitel metin PREREG §1,
    scripts/negsc_convert.py docstring'i ve PREREG.md'den (yama listesi)."""
    def e(id_, fmt=None):
        try:
            x = ev(id_)
        except StopIteration:
            return r"\tbd{}"
        return fmt(x) if fmt else str(x)
    pct = lambda x: fnum(x, 4)
    gi = "\\texttt{lorenzo9uerra/\\allowbreak{}GraphIDS}\\,@\\,\\allowbreak\\texttt{" + e("C.target.GraphIDS.commit") + "} (PyTorch Geometric main branch)"
    ng = "\\texttt{renj-xu/\\allowbreak{}NEGSC}\\,@\\,\\allowbreak\\texttt{" + e("C.target.NEGSC.commit") + "} (Jupyter notebook)"
    lic_n = e("C.target.NEGSC.licence")
    lic_n = "none (local evaluation only; code not redistributed)" if lic_n.lower().startswith("no licence") else lic_n
    try:
        frac = next(x for x in evid if x["id"] == "C.NEGSC.presample.orig.rows")
        frac_txt = "released notebook: per-class 3\\% sample (arXiv preprint 2403.01501: 5\\% for NF-CSE-CIC-IDS2018-v2)"
    except StopIteration:
        frac_txt = "released notebook: per-class sample"
    rows_ = [
        ("Repository @ commit", gi, ng),
        ("Publication", "NeurIPS 2025~\\cite{guerra2025self}; arXiv:2509.16625",
         "Computer Networks 248 (2024)~\\cite{xu2024applying}; arXiv:2403.01501"),
        ("Licence", e("C.target.GraphIDS.licence"), lic_n),
        ("Learning setting", "Self-supervised; trained on benign flows only; a flow is flagged when its reconstruction error exceeds a threshold",
         "Self-supervised contrastive edge embeddings; an MLP probe trained on labelled embeddings predicts the class"),
        ("Published protocol (P0)", "Random stratified 80/10/10 split; checkpoint selected by validation PR-AUC and threshold by validation macro-F1 using attack labels; no deduplication",
         f"{frac_txt[0].upper() + frac_txt[1:]}; random stratified 70/30 split; destination IPs randomly rewritten; {e('C.NEGSC.epochs')} epochs; no deduplication"),
        ("Our engineering patches (opt-in; defaults unchanged)", "DataLoader worker cap; attack-label-free selection/threshold (P5); within-day split (P3b); score export",
         f"E1--E10 (Appendix~B): syntax/portability fixes, v3 timestamp/IAT adaptation ({e('C.NEGSC.feature_width_hardcoded')}-dim v2 input), CSR adjacency, union report labels (E9) and $<2$-subgraph batch guard (E10)"),
        ("Published headline metric (literature)",
         f"Macro-F1 {e('L.GraphIDS.UNSW.macro_f1', pct)}, PR-AUC {e('L.GraphIDS.UNSW.pr_auc', pct)} (NF-UNSW-NB15-v3); "
         f"{e('L.GraphIDS.CIC18.macro_f1', pct)}, {e('L.GraphIDS.CIC18.pr_auc', pct)} (NF-CSE-CIC-IDS2018-v3); DGL branch",
         f"Binary F1 {e('L.NEGSC.CIC18v2.binary_f1', pct)} (averaging unspecified in source); weighted multi-class F1 {e('L.NEGSC.CIC18v2.multi_weighted_f1', pct)} (NF-CSE-CIC-IDS2018-v2)"),
    ]
    body_rows = "\n".join(f"{a} & {b} & {c} \\\\" for a, b, c in rows_)
    body = f"""\\begin{{table}}[!htbp]
\\centering\\small\\setlength{{\\tabcolsep}}{{3pt}}
\\caption{{Re-evaluated targets: pinned code, publication, licence, published protocol (P0), our engineering patches and the authors' headline metrics (literature values, not re-measured).}}\\label{{tab:targets}}
\\begin{{tabularx}}{{\\textwidth}}{{@{{}}>{{\\raggedright\\arraybackslash}}p{{2.7cm}}>{{\\raggedright\\arraybackslash}}X>{{\\raggedright\\arraybackslash}}X@{{}}}}
\\toprule
 & T1: GraphIDS & T2: NEGSC \\\\
\\midrule
{body_rows}
\\botrule
\\end{{tabularx}}
\\end{{table}}
"""
    write_tab("tab_targets", body)


def tab_perclass():
    """tab:perclass-cic18 (D43) — GraphIDS sınıf başına TPR@%1 benign FPR; hücreler yalnız V.diag.perclass.*, V.diag.late.*,
    D.mech.wday.CIC18.counterfactual.* kayıtlarından (havuzlanmış gruplar n-ağırlıklı türetilmiş kayıtlar)."""
    def g(id_):
        return next((e["deger"] for e in evid if e["id"] == id_), None)
    if not PERCLASS:
        flag("SARI", "perclass_tablo_yok", "no per-class files — tab:perclass-cic18 not written")
        return
    P0, WD = "P0w2", "P3b_wday"
    def rng(pref):
        """(mean, '(min--max)') — the range goes on a second table line to keep the columns narrow."""
        m, lo, hi = g(f"{pref}.tpr_at_1pct_fpr.mean"), g(f"{pref}.tpr_at_1pct_fpr.min"), g(f"{pref}.tpr_at_1pct_fpr.max")
        if m is None:
            return "--", ""
        return fnum(m), f"({fnum(lo)}--{fnum(hi)})"
    def mean_only(pref):
        m = g(f"{pref}.tpr_at_1pct_fpr.mean")
        return "--" if m is None else fnum(m)
    def share(cell, grp):
        v = g(f"V.diag.perclass.CIC18.{cell}.agg.pool.{grp}.share_of_attacks.mean")
        return "--" if v is None else fpct(v)
    n_p0 = g(f"V.diag.perclass.CIC18.{P0}.agg.pool.all.tpr_at_1pct_fpr.n")
    n_wd = g(f"V.diag.perclass.CIC18.{WD}.agg.pool.all.tpr_at_1pct_fpr.n")
    n_lt = g(f"V.diag.late.CIC18.{P0}.agg.pool.all.late.tpr_at_1pct_fpr.n")
    body_rows = []
    for i, (grp, label, cs) in enumerate(CLASS_GROUPS + [("all", "All attacks", None)]):
        lab = label + (f" ({len(cs)})" if cs and len(cs) > 1 else "") + ("$^{e}$" if grp == "dos_bf" else "")
        if grp == "all":
            body_rows.append("\\midrule")
        elif i:
            body_rows.append("\\addlinespace[2pt]")
        p0m, p0r = rng(f"V.diag.perclass.CIC18.{P0}.agg.pool.{grp}")
        wdm, wdr = rng(f"V.diag.perclass.CIC18.{WD}.agg.pool.{grp}")
        body_rows.append(" & ".join([
            lab, p0m,
            mean_only(f"V.diag.late.CIC18.{P0}.agg.pool.{grp}.early"),
            mean_only(f"V.diag.late.CIC18.{P0}.agg.pool.{grp}.late"),
            wdm, share(P0, grp), share(WD, grp)]) + " \\\\")
        if p0r or wdr:
            body_rows.append(f" & {p0r} & & & {wdr} & & \\\\")
    cf = "D.mech.wday.CIC18.counterfactual"
    cfm, cflo, cfhi = g(f"{cf}.p0_reweight.mean"), g(f"{cf}.p0_reweight.min"), g(f"{cf}.p0_reweight.max")
    cflm = g(f"{cf}.p0_reweight_late.median")
    cfn = g(f"{cf}.p0_reweight.n")
    if cfm is not None:
        body_rows.append("\\addlinespace[2pt]")
        body_rows.append(" & ".join([
            "\\quad re-weighted$^{c}$", fnum(cfm), "--", f"{fnum(cflm)}$^{{d}}$", "--", "--", "--"]) + " \\\\")
        body_rows.append(f" & ({fnum(cflo)}--{fnum(cfhi)}) & & & & & \\\\")
    lmin, lmax = g(f"{cf}.p0_reweight_late.min"), g(f"{cf}.p0_reweight_late.max")
    note = (f"$^{{a}}$ Mean (min--max) over {n_p0} P0 and {n_wd} P3b seeds. "
            f"$^{{b}}$ P0 test flows outside (early) or inside (late) the last 10\\% of their capture day ({n_lt}-seed mean). "
            f"$^{{c}}$ P0 per-class rates weighted by the P3b test attack mix ({cfn} seed pairs). "
            f"$^{{d}}$ Same using late-flow rates; median (range {fnum(lmin)}--{fnum(lmax)}). "
            "Group rows are flow-weighted (class count in parentheses); $^{e}$ DoS, DDoS and FTP/SSH brute-force. "
            "Infilteration is the dataset's spelling; -- = absent or n/a.")
    body = f"""\\begin{{table}}[!htbp]
\\centering\\small\\setlength{{\\tabcolsep}}{{2.5pt}}
\\caption{{GraphIDS on NF-CSE-CIC-IDS2018-v3: per-class TPR at 1\\% benign FPR under P0 (all, early-day and late-day test flows) and within-day splitting (P3b), with test attack shares.}}\\label{{tab:perclass-cic18}}
\\begin{{tabularx}}{{\\textwidth}}{{@{{}}>{{\\raggedright\\arraybackslash}}Xcccccc@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{P0}} & P3b & \\multicolumn{{2}}{{c}}{{Test attacks [\\%]}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-5}}\\cmidrule(l){{6-7}}
Attack class & all flows$^{{a}}$ & early$^{{b}}$ & late$^{{b}}$ & all flows$^{{a}}$ & P0 & P3b \\\\
\\midrule
{chr(10).join(body_rows)}
\\botrule
\\end{{tabularx}}
\\par\\smallskip\\parbox{{\\textwidth}}{{{note}}}
\\end{{table}}
"""
    write_tab("tab_perclass_cic18", body)


# ============================================================================================ Figür verisi + figürler
FIG_METHODS = [("GraphIDS", -0.12), ("NEGSC", 0.12), ("XGBoost", 0.0), ("tree1", 0.0)]


def fig_data():
    FIGDATA.mkdir(parents=True, exist_ok=True)
    written = {}
    for ds in ("UNSW", "CIC18"):
        for m, off in FIG_METHODS + [("GraphIDS_comp", -0.12)]:
            t_name = "GraphIDS" if m == "GraphIDS_comp" else m
            f1m = "binary_macro_f1" if m == "NEGSC" else "macro_f1"
            pts, agg_rows = [], []
            for (t, d, c), meta in cellmeta.items():
                if t != t_name or d != ds or meta["rung"] not in RUNG_X or meta["role"] == "worker_dev" or c.startswith("P6_"):
                    continue
                if (t, d, c) in UNDER_INVESTIGATION:
                    continue
                # D43: composition-driven GraphIDS cells get their own series (distinct white diamond marker)
                if t == "GraphIDS" and (((t, d, c) in COMPOSITION) != (m == "GraphIDS_comp")):
                    continue
                x = RUNG_X[meta["rung"]] + off
                f1 = BY.get((t, d, c, f1m), {})
                pr = BY.get((t, d, c, "pr_auc"), {})
                for s in sorted(f1):
                    pts.append((x, meta["rung"], c, s, f1[s], pr.get(s, float("nan"))))
                a, b = AGG.get((t, d, c, f1m)), AGG.get((t, d, c, "pr_auc"))
                if a:
                    agg_rows.append((x, meta["rung"], c, a["n"], a["mean"], 0.0 if math.isnan(a["ci_half"]) else a["ci_half"],
                                     b["mean"] if b else float("nan"), (0.0 if math.isnan(b["ci_half"]) else b["ci_half"]) if b else float("nan")))
            pts.sort(); agg_rows.sort()
            base = f"ladder_{ds.lower()}_{m.lower()}"
            with open(FIGDATA / f"{base}_seeds.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(["x", "rung", "cell", "seed", "f1", "prauc"]); w.writerows(pts)
            with open(FIGDATA / f"{base}_agg.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(["x", "rung", "cell", "n", "f1_mean", "f1_ci", "prauc_mean", "prauc_ci"]); w.writerows(agg_rows)
            written[(ds, m)] = (len(pts), len(agg_rows), any(not math.isnan(r[6]) for r in agg_rows))
    # P6 verisi
    with open(FIGDATA / "p6_cross.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["direction", "model", "xi", "n", "p0_f1", "p0_f1_ci", "p6_f1", "p6_f1_ci", "p0_prauc", "p6_prauc"])
        for d, (s_ds, t_ds) in CROSS_DIRS.items():
            for i, m in enumerate(("tree1", "tree3", "XGBoost", "RF", "GraphIDS")):
                a = AGG.get((m, t_ds, f"P6_{d}", "macro_f1"))
                if not a:
                    continue
                r0 = AGG.get((m, t_ds, REF_CELL[(m, t_ds)], "macro_f1"))
                p0p = AGG.get((m, t_ds, REF_CELL[(m, t_ds)], "pr_auc"))
                p6p = AGG.get((m, t_ds, f"P6_{d}", "pr_auc"))
                w.writerow([d, m, i, a["n"], r0["mean"] if r0 else "nan", (r0["ci_half"] if r0 else "nan"), a["mean"],
                            a["ci_half"], p0p["mean"] if p0p else "nan", p6p["mean"] if p6p else "nan"])
    return written


def fig_ladder(ds, written):
    style = {
        "GraphIDS": ("graphidsc", "*", "GraphIDS"),
        "NEGSC": ("negscc", "pentagon*", "NEGSC (binary F1)"),
        "XGBoost": ("black", "square*", "XGBoost"),
        "tree1": ("treec", "triangle*", "Depth-1 tree (trivial)"),
        "GraphIDS_comp": ("graphidsc", "diamond*", "GraphIDS within-day (composition)"),
    }
    order = []
    for m, _ in FIG_METHODS:
        order.append(m)
        if m == "GraphIDS":
            order.append("GraphIDS_comp")
    has_comp = written.get((ds, "GraphIDS_comp"), (0, 0, False))[1] > 0
    def panel(metric, first):
        L = []
        for m in order:
            npts, nagg, has_pr = written[(ds, m)]
            if nagg == 0 or (metric == "prauc" and not has_pr):
                continue
            col, mk, leg = style[m]
            base = f"figures/data/ladder_{ds.lower()}_{m.lower()}"
            if m == "GraphIDS_comp":   # D43: composition-driven within-day cells, distinct (white-filled diamond) marker
                L.append(f"\\addplot[only marks, mark=diamond, mark size=1.5pt, {col}, opacity=0.75, forget plot] "
                         f"table[col sep=comma, x=x, y={metric}]{{{base}_seeds.csv}};")
                L.append(f"\\addplot[only marks, mark={mk}, mark size=3pt, mark options={{fill=white, line width=1pt}}, {col}, "
                         f"error bars/.cd, y dir=both, y explicit, error bar style={{line width=1.2pt}}] "
                         f"table[col sep=comma, x=x, y={metric}_mean, y error={metric}_ci]{{{base}_agg.csv}};")
            elif m in ("GraphIDS", "NEGSC"):
                L.append(f"\\addplot[only marks, mark=o, mark size=1.3pt, {col}, opacity=0.75, forget plot] "
                         f"table[col sep=comma, x=x, y={metric}]{{{base}_seeds.csv}};")
                L.append(f"\\addplot[only marks, mark={mk}, mark size=2.2pt, {col}, error bars/.cd, y dir=both, y explicit, "
                         f"error bar style={{line width=1.2pt}}] table[col sep=comma, x=x, y={metric}_mean, y error={metric}_ci]{{{base}_agg.csv}};")
            elif m == "tree1":
                if ds == "CIC18":
                    L.append(f"\\addplot[only marks, {col}, mark={mk}, mark size=2.3pt] "
                             f"table[col sep=comma, x=x, y={metric}_mean]{{{base}_agg.csv}};")
                else:
                    L.append(f"\\addplot[{col}, dashed, line width=1.5pt, mark={mk}, mark size=1.6pt, mark options={{solid}}] "
                             f"table[col sep=comma, x=x, y={metric}_mean]{{{base}_agg.csv}};")
            else:
                if ds == "CIC18":
                    L.append(f"\\addplot[only marks, {col}, mark={mk}, mark size=2.0pt] "
                             f"table[col sep=comma, x=x, y={metric}_mean]{{{base}_agg.csv}};")
                else:
                    L.append(f"\\addplot[{col}, line width=1.3pt, mark={mk}, mark size=1.5pt] "
                             f"table[col sep=comma, x=x, y={metric}_mean]{{{base}_agg.csv}};")
            if first:
                L.append(f"\\addlegendentry{{{leg}}}")
        return "\n".join(L)
    xt = ",".join(str(v) for v in RUNG_X.values())
    xl = "P0,P1,P3a,P3b,P1+P3b,P5,P1+P3b+P5"
    cap = {"UNSW": "NF-UNSW-NB15-v3", "CIC18": "NF-CSE-CIC-IDS2018-v3"}[ds]
    any_hidden = any(k[1] == ds and any(kk[:3] == k for kk in AGG) for k in UNDER_INVESTIGATION)
    if ds == "CIC18":
        cap_body = ("macro-F1 (top) and attack PR-AUC (bottom) across protocol cells. Open/filled markers: seeds and mean $\\pm$ 95\\% CI; "
                    "white diamonds: composition-driven GraphIDS within-day cells (Table~\\ref{tab:perclass-cic18}); baselines use 70/30 splits."
                    + (" Omitted: cells under investigation." if any_hidden else ""))
    else:
        cap_body = ("macro-F1 (top) and attack PR-AUC (bottom) along the protocol ladder. Open markers: single seeds; filled markers: "
                    "mean $\\pm$ 95\\% CI; dashed line: depth-1 tree.")
    ncols = 3 if has_comp else 4
    prmin = ", ymin=0" if has_comp else ""
    ymax = "1.07" if ds == "UNSW" else "1.04"
    txt = f"""% AUTO-GENERATED by evidence/build_evidence.py ({NOW}); data: figures/data/ladder_{ds.lower()}_*.csv
\\begin{{figure}}[!htbp]
\\centering
\\colorlet{{graphidsc}}{{blue!75!black}}\\colorlet{{negscc}}{{orange!85!black}}\\colorlet{{treec}}{{red!70!black}}
\\begin{{tikzpicture}}
\\begin{{groupplot}}[group style={{group size=1 by 2, vertical sep=0.9cm, xticklabels at=edge bottom}},
  width=0.95\\linewidth, height=5cm, ymax={ymax}, xmin=-0.5, xmax=6.5, xtick={{{xt}}}, xticklabels={{{xl}}},
  ymajorgrids, grid style={{gray!25}}, tick label style={{font=\\footnotesize}}, label style={{font=\\small}},
  yticklabel style={{/pgf/number format/fixed, /pgf/number format/precision=2}}]
\\nextgroupplot[ylabel={{Macro-F1}}, legend columns={ncols}, legend style={{/tikz/every even column/.append style={{column sep=8pt}}, font=\\footnotesize, at={{(0.5,1.04)}}, anchor=south, draw=none}}]
{panel('f1', True)}
\\nextgroupplot[ylabel={{Attack PR-AUC}}{prmin}, xlabel={{Protocol cell (single factor vs.\\ cumulative)}}]
{panel('prauc', False)}
\\end{{groupplot}}
\\end{{tikzpicture}}
\\caption{{{cap}: {cap_body}}}\\label{{fig:merdiven-{ds.lower()}}}
\\end{{figure}}
"""
    (FIGDIR / f"fig_merdiven_{ds.lower()}.tex").write_text(txt, encoding="utf-8")


def fig_schematic():
    txt = r"""% AUTO-GENERATED by evidence/build_evidence.py; no data (protocol definition: research/PREREG.md §4 + Deviations)
\begin{figure}[!htbp]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  node distance=5mm and 6mm,
  box/.style={draw, rounded corners=2pt, text width=2.6cm, align=center, minimum height=1.25cm, font=\footnotesize, inner sep=3pt},
  cum/.style={box, fill=blue!7},
  single/.style={box, dashed, fill=gray!6},
  xd/.style={box, fill=orange!8},
  arr/.style={-{Stealth[length=2.2mm]}, line width=0.9pt},
  lab/.style={font=\scriptsize\itshape, fill=white, inner sep=1pt}]
\node[box, text width=3.1cm] (p0) {\textbf{P0} published\\random stratified split,\\labelled-val threshold};
\node[cum, right=of p0] (p1) {\textbf{P1}\\+ deduplication\\(before split)};
\node[cum, right=of p1] (p13b) {\textbf{P1+P3b}\\+ within-day\\temporal split};
\node[cum, right=of p13b] (p5) {\textbf{P1+P3b+P5}\\+ attack-label-free\\selection \& threshold};
\node[single, below=12mm of p1] (p3a) {\textbf{P3a} global temporal\\(novelty axis)};
\node[single, below=12mm of p13b] (p3b) {\textbf{P3b} within-day\\temporal only};
\node[single, below=12mm of p5] (p5o) {\textbf{P5} attack-label-free\\threshold only};
\node[xd, above=9mm of p13b] (p6) {\textbf{P6} cross-dataset:\\P0 model $\rightarrow$ other\\dataset's P0 test split};
\draw[arr] (p0) -- (p1);
\draw[arr] (p1) -- (p13b);
\draw[arr] (p13b) -- (p5);
\draw[arr] (p0.south) |- (p3a.west);
\draw[arr] (p0.south) |- ([yshift=-5mm]p3a.south) -| (p3b.south);
\draw[arr] ([yshift=-5mm]p3b.south) -| (p5o.south);
\node[lab, anchor=north] at ([yshift=-5mm]p3b.south) {single-factor variants of P0};
\draw[arr] (p0.north) |- (p6.west);
\node[lab, anchor=south] at ([yshift=1mm]p1.north) {cumulative path (P$_{\text{clean}}$)};
\end{tikzpicture}}
\caption{Preregistered protocol ladder: cumulative path (middle row, blue), single-factor variants of P0 (bottom, dashed) and cross-dataset axis P6 (top, orange). Each arrow changes one evaluation factor.}\label{fig:merdiven-sema}
\end{figure}
"""
    (FIGDIR / "fig_merdiven_sema.tex").write_text(txt, encoding="utf-8")


# ============================================================================================ Envanter
def figures_md():
    def a(t, d, c, m="macro_f1"):
        if (t, d, c) in UNDER_INVESTIGATION:
            return "UNDER INVESTIGATION (not reportable)"
        x = AGG.get((t, d, c, m))
        return (f"{x['mean']:.4f}±{x['ci_half']:.4f} (n={x['n']}, id A.{t}.{d}.{c}.{m}.mean)" if x and x["n"] >= 2
                else (f"{x['mean']:.4f} (n={x['n']})" if x else "pending"))
    def p(t, d, c, m="macro_f1"):
        if (t, d, c) in UNDER_INVESTIGATION:
            return "UNDER INVESTIGATION (not reportable)"
        x = DIFFS.get((t, d, c, m))
        return f"{x['mean']:+.4f} [{x['ci_lo']:+.4f}, {x['ci_hi']:+.4f}] (n={x['n']})" if x and x["n"] >= 2 else "pending"
    def q(id_, fmt="{:.3f}"):
        try:
            return fmt.format(ev(id_)) + f" ({id_})"
        except (StopIteration, ValueError, TypeError):
            return f"pending ({id_})"
    md = f"""# Float inventory (AUTO-GENERATED by evidence/build_evidence.py, {NOW})
Numbers come from evidence/evidence.json; cite them via `A.<target>.<data>.<cell>.<metric>.mean`, `D.…`, `D.mech.…`, `G.…`, `C.…` ids.

| Float | File | Generator / data | Supports |
|---|---|---|---|
| Fig. merdiven-sema | paper/figures/fig_merdiven_sema.tex | build_evidence.py::fig_schematic (no data; PREREG §4) | Method: single-factor design |
| Fig. merdiven-unsw | paper/figures/fig_merdiven_unsw.tex | figures/data/ladder_unsw_*.csv | Contribution 2 (trivial-baseline ceiling) |
| Fig. merdiven-cic18 | paper/figures/fig_merdiven_cic18.tex | figures/data/ladder_cic18_*.csv (GraphIDS within-day: ladder_cic18_graphids_comp_*.csv) | Contributions 1/3 (protocol attribution); GraphIDS within-day points = white diamonds, composition-driven (D43) |
| Table targets | paper/tables/tab_targets.tex | C.target.*, C.NEGSC.*, L.* (PREREG §1, negsc_convert.py) | Method: targets and published protocols |
| Table sizinti | paper/tables/tab_sizinti.tex | dup_*.json, prep_stats.json, shortcut_*.csv | Contribution 3 |
| Table ana-unsw / ana-cic18 | paper/tables/tab_ana_*.tex | aggregates.csv, paired_diffs.csv | Contribution 1 |
| Table tabanlar | paper/tables/tab_tabanlar.tex | xgb_*.csv, rf_*.csv | Contributions 2/3 |
| Table kusurlar | paper/tables/tab_kusurlar.tex | STATE D20/D25/D27/D31/D42 + log values (K.NEGSC.E9.*) | Contribution 4 |
| Table perclass-cic18 | paper/tables/tab_perclass_cic18.tex (not yet \\input in results.tex) | V.diag.perclass.*, V.diag.late.*, D.mech.wday.CIC18.counterfactual.* (results/diag/perclass_*.json, composition_counterfactual.csv) | D40 resolution (D43): within-day collapse = test composition |
| Table p6 | paper/tables/tab_p6.tex | cross_baselines.csv, gpu/cross/*.json | P6 (H3) |

## ana_mesaj lines (to be narrated in the body text)
- fig:merdiven-sema — ana_mesaj (gövdede anlatılacak): "Each cell changes one factor of P0; the cumulative path leads to P_clean, the dashed single-factor variants support attribution."
- fig:merdiven-unsw — ana_mesaj (gövdede anlatılacak): "On NF-UNSW-NB15-v3 the depth-1 tree reaches {a('tree1', 'UNSW', 'P0_random')} at P0 while GraphIDS P0 reaches {a('GraphIDS', 'UNSW', 'P0w1')}; the single-threshold ceiling persists on every rung; GraphIDS P3a {a('GraphIDS', 'UNSW', 'P3a_temporal')} (seed variance)."
- fig:merdiven-cic18 — ana_mesaj (gövdede anlatılacak): "On NF-CSE-CIC-IDS2018-v3 XGB P0 {a('XGBoost', 'CIC18', 'P0_random')} drops at P3a to {a('XGBoost', 'CIC18', 'P3a_temporal')} (unseen classes); GraphIDS P3b {a('GraphIDS', 'CIC18', 'P3b_wday')} is composition-driven (D43, Table perclass-cic18), not a leakage effect, while XGB P3b stays at {a('XGBoost', 'CIC18', 'P3b_withinday')} on its own 70/30 day-tail split."
- tab:targets — ana_mesaj (gövdede anlatılacak): "Both targets are pinned to commits ({q('C.target.GraphIDS.commit', '{}')}, {q('C.target.NEGSC.commit', '{}')}); their published protocols use random stratified splits without deduplication, and our patches are opt-in engineering changes."
- tab:sizinti — ana_mesaj (gövdede anlatılacak): "On CIC18, {fint(ev('V.CIC18.prep.conflict_rows'))} label-conflicting rows and {fint(ev('V.CIC18.prep.dup_rows_nonconflict'))} further duplicates; deduplication lowers the attack share from {fpct(ev('V.CIC18.prep.orig_attack_frac'))}% to {fpct(ev('V.CIC18.prep.kept_attack_frac'))}%; under a random split {fpct(ev('V.CIC18.random_70_30.test_attack_in_train_frac'))}% of test attacks also occur verbatim in training."
- tab:ana-unsw — ana_mesaj (gövdede anlatılacak): "GraphIDS UNSW: P1 Δ {p('GraphIDS', 'UNSW', 'P1dedup')}, P3a Δ {p('GraphIDS', 'UNSW', 'P3a_temporal')}, P1+P3b Δ {p('GraphIDS', 'UNSW', 'P3b_dedup_wday')}; P1+P3b+P5 Δ {p('GraphIDS', 'UNSW', 'P5_clean')} is explained by threshold drift: benign FPR at the label-free threshold {q('D.mech.P5.UNSW.P5_clean.test_benign_fpr_at_thr.min')}–{q('D.mech.P5.UNSW.P5_clean.test_benign_fpr_at_thr.max')} vs {q('D.mech.P5.UNSW.P5only_labelfree.test_benign_fpr_at_thr.min')}–{q('D.mech.P5.UNSW.P5only_labelfree.test_benign_fpr_at_thr.max')} without drift, while TPR@FPR=1% stays {q('D.mech.P5.UNSW.P5_clean.tpr_at_fpr1.min')} (ranking intact). Write the mechanism, never the bare F1."
- tab:ana-cic18 — ana_mesaj (gövdede anlatılacak): "Replication gate: GraphIDS CIC18 P0 {a('GraphIDS', 'CIC18', 'P0w2')} vs published {q('L.GraphIDS.CIC18.macro_f1', '{:.4f}')} → gap {q('G.GraphIDS.CIC18.macro_f1.replication_gap', '{:+.4f}')} = {q('G.GraphIDS.CIC18.macro_f1.gate', '{}')} (contributors unmeasured hypotheses). NEGSC P0 binary {a('NEGSC', 'CIC18', 'P0', 'binary_macro_f1')}, multi-class {a('NEGSC', 'CIC18', 'P0', 'multi_macro_f1')}. GraphIDS P3b Δ {p('GraphIDS', 'CIC18', 'P3b_wday')} is composition-driven (D43): report it only with the per-class mechanism. NEGSC within-day pending."
- tab:tabanlar — ana_mesaj (gövdede anlatılacak): "Baseline drops on CIC18 concentrate at P3a (XGB Δ {p('XGBoost', 'CIC18', 'P3a_temporal')}); the within-day baseline cells are reportable (D43) but their 70/30 day-tail test slice differs in class composition from P0; on UNSW every cell sits at the ceiling."
- tab:kusurlar — ana_mesaj (gövdede anlatılacak): "Both released codes carry leakage hazards (checkpoint auto-resume, labelled validation) and portability defects; the DataLoader worker count alone changes macro-F1 at a fixed seed, and NEGSC's report cell crashes under within-day splitting ({q('K.NEGSC.E9.n_classes_in_report', '{}')} classes vs {q('K.NEGSC.E9.n_target_names', '{}')} target names; patch E9)."
- tab:perclass-cic18 — ana_mesaj (gövdede anlatılacak): "Within-day splitting moves the CIC18 test slice onto Bot and late-day Infilteration, which GraphIDS separates poorly even under P0; re-weighting P0's late-flow per-class rates to the within-day mix reproduces the collapse for 4 of 5 P0 seeds (median 0.002 vs 0.004–0.007)." Ids: native {q('D.mech.wday.CIC18.counterfactual.p0_native.mean')}, re-weighted {q('D.mech.wday.CIC18.counterfactual.p0_reweight.mean')}, late re-weighted median {q('D.mech.wday.CIC18.counterfactual.p0_reweight_late.median')}, within-day actual {q('D.mech.wday.CIC18.counterfactual.wday_actual.min')}–{q('D.mech.wday.CIC18.counterfactual.wday_actual.max')}; per P0 seed late re-weighted max: {', '.join(q(f'D.mech.wday.CIC18.counterfactual.p0_reweight_late.by_p0.s{k}.max') for k in range(5))}. "4 of 5" = P0 seeds s0–s3 (late re-weighted ≤ 0.070) vs s4 (0.427, the only seed that separates Bot); it is a reading of these five records, not a separate test."
- tab:p6 — ana_mesaj (gövdede anlatılacak): "GraphIDS UNSW→CIC18 transfer flags almost everything: benign FPR at the source threshold {q('D.mech.P6.CIC18.P6_unsw2cic18.test_benign_fpr_at_thr.min')}–{q('D.mech.P6.CIC18.P6_unsw2cic18.test_benign_fpr_at_thr.max')} because target benign errors are {q('D.mech.P6.CIC18.P6_unsw2cic18.benign_q50_over_thr.min', '{:.1f}')}–{q('D.mech.P6.CIC18.P6_unsw2cic18.benign_q50_over_thr.max', '{:.1f}')}× the source threshold (median); even an oracle target threshold gives TPR@FPR=1% {q('D.mech.P6.CIC18.P6_unsw2cic18.tpr_at_fpr1.min')}–{q('D.mech.P6.CIC18.P6_unsw2cic18.tpr_at_fpr1.max')}. Baselines reach P6 macro-F1 {a('XGBoost', 'CIC18', 'P6_unsw2cic18')} (XGB)."
"""
    (WS / "evidence" / "figures.md").write_text(md, encoding="utf-8")


# ============================================================================================ Ana akış
def main():
    global AGG, BY, DIFFS, NOW
    NOW = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    parse_graphids()
    parse_baselines()
    parse_negsc()
    parse_cross()
    check_cross_replication()
    dl = dataset_level()
    DL_CACHE.extend(dl)
    diag_wday()
    diag_perclass()
    diag_late()
    diag_counterfactual()
    diag_pool()
    defect_e9()
    defect_e10()
    defect_worker_s0()
    diag_negsc_composition()
    config_entries()
    lit_negsc()
    BY, AGG = aggregate()
    DIFFS = paired_diffs(BY)
    mech_entries()
    gate_entries()

    # ---- kanıt kayıtları
    prev_terk = {}
    ej = HERE / "evidence.json"
    if ej.exists():
        try:
            for k in json.loads(ej.read_text(encoding="utf-8")).get("kayitlar", []):
                if k.get("durum") == "terk":
                    prev_terk[k["id"]] = k.get("paradigma")
        except Exception as e:  # bozuk defter -> uyar, devam et
            flag("SARI", "eski_defter_okunamadi", str(e))

    def durum_of(t, d, c):
        return "UNDER_INVESTIGATION" if (t, d, c) in UNDER_INVESTIGATION else "gecerli"

    for r in rows:
        st = durum_of(r["target"], r["dataset"], r["cell"])
        evid.append(dict(id=f"R.{r['target']}.{r['dataset']}.{r['cell']}.s{r['seed']}.{r['metric']}", metrik=r["metric"],
                         yontem=r["target"], veri_seti=DS_LONG[r["dataset"]], hucre=r["cell"], basamak=r["rung"], seed=r["seed"],
                         deger=r["value"], birim=r["unit"], kaynak="yazilim", kaynak_dosya=r["source_file"],
                         kaynak_konum=r["source_loc"], nasil=r["how"], atif=None, durum=st,
                         uyari=UNDER_INVESTIGATION.get((r["target"], r["dataset"], r["cell"]))))
    for (t, d, c, m), a in sorted(AGG.items()):
        st = durum_of(t, d, c)
        cs = cell_status(t, d, c)
        base = dict(metrik=m, yontem=t, veri_seti=DS_LONG[d], hucre=c, basamak=cellmeta.get((t, d, c), {}).get("rung"),
                    kaynak="yazilim", kaynak_dosya="evidence/long_table.csv",
                    kaynak_konum=f"target={t}, dataset={d}, cell={c}, metric={m}, seeds={a['seeds']}", atif=None, durum=st,
                    hucre_durumu=cs, uyari=UNDER_INVESTIGATION.get((t, d, c)))
        evid.append(dict(base, id=f"A.{t}.{d}.{c}.{m}.mean", deger=a["mean"], nasil="seed ortalaması"))
        evid.append(dict(base, id=f"A.{t}.{d}.{c}.{m}.n", deger=a["n"], nasil="seed sayısı"))
        if a["n"] >= 2:
            evid.append(dict(base, id=f"A.{t}.{d}.{c}.{m}.sd", deger=a["sd"], nasil="örneklem sd (ddof=1)"))
            evid.append(dict(base, id=f"A.{t}.{d}.{c}.{m}.ci95_half", deger=a["ci_half"],
                             nasil=f"t_{{0.975, df={a['n'] - 1}}} * sd / sqrt(n)"))
    for (t, d, c, m), p in sorted(DIFFS.items()):
        st = durum_of(t, d, c)
        base = dict(metrik=f"delta_{m}", yontem=t, veri_seti=DS_LONG[d], hucre=c, referans=p["ref"], kaynak="yazilim",
                    kaynak_dosya="evidence/long_table.csv",
                    kaynak_konum=f"{c} - {p['ref']} (seed-eşleştirilmiş, seeds={p['seeds']})", atif=None, durum=st,
                    anlamli_ga=p["sig"], not_=p["note"] or None, uyari=UNDER_INVESTIGATION.get((t, d, c)))
        evid.append(dict(base, id=f"D.{t}.{d}.{c}.{m}.mean", deger=p["mean"], nasil="ortalama(hücre_s - ref_s)"))
        if p["n"] >= 2:
            evid.append(dict(base, id=f"D.{t}.{d}.{c}.{m}.ci95_lo", deger=p["ci_lo"], nasil=f"ort - t(df={p['n'] - 1})*sd/sqrt(n)"))
            evid.append(dict(base, id=f"D.{t}.{d}.{c}.{m}.ci95_hi", deger=p["ci_hi"], nasil=f"ort + t(df={p['n'] - 1})*sd/sqrt(n)"))
            evid.append(dict(base, id=f"D.{t}.{d}.{c}.{m}.p_holm", deger=p["p_holm"],
                             nasil="Holm-Bonferroni adjusted two-sided paired t-test p-value within (target, dataset, metric)"))
    for id_, met, ds, val, src, loc, how in dl:
        evid.append(dict(id=id_, metrik=met, yontem="veri-denetimi", veri_seti=DS_LONG[ds], deger=val, birim="", kaynak="yazilim",
                         kaynak_dosya=src, kaynak_konum=loc, nasil=how, atif=None, durum="gecerli"))
    for t, ds, met, val, src, loc in LIT:
        evid.append(dict(id=f"L.{t}.{ds}.{met}", metrik=met, yontem=t, veri_seti=DS_LONG[ds], deger=val, birim="",
                         kaynak="literatur", kaynak_dosya=src, kaynak_konum=loc,
                         nasil="yazarların bildirdiği değer (DGL dalı); yalnız replikasyon kapısı bağlamı, tabloya konmaz",
                         atif=LIT_ATIF, durum="gecerli"))
        ag = AGG.get((t, ds, REF_CELL[(t, ds)], met))
        if ag:
            evid.append(dict(id=f"G.{t}.{ds}.{met}.replication_gap", metrik=f"replication_gap_{met}", yontem=t,
                             veri_seti=DS_LONG[ds], deger=ag["mean"] - val, birim="", kaynak="yazilim",
                             kaynak_dosya="evidence/evidence.json",
                             kaynak_konum=f"A.{t}.{ds}.{REF_CELL[(t, ds)]}.{met}.mean - L.{t}.{ds}.{met}",
                             nasil="türetilmiş: bizim P0 ortalaması - makale değeri (PREREG §4 kapısı ±0.02 / ±0.05)",
                             atif=LIT_ATIF, durum="gecerli", hucre_durumu=cell_status(t, ds, REF_CELL[(t, ds)])))
    evid.extend(extra_ev)
    for e in evid:
        if e["id"] in prev_terk:
            e["durum"] = "terk"
            e["paradigma"] = prev_terk[e["id"]]
        e.setdefault("uyari", None)
    ids = [e["id"] for e in evid]
    assert len(ids) == len(set(ids)), "yinelenen kanıt id'si"

    sanity(BY)

    # ---- hücre durum tablosu
    status_tab = []
    for (t, d, c), meta in sorted(cellmeta.items(), key=lambda k: (k[0][1], k[0][0], RUNG_ORDER.index(k[1]["rung"])
                                                                     if k[1]["rung"] in RUNG_ORDER else 99, k[0][2])):
        n = max((a["n"] for k, a in AGG.items() if k[:3] == (t, d, c)), default=0)
        status_tab.append(dict(target=t, dataset=d, cell=c, rung=meta["rung"], n=n, status=cell_status(t, d, c)))

    meta = dict(
        donanim="RTX 4050 6 GB, 32 GB RAM, 16 mantıksal çekirdek, Windows 11 (STATE D15/D31)",
        tarih=NOW, tekrar_sayisi=N_FULL,
        kosul="artımlı (deneyler sürüyor); GraphIDS UNSW 1 işçi, CIC18 2 işçi, P0(6 işçi) yalnız sapma; tabanlar 70/30, CIC18 %20",
        istatistik="t-tabanlı %95 GA (df=n-1), seed-eşleştirilmiş fark; Holm/bootstrap YOK (onaylanmadı, D34)",
        id_semasi="R.<hedef>.<veri>.<hücre>.s<seed>.<metrik> | A.… .mean/.sd/.ci95_half/.n | D.… .mean/.ci95_lo/.ci95_hi | "
                  "V.<veri>.<anahtar> veri denetimi | S. kısayol | K. kod kusuru sayımı | L. literatür | G. replikasyon farkı",
        haric_tutulan=sorted(excluded),
        tamamlanmamis_loglar=running,
        hucre_durumu=status_tab,
    )
    def clean(o):
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return o
    ej.write_text(json.dumps(clean(dict(deney_meta=meta, uyarilar=flags, kayitlar=evid)), ensure_ascii=False, indent=1),
                  encoding="utf-8")

    with open(HERE / "long_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["target", "dataset", "cell", "rung", "seed", "metric", "value", "unit", "status",
                                          "source_file", "source_loc", "how"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["target"], r["dataset"], r["cell"], r["metric"], r["seed"])):
            w.writerow(dict(r, status=durum_of(r["target"], r["dataset"], r["cell"])))
    with open(HERE / "aggregates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target", "dataset", "cell", "rung", "metric", "n", "mean", "sd", "ci95_half", "ci95_lo", "ci95_hi", "cell_status"])
        for (t, d, c, m), a in sorted(AGG.items()):
            w.writerow([t, d, c, cellmeta.get((t, d, c), {}).get("rung"), m, a["n"], a["mean"], a["sd"], a["ci_half"],
                        a["ci_lo"], a["ci_hi"], cell_status(t, d, c)])
        for s in status_tab:
            if s["status"] == "PENDING":
                w.writerow([s["target"], s["dataset"], s["cell"], s["rung"], "*", 0, "", "", "", "", "", "PENDING"])
    with open(HERE / "paired_diffs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target", "dataset", "cell", "ref", "metric", "n_pairs", "mean_diff", "sd", "ci95_half", "ci95_lo", "ci95_hi",
                    "ci_excludes_0", "note", "cell_status"])
        for (t, d, c, m), p in sorted(DIFFS.items()):
            w.writerow([t, d, c, p["ref"], m, p["n"], p["mean"], p["sd"], p["ci_half"], p["ci_lo"], p["ci_hi"], p["sig"], p["note"],
                        cell_status(t, d, c)])

    # ---- tablolar + figürler
    tab_macros()
    tab_main("UNSW"); tab_main("CIC18"); tab_baselines(); tab_leakage(); tab_defects(); tab_p6(); tab_targets(); tab_perclass()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    written = fig_data()
    fig_ladder("UNSW", written); fig_ladder("CIC18", written); fig_schematic()
    figures_md()

    # ---- SANITY_ALERT (elle yazılmış "## ..." bölümleri korunur; "## [AUTO]" bölümleri yeniden yazılır)
    sa = HERE / "SANITY_ALERT.md"
    manual = []
    if sa.exists():
        blk, keep = [], False
        for ln in sa.read_text(encoding="utf-8").split("\n"):
            if ln.startswith("## "):
                if keep and blk:
                    manual.append("\n".join(blk).rstrip())
                blk, keep = [ln], not ln.startswith("## [AUTO]")
            elif keep:
                blk.append(ln)
        if keep and blk:
            manual.append("\n".join(blk).rstrip())
    lines = [f"# SANITY_ALERT (AUTO table + preserved manual log — evidence/build_evidence.py, {NOW})", "",
             "| seviye | kod | mesaj |", "|---|---|---|"]
    order = {"KIRMIZI": 0, "KIRMIZI-ACIK": 1, "SARI": 2, "BULGU": 3, "BILGI": 4}
    for fl in sorted(flags, key=lambda x: order.get(x["seviye"], 9)):
        lines.append(f"| {fl['seviye']} | {fl['kod']} | {fl['mesaj'].replace('|', '/')} |")
    # açık alarmlar
    def evv(i):
        return next((e["deger"] for e in evid if e["id"] == i), None)
    comp = []
    for s in SEEDS:
        pw, pn = evv(f"V.diag.wday.CIC18.s{s}.within_day.test.attack_prevalence"), evv(f"V.diag.wday.CIC18.s{s}.within_day.test.n_attack_classes")
        ps, sn = evv(f"V.diag.wday.CIC18.s{s}.stratified.test.attack_prevalence"), evv(f"V.diag.wday.CIC18.s{s}.stratified.test.n_attack_classes")
        bi = evv(f"V.diag.wday.CIC18.s{s}.within_day.test.bot_infil_share_of_attacks")
        if pw is not None:
            comp.append(f"s{s}: within-day test prevalence {pw:.4f} ({pn} attack classes, Bot+Infilteration {bi:.3f} of attacks) "
                        f"vs stratified {ps:.4f} ({sn} classes)")
    g_rows = [f"s{r['seed']} F1 {r['value']:.4f}" for r in rows if (r["target"], r["dataset"], r["cell"], r["metric"]) ==
              ("GraphIDS", "CIC18", "P3b_wday", "macro_f1")]
    def fx(i, f="{:.3f}"):
        v = evv(i)
        return "n/a" if v is None else f.format(v)
    cfb = "D.mech.wday.CIC18.counterfactual"
    mech = (f"P0 attack TPR@1%FPR on its own mix {fx(cfb + '.p0_native.mean')} (mean) -> re-weighted to the within-day "
            f"attack mix {fx(cfb + '.p0_reweight.mean')} -> with late-day class rates {fx(cfb + '.p0_reweight_late.median')} "
            f"(median, {fx(cfb + '.p0_reweight_late.n', '{:.0f}')} pairs) vs within-day actual "
            f"{fx(cfb + '.wday_actual.min')}-{fx(cfb + '.wday_actual.max')}; Bot TPR@1%FPR under P0 "
            f"{fx('V.diag.perclass.CIC18.P0w2.agg.pool.bot.tpr_at_1pct_fpr.min')}-"
            f"{fx('V.diag.perclass.CIC18.P0w2.agg.pool.bot.tpr_at_1pct_fpr.max')}; Infilteration early vs late (P0, mean) "
            f"{fx('V.diag.late.CIC18.P0w2.agg.pool.infil.early.tpr_at_1pct_fpr.mean')} vs "
            f"{fx('V.diag.late.CIC18.P0w2.agg.pool.infil.late.tpr_at_1pct_fpr.mean')}")
    pend = sorted(UNDER_INVESTIGATION)
    lines += ["", f"## [AUTO] Open alarms ({NOW})", "",
              "### D40 remainder — NEGSC CIC18 within-day cells (PENDING, no results)" if pend else "### D40 — none open",
              "- Cells: " + (", ".join(f"{t}/{d}/{c}" + (" (data present -> \\inc, review composition)" if any(kk[:3] == (t, d, c) for kk in AGG) else " (no results -> \\tbd)")
                                       for (t, d, c) in pend) or "none"),
              f"- Running: {', '.join(x for x in running if 'cic18' in x) or 'none'}.",
              "- Rule: NEGSC within-day numbers enter the text only after their per-class test composition is reviewed against the "
              "D43 mechanism (same split family; volumetric classes absent from late-day test slices).",
              "", "### D40 context (GraphIDS, now resolved — see Resolved alarms)",
              f"- GraphIDS CIC18 P3b_wday finished runs: {', '.join(g_rows) or 'none'}.",
              "- Composition evidence (V.diag.wday.*, research/results/diag/wday_cic18_composition.csv): " + ("; ".join(comp) or "missing"),
              f"- Per-class detection (V.diag.perclass.*, V.diag.late.*): {len(PERCLASS)} per-class + {len(LATE)} early/late file(s) ingested.",
              f"- Mechanism numbers (D.mech.wday.CIC18.counterfactual.*): {mech}.",
              "", "### Replication gate (G.*.gate)"]
    for e in evid:
        if e["id"].startswith("G.") and e["id"].endswith(".gate"):
            lines.append(f"- {e['id']} = {e['deger']}" + (f" — {e['uyari']}" if e.get("uyari") else ""))
    lines += ["", f"## [AUTO] Resolved alarms ({NOW})", ""]
    for t, d, c, msg in RESOLVED:
        extra = (" Table mark \\cmp{} (tab:ana-cic18), white diamonds in fig:merdiven-cic18; per-class evidence in "
                 "tab:perclass-cic18." if (t, d, c) in COMPOSITION else
                 (" Marker \\uinv{} lifted; caption of tab:tabanlar states the composition difference."
                  if (t, d, c) in BASE_COMPOSITION else ""))
        lines.append(f"- {t}/{d}/{c}: {msg}{extra} UNDER_INVESTIGATION flag removed in build_evidence.py.")
    if COMPOSITION:
        lines.append(f"- D43 mechanism numbers: {mech}.")
    lines += [""] + [m + "\n" for m in manual]
    sa.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # ---- konsol özeti
    print(f"kayit={len(evid)} satir={len(rows)} uyari={len(flags)}")
    cnt = defaultdict(list)
    for s in status_tab:
        cnt[s["status"]].append(f"{s['target']}/{s['dataset']}/{s['cell']}(n={s['n']})")
    for k in ("COMPLETE", "PARTIAL", "UNDER_INVESTIGATION", "PENDING"):
        print(f"{k} [{len(cnt[k])}]: " + ", ".join(cnt[k]))
    print("tamamlanmamis log:", running)
    for fl in sorted(flags, key=lambda x: order.get(x["seviye"], 9)):
        print(f"[{fl['seviye']}] {fl['kod']}: {fl['mesaj']}")


if __name__ == "__main__":
    main()
