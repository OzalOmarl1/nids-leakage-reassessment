# Skorlar Nereden Geliyor? Yayımlanmış Graf Tabanlı Ağ Saldırı Tespit Sistemlerinin Faktör Bazlı Yeniden Değerlendirmesi

[![Kod lisansı: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Kayıt lisansı: CC BY 4.0](https://img.shields.io/badge/records-CC%20BY%204.0-lightgrey.svg)](#lisans)
[![Python 3.12 | 3.10](https://img.shields.io/badge/python-3.12%20%7C%203.10-blue.svg)](requirements.txt)
[![PyTorch 2.8.0 | 2.2.2](https://img.shields.io/badge/pytorch-2.8.0%20%7C%202.2.2-orange.svg)](reproduce.md)
[![Ön-kayıt: kurum içi dondurulmuş](https://img.shields.io/badge/preregistration-internally%20frozen-informational.svg)](PREREG.md)
[![Durum: makale hazırlık aşamasında](https://img.shields.io/badge/status-manuscript%20in%20preparation-yellow.svg)](#atıf)

Yayımlanmış graf sinir ağı (GNN) tabanlı ağ saldırı tespit sistemlerinde (NIDS) **veri sızıntısı**, **saldırı yeniliği**, **sınıf bileşimi kayması**, **eşik kalibrasyonu** ve **veri seti kısayollarını** tek tek ayıran, kurum içi ön-kayıtlı deneysel denetim deposu. Sabit commit'lerdeki **GraphIDS** (NeurIPS 2025) ve **NEGSC** (*Computer Networks*, 2024) kodları ile sığ ve topluluk ağaç taban çizgileri, **NF-UNSW-NB15-v3** ve **NF-CSE-CIC-IDS2018-v3** üzerinde **67 eksiksiz protokol hücresinde** (hücre başına `5` tohum) yeniden çalıştırılmıştır.

> **Where do the scores come from? A factor-wise re-evaluation of released graph-based network intrusion detectors**<br>
> Ozal OMARLI ([ORCID: 0009-0009-4351-6481](https://orcid.org/0009-0009-4351-6481)), Ilker YONCACI ([ORCID: 0009-0005-4263-9632](https://orcid.org/0009-0005-4263-9632))<br>
> Ostim Teknik Üniversitesi, Ankara, Türkiye · Makale hazırlık aşamasında. English: [README.md](README.md)

![NetFlow-v3 kıyaslamalarında protokol merdiveni makro-F1](figures/fig_protocol_ladder.png)

*NF-UNSW-NB15-v3 (sol) ve NF-CSE-CIC-IDS2018-v3 (sağ) üzerinde `evidence/aggregates.csv` dosyasından `scripts/make_readme_figures.py` ile doğrudan üretilen 5 tohum ortalamaları ve %95 t-güven aralıkları. Her basamak yayımlanan protokole (`P0`) göre yalnızca tek bir faktörü değiştirir: tekilleştirme (`P1`), gün içi zamansal bölme (`P3b`), küresel zamansal bölme (`P3a`), saldırı etiketsiz doğrulama eşiği (`P5`), birleşik temiz protokoller (`P1+P3b`, `P1+P3b+P5`) ve çapraz veri seti aktarımı (`P6`).*

---

## Çalışmanın özeti

- **Tek faktörlü protokol merdiveni.** Her basamak yalnızca bir değerlendirme faktörünü değiştirir (`P0 -> P1, P3b, P1+P3b, P3a, P5, P1+P3b+P5, P6`); karşılaştırmalar aynı `5` tohum (`s in {0, 1, 2, 3, 4}`) üzerinde eşleştirilir ve Holm–Bonferroni düzeltmesiyle denetlenir. Protokol kuralları, replikasyon kapısı eşikleri (`±2 pp` / `±5 pp`) ve tarihli sapmalar kurum içinde [`PREREG.md`](PREREG.md) dosyasında dondurulmuştur.
- **NF-UNSW-NB15-v3 tavan etkisi ve eşik kayması.** Derinlik-1 karar ağacı `P0` basamağında `0.9981` makro-F1'e ulaşarak GraphIDS'i (`0.9855`) geçer ve veri seti içi her basamakta `0.9980`–`0.9989` aralığında kalır; bunun nedeni `MAX_TTL` kısayolunun (`0.998` tek öznitelik ROC-AUC) NetFlow-v3'te de sürmesidir. Tekilleştirme, gün içi bölme ve saldırı etiketsiz eşik (`P1+P3b+P5`) birleştirildiğinde GraphIDS en büyük veri seti içi düşüşünü yaşar (`0.6018`, `Δ = -0.3837`); sıralama bozulmadığı (`TPR@1%FPR = 1.000`, `PR-AUC = 0.9838`) hâlde normal trafik eşik kayması (`%1` hedefe karşı `0.210`–`0.357` test normal FPR) düşüşü belirler.
- **NF-CSE-CIC-IDS2018-v3 yenilik ve ters yönlü sınıf bileşimi kayması.** Küresel zamansal bölme (`P3a`) test kümesine `%100` görülmemiş saldırı sınıfları yerleştirir (XGBoost `0.9840`'tan `0.4831`'e düşer), normal trafikle eğitilen GraphIDS ise sıralama gücünü korur (`PR-AUC = 0.7762`, `Δ = -0.0040`). Gün içi bölme, bölme oranına bağlı olarak test sınıf bileşimini zıt yönlerde kaydırır: GraphIDS'in `80/10/10` kuyruğu hacimsel saldırıları dışarıda bırakır (`%99.5` Bot + Infilteration; makro-F1 `0.5507` / `0.5045`), NEGSC'nin `70/30` kuyruğu ise `DDOS_attack-HOIC` ve `SSH-Bruteforce` payını artırır (`46.9% -> 77.5% -> 87.1%`) ve NEGSC `P1+P3b` altında Bot ve Infilteration sınıflarında `0.000` alsa dahi ikili makro-F1'i `0.9127` / `0.9323` düzeyinde tutar.
- **Çapraz veri seti çöküşü ve 13 kod kusuru.** Değerlendirilen hiçbir model yeniden eğitim olmadan UNSW ve CIC18 arasında aktarılamaz (her iki yönde `Δ <= -0.399` makro-F1; GraphIDS UNSW->CIC18 `0.1171`, CIC18->UNSW `0.0512`). Yayımlanan kodlarda 13 somut kusur belgelenmiştir: protokoller arası sessiz kontrol noktası yeniden kullanımı (`5/5` geçersiz koşum elendi), sabit tohum 0'da aynı `0.9981` PR-AUC'ta DataLoader işçi sayısı hassasiyeti (`0.9936` vs. `0.9358`) ve NEGSC'nin `sub_loss_batch` seyrek yığın çökmesi (yama öncesi `6/10` tekilleştirilmiş koşum çöktü; `E10` yaması ile `323` yozlaşmış yığın korundu).

---

## Replikasyon kapısı (`P0` vs. yayımlanan değerler)

| Hedef | Veri Seti | Metrik | Yayımlanan | Bizim `P0` (5 tohum ort., SS) | Fark | Kapı kararı (`±2` / `±5 pp`) |
|---|---|---|---:|---:|---:|---|
| GraphIDS | NF-UNSW-NB15-v3 | Makro-F1 | `0.9961` | `0.9855` (`0.0280`) | `-1.06 pp` | Tekrarlandı |
| GraphIDS | NF-UNSW-NB15-v3 | PR-AUC | `0.9998` | `0.9987` (`0.0013`) | `-0.11 pp` | Tekrarlandı |
| GraphIDS | NF-CSE-CIC-IDS2018-v3 | Makro-F1 | `0.9447` | `0.8810` (`0.0727`) | `-6.37 pp` | Tekrarlanamadı |
| GraphIDS | NF-CSE-CIC-IDS2018-v3 | PR-AUC | `0.8819` | `0.7802` (`0.0836`) | `-10.17 pp` | Tekrarlanamadı |
| NEGSC | NF-CSE-CIC-IDS2018-v3 | Ağırlıklı Çoklu-F1 | `0.9743` (v2) | `0.9381` (`0.0217`, v3) | `-3.62 pp` | Kısmi (v2->v3 uyarlama) |

![Replikasyon kapısı karşılaştırması](figures/fig_replication_gate.png)

*Yayımlanan başlık skorlarının sabit commit `P0` tekrarlarımızla (`5` tohum, `%95` t-GA) karşılaştırması (`evidence/aggregates.csv`).*

---

## Temel protokol merdiveni sonuçları (`evidence/aggregates.csv` ve `evidence/paired_diffs.csv`)

### NF-UNSW-NB15-v3 (5 tohum ortalaması; GraphIDS Δ değeri `P0w1` ile eşleştirilmiştir)

| Protokol basamağı | GraphIDS Makro-F1 (`Δ` vs. P0) | GraphIDS PR-AUC | Derinlik-1 Ağaç Makro-F1 | XGBoost Makro-F1 |
|---|---:|---:|---:|---:|
| `P0` (yayımlanan bölme) | `0.9855` (ref) | `0.9987` | `0.9981` | `1.0000` |
| `P1` (tekilleştirme) | `0.9988` (`+0.0133`) | `0.9975` | `0.9986` | `0.9999` |
| `P3b` (gün içi) | `0.9944` (`+0.0090`) | `0.9954` | `0.9982` | `1.0000` |
| `P1+P3b` (tekilleştirme + gün içi) | `0.9731` (`-0.0124`) | `0.9935` | `0.9989` | `1.0000` |
| `P3a` (küresel zamansal) | `0.8912` (`-0.0942`) | `0.9216` | `0.9980` | `1.0000` |
| `P5` (etiketsiz eşik) | `0.9513` (`-0.0342`) | `0.9916` | — | — |
| `P1+P3b+P5` (birleşik temiz) | `0.6018` (`-0.3837`) | `0.9838` | — | — |
| `P6` (CIC18 -> UNSW) | `0.0512` (`-0.9343`) | `0.3035` | `0.4375` | `0.4799` |

### NF-CSE-CIC-IDS2018-v3 (5 tohum ortalaması; GraphIDS Δ vs. `P0w2`, NEGSC Δ vs. `P0`)

| Protokol basamağı | GraphIDS Makro-F1 (`Δ`) | GraphIDS PR-AUC | NEGSC İkili Makro-F1 (`Δ`) | NEGSC Çoklu-Makro-F1 | Derinlik-1 Ağaç | XGBoost |
|---|---:|---:|---:|---:|---:|---:|
| `P0` (yayımlanan bölme) | `0.8810` (ref) | `0.7802` | `0.8983` (ref) | `0.4391` | `0.8318` | `0.9840` |
| `P1` (tekilleştirme) | `0.8754` (`-0.0056`) | `0.5857` | `0.9201` (`+0.0218`) | `0.5236` | `0.7452` | `0.9719` |
| `P3b` (gün içi) | `0.5507` (`-0.3303`) | `0.1787` | `0.9127` (`+0.0145`) | `0.2544` | `0.8249` | `0.9792` |
| `P1+P3b` (tekilleştirme + gün içi) | `0.5045` (`-0.3765`) | `0.0058` | `0.9323` (`+0.0340`) | `0.3028` | `0.8267` | `0.9648` |
| `P3a` (küresel zamansal) | `0.6887` (`-0.1923`) | `0.7762` | — | — | `0.4858` | `0.4831` |
| `P5` (etiketsiz eşik) | `0.7411` (`-0.1400`) | `0.7312` | — | — | — | — |
| `P1+P3b+P5` (birleşik temiz) | `0.4988` (`-0.3822`) | `0.0061` | — | — | — | — |
| `P6` (UNSW -> CIC18) | `0.1171` (`-0.7639`) | `0.4039` | — | — | `0.4324` | `0.4657` |

![P0'a göre tohum-eşli makro-F1 farkları](figures/fig_paired_deltas.png)

*`evidence/paired_diffs.csv` üzerinden `P0`'a göre tohum-eşli makro-F1 farkları (`5` tohum, `%95` t-GA). Turuncu işaretçiler `%95` güven aralığı sıfırı dışlayan düşüşleri gösterir.*

---

## Depo yapısı

| Klasör / Dosya | İçerik |
|---|---|
| `scripts/` | Denetim, taban çizgi, çapraz veri seti, tanı, NEGSC dönüştürücü, README figür üreticisi ve bash koşucuları (`15` `.py` + `11` `.sh`) |
| `evidence/` | Kanıt hattı (`build_evidence.py`, `valchk.py`, `evchk.py`, `citechk.py`) ve tam türetilmiş tablolar (`aggregates.csv`, `paired_diffs.csv`, `long_table.csv`) |
| `patches/` | Üst akış GraphIDS için isteğe bağlı yama farkı (`graphids_optin.patch`) |
| `sample_data/` | Her iki NetFlow-v3 veri seti için 20 satırlık şema örnekleri (`55` özdeş sütun) ve indirme talimatları |
| `figures/` | Bu README'de gömülü PNG şekilleri (`scripts/make_readme_figures.py` ile üretilir) |
| `tests/` | Hafif CPU `pytest` duman testleri (`test_smoke.py`) |
| `PREREG.md` | Kurum içi dondurulmuş ön-kayıt, replikasyon kapısı kuralları ve tarihli sapma günlüğü |
| `reproduce.md` | Adım adım çift-ortam kurulumu, üst akış sabitleme ve tam deney koşum sırası |
| `candidates.csv` | 9 depoluk hedef eleme matrisi (`C1`–`C8`, `X1`) |
| `env.sh`, `requirements.txt` | Deterministik çalışma varsayılanları ve birincil Python bağımlılıkları |
| `LICENSE`, `CITATION.cff`, `.gitattributes` | Apache-2.0 lisans metni, makine-okunur atıf üstverisi ve LF/Linguist ayarları |

---

## Kurulum

Windows 11 üzerinde Python `3.12.15` + PyTorch `2.8.0+cu128` + PyG `2.7.0` (GraphIDS, ağaç taban çizgileri, kanıt hattı) ve Python `3.10.22` + PyTorch `2.2.2+cu121` + DGL `2.2.1+cu121` (NEGSC) ortamlarında, tek NVIDIA RTX 4050 Laptop GPU (`6 GB` VRAM) ile test edilmiştir.

```bash
git clone https://github.com/OzalOmarl1/nids-leakage-reassessment.git
cd nids-leakage-reassessment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

---

## Deneyleri yeniden üretme

Adım adım kurulum, çift sanal ortam hazırlığı, sabit üst akış commit'leri (`GraphIDS @ bf4efdd`, yalnızca yerel `NEGSC @ 11791e7`) ve koşum sırası [reproduce.md](reproduce.md) belgesindedir. Yalnızca `evidence/*.csv` kayıtlarından üç README şeklini yeniden üretmek için (CPU, saniyeler):

```bash
python -B scripts/make_readme_figures.py
```

---

## Veri

Her iki veri seti **The University of Queensland** tarafından ticari olmayan araştırma ve atıf koşullarıyla yayımlanmaktadır (tam veri setleri bu depoda dağıtılmaz; bkz. [`sample_data/README.md`](sample_data/README.md)):

- **NF-UNSW-NB15-v3** (`doi:10.48610/6e0eda1`): `2,365,424` akış (`%5.4` saldırı, `9` saldırı sınıfı, `47` akış özniteliği); tekilleştirme sonrası `1,230,871` akış (`%7.9` saldırı, `0` ikili etiket çakışması).
- **NF-CSE-CIC-IDS2018-v3** (`doi:10.48610/ece9b83`): `20,115,529` akış (`%12.9` saldırı, `14` saldırı sınıfı, `47` akış özniteliği); tekilleştirme `413,164` ikili etiket çakışan satırı ve `5,202,867` ek tekrarı çıkararak `14,499,498` akış (`%5.6` saldırı) bırakır.

---

## Lisans

- **Kod** (`scripts/`, `evidence/*.py`, `patches/`, `tests/`, `env.sh`): **Apache-2.0** (bkz. [`LICENSE`](LICENSE)).
- **Türetilmiş kanıt kayıtları ve belgeler** (`evidence/*.csv`, `PREREG.md`, `candidates.csv`, `figures/`, `README*.md`, `reproduce.md`): **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>).
- **Şema örnekleri** (`sample_data/*.csv`): **The University of Queensland** ticari olmayan veri seti koşullarını korur (`doi:10.48610/6e0eda1`, `doi:10.48610/ece9b83`).
- **Üst akış hedefleri:** GraphIDS (`lorenzo9uerra/GraphIDS @ bf4efdd`) Apache-2.0 lisanslıdır ve temiz bir yama farkı (`patches/graphids_optin.patch`) aracılığıyla kullanılır. Üst akış **NEGSC** (`renj-xu/NEGSC @ 11791e7`) herhangi bir yazılım lisansı taşımadığı için bu depoda **dağıtılmamaktadır**; yalnızca doğrulamalı yerel dönüştürücümüz (`scripts/negsc_convert.py`) sağlanır.

---

## Atıf

Makale şu anda hazırlık aşamasındadır. Yayın sonrası DOI, dergi cilt ve sayfa bilgileri buraya eklenecektir; yazılım ve kanıt kayıtları için [`CITATION.cff`](CITATION.cff) dosyasına bakınız.
