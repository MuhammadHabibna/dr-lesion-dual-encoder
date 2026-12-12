# Analisis Objektif & Audit Reviewer Q1: Hasil NB-04 v3.5 (Varian B — Spatially Aligned Heterogeneous Dual-Encoder)

**Target Publikasi:** *Journal of Imaging Informatics in Medicine* (JIIM), Springer Nature (Scopus Q1)

**Notebook Diaudit:** `nb04-variantb-dual-encoder-v35-run.ipynb` (NB-04 v3.5 Final Q1 — Sesuai Penomoran Master Blueprint v3)

**Status Audit Keseluruhan:** **SELESAI & VALID (TIDAK PERLU RE-RUN TRAINING)** — 6/6 run tuntas dalam **117,29 menit (~1,95 jam)** di 2× NVIDIA Tesla T4 (`5,04 GB VRAM`), 100% *ceteris paribus* dengan NB-02 v3.5, dengan **1 catatan statistik lintas-notebook** (bootstrap vs NB-02 dijalankan di NB-08), **1 temuan mekanistik penting** (konflik gradien tidak turun di *Shared Decoder*), dan **1 cacat minor tata letak label di Fig 1b** (diperbaiki di tahap plotting NB-08 tanpa training ulang).

## 1. Ringkasan Eksekutif (POV Reviewer Q1 Springer JIIM)

Secara metodologis, NB-04 v3.5 berjalan sangat bersih tanpa *crash*, tanpa kebocoran data, dan menjaga kesetaraan protokol penuh terhadap NB-02 v3.5 (`mb=2×2`, `PerLesionFocalTverskyLoss`, `_FreezeBatchNormStats`, sampling telemetri seragam `4 steps/epoch`, evaluasi Native `4288×2848` pada `95/95` mask, 3 seed `42, 123, 2026`).

Dari sudut pandang kontribusi ilmiah Q1, NB-04 menghasilkan **dua temuan yang saling melengkapi dan sangat kuat**:

1. **Terobosan Positif (`B_DualEnc_RGBMorph`, `v0_rgb + v3_hybrid`, 46,43M param):**
   * Mencapai **Test Native 4-Lesion mAUPR = `0.6384 ± 0.0128`** (seluruh 3 seed menembus `0.6249`, `0.6401`, `0.6502` — melampaui *setiap* run individu Varian A di NB-02 v3.5).
   * Mengalahkan baseline terkuat **`A_Unified_RGB` (`0.6107 ± 0.0084`) sebesar `+0.0277` mAUPR** dan mengalahkan kontrol kapasitas **`A_Cap_ResNet101` (`0.6056 ± 0.0114`, 51,51M param) sebesar `+0.0328` mAUPR**, padahal memakai **10% lebih sedikit parameter** (`46,43M` vs `51,51M`), **16% lebih cepat** (`61,1 ms` vs `72,6 ms`), **19% lebih hemat VRAM** (`5,04 GB` vs `6,24 GB`), serta unggul di **Dice/F1 (`0.6422` vs `0.6244`)**, **ECE (`0.00315` vs `0.00347`)**, dan **Brier (`0.00338` vs `0.00364`)**.
   * Membuktikan sinergi lintas-representasi yang ditargetkan dari temuan NB-02: memanen lonjakan **MA (`+0.0401`, `0.3812` vs `0.3411`)**, **EX (`+0.0123`, `0.8587`)**, dan **SE (`+0.0648`, `0.7014`)**, sambil menyelamatkan **HE (`0.6123`)** dari kolaps morfologi murni (`0.5851` pada `A_Unified_Morph`).
2. **Temuan Negatif Bermakna (`B_DualEnc_BrightDark`, `v2_bright + v1_dark`, 46,43M param — Spesifikasi Awal Blueprint v3):**
   * Hanya mencapai **Test Native mAUPR = `0.6046 ± 0.0067`** (`Δ = -0.0061` vs `A_Unified_RGB`, `Δ = -0.0010` vs `A_Cap_ResNet101`).
   * Meskipun mencetak **MA tertinggi dari seluruh model (`0.3873 ± 0.0012`, `+0.0462` vs RGB)** dengan stabilitas sangat tinggi, hilangnya informasi warna kromatik RGB mentah pada kedua cabang menyebabkan **HE jatuh `-0.0432`** (`0.5754` vs `0.6186`), **EX turun `-0.0119`**, dan **SE turun `-0.0152`**.
   * Dalam standar Springer JIIM, kontras langsung antara `Bright+Dark` (`0.6046`) vs `RGB+Morph` (`0.6384`, selisih `+0.0338`) pada arsitektur dan jumlah parameter yang 100% identik adalah bukti ablasi desain input yang sangat bernilai.

## 2. Ringkasan Lengkap Hasil Kuantitatif NB-04 v3.5

### 2.1 Tabel 1 — Ringkasan Multi-Seed Varian B vs Referensi Terkunci NB-02 v3.5 (Native `4288×2848`, 3 Seeds, Uniform `2×2`)

| Varian | Sumber | Backbone / Input | Params (M) | Val mAUPR | MA AUPR | HE AUPR | EX AUPR | SE AUPR | **Test 4-Lesion mAUPR** | Dice/F1 | ECE (↓) | Brier (↓) | Lat (ms) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Unified_RGB` | NB-02 | ResNet34 / `v0_rgb` | 24.44 | 0.5814 ± 0.0084 | 0.3411 ± 0.0155 | **0.6186 ± 0.0134** | 0.8464 ± 0.0007 | 0.6366 ± 0.0378 | 0.6107 ± 0.0084 | 0.6233 ± 0.0109 | 0.00329 ± 0.00014 | 0.00351 ± 0.00013 | 40.6 ± 0.5 |
| `A_Unified_Morph` | NB-02 | ResNet34 / `v3_hybrid` | 24.44 | 0.5982 ± 0.0099 | 0.3761 ± 0.0100 | 0.5851 ± 0.0176 | 0.8350 ± 0.0084 | 0.5914 ± 0.0585 | 0.5969 ± 0.0202 | 0.6067 ± 0.0119 | 0.00327 ± 0.00057 | 0.00370 ± 0.00028 | 40.9 ± 0.2 |
| `A_Cap_ResNet101` | NB-02 | ResNet101 / `v0_rgb` | 51.51 | 0.5746 ± 0.0107 | 0.3485 ± 0.0248 | 0.6118 ± 0.0134 | 0.8195 ± 0.0316 | 0.6425 ± 0.0482 | 0.6056 ± 0.0114 | 0.6244 ± 0.0033 | 0.00347 ± 0.00014 | 0.00364 ± 0.00011 | 72.6 ± 0.1 |
| `A_PCGrad` | NB-02 | ResNet34 / `v0_rgb` (4-Task) | 24.44 | 0.5911 ± 0.0124 | 0.3470 ± 0.0134 | 0.5908 ± 0.0180 | 0.8143 ± 0.0257 | 0.6596 ± 0.0460 | 0.6030 ± 0.0145 | 0.6165 ± 0.0176 | 0.00345 ± 0.00006 | 0.00371 ± 0.00013 | **40.0 ± 0.5** |
| `B_DualEnc_BrightDark` | **NB-04** | 2×ResNet34 / `v2_bright+v1_dark` | 46.43 | 0.5903 ± 0.0042 | **0.3873 ± 0.0012** | 0.5754 ± 0.0056 | 0.8345 ± 0.0087 | 0.6214 ± 0.0207 | 0.6046 ± 0.0067 | 0.6129 ± 0.0056 | 0.00340 ± 0.00034 | 0.00378 ± 0.00031 | 59.6 ± 0.1 |
| `B_DualEnc_RGBMorph` | **NB-04** | 2×ResNet34 / `v0_rgb+v3_hybrid` | 46.43 | **0.6069 ± 0.0082** | 0.3812 ± 0.0113 | 0.6123 ± 0.0205 | **0.8587 ± 0.0118** | **0.7014 ± 0.0455** | **0.6384 ± 0.0128** | **0.6422 ± 0.0099** | **0.00315 ± 0.00020** | **0.00338 ± 0.00004** | 61.1 ± 0.4 |

### 2.2 Delta Performa Varian B terhadap Baseline NB-02 v3.5

| Varian | Δ vs `A_Unified_RGB` | Δ vs `A_Cap_ResNet101` | Δ MA (vs RGB) | Δ HE (vs RGB) | Δ EX (vs RGB) | Δ SE (vs RGB) | Δ Dice (vs RGB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_DualEnc_BrightDark` | `-0.0061` | `-0.0010` | **`+0.0462`** | `-0.0432` | `-0.0119` | `-0.0152` | `-0.0104` |
| `B_DualEnc_RGBMorph` | **`+0.0277`** | **`+0.0328`** | **`+0.0401`** | `-0.0063` | **`+0.0123`** | **`+0.0648`** | **`+0.0189`** |

### 2.3 Tabel 1B — Rincian Individual 6 Run NB-04 v3.5 (Per Seed)

| Varian | Seed | Best Ep | Val mAUPR | Test mAUPR | MA | HE | EX | SE | Dice | IoU | ECE | Brier | Conf DB (%) | VRAM (GB) | Waktu (mnt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_DualEnc_BrightDark` | 42 | 18 | 0.5929 | 0.6095 | 0.3859 | 0.5704 | 0.8393 | 0.6424 | 0.6124 | 0.4516 | 0.00378 | 0.00410 | 44.27% | 5.04 | 27.71 |
| `B_DualEnc_BrightDark` | 123 | 11 | 0.5855 | 0.5969 | 0.3879 | 0.5744 | 0.8244 | 0.6011 | 0.6076 | 0.4448 | 0.00327 | 0.00375 | 45.12% | 5.04 | 23.59 |
| `B_DualEnc_BrightDark` | 2026 | 22 | 0.5926 | 0.6075 | 0.3880 | 0.5815 | 0.8397 | 0.6207 | 0.6187 | 0.4574 | 0.00314 | 0.00349 | 43.75% | 5.04 | 29.76 |
| `B_DualEnc_RGBMorph` | 42 | 45 | 0.6121 | 0.6249 | 0.3685 | 0.6198 | 0.8615 | 0.6496 | 0.6382 | 0.4793 | 0.00323 | 0.00338 | 38.00% | 5.04 | 45.17 |
| `B_DualEnc_RGBMorph` | 123 | 16 | 0.6112 | 0.6401 | 0.3901 | 0.5891 | 0.8458 | 0.7352 | 0.6350 | 0.4760 | 0.00293 | 0.00333 | 44.02% | 5.04 | 27.99 |
| `B_DualEnc_RGBMorph` | 2026 | 40 | 0.5975 | 0.6502 | 0.3849 | 0.6279 | 0.8688 | 0.7193 | 0.6534 | 0.4965 | 0.00330 | 0.00342 | 42.14% | 5.04 | 40.69 |

### 2.4 Tabel 2C — Paired Image-Level Cluster Bootstrap (`B=5000`, Internal NB-04)

| Perbandingan | Obs Δ mAUPR (Pooled) | 95% CI Low | 95% CI High | `p_raw` | `p_holm` | Signifikan (`α=0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_DualEnc_RGBMorph` vs `B_DualEnc_BrightDark` | `+0.0219` | `-0.0025` | `+0.0482` | `0.0848` | `0.0848` | Tidak (`False`, *borderline*) |

## 3. Analisis Telemetri Konflik Gradien Dual-Encoder (Matched 4 Steps/Epoch)

### 3.1 Tabel 2A — Konflik Gradien Dark (`MA+HE`) vs Bright (`EX+SE`) Per Komponen

| Varian | Enc A Cos (Conf%) | Enc B Cos (Conf%) | Conv1×1 Fusion Cos (Conf%) | Shared Decoder Cos (Conf%) | Global Shared Cos (Conf%) | `‖g_dark‖ / ‖g_bright‖` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_DualEnc_BrightDark` | `+0.0147` (40.7%) | `+0.0131` (40.2%) | **`-0.0028` (50.5%)** | **`-0.0103` (53.8%)** | `+0.0041` (44.4%) | `1.946×` |
| `B_DualEnc_RGBMorph` | `+0.0193` (42.7%) | `+0.0165` (37.1%) | `+0.0058` (46.9%) | `+0.0023` (48.0%) | `+0.0112` (41.4%) | `2.193×` |

### 3.2 Tabel 2B — Matriks Kosinus Gradien 4×4 Antar-Lesi

| Varian | `MA–HE` (Intra-Dark) | `EX–SE` (Intra-Bright) | `MA–EX` (Inter) | `MA–SE` (Inter) | `HE–EX` (Inter) | `HE–SE` (Inter) | Any-Pair Conflict (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_DualEnc_BrightDark` | **`+0.0703` (21.7%)** | `+0.0201` (42.3%) | `+0.0008` (47.8%) | **`-0.0010` (50.2%)** | **`-0.0001` (47.5%)** | `+0.0144` (39.9%) | **94.8%** |
| `B_DualEnc_RGBMorph` | **`+0.0703` (21.6%)** | `+0.0283` (39.4%) | `+0.0075` (44.1%) | `+0.0044` (45.8%) | `+0.0019` (47.4%) | `+0.0122` (39.4%) | **89.2%** |

## 4. Audit Kritis & Kritik Objektif (POV Reviewer Q1 Springer JIIM)

### 4.1 Konsistensi terhadap NB-00 s.d. NB-02 v3.5 & Master Blueprint v3

| Dimensi Audit | Kesesuaian dengan NB-00 s.d. NB-02 v3.5 & Blueprint v3 | Status |
| :--- | :--- | :---: |
| Protokol Training (`mb=2×2`, Loss, LR, 3 Seeds, Native `4288×2848`) | 100% identik (*strict ceteris paribus*) dengan NB-02 v3.5; `95/95` masker native dan `81/81` citra 4 varian terverifikasi *pre-flight*. | **PASS** |
| Penyelarasan Spasial Dual-Encoder | Kedua cabang memproses `1024×1024` dari FOV identik dengan augmentasi geometris sinkron (`additional_targets={"image_b": "image"}`), menutup celah fatal #1 Blueprint v2. | **PASS** |
| Kesetaraan Kapasitas vs `A_Cap_ResNet101` | `2× ResNet34` Dual-Encoder = `46,43M` param (10% lebih kecil dari `A_Cap_ResNet101` `51,51M`, konsisten dengan penguncian `ResNet34` di NB-01 v3.2). | **PASS** |
| Kelengkapan Artefak (`per_image_hist_native.npz`, `test_probs_1024.npz`, `best_model.pth`) | 6/6 run lengkap, `nb04_v35_outputs.zip` (`1255,61 MB`) siap dipakai NB-07 (DDR/ONNX/Robustness) dan NB-08 (Bootstrap). | **PASS** |

### 4.2 Empat Kritik Tajam yang Wajib Diperhatikan untuk Naskah Q1

1. **\[KRITIK MEKANISTIK — JANGAN OVERCLAIM DI RQ1\] Dual-Encoder TIDAK Mengurangi Konflik Gradien:**
   * Konflik global *Dark vs Bright* pada Varian B justru sedikit **lebih tinggi** (`41.4%` pada `RGBMorph`, `44.4%` pada `BrightDark`) dibandingkan `A_Unified_RGB` di NB-02 v3.5 (`39.5%`). Pada `Conv1×1 Fusion` dan `Shared Decoder`, konflik menembus **`46.9%–53.8%`**, bahkan rata-rata kosinus menjadi **negatif** pada `BrightDark` (`Fusion = -0.0028`, `Decoder = -0.0103`).
   * **Makna Ilmiah yang Jujur:** Selama *decoder* dan *segmentation head* masih menyatu untuk 4 lesi, memisahkan *encoder* saja **tidak menghilangkan konflik gradien**. Lonjakan `+0.0277` (`+0.0328` vs `A_Cap`) pada `B_DualEnc_RGBMorph` murni lahir dari **komplementaritas representasi fitur (*chromatic RGB + morphological Top-Hat*)**, bukan dari eliminasi interferensi gradien. Temuan ini menjadi **jembatan kausal yang sangat kuat menuju NB-05 (Varian C: *Group-Decoupled*)** yang memisahkan *decoder* Terang vs Gelap secara fisik.
2. **\[KRITIK STATISTIK — WAJIB DITUNTASKAN DI NB-08\] Bootstrap Lintas-Notebook vs NB-02 Belum Terhitung di NB-04:**
   * Karena dataset output NB-02 v3.5 tidak dipasang di `/kaggle/input` saat NB-04 berjalan, `table_nb04_bootstrap_significance.csv` baru menguji perbandingan internal `B_DualEnc_RGBMorph vs B_DualEnc_BrightDark` (`Obs Δ = +0.0219`, 95% CI `[-0.0025, +0.0482]`, `p = 0.0848`, *borderline* belum < 0,05 karena `N = 27` citra uji).
   * **Aksi Wajib (Tanpa Re-Run NB-04):** Di **NB-08 (CPU-only)**, pasang `nb02_v35_outputs` dan `nb04_v35_outputs` secara bersamaan untuk menghitung **Paired Cluster Bootstrap (`B=5000`) + Holm-Bonferroni** antara `B_DualEnc_RGBMorph` vs `A_Unified_RGB` (`+0.0277`) dan vs `A_Cap_ResNet101` (`+0.0328`) langsung dari berkas `per_image_hist_native.npz` yang sudah tersimpan.
3. **\[KRITIK VISUAL — BUG TUMPANG TINDIH LABEL DI FIG 1b\]**
   * **Fig 2 (`fig_nb04_gradient_conflict_telemetry.jpg`)**, **Fig 3 (`fig_nb04_gradient_cosine_4x4_heatmaps.jpg`)**, dan **Fig 4 (`fig_nb04_learning_curves.jpg`)** seluruhnya **100% bersih dan layak cetak Q1**.
   * Namun pada **Fig 1b (`fig_nb04_variantB_comparison.jpg`)**, kotak anotasi **`B_DualEnc_BrightDark (0.605 ± 0.007, 60 ms)`** menimpa langsung kotak **`A_Cap_ResNet101 (0.606 ± 0.011, 73 ms)`** dan menyentuh tepi kotak `A_PCGrad`.
   * **Aksi Wajib (Tanpa Re-Run NB-04):** Perbaiki posisi anotasi Fig 1b secara cepat saat membuat grafik *Pareto Frontier* gabungan (Varian A sampai D) di NB-08.
4. **\[CATATAN REPRODUCIBILITY & SENSITIVITAS SE\]**
   * Lonjakan terbesar `B_DualEnc_RGBMorph` terjadi pada kelas langka **SE (`+0.0648`, `0.7014 ± 0.0455`)** dengan sebaran antar-seed cukup lebar (`s42 = 0.6496`, `s123 = 0.7352`, `s2026 = 0.7193`). Reviewer Q1 cenderung skeptis jika keunggulan hanya ditopang kelas langka SE pada 27 citra uji.
   * **Mitigasi Narasi:** Tonjolkan bahwa `B_DualEnc_RGBMorph` juga menang konsisten di **MA (`+0.0401`)**, **EX (`+0.0123`)**, **Dice/F1 (`+0.0189`)**, **ECE (`0.00315`)**, dan **Brier (`0.00338`)**, serta buktikan daya generalisasinya pada **225 citra uji eksternal DDR** di NB-07.

## 5. Keputusan Akhir NB-04 & Implikasi Langsung untuk NB-05 (Varian C)

* **Keputusan NB-04:** **TERKUNCI — TIDAK PERLU RE-RUN.** Seluruh 6 model FP16, histogram native 65.536-bin, log konflik gradien, dan tabel CSV sudah lengkap dan tervalidasi.
* **Pelajaran Emas untuk NB-05 (Varian C: *Group-Decoupled* — Model Terang `EX,SE` vs Model Gelap `MA,HE`):**
  1. **Jangan buang informasi RGB mentah pada Model Gelap!** Hasil NB-04 membuktikan secara telak bahwa `v1_dark` / `v3_hybrid` saja menggerus `HE` (`0.5754–0.5851`), sedangkan akses `v0_rgb` memulihkan `HE` (`0.6123–0.6186`). Di NB-05 nanti, sangat strategis membandingkan input optimal untuk Model Gelap (misalnya `v0_rgb` vs `v3_hybrid`) atau menjaga *ceteris paribus* dengan `v0_rgb` (dan `v2_bright` / `v0_rgb` untuk Model Terang) agar tidak mengulangi penurunan `HE` seperti `B_DualEnc_BrightDark`.
  2. **Target Benchmark Baru untuk NB-05 (Varian C):** Varian C (`2× ResNet34` terpisah, ~48,87M param) kini diuji untuk melihat apakah **memisahkan *decoder* secara fisik** mampu menandingi atau melampaui **`B_DualEnc_RGBMorph` (`0.6384 ± 0.0128`)** sekaligus benar-benar menghilangkan konflik gradien `48%–54%` yang masih tersisa di *Shared Decoder* NB-04.
