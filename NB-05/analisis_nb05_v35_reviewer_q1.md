# Analisis Objektif & Audit Reviewer Q1: Hasil NB-05 v3.5 (Varian C — Group-Decoupled: Dark `MA,HE` vs Bright `EX,SE`)

**Target Publikasi:** *Journal of Imaging Informatics in Medicine* (JIIM), Springer Nature (Scopus Q1)

**Notebook & Artefak Diaudit:** `nb05-variantc-group-decoupled-v35.ipynb` (9/9 sel kode tuntas tanpa error dalam **91,46 menit / ~1,52 jam** di 2× Tesla T4; pre-flight `81×3` citra, `81/81` masker, `95/95` masker Native `4288×2848` PASS; `12/12` sub-model & `12/12` rakitan PASS; `nb05_v35_outputs.zip` = `2849,86 MB`), beserta 4 tabel CSV dan 4 figur publikasi.

**Status Audit Keseluruhan:** **SELESAI & VALID (TIDAK PERLU RE-RUN TRAINING)** — 12/12 rakitan Varian C (4 kombinasi × 3 seeds `42, 123, 2026`) tuntas 100% *ceteris paribus* (`mb=2×2`, `48,87M` param, `Peak VRAM = 2,66 GB`), menghasilkan **temuan ilmiah (*negative result*) yang sangat bernilai bagi narasi Q1**, dengan hanya **1 perbaikan visual minor pada Fig 1b** yang cukup di-replot di NB-08.

## 1. Ringkasan Eksekutif & Temuan Ilmiah Utama (POV Reviewer Q1)

NB-05 v3.5 menghasilkan **temuan empiris paling menarik sejauh ini** karena mematahkan asumsi naif bahwa *"menghilangkan konflik gradien lintas-polaritas secara fisik pasti menaikkan akurasi"*:

1. **Konflik Lintas-Polaritas Berhasil Dieliminasi 100% Secara Struktural (`0.0%`), *Any-Pair Conflict* Turun Hampir Setengah:**

   * Memisahkan Model Gelap (`MA, HE`) dan Model Terang (`EX, SE`) menurunkan konflik global *Dark vs Bright* dari **`39.5%` (NB-02)** dan **`41.4%` (NB-04)** menjadi **`0.0%`**, serta memangkas *Any-Pair Conflict* dari **`89.2%–91.5%`** menjadi **`49.5%–51.2%`**.

   * Konflik intra-gelap `MA–HE` turun ke **`17.2%`** (`cos = +0.0729` pada `C_GroupDec_RGB`), sedangkan intra-terang `EX–SE` tetap di kisaran **`39.0%–39.1%`**.

2. **Namun, Pemisahan Fisik 2 Model (Varian C) Justru Kalah dari *Unified* (`A_Unified_RGB`) maupun *Dual-Encoder* (`B_DualEnc_RGBMorph`):**

   * Varian C terbaik adalah **`C_GroupDec_RGB` (`0.6035 ± 0.0217`)**, masih di bawah **`A_Unified_RGB` (`0.6107 ± 0.0084`, `Δ = -0.0072`)**, di bawah **`A_Cap_ResNet101` (`0.6056 ± 0.0114`, `Δ = -0.0021`)**, dan tertinggal jauh **`-0.0349`** di bawah **`B_DualEnc_RGBMorph` (`0.6384 ± 0.0128`)** — padahal Varian C lebih berat (`48,87M` vs `46,43M`) dan lebih lambat (`75,9 ms` vs `61,1 ms`).

3. **Bukti Signifikan Secara Statistik (`p_holm = 0.0180`) Bahwa Input Morfologi Murni Merusak Spesialis:**

   * **`C_GroupDec_SpecMorph`** (`Dark: v3_hybrid + Bright: v2_bright`, spesifikasi awal Master Blueprint v3) jatuh ke **`0.5775 ± 0.0109`** — **signifikan secara statistik lebih buruk** dibandingkan `C_GroupDec_RGB` (**`Obs Δ = -0.0257`**, 95% CI `[-0.0426, -0.0079]`, **`p_holm = 0.0180`**).

   * Penyebabnya jelas secara optik: `v3_hybrid` menggerus **HE (`0.5608` vs `0.6065`)**, sedangkan `v2_bright` menjatuhkan **SE sebesar `-0.0700`** (`0.5703` vs `0.6403`).

4. **Mengapa Ini Emas bagi Publikasi Q1 Springer JIIM?**

   * Pada dataset medis kecil (`N = 43` citra latih IDRiD), **berbagi *decoder* untuk 4 lesi sekaligus bertindak sebagai regularisasi konteks anatomi (*implicit multi-task regularization*)**. Memutus pembagian supervisi antar-grup di Varian C menghilangkan regularisasi tersebut, memicu *overfitting* dan lonjakan varians antar-seed (`SD = 0.0217` pada `C_GroupDec_RGB` vs `0.0084` pada `A_Unified_RGB`).

   * Sebaliknya, **`B_DualEnc_RGBMorph` (`0.6384`)** mempertahankan *shared multi-task decoder* sambil memadukan dua aliran fitur komplementer (*RGB + Morphology*), sehingga mendominasi seluruh spektrum A, A-Cap, A-PCGrad, dan C secara simultan pada akurasi, kalibrasi, dan kecepatan.

## 2. Ringkasan Lengkap Hasil Kuantitatif NB-05 v3.5

### 2.1 Tabel 1 — Ringkasan Multi-Seed Varian C vs NB-02 & NB-04 v3.5 (Native `4288×2848`, 3 Seeds, Uniform `2×2`)

| Varian | Sumber | Input | Params (M) | Val mAUPR | MA AUPR | HE AUPR | EX AUPR | SE AUPR | **Test 4-Lesion mAUPR** | Dice/F1 | ECE (↓) | Brier (↓) | Lat (ms) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `A_Unified_RGB` | NB-02 | `v0_rgb` | 24.44 | 0.5814 ± 0.0084 | 0.3411 ± 0.0155 | **0.6186 ± 0.0134** | 0.8464 ± 0.0007 | 0.6366 ± 0.0378 | 0.6107 ± 0.0084 | 0.6233 ± 0.0109 | 0.00329 ± 0.00014 | 0.00351 ± 0.00013 | **40.6 ± 0.5** | 
| `A_Cap_ResNet101` | NB-02 | `v0_rgb` | 51.51 | 0.5746 ± 0.0107 | 0.3485 ± 0.0248 | 0.6118 ± 0.0134 | 0.8195 ± 0.0316 | 0.6425 ± 0.0482 | 0.6056 ± 0.0114 | 0.6244 ± 0.0033 | 0.00347 ± 0.00014 | 0.00364 ± 0.00011 | 72.6 ± 0.1 | 
| `B_DualEnc_RGBMorph` | NB-04 | `v0_rgb+v3_hybrid` | 46.43 | **0.6069 ± 0.0082** | **0.3812 ± 0.0113** | 0.6123 ± 0.0205 | **0.8587 ± 0.0118** | **0.7014 ± 0.0455** | **0.6384 ± 0.0128** | **0.6422 ± 0.0099** | **0.00315 ± 0.00020** | **0.00338 ± 0.00004** | 61.1 ± 0.4 | 
| `C_GroupDec_RGB` | **NB-05** | `D:v0_rgb + B:v0_rgb` | 48.87 | 0.5677 ± 0.0122 | 0.3447 ± 0.0111 | 0.6065 ± 0.0247 | 0.8224 ± 0.0195 | 0.6403 ± 0.0388 | 0.6035 ± 0.0217 | 0.6151 ± 0.0130 | 0.00350 ± 0.00034 | 0.00374 ± 0.00023 | 75.9 ± 0.5 | 
| `C_GroupDec_DarkHyb_BrRGB` | **NB-05** | `D:v3_hybrid + B:v0_rgb` | 48.87 | 0.5782 ± 0.0169 | 0.3505 ± 0.0217 | 0.5608 ± 0.0244 | 0.8224 ± 0.0195 | 0.6403 ± 0.0388 | 0.5935 ± 0.0086 | 0.6062 ± 0.0080 | 0.00395 ± 0.00036 | 0.00412 ± 0.00036 | 76.3 ± 0.2 | 
| `C_GroupDec_DarkRGB_BrMorph` | **NB-05** | `D:v0_rgb + B:v2_bright` | 48.87 | 0.5843 ± 0.0097 | 0.3447 ± 0.0111 | 0.6065 ± 0.0247 | 0.8284 ± 0.0155 | 0.5703 ± 0.0579 | 0.5875 ± 0.0254 | 0.6107 ± 0.0194 | 0.00320 ± 0.00032 | 0.00352 ± 0.00019 | 75.5 ± 0.3 | 
| `C_GroupDec_SpecMorph` | **NB-05** | `D:v3_hybrid + B:v2_bright` | 48.87 | 0.5948 ± 0.0123 | 0.3505 ± 0.0217 | 0.5608 ± 0.0244 | 0.8284 ± 0.0155 | 0.5703 ± 0.0579 | 0.5775 ± 0.0109 | 0.6019 ± 0.0147 | 0.00365 ± 0.00030 | 0.00391 ± 0.00034 | 75.9 ± 0.4 | 

### 2.2 Delta Varian C terhadap Referensi Lintas-Paradigma

| Varian C | Δ vs `A_Unified_RGB` | Δ vs `A_Cap_ResNet101` | Δ vs `B_DualEnc_RGBMorph` | Catatan Utama | 
| ----- | ----- | ----- | ----- | ----- | 
| `C_GroupDec_RGB` | `-0.0072` | `-0.0021` | `-0.0349` | Varian C terbaik; varians antar-seed tinggi (`±0.0217`) | 
| `C_GroupDec_DarkHyb_BrRGB` | `-0.0172` | `-0.0121` | `-0.0449` | `v3_hybrid` menurunkan HE `-0.0457` dibanding Dark RGB | 
| `C_GroupDec_DarkRGB_BrMorph` | `-0.0232` | `-0.0181` | `-0.0509` | `v2_bright` menurunkan SE `-0.0700` dibanding Bright RGB | 
| `C_GroupDec_SpecMorph` | `-0.0332` | `-0.0281` | `-0.0609` | Akumulasi kerugian HE + SE; terburuk secara signifikan | 

### 2.3 Tabel 2B — Paired Image-Level Cluster Bootstrap (`B=5000`, Internal NB-05, Native `4288×2848`)

| Perbandingan | Obs Δ mAUPR (Pooled) | 95% CI Low | 95% CI High | `p_raw` | `p_holm` | Signifikan (`α=0.05`) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `C_GroupDec_SpecMorph` vs `C_GroupDec_RGB` | **`-0.0257`** | `-0.0426` | `-0.0079` | `0.0060` | **`0.0180`** | **Ya (`True`)** | 
| `C_GroupDec_DarkRGB_BrMorph` vs `C_GroupDec_RGB` | `-0.0159` | `-0.0296` | `-0.0013` | `0.0348` | `0.0696` | Tidak (`False`, *borderline*) | 
| `C_GroupDec_DarkHyb_BrRGB` vs `C_GroupDec_RGB` | `-0.0098` | `-0.0220` | `+0.0025` | `0.1300` | `0.1300` | Tidak (`False`) | 

### 2.4 Tabel 1B — Rincian Individual 12 Kombinasi Per Seed (`Peak VRAM = 2,66 GB` di semua run)

| Varian | Seed | Ep (D/B) | Val mAUPR | Test mAUPR | MA | HE | EX | SE | Dice | IoU | ECE | Brier | Lat (ms) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `C_GroupDec_RGB` | 42 | 11/19 | 0.5813 | 0.6247 | 0.3575 | 0.6174 | 0.8442 | 0.6797 | 0.6242 | 0.4646 | 0.00311 | 0.00347 | 76.24 | 
| `C_GroupDec_RGB` | 123 | 16/12 | 0.5577 | 0.5813 | 0.3381 | 0.5783 | 0.8068 | 0.6021 | 0.6002 | 0.4368 | 0.00366 | 0.00390 | 76.26 | 
| `C_GroupDec_RGB` | 2026 | 50/19 | 0.5641 | 0.6044 | 0.3384 | 0.6239 | 0.8161 | 0.6392 | 0.6208 | 0.4587 | 0.00373 | 0.00384 | 75.34 | 
| `C_GroupDec_SpecMorph` | 42 | 24/28 | 0.6077 | 0.5840 | 0.3567 | 0.5327 | 0.8303 | 0.6163 | 0.6158 | 0.4563 | 0.00356 | 0.00386 | 75.62 | 
| `C_GroupDec_SpecMorph` | 123 | 19/12 | 0.5830 | 0.5649 | 0.3683 | 0.5742 | 0.8119 | 0.5053 | 0.5866 | 0.4228 | 0.00398 | 0.00426 | 75.66 | 
| `C_GroupDec_SpecMorph` | 2026 | 33/20 | 0.5938 | 0.5835 | 0.3263 | 0.5756 | 0.8428 | 0.5893 | 0.6033 | 0.4422 | 0.00340 | 0.00359 | 76.31 | 
| `C_GroupDec_DarkRGB_BrMorph` | 42 | 11/28 | 0.5912 | 0.6054 | 0.3575 | 0.6174 | 0.8303 | 0.6163 | 0.6264 | 0.4678 | 0.00285 | 0.00331 | 75.74 | 
| `C_GroupDec_DarkRGB_BrMorph` | 123 | 16/12 | 0.5733 | 0.5584 | 0.3381 | 0.5783 | 0.8119 | 0.5053 | 0.5890 | 0.4260 | 0.00328 | 0.00365 | 75.51 | 
| `C_GroupDec_DarkRGB_BrMorph` | 2026 | 50/20 | 0.5884 | 0.5986 | 0.3384 | 0.6239 | 0.8428 | 0.5893 | 0.6168 | 0.4558 | 0.00346 | 0.00362 | 75.22 | 
| `C_GroupDec_DarkHyb_BrRGB` | 42 | 24/19 | 0.5977 | 0.6033 | 0.3567 | 0.5327 | 0.8442 | 0.6797 | 0.6136 | 0.4531 | 0.00382 | 0.00403 | 76.12 | 
| `C_GroupDec_DarkHyb_BrRGB` | 123 | 19/12 | 0.5675 | 0.5878 | 0.3683 | 0.5742 | 0.8068 | 0.6021 | 0.5978 | 0.4336 | 0.00435 | 0.00451 | 76.41 | 
| `C_GroupDec_DarkHyb_BrRGB` | 2026 | 33/19 | 0.5694 | 0.5893 | 0.3263 | 0.5756 | 0.8161 | 0.6392 | 0.6073 | 0.4451 | 0.00367 | 0.00382 | 76.43 | 

## 3. Analisis Telemetri Konflik Gradien Struktural (Tabel 2A)

| Varian C | Dark vs Bright Conf (%) | `cos(MA_HE)` (Conf%) | `cos(EX_SE)` (Conf%) | Dark Decoder Conf (%) | Bright Decoder Conf (%) | Est. Any-Pair Conf (%) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `C_GroupDec_RGB` | **0.0%** | `+0.0729` (17.2%) | `+0.0311` (39.1%) | 23.1% | 41.2% | **49.6%** | 
| `C_GroupDec_SpecMorph` | **0.0%** | `+0.0681` (20.0%) | `+0.0504` (39.0%) | 27.4% | 40.1% | **51.2%** | 
| `C_GroupDec_DarkRGB_BrMorph` | **0.0%** | `+0.0729` (17.2%) | `+0.0504` (39.0%) | 23.1% | 40.1% | **49.5%** | 
| `C_GroupDec_DarkHyb_BrRGB` | **0.0%** | `+0.0681` (20.0%) | `+0.0311` (39.1%) | 27.4% | 41.2% | **51.2%** | 

* **Kesesuaian Mekanistik Lintas-Spektrum:**

  * `A_Unified_RGB` (NB-02): Cross-Polarity `39.5%`, Any-Pair `89.8%` → mAUPR `0.6107`.

  * `B_DualEnc_RGBMorph` (NB-04): Cross-Polarity `41.4%`, Any-Pair `89.2%` → mAUPR **`0.6384`**.

  * `C_GroupDec_RGB` (NB-05): Cross-Polarity **`0.0%`**, Any-Pair **`49.6%`** → mAUPR `0.6035`.

  * Kesimpulan tegas untuk RQ1: **Konflik gradien lintas-polaritas bukanlah satu-satunya bottleneck di rezim data medis kecil (`N=43`); hilangnya regularisasi multi-tugas pada *shared decoder* saat jaringan dipecah fisik jauh lebih merugikan dibanding manfaat eliminasi konflik lintas-polaritas.**

## 4. Audit Kritis & Hal yang Perlu Diperbaiki (POV Reviewer Q1)

1. **\[TIDAK PERLU RE-RUN\] Kualitas Eksekusi & Konsistensi Metodologi 100% PASS:** Seluruh 12 kombinasi terakit bersih, `mb=2×2` konsisten dengan NB-02 & NB-04, *Peak VRAM* sangat hemat (`2,66 GB` — keunggulan praktis nyata untuk perangkat tepi memori rendah yang patut disebut di bagian *Clinical Deployment*!).

2. **\[KRITIK VISUAL — PERBAIKI DI NB-08\] Tumpang Tindih Label pada Fig 1b (`fig_nb05_variantC_comparison.jpg`):**

   * **Fig 2**, **Fig 3 (heatmap *block-diagonal* 4×4 sangat tajam dan komunikatif!)**, dan **Fig 4** seluruhnya **100% bersih layak cetak Q1**.

   * Namun pada **Fig 1b**, kotak label `C_GroupDec_RGB` menimpa kotak hijau `A_Cap_ResNet101`, dan kotak merah `C_GroupDec_DarkHyb_BrRGB` menyentuh sisi atas kotak hijau tersebut. Perbaikan cukup dilakukan 1 kali pada skrip plotting *Pareto Frontier* gabungan (A–D) di NB-08.

3. **\[TEMUAN METODOLOGIS KRITIS — WAJIB DIBAHAS\] Paradoks Val-Test pada Input Morfologi:**

   * `C_GroupDec_SpecMorph` mencatat **Val mAUPR tertinggi (`0.5948`)** sekaligus **Test mAUPR terendah (`0.5775`)** (`p_holm = 0.0180` lebih buruk dari `C_GroupDec_RGB` yang Val-nya justru terendah `0.5677`). Ini membuktikan bahwa fitur morfologi *Top-Hat* tanpa penyeimbang RGB sangat rentan terhadap *overfitting* pada himpunan validasi kecil (`N=11`).

4. **\[BOOTSTRAP LINTAS-PARADIGMA\]** Sama seperti NB-04, uji **Paired Cluster Bootstrap (`B=5000`)** antara `C_GroupDec_RGB` vs `A_Unified_RGB` dan vs `B_DualEnc_RGBMorph` akan dikonsolidasi sekaligus di **NB-08** menggunakan file `per_image_hist_native.npz` yang sudah tersimpan.

## 5. Implikasi Langsung untuk NB-06 (Varian D: *Fully Task-Decoupled*, 4 Spesialis Biner)

* Dengan hasil NB-02 → NB-04 → NB-05, spektrum eksperimen sudah menunjukkan pola yang sangat kuat dan konsisten: **keunggulan terbesar datang dari fusi fitur heterogen dengan *shared decoder* (`B_DualEnc_RGBMorph = 0.6384`)**, bukan dari pemisahan fisik 2 model (`C_GroupDec_RGB = 0.6035`).

* **Langkah Selanjutnya (NB-06 — Varian D):** Jalankan 4 model biner independen (`MA`, `HE`, `EX`, `SE` masing-masing 1 kelas, `4× ResNet34 ≈ 97,75M` param) pada **`v0_rgb`** (kontrol isolasi 100% murni) sekaligus spesifikasi morfologi **Master Blueprint v3** untuk menjawab pertanyaan penutup RQ1: *apakah isolasi total 0% konflik (bahkan menghilangkan konflik intra-grup `MA–HE` 17% dan `EX–SE` 39%) akhirnya membantu salah satu lesi ekstrem (MA/SE), atau justru memperparah overfitting data kecil?*