# Ringkasan & Audit Final Bundel Publikasi — NB-08 v3.6 Final Locked (Springer JIIM Q1)

**Target Publikasi:** *Journal of Imaging Informatics in Medicine* (JIIM, Springer Nature — Scopus Q1, `sn-jnl.cls`, *December 2024 Template Package*, Vancouver numbered `[1]`, Double-Anonymous Peer Review)  
**Mode Eksekusi:** CPU-Only (`4 vCPU`, `0` jam kuota GPU, **0 error / 0 `NaN`** pada 8/8 sel kode)  
**Sumber Audit:** `nb08-final-statistics-figures-latex-v36.ipynb` dan `nb08_v36_publication_bundle.zip` (`5.55 MB`, 28 berkas: **7 figur 300 DPI `.png`**, **7 figur vektor `.pdf`**, **7 tabel CSV**, **6 tabel LaTeX `.tex`**, dan `nb08_v36_master_locked_results.json`).

---

## 1. Status Finalisasi & Penutupan Seluruh 4 Gap Audit

Seluruh artefak eksperimen lintas **NB-00 hingga NB-07c v3.8** telah terkonsolidasi penuh dalam satu garis keturunan (*single-lineage*) yang konsisten 100% antara data JSON, CSV, grafik vektor, dan tabel LaTeX:

| Gap Audit vs. Master Blueprint v3 | Sumber Data di NB-08 v3.6 | Status Akhir |
| :--- | :--- | :--- |
| **GAP #1 — Validasi Eksternal Zero-Shot DDR (RQ4, 225 citra)** | `locked_nb07b_v37` (21/21 run, 225/225 citra native) | **CLOSED** (`Fig7` + `table6_ddr_external_validation.tex`) |
| **GAP #2 — Sinkronisasi `C_GroupDec_RGB` (Option A)** | `live_kaggle` NB-05 aktif (`0.5933 ± 0.0215`) | **CLOSED** (100% sinkron di semua tabel & grafik) |
| **GAP #3 — Patch Paritas `D_FullDec_SpecMorph` (`ch2`, MAE < 1 px)** | `live_nb07c_v38` (`robustness_all_patched.json`) | **CLOSED** (Mean 4-Deg `0.3720`, Noise BG `0.3047`, Deg ECE `0.00936`) |
| **GAP #4 — Perbaikan Legenda `Fig2(b)` & Bundel Terpadu** | Regenerasi 7 PNG + 7 PDF + 6 `.tex` (`5.55 MB`) | **CLOSED** (`Fig2(b)` bersih total; 1 catatan minor `Fig1(b)`) |

---

## 2. Tabel Induk Terpadu Spektrum A → D (IDRiD Native `4288×2848` + Robustnes Patch + DDR Zero-Shot + ONNX)

Seluruh angka di bawah ini telah diverifikasi langsung dari `nb08_v36_master_locked_results.json` (`live_kaggle` + `live_nb07c_v38` + `locked_nb07b_v37`):

| Paradigma | Params (M) | GFLOPs | IDRiD Clean mAUPR | IDRiD Mean 4-Deg | Noise $\sigma=25$ (Adap. BG) | Zero-Shot DDR mAUPR ($N=225$) | Clean / Deg ECE ($\times 10^{-3}$) | GPU T4 (ms) | CPU ONNX (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B_DualEnc_RGBMorph`** | **`46.43`** | **`412.6`** | **`0.6384 ± 0.0128`** | **`0.4095`** | `0.2557` | **`0.2115 ± 0.0156`** | **`3.15`** / `16.65` | `52.6` | `1.81` |
| `A_Unified_RGB` | `24.44` | `251.0` | `0.6107 ± 0.0084` | `0.4093` | `0.2151` | `0.2013 ± 0.0076` | `3.29` / **`8.35`** | **`34.7`** | `1.12` |
| `D_FullDec_SpecMorph` | `97.75` | `1000.2` | `0.6066 ± 0.0068` | `0.3720` | **`0.3047`** | `0.1847 ± 0.0118` | `3.39` / `9.36` | `139.7` | `4.48` |
| `A_Cap_ResNet101` | `51.51` | `496.3` | `0.6056 ± 0.0114` | `0.3879` | `0.1588` | `0.1768 ± 0.0157` | `3.47` / `11.29` | `61.9` | `2.25` |
| `A_PCGrad` | `24.44` | `251.0` | `0.6029 ± 0.0145` | `0.4017` | `0.1812` | `0.1938 ± 0.0280` | `3.45` / `10.07` | `35.4` | **`1.11`** |
| `D_FullDec_RGB` | `97.75` | `1000.2` | `0.5983 ± 0.0117` | `0.3448` | `0.1195` | `0.1823 ± 0.0169` | `3.56` / `20.79` | `139.2` | `4.53` |
| `C_GroupDec_RGB` | `48.87` | `500.7` | `0.5933 ± 0.0215` | `0.3727` | `0.1799` | `0.1786 ± 0.0388` | `3.34` / `10.66` | `70.2` | `2.21` |

---

## 3. Uji Signifikansi Ganda: *Paired Image-Level Cluster Bootstrap* ($B = 5{,}000$, Holm–Bonferroni)

### 3A. Domain Internal — IDRiD Native `4288×2848` ($N = 27$ citra, `table2_paired_bootstrap_significance.tex`)

| Perbandingan (Model A vs. Model B) | $\Delta$ mAUPR | 95% CI | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Keputusan |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B_DualEnc_RGBMorph` vs. `A_Unified_RGB`** | **`+0.0235`** | `[+0.0074, +0.0511]` | `0.0004` | **`0.0028`** | **`**` ($p < 0.01$)** |
| **`B_DualEnc_RGBMorph` vs. `A_PCGrad`** | **`+0.0328`** | `[+0.0141, +0.0555]` | `< 0.0001` | **`< 0.0001`** | **`**` ($p < 0.01$)** |
| **`B_DualEnc_RGBMorph` vs. `C_GroupDec_RGB`** | **`+0.0366`** | `[+0.0142, +0.0888]` | `< 0.0001` | **`< 0.0001`** | **`**` ($p < 0.01$)** |
| `B_DualEnc_RGBMorph` vs. `D_FullDec_RGB` | `+0.0325` | `[+0.0063, +0.0796]` | `0.0108` | `0.0648` | NS (borderline) |
| `B_DualEnc_RGBMorph` vs. `A_Cap_ResNet101` | `+0.0287` | `[+0.0064, +0.0681]` | `0.0136` | `0.0680` | NS (borderline) |
| `B_DualEnc_RGBMorph` vs. `D_FullDec_SpecMorph` | `+0.0300` | `[+0.0014, +0.0651]` | `0.0424` | `0.1696` | NS |
| `A_Unified_RGB` vs. `C_GroupDec_RGB` | `+0.0131` | `[-0.0093, +0.0581]` | `0.2188` | `0.6564` | NS |
| `A_Unified_RGB` vs. `D_FullDec_RGB` | `+0.0090` | `[-0.0152, +0.0517]` | `0.4384` | `0.8768` | NS |
| `C_GroupDec_RGB` vs. `D_FullDec_RGB` | `-0.0041` | `[-0.0221, +0.0094]` | `0.4476` | `0.8768` | NS |

### 3B. Domain Eksternal — Zero-Shot DDR Native ($N = 225$ citra multi-center, `table_nb08_ddr_bootstrap.csv`)

| Perbandingan (Model A vs. Model B) | $\Delta$ mAUPR | 95% CI | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Keputusan |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B_DualEnc_RGBMorph` vs. `C_GroupDec_RGB`** | **`+0.0390`** | `[+0.0258, +0.0517]` | `< 0.0001` | **`< 0.0001`** | **Signifikan** |
| **`B_DualEnc_RGBMorph` vs. `A_PCGrad`** | **`+0.0213`** | `[+0.0080, +0.0360]` | `0.0004` | **`0.0028`** | **Signifikan** |
| **`B_DualEnc_RGBMorph` vs. `D_FullDec_RGB`** | **`+0.0274`** | `[+0.0133, +0.0428]` | `0.0004` | **`0.0028`** | **Signifikan** |
| **`B_DualEnc_RGBMorph` vs. `A_Cap_ResNet101`** | **`+0.0298`** | `[+0.0116, +0.0458]` | `0.0008` | **`0.0040`** | **Signifikan** |
| **`A_Unified_RGB` vs. `C_GroupDec_RGB`** | **`+0.0268`** | `[+0.0148, +0.0358]` | `< 0.0001` | **`< 0.0001`** | **Signifikan** |
| `B_DualEnc_RGBMorph` vs. `A_Unified_RGB` | `+0.0123` | `[-0.0000, +0.0272]` | `0.0512` | `0.1536` | NS (borderline) |
| `B_DualEnc_RGBMorph` vs. `D_FullDec_SpecMorph` | `+0.0197` | `[-0.0008, +0.0400]` | `0.0624` | `0.1536` | NS |
| `A_Unified_RGB` vs. `D_FullDec_RGB` | `+0.0151` | `[+0.0023, +0.0281]` | `0.0184` | `0.0736` | NS |
| `C_GroupDec_RGB` vs. `D_FullDec_RGB` | `-0.0117` | `[-0.0220, +0.0006]` | `0.0636` | `0.1536` | NS |

**Kunci Narasi Ilmiah Lintas-Domain (IDRiD + DDR):**
* **`B_DualEnc_RGBMorph` adalah pemenang #1 di IDRiD (`0.6384`), #1 di Mean 4-Deg (`0.4095`), dan #1 di Zero-Shot DDR (`0.2115`)** — mengungguli seluruh 6 pembanding dengan 4/6 signifikan pasca-Holm di DDR dan 3/6 signifikan pasca-Holm di IDRiD (serta 6/6 memiliki 95% CI > 0 di IDRiD).
* **Bukti Kuat Penalti Dekopling Fisik Murni:** Di DDR ($N=225$), `A_Unified_RGB` secara sangat signifikan mengalahkan `C_GroupDec_RGB` (`+0.0268`, $p_{\text{Holm}} < 0.0001$), sementara `D_FullDec_RGB` mengalami *calibration collapse* terparah (DDR ECE `13.58 × 10^-3`, IDRiD Deg ECE `20.79 × 10^-3`).
* **Kontribusi Transparan Patch NB-07c (`D_FullDec_SpecMorph`):** Setelah paritas `ch2` dipulihkan, `D_FullDec_SpecMorph` meraih **peringkat #1 di bawah severe Gaussian noise dengan Immerkaer Adaptive BG (`0.3047`, lonjakan `+0.2788`)** dan **peringkat #2 kalibrasi terdegradasi (`Deg ECE 9.36 × 10^-3`)**, namun tetap kalah secara agregat dari `B_DualEnc_RGBMorph` karena sensitivitas pada blur (`0.4141`) dan JPEG Q=20 (`0.2961`) serta biaya komputasi 2,1× lebih mahal (`97.75M`, `4.48 s` CPU).

---

## 4. Audit Visual Seluruh 7 Figur Publikasi (`nb08_v36_publication_bundle.zip`)

Inspeksi visual langsung terhadap 7 berkas PNG 300 DPI hasil eksekusi Kaggle NB-08 v3.6:

* **`Fig1_Full_Spectrum_A_to_D_Pareto`:** Panel (a) sangat rapi. **1 catatan minor kecil di Panel (b):** sudut kanan kotak anotasi `C-GroupDec RGB (0.593 +/- 0.021, 70 ms)` menyentuh sedikit tepi kiri kotak `D-FullDec RGB (0.598 +/- 0.012, 139 ms)` (~2 mm). Sangat mudah digeser 1 baris di lokal VM (tanpa perlu running ulang Kaggle) sebelum dikompilasi ke PDF naskah.
* **`Fig2_Gradient_Conflict_Across_Decoupling_Spectrum`:** **SIAP CETAK.** Legenda Panel (b) di kanan atas sepenuhnya bebas tumpang tindih; angka `0.5933` dan `0.6384 (+0.0277 vs A-RGB)` terbaca sangat bersih.
* **`Fig3_Clinical_Robustness_and_Immerkaer_Recovery`:** **SIAP CETAK.** Heatmap Panel (a), bar retention Panel (b), pemisahan Immerkaer $\tau=5.0$ Panel (c), dan lonjakan pemulihan `D-FullDec SpecMorph` (`0.026 → 0.305`) pada Panel (d) semuanya akurat dan bebas tabrakan label.
* **`Fig4_Probability_Calibration_and_Reliability`:** **SIAP CETAK.** Pergeseran ECE pasca-patch (`D-FullDec SpecMorph` turun ke `9.36 × 10^-3`) dan kurva *Reliability Diagram* 4 paradigma tampil tajam.
* **`Fig5_Clinical_Deployment_Informatics_Profiler`:** **SIAP CETAK.** Profil latensi GPU T4 FP16 dan CPU ONNX Runtime 4 vCPU terbaca jelas.
* **`Fig6_Qualitative_IDRiD_Lesion_Segmentation_Grid`:** **SIAP CETAK.** Tiga kasus multi-lesi terpadat (`IDRiD_61`, `IDRiD_55`, `IDRiD_67`) tampil tajam dengan kontras warna 4 lesi yang jelas.
* **`Fig7_DDR_ZeroShot_External_Validation`:** **SIAP CETAK.** Bar horizontal Zero-Shot DDR ($N=225$) + *forest plot* Cluster Bootstrap ($B=5{,}000$, Holm–Bonferroni) sejajar sempurna tanpa teks terpotong.

---

## 5. Daftar Aset Siap Pakai & Langkah Berikutnya

Seluruh **28 berkas** dalam `nb08_v36_publication_bundle.zip` sudah *locked*:
* **7 Figur (`figures_pdf/` & `figures_png/`):** `Fig1` hingga `Fig7`.
* **6 Tabel LaTeX (`tables_latex/`):** `table1_spectrum_A_to_D_performance.tex`, `table2_paired_bootstrap_significance.tex`, `table3_gradient_conflict_telemetry.tex`, `table4_clinical_robustness_immerkaer.tex`, `table5_clinical_deployment_onnx.tex`, `table6_ddr_external_validation.tex`.
* **7 Tabel CSV + 1 Master JSON:** `nb08_v36_master_locked_results.json`.
* **Template Resmi Tersedia:** Paket Springer Nature Desember 2024 (`sn-jnl.cls`, `bst/sn-vancouver-num.bst`, `sn-article.tex`) sudah terverifikasi.

**Opsi sebelum masuk ke penulisan naskah:**
1. Rapikan 1 koordinat kotak `C-GroupDec RGB` di `Fig1(b)` secara lokal (5 detik, tanpa running Kaggle) sehingga 7/7 figur 100% tanpa cacat.
2. Setelah seluruh angka dan 7 figur di atas Anda konfirmasi *fixed*, kita bisa lanjut menyusun paket naskah lengkap Springer JIIM (`Blinded_Manuscript.tex`, `Title_Page.tex`, dan `references.bib`).
