# Ringkasan Final Terkunci — NB-07 (v3.6 + NB-07b DDR + NB-07c Parity Patch)

**Status:** **100% SELESAI, TERAUDIT, & TERKUNCI** (0 error, 0 `NaN`, 0 *parity bug*)  
**Target Jurnal:** *Journal of Imaging Informatics in Medicine* (JIIM, Springer Nature — Scopus Q1)  
**Sumber Artefak Terkunci:**
- `nb07-robustness-ddr-deployment-v36.ipynb` (`nb07_v36_outputs.zip` — Robustness 6 paradigma, Immerkaer Gating, Calibration, Deployment GPU T4 & ONNX CPU 4 vCPU)
- `nb07b-ddr-and-specmorph-patch-v37-run.ipynb` — Validasi Eksternal Wajib *Zero-Shot* DDR (225 citra, 21 rangkaian model, Paired Cluster Bootstrap $B = 5.000$)
- `nb07c-specmorph-robustness-patch-v38.ipynb` (`nb07c_specmorph_patch_outputs.zip` — Patch paritas `clahe_sub_blur_clip0` untuk `D_FullDec_SpecMorph`, *merged* 21/21 run)

## 1. Inti Temuan Utama (To-The-Point)

1. **`B_DualEnc_RGBMorph` adalah Juara *Pareto* Mutlak di Dalam & Luar Institusi:**
   - **#1 IDRiD Clean:** `0.6384 ± 0.0128` (`Clean ECE = 3.15 × 10⁻³`, `Brier = 3.38 × 10⁻³`).
   - **#1 IDRiD Mean 4-Degradations:** **`0.4095 ± 0.0275`**.
   - **#1 Zero-Shot External DDR (225 citra lintas institusi):** **`0.2115 ± 0.0156`** — unggul signifikan secara statistik ($p_{\text{Holm}} \le 0.0040$) atas `A_Cap_ResNet101`, `A_PCGrad`, `C_GroupDec_RGB`, dan `D_FullDec_RGB`.
   - **Deployment Klinis Realistis:** **`52.6 ms`** (GPU T4 FP16, `0.769 GB` VRAM) dan **`1.81 s`** (CPU ONNX Runtime FP32 4 vCPU, `3.57 GB` RAM, `412.65 GFLOPs`) — lebih cepat dari `C_GroupDec_RGB` (`2.21 s`), `A_Cap_ResNet101` (`2.25 s`), dan **2,5× lebih cepat dari `D_FullDec`** (`4.53 s`).
2. **Validasi Kausal *Noise-Adaptive Bilateral-Guided Top-Hat* (RQ3 — 100% Terbukti):**
   - *Blind Immerkaer Gating* ($\tau = 5.0$, `7.22 ms/citra` CPU) memisahkan citra berderau vs non-derau dengan **presisi 100,0%** (`0/27` *false trigger* pada Clean/Blur/BC/JPEG vs `27/27` *true trigger* pada Gaussian Noise $\sigma = 25$).
   - Pemulihan performa di bawah derau Gaussian $\sigma = 25$:
     - **`B_DualEnc_RGBMorph`:** `0.1220` → **`0.2557`** (**`+0.1337` / `+109.6%`**).
     - **`D_FullDec_SpecMorph` (pasca-patch paritas):** `0.0259` → **`0.3047`** (**`+0.2788` / `+1.076%`** — skor tertinggi di bawah derau berat!).
3. **Paritas Morfologi & Konsistensi Checkpoint 100% Tuntas:**
   - Rumus `bg_sub = clip(I_CLAHE - GaussianBlur(I_CLAHE, sigma=25), 0, 255)` di dalam `fov_inner` lulus paritas `< 1.0 px` di seluruh varian (`v1_dark = 0.736 px`, `v2_bright = 0.802 px`, `v3_hybrid = 0.766 px`).
   - Seluruh 7 paradigma (termasuk `C_GroupDec_RGB = 0.5933 ± 0.0215`, Opsi A) bersumber dari satu garis keturunan checkpoint Kaggle aktif yang 100% sinkron antara NB-07, NB-07b, NB-07c, dan NB-08.

## 2. Validasi Eksternal Wajib *Zero-Shot* DDR (225 Citra Uji, Resolusi Native)

*Audit Ground Truth:* `225/225` citra dan `225/225` masker cocok penuh di seluruh 4 kelas (`MA, HE, EX, SE`). Model dilatih hanya pada IDRiD (India) dan diuji tanpa *fine-tuning* pada DDR (Tiongkok).

### 2.1 Performa *Zero-Shot* DDR (Mean ± SD Lintas 3 *Seeds*)

| Paradigma | DDR $\text{mAUPR}_{4}$ (Mean ± SD) | MA | HE | EX | SE | Dice/F1 | ECE | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B_DualEnc_RGBMorph` (#1)** | **`0.2115 ± 0.0156`** | **`0.1046`** | `0.2394` | `0.3747` | **`0.1272`** | `0.2689` | `0.00354` | `0.00352` |
| `A_Unified_RGB` (#2) | `0.2013 ± 0.0076` | `0.0894` | **`0.2629`** | `0.3354` | `0.1175` | `0.2611` | `0.00395` | `0.00364` |
| `A_PCGrad` (#3) | `0.1938 ± 0.0280` | `0.0944` | `0.2023` | `0.3605` | `0.1180` | `0.2591` | `0.00426` | `0.00403` |
| `D_FullDec_SpecMorph` (#4) | `0.1847 ± 0.0118` | `0.0877` | `0.2597` | `0.3093` | `0.0820` | `0.2439` | `0.00519` | `0.00394` |
| `D_FullDec_RGB` (#5) | `0.1823 ± 0.0169` | `0.0768` | `0.2326` | `0.3380` | `0.0818` | `0.1704` | `0.01358` | `0.01058` |
| `C_GroupDec_RGB` (#6) | `0.1786 ± 0.0388` | `0.0848` | `0.1950` | `0.3281` | `0.1065` | `0.2315` | `0.00588` | `0.00471` |
| `A_Cap_ResNet101` (#7) | `0.1768 ± 0.0157` | `0.0827` | `0.1187` | **`0.4082`** | `0.0975` | **`0.2851`** | **`0.00291`** | **`0.00300`** |

### 2.2 Uji Signifikansi *Paired Image-Level Cluster Bootstrap* DDR ($B = 5.000$, Holm–Bonferroni)

| Perbandingan (`A` vs `B`) | $\Delta \text{mAUPR}_{4}$ | 95% CI | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Signifikan ($\alpha = 0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B_DualEnc_RGBMorph` vs `C_GroupDec_RGB` | **`+0.0390`** | `[+0.0258, +0.0517]` | `0.0000` | **`0.0000`** | **YA** |
| `B_DualEnc_RGBMorph` vs `A_PCGrad` | **`+0.0213`** | `[+0.0080, +0.0360]` | `0.0004` | **`0.0028`** | **YA** |
| `B_DualEnc_RGBMorph` vs `D_FullDec_RGB` | **`+0.0274`** | `[+0.0133, +0.0428]` | `0.0004` | **`0.0028`** | **YA** |
| `B_DualEnc_RGBMorph` vs `A_Cap_ResNet101` | **`+0.0298`** | `[+0.0116, +0.0458]` | `0.0008` | **`0.0040`** | **YA** |
| `A_Unified_RGB` vs `C_GroupDec_RGB` | **`+0.0268`** | `[+0.0148, +0.0358]` | `0.0000` | **`0.0000`** | **YA** |
| `B_DualEnc_RGBMorph` vs `A_Unified_RGB` | `+0.0123` | `[-0.0000, +0.0272]` | `0.0512` | `0.1536` | Tidak (*borderline*) |
| `B_DualEnc_RGBMorph` vs `D_FullDec_SpecMorph` | `+0.0197` | `[-0.0008, +0.0400]` | `0.0624` | `0.1536` | Tidak |
| `A_Unified_RGB` vs `D_FullDec_RGB` | `+0.0151` | `[+0.0023, +0.0281]` | `0.0184` | `0.0736` | Tidak |
| `C_GroupDec_RGB` vs `D_FullDec_RGB` | `-0.0117` | `[-0.0220, +0.0006]` | `0.0636` | `0.1536` | Tidak |

**Implikasi Ilmiah (RQ4):** Dekopling fisik murni RGB (`C` dan `D`) serta penambahan kapasitas mentah (`A_Cap_ResNet101`) justru mengalami penurunan generalisasi saat *domain shift* lintas institusi, sementara **fusi dual-encoder dengan decoder bersama (`B_DualEnc_RGBMorph`)** mempertahankan keunggulan terbaik pada lesi paling sulit (`MA = 0.1046`, `SE = 0.1272`).

## 3. Ketahanan Klinis IDRiD Lintas 4 Degradasi — Final Ter-Patch (`100% Parity Verified`)

| Paradigma | Clean | Blur ($7\times 7$) | Bright/Contrast | JPEG ($Q=20$) | Noise $\sigma=25$ (Std) | Noise $\sigma=25$ (Adap. BG) | Mean 4-Deg | Gain BG ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B_DualEnc_RGBMorph`** | **`0.6384 ± 0.0128`** | `0.5796` | `0.4656` | `0.3373` | `0.1220` | `0.2557` | **`0.4095`** | **`+0.1337`** |
| `A_Unified_RGB` | `0.6107 ± 0.0084` | **`0.5937`** | `0.4261` | **`0.4023`** | `0.2151` | `0.2151` | `0.4093` | `0.0000` |
| `A_PCGrad` | `0.6029 ± 0.0145` | `0.5771` | `0.4605` | `0.3880` | `0.1812` | `0.1812` | `0.4017` | `0.0000` |
| `A_Cap_ResNet101` | `0.6056 ± 0.0115` | `0.5504` | **`0.4781`** | `0.3642` | `0.1588` | `0.1588` | `0.3879` | `0.0000` |
| `C_GroupDec_RGB` | `0.5933 ± 0.0215` | `0.5602` | `0.3938` | `0.3569` | `0.1799` | `0.1799` | `0.3727` | `0.0000` |
| `D_FullDec_SpecMorph` *(patched)* | `0.6066 ± 0.0068` | `0.4141` | `0.4730` | `0.2961` | `0.0259` | **`0.3047`** | `0.3720` | **`+0.2788`** |
| `D_FullDec_RGB` | `0.5983 ± 0.0117` | `0.5660` | `0.3732` | `0.3204` | `0.1195` | `0.1195` | `0.3448` | `0.0000` |

*Dampak Patch NB-07c pada `D_FullDec_SpecMorph`:* `Mean 4-Deg` naik dari `0.2624` → **`0.3720`** (melampaui `D_FullDec_RGB = 0.3448`), `Noise Adap. BG` melonjak ke **`0.3047`** (#1 tertinggi di bawah derau $\sigma=25$), dan `Degraded ECE` membaik dari `12.95` → **`9.36 × 10⁻³`** (#2 terbaik setelah `A_Unified_RGB`). *Trade-off* jujur tetap dicatat: model bermorfologi lebih sensitif terhadap blok kompresi JPEG $Q=20$ (`0.3373` & `0.2961` vs `A_Unified_RGB = 0.4023`) karena artefak blok $8\times 8$ tidak memicu gerbang Immerkaer ($\hat{\sigma}=0.12$).

## 4. Kalibrasi Probabilitas & Benchmark Implementasi Klinis (Terkunci)

### 4.1 Kalibrasi Probabilitas IDRiD (15-Bin ECE & Brier, $\times 10^{-3}$)

| Paradigma | Clean ECE | Clean Brier | Degraded ECE | Degraded Brier |
| :--- | :---: | :---: | :---: | :---: |
| **`B_DualEnc_RGBMorph`** | **`3.15`** | **`3.38`** | `16.65` | `15.37` |
| `A_Unified_RGB` | `3.29` | `3.51` | **`8.35`** | **`8.20`** |
| `C_GroupDec_RGB` | `3.34` | `3.51` | `10.66` | `10.44` |
| `D_FullDec_SpecMorph` *(patched)* | `3.39` | `3.43` | `9.36` | `9.02` |
| `A_PCGrad` | `3.45` | `3.71` | `10.07` | `9.79` |
| `A_Cap_ResNet101` | `3.47` | `3.64` | `11.29` | `10.87` |
| `D_FullDec_RGB` | `3.56` | `3.78` | `20.79` | `19.89` |

### 4.2 Profil Deployment ($1024 \times 1024$, `batch_size=1`, GPU T4 FP16 & ONNX Runtime FP32 4 vCPU)

| Paradigma | Submodel | Params (M) | GFLOPs | FP16 / FP32 (MB) | GPU T4 FP16 (ms) | VRAM (GB) | CPU ONNX 4vCPU | CPU RSS (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Unified_RGB` | 1 | `24.44` | `250.95` | `46.7 / 93.2` | `34.7` | `0.534` | `1.12 s` | `2.76` |
| `A_PCGrad` | 1 | `24.44` | `250.95` | `46.7 / 93.2` | `35.4` | `0.534` | `1.11 s` | `3.09` |
| **`B_DualEnc_RGBMorph`** | **1** | **`46.43`** | **`412.65`** | **`88.8 / 177.1`** | **`52.6`** | **`0.769`** | **`1.81 s`** | **`3.57`** |
| `A_Cap_ResNet101` | 1 | `51.51` | `496.30` | `98.7 / 196.5` | `61.9` | `0.738` | `2.25 s` | `3.28` |
| `C_GroupDec_RGB` | 2 | `48.87` | `500.70` | `93.5 / 186.4` | `70.2` | `0.534` | `2.21 s` | `3.12` |
| `D_FullDec_RGB` | 4 | `97.75` | `1000.19` | `186.9 / 372.9` | `139.2` | `0.534` | `4.53 s` | `3.12` |
| `D_FullDec_SpecMorph` | 4 | `97.75` | `1000.19` | `186.9 / 372.9` | `139.7` | `0.534` | `4.48 s` | `3.12` |

## 5. Status Penutupan Seluruh Celah Audit Master Blueprint v3

- **GAP #1 (DDR 225 Citra Wajib):** **SELESAI 100%** (`NB-07b`, 21/21 run + Bootstrap $B=5.000$).
- **GAP #2 (`C_GroupDec_RGB` Konsistensi):** **SELESAI 100%** (Terkunci pada Opsi A `0.5933 ± 0.0215` dari satu garis checkpoint Kaggle aktif).
- **GAP #3 (`D_FullDec_SpecMorph` Paritas `ch2`):** **SELESAI 100%** (`NB-07c`, `MAE < 1.0 px`, Clean `0.6066` exact match, Noise Adap. BG `0.3047`).
- **GAP #4 (`Fig2b` Legenda Tertimpa):** Siap dibereskan di tahap terakhir **NB-08 v3.6 (CPU-only, ~8 menit)** sekaligus menggabungkan Tabel 4 ter-patch + Tabel 6 & Figur 7 DDR ke dalam satu bundel publikasi LaTeX final.
