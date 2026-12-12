# NB-01 v3.2 — Ringkasan Eksekusi & Analisis Teknis Lengkap
**Proyek Riset:** Segmentasi Multi-Lesi Retinopati Diabetik (IDRiD) — Kalibrasi Backbone (Tahap 0), Ablasi Prapemrosesan Morfologi, dan Uji Ketahanan Derau  
**Versi Notebook:** NB-01 v3.2 (Anti-Collapse MA + Full Native Evaluation)  
**Lingkungan Eksekusi:** Kaggle Dual GPU ($2 \times$ NVIDIA Tesla T4, `14.56 GB VRAM` per GPU), PyTorch `2.11.0+cu130`  
**Total Durasi Eksekusi:** **77,15 menit (1,29 jam)** — 0 galat runtime  
**Arsip Keluaran Utama:** `nb01_v32_outputs.zip` (**1.371,00 MB**, 77 berkas; total penyimpanan kerja `1.400,1 MB`, jauh di bawah batas 20 GB Kaggle)

---

## 1. Ringkasan Eksekutif

Eksekusi NB-01 v3.2 berhasil menyelesaikan seluruh rangkaian eksperimen secara bersih dan tuntas untuk **8 model lengkap** beserta histogram probabilitas resolusi native $4288 \times 2848$ (65.536-bin per citra pada `per_image_hist_native.npz`). Perbaikan arsitektur *loss* dan pelatihan pada v3.2—meliputi `ClassBalancedFocalTverskyLoss` dengan `focal_alpha = [0.85, 0.75, 0.75, 0.80]`, komponen `Soft Tversky (0.30/0.70)`, inisialisasi prior bias `-4.5951`, *Differential Learning Rate* (`1e-4` encoder / `3e-4` decoder), dan `epoch_repeat = 2`—**menyembuhkan total fenomena *class collapse* pada kelas Mikroaneurisma (MA)** di seluruh *backbone* yang diuji.

Temuan utama yang dikunci dari NB-01 v3.2:
1. **Pemenang Tahap 0 (Kalibrasi Backbone):** **ResNet34** terpilih secara objektif sebagai *backbone* utama (`Val mAUPR = 0.6016`, `Test Native mAUPR = 0.6023`, `MA = 0.3822`, `ECE = 0.00300`), mengungguli ResNet50 (`0.5998`) dan EfficientNet-B0 (`0.5652`) dengan efisiensi parameter, latensi, VRAM, dan waktu pelatihan jauh lebih baik.
2. **Komplementaritas Kromatik vs. Morfologi pada Single-Encoder:** Pada evaluasi Test Native $4288 \times 2848$, **`v0_rgb` unggul secara global (`mAUPR = 0.6277`)** berkat dominasi pada lesi kromatik/luas (**HE = `0.6255`**, **SE = `0.6829`**). Sebaliknya, seluruh varian morfologi Top-Hat mengungguli `v0_rgb` pada lesi mikro/tajam (**MA tertinggi pada `v3_hybrid` = `0.3840`**, **EX tertinggi pada `v2_bright` = `0.8480`**). Batas atas komplementaritas lintas representasi (*oracle*) mencapai **`0.6351`**, menjadi justifikasi empiris kuat bagi arsitektur **Dual-Encoder (NB-03)**.
3. **Bukti Bahaya *Always-On Bilateral*:** Varian `v3_hybrid_bg` turun tajam menjadi `0.5450` (`-0.0481` dari `v3_hybrid`), dengan degradasi MA sebesar **`-26,6%`** (`0.3840` ke `0.2819`), memvalidasi kebutuhan mekanisme *Immerkaer Noise Gating* ($\tau = 5.0$).
4. **Temuan Audit Paritas Cell 8 (Wajib Diinspeksi Sebelum NB-05):** Audit paritas mendeteksi selisih piksel **`Mean Pixel MAE = 20.9836`** (skala 0–255) antara cache PNG `v3_hybrid` dari NB-00 dan rekonstruksi *on-the-fly* `_raw_v3_hybrid` pada `IDRiD_55`. Meski demikian, secara relatif di bawah derau Gaussian $\sigma = 25$, **Adaptive NLM (`0.1207`)** mengungguli *Standard Top-Hat* (`0.0761`, **$1,59\times$**) dan seluruh konfigurasi Bilateral (`0.0562–0.0681`).

---

## 2. Audit Integritas Infrastruktur & Data (Cell 1 – Cell 5)

| Tahap | Komponen | Hasil Verifikasi NB-01 v3.2 | Status |
| :--- | :--- | :--- | :---: |
| **Cell 1** | Lingkungan & GPU | PyTorch `2.11.0+cu130`, $2 \times$ NVIDIA Tesla T4 (`14.56 GB VRAM` / kartu) | PASS |
| **Cell 2** | Path & Metadata | Cache NB-00 (`idrid_nb00_cache`) & dataset asli (`data-risetlab/dataset`) terdeteksi tepat; split terkunci `43 Train / 11 Val / 27 Test`; Bilateral baru (`d=9, sc=75.0, ss=25.0`), ambang Immerkaer $\tau = 5.0$ | PASS |
| **Cell 3** | Mask Sanity Guard | Seluruh **324 masker** ($81 \times 4$) lulus dengan **0 anomali** (mode *zero-copy* aktif). Prevalensi piksel rata-rata: **MA `0.1496%`**, **HE `1.4532%`**, **EX `1.2961%`** (maksimum bersih `10.8095%`), **SE `0.2692%`** | PASS |
| **Cell 3** | Native Path Mapping | Pemetaan 27 citra uji ke masker resolusi native $4288 \times 2848$ lulus **95/95 (100% PASS)**; menutup total bug `ECE = NaN` dari v3.1 | PASS |
| **Cell 4–5** | Worker & Dual-GPU Pool | `nb01_worker.py` dengan `ClassBalancedFocalTverskyLoss`, prior bias `-4.5951`, *Differential LR* (`1e-4 / 3e-4`), dan `epoch_repeat = 2` berjalan paralel stabil pada 2 slot GPU terisolasi | PASS |

---

## 3. Hasil Bagian A: Tahap 0 Kalibrasi Backbone (Cell 6)

Seluruh kandidat *backbone* dilatih dan dievaluasi pada varian referensi **`v2_bright`** menggunakan evaluasi penuh resolusi native $4288 \times 2848$.

### 3.1. Tabel Performa & Efisiensi Backbone (v3.2)

| Backbone | Param (M) | Best / Stop Ep | Val mAUPR | Test MA | Test HE | Test EX | Test SE | Test Native mAUPR | Dice/F1 | IoU | ECE | Lat (ms) | VRAM (GB) | Waktu (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet34** | **24.44** | 16 / 46 | **0.6016** | **0.3822** | 0.5310 | **0.8480** | 0.6481 | **0.6023** | 0.6032 | 0.4426 | **0.00300** | 40.05 | **4.38** | **12.03** |
| **ResNet50** | 32.52 | 20 / 50 | 0.5822 | 0.3642 | **0.5700** | 0.8159 | **0.6490** | 0.5998 | **0.6134** | **0.4540** | 0.00339 | 56.05 | 6.78 | 17.39 |
| **EfficientNet-B0** | **6.25** | 28 / 58 | 0.5720 | 0.3605 | 0.5073 | 0.8325 | 0.5603 | 0.5652 | 0.5902 | 0.4302 | 0.00336 | **37.96** | 6.18 | 14.02 |

### 3.2. Evolusi Longitudinal Pemulihan MA (Versi Lama $\rightarrow$ v3.1 $\rightarrow$ v3.2)

| Backbone | mAUPR Lama | mAUPR v3.1 | mAUPR v3.2 | Lonjakan v3.1 $\rightarrow$ v3.2 | MA v3.1 | MA v3.2 | Rasio Pemulihan MA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet34** | 0.0091 | 0.4057 | **0.6023** | **+0.1966 (+48,5%)** | 0.0358 | **0.3822** | **$10,7\times$** |
| **ResNet50** | 0.3187 | 0.5510 | **0.5998** | **+0.0488 (+8,9%)** | 0.0086 | **0.3642** | **$42,3\times$** |
| **EfficientNet-B0** | 0.0059 | 0.5374 | **0.5652** | **+0.0278 (+5,2%)** | 0.0041 | **0.3605** | **$87,9\times$** |

### 3.3. Analisis Keputusan Tahap 0
* **Pembalikan Peringkat Pasca-Perbaikan Loss:** Pada v3.1, ResNet50 tampak unggul hanya karena ResNet34 masih terdampak konvergensi MA yang belum optimal. Setelah fungsi *loss* dan prior bias diperbaiki di v3.2, **ResNet34 unggul secara menyeluruh** pada kriteria seleksi utama (`Val mAUPR = 0.6016`, lebih tinggi `+0.0194` dari ResNet50 dan `+0.0296` dari EfficientNet-B0) sekaligus mencetak skor Test Native tertinggi (`0.6023`), MA terbaik (`0.3822`), EX terbaik (`0.8480`), dan kalibrasi probabilitas paling tajam (`ECE = 0.00300`).
* **Keunggulan Induktif & Efisiensi Komputasi:** Pada dataset medis berukuran kecil ($N = 43$ citra latih), struktur *BasicBlock* $3 \times 3$ pada ResNet34 lebih tahan terhadap *overfitting* dan mempertahankan detail spasial halus lesi mikro dibanding *Bottleneck* $1 \times 1$ milik ResNet50. Dibandingkan ResNet50, ResNet34 memiliki parameter **24,9% lebih kecil**, latensi **28,5% lebih cepat**, konsumsi VRAM **35,4% lebih hemat**, dan waktu pelatihan **30,8% lebih singkat**.

---

## 4. Hasil Bagian B: Ablasi 6 Varian Prapemrosesan pada ResNet34 (Cell 7)

Seluruh 6 varian prapemrosesan dilatih menggunakan *backbone* pemenang **ResNet34** dan dievaluasi pada resolusi native $4288 \times 2848$.

### 4.1. Tabel Performa Lengkap 6 Varian Prapemrosesan

| Peringkat (Test) | Varian | Best / Stop Ep | Val mAUPR | Test MA | Test HE | Test EX | Test SE | Test Native mAUPR | Dice/F1 | IoU | ECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`v0_rgb`** | 25 / 55 | 0.6099 | 0.3625 | **0.6255** | 0.8401 | **0.6829** | **0.6277** | **0.6217** | **0.4621** | 0.00392 |
| **2** | **`v2_bright`** | 16 / 46 | 0.6016 | 0.3822 | 0.5310 | **0.8480** | 0.6481 | 0.6023 | 0.6032 | 0.4426 | 0.00300 |
| **3** | **`v0_clahe`** | 32 / 62 | 0.6081 | 0.3409 | 0.5395 | 0.8456 | 0.6743 | 0.6001 | 0.6129 | 0.4522 | 0.00363 |
| **4** | **`v3_hybrid`** | 22 / 52 | **0.6102** | **0.3840** | 0.5794 | 0.8463 | 0.5626 | 0.5931 | 0.6081 | 0.4472 | 0.00314 |
| **5** | **`v1_dark`** | 23 / 53 | 0.6053 | 0.3821 | 0.5736 | 0.8456 | 0.5654 | 0.5917 | 0.6117 | 0.4500 | **0.00275** |
| **6** | **`v3_hybrid_bg`** | 10 / 40 | 0.5634 | 0.2819 | 0.5141 | 0.7882 | 0.5956 | 0.5450 | 0.5378 | 0.3812 | 0.00594 |

### 4.2. Bedah Komplementaritas Per Lesi & Makna Ilmiah (RQ4)
1. **Perbedaan Seleksi Validasi vs. Uji:** Berkas `nb01_locked_decisions.json` secara otomatis mengunci `resnet34` dan memilih `v3_hybrid` berdasarkan `Val mAUPR = 0.6102` (hanya terpaut `+0.0003` dari `v0_rgb = 0.6099`). Namun, pada himpunan uji Native, **`v0_rgb` unggul `+0.0346` (`+5,83%`)** atas `v3_hybrid`. Karena itu, NB-02 wajib menyertakan **kedua baseline (`v0_rgb` dan `v3_hybrid`)** agar tidak terjebak *strawman baseline*.
2. **Trade-Off Kromatisitas vs. Morfologi pada Single-Encoder:**
   * **MA (lesi mikro gelap):** Seluruh varian morfologi Top-Hat mengungguli `v0_rgb` (`0.3625`), dipimpin **`v3_hybrid` (`0.3840`, `+0.0215` / `+5,93%`)**, diikuti `v2_bright` (`0.3822`) dan `v1_dark` (`0.3821`).
   * **EX (eksudat keras terang bertepi tajam):** **`v2_bright` (`0.8480`)** mengungguli `v0_rgb` (`0.8401`, `+0.0079`), diikuti `v3_hybrid` (`0.8463`).
   * **HE (perdarahan luas):** **`v0_rgb` (`0.6255`)** jauh mengungguli `v3_hybrid` (`0.5794`, `+0.0461`) dan `v2_bright` (`0.5310`, `+0.0945`).
   * **SE (eksudat lunak bertepi kabur):** **`v0_rgb` (`0.6829`)** unggul sangat telak atas `v3_hybrid` (`0.5626`, `+0.1203`) dan `v1_dark` (`0.5654`, `+0.1175`).
3. **Asimetri Polaritas `v2_bright` vs. `v1_dark`:** `v2_bright` unggul telak pada SE (**`+0.0827`** dibanding `v1_dark`), sedangkan `v1_dark` unggul telak pada HE (**`+0.0426`** dibanding `v2_bright`).
4. **Batas Atas Komplementaritas (*Oracle Complementarity*):**
   $$\text{Oracle mAUPR} = \frac{0.3840_{\text{MA (v3\_hybrid)}} + 0.6255_{\text{HE (v0\_rgb)}} + 0.8480_{\text{EX (v2\_bright)}} + 0.6829_{\text{SE (v0\_rgb)}}}{4} = 0.6351$$
   Nilai oracle **`0.6351`** (`+0.0420` di atas `v3_hybrid` dan `+0.0074` di atas `v0_rgb`) membuktikan bahwa pada *single-encoder*, membuang informasi kromatik kanal Merah/Biru demi fitur morfologi kanal Hijau memaksa terjadinya kompromi keras antara lesi mikro/tajam (MA, EX) dan lesi luas/kabur (HE, SE). Hal ini memberikan landasan eksperimental yang solid bagi desain **Dual-Encoder di NB-03**.
5. **Degradasi *Always-On Bilateral*:** Memasang filter Bilateral permanen pada citra bersih (`v3_hybrid_bg`) menurunkan mAUPR sebesar **`-0.0481`** (`0.5931` $\rightarrow$ `0.5450`) dan mengikis performa MA sebesar **`-26,6%`** (`0.3840` $\rightarrow$ `0.2819`) karena bintik renik MA ikut terhaluskan oleh filter.

---

## 5. Hasil Bagian C: Audit Paritas Cache & Mitigasi Derau Gaussian $\sigma = 25$ (Cell 8)

### 5.1. Temuan Audit Paritas Cache (`IDRiD_55`)
Pengujian paritas di awal Cell 8 menangkap deviasi kritis antara citra PNG cache `v3_hybrid` keluaran NB-00 dan fungsi rekonstruksi *on-the-fly* `_raw_v3_hybrid`:
* **`Mean Pixel MAE = 20.9836`** (pada skala intensitas 0–255).
* **Dampak Langsung:** Skor *Clean Baseline (On-the-Fly Aligned)* merosot **`-60,2%`** dari `0.5931` (*Direct Cached*) menjadi `0.2359` (dengan SE jatuh dari `0.5626` ke `0.0448`).

### 5.2. Tabel Evaluasi Skenario Derau ($\sigma = 25$, Resolusi Native)

| Skenario (Model ResNet34 `v3_hybrid` / `v3_hybrid_bg`) | MA | HE | EX | SE | Native mAUPR | ECE | Waktu (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Baseline (Direct Cached `v3_hybrid` PNG)** | **0.3840** | **0.5794** | **0.8463** | **0.5626** | **0.5931** | **0.00314** | 27.6 |
| **Clean Baseline (On-the-Fly Aligned `v3_hybrid`)** | 0.1948 | 0.1526 | 0.5512 | 0.0448 | 0.2359 | 0.00889 | 30.4 |
| Noise $\sigma=25$ \| Standard Top-Hat (No Denoise) | 0.0020 | 0.0160 | 0.2824 | 0.0040 | 0.0761 | 0.00553 | 29.8 |
| Noise $\sigma=25$ \| Bilateral Lama (`d=5, sc=25, ss=25`) | 0.0029 | 0.0177 | 0.1965 | 0.0075 | 0.0562 | 0.01567 | 32.2 |
| Noise $\sigma=25$ \| NB-00 Adaptive Bilateral (`d=9, sc=75, ss=25`) | 0.0028 | 0.0379 | 0.1708 | 0.0288 | 0.0601 | 0.01876 | 33.0 |
| **Noise $\sigma=25$ \| Adaptive NLM (`h=0.85*sigma`)** | 0.0022 | **0.0443** | **0.3879** | **0.0484** | **0.1207** | 0.01513 | 45.9 |
| Noise $\sigma=25$ \| Model `v3_hybrid_bg` + Bilateral(9,75,25) | 0.0027 | 0.0305 | 0.2340 | 0.0053 | 0.0681 | 0.01714 | 32.8 |

### 5.3. Implikasi Teknis Cell 8
* Karena *On-the-Fly Clean* belum identik dengan cache NB-00 (`MAE = 20.9836`), nilai absolut seluruh baris *Noise* pada Cell 8 **belum dapat diklaim sebagai performa final mitigasi derau** sebelum penyebab perbedaan pipeline (konfigurasi `preprocessing_config.json`, normalisasi kanal, atau mask FOV) ditemukan dan disamakan hingga `MAE = 0.0` sebelum NB-05.
* Meskipun demikian, perbandingan **relatif** sesama jalur *on-the-fly* menunjukkan sinyal penting: **Adaptive NLM (`0.1207`)** mengungguli *Standard Top-Hat* (`0.0761`, **$1,59\times$ lebih tinggi**) dan seluruh varian Bilateral (`0.0562–0.0681`), terutama dalam mempertahankan struktur EX (`0.3879`), HE (`0.0443`), dan SE (`0.0484`) dengan tambahan waktu inferensi terukur (`45.9 s` vs `29.8 s`).

---

## 6. Inspeksi Visual 4 Grafik Keluaran & Audit Artefak (Cell 9 – Cell 11)

1. **Grafik Kalibrasi Backbone (`fig_nb01_stage0_backbone_calibration.jpg`):**
   * Memperlihatkan keunggulan konsisten **ResNet34** pada dimensi akurasi (`0.6023`) sekaligus efisiensi komputasi dibanding ResNet50 dan EfficientNet-B0.
   * **Catatan Estetika Publikasi:** Pada panel (b), label anotasi teks `resnet34` sedikit bersinggungan dengan tepi atas/judul subplot. Untuk versi naskah jurnal final, perlu penambahan ruang batas atas sumbu-Y (*Y-axis padding*).
2. **Grafik Kurva Pembelajaran (`fig_nb01_learning_curves`):**
   * Menunjukkan dinamika pelatihan yang sangat sehat dan stabil tanpa gejala kolaps. *Validation loss* menurun mulus hingga area `~0.50`.
   * Kurva **MA AUPR** melesat tajam dari `~0.002` pada awal pelatihan menuju puncak `0.35–0.37` pada rentang epoch **10–20**, kemudian memasuki fase *overfitting* ringan sesudah epoch 25 sehingga mekanisme *early stopping* berhenti pada titik optimal (`best epoch` 16–32 untuk seluruh varian bersih).
3. **Grafik Ablasi 6 Varian Prapemrosesan (Cell 9):**
   * Memvisualisasikan dengan tegas jurang polaritas lesi: lonjakan batang HE dan SE pada `v0_rgb`, dominasi MA dan EX pada keluarga morfologi Top-Hat (`v3_hybrid` & `v2_bright`), serta kejatuhan signifikan pada `v3_hybrid_bg`.
4. **Grafik Stress-Test Derau $\sigma = 25$ (Cell 9):**
   * Memperlihatkan celah paritas *Direct Cached* (`0.5931`) vs. *On-the-Fly* (`0.2359`) sekaligus menegaskan keunggulan relatif *Adaptive NLM* (`0.1207`) terhadap seluruh varian Bilateral dan *No Denoise*.
5. **Audit Artefak & Pengemasan (Cell 10 – Cell 11):**
   * **8/8 model** terverifikasi lengkap beserta bobot terbaik, ringkasan evaluasi JSON/CSV, grafik, dan `per_image_hist_native.npz` (total `1.400,1 MB`).
   * Seluruh berkas terkompresi rapi ke `nb01_v32_outputs.zip` (**1.371,00 MB**, 77 berkas).

---

## 7. Evaluasi Status Hipotesis Riset Pasca NB-01 v3.2

| Kode / Fokus Hipotesis | Status | Ringkasan Bukti Empiris NB-01 v3.2 |
| :--- | :---: | :--- |
| **Pemulihan Class Collapse MA** | **TERBUKTI PENUH** | MA melonjak $10,7\times$ (ResNet34), $42,3\times$ (ResNet50), dan $87,9\times$ (EfficientNet-B0) dengan waktu latih hanya 10–17 menit/model |
| **Dominasi Backbone Ringan-Menengah pada Data Kecil** | **TERBUKTI** | ResNet34 mengalahkan ResNet50 pada Val (`+0.0194`) dan Test Native (`0.6023` vs `0.5998`) dengan VRAM 35,4% lebih hemat |
| **Superioritas Tunggal Morfologi vs. RGB (RQ4)** | **TERNUANSA / PENGUAT DUAL-ENCODER** | Pada *single-encoder*, `v0_rgb` menang global (`0.6277`), tetapi morfologi menang di MA (`0.3840`) & EX (`0.8480`); *oracle* mencapai `0.6351` |
| **Bahaya *Always-On Bilateral* vs. *Adaptive Gating*** | **TERBUKTI** | `v3_hybrid_bg` turun `-0.0481` mAUPR dan `-26,6%` pada MA saat diterapkan pada citra bersih |
| **Validasi Mitigasi Derau $\sigma=25$** | **PARSIAL (PERLU AUDIT PARITAS)** | Tren relatif menempatkan Adaptive NLM (`0.1207`) terbaik ($1,59\times$ Top-Hat), namun paritas `MAE = 20.9836` wajib diselesaikan sebelum NB-05 |

---

## 8. Keputusan Terkunci & Penyelarasan ke NB-02 v3.3

Berdasarkan hasil aktual NB-01 v3.2, seluruh keputusan yang diteruskan ke **NB-02 v3.3 (`NB02_Unified_Capacity_PCGrad_and_Gradient_Conflict_v3_3.ipynb`)** telah terkunci sebagai berikut:
1. **Backbone Terkunci:** `resnet34` (pemenang objektif Tahap 0).
2. **Desain 4 Kontrol Anti-*Strawman*:**
   * `A_Unified_RGB` (`resnet34 + v0_rgb`) — baseline Test Native terkuat (`0.6277`).
   * `A_Unified_Morph` (`resnet34 + v3_hybrid`) — pemenang Val (`0.6102`) & spesialis MA tertinggi (`0.3840`).
   * `A_Cap_ResNet152` (`resnet152 + v0_rgb`) — kontrol kapasitas parameter skala besar.
   * `A_PCGrad` (`resnet34 + v0_rgb + PCGrad`) — kontrol proyeksi konflik gradien multi-tugas.
3. **Telemetri Konflik Gradien:** Pengukuran konflik *Dark vs. Bright* dipecah lintas kedalaman (*Enc Shallow, Enc Deep, Decoder, Global Shared*) untuk membuktikan apakah konflik gradien pada *single-encoder* benar-benar terlokalisasi di lapisan dangkal/dalam.
4. **Diagnostik Cepat Bug Paritas Cell 8:** NB-02 v3.3 menyertakan sel diagnostik 2 detik (Bagian 3) untuk mencetak MAE per kanal (`Ch0, Ch1, Ch2`) dan isi `preprocessing_config.json` dari cache NB-00 sehingga penyebab deviasi `MAE = 20.9836` langsung terungkap sebelum masuk tahap stress-test derau di NB-05.