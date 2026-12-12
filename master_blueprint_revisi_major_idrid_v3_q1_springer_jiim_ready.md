# Master Blueprint v3: Audit Kritis Reviewer Q1 dan Cetak Biru Revisi Major Penelitian IDRiD (Target Springer JIIM)

> **Status Dokumen:** Cetak Biru Final v3 (Teraudit dari Sudut Pandang Reviewer Q1 sebelum Eksekusi Training)
> **Fokus Utama:** *Contribution to Knowledge* (Dekopling Tugas Terkontrol, Pembuktian Konflik Gradien vs PCGrad, *Noise-Adaptive Bilateral Top-Hat*, Efisiensi Pareto GPU dan CPU/ONNX, serta Validasi Eksternal Wajib Lintas Institusi)
> **Target Publikasi Utama:** *Journal of Imaging Informatics in Medicine* (JIIM), Springer Nature (`https://link.springer.com/journal/10278`, e-ISSN `2948-2933`, Scopus Q1, IF $3{,}1$, SJR $0{,}892$, model *Hybrid* dengan opsi $0 APC jalur langganan, *Ongoing Collection: Ophthalmology*)
> **Jalur Cadangan (Q2):** *Biomedical Signal Processing and Control* (Elsevier) atau *BMC Medical Imaging* (Springer Nature)
> **Template LaTeX Resmi:** Springer Nature LaTeX Template (`sn-jnl.cls`, *Double-Blind Peer Review*, sitasi bernomor Vancouver `[1]`)
> **Infrastruktur Eksekusi:** Kaggle Notebook GPU NVIDIA Tesla T4 $\times 2$ (Paralel Multi-Worker + AMP FP16)

## DAFTAR ISI

1. **Bagian 1: Sintesis Pola Pertanyaan dan Kritik Dewan Juri KTI GEMASTIK**
2. **Bagian 2: Audit Kritis Pra-Eksperimen (POV Reviewer Q1 Springer JIIM terhadap Rencana v2 dan NB-00)**
3. **Bagian 3: Positioning Revisi Major (Opsi 2+) dan *Contribution to Knowledge***
4. **Bagian 4: *Research Problem* dan *Research Questions* (RQ) Terukur**
5. **Bagian 5: Protokol Dataset, Evaluasi Resolusi Native, dan Validasi Eksternal Wajib (DDR)**
6. **Bagian 6: Rancangan Ulang Spektrum Varian (A sampai D + Kontrol Kapasitas Setara & PCGrad)**
7. **Bagian 7: Formulasi Matematis Inti (*Noise-Adaptive Bilateral Top-Hat*, Loss, Konflik Gradien, & PCGrad)**
8. **Bagian 8: Protokol Pelatihan Adil, Statistik Cluster Bootstrap, dan Benchmark Klinis CPU/ONNX**
9. **Bagian 9: Peta Eksekusi Modular per Notebook dan Anggaran Kuota Kaggle T4 $\times 2$**
10. **Bagian 10: Struktur Template Resmi Springer JIIM (`10278`) dan Daftar Periksa *Submission***

---

# BAGIAN 1. Sintesis Pola Pertanyaan dan Kritik Dewan Juri KTI GEMASTIK

Analisis sesi tanya jawab pada tiga rekaman final Divisi VII Karya Tulis Ilmiah GEMASTIK (GEMASTIK XVIII 2025 dan GEMASTIK XIX 2026 Day 1 serta Day 2) menunjukkan tujuh kriteria utama yang konsisten dipakai dewan juri (Prof. Romi Satria Wahono, Prof. Arif Wibowo, Prof. Muhammad Zarlis, dan Prof. Lala Septem Riza) dan sejajar dengan standar *peer-review* Scopus Q1/Q2:

1. **Uji Signifikansi Statistik dan Pengulangan Eksperimen:** Klaim keunggulan berdasarkan satu kali eksperimen dan selisih rata-rata mentah ditolak. Pengujian wajib dilengkapi interval kepercayaan $95\%$ (CI) dan uji signifikansi berpasangan dengan koreksi perbandingan ganda (Holm-Bonferroni).
2. ***Research Problem* Berbasis Kelemahan SOTA dan RQ Evaluatif:** Rumusan masalah tidak boleh deskriptif (seperti "pemeriksaan dokter lambat"), melainkan membedah kelemahan terukur dari metode *State-of-the-Art* (SOTA). *Research Question* (RQ) tidak memakai pola "bagaimana merancang", melainkan pertanyaan evaluatif yang dijawab $1$-ke-$1$ pada bagian hasil.
3. **SOTA sebagai Lawan Tanding *Apple-to-Apple*:** Metode Q1/Q2 dalam $3$ hingga $5$ tahun terakhir harus dibandingkan pada dataset, daftar kelas, dan definisi metrik yang sama persis.
4. **Isolasi Kausalitas dan Pengendalian *Confounding Variable*:** Penulis wajib membuktikan bahwa lonjakan performa berasal dari mekanisme yang diusulkan, bukan efek samping penambahan parameter atau ketidakadilan anggaran pelatihan.
5. **Validasi Eksternal dan Ketahanan Lapangan:** Evaluasi pada satu dataset bersih tidak cukup untuk klaim kesiapan klinis; diperlukan pengujian lintas institusi (*cross-dataset*) serta uji ketahanan terhadap degradasi fisik citra.
6. **Kejujuran terhadap *Negative Result*:** Kekalahan pada metrik tertentu atau kegagalan suatu arsitektur wajib dilaporkan transparan sebagai kompromi (*trade-off*), bukan ditutupi dengan *overclaim*.
7. ***Contribution to Knowledge* dan Sinkronisasi Teknis:** Naskah harus menegaskan kontribusi keilmuan metodologis, menyertakan seluruh persamaan matematis secara lengkap, serta menjamin konsistensi angka di setiap tabel, grafik, dan teks.

---

# BAGIAN 2. Audit Kritis Pra-Eksperimen (POV Reviewer Q1 Springer JIIM terhadap Rencana v2 dan NB-00)

Sebelum satu menit pun kuota GPU Kaggle dihabiskan untuk melatih model, dilakukan audit ketat dari sudut pandang reviewer Q1 Springer JIIM terhadap rancangan v2 dan kode `NB00_Preprocessing_Cache_IDRiD_DDR.ipynb`. Audit ini menemukan **tujuh celah metodologis dan teknis serius** yang berpotensi memicu penolakan (*reject* atau *major revision* berat) apabila tidak langsung diperbaiki sekarang:

| No. | Celah / Kesalahan pada Rencana v2 & NB-00 | Kritik Tajam dari POV Reviewer Q1 JIIM | Perbaikan Wajib pada Cetak Biru v3 (Sebelum Training) |
| :---: | :--- | :--- | :--- |
| **1 (Fatal)** | **Ketidakselarasan Spasial pada Varian B (*Dual-Encoder Global $1024^2$ + Local Crop $512^2$*)** | *"Cabang global memproses seluruh bola mata, sedangkan cabang lokal memproses potongan kecil $1/16$ area mata. Menggabungkan peta fitur keduanya piksel-ke-piksel melalui konvolusi $1 \times 1$ salah secara geometri karena koordinat anatominya tidak sejajar!"* | Ubah Varian B menjadi ***Spatially Aligned Heterogeneous Dual-Encoder***: kedua cabang *encoder* ResNet50 memproses bidang pandang yang **100% sejajar secara spasial** ($1024 \times 1024$), di mana Cabang 1 menerima prapemrosesan terang (`v2_bright`) dan Cabang 2 menerima prapemrosesan gelap (`v1_dark`), lalu difusi bertingkat via $\text{Conv}_{1\times 1}$. Hasilnya sah secara matematis, otonom penuh (tanpa artefak *sliding window*), dan tepat menguji hipotesis asli pembedaan prapemrosesan per cabang. |
| **2 (Fatal)** | **Evaluasi AUPR Uji pada Masker *Downsampled* $1024 \times 1024$** | *"Kompetisi ISBI 2018 dan metode SOTA menghitung AUPR terhadap ground truth asli $4288 \times 2848$. Menghitung AUPR pada masker yang sudah diubah ukurannya membuat perbandingan dengan tabel SOTA tidak valid!"* | Latihan dan validasi tetap berjalan pada $1024 \times 1024$. Namun pada **evaluasi uji akhir ($27$ citra IDRiD)**, peta probabilitas keluaran wajib dikembalikan (*upsample* bilinear + *un-crop* koordinat FOV) ke kanvas asli **$4288 \times 2848$** dan dievaluasi terhadap **masker *ground truth* mentah yang tidak disentuh**. |
| **3 (Berat)** | **Kontrol Kapasitas `A-Cap` (ResNet101 $\approx 51{,}5\text{ M}$) Belum Setara dengan Varian B & C ($\approx 65\text{ M}$)** | *"Kapasitas `A-Cap` masih lebih kecil $13{,}5\text{ M}$ dari Varian C, sehingga pengujian hipotesis 'dekopling vs penambahan parameter' belum sepenuhnya adil."* | Tingkatkan `A-Cap` ke **U-Net ResNet152 ($\approx 67{,}1\text{ M}$ parameter)**. Kini perbandingan **A-Cap ($\approx 67{,}1\text{ M}$) vs Varian B ($\approx 65{,}0\text{ M}$) vs Varian C ($\approx 65{,}0\text{ M}$)** memiliki anggaran parameter yang hampir identik ($1:1:1$) untuk menguji tiga paradigma murni: *deep unified*, *internal dual-encoder*, dan *external 2-model decoupling*. |
| **4 (Berat)** | **Jebakan *Empty-Mask* (`NaN`) pada Uji Wilcoxon Per-Citra untuk Lesi Langka (SE)** | *"Sekitar setengah dari $27$ citra uji IDRiD tidak memiliki piksel Soft Exudates (SE). AUPR per citra menjadi tidak terdefinisi (`NaN`) sehingga uji Wilcoxon langsung cacat!"* | Gunakan **Global Pooled Pixel-Level AUPR** (menggabungkan seluruh piksel $27$ citra uji, identik dengan protokol resmi ISBI 2018) sebagai metrik utama, lalu uji signifikansi antar-varian menggunakan ***Paired Image-Level Cluster Bootstrap* ($B = 5.000$)** untuk menghasilkan $95\%$ CI dan *p-value* dua sisi (koreksi Holm). Uji Wilcoxon hanya dipakai pada metrik per-citra (Dice/F1) khusus himpunan citra dengan lesi hadir ($n_{\text{present}}$). |
| **5 (Berat)** | **Risiko Penurunan Skor Citra Bersih pada *Bilateral Filter* Statis** | *"Penapisan bilateral secara buta pada citra bersih dapat ikut menghaluskan bintik mikroaneurisma berdiameter $3$--$4$ piksel dan menurunkan AUPR MA pada kondisi ideal."* | Terapkan ***Noise-Adaptive Gating*** berbasis **Immerkaer Fast Noise Variance Estimator** (estimasi derau buta dan deterministik di dalam FOV, waktu $< 2\text{ ms}$ di CPU, bebas kebocoran data). Filter bilateral hanya aktif otomatis apabila $\hat{\sigma}_{\text{noise}} > \tau$ (ambang $\tau$ dikalibrasi khusus pada $11$ citra validasi). |
| **6 (Penting)** | **Ketidaksinkronan Kode NB-00 vs Blueprint & Risiko Augmentasi Fotometrik** | (a) Blueprint menulis `p0..p5` dan urutan `['EX','SE','HE','MA']`, sedangkan NB-00 memakai `v0..v3_bg` dan urutan `['MA','HE','EX','SE']`. (b) *Brightness/contrast jitter* tidak boleh diterapkan pada citra *Top-Hat* ter-cache karena secara fisik merusak makna kanal morfologi. | Kunci satu standar tunggal di seluruh kode dan naskah: nama varian **`v0_rgb` s.d. `v3_hybrid_bg`**, urutan kanal tetap **`[MA, HE, EX, SE]`**, dan batasi augmentasi pada *cache* morfologi hanya pada **augmentasi geometris** (*flip*, rotasi $90^\circ$, *shift-scale-rotate*). Selain itu, hapus *cache* $2048 \times 2048$ karena Varian B kini sejajar penuh di $1024 \times 1024$ (menghemat $\approx 180\text{ MB}$ disk). |
| **7 (Khusus JIIM)** | **DDR Masih Berstatus Opsional & Absennya Benchmark CPU/ONNX serta Kalibrasi Klinis** | *"JIIM memprioritaskan validasi eksternal lintas institusi dan kesiapan implementasi informatika klinis. Pengukuran latensi hanya pada GPU server T4 tidak membuktikan kelayakan perangkat tepi/klinik pratama."* | Jadikan **validasi eksternal *zero-shot* DDR ($225$ citra uji resmi) berstatus WAJIB**, tambahkan ***benchmark* inferensi CPU-only (`batch_size=1`) melalui ONNX Runtime**, serta laporkan **kalibrasi probabilitas (*Expected Calibration Error* / ECE dan Brier Score)** guna menilai keandalan peta risiko di alur kerja dokter mata. |

---

# BAGIAN 3. Positioning Revisi Major (Opsi 2+) dan *Contribution to Knowledge*

Redaksi *Journal of Imaging Informatics in Medicine* (JIIM) secara eksplisit memprioritaskan studi yang melaporkan **validasi ketat, analisis kegagalan, serta pertimbangan implementasi informatika klinis** dibandingkan sekadar usulan blok konvolusi baru tanpa bukti lapangan. Dengan demikian, riset ini diposisikan sebagai **Controlled Empirical Benchmark and Clinical Deployment Validation Study** dengan empat ***Contribution to Knowledge*** yang terisolasi bersih:

1. **Disentanglement Kausal Dekopling Tugas vs Kapasitas Setara vs *Gradient Surgery*:** Membandingkan secara adil tiga paradigma berkapasitas setara ($\approx 65\text{ M}$ parameter), yaitu *deep unified* (**A-Cap / ResNet152**), *spatially aligned heterogeneous dual-encoder* (**Varian B**), dan *group-decoupled* (**Varian C**), bersama *baseline* (**Varian A**), proyeksi gradien algoritmik (**A-PCGrad**), dan isolasi penuh (**Varian D**), disertai pengukuran langsung matriks *gradient cosine similarity* $4 \times 4$.
2. **Evaluasi *Spatially Aligned Heterogeneous Dual-Encoder* Tanpa Ketergantungan *Ground Truth*:** Menguji apakah menyematkan prapemrosesan morfologi berbeda per cabang (terang vs gelap) pada satu jaringan terpadu mampu menyaingi pemisahan fisik dua model pada anggaran parameter yang identik.
3. ***Noise-Adaptive Bilateral-Guided Morphological Top-Hat*:** Mengatasi kerentanan kronis transformasi *Top-Hat* terhadap derau sensor kamera ($\sigma = 25$) tanpa mengorbankan ketajaman lesi mikro pada citra bersih melalui *blind noise estimation gating* (Immerkaer).
4. **Peta *Pareto Frontier* Klinis (GPU & CPU/ONNX), Kalibrasi Probabilitas, dan Validasi Eksternal Wajib DDR:** Menyediakan panduan arsitektural berbasis bukti yang dapat langsung diadopsi pada sistem tele-oftalmologi klinik pratama (CPU/ONNX) maupun server rumah sakit mata rujukan (GPU), tervalidasi lintas negara dan kamera (*zero-shot* DDR).

---

# BAGIAN 4. *Research Problem* dan *Research Questions* (RQ) Terukur

### 4.1 *Research Problem* (Berbasis Kelemahan Terukur Metode SOTA)

1. **Ambiguitas Kausal pada Mitigasi Konflik Gradien Multi-Lesi:** Model segmentasi multi-lesi terpadu mengalami supresi gradien pada lesi minoritas (MA dan SE) akibat disparitas skala dan kontras optik. Namun, literatur SOTA mengubah arsitektur, kapasitas parameter, dan skema pemisahan secara bersamaan, sehingga kontribusi murni dari dekopling tugas dibandingkan penambahan kapasitas setara atau *gradient surgery* (PCGrad) belum pernah diisolasi secara terkontrol.
2. **Ketiadaan Bukti Efisiensi Implementasi Klinis dan Kalibrasi pada Perangkat Nyata:** Sebagian besar publikasi SOTA hanya melaporkan akurasi pada citra uji bersih dan perangkat keras GPU berdaya tinggi, tanpa memetakan kurva *Pareto* pada latensi CPU/ONNX klinis, konsumsi memori, maupun kualitas kalibrasi probabilitas keluaran.
3. **Kerapuhan Fitur Morfologi terhadap Derau Sensor dan *Domain Shift* Lintas Institusi:** Prapemrosesan morfologi *Top-Hat* standar mengalami amplifikasi derau parah pada kondisi sensor berkualitas rendah, sementara daya generalisasi *zero-shot* dari berbagai paradigma dekopling tugas pada dataset eksternal dengan populasi dan kamera berbeda masih jarang diuji secara sistematis.

### 4.2 *Research Questions* (Evaluatif, Terukur, & Terpetakan 1-ke-1)

* **RQ1 (Kausalitas Dekopling Tugas vs Kapasitas vs *Gradient Surgery*):** Seberapa besar peningkatan AUPR per lesi (MA, HE, EX, SE) dan $\text{mAUPR}_{\text{4-lesi}}$ pada resolusi evaluasi asli yang dihasilkan oleh dekopling tugas bertingkat (Varian A hingga D) dibandingkan kontrol kapasitas setara (Varian A-Cap) dan proyeksi gradien algoritmik (Varian A-PCGrad), serta sejauh mana hal tersebut berkorelasi dengan berkurangnya konflik gradien negatif pada *shared encoder*?
* **RQ2 (Efisiensi *Pareto* Klinis pada GPU dan CPU/ONNX):** Pada titik spektrum manakah tercapai batas *Pareto* optimal antara akurasi segmentasi ($\text{mAUPR}_{\text{4-lesi}}$), kualitas kalibrasi probabilitas (ECE), dan beban komputasi (parameter, GFLOPs, puncak VRAM, serta latensi inferensi pada GPU T4 dan CPU/ONNX Runtime)?
* **RQ3 (Efektivitas *Noise-Adaptive Bilateral-Guided Top-Hat*):** Apakah prapemrosesan *pseudo-RGB* berbasis *Noise-Adaptive Bilateral Top-Hat* meningkatkan skor AUPR pada citra bersih maupun retensi performa di bawah derau Gaussian ($\sigma = 25$) secara signifikan secara statistik dibandingkan citra RGB, CLAHE saja, dan *Top-Hat* konvensional?
* **RQ4 (Ketahanan Fisik & Generalisasi Lintas Institusi DDR):** Seberapa besar perbedaan ketahanan seluruh paradigma terhadap empat gangguan citra klinis (blur, kontras, kompresi JPEG, derau Gaussian) serta performa generalisasi *zero-shot* ketika dievaluasi tanpa pelatihan ulang pada $225$ citra uji resmi dataset eksternal DDR?

---

# BAGIAN 5. Protokol Dataset, Evaluasi Resolusi Native, dan Validasi Eksternal Wajib (DDR)

### 5.1 Dataset Utama: IDRiD (Evaluasi 4 Lesi Patologis pada Resolusi Asli)

* **Path Input Kaggle:** `/kaggle/input/datasets/muhammadhabibna/data-risetlab/dataset` (`1. Original Images` dan `2. All Segmentation Groundtruths`).
* **Urutan Kelas Terkunci (Konsisten dengan NB-00):** `LESION_CLASSES = ["MA", "HE", "EX", "SE"]` ($C = 4$). Masker `OD` disimpan terpisah (`mask_od`) hanya untuk ablasi opsional konflik struktur makro pada Varian A dan tidak pernah dimasukkan ke perhitungan $\text{mAUPR}_{\text{4-lesi}}$.
* **Pembagian Data Terkunci (`splits_idrid_locked.json`):** $54$ citra pengembangan dibagi secara terstratifikasi multi-label menjadi $43$ citra latih dan $11$ citra validasi (serta tersimpan indeks $5$-fold CV), sedangkan $27$ citra uji resmi dijaga steril hingga pengujian akhir. Pelatihan diulang pada $3$ *random seeds* (`42, 123, 2026`) untuk mengukur variansi optimasi secara objektif.
* **Protokol Evaluasi Resolusi Native (Kritis untuk Standar Q1):** Selama pelatihan dan validasi, model beroperasi pada citra hasil *FOV circular tight square crop* berukuran $1024 \times 1024$. Pada **tahap pengujian akhir ($27$ citra uji IDRiD)**, peta probabilitas keluaran berukuran $1024 \times 1024$ diubah ukurannya kembali ke dimensi kotak FOV asal menggunakan interpolasi bilinear dan ditempatkan tepat pada koordinat $(x_1, y_1, x_2, y_2)$ di atas kanvas nol berukuran asli **$4288 \times 2848$ piksel**, lalu dibandingkan terhadap **masker *ground truth* mentah resolusi asli** untuk menghitung *Global Pooled AUPR*. Protokol ini menjamin kesetaraan $100\%$ (*apple-to-apple*) dengan pemenang ISBI 2018 dan seluruh literatur SOTA.

### 5.2 Dataset Validasi Eksternal Wajib (*Zero-Shot*): DDR

* **Status:** **WAJIB** untuk memenuhi standar validasi lintas institusi Springer JIIM (Q1).
* **Komposisi:** *Official Test Set* dari dataset DDR (*lesion segmentation*, Li et al., 2019) sebanyak **$225$ citra fundus** dari beragam pusat layanan kesehatan di Tiongkok dengan $4$ kelas lesi yang identik (`MA`, `HE`, `EX`, `SE`).
* **Protokol:** Model terlatih IDRiD (tanpa *fine-tuning* maupun adaptasi domain) diuji secara *zero-shot* pada ke-$225$ citra uji DDR menggunakan alur FOV crop, *Noise-Adaptive Preprocessing*, inferensi $1024 \times 1024$, lalu *un-crop* kembali ke resolusi asli tiap citra DDR untuk penghitungan *Global Pooled AUPR*.

---

# BAGIAN 6. Rancangan Ulang Spektrum Varian (A sampai D + Kontrol Kapasitas Setara & PCGrad)

Seluruh varian disusun secara linier dari yang paling terpadu (**Varian A**) hingga yang paling terpisah (**Varian D**). Tiga paradigma tengah (**A-Cap**, **Varian B**, dan **Varian C**) memiliki **anggaran parameter hampir identik ($\approx 65$--$67\text{ M}$)** sehingga memungkinkan isolasi hipotesis kausal yang sangat ketat:

```text
[SPEKTRUM DEKOPLING TUGAS LINIER + KONTROL KAPASITAS SETARA & ALGORITMIK]

   VARIAN A        A-PCGrad (Algoritmik)    A-Cap (Kontrol Kapasitas)     VARIAN B (Hibrida)       VARIAN C (Kelompok)     VARIAN D (Penuh)
+-------------+   +---------------------+   +-----------------------+   +---------------------+   +-------------------+   +-----------------+
| 1x ResNet50 |   | 1x ResNet50         |   | 1x ResNet152          |   | 2x ResNet50 Encoder |   | 2x ResNet50 UNet  |   | 4x ResNet50 UNet|
| Unified 4K  |   | + Gradient Surgery  |   | Unified 4K            |   | Aligned Dual-Input  |   | Bright (EX,SE)    |   | 1 Binary Model  |
| v3_hybrid   |   | v3_hybrid           |   | v3_hybrid             |   | v2_bright + v1_dark |   | Dark   (MA,HE)    |   | per Lesi (x4)   |
+-------------+   +---------------------+   +-----------------------+   +---------------------+   +-------------------+   +-----------------+
   ~32.5 M               ~32.5 M                    ~67.1 M                    ~65.0 M                  ~65.0 M                ~130.1 M
```

### Tabel Rancangan Lengkap Varian Eksperimen (Standar Penamaan Konsisten dengan NB-00)

| Kode Varian | Nama Paradigma | Jml Model | Backbone | Prapemrosesan Masukan (Noise-Adaptive) | Resolusi | Kanal Output ($K$) | Estimasi Param | Peran Ilmiah dalam Pengujian Hipotesis |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **Varian A** | *Unified Baseline* | $1$ | ResNet50 | `v3_hybrid` (adaptive) | $1024^2$ | $4$ (`MA,HE,EX,SE`) | $\approx 32{,}5\text{ M}$ | Garis dasar terpadu; sumber pencatatan matriks konflik gradien $4 \times 4$ |
| **Varian A-PCGrad** | *Algorithmic Gradient Surgery* | $1$ | ResNet50 | `v3_hybrid` (adaptive) | $1024^2$ | $4$ (`MA,HE,EX,SE`) | $\approx 32{,}5\text{ M}$ | **Kontrol Algoritmik:** Menguji apakah proyeksi gradien pada $1$ model mampu menyamai dekopling arsitektural |
| **Varian A-Cap** | *Capacity-Matched Unified Control* | $1$ | ResNet152 | `v3_hybrid` (adaptive) | $1024^2$ | $4$ (`MA,HE,EX,SE`) | $\approx 67{,}1\text{ M}$ | **Kontrol Kapasitas ($1:1$ dengan B & C):** Menguji apakah sekadar menambah kapasitas parameter tanpa dekopling dapat menyelesaikan konflik gradien |
| **Varian B** | *Aligned Heterogeneous Dual-Encoder* | $1$ | $2 \times$ ResNet50 | Cabang 1: `v2_bright`, Cabang 2: `v1_dark` | $1024^2$ | $4$ (`MA,HE,EX,SE`) | $\approx 65{,}0\text{ M}$ | **Hibrida Internal Sejajar Spasial:** Kedua cabang melihat bidang pandang retina identik $1024^2$ lalu difusi bertingkat via $\text{Conv}_{1\times 1}$; otonom penuh tanpa *sliding window* |
| **Varian C** | *Group-Decoupled (Bright vs Dark)* | $2$ | ResNet50 | Terang: `v2_bright`; Gelap: `v1_dark` / `v3` | $1024^2$ | $2 + 2$ (`EX,SE` & `MA,HE`) | $\approx 65{,}0\text{ M}$ | **Dekopling Menengah:** Kandidat titik *Pareto* paling praktis untuk tele-oftalmologi dan perangkat tepi CPU/ONNX |
| **Varian D** | *Fully Task-Decoupled* | $4$ | ResNet50 | EX,SE: `v2_bright`; HE: `v3_hybrid`; MA: `v1_dark` | $1024^2$ | $1$ per model ($\times 4$) | $\approx 130{,}1\text{ M}$ | **Batas Atas Isolasi Tugas:** Menghilangkan $100\%$ konflik gradien antar-lesi untuk server rumah sakit mata rujukan |

---

# BAGIAN 7. Formulasi Matematis Inti (*Noise-Adaptive Bilateral Top-Hat*, Loss, Konflik Gradien, & PCGrad)

### 7.1 *Noise-Adaptive Bilateral-Guided Morphological Top-Hat*

Untuk mengatasi kolapsnya operasi *Top-Hat* standar pada derau sensor Gaussian ($\sigma = 25$) **tanpa menurunkan ketajaman mikroaneurisma pada citra bersih**, digunakan mekanisme gerbang adaptif buta (*blind noise-adaptive gating*) berbasis **Immerkaer Fast Noise Variance Estimator**:

1. **Estimasi Derau Buta di dalam FOV ($\hat{\sigma}_{\text{noise}}$):**
   Konvolusikan kanal hijau $I_G$ dengan kernel Laplacian-orthogonal Immerkaer $M$:
   $$
   M = \begin{bmatrix} 1 & -2 & 1 \\ -2 & 4 & -2 \\ 1 & -2 & 1 \end{bmatrix}, \quad
   \hat{\sigma}_{\text{noise}} = \sqrt{\frac{\pi}{2}} \cdot \frac{1}{6 \, |\Omega_{\text{FOV}}|} \sum_{(x,y) \in \Omega_{\text{FOV}}} \left| (I_G * M)(x,y) \right|
   $$
   Estimasi ini bersifat deterministik, tidak memerlukan label maupun pelatihan, dan dieksekusi dalam waktu $< 2\text{ ms}$ pada CPU.

2. **Gerbang Adaptif Pra-Penapisan Bilateral:**
   $$
   I_{\text{base}}(x) = \begin{cases}
   \text{BilateralFilter}(I_G; \, d=5, \, \sigma_c=25, \, \sigma_s=25), & \text{jika } \hat{\sigma}_{\text{noise}} > \tau \\
   I_G(x), & \text{jika } \hat{\sigma}_{\text{noise}} \le \tau
   \end{cases}
   $$
   Ambang batas $\tau$ dikalibrasi secara eksklusif pada $11$ citra validasi IDRiD (membandingkan distribusi $\hat{\sigma}_{\text{noise}}$ citra bersih vs citra terdegradasi $\sigma \in \{5, 10, 15, 25\}$) agar bebas kebocoran data uji.

3. **Komponen Morfologi dan Penamaan Varian Terkunci (Sinkron dengan NB-00):**
   Setelah CLAHE ($8 \times 8$, $\text{clipLimit}=2{,}0$) dan transformasi morfologi beradius piringan $r = 15$ ($31 \times 31$ piksel pada $1024 \times 1024$):
   $$
   T_w = I_{\text{CLAHE}} - (I_{\text{CLAHE}} \circ b), \quad T_b = (I_{\text{CLAHE}} \bullet b) - I_{\text{CLAHE}}
   $$
   Delapan varian ter-cache di NB-00: `v0_rgb`, `v0_clahe` ($[I_G, I_{\text{CLAHE}}, I_G]$), `v1_dark` ($[T_b, I_{\text{CLAHE}}, I_{\text{bg}}]$), `v2_bright` ($[T_w, I_{\text{CLAHE}}, I_{\text{bg}}]$), `v3_hybrid` ($[T_b, I_{\text{CLAHE}}, T_w]$), serta pasangan *Bilateral-Guided* (`v1_dark_bg`, `v2_bright_bg`, `v3_hybrid_bg`).

### 7.2 Fungsi Rugi Seragam (*Strict Fair Loss*)

Seluruh varian dilatih menggunakan fungsi rugi identik, yaitu *Combined Focal-Dice Loss* dengan $\alpha = 0{,}25$, $\gamma = 2{,}5$, dan $\epsilon = 10^{-6}$:

$$
\mathcal{L}_c = -\frac{1}{N} \sum_{i=1}^{N} \alpha_t (1 - p_{t,i})^\gamma \log(p_{t,i}) + \left(1 - \frac{2 \sum_{i=1}^{N} y_{i,c} \hat{y}_{i,c} + \epsilon}{\sum_{i=1}^{N} y_{i,c} + \sum_{i=1}^{N} \hat{y}_{i,c} + \epsilon}\right)
$$

### 7.3 Pengukuran Konflik Gradien & Implementasi Aman PCGrad

Pada setiap *epoch* pelatihan Varian A dan Varian A-PCGrad, dicatat vektor gradien parameter lapisan terakhir *shared encoder* ($\theta_{\text{enc}}$) untuk tiap lesi $c \in \{\text{MA}, \text{HE}, \text{EX}, \text{SE}\}$: $\mathbf{g}_c = \nabla_{\theta_{\text{enc}}} \mathcal{L}_c$.
* **Matriks *Gradient Cosine Similarity* ($4 \times 4$):** $S_{ij} = \frac{\mathbf{g}_i \cdot \mathbf{g}_j}{\|\mathbf{g}_i\|_2 \|\mathbf{g}_j\|_2 + \epsilon}$, di mana $S_{ij} < 0$ membuktikan interferensi gradien destruktif.
* **Proyeksi PCGrad (Yu et al., 2020):** Bila $\mathbf{g}_i \cdot \mathbf{g}_j < 0$, maka $\mathbf{g}_i^{\text{PC}} \leftarrow \mathbf{g}_i - \frac{\mathbf{g}_i \cdot \mathbf{g}_j}{\|\mathbf{g}_j\|_2^2 + \epsilon} \mathbf{g}_j$. Perhitungan proyeksi dijalankan dalam presisi FP32 setelah `scaler.unscale_` (dan melewati kelas dengan vektor gradien bernorma nol secara aman apabila suatu *mini-batch* tidak memuat piksel positif lesi langka SE).

---

# BAGIAN 8. Protokol Pelatihan Adil, Statistik Cluster Bootstrap, dan Benchmark Klinis CPU/ONNX

### 8.1 Keadilan Pelatihan & Aturan Augmentasi

* **Konfigurasi Terkunci untuk Semua Varian:** `AdamW` ($\text{lr} = 1 \times 10^{-4}$, $\text{weight\_decay} = 1 \times 10^{-4}$), penjadwal `CosineAnnealingWarmRestarts` ($T_0 = 40$, $\eta_{\min} = 10^{-6}$), anggaran **identik $200$ *epoch*** (*early stopping patience* $= 50$ pada validasi $11$ citra), `batch_size = 2` dengan `gradient_accumulation_steps = 2` (*effective batch size* $= 4$), AMP FP16, diulang pada **$3$ *random seeds*** (`42, 123, 2026`).
* **Aturan Augmentasi Aman untuk Kanal Morfologi:** Karena kanal `v1_dark`, `v2_bright`, dan `v3_hybrid` telah menyandikan respons morfologi *Top-Hat*, augmentasi selama *training* dibatasi secara ketat pada **transformasi geometris** (*horizontal/vertical flip*, rotasi $90^\circ$, dan *shift-scale-rotate* ringan). Perubahan kecerahan atau warna tidak boleh diterapkan di atas citra *Top-Hat* ter-cache.

### 8.2 Validasi Statistik Wajib (Bebas Jebakan *Empty-Mask* `NaN`)

1. **Metrik Utama (*Official ISBI 2018 Protocol*):** *Global Pooled Pixel-Level AUPR* dihitung dengan menggabungkan piksel dari seluruh $27$ citra uji IDRiD pada resolusi asli $4288 \times 2848$ (dan $225$ citra uji DDR pada resolusi asli masing-masing), dilaporkan sebagai `Mean ± SD` lintas $3$ *seeds*.
2. **Uji Signifikansi *Paired Image-Level Cluster Bootstrap* ($B = 5.000$):** Pada setiap iterasi $b \in \{1, \dots, 5000\}$, diambil sampel $N$ citra uji secara acak dengan pengembalian (*resampling* tingkat pasien/citra menggunakan indeks identik bagi kedua model), dihitung *Global Pooled AUPR* masing-masing, lalu dihitung selisih $\Delta_b$. Dari distribusi $\{\Delta_b\}$ diperoleh **$95\%$ Confidence Interval** serta ***two-sided bootstrap p-value*** dengan koreksi **Holm-Bonferroni** ($\alpha = 0{,}05$). Metode ini $100\%$ kebal terhadap masalah citra tanpa lesi SE (`NaN`).
3. **Metrik Sekunder & Kalibrasi Klinis (Khusus JIIM):**
   * Dice / F1-Score, IoU, Sensitivity, dan Precision (ambang optimal validasi + ambang standar $0{,}5$). Uji Friedman dan Wilcoxon berpasangan diterapkan hanya pada citra dengan lesi hadir ($n_{\text{present}}$).
   * **Kalibrasi Probabilitas:** *Expected Calibration Error* (ECE) dan *Brier Score* di dalam FOV untuk memastikan probabilitas keluaran dapat dipercaya secara klinis.

### 8.3 Benchmark Implementasi Informatika Klinis (GPU T4 & CPU ONNX Runtime)

Setiap varian diaudit secara otomatis melalui satu skrip *profiler* tunggal yang mencatat:
* Jumlah parameter aktual (`sum(p.numel())` dalam juta) dan ukuran berkas bobot FP32 serta FP16 (MB).
* Kompleksitas teoretis **GFLOPs** pada input $1024 \times 1024$ (`thop` / `fvcore`).
* **Latensi GPU (Tesla T4, `batch_size=1`, FP16)** dan **Puncak VRAM (GB)**.
* **Latensi CPU Klinis (`batch_size=1`, ONNX Runtime FP32 pada 4 vCPU)** serta puncak RAM sistem (GB) untuk membuktikan kelayakan penerapan di klinik pratama atau perangkat *point-of-care* tanpa GPU.

---

# BAGIAN 9. Peta Eksekusi Modular per Notebook dan Anggaran Kuota Kaggle T4 $\times 2$

Dengan mengandalkan dua kartu Tesla T4 secara paralel (`cuda:0` dan `cuda:1` melalui `multiprocessing`) serta AMP FP16, seluruh rangkaian eksperimen Q1 dirancang muat dalam **$1$ minggu kuota gratis Kaggle ($\approx 30$ jam GPU)**:

| Notebook | Tugas Utama | Strategi Paralel T4 $\times 2$ | Estimasi Durasi | Output Aset Permanen (`/kaggle/working`) |
| :--- | :--- | :--- | :---: | :--- |
| **NB-00** | *Cache* IDRiD ($1024^2$, $8$ varian morfologi, *splits* terkunci) + **Cache Wajib DDR ($225$ citra uji)** + Kalibrasi *Immerkaer Noise Estimator* + Audit preservasi MA & figur $300$ DPI | **CPU-Only** ($0$ jam kuota GPU) | $\approx 20$ menit (CPU) | Kaggle Dataset privat `idrid-ddr-nb00-cache` + `preprocessing_utils.py` |
| **NB-01** | **Tahap 0 & Ablasi Prapemrosesan:** Kalibrasi adil *backbone* (ResNet34 vs ResNet50 vs EfficientNet-B0) + **Ablasi `v0_rgb` vs `v0_clahe` vs `v3_hybrid` vs `v3_hybrid_bg` vs *Noise-Adaptive*** pada kondisi bersih & derau $\sigma = 25$ | `cuda:0` & `cuda:1` paralel | $\approx 2{,}5$ jam GPU | Tabel Tahap 0, Tabel Ablasi Prapemrosesan, & kalibrasi ambang $\tau$ |
| **NB-02** | **Varian A (*Unified* ResNet50) & Varian A-Cap (*Capacity-Matched* ResNet152):** $200$ *epoch* $\times 3$ *seeds* + Pencatatan Matriks Konflik Gradien $4 \times 4$ | GPU 0: Varian A; GPU 1: Varian A-Cap | $\approx 4{,}0$ jam GPU | Bobot FP16, prediksi native `.npz`, log konflik gradien |
| **NB-03** | **Varian A-PCGrad (*Gradient Surgery*):** $200$ *epoch* $\times 3$ *seeds* + Log konflik gradien pasca-proyeksi | GPU 0: Seed $42, 123$; GPU 1: Seed $2026$ | $\approx 3{,}0$ jam GPU | Bobot FP16, prediksi native `.npz`, bukti penurunan konflik gradien |
| **NB-04** | **Varian B (*Spatially Aligned Heterogeneous Dual-Encoder*):** $200$ *epoch* $\times 3$ *seeds* (Cabang 1 `v2_bright`, Cabang 2 `v1_dark`, fusi $\text{Conv}_{1\times 1}$ di $1024^2$) | GPU 0: Seed $42, 123$; GPU 1: Seed $2026$ | $\approx 3{,}0$ jam GPU | Bobot FP16, prediksi native `.npz` (100% otonom) |
| **NB-05** | **Varian C (*Group-Decoupled*: Terang vs Gelap):** $2$ model spesialis ($200$ *epoch* $\times 3$ *seeds*) | GPU 0: Model Terang; GPU 1: Model Gelap | $\approx 3{,}5$ jam GPU | Bobot $2$ model $\times 3$ *seeds*, prediksi native `.npz` |
| **NB-06** | **Varian D (*Fully Task-Decoupled*: 4 Spesialis):** $4$ model biner independen ($200$ *epoch* $\times 3$ *seeds*) | Sesi 1: EX & SE; Sesi 2: HE & MA | $\approx 6{,}0$ jam GPU | Bobot $4$ model $\times 3$ *seeds*, prediksi native `.npz` |
| **NB-07** | **Uji Ketahanan ($4$ Gangguan) + Validasi Eksternal Wajib DDR ($225$ citra) + Benchmark CPU/ONNX Runtime & Kalibrasi ECE** | Paralel inferensi GPU 0 & GPU 1 (+ CPU ONNX) | $\approx 2{,}5$ jam GPU | `robustness_all.json`, `ddr_zeroshot_eval.json`, `onnx_cpu_benchmark.json`, `calibration_ece.json` |
| **NB-08** | **Statistik *Cluster Bootstrap* ($5.000\times$) + *Pareto Frontier* + Visualisasi Kualitatif IDRiD & DDR** | **CPU-Only** | $\approx 25$ menit (CPU) | Tabel LaTeX siap tempel `sn-jnl.cls` & seluruh grafik vektor `.pdf` / $300$ DPI `.png` |
| | **TOTAL ESTIMASI KUOTA GPU** | | **$\approx 24{,}5$ jam GPU** | **Aman di bawah batas kuota mingguan Kaggle ($30$ jam/minggu)** |

---

# BAGIAN 10. Struktur Template Resmi Springer JIIM (`10278`) dan Daftar Periksa *Submission*

### 10.1 Aturan Teknis & Format *Journal of Imaging Informatics in Medicine* (JIIM)

1. **Kelas Dokumen LaTeX:** Paket resmi Springer Nature (`\documentclass[pdflatex,sn-vancouver-num]{sn-jnl}`) dengan sitasi bernomor Vancouver dalam kurung siku `[1]`, `[2, 3]`.
2. ***Double-Anonymous Peer Review*:**
   * **File 1 (`Title_Page.pdf` / `.tex`):** Judul, nama lengkap seluruh penulis tanpa gelar (Muhammad Habib Nur Aiman, Ulfa Siti Nuraini, Hasanuddin Al-Habib), afiliasi (`Universitas Negeri Surabaya, Surabaya, Indonesia`), alamat surel, **ORCID iD** tiap penulis, penanda *Corresponding Author*, *Acknowledgements*, dan *Statements & Declarations* beridentitas.
   * **File 2 (`Blinded_Manuscript.pdf` / `.tex`):** Bebas penuh dari nama penulis, institusi, maupun tautan repositori pribadi.
3. **Judul, Abstrak, dan Kata Kunci:**
   * **Judul Final (Bahasa Inggris, tanpa tanda titik dua):**
     *Controlled Benchmarking of Task-Decoupled U-Net Paradigms and Gradient Surgery for Accurate, Efficient, and Robust Retinal Multi-Lesion Segmentation*
   * **Jenis Artikel:** `Original Paper` (dipertimbangkan untuk *Ongoing Collection: Ophthalmology*).
   * **Abstrak:** *Unstructured Abstract*, maksimal **$250$ kata** (target $200$--$230$ kata), tanpa sitasi.
   * **Kata Kunci:** $4$--$6$ istilah indeks (*Diabetic retinopathy; Multi-lesion segmentation; Task decoupling; Gradient competition; Pareto frontier; Tele-ophthalmology*).
4. **Struktur IMRaD Lengkap:**
   * `1. Introduction` (Kelemahan SOTA terukur + $4$ RQ evaluatif + $4$ kontribusi)
   * `2. Materials and Methods` (IDRiD + DDR wajib, FOV crop & evaluasi resolusi native, *Noise-Adaptive Bilateral Top-Hat*, spektrum Varian A/A-PCGrad/A-Cap/B/C/D + diagram TikZ, *Combined Focal-Dice*, konflik gradien & PCGrad, protokol pelatihan $3$ *seeds*, *benchmark* GPU & CPU/ONNX, kalibrasi ECE, dan *Paired Cluster Bootstrap*)
   * `3. Results` (3.1 Tahap 0 & Ablasi Prapemrosesan; 3.2 Performa Native IDRiD + $95\%$ CI & Bootstrap-Holm; 3.3 Konflik Gradien & PCGrad vs Dekopling; 3.4 *Pareto Frontier* GPU & CPU/ONNX + ECE; 3.5 Ketahanan Fisik & *Noise-Adaptive Gating*; 3.6 Validasi Eksternal *Zero-Shot* DDR & Inspeksi Kualitatif)
   * `4. Discussion` (4.1 Dekopling vs Kapasitas Setara vs *Gradient Surgery*; 4.2 Komparasi *Apple-to-Apple* SOTA; 4.3 Implikasi Implementasi Informatika Klinis & Tele-Oftalmologi; 4.4 *Limitations* & *Future Work*)
   * `5. Conclusion` (Jawaban lugas $1$-ke-$1$ atas RQ1 sampai RQ4)
5. **Lampiran Wajib:** *Statements & Declarations* (*Funding*, *Competing Interests*, *Author Contributions* berbasis CRediT, *Ethics Approval* untuk data publik anonim IDRiD & DDR, *Data/Code Availability*) serta *Cover Letter* ($\le 1$ halaman).

### 10.2 Daftar Periksa Akhir Pra-Eksekusi & Pra-Submission

* [ ] **Sinkronisasi NB-00 v3:** NB-00 telah diperbarui agar mendukung *un-crop* resolusi native ($4288 \times 2848$), fungsi blind *Immerkaer Noise Estimator* (`noise_adaptive`), penghapusan *cache* $2048^2$ yang tidak diperlukan, serta kewajiban *caching* $225$ citra uji DDR.
* [ ] **Keadilan Kontrol $100\%$:** Varian A, A-PCGrad, A-Cap (ResNet152 $\approx 67{,}1\text{ M}$), Varian B (Aligned Dual-Encoder $\approx 65{,}0\text{ M}$), Varian C ($\approx 65{,}0\text{ M}$), dan Varian D ($\approx 130{,}1\text{ M}$) dilatih dengan resolusi, *loss*, *optimizer*, *scheduler*, augmentasi geometris, dan $200$ *epoch* yang identik.
* [ ] **Evaluasi Native *Apple-to-Apple*:** Seluruh skor AUPR akhir dihitung pada resolusi asli ($4288 \times 2848$ untuk IDRiD; resolusi asli untuk DDR) menggunakan *Global Pooled AUPR*.
* [ ] **Statistik Tanpa Cacat:** Dilaporkan `Mean ± SD` ($3$ *seeds*), $95\%$ CI via *Paired Image-Level Cluster Bootstrap* ($5.000$ iterasi), dan *p-value* Holm-Bonferroni tanpa kesalahan *empty-mask* `NaN`.
* [ ] **Kesiapan Klinis JIIM:** Profil GFLOPs, parameter, VRAM, latensi GPU T4, **latensi CPU/ONNX Runtime**, serta **kalibrasi probabilitas (ECE)** terdokumentasi penuh.