# dr-lesion-dual-encoder

Spatially aligned heterogeneous dual-encoder U-Net (`2 x ResNet34`, `v0_rgb` + `v3_hybrid`) and controlled task-decoupling evaluation (`A -> B -> C -> D`) for multi-lesion Diabetic Retinopathy segmentation (`MA`, `HE`, `EX`, `SE`) on **IDRiD** (`4288 x 2848` native evaluation) and zero-shot cross-institutional **DDR** (`N = 225`), including Immerkaer noise-adaptive bilateral-guided top-hat preprocessing and clinical CPU ONNX Runtime profiling.

> **Repository Scope Note:** Heavy binary datasets, model checkpoints (`.pth`), native probability arrays (`.npz`), preprocessed image caches, and `.zip` output archives (~26 GB total), along with superseded draft notebooks/notes, are excluded via `.gitignore`. All 10 final notebooks preserve their executed cell outputs, metrics, and embedded figures so results can be inspected directly on GitHub.

## Final Notebooks (Execution Order)

| Stage | Notebook | Summary Scope |
| :--- | :--- | :--- |
| NB-00 | [`NB00/nb00-preprocessing-cache-idrid-ddr.ipynb`](NB00/nb00-preprocessing-cache-idrid-ddr.ipynb) | Dataset audit (`43 Train / 11 Val / 27 Test`), FOV cropping, native geometry metadata, Immerkaer calibration (`tau = 5.0`), `1024 x 1024` cache generation |
| NB-01 | [`NB01/nb01-backbone-calibration-and-preprocessing-ablati.ipynb`](NB01/nb01-backbone-calibration-and-preprocessing-ablati.ipynb) | Stage-0 backbone calibration (`resnet34` selected), MA collapse recovery loss, controlled preprocessing ablation, Gaussian noise (`sigma = 25`) parity test |
| NB-02 / 03 | [`NB02-03/[FINAL]nb02-unified-capacity-pcgrad-and-gradient-conflict-v35.ipynb`](NB02-03/%5BFINAL%5Dnb02-unified-capacity-pcgrad-and-gradient-conflict-v35.ipynb) | Variant A (`A_Unified_RGB`, `A_Unified_Morph`, `A_Cap_ResNet101`, 4-Task `A_PCGrad`), frozen-BN gradient conflict telemetry (`4 x 4`), paired bootstrap (`B = 5,000`) |
| NB-04 | [`NB-04/nb04-variantb-dual-encoder-v35-run.ipynb`](NB-04/nb04-variantb-dual-encoder-v35-run.ipynb) | Variant B spatially aligned dual-encoder (`B_DualEnc_BrightDark`, `B_DualEnc_RGBMorph`), branch-level conflict telemetry, native evaluation |
| NB-05 | [`NB-05/nb05-variantc-group-decoupled-v35.ipynb`](NB-05/nb05-variantc-group-decoupled-v35.ipynb) | Variant C group-decoupled specialists (Dark `MA, HE` vs. Bright `EX, SE`), cross-polarity conflict elimination (`0.0%`), 4 assemblies |
| NB-06 | [`NB-06/nb06-variantd-fully-decoupled-v35.ipynb`](NB-06/nb06-variantd-fully-decoupled-v35.ipynb) | Variant D fully task-decoupled binary specialists (`D_FullDec_RGB`, `D_FullDec_SpecMorph`, `D_FullDec_ValBest`), Pareto A to D comparison |
| NB-07 | [`NB-07/nb07-robustness-ddr-deployment-v36.ipynb`](NB-07/nb07-robustness-ddr-deployment-v36.ipynb) | Clinical robustness (4 physical degradations), Immerkaer gating, ECE/Brier calibration, GPU T4 FP16 & CPU ONNX Runtime FP32 benchmark |
| NB-07b | [`NB-07/nb07b-ddr-and-specmorph-patch-v37-run.ipynb`](NB-07/nb07b-ddr-and-specmorph-patch-v37-run.ipynb) | Zero-shot external validation on DDR (`N = 225`, all 21 model chains) + DDR paired cluster bootstrap (`B = 5,000`) |
| NB-07c | [`NB-07/nb07c-specmorph-robustness-patch-v38.ipynb`](NB-07/nb07c-specmorph-robustness-patch-v38.ipynb) | `clahe_sub_blur_clip0` parity patch for `D_FullDec_SpecMorph` across clinical degradations (`MAE < 1.0 px`) |
| NB-08 | [`NB-08/nb08-final-statistics-figures-latex-v36.ipynb`](NB-08/nb08-final-statistics-figures-latex-v36.ipynb) | Consolidated paired cluster bootstrap (`B = 5,000`, Holm-Bonferroni), qualitative comparisons, 7 publication figures (PNG/PDF), 6 LaTeX tables |

## Research Blueprint & Stage Analysis Reports (`.md`, Indonesian for Internal Review)

* **Master Blueprint:** [`master_blueprint_revisi_major_idrid_v3_q1_springer_jiim_ready.md`](master_blueprint_revisi_major_idrid_v3_q1_springer_jiim_ready.md)
* **NB-01 Analysis:** [`NB01/nb_01_v3_2_summary_and_technical_analysis.md`](NB01/nb_01_v3_2_summary_and_technical_analysis.md)
* **NB-02 / 03 Analysis:** [`NB02-03/[FINAL]analisis_nb02_v35.md`](NB02-03/%5BFINAL%5Danalisis_nb02_v35.md)
* **NB-04 Analysis:** [`NB-04/analisis_nb04_v35_reviewer_q1.md`](NB-04/analisis_nb04_v35_reviewer_q1.md)
* **NB-05 Analysis:** [`NB-05/analisis_nb05_v35_reviewer_q1.md`](NB-05/analisis_nb05_v35_reviewer_q1.md)
* **NB-07 / 07b / 07c Consolidated Analysis:** [`NB-07/analisis_nb07_v38_final_locked_with_ddr.md`](NB-07/analisis_nb07_v38_final_locked_with_ddr.md)
* **NB-08 Publication Bundle Audit:** [`NB-08/analisis_nb08_v36_final_publication_summary.md`](NB-08/analisis_nb08_v36_final_publication_summary.md)

## Locked Master Results Summary (3 Seeds `[42, 123, 2026]`)

| Paradigm | Params (M) | GFLOPs | IDRiD Clean mAUPR | IDRiD Mean 4-Deg | Noise `sigma=25` (Adap. BG) | Zero-Shot DDR mAUPR (`N=225`) | Clean / Deg ECE (`x 10^-3`) | GPU T4 (ms) | CPU ONNX (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_DualEnc_RGBMorph` | 46.43 | 412.6 | 0.6384 +/- 0.0128 | 0.4095 | 0.2557 | 0.2115 +/- 0.0156 | 3.15 / 16.65 | 52.6 | 1.81 |
| `A_Unified_RGB` | 24.44 | 251.0 | 0.6107 +/- 0.0084 | 0.4093 | 0.2151 | 0.2013 +/- 0.0076 | 3.29 / 8.35 | 34.7 | 1.12 |
| `D_FullDec_SpecMorph` | 97.75 | 1000.2 | 0.6066 +/- 0.0068 | 0.3720 | 0.3047 | 0.1847 +/- 0.0118 | 3.39 / 9.36 | 139.7 | 4.48 |
| `A_Cap_ResNet101` | 51.51 | 496.3 | 0.6056 +/- 0.0114 | 0.3879 | 0.1588 | 0.1768 +/- 0.0157 | 3.47 / 11.29 | 61.9 | 2.25 |
| `A_PCGrad` | 24.44 | 251.0 | 0.6029 +/- 0.0145 | 0.4017 | 0.1812 | 0.1938 +/- 0.0280 | 3.45 / 10.07 | 35.4 | 1.11 |
| `D_FullDec_RGB` | 97.75 | 1000.2 | 0.5983 +/- 0.0117 | 0.3448 | 0.1195 | 0.1823 +/- 0.0169 | 3.56 / 20.79 | 139.2 | 4.53 |
| `C_GroupDec_RGB` | 48.87 | 500.7 | 0.5933 +/- 0.0215 | 0.3727 | 0.1799 | 0.1786 +/- 0.0388 | 3.34 / 10.66 | 70.2 | 2.21 |

*(Compiled from `NB-08` v3.6 consolidated evaluation outputs.)*
