# Industrial Hardware Component & Tool Recognition

**Multi-Paradigm Object Detection & Self-Supervised Representation Learning Benchmark**  
*Technical validation codebase accompanying a submitted **Scientific Data** (Nature Portfolio) manuscript*

[![Manuscript Status](https://img.shields.io/badge/Scientific%20Data-Under%20Review-informational.svg)](#citation)
[![Dataset DOI](https://img.shields.io/badge/Mendeley%20Data%20DOI-10.17632%2Fgmjkzdxhc6.2-blue.svg)](https://doi.org/10.17632/gmjkzdxhc6.2)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLOv8%20%7C%2011%20%7C%2012%20%7C%2026-0055ff.svg)](https://docs.ultralytics.com/)
[![RF-DETR](https://img.shields.io/badge/Transformer-RF--DETR--Small-7c3aed.svg)](https://github.com/roboflow/rf-detr)
[![DINOv2](https://img.shields.io/badge/Self--Supervised-DINOv2%20ViT-059669.svg)](https://github.com/facebookresearch/dinov2)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](#license)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

---

## Executive Summary

Automated visual inspection, workshop inventory tracking, and robotic tool manipulation require fine-grained object detectors capable of separating visually similar metallic hardware under real-world lighting and clutter. This repository provides the complete, reproducible technical validation pipeline for a **24-class industrial hardware and hand-tool dataset** publicly archived on Mendeley Data.

### Key Highlights
- **Multi-Paradigm Evaluation:** End-to-end benchmarking across **four generations of single-stage YOLO detectors** (YOLOv8s, YOLO11s, YOLOv12s, YOLO26s), an **end-to-end detection transformer** (RF-DETR-Small), and a **label-free self-supervised foundation model audit** (Meta DINOv2 ViT-S/14 & ViT-B/14).
- **Strong Localization & Real-Time Efficiency:** **YOLO11s** achieves the highest strict localization accuracy at **0.9180 mAP@0.5:0.95** (0.9841 mAP@0.5, 0.9790 precision, 0.9742 recall) with **9.42M parameters** and **9.2 ms/image** inference latency on an NVIDIA Tesla T4 GPU.
- **Transformer Baseline Comparison:** **RF-DETR-Small** (31.87M parameters) reaches the highest coarse detection score at **0.988 mAP@0.5** and **0.913 mAP@0.5:0.95**, demonstrating a clear accuracy–compute trade-off against compact convolutional/hybrid YOLO detectors.
- **Public Multi-Device Benchmark Dataset:** **4,633 raw** workshop images captured across three distinct smartphone camera sensors and **12,481 benchmark images** (14,161 COCO-format bounding-box instances) across **24 fine-grained categories** (DOI: [10.17632/gmjkzdxhc6.2](https://doi.org/10.17632/gmjkzdxhc6.2)).
- **Reproducible Research Engineering:** Deterministic seeding (`SEED=42`), automatic checkpoint resumption, per-class AP extraction, confusion matrices, PR/F1 curves, and 600-DPI publication-ready figure export.

---

## Author Role & Research Contributions

- **Author:** **Md Shakib Al Islam** ([`@Arko23`](https://github.com/Arko23)) — **Co-First Author & Contributing Author**
- **Manuscript:** *"A Large-Scale, Fine-Grained Image Dataset for Industrial Hardware Component and Tool Recognition"* — Submitted / Under Review at *Scientific Data* (Nature Portfolio).
- **Primary Technical Ownership:**
  - Designed, executed, and standardized the **supervised object detection benchmark suite** (`YOLOv8s`, `YOLO11s`, `YOLO12s`, `YOLO26s`) under a controlled 50-epoch training and validation/test evaluation protocol.
  - Built automated experiment artifact pipelines for checkpoint recovery, parameter/GFLOPs profiling, latency benchmarking, per-class AP reporting, and publication-ready diagnostic plots (confusion matrices, P/R/PR/F1 curves).
  - Performed cross-generation comparative analysis of accuracy, model complexity, and inference speed for industrial deployment feasibility.
- **Collaboration & Attribution:** This repository is a clean, self-contained portfolio presentation of the full research team's technical validation notebooks (archived alongside co-authors Mark Protik Mondol, Yazed B. Alsaawy, Tanvir Hossain, Abu Sayed Rabbi, and Md Motaharul Islam; official team archive: [`mark-0polo/ML-CODES`](https://github.com/mark-0polo/ML-CODES)).

---

## Benchmark Results

All supervised models were trained for 50 epochs on an **NVIDIA Tesla T4 (15 GB VRAM)** GPU and evaluated on held-out validation and test splits across all 24 hardware categories.\*

### Supervised Object Detection Comparison

| Model | Architecture Family | Params (Fused) | GFLOPs | Val mAP@0.5 | Val mAP@0.5:0.95 | Test Precision | Test Recall | Test mAP@0.5 | Test mAP@0.5:0.95 | Test Speed (T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11s** | Single-Stage CNN | 9.42M | 21.4 | 0.9783 | **0.9130** | 0.9790 | 0.9742 | 0.9841 | **0.9180** | **9.2 ms/img** |
| **RF-DETR-Small** | End-to-End Transformer | 31.87M | — | **0.984** | 0.910 | — | — | **0.988** | 0.913 | 24.3 img/s *(eval loop)* |
| **YOLOv12s** | Attention-Centric YOLO | **9.24M** | 21.3 | 0.9688 | 0.8908 | **0.9803** | **0.9763** | 0.9822 | 0.9050 | 13.6 ms/img |
| **YOLOv8s** | Single-Stage CNN | 11.13M | 28.5 | 0.9775 | 0.8976 | 0.9704 | **0.9763** | 0.9836 | 0.9016 | 9.4 ms/img |
| **YOLO26s** | Modern YOLO | 9.47M | **20.6** | 0.9654 | 0.8813 | 0.9675 | 0.9681 | 0.9750 | 0.8906 | 11.5 ms/img |

*\*Note on Evaluation Split & Versioning:* The logged notebook metrics above reflect the 24-class technical validation split (1,006 validation / 1,004 test images; 1,103 val / 1,098 test instances). YOLO models were evaluated at `640×640` via Ultralytics; RF-DETR-Small was trained at `512×512` with EMA weights and early stopping, and evaluated via COCO `supervision` `MeanAveragePrecision` (`maxDets=100`; Test AP@0.75 = `0.971`, AR@500 = `0.947`). The latest Mendeley Data V2 release (`10.17632/gmjkzdxhc6.2`) expands the dataset to 12,481 benchmark images across the same 24 categories.

### Key Engineering & Analytical Findings
1. **Optimal Accuracy–Latency Frontier:** **YOLO11s** outperforms both older (`YOLOv8s`, +1.65 pts mAP@0.5:0.95) and newer (`YOLOv12s`, `YOLO26s`) YOLO variants on strict COCO localization while running at **9.2 ms/image** (~108 FPS raw forward inference) with only 9.42M parameters—making it the strongest candidate for edge or factory-floor deployment.
2. **Transformer vs. Convolutional Trade-Off:** **RF-DETR-Small** leads on coarse detection (**0.988 mAP@0.5**) and large-object precision (`AP_large = 0.921`), whereas **YOLO11s** edges ahead on strict box alignment (**0.918 vs. 0.913 mAP@0.5:0.95**) at **3.4× fewer parameters** and substantially lower inference latency.
3. **Fine-Grained Error Analysis (YOLO11s Test Split):**
   - **High-Separability Tools:** Distinct geometric profiles—including closely related plier subtypes—achieve strong AP@0.5:0.95: *Cutting Pliers* (`0.982`), *Claw Hammer* (`0.972`), *Scissors* (`0.962`), *Needle-Nose Pliers* (`0.960`), *PTFE Thread Seal Tape* (`0.959`), and *Vernier Calipers* (`0.952`).
   - **Hardest Categories:** Small metallic fasteners and subtle tip-geometry pairs remain the primary error modes: *Tape Measure* (`0.825`), *Screw* (`0.834`), *Nail* (`0.852`), *Nut* (`0.860`), *Bolt* (`0.877`), and *Flathead vs. Phillips Screwdrivers* (`0.884` vs. `0.899`).

<details>
<summary><strong>Full 24-Class Per-Category Test Breakdown (YOLO11s — Click to Expand)</strong></summary>

| Category | Test Images | Instances | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cutting Pliers | 50 | 52 | 0.962 | 0.982 | 0.995 | 0.982 |
| Claw Hammer | 36 | 36 | 0.988 | 1.000 | 0.995 | 0.972 |
| Scissors | 43 | 43 | 0.996 | 0.953 | 0.976 | 0.962 |
| Needle-Nose Pliers | 46 | 49 | 0.980 | 1.000 | 0.992 | 0.960 |
| PTFE Thread Seal Tape | 48 | 48 | 1.000 | 1.000 | 0.995 | 0.959 |
| Brush | 42 | 43 | 1.000 | 1.000 | 0.995 | 0.955 |
| Vernier Calipers | 44 | 44 | 1.000 | 0.983 | 0.995 | 0.952 |
| Allen Key Set | 46 | 46 | 1.000 | 0.989 | 0.995 | 0.951 |
| Adjustable Wrench | 28 | 33 | 0.971 | 1.000 | 0.995 | 0.947 |
| Hand Saw | 47 | 47 | 1.000 | 0.979 | 0.989 | 0.944 |
| Steel Ruler | 51 | 51 | 0.992 | 1.000 | 0.995 | 0.938 |
| Knife | 44 | 44 | 0.997 | 1.000 | 0.995 | 0.929 |
| Non Adjustable Wrench | 39 | 42 | 0.982 | 0.976 | 0.987 | 0.924 |
| Regular Pliers | 43 | 47 | 0.956 | 0.924 | 0.971 | 0.920 |
| Utility Cutter | 47 | 51 | 0.990 | 0.902 | 0.960 | 0.911 |
| Phillips Screwdriver | 56 | 56 | 0.972 | 0.946 | 0.972 | 0.899 |
| Allen Key | 34 | 43 | 0.969 | 0.977 | 0.987 | 0.898 |
| Voltage Tester | 53 | 53 | 1.000 | 0.973 | 0.990 | 0.898 |
| Flathead Screwdriver | 52 | 52 | 0.941 | 0.915 | 0.947 | 0.884 |
| Bolt | 33 | 40 | 0.923 | 1.000 | 0.979 | 0.877 |
| Nut | 33 | 34 | 0.971 | 1.000 | 0.995 | 0.860 |
| Nail | 44 | 52 | 0.981 | 0.981 | 0.985 | 0.852 |
| Screw | 45 | 47 | 0.978 | 0.945 | 0.976 | 0.834 |
| Tape Measure | 43 | 45 | 0.948 | 0.956 | 0.958 | 0.825 |
| **Overall (All 24 Classes)** | **1,004** | **1,098** | **0.979** | **0.974** | **0.984** | **0.918** |

</details>

---

## Dataset Overview & Access

The complete dataset is publicly archived on **Mendeley Data** under **CC BY 4.0**:

- **DOI:** [10.17632/gmjkzdxhc6.2](https://doi.org/10.17632/gmjkzdxhc6.2)
- **Sensor Diversity:** Captured across three distinct smartphone camera modules (**OnePlus Nord CE 4**, **Nothing CMF Phone 2 Pro**, and **Nothing Phone 2**) to capture cross-sensor lighting, lens, and color-profile variation.
- **Release Structure:**
  - `raw/`: **4,633** unaugmented workshop images with COCO-format bounding-box annotations.
  - `augmented/`: **12,481** benchmark images (**10,464** train / **1,004** validation / **1,013** test; **14,161** annotated instances) in COCO JSON format across **24 fine-grained categories**.
- **Fine-Grained Subgroups:** Deliberately includes visually confusable pairs and families—e.g., *Regular / Cutting / Needle-Nose Pliers*, *Flathead / Phillips Screwdrivers*, *Adjustable / Non-Adjustable Wrenches*, *Allen Key / Allen Key Set*, and *Bolt / Nut / Screw / Nail*—to stress-test discriminative localization.

---

## Repository Structure & Validation Pipelines

| Notebook | Model / Method | Validation Role & Protocol |
| :--- | :--- | :--- |
| [`YOLO_V_8s.ipynb`](YOLO_V_8s.ipynb) | Ultralytics **YOLOv8s** | Convolutional detection baseline (`imgsz=640`, `batch=16`, 50 epochs, `seed=42`) |
| [`YOLO_V_11s.ipynb`](YOLO_V_11s.ipynb) | Ultralytics **YOLO11s** | Best strict-mAP single-stage baseline (`imgsz=640`, `batch=16`, 50 epochs, `seed=42`) |
| [`YOLO_V_12s.ipynb`](YOLO_V_12s.ipynb) | Ultralytics **YOLOv12s** | Attention-centric YOLO evaluation (`imgsz=640`, `batch=16`, 50 epochs, `seed=42`) |
| [`YOLO_V_26s.ipynb`](YOLO_V_26s.ipynb) | Ultralytics **YOLO26s** | Compact modern YOLO evaluation (`imgsz=640`, `batch=16`, 50 epochs, `seed=42`) |
| [`RFDETR.ipynb`](RFDETR.ipynb) | **RF-DETR-Small** | End-to-end transformer baseline (`512×512`, `batch=4 × grad_accum=4`, `lr=1e-4`, EMA, early stopping) |
| [`DINOv2_Feature_Clustering.ipynb`](DINOv2_Feature_Clustering.ipynb) | **DINOv2** (`ViT-S/14` & `ViT-B/14`) | Self-supervised separability audit: `518×518` embeddings → PCA (100 dims) → $K=24$ KMeans / MiniBatchKMeans / GMM → Hungarian alignment, internal/external clustering metrics, & UMAP/t-SNE |

### Self-Supervised Feature Separability Audit (`DINOv2_Feature_Clustering.ipynb`)
To verify that class separability is intrinsic to the visual data rather than an artifact of supervised overfitting, the self-supervised notebook implements a label-free representation evaluation pipeline:
1. Extracts frozen CLS-token embeddings from Meta's pretrained **`dinov2_vits14`** and **`dinov2_vitb14`** models (PyTorch Hub, `518×518` RGB inputs) with disk feature caching.
2. Standardizes features and applies **PCA (`n_components=100`)** fit strictly on the training split.
3. Fits fixed-$K$ ($K=24$) **KMeans**, **MiniBatchKMeans**, and **Gaussian Mixture Models (GMM)**, aligning clusters to ground-truth categories via optimal **Hungarian linear sum assignment** (`scipy.optimize.linear_sum_assignment`).
4. Computes external and internal cluster validity metrics (**ARI**, **NMI**, **V-Measure**, **Hungarian Accuracy**, **Macro/Weighted F1**, **Silhouette**, **Davies–Bouldin**, **Calinski–Harabasz**) and exports 600-DPI **UMAP**, **t-SNE**, and confusion-matrix diagnostics.

---

## Reproducibility & Quickstart

### Environment Setup
All notebooks were executed on **Google Colab (NVIDIA Tesla T4 GPU)** with PyTorch + CUDA. Install dependencies matching the pipeline you want to run:

```bash
# Core PyTorch (CUDA 12.x; adjust index URL for your CUDA version)
pip install torch torchvision

# Supervised YOLO detection suite (YOLOv8s, YOLO11s, YOLO12s, YOLO26s)
# Note: YOLOv8s/YOLO11s were logged on ultralytics==8.3.40; YOLOv12s/YOLO26s on ultralytics==8.4.38
pip install ultralytics pandas numpy matplotlib pillow pyyaml

# Transformer detection baseline (RF-DETR-Small)
pip install rfdetr==1.4.2 supervision matplotlib

# Self-supervised DINOv2 feature extraction & clustering suite
pip install scikit-learn scipy seaborn umap-learn tqdm
```

### Running the Experiments
1. **Download the Dataset:** Retrieve and extract the dataset from Mendeley Data ([`10.17632/gmjkzdxhc6.2`](https://doi.org/10.17632/gmjkzdxhc6.2)).
2. **Supervised Object Detection (`YOLO_V_*.ipynb` / `RFDETR.ipynb`):**
   - Open the target notebook in Google Colab or local Jupyter with a CUDA-enabled GPU.
   - Point the dataset path (`data.yaml` for YOLO or `DATASET_PATH` containing COCO `_annotations.coco.json` for RF-DETR) to your extracted dataset directory.
   - Execute all cells to train, evaluate validation and test splits, and export structured tables (`summary_metrics.csv`, `per_class_AP.csv`) and visual figures.
3. **Self-Supervised Representation Audit (`DINOv2_Feature_Clustering.ipynb`):**
   - Set `DATASET_DIR` (containing `logs/labels.csv` and cropped/flat images) and `RESULTS_DIR`.
   - Run all cells to download pretrained DINOv2 checkpoints via PyTorch Hub, extract/cache embeddings, run KMeans/MiniBatchKMeans/GMM clustering, and export all metrics tables and 600-DPI UMAP/t-SNE figures.

---

## Technical Skills & Stack Demonstrated

`Computer Vision` · `Fine-Grained Object Detection` · `Self-Supervised Representation Learning` · `PyTorch` · `Ultralytics YOLO (v8/11/12/26)` · `RF-DETR` · `Meta DINOv2 (ViT)` · `COCO / Supervision Evaluation` · `PCA / KMeans / GMM / Hungarian Matching` · `UMAP / t-SNE` · `Reproducible ML Benchmarking`

---

## Citation

If you use this codebase or dataset in your work, please cite the accompanying manuscript and Mendeley Data archive:

```bibtex
@article{mondol2026hardware,
  title={A Large-Scale, Fine-Grained Image Dataset for Industrial Hardware Component and Tool Recognition},
  author={Mondol, Mark Protik and Islam, Md Shakib Al and Alsaawy, Yazed B. and Hossain, Tanvir and Rabbi, Abu Sayed and Islam, Md Motaharul},
  journal={Scientific Data},
  year={2026},
  note={Under review}
}

@misc{dataset2026mendeley,
  title={Hardware Tools Complete Dataset},
  author={Mondol, Mark and Islam, Md Shakib Al and Hossain, Tanvir and Rabbi, Abu Sayed and Islam, Md Motaharul},
  year={2026},
  publisher={Mendeley Data},
  version={V2},
  doi={10.17632/gmjkzdxhc6.2}
}
```

---

## License

- **Code & Notebooks:** Released under the **MIT License**.
- **Dataset:** Released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.
