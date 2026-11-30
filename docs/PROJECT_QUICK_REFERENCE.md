# PathoVision AI: Project Quick-Reference Guide

**Major Project — Dept. of Computer Science & Engineering, BIET Davanagere — VTU (2025–2026)**  
**Project Title:** Patch-Based Unimodal Cancer Anomaly Detection in Tissue Images Using Deep Learning Models  
**Application Name:** PathoVision AI  

---

## 1. Quick Project Overview & Objectives

**PathoVision AI** is an end-to-end, clinical-grade decision-support workstation for detecting breast cancer metastases in gigapixel histopathology Whole Slide Images (WSIs).

### Core Objectives
1. **Objective 1 (WSI Ingestion, QC & Patch Extraction):** Automated Level 0 tessellation ($224 \times 224$ px), Otsu tissue segmentation, HSV saturation masking ($\ge 0.20$), and Laplacian focus variance gating ($\ge 20.0$).
2. **Objective 2A (Deep CNN Modeling):** Transfer learning across **EfficientNet-B0** (primary), **DenseNet-121**, **ResNet-50**, and **VGG-16**.
3. **Objective 2B (Targeted Anomaly Probing):** Multi-head linear probes for Ductal Distortion, Cell Density, and Necrosis (Nuclear Atypia quarantined).
4. **Objective 3 (Explainability & Evaluation):** Dual-class Grad-CAM attribution and benchmark evaluation on $N=2,881$ held-out patches.
5. **Objective 4 (Clinical Web Deployment):** Interactive Streamlit workstation (`app.py`), whole-slide heatmap reconstruction, and QuPath GeoJSON export.

---

## 2. Technology Stack & Key Dependencies

- **Language & Runtime:** Python 3.10 / 3.11 (Windows 10/11 64-bit, Linux, macOS).
- **Deep Learning Framework:** PyTorch $\ge 2.0.0$, `torchvision` $\ge 0.15.0$.
- **Digital Pathology:** `openslide-bin` $\ge 4.0.0$, `openslide-python` $\ge 1.3.0$, `tifffile` $\ge 2023.7.0$.
- **Computer Vision:** OpenCV (`opencv-python` $\ge 4.8.0$), Pillow (`PIL` $\ge 10.0.0$).
- **Scientific & Data Computing:** NumPy $\ge 1.24.0$, SciPy $\ge 1.10.0$, Pandas $\ge 2.0.0$, Scikit-learn $\ge 1.3.0$.
- **Web Workstation:** Streamlit $\ge 1.30.0$, Matplotlib $\ge 3.7.0$, Plotly $\ge 5.15.0$.

---

## 3. Verified Dataset & Patch Counts

| Metric / Cohort | Verified Count | Notes |
|---|:---:|---|
| **Total WSI Cohort** | 60 WSIs | 42 Train, 10 Validation, 8 Test (Zero Patient Overlap) |
| **Training Patches** | 14,719 patches | 13,129 Normal, 1,590 Tumor (pos_weight = 8.2572) |
| **Validation Patches** | 2,186 patches | 1,842 Normal, 344 Tumor |
| **Held-Out Test Patches** | **2,881 patches** | **2,563 Normal, 318 Tumor** (Held-out slides) |
| **Quality Control Filtered** | 84 patches | Filtered out during Level 0 QC (Blur / Glass) |
| **Total Manifest Candidates** | 14,803 patches | Exact mathematical reconciliation: $14,719 + 84 = 14,803$ |
| **Pre-Curated Demo Patches** | 10 patches | In `data/demo_test_patches/` (5 Normal from `normal_004`, 5 Tumor from `tumor_005`) |

---

## 4. Key Performance Metrics (Held-Out Test Set $N = 2,881$)

| Architecture | Parameters | Model Size | Accuracy | Sensitivity (Recall) | Specificity | Precision | F1-Score | ROC-AUC | PR-AUC | Speed (FPS) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **EfficientNet-B0** | **4.01 M** | **39.72 MB** | 96.42% | **95.28%** | 96.57% | 77.49% | 85.47% | 0.9875 | **0.9664** | **21.9 FPS** |
| **DenseNet-121** | 6.95 M | 43.68 MB | **97.22%** | 89.94% | **98.13%** | **85.63%** | **87.73%** | **0.9905** | 0.9547 | 7.1 FPS |
| **ResNet-50** | 23.51 M | 204.20 MB | 96.60% | 94.03% | 96.92% | 79.10% | 85.92% | 0.9882 | 0.9595 | 10.2 FPS |
| **VGG-16** | 134.26 M | 1478.31 MB | 96.32% | 94.34% | 96.57% | 77.32% | 84.99% | 0.9830 | 0.9609 | 4.1 FPS |

- **EfficientNet-B0 Confusion Matrix:** $\text{TN}=2475, \text{FP}=88, \text{FN}=15, \text{TP}=303$.
- **Primary Finding:** EfficientNet-B0 provides the highest sensitivity (**95.28%**), minimizing missed cancer foci. DenseNet-121 provides highest specificity (**98.13%**), minimizing false alarms.

---

## 5. Important Files & Folder Directory

```
patch_based_cancer_detection_project/
├── app.py                                    # Streamlit Decision-Support Web Workstation
├── requirements.txt                          # Production dependency specifications
├── .env.example                              # Safe environment variable template
├── data/
│   ├── demo_test_patches/                    # 10 verified test patches (<1 MB) for viva demos
│   ├── dataset_manifest.csv                  # Dataset split manifest
│   └── wsi_registry.csv                      # WSI level resolution and split registry
├── docs/                                     # Complete technical and guide documentation
│   ├── GUIDE_PRESENTATION_AND_DEMO_SCRIPT.md # Master presentation script & 40 Q&As
│   ├── PROJECT_QUICK_REFERENCE.md            # This quick-reference guide
│   └── TEAMMATE_SETUP_GUIDE.md               # Step-by-step teammate setup manual
├── results/                                  # Objective-wise empirical results & figures
├── src/                                      # Core application source modules
│   ├── auth.py                               # PBKDF2 authentication & RBAC
│   ├── wsi_manager.py                        # OpenSlide level-0 tiling engine
│   ├── qc_and_preprocess.py                  # Otsu masking & Laplacian focus gating
│   └── objective_2/
│       ├── model.py                          # 4 CNN backbones (EfficientNet, DenseNet, ResNet, VGG)
│       ├── anomaly_model.py                  # Multi-head anomaly linear probing
│       ├── layered_pipeline.py               # 4-layer unified diagnostic pipeline
│       ├── wsi_live_engine.py                # Whole-slide spatial heatmap & QuPath exporter
│       ├── gradcam.py                        # Multi-architecture dual-class Grad-CAM
│       └── train.py                          # 2-stage transfer learning training script
└── tests/                                    # 74 automated unit & regression tests
```

---

## 6. Verified Execution Commands

### 1. Launch the Clinical Web Workstation
```bash
streamlit run app.py
```
*Access at: `http://localhost:8501`*

### 2. Run Complete Regression Test Discovery (All 74 Tests)
```bash
python -m unittest discover -s tests -p "test_*.py"
```
*Expected: `Ran 74 tests in ~118s ... OK`.*

### 3. Run Pipeline Reliability Suite (19 Tests)
```bash
python tests/test_prediction_reliability.py
```

### 4. Run Core Diagnostic Suite (38 Tests)
```bash
python tests/test_pathovision_suite.py
```

### 5. Run Live Test Set Evaluation Script ($N=2,881$)
```bash
python src/objective_2/evaluate_test.py
```

### 6. Training Commands (Verified against CLI `--help`)
```bash
# EfficientNet-B0 (Primary Model)
python src/objective_2/train.py --arch efficientnet

# DenseNet-121
python src/objective_2/train.py --arch densenet

# ResNet-50
python src/objective_2/train.py --arch resnet

# VGG-16
python src/objective_2/train.py --arch vgg

# Train Anomaly Probing Heads
python src/objective_2/train_anomaly_heads.py
```

---

## 7. Model Checkpoint Paths & Expected Locations

To enable offline inference, checkpoints must be placed in:
```
result/objective_2/checkpoints/best_model.pt                           # EfficientNet-B0 (39.7 MB)
result/objective_2/checkpoints/densenet/best_model.pt                  # DenseNet-121 (43.7 MB)
result/objective_2/checkpoints/resnet/best_model.pt                    # ResNet-50 (204.2 MB)
result/objective_2/checkpoints/vgg/best_model.pt                       # VGG-16 (1478.3 MB)
result/objective_2/anomaly_model/checkpoints/anomaly_linear_heads_clean.pt # Anomaly Heads (15.6 MB)
```
*Missing checkpoints produce a clean `FileNotFoundError` and halt execution via `st.stop()`; they never fabricate predictions or use random weights.*

---

## 8. Default Sign-In Credentials

| Role | Username | Default Password | Privileges |
|---|---|---|---|
| **Student Researcher** | `researcher` | `ResearchPass2026!` | Patch/WSI diagnostics, uploads, report exports |
| **Institutional Reviewer**| `reviewer` | `ReviewerAudit2026!` | All researcher features + Reviewer Audit Dashboard |
| **Guest / Public Demo**| *Click "Continue as Guest"* | *None* | Read-only exploration of pre-computed samples |

---

## 9. Common Errors & Troubleshooting

1. **`ImportError: The OpenSlide library could not be found`**
   - *Fix:* On Windows, install `openslide-bin>=4.0.0` (already in `requirements.txt`). If using standalone OpenSlide, add its `bin/` directory to system `PATH`.
2. **`Address already in use: Port 8501`**
   - *Fix:* Specify a different port: `streamlit run app.py --server.port 8502`.
3. **`CUDA Out of Memory on WSI Analysis`**
   - *Fix:* Set `PATHOVISION_DEVICE=cpu` in `.env` to execute slide tiling in CPU RAM.
4. **`FileNotFoundError: Model checkpoint not found`**
   - *Fix:* Ensure `best_model.pt` is placed in `result/objective_2/checkpoints/`.

---

## 10. Compact 3-Minute Viva Elevator Pitch

> *"Respected Examiners, our major project is **PathoVision AI**, a clinical decision-support workstation for detecting breast cancer metastasis in gigapixel lymph node biopsies.
>
> Histopathology Whole Slide Images frequently exceed 100,000x100,000 pixels, making direct GPU ingestion impossible and manual screening prone to fatigue.
>
> We solved this by implementing:
> 1. An automated Level 0 sliding-window patch extractor that filters out 80% of background glass and focus blur using Otsu thresholding and Laplacian focus variance.
> 2. Transfer learning with **EfficientNet-B0**, achieving **95.28% sensitivity** and **0.9875 ROC-AUC** on 2,881 strictly held-out CAMELYON16 test patches.
> 3. Targeted secondary anomaly linear probing for ductal disruption, cellular crowding, and necrosis.
> 4. Visual explainability using dual-class Grad-CAM to highlight exactly which malignant nuclei drove each decision.
> 5. An interactive Streamlit workstation that generates whole-slide heatmaps and exports QuPath GeoJSON contours.
>
> All 74 automated regression tests pass, and patient splits maintain strict zero-leakage isolation. Thank you."*
