# PathoVision AI: Teammate Setup Guide

**Welcome to the PathoVision AI Project Workspace!**  
This guide provides step-by-step instructions for teammates to set up, configure, test, and run the project locally on Windows, Linux, or macOS.

---

## 1. Prerequisites & Environment Setup

### Required Python Version
- **Python 3.10.x** or **Python 3.11.x** (Python 3.11 64-bit recommended).
- Ensure Python is added to your system `PATH`.

### Step 1: Create a Clean Virtual Environment
Open your terminal (PowerShell on Windows, or Bash on Linux/macOS) in the project root directory:

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
  *(If execution policy restricts scripts, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first).*

- **Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### Step 2: Upgrade Pip and Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: OpenSlide System Dependency Verification
The project uses OpenSlide to read whole slide images (`.svs`, `.tif`).
- **On Windows:** The bundled `openslide-bin>=4.0.0` wheel automatically provides the required pre-compiled C-binaries.
- **On Linux (Ubuntu/Debian):** If required, install the native library:
  ```bash
  sudo apt-get update && sudo apt-get install -y openslide-tools libopenslide0
  ```
- **On macOS:**
  ```bash
  brew install openslide
  ```
- **Verify OpenSlide Installation:**
  ```bash
  python -c "import openslide; print('OpenSlide Version:', openslide.__version__)"
  ```

---

## 2. Environment Configuration (`.env`)

1. Copy the safe template to create your local `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and configure your local settings:
   ```env
   STREAMLIT_SERVER_PORT=8501
   STREAMLIT_SERVER_ADDRESS=0.0.0.0
   
   # Use 'cuda' if you have an NVIDIA GPU; otherwise use 'cpu'
   PATHOVISION_DEVICE=cuda
   
   # Set your own initial passwords for local auto-provisioning
   INITIAL_RESEARCHER_PW=YourSecurePassword2026!
   INITIAL_REVIEWER_PW=YourReviewerPassword2026!
   PATHOVISION_REVIEW_SECRET=YourSecretReviewKey2026
   ```

---

## 3. Understanding What Is Included vs. What Requires External Assets

To keep this distribution lightweight and comply with GitHub/ZIP size limits, large multi-gigabyte files are omitted from this package:

| Feature / Capability | Works Immediately Out-of-the-Box? | Required External Assets |
|---|:---:|---|
| **Code Inspection & Architecture** | **YES** | All source code in `src/` is included. |
| **Documentation & Viva Script** | **YES** | Complete guides in `docs/` are included. |
| **Unit & Pipeline Regression Tests** | **YES** | Test suites in `tests/` are included. |
| **Pre-Curated Demo Test Patches** | **YES** | 10 test patches are included in `data/demo_test_patches/`. |
| **Model Evaluation Metrics & Curves** | **YES** | Pre-computed benchmark tables & ROC curves in `results/`. |
| **Interactive Feature Projections** | **YES** | Latent space metadata included in `results/`. |
| **Live Patch Inference & Grad-CAM** | *Requires Checkpoints* | Requires `best_model.pt` and `anomaly_linear_heads_clean.pt`. |
| **Live Whole-Slide Tiling & Heatmaps**| *Requires Slide Scans* | Requires sample slide (e.g. `sample_wsi_tumor_058_biopsy.tif`). |
| **Full Model Retraining** | *Requires Full Dataset* | Requires full CAMELYON16 WSI cohort (~25 GB). |

---

## 4. Checkpoint Placement & Retrieval

If you are running live deep learning inference, obtain the trained PyTorch checkpoint files from your team lead and place them in the following exact directory structure:

```
patch_based_cancer_detection_project/
└── result/
    └── objective_2/
        ├── checkpoints/
        │   ├── best_model.pt                             # Primary EfficientNet-B0 (39.7 MB)
        │   ├── densenet/best_model.pt                    # DenseNet-121 (43.7 MB)
        │   ├── resnet/best_model.pt                      # ResNet-50 (204.2 MB)
        │   └── vgg/best_model.pt                         # VGG-16 (1478.3 MB)
        └── anomaly_model/
            └── checkpoints/
                └── anomaly_linear_heads_clean.pt         # Anomaly Heads (15.6 MB)
```

> **Note on Checkpoint Missing Behavior:**  
> If checkpoints are not placed in `result/`, the web application will cleanly display a `FileNotFoundError` explaining which file is missing and halt safely. It will **never** silently use random uninitialized weights or fabricate outputs.

---

## 5. Dataset Retrieval Instructions

1. **Demo Patches (Included):**
   - 10 pre-curated test patches are pre-loaded in `data/demo_test_patches/`. You can use these immediately to demonstrate the Patch Analysis workflow.
2. **CAMELYON16 Full Dataset (Optional for Retraining):**
   - Official Source: [Grand Challenge CAMELYON16](https://camelyon16.grand-challenge.org/).
   - Place downloaded slides in `data/sample_wsi/` or your external dataset directory.
3. **External Benchmarks Downloader:**
   - Run `python scripts/download_external_datasets.py` to automatically acquire supported external benchmark cohorts.

---

## 6. How to Run the Automated Test Suite

Before launching the web app, verify your local environment by running the test suites:

```bash
# 1. Run all 74 automated unit & integration tests
python -m unittest discover -s tests -p "test_*.py"

# 2. Run prediction reliability suite (19 tests)
python tests/test_prediction_reliability.py

# 3. Verify app syntax compilation
python -m py_compile app.py
```
*All tests should report `OK`.*

---

## 7. How to Launch the Web Application

Start the Streamlit application:
```bash
streamlit run app.py
```
Open your browser to: **`http://localhost:8501`**

### Initial Login Accounts
- **Researcher Account:** `researcher` / `ResearchPass2026!` (or your custom password from `.env`).
- **Reviewer Account:** `reviewer` / `ReviewerAudit2026!` (or your custom password from `.env`).
- **Guest Access:** Click **"Continue as Guest"** for read-only access.

---

## 8. Common Setup Problems and Fixes

1. **`ModuleNotFoundError: No module named 'src'`**
   - *Fix:* Ensure you run commands from the project root directory where `app.py` resides.
2. **`Streamlit ScriptRunContext Warning`**
   - *Fix:* This is a normal Streamlit diagnostic notice when running tests in headless/bare mode and can be safely ignored.
3. **`DecompressionBombError on Large Images`**
   - *Fix:* The project automatically sets `Image.MAX_IMAGE_PIXELS = None` in `wsi_live_engine.py` to handle gigapixel scans.
4. **`Corrupted Local Auth Database`**
   - *Fix:* If you ever get locked out, delete `data/auth/users.json`. The application will automatically regenerate clean default accounts on next startup.

---

## 9. Next Steps for Teammates
1. Read [`docs/PROJECT_QUICK_REFERENCE.md`](file:///d:/Samruddhi/Projects/patch_based_cancer_detection_project/docs/PROJECT_QUICK_REFERENCE.md) for a 5-minute technical overview.
2. Study [`docs/GUIDE_PRESENTATION_AND_DEMO_SCRIPT.md`](file:///d:/Samruddhi/Projects/patch_based_cancer_detection_project/docs/GUIDE_PRESENTATION_AND_DEMO_SCRIPT.md) to practice speaking the guide presentation and answering viva questions.
