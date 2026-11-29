# Automated Visual Inspection Platform
## Manufacturing Component Defect Classification & Metrology Station

A production-grade, self-contained automated visual inspection system integrating deep learning and computer vision metrology for real-time industrial defect detection across three manufacturing component modules: **Bearing Ring (`ring`)**, **Casting / Bearing (`bearing`)**, and **Plastic Injection (`plastic`)**.

---

## Executive Summary

This platform consolidates three independent inspection models into a unified web station (`unified_app/`), complete with standalone training pipelines, reproducible notebooks, statistical evaluation dashboards, and CNN architecture visualizations:

| Module | Architecture | Parameters | Input Spec | Checkpoint | Test Evaluation |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Bearing Ring (`ring`)** | **Pure 7-Stage Deep CNN** (PyTorch) + Dual-Gate Safety Interlock (CNN + Sobel `≥ 26.0`) + `512×512` Disparity Matrix | `585,250` | `512×512` Grayscale CLAHE (`1 ch`) | `pure_cnn_best.pt` (`7.05 MB`) | **95.83% Acc**, **100.00% Prec**, **91.67% Rec**, **95.65% F1** (`N=72`) |
| **Casting / Bearing (`bearing`)** | **Pure-NumPy Sequential CNN** (`im2col`, zero DL framework) + Quality Gate + Weakly-Supervised Grad-CAM (`128×128` Matrix) | `263,586` | `64×64` Grayscale `[0..1]` (`1 ch`) | `casting_cnn_v1.pt` (`2.11 MB`) | **96.95% Acc**, **98.28% Prec**, **96.61% Rec**, **96.84% Macro F1** (`N=197`) |
| **Plastic Defect (`plastic`)** | **Single-Class FPN CNN** (PyTorch, 3-scale backbone + Center & Geometry heads + NMS `IoU 0.45`) | `213,477` | `768×768` Scale-Preserved RGB (`3 ch`) | `plastic_defect_detector.pt` (`876 KB`) | **100.00% Image Acc** (`N=40`), **IoU ≥ 0.3: 86.4%**, **IoU ≥ 0.5: 74.4%** |

---

## CNN Model Architectures, Training & Evaluation Results

All architecture diagrams, training curves, statistical dashboards, correlation matrices, confusion matrices, and CSV summaries are stored in each module's `results/` directory.

### 1. Bearing Ring Inspection (`ring_inspection`)
- **Architecture:** `PureCNN` ([pure_cnn.py](model_development/ring_inspection/step02_model_architecture/pure_cnn.py)) — 4 hierarchical `Conv2d + BatchNorm2d + ReLU + MaxPool2d` blocks (`1→16→32→64→64`), `AdaptiveAvgPool2d(8×8)`, `Flatten(4,096)`, `Linear(4096→128) + Dropout(0.4)`, and `Linear(128→2)` Softmax classifier, paired with a Sobel surface gradient safety gate and dynamic disparity matrix (`128×128` to `4096×4096`).
- **Training Configuration:** `15` epochs (`Best Epoch: 14`, `Val Acc: 100.00%`), `Adam (lr=0.0003, weight_decay=1e-4)`, `ReduceLROnPlateau`, `batch_size=16`, `seed=42` (`432` images: `306` train / `54` val / `72` test).
- **CSV Summary:** [ring_statistical_summary.csv](model_development/ring_inspection/results/ring_statistical_summary.csv)

![Ring Pure CNN Architecture](model_development/ring_inspection/results/ring_cnn_architecture.png)

![Ring Training History](model_development/ring_inspection/results/03_training_history.png)

![Ring Statistical Dashboard](model_development/ring_inspection/results/ring_statistical_dashboard.png)

| Correlation Matrix (`N=72`) | Confusion Matrix (`N=72`) |
| :---: | :---: |
| ![Ring Correlation Matrix](model_development/ring_inspection/results/ring_correlation_matrix.png) | ![Ring Confusion Matrix](model_development/ring_inspection/results/04_confusion_matrix.png) |

---

### 2. Casting Metal / Bearing Inspection (`bearing_inspection`)
- **Architecture:** Pure-NumPy `Sequential` CNN ([model.py](model_development/bearing_inspection/cnn/model.py)) — built completely from scratch using `im2col`/`col2im` (`Conv2D(1→8, 3×3) + ReLU + MaxPool2D(2×2)`, `Conv2D(8→16, 3×3) + ReLU + MaxPool2D(2×2)`, `Flatten(4,096)`, `Dense(4096→64) + ReLU`, `Dense(64→2) + Softmax`), coupled with image Quality Gates (`dim ≥ 100×100`, brightness `25–235`, Laplacian blur `≥ 15.0`), Confidence Gate (`70%`), and analytic Pure-NumPy Grad-CAM on `Conv2D-2` (`128×128` Surface Anomaly Matrix).
- **Training Configuration:** `20` epochs (`Best Epoch: 15`), `Adam (lr=0.002` with step decay), `batch_size=32`, `seed=42` (`3,636` train with 4× augmentation / `194` val / `197` test). CLI training via `cnn/train.py` also supports custom `--epochs`.
- **CSV Summary:** [bearing_statistical_summary.csv](model_development/bearing_inspection/results/bearing_statistical_summary.csv)

![Bearing Pure-NumPy CNN Architecture](model_development/bearing_inspection/results/bearing_cnn_architecture.png)

![Bearing Statistical Dashboard](model_development/bearing_inspection/results/bearing_statistical_dashboard.png)

| Correlation Matrix (`N=197`) | Confusion Matrix (`N=197`) |
| :---: | :---: |
| ![Bearing Correlation Matrix](model_development/bearing_inspection/results/bearing_correlation_matrix.png) | ![Bearing Confusion Matrix](model_development/bearing_inspection/results/bearing_confusion_matrix.png) |

---

### 3. Plastic Defect Inspection (`plastic_inspection`)
- **Architecture:** `PlasticDetector` ([detector.py](model_development/plastic_inspection/models/detector.py)) — Single-Class Feature Pyramid Network (FPN) CNN with 3-level multi-scale backbone (`Fine 32×192×192`, `Middle 48×96×96`, `Deep 64×48×48`), bilinear upsampling (`×2` and `×4`) + concatenation (`144` channels) -> `Fuse Conv(144→48)`, branching into dual `1×1` heads (`Center` heatmap with `cutoff=0.2781` and `Geometry` offset/size regression at `STRIDE=4`), followed by Non-Maximum Suppression (`IoU=0.45`, top-`100` boxes).
- **Training Origin & Evaluation:** Trained in Google Colab (`PlasticDefection_Detector.ipynb`, checkpoint `Epoch 18`, `side=768`, `seed=42`) and evaluated locally across `N=40` test images (`20` defect / `20` normal, `125` COCO ground-truth boxes) via [plastic_statistical_report.py](model_development/plastic_inspection/plastic_statistical_report.py).
- **CSV Summary:** [plastic_statistical_summary.csv](model_development/plastic_inspection/results/plastic_statistical_summary.csv)

![Plastic FPN CNN Architecture](model_development/plastic_inspection/results/plastic_cnn_architecture.png)

![Plastic Statistical Dashboard](model_development/plastic_inspection/results/plastic_statistical_dashboard.png)

| Correlation Matrix (`N=40`) | Confusion Matrix (`N=40`) |
| :---: | :---: |
| ![Plastic Correlation Matrix](model_development/plastic_inspection/results/plastic_correlation_matrix.png) | ![Plastic Confusion Matrix](model_development/plastic_inspection/results/plastic_confusion_matrix.png) |

---

## Project Architecture & Directory Structure

Everything is self-contained within this repository. Model development, standalone verification, statistical reporting, and the unified Flask web station coexist cleanly:

```text
Unified_Inspection/
├── run.py                                      # Main execution entrypoint for Flask web app
├── README.md                                   # Comprehensive project documentation & visual results
├── dataset/                                    # Curated quick-test samples (ring, bearing, plastic)
├── tests/
│   └── test_qa_suite.py                        # 16 automated end-to-end & API contract QA tests
│
├── docs/                                       # OFFICIAL SPECIFICATIONS & DOCUMENTATION
│   ├── PRD_dan_SRS.md                          # Product Requirements Document & SRS (Bahasa Indonesia)
│   ├── integration_requirements.md             # System integration, adapter contract & SLA
│   ├── ui_ux_requirements.md                   # Enterprise UI/UX design system & tokens
│   ├── developer_onboarding.md                 # Developer onboarding & QA workflow guide
│   └── Presentasi_Unified_Inspection.pptx      # Project presentation deck
│
├── model_development/                          # MODEL TRAINING, NOTEBOOKS & RESULTS
│   ├── ring_inspection/                        # [RING TEAM] PyTorch Pure 7-Stage CNN
│   │   ├── dataset_raw/                        # Raw workshop photos
│   │   ├── dataset_split/                      # Train (306), Val (54), Test (72)
│   │   ├── saved_models/pure_cnn_best.pt       # Trained PyTorch checkpoint (7.05 MB)
│   │   ├── Ring_PureCNN_Training.ipynb         # Reproducible Ring Pure CNN notebook (.pt output)
│   │   ├── step01_data_preparation/            # CLAHE preprocessing & DataLoader
│   │   ├── step02_model_architecture/          # PureCNN 7-Stage architecture definition
│   │   ├── step03_training/train.py            # Deterministic training loop script
│   │   ├── step04_evaluation/
│   │   │   ├── evaluate.py                     # Confusion matrix & classification report CLI
│   │   │   └── ring_statistical_report.py      # Correlation matrix & 4-panel dashboard generator
│   │   ├── step05_inference/                   # DefectLocalizer & 512x512 disparity matrix
│   │   ├── step06_web_app/                     # Standalone Ring web app backend/templates
│   │   ├── results/                            # ring_cnn_architecture.png, 03_training_history.png,
│   │   │                                       # 04_confusion_matrix.png, ring_correlation_matrix.png,
│   │   │                                       # ring_statistical_dashboard.png, ring_statistical_summary.csv
│   │   └── run_web_app.py                      # Standalone Ring web launcher
│   │
│   ├── bearing_inspection/                     # [BEARING/CASTING TEAM] Pure-NumPy CNN + Grad-CAM
│   │   ├── casting_512x512/                    # Official unaugmented casting dataset
│   │   ├── casting_data/ & dataset/            # Pre-split & local casting datasets
│   │   ├── weights/casting_cnn_v1.pt           # Unified Pure-NumPy weights + metadata (2.11 MB)
│   │   ├── Bearing_PureNumPy_CNN_Training.ipynb # Reproducible Pure-NumPy CNN notebook (.pt output)
│   │   ├── cnn/                                # Manual im2col Conv2D, MaxPool2D, Grad-CAM, train.py
│   │   ├── bearing_statistical_report.py       # Correlation matrix & 4-panel dashboard generator
│   │   ├── results/                            # bearing_cnn_architecture.png, bearing_confusion_matrix.png,
│   │   │                                       # bearing_correlation_matrix.png, bearing_statistical_dashboard.png,
│   │   │                                       # bearing_statistical_summary.csv
│   │   ├── tests/                              # 34 automated unit tests
│   │   └── run_local.py                        # Standalone Casting web launcher
│   │
│   └── plastic_inspection/                     # [PLASTIC TEAM] PyTorch FPN Single-Class CNN
│       ├── models/detector.py                  # PlasticDetector FPN architecture & NMS decoder
│       ├── models/plastic_defect_detector.pt   # Trained PyTorch checkpoint (876 KB, from Colab)
│       ├── models/environment.json             # Colab training environment metadata
│       ├── dataset/                            # Train, valid & test COCO datasets (_annotations.coco.json)
│       ├── samples/                            # Sample defect & normal test images
│       ├── plastic_statistical_report.py       # Correlation matrix & 4-panel dashboard generator
│       └── results/                            # plastic_cnn_architecture.png, plastic_confusion_matrix.png,
│                                               # plastic_correlation_matrix.png, plastic_statistical_dashboard.png,
│                                               # plastic_statistical_summary.csv
│
└── unified_app/                                # UNIFIED WEB PLATFORM & INFERENCE ENGINE
    ├── __init__.py                             # Flask application factory (`create_app`)
    ├── config.py                               # Central configuration & dynamic paths
    ├── adapters/                               # Isolated Model Adapter Layer (`BaseInspectionAdapter`)
    ├── routes/                                 # Page & REST API routes (`pages.py`, `api.py`)
    ├── services/                               # `ModelRegistry` orchestration
    ├── static/                                 # Modular CSS & JS (`base`, `landing`, `dashboard`, module scripts)
    └── templates/                              # `landing.html`, `dashboard.html`, `index.html`, module workspaces
```

---

## Formal Specification Documents

1. **[Product Requirements & SRS (`PRD_dan_SRS.md`)](docs/PRD_dan_SRS.md)**: Background, personas, functional/non-functional requirements, API specifications, and verification plan.
2. **[Integration Requirements Specification](docs/integration_requirements.md)**: Decoupled adapter contracts (`BaseInspectionAdapter`), per-module technical specs, REST API contract, and SLAs.
3. **[UI/UX Requirements Specification](docs/ui_ux_requirements.md)**: Enterprise design tokens, navigation shell (`Home`, `Dashboard`, `Inspection`), dual viewports, and interaction rules.
4. **[Developer Onboarding Guide](docs/developer_onboarding.md)**: Module workspace boundaries, training/integration workflow, and QA testing checklist.

---

## Team Ownership

| Module | Member | Model Dev & Training | HTML Template | CSS Stylesheet | JS Controller |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bearing Ring** | Wenda Maulana Yusup | `model_development/ring_inspection/` | `templates/modules/ring/workspace.html` | `static/css/ring.css` | `static/js/ring.js` |
| **Casting Metal** | Muhammad Putra Nugraha | `model_development/bearing_inspection/` | `templates/modules/bearing/workspace.html` | `static/css/bearing.css` | `static/js/bearing.js` |
| **Plastic Defect** | Ardika Fakhrizain Hawari | `model_development/plastic_inspection/` | `templates/modules/plastic/workspace.html` | `static/css/plastic.css` | `static/js/plastic.js` |

---

## Quick Start Guide

### 1. Prerequisites
Ensure Python 3.10+ is installed along with required packages:
```bash
pip install flask torch torchvision opencv-python pillow numpy matplotlib scikit-learn
```

### 2. Running the Unified Web Station
From the `Unified_Inspection` root directory:
```bash
python run.py
```
Access the platform in your browser:
- **Home / Showcase**: `http://localhost:5000/`
- **Metrics Dashboard**: `http://localhost:5000/dashboard`
- **Inspection Workspace**: `http://localhost:5000/inspection/ring` (or `/bearing`, `/plastic`)

### 3. Running Automated Tests
```bash
# Unified platform & API contract QA suite (16 tests)
python -m unittest tests.test_qa_suite

# Bearing Pure-NumPy CNN unit tests (34 tests)
cd model_development/bearing_inspection
python -m unittest discover -s tests -p "test_*.py"
```

---

## Standalone Model Development, Training & Statistical Reports

### Bearing Ring (`ring_inspection`)
```bash
cd model_development/ring_inspection

# Train Pure CNN from scratch (15 epochs default in train.py, or run Ring_PureCNN_Training.ipynb):
python step03_training/train.py

# Evaluate test accuracy & confusion matrix:
python step04_evaluation/evaluate.py

# Regenerate correlation matrix, 4-panel dashboard & CSV summary:
python step04_evaluation/ring_statistical_report.py

# Run standalone web app:
python run_web_app.py
```

### Casting Metal / Bearing (`bearing_inspection`)
```bash
cd model_development/bearing_inspection

# Offline training with custom epochs (or run Bearing_PureNumPy_CNN_Training.ipynb for full 20-epoch training):
python cnn/train.py --epochs 5 --weights weights/demo_5ep.pt

# Regenerate correlation matrix, 4-panel dashboard & CSV summary:
python bearing_statistical_report.py

# Run standalone web app:
python run_local.py
```

### Plastic Defect (`plastic_inspection`)
```bash
cd model_development/plastic_inspection

# Model weights (plastic_defect_detector.pt) were trained via PlasticDefection_Detector.ipynb (Colab).
# Regenerate correlation matrix, 4-panel dashboard & CSV summary locally:
python plastic_statistical_report.py
```

---

## Web Routes & REST API Specifications

### Web Pages
- `GET /` (or `/landing`) - Photo-studio inspection showcase across Ring, Bearing, and Plastic.
- `GET /dashboard` - Quantitative model & training metrics summary across all 3 modules.
- `GET /inspection/<ring|bearing|plastic>` - Single-page inspection workspace.

### Discovery & Health
- `GET /api/v1/health` - Platform status and readiness of all models.
- `GET /api/v1/modules` - List of available inspection modules and their capabilities.

### Inference Endpoints
- `POST /api/v1/inspect/ring` - Run Bearing Ring inspection (`multipart/form-data` or `base64` JSON; supports `grid_dim`).
- `POST /api/v1/inspect/bearing` - Run Casting Metal inspection (supports `sensitivity`).
- `POST /api/v1/inspect/plastic` - Run Plastic Defect inspection.
- `POST /api/v1/inspect/all` - Sequential cross-module inspection on a single component image.

### Sample Presets, Showcase & Evaluation Analytics
- `GET /api/sample/<ring|bearing|plastic>/<defect|normal>` - Preset sample images for testing.
- `GET /api/showcase/<ring|bearing|plastic>/<defect|normal>` - Annotated showcase inspection outputs.
- `GET /api/analytics/<ring|bearing|plastic>/<analytic_type>` - Serves evaluation figures (`confusion_matrix`, `correlation_matrix`, `statistical_dashboard`, `summary_csv`, `s2_report`, plus `training_history` for `ring`).
