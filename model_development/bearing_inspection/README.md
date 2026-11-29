# Casting Defect Detector (Visual Inspection MVP)

A lightweight, robust, and responsive AI-based visual inspection web application for preliminary quality screening of industrial casting products.

This application is built in strict adherence to the **Master Prompt** and **PRD/SRS** specifications:
- **Upload-Only MVP:** Focuses strictly on casting product image analysis from local uploads (no camera/webcam, no video streaming, no object detection).
- **Custom Pure-NumPy CNN:** The convolutional neural network (Conv2D with `im2col`, ReLU, MaxPool2D, Dense, Softmax, Cross-Entropy Loss, backpropagation, and Adam/SGD optimizers) is implemented entirely from scratch without TensorFlow, PyTorch, Keras, or OpenCV.
- **Defect Guidance & Localization:** Automatically highlights detected defect zones using bounding boxes (pengkotakan) and hotspot indicator points (titik-titik) via weakly supervised Pure-NumPy Grad-CAM without requiring external object detection frameworks.
- **Safety & Uncertainty ("Perlu Review"):** Decisions with low model confidence (< 70%) or substandard image quality are safely abstained to prevent false approvals.
- **Human QC Verification Disclaimer:** Visible on all screens and API responses to enforce decision-support compliance.

---

## 1. System Requirements & Architecture

- **Language:** Python 3.9+ (tested on Python 3.10)
- **Web Framework:** Flask
- **Core Dependencies:** `Flask`, `numpy`, `Pillow`
- **Database:** SQLite (embedded, zero-configuration)
- **Frontend:** Responsive HTML5, CSS3, Vanilla JavaScript (no external CDN or frontend build step needed)

---

## 2. Quick Start

### 2.1 Setup Directory
Navigate into the standalone Casting/Bearing module folder and ensure dependencies are installed:
```bash
cd model_development/bearing_inspection
pip install -r requirements.txt
```

### 2.2 Audit Dataset
Audit the local `./dataset/` folder to view class distributions, image counts, and verify image integrity:
```bash
python audit_dataset.py
```

### 2.3 Offline Training (Optional / Pre-trained Included)
A pre-trained model is already included in `weights/casting_cnn_v1.pt` (unified Pure-NumPy weights + embedded SHA-256 & evaluation metadata, `20` epochs, `96.95%` test accuracy on `N=197`). If you wish to retrain or experiment with custom epochs (e.g., 5 epochs for demonstration):
```bash
python cnn/train.py --epochs 5 --batch-size 32 --max-train 1000 --max-test 300 --weights weights/demo_5ep.pt
```
Or run the reproducible notebook `Bearing_PureNumPy_CNN_Training.ipynb`.

### 2.4 Offline Evaluation & Statistical Dashboard
Evaluate the active model weights on the test set and regenerate all evaluation charts in `results/`:
```bash
python cnn/evaluate.py --samples 200
python bearing_statistical_report.py
```

### 2.5 Run the Web Application
Start the local standalone server:
```bash
python run_local.py
```
Open your web browser at **`http://127.0.0.1:5000`** to access the Casting Defect Detector interface.

---

## 3. Automated Testing

Run the full unit test suite (**34 tests**) covering upload validation, image quality checks, pure-NumPy CNN math, Grad-CAM localization, model loading, and API contracts:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

All 34 tests pass out of the box with zero failures.

---

## 4. Architecture & Statistical Results (`results/`)

![Bearing Pure-NumPy CNN Architecture](results/bearing_cnn_architecture.png)

![Bearing Statistical Dashboard](results/bearing_statistical_dashboard.png)

| Correlation Matrix (`N=197`) | Confusion Matrix (`N=197`) |
| :---: | :---: |
| ![Bearing Correlation Matrix](results/bearing_correlation_matrix.png) | ![Bearing Confusion Matrix](results/bearing_confusion_matrix.png) |

---

## 5. API Endpoints

### 5.1 `POST /api/inspect/casting`
Uploads a single casting image (`.jpg`, `.jpeg`, `.png`) for inspection.

**Request:** `multipart/form-data` with field `image`.

**Response (JSON):**
```json
{
  "inspection_id": "422961e6-b605-430c-abeb-97996c561bcf",
  "created_at": "2026-11-07T14:20:00Z",
  "module": "casting_defect",
  "component_type": "casting",
  "status": "classified",
  "predicted_label": "OK",
  "confidence_score": 0.9412,
  "scores": {
    "OK": 0.9412,
    "Defective": 0.0588
  },
  "model_version": "casting-cnn-0.1.0",
  "quality_status": "passed",
  "quality_details": {
    "dimensions": [300, 300],
    "mean_brightness": 132.4,
    "blur_score": 45.2
  },
  "processing_ms": 32.1,
  "review_reasons": [],
  "warnings": [
    "Alat visual screening eksperimental berbasis AI untuk pendukung keputusan awal. Hasil bukan jaminan sertifikasi mutu dan wajib diverifikasi oleh personel/operator QC yang berkualifikasi."
  ]
}
```

### 5.2 `GET /api/history?limit=15`
Retrieves recent inspection history logs.

### 5.3 `POST /api/inspections/<inspection_id>/review`
Allows a quality control inspector to record a manual verification outcome (`VERIFIED_OK`, `VERIFIED_DEFECTIVE`, `ESCALATED_ENGINEERING`) and notes without overwriting the original AI prediction.

### 5.4 `GET /api/model/status`
Returns the status, version, and metadata of the currently loaded CNN model.

---

## 6. Repository Structure

```text
bearing_inspection/
├── app/
│   ├── __init__.py           # Flask application factory
│   ├── routes.py             # HTTP routes & REST API endpoints
│   ├── validation.py         # File size, extension, & magic-byte validation
│   ├── image_io.py           # Safe decoding & secure filename generation
│   ├── preprocessing.py      # Shared preprocessing (grayscale, resize, norm)
│   ├── quality_check.py      # Dimension, illumination, & blur proxy checks
│   ├── inference_service.py  # Inspection orchestration & decision gates
│   ├── model_loader.py       # Weights loader & test model injector
│   ├── storage.py            # SQLite database for audit history & operator notes
│   ├── templates/            # Base & main QC inspection dashboard
│   └── static/               # CSS & Vanilla JS
├── cnn/
│   ├── __init__.py
│   ├── layers.py             # Conv2D (im2col), ReLU, MaxPool2D, Flatten, Dense
│   ├── model.py              # Sequential container & baseline architecture
│   ├── losses.py             # Numerically stable Softmax & CrossEntropy
│   ├── optimizer.py          # Adam & SGD optimizers
│   ├── dataset_loader.py     # Offline dataset discovery & loader
│   ├── train.py              # Offline training CLI (supports --epochs)
│   ├── localization.py       # Weakly-supervised Pure-NumPy Grad-CAM
│   └── evaluate.py           # Offline evaluation & confusion matrix CLI
├── Bearing_PureNumPy_CNN_Training.ipynb # Reproducible 20-epoch training notebook
├── bearing_statistical_report.py        # Statistical dashboard & correlation generator
├── casting_512x512/ & casting_data/ & dataset/ # Casting image datasets
├── data/                     # SQLite database & runtime data
├── weights/                  # Unified .pt model checkpoint (casting_cnn_v1.pt)
├── results/                  # bearing_cnn_architecture.png, confusion matrix,
│                             # correlation matrix, statistical dashboard & CSV summary
├── tests/                    # 34 automated unit tests
├── docs/
│   ├── requirements.md       # Standalone MVP requirements specification
│   └── ASSUMPTIONS.md        # Technical assumptions & decisions
├── audit_dataset.py          # Dataset audit CLI tool
├── config.py                 # Central configuration
├── config.example.py         # Example configuration
├── requirements/             # Archived MVP master prompt & initial PRD/SRS
├── run_local.py              # Standalone server launcher
└── README.md                 # Module documentation
```

---

## 7. Disclaimer

> **IMPORTANT:** This application is an experimental visual screening decision-support prototype. It does not replace formal certified quality control inspection procedures or certified non-destructive testing (NDT). All predictions must be reviewed by qualified quality assurance personnel.

