# System Integration Requirements Specification
## Project: Multi-Component Automated Visual Inspection Station

**Version:** 2.1 (Unified Multi-Module Release)  
**Target Environment:** Python 3.10+, Flask 3.x, Modern Chromium / Web Standards  
**Scope:** Integration architecture uniting independent model development suites (`model_development/`) with the unified web station (`unified_app/`).

---

## 1. Architectural Principles

### 1.1 Decoupled Model-Adapter Pattern
1. **Zero Monolithic Coupling**: Model research, network definition, training routines, notebooks, and raw dataset structures MUST reside strictly in their respective subdirectories within `model_development/`.
2. **Adapter Boundary Requirement**: The web runtime (`unified_app`) NEVER calls raw model code directly. All interactions MUST pass through a standardized adapter extending `unified_app.adapters.base.BaseInspectionAdapter`.
3. **Runtime Fault Isolation**: If an individual model crashes (e.g., CUDA OOM, corrupted weights, missing file), the adapter MUST catch the exception and return a structured JSON response with `status: "error"` or `status: "model_unavailable"`. The web server and remaining inspection modules MUST continue serving traffic without downtime.

---

## 2. Directory & Namespace Layout

The codebase enforces strict namespace isolation:

```text
Unified_Inspection/
├── run.py                                      # Entry point
├── README.md                                   # Root documentation & embedded results gallery
├── docs/
│   ├── PRD_dan_SRS.md                          # Product & Software Requirements Specification
│   ├── integration_requirements.md             # This document
│   ├── ui_ux_requirements.md                   # UI/UX design specification
│   └── developer_onboarding.md                 # Developer onboarding & QA guide
├── model_development/                          # Standalone ML training suites & results
│   ├── ring_inspection/                        # PyTorch Pure 7-Stage CNN (512x512) + results/
│   ├── bearing_inspection/                     # Pure-NumPy Sequential CNN (64x64) + results/
│   └── plastic_inspection/                     # PyTorch Single-Class FPN CNN (768x768) + results/
└── unified_app/                                # Unified runtime engine
    ├── adapters/                               # Adapters (Ring, Bearing, Plastic)
    ├── routes/                                 # REST API & Page controllers
    ├── services/                               # ModelRegistry
    ├── static/                                 # Modular CSS & JS
    └── templates/                              # landing.html, dashboard.html, index.html, modules/
```

---

## 3. Module Specifications & Contracts

### 3.1 Module 1: Bearing Ring Surface Defect (`ring`)
- **Backend Directory**: `model_development/ring_inspection/`
- **Model Architecture**: Pure 7-Stage Deep Convolutional Neural Network (`PureCNN`, `585,250` trainable parameters, PyTorch from scratch without transfer learning). Visualized in `results/ring_cnn_architecture.png`.
- **Weights File**: `saved_models/pure_cnn_best.pt` (~`7.05 MB`).
- **Input Resolution**: `512x512 Grayscale (1 channel)`.
- **Image Preprocessing**: CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`), normalize `mean=[0.5], std=[0.5]`.
- **Decision Engine (Dual-Gate Safety Interlock)**:
  - *Gate 1 (Deep CNN)*: Softmax classification score between `defect_ring` and `normal_ring`.
  - *Gate 2 (Metrology Interlock)*: Gaussian blur (7×7) + Sobel spatial gradient magnitude. If `sobel_mean >= 26.0`, abnormal roughness triggers a defect flag.
  - *Decision Policy*: `REJECT (DEFECT)` if Gate 1 OR Gate 2 confirms defect; `PASS (NORMAL)` only when both confirm clearance.
- **Metrology & Results Artifacts**:
  - Dynamic disparity matrix scaling (`128x128`, `256x256`, `512x512`, up to `4096x4096` cells).
  - Connected component anomaly bounding boxes extracted directly from raw disparity values (zero artificial background blurring).
  - `results/`: `ring_cnn_architecture.png`, `03_training_history.png`, `04_confusion_matrix.png`, `ring_correlation_matrix.png`, `ring_statistical_dashboard.png`, `ring_statistical_summary.csv`.
- **Performance SLA**: Test accuracy **95.83%**, Defect Precision **100.00%**, Defect Recall **91.67%**, F1-Score **95.65%** (`N=72`), Latency **< 60 ms** (GPU) / **< 180 ms** (CPU).

### 3.2 Module 2: Metal Casting Defect (`bearing`)
- **Backend Directory**: `model_development/bearing_inspection/`
- **Model Architecture**: Pure-NumPy Sequential CNN (`263,586` trainable parameters: `Conv2D(1->8) -> ReLU -> MaxPool2D -> Conv2D(8->16) -> ReLU -> MaxPool2D -> Flatten -> Dense(4096->64) -> ReLU -> Dense(64->2)`). Implemented entirely in NumPy (`im2col`/`col2im`) without PyTorch or TensorFlow. Visualized in `results/bearing_cnn_architecture.png`.
- **Weights File**: `weights/casting_cnn_v1.pt` (~`2.11 MB`, storing NumPy weight tensors + embedded SHA-256 and evaluation metadata).
- **Input Resolution**: `64x64 Grayscale (1 channel)` normalized to `[0.0, 1.0]`.
- **Quality & Confidence Gating**:
  - Image dimension check (`width >= 100`, `height >= 100`).
  - Brightness bounds (`25.0 <= mean_brightness <= 235.0`).
  - Laplacian variance blur check (`blur_score >= 15.0`).
  - Confidence threshold (`70%`; below threshold outputs `REVIEW REQUIRED`).
- **Defect Localization & Results Artifacts**:
  - Weakly-supervised Grad-CAM computed via backward gradient pass on `Conv2D-2` (`16x32x32` feature map upscaled to native resolution) + `128x128 Surface Anomaly Matrix`.
  - `results/`: `bearing_cnn_architecture.png`, `bearing_confusion_matrix.png`, `bearing_correlation_matrix.png`, `bearing_statistical_dashboard.png`, `bearing_statistical_summary.csv`.
- **Performance SLA**: Test accuracy **96.95%**, Defective Precision **98.28%**, Defective Recall **96.61%**, Macro F1 **96.84%** (`N=197`), Latency **< 35 ms** on standard CPU.

### 3.3 Module 3: Plastic Injection Defect (`plastic`)
- **Backend Directory**: `model_development/plastic_inspection/`
- **Model Architecture**: Single-Class Feature Pyramid Network (FPN) CNN (`PlasticDetector`, `213,477` trainable parameters, PyTorch). Multi-scale backbone (`Fine 32x192x192`, `Middle 48x96x96`, `Deep 64x48x48`) fused via bilinear upsampling + concatenation (`144` channels) -> `Fuse Conv(144->48)` -> dual `1x1` heads (`Center` heatmap + `Geometry` offset/size regression at `STRIDE=4`). Visualized in `results/plastic_cnn_architecture.png`.
- **Weights File**: `models/plastic_defect_detector.pt` (~`876 KB`, Epoch `18`, trained via `PlasticDefection_Detector.ipynb` in Colab).
- **Input Resolution & Preprocessing**: `768x768 RGB` scale-preserved letterbox canvas padding (`(114, 114, 114)`) with `64 px` reflection margin during inference, EXIF orientation transpose, normalized `[0.0, 1.0]`.
- **Post-Processing & Results Artifacts**:
  - Center cutoff threshold `0.2781`, coordinate un-padding to native resolution, Non-Maximum Suppression (`IoU = 0.45`, top-`100` detections).
  - `results/`: `plastic_cnn_architecture.png`, `plastic_confusion_matrix.png`, `plastic_correlation_matrix.png`, `plastic_statistical_dashboard.png`, `plastic_statistical_summary.csv`.
- **Performance SLA**: Image-level test accuracy **100.00%** (`N=40`, `20` defect / `20` normal), Bounding Box Localization **IoU ≥ 0.3: 86.4%**, **IoU ≥ 0.5: 74.4%**.

---

## 4. Adapter Interface Definition

Every adapter MUST inherit from `BaseInspectionAdapter` and implement:

```python
class BaseInspectionAdapter(ABC):
    module_id: str
    display_name: str
    category: str

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        """Returns readiness, model version, capabilities, and error state."""
        pass

    @abstractmethod
    def inspect(self, image_bytes: bytes, **kwargs) -> Dict[str, Any]:
        """
        Executes end-to-end inspection.
        Must return standard dictionary:
        {
            "status": "success" | "error" | "model_unavailable",
            "decision": "PASS (NORMAL)" | "REJECT (DEFECT)" | "REVIEW REQUIRED",
            "is_defect": bool,
            "confidence": float (0.0 - 100.0),
            "processing_ms": float,
            "original_image": "data:image/jpeg;base64,...",
            "annotated_image": "data:image/jpeg;base64,...",
            ...
        }
        """
        pass
```

---

## 5. REST API Contract & Route Specifications

### 5.1 Platform Discovery & Pages
- **`GET /`** (`/landing`): Landing showcase page across all 3 modules.
- **`GET /dashboard`**: Quantitative model & training metrics summary page.
- **`GET /inspection/<ring|bearing|plastic>`**: Interactive inspection workspace.
- **`GET /api/v1/health`**: `{ "status": "healthy", "all_models_ready": bool, "modules": { ... } }`
- **`GET /api/v1/modules`**: Metadata dictionary of all active modules (`ring`, `bearing`, `plastic`).

### 5.2 Inspection Processing
- **`POST /api/v1/inspect/<module_id>`**
  - **Content-Type**: `multipart/form-data` (file upload) OR `application/json` (`{"image_base64": "data:image/jpeg;base64,..."}`).
  - **Optional Query / Form Params**:
    - `grid_dim`: int (`128`, `256`, `512`, `1024`, `2048`, `4096`) for Ring.
    - `sensitivity`: string (`"standard"`, `"high"`, `"ultra"`) for Bearing.
  - **Success Response (200 OK)**:
    ```json
    {
      "module_id": "ring",
      "status": "success",
      "decision": "REJECT (DEFECT)",
      "is_defect": true,
      "confidence": 99.95,
      "probabilities": { "defect_ring": 99.95, "normal_ring": 0.05 },
      "processing_ms": 48.2,
      "num_defect_markers": 2,
      "gate_info": "Gate 1 (Pure CNN)",
      "original_image": "data:image/jpeg;base64,...",
      "annotated_image": "data:image/jpeg;base64,...",
      "metrics": { ... }
    }
    ```
- **`POST /api/v1/inspect/all`**: Runs sequential inspection across active modules for a single uploaded image.

### 5.3 Sample Presets, Showcase & Evaluation Analytics
- **`GET /api/sample/<module_id>/<sample_type>`**: Returns raw preset JPEG (`ring`, `bearing`, `plastic`; `defect` | `normal`).
- **`GET /api/showcase/<module_id>/<sample_type>`**: Returns annotated showcase JPEG for the landing gallery.
- **`GET /api/analytics/<module_id>/<analytic_type>`**
  - `module_id`: `ring` | `bearing` | `plastic`
  - `analytic_type`: `confusion_matrix` | `correlation_matrix` | `statistical_dashboard` | `summary_csv` | `s2_report` (plus `training_history` for `ring`).
  - Serves PNG figures, CSV quantitative tables, and JSON benchmark reports directly from each module's `results/` directory.
