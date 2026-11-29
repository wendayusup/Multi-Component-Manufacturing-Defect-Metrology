# Panduan Onboarding Pengembang (Developer Onboarding Guide)
Sistem Inspeksi Visual Terpadu Manufaktur (`Unified_Inspection`)

Dokumen ini disusun sebagai panduan teknis bagi tim pengembang **Ring**, **Bearing/Casting**, dan **Plastic Defect** untuk melanjutkan pengembangan model, eksperimen, pelaporan statistik, dan integrasi tanpa merusak kestabilan aplikasi terpadu.

---

## 1. Arsitektur Terpadu (Unified Architecture Overview)

Proyek ini menggunakan pola arsitektur *decoupled adapter*:
1. **Frontend Web & API Gateway (`unified_app/`)**: Mengelola antarmuka pengguna berbasis browser (`landing.html`, `dashboard.html`, `index.html`), pemrosesan kamera *live-feed*, navigasi modul (`Ring`, `Bearing`, `Plastic`), routing REST API (`/api/v1/...`, `/api/analytics/...`), serta manajemen modal.
2. **Lapisan Adaptor (`unified_app/adapters/`)**: Menjembatani request API dengan modul model inspeksi independen melalui `BaseInspectionAdapter` (`ring_adapter.py`, `bearing_adapter.py`, `plastic_adapter.py`).
3. **Pusat Riset & Pengembangan Model (`model_development/`)**: Folder kerja independen untuk masing-masing tim melatih model, mengaudit dataset, mengekspor grafik statistik & arsitektur ke `results/`, dan membangun pipeline inferensi:
   - `model_development/ring_inspection/`
   - `model_development/bearing_inspection/`
   - `model_development/plastic_inspection/`

---

## 2. Panduan Pengembang per Modul

### 2.1 Modul Ring (`model_development/ring_inspection/`)
- **Arsitektur & Bobot**: Pure 7-Stage Deep CNN (`step02_model_architecture/pure_cnn.py`, `585,250` parameter), checkpoint PyTorch di `saved_models/pure_cnn_best.pt`.
- **Training & Notebook**:
  - Script CLI: `python step03_training/train.py` (default `EPOCHS = 15`, `lr = 0.0003`).
  - Notebook: `Ring_PureCNN_Training.ipynb`.
- **Evaluasi & Hasil (`results/`)**:
  - `python step04_evaluation/evaluate.py` → menghasilkan `results/04_confusion_matrix.png`.
  - `python step04_evaluation/ring_statistical_report.py` → menghasilkan `results/ring_correlation_matrix.png`, `results/ring_statistical_dashboard.png`, dan `results/ring_statistical_summary.csv`.
  - Diagram arsitektur: `results/ring_cnn_architecture.png`.

### 2.2 Modul Bearing & Coran Logam (`model_development/bearing_inspection/`)
- **Arsitektur & Bobot**: Pure-NumPy Sequential CNN (`cnn/model.py`, `263,586` parameter, `im2col`/`col2im`, tanpa PyTorch/TF untuk engine CNN), checkpoint terpadu di `weights/casting_cnn_v1.pt` (berisi tensor bobot NumPy + metadata evaluasi).
- **Training & Notebook**:
  - Script CLI (mendukung custom epoch):
    ```powershell
    cd model_development/bearing_inspection
    python cnn/train.py --epochs 5 --weights weights/demo_5ep.pt
    ```
  - Notebook (20 epoch + 4× augmentasi): `Bearing_PureNumPy_CNN_Training.ipynb`.
- **Evaluasi, Statistik & Unit Test**:
  - `python bearing_statistical_report.py` → menghasilkan `results/bearing_confusion_matrix.png`, `results/bearing_correlation_matrix.png`, `results/bearing_statistical_dashboard.png`, dan `results/bearing_statistical_summary.csv`.
  - Diagram arsitektur: `results/bearing_cnn_architecture.png`.
  - Unit test modul Bearing (34 kasus uji):
    ```powershell
    cd model_development/bearing_inspection
    python -m unittest discover -s tests -p "test_*.py"
    ```

### 2.3 Modul Plastic Defect (`model_development/plastic_inspection/`)
Modul Plastik sudah **terintegrasi penuh dan aktif** melalui `unified_app/adapters/plastic_adapter.py`:
- **Arsitektur & Bobot**: `PlasticDetector` Single-Class Feature Pyramid Network (FPN) CNN (`models/detector.py`, `213,477` parameter, `768×768` *scale-preserved letterbox canvas padding*, dual `center` + `geometry` heads, NMS `IoU=0.45`). Bobot `models/plastic_defect_detector.pt` dan metadata `models/environment.json` berasal dari ekspor notebook Colab `PlasticDefection_Detector.ipynb`.
- **Dataset & Sampel**: `dataset/train`, `dataset/valid`, `dataset/test` (anotasi COCO `_annotations.coco.json`) serta `samples/defect` & `samples/normal`.
- **Evaluasi & Hasil (`results/`)**:
  - `python plastic_statistical_report.py` → menghasilkan `results/plastic_confusion_matrix.png`, `results/plastic_correlation_matrix.png`, `results/plastic_statistical_dashboard.png`, dan `results/plastic_statistical_summary.csv`.
  - Diagram arsitektur: `results/plastic_cnn_architecture.png`.
- **Antarmuka UI**: `unified_app/templates/modules/plastic/workspace.html`, `unified_app/static/js/plastic.js`, dan `unified_app/static/css/plastic.css`.

---

## 3. Prosedur Uji Mutu (Quality Assurance Testing)

Sebelum melakukan commit atau penggabungan fitur baru:
1. Jalankan seluruh rangkaian tes QA platform terpadu dari direktori akar `Unified_Inspection`:
   ```powershell
   python -m unittest tests.test_qa_suite
   ```
2. Jalankan unit test modul Bearing dari `model_development/bearing_inspection`:
   ```powershell
   python -m unittest discover -s tests -p "test_*.py"
   ```
3. Kriteria lolos uji minimal:
   - Seluruh **16 pengujian** dalam `tests/test_qa_suite.py` dan **34 unit test** pada modul Bearing menghasilkan status `OK` (`0 failures`, `0 errors`).
   - Seluruh endpoint API (`/api/v1/health`, `/api/v1/modules`, `/api/v1/inspect/*`, `/api/analytics/*`, `/api/sample/*`) merespons sesuai kontrak JSON/PNG/JPEG.
   - Tidak ada error sintaks atau impor yang rusak pada aplikasi web (`python run.py`).
