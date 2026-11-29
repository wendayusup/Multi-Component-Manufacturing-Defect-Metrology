# Plastic Defect Inspection Module (`plastic_inspection`)

Modul deteksi cacat injeksi plastik berbasis **Single-Class Feature Pyramid Network (FPN) CNN** (`PlasticDetector`), terintegrasi ke platform `Unified_Inspection` melalui `unified_app/adapters/plastic_adapter.py`.

---

## 1. Arsitektur & Spesifikasi Model

- **Definisi Model & Decoder:** [models/detector.py](models/detector.py) (`213,477` trainable parameters)
  - **Input Preprocessing:** EXIF transpose, konversi RGB, *scale-preserved letterbox canvas padding* ke `768×768` (warna padding `114,114,114`), margin refleksi `64 px` saat inferensi, normalisasi `/ 255.0`.
  - **Multi-Scale FPN Backbone:**
    - `fine` (`3→16 s=2`, `16→32 s=2`, `32→32 s=1`) → `(32, 192, 192)` (`14,416` param)
    - `middle` (`32→48 s=2`, `48→48 s=1`) → `(48, 96, 96)` (`34,752` param), *bilinear upsample ×2*
    - `deep` (`48→64 s=2`, `64→64 s=1`, `64→64 s=1`) → `(64, 48, 48)` (`101,760` param), *bilinear upsample ×4*
  - **Feature Fusion (`fuse`):** Concat `144` channel @ `192×192` → `Conv2d(144→48, 3×3) + BatchNorm2d(48) + ReLU` (`62,304` param).
  - **Dual Heads (`STRIDE=4`):**
    - `center`: `Conv2d(48→1, 1×1)` + Sigmoid heatmap (`49` param, cutoff threshold `0.2781`).
    - `geometry`: `Conv2d(48→4, 1×1)` (`196` param) memprediksi offset `(dx, dy)` dan dimensi kotak `(w, h)`.
  - **Post-Processing:** Decode koordinat ke resolusi foto asli + Non-Maximum Suppression (`IoU = 0.45`, maks `100` kotak).
- **Checkpoint & Environment:** `models/plastic_defect_detector.pt` (`876 KB`, Epoch `18`) dan `models/environment.json` (`torch 2.14.1+cu130`, `side=768`, `seed=42`), hasil ekspor dari notebook Google Colab `PlasticDefection_Detector.ipynb`.

---

## 2. Struktur Direktori

```text
plastic_inspection/
├── models/
│   ├── detector.py                    # Arsitektur PlasticDetector FPN CNN & NMS decoder
│   ├── plastic_defect_detector.pt     # Checkpoint PyTorch terlatih (Epoch 18, 876 KB)
│   └── environment.json               # Metadata versi environment Colab & seed
├── dataset/                           # Dataset train, valid & test + _annotations.coco.json
├── samples/                           # Sampel cepat defect & normal
├── results/
│   ├── plastic_cnn_architecture.png   # Diagram arsitektur FPN CNN
│   ├── plastic_confusion_matrix.png   # Confusion matrix test set (N=40)
│   ├── plastic_correlation_matrix.png # Matriks korelasi fitur Pearson (N=40)
│   ├── plastic_statistical_dashboard.png # Dashboard performa 4-panel (N=40)
│   └── plastic_statistical_summary.csv   # Rekap angka evaluasi per citra uji
├── plastic_statistical_report.py      # Skrip generator evaluasi & grafik statistik lokal
└── README.md
```

---

## 3. Evaluasi Statistik Lokal (`plastic_statistical_report.py`)

Untuk menjalankan ulang evaluasi pada dataset uji (`N=40`, `20` defect & `20` normal, `125` GT boxes) dan memperbarui grafik statistik di `results/`:

```bash
cd model_development/plastic_inspection
python plastic_statistical_report.py
```

---

## 4. Ringkasan Hasil & Arsitektur (`results/`)

![Plastic FPN CNN Architecture](results/plastic_cnn_architecture.png)

![Plastic Statistical Dashboard](results/plastic_statistical_dashboard.png)

| Correlation Matrix (`N=40`) | Confusion Matrix (`N=40`) |
| :---: | :---: |
| ![Plastic Correlation Matrix](results/plastic_correlation_matrix.png) | ![Plastic Confusion Matrix](results/plastic_confusion_matrix.png) |
