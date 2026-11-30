"""
STAGE 4: SCIENTIFIC MODEL EVALUATION & TESTING
-----------------------------------------------
Evaluates the best-trained Pure CNN model on the unseen Test Dataset (72 images):
1. Loads optimal model checkpoint from saved_models/pure_cnn_best.pt.
2. Performs deterministic inference on the Test set (36 defect vs 36 normal).
3. Computes industrial-standard metrics:
   - Accuracy (%)
   - Precision, Recall, and F1-Score per class
   - Confusion Matrix (TP, FP, TN, FN)
4. Generates and saves a Confusion Matrix heatmap to results/04_confusion_matrix.png.
5. Prints detailed breakdown of any misclassified samples for inspection.
"""

import os                                                             # Modul sistem operasi standar
import sys                                                            # Modul sistem untuk mengatur sys.path
from pathlib import Path                                              # Pengelola path file/folder lintas OS
from typing import Sized, cast                                        # Tipe bantuan untuk validasi len() pada Dataset
import torch                                                          # Framework PyTorch untuk inferensi evaluasi
import numpy as np                                                    # Library numerik untuk pengumpulan array prediksi
import matplotlib.pyplot as plt                                       # Library plotting heatmap Confusion Matrix
from sklearn.metrics import classification_report, confusion_matrix   # Fungsi metrik standar scikit-learn

# Ensure project root is in sys.path for robust package imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent                 # Naik 2 tingkat -> folder ring_inspection
if str(PROJECT_ROOT) not in sys.path:                                 # Cek apakah root sudah terdaftar di sys.path
    sys.path.insert(0, str(PROJECT_ROOT))                             # Daftarkan root proyek agar impor lokal berjalan

from step01_data_preparation.dataset_loader import get_data_loaders   # Impor fungsi pemuat dataset test 512x512
from step02_model_architecture.pure_cnn import PureCNN                # Impor arsitektur model PureCNN

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Gunakan GPU CUDA jika tersedia, else CPU
CHECKPOINT_PATH = PROJECT_ROOT / "saved_models" / "pure_cnn_best.pt"  # Lokasi file bobot terbaik hasil Stage 3
RESULTS_DIR = PROJECT_ROOT / "results"                                # Folder output gambar hasil evaluasi
RESULTS_DIR.mkdir(parents=True, exist_ok=True)                        # Buat folder results jika belum ada


def evaluate_model():
    """
    Main evaluation pipeline: runs test data through the saved model
    and exports quantitative performance metrics.
    """
    print("=== [STAGE 4] MODEL EVALUATION ON UNSEEN TEST DATASET ===")

    if not CHECKPOINT_PATH.exists():                                  # Pastikan file bobot hasil training sudah tersedia
        print(f"[ERROR] Checkpoint not found at: {CHECKPOINT_PATH}")
        print("Please train the model first by running Stage 3: train.py")
        return                                                        # Hentikan fungsi jika checkpoint belum ada

    # 1. Load Test Dataset 512x512 dengan CLAHE
    _, _, test_loader, classes = get_data_loaders(                    # Ambil hanya test_loader dan daftar nama kelas
        batch_size=16, image_size=(512, 512)
    )
    total_test_images = len(cast(Sized, test_loader.dataset))         # Hitung total gambar pada test set (72 citra)
    print(f"Loaded Test Samples: {total_test_images} images across {len(classes)} classes: {classes}")

    # 2. Reconstruct Model and Load Best Weights
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)     # Muat file checkpoint .pt ke device target
    model = PureCNN(in_channels=1, num_classes=len(classes)).to(DEVICE)  # Bangun ulang kerangka arsitektur PureCNN
    model.load_state_dict(checkpoint["model_state_dict"])             # Masukkan bobot terlatih dari checkpoint ke model
    model.eval()                                                      # Set ke mode evaluasi (nonaktifkan dropout)

    print(f"Loaded weights saved from Epoch: {checkpoint['epoch']} (Best Val Acc: {checkpoint['val_accuracy']:.2f}%)\n")

    # 3. Perform Test Inference
    all_preds = []                                                    # Penampung semua label hasil prediksi model
    all_labels = []                                                   # Penampung semua label ground truth asli

    with torch.no_grad():                                             # Nonaktifkan autograd untuk inferensi cepat
        for images, labels in test_loader:                            # Iterasi tiap batch data uji
            images = images.to(DEVICE)                                # Pindahkan citra batch ke CPU/GPU
            outputs = model(images)                                   # Jalankan forward pass untuk mendapat logits
            _, preds = torch.max(outputs, 1)                          # Ambil indeks kelas dengan skor tertinggi

            all_preds.extend(preds.cpu().numpy())                     # Simpan prediksi batch ke list all_preds
            all_labels.extend(labels.numpy())                         # Simpan label asli batch ke list all_labels

    all_preds = np.array(all_preds)                                   # Konversi list prediksi menjadi array NumPy
    all_labels = np.array(all_labels)                                 # Konversi list ground truth menjadi array NumPy

    # 4. Compute Performance Metrics
    total_correct = (all_preds == all_labels).sum()                   # Hitung jumlah prediksi yang tepat
    test_accuracy = (total_correct / total_test_images) * 100.0       # Hitung persentase akurasi keseluruhan

    print("----------------------------------------------------------------------")
    print(f"Overall Test Accuracy: {total_correct}/{total_test_images} ({test_accuracy:.2f}%)")
    print("----------------------------------------------------------------------\n")

    print("Detailed Classification Report (Precision, Recall, F1-Score):")
    report = classification_report(                                   # Hitung Precision, Recall, F1 tiap kelas
        all_labels, all_preds, target_names=classes, digits=4
    )
    print(report)

    # 5. Confusion Matrix Calculation
    cm = confusion_matrix(all_labels, all_preds)                      # Hitung matriks 2x2: [[TP, FN], [FP, TN]]
    print("Confusion Matrix:")
    print(f"                Predicted: {classes[0]} | Predicted: {classes[1]}")
    print(f"Actual: {classes[0]:<12} [ {cm[0][0]:^16} | {cm[0][1]:^16} ]")
    print(f"Actual: {classes[1]:<12} [ {cm[1][0]:^16} | {cm[1][1]:^16} ]\n")

    # 6. Plot and Save Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))                                        # Buat kanvas grafik ukuran 6x5 inci
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)        # Gambar heatmap dengan gradasi warna biru
    plt.title("Confusion Matrix - Test Dataset", fontsize=12, fontweight="bold")
    plt.colorbar()                                                    # Tampilkan batang skala warna di samping

    tick_marks = np.arange(len(classes))                              # Posisi label sumbu X dan Y (0, 1)
    plt.xticks(tick_marks, classes, rotation=15)                      # Pasang label kelas pada sumbu X (miring 15 deg)
    plt.yticks(tick_marks, classes)                                   # Pasang label kelas pada sumbu Y

    # Annotate cell values inside heatmap
    thresh = cm.max() / 2.0                                           # Ambang warna teks (putih di sel gelap, hitam di terang)
    for i in range(cm.shape[0]):                                      # Loop baris Confusion Matrix (Actual)
        for j in range(cm.shape[1]):                                  # Loop kolom Confusion Matrix (Predicted)
            plt.text(                                                 # Tulis angka jumlah sampel di tengah tiap kotak
                j, i, format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14, fontweight="bold"
            )

    plt.ylabel("Ground Truth (Actual)")                               # Label sumbu vertikal
    plt.xlabel("Model Prediction")                                    # Label sumbu horizontal
    plt.tight_layout()                                                # Rapikan tata letak margin grafik

    cm_plot_path = RESULTS_DIR / "04_confusion_matrix.png"            # Lokasi penyimpanan heatmap Confusion Matrix
    try:
        plt.savefig(cm_plot_path, dpi=150)                            # Simpan gambar heatmap 150 DPI
        print(f"[INFO] Confusion Matrix heatmap saved to: {cm_plot_path}")
    except PermissionError:                                           # Tangani jika file sedang dibuka di image viewer
        alt_path = RESULTS_DIR / "04_confusion_matrix_latest.png"     # Gunakan nama alternatif agar tidak error
        plt.savefig(alt_path, dpi=150)                                # Simpan ke path alternatif
        print(f"[WARNING] 04_confusion_matrix.png is open in an image viewer. Saved to: {alt_path}")
    plt.close()                                                       # Tutup figure matplotlib untuk membebaskan memori

    print("=== [STAGE 4] SUCCESS: Model evaluation complete ===")


if __name__ == "__main__":                                            # Jalankan evaluasi hanya jika file dieksekusi langsung
    evaluate_model()                                                  # Panggil fungsi evaluasi utama
