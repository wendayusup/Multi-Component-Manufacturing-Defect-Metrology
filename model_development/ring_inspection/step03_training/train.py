"""
STAGE 3: MODEL TRAINING & OPTIMIZATION PIPELINE
------------------------------------------------
Trains the Pure CNN architecture with strict reproducibility and stability:
1. Sets deterministic random seeds across PyTorch and NumPy for consistent results.
2. Loads batched Train and Validation data from Stage 1 (dataset_loader).
3. Initializes the Pure CNN model with Batch Normalization from Stage 2 (pure_cnn).
4. Employs Cross-Entropy Loss, Adam Optimizer with L2 Regularization (Weight Decay),
   and a dynamic Learning Rate Scheduler (ReduceLROnPlateau).
5. Tracks both Validation Loss and Accuracy to prevent model over-sensitivity.
6. Saves the optimal model checkpoint to saved_models/pure_cnn_best.pt.
7. Generates training performance curves saved to results/03_training_history.png.
"""

import os                                                             # Modul sistem operasi standar
import sys                                                            # Modul sistem untuk manipulasi sys.path impor
import random                                                         # Generator angka acak bawaan Python
from pathlib import Path                                              # Pengelola alamat path file/folder lintas OS
import numpy as np                                                    # Library numerik untuk penguncian seed & array
import torch                                                          # Framework PyTorch untuk training CNN
import torch.nn as nn                                                 # Modul fungsi loss dan layer neural network
import torch.optim as optim                                           # Modul optimizer (Adam, SGD, dll.)
from torch.optim.lr_scheduler import ReduceLROnPlateau                # Scheduler penurun learning rate otomatis saat stagnan
import matplotlib.pyplot as plt                                       # Library plotting grafik kurva loss & akurasi

# Ensure project root is in sys.path for robust package imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent                 # Naik 2 tingkat -> folder ring_inspection
if str(PROJECT_ROOT) not in sys.path:                                 # Cek apakah root sudah ada di daftar path impor
    sys.path.insert(0, str(PROJECT_ROOT))                             # Tambahkan root agar impor step01/step02 berhasil

from step01_data_preparation.dataset_loader import get_data_loaders   # Impor fungsi pemuat DataLoader CLAHE 512x512
from step02_model_architecture.pure_cnn import PureCNN                # Impor arsitektur model PureCNN 7-tahap


# -------------------------------------------------------------
# REPRODUCIBILITY SEED CONFIGURATION
# -------------------------------------------------------------
def set_seed(seed=42):
    """
    Enforces deterministic execution across all random number generators
    to guarantee consistent, repeatable training results.
    """
    random.seed(seed)                                                 # Kunci seed generator acak bawaan Python
    np.random.seed(seed)                                              # Kunci seed generator acak NumPy
    torch.manual_seed(seed)                                           # Kunci seed CPU PyTorch
    if torch.cuda.is_available():                                     # Jika GPU CUDA tersedia
        torch.cuda.manual_seed(seed)                                  # Kunci seed GPU aktif
        torch.cuda.manual_seed_all(seed)                              # Kunci seed semua GPU yang terpasang
    torch.backends.cudnn.deterministic = True                         # Paksa algoritma cuDNN bersifat deterministik
    torch.backends.cudnn.benchmark = False                            # Matikan auto-tuner acak cuDNN demi konsistensi


# -------------------------------------------------------------
# HIGH-PRECISION HYPERPARAMETERS
# -------------------------------------------------------------
BATCH_SIZE = 16                                                       # Jumlah citra per langkah update bobot
IMAGE_SIZE = (512, 512)                                               # Resolusi input citra Grayscale CLAHE
LEARNING_RATE = 0.0003                                                # Laju belajar awal Adam yang halus & stabil
WEIGHT_DECAY = 1e-4                                                   # Regularisasi L2 untuk menekan overfitting
EPOCHS = 15                                                           # Total epoch pelatihan optimal pada 512x512
RANDOM_SEED = 42                                                      # Nilai seed tetap untuk hasil deterministik

# Hardware acceleration setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Gunakan GPU CUDA jika ada, selain itu CPU

# Output directory paths
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"                      # Folder penyimpanan bobot checkpoint terbaik
RESULTS_DIR = PROJECT_ROOT / "results"                                # Folder penyimpanan grafik kurva training
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)                   # Buat folder saved_models jika belum ada
RESULTS_DIR.mkdir(parents=True, exist_ok=True)                        # Buat folder results jika belum ada


def train_model():
    """
    Executes the enhanced training workflow with dynamic scheduling,
    loss-aware checkpoint saving, and deterministic reproducibility.
    """
    # 1. Lock random seeds
    set_seed(RANDOM_SEED)                                             # Terapkan penguncian seed sebelum inisialisasi bobot

    print("=== [STAGE 3] INITIALIZING REPRODUCIBLE ENHANCED TRAINING ===")
    print(f"Random Seed   : {RANDOM_SEED} (Locked for deterministic results)")
    print(f"Device        : {DEVICE}")
    print(f"Target Epochs : {EPOCHS}")
    print(f"Batch Size    : {BATCH_SIZE}")
    print(f"Learning Rate : {LEARNING_RATE}")
    print(f"Weight Decay  : {WEIGHT_DECAY}\n")

    # 2. Load Train and Validation sets
    train_loader, val_loader, _, classes = get_data_loaders(          # Muat DataLoader train & val (abaikan test_loader)
        batch_size=BATCH_SIZE, image_size=IMAGE_SIZE                  # Gunakan ukuran batch 16 dan citra 512x512
    )
    num_classes = len(classes)                                        # Hitung jumlah kelas target (2 kelas)
    print(f"Classes ({num_classes}): {classes}")

    # 3. Instantiate Enhanced Pure CNN Model
    model = PureCNN(in_channels=1, num_classes=num_classes).to(DEVICE)  # Buat model PureCNN & pindahkan ke CPU/GPU

    # 4. Loss function, Optimizer with Weight Decay, and LR Scheduler
    criterion = nn.CrossEntropyLoss()                                 # Fungsi loss Cross-Entropy untuk klasifikasi 2 kelas
    optimizer = optim.Adam(                                           # Optimizer Adam dengan regularisasi L2
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = ReduceLROnPlateau(                                    # Turunkan LR 0.5x jika val_loss stagnan 2 epoch
        optimizer, mode="min", factor=0.5, patience=2
    )

    # Tracking metrics
    history = {                                                       # Kamus pencatat metrik tiap epoch untuk plotting
        "train_loss": [],                                             # Daftar nilai loss training per epoch
        "train_acc": [],                                              # Daftar akurasi training (%) per epoch
        "val_loss": [],                                               # Daftar nilai loss validasi per epoch
        "val_acc": []                                                 # Daftar akurasi validasi (%) per epoch
    }

    best_val_loss = float("inf")                                      # Rekor loss validasi terendah (awal = tak hingga)
    best_val_acc = 0.0                                                # Rekor akurasi validasi tertinggi
    best_epoch = 0                                                    # Nomor epoch tempat model terbaik disimpan
    best_model_path = SAVED_MODELS_DIR / "pure_cnn_best.pt"           # Path file checkpoint model terbaik (.pt)

    print("----------------------------------------------------------------------")
    print(f"{'Epoch':<10} | {'Train Loss':<12} | {'Train Acc':<12} | {'Val Loss':<12} | {'Val Acc':<10}")
    print("----------------------------------------------------------------------")

    # -------------------------------------------------------------
    # 5. TRAINING & VALIDATION LOOP
    # -------------------------------------------------------------
    for epoch in range(1, EPOCHS + 1):                                # Ulangi pelatihan dari epoch 1 sampai EPOCHS
        # --- TRAINING PHASE ---
        model.train()                                                 # Aktifkan mode training (BatchNorm & Dropout aktif)
        running_train_loss = 0.0                                      # Akumulator total loss training dalam 1 epoch
        correct_train = 0                                             # Penghitung jumlah prediksi benar pada train
        total_train = 0                                               # Penghitung total sampel train dalam 1 epoch

        for images, labels in train_loader:                           # Iterasi setiap batch gambar & label training
            images, labels = images.to(DEVICE), labels.to(DEVICE)     # Pindahkan tensor batch ke device (CPU/GPU)

            optimizer.zero_grad()                                     # Nol-kan gradien sisa iterasi sebelumnya
            outputs = model(images)                                   # Forward pass -> hasilkan logits prediksi
            loss = criterion(outputs, labels)                         # Hitung nilai Cross-Entropy loss
            loss.backward()                                           # Backpropagation -> hitung gradien bobot
            optimizer.step()                                          # Perbarui bobot model menggunakan optimizer Adam

            running_train_loss += loss.item() * images.size(0)        # Akumulasi loss dikali ukuran batch
            _, predicted = torch.max(outputs, 1)                      # Ambil indeks kelas dengan skor logit tertinggi
            total_train += labels.size(0)                             # Tambahkan jumlah sampel batch ke total
            correct_train += (predicted == labels).sum().item()       # Tambahkan jumlah tebakan benar pada batch

        epoch_train_loss = running_train_loss / total_train           # Rata-rata loss training pada epoch ini
        epoch_train_acc = (correct_train / total_train) * 100.0       # Persentase akurasi training pada epoch ini

        # --- VALIDATION PHASE ---
        model.eval()                                                  # Aktifkan mode evaluasi (Dropout mati)
        running_val_loss = 0.0                                        # Akumulator total loss validasi
        correct_val = 0                                               # Penghitung tebakan benar pada validasi
        total_val = 0                                                 # Penghitung total sampel validasi

        with torch.no_grad():                                         # Matikan pelacakan gradien agar hemat memori & cepat
            for images, labels in val_loader:                         # Iterasi setiap batch validasi
                images, labels = images.to(DEVICE), labels.to(DEVICE) # Pindahkan batch ke device
                outputs = model(images)                               # Forward pass validasi
                loss = criterion(outputs, labels)                     # Hitung loss validasi

                running_val_loss += loss.item() * images.size(0)      # Akumulasi loss validasi
                _, predicted = torch.max(outputs, 1)                  # Ambil kelas prediksi tertinggi
                total_val += labels.size(0)                           # Tambahkan jumlah sampel validasi
                correct_val += (predicted == labels).sum().item()     # Hitung tebakan benar validasi

        epoch_val_loss = running_val_loss / total_val                 # Rata-rata loss validasi epoch ini
        epoch_val_acc = (correct_val / total_val) * 100.0             # Persentase akurasi validasi epoch ini

        # Step scheduler based on validation loss
        scheduler.step(epoch_val_loss)                                # Evaluasi apakah learning rate perlu diturunkan

        # Record history
        history["train_loss"].append(epoch_train_loss)                # Simpan train loss ke riwayat
        history["train_acc"].append(epoch_train_acc)                  # Simpan train accuracy ke riwayat
        history["val_loss"].append(epoch_val_loss)                    # Simpan val loss ke riwayat
        history["val_acc"].append(epoch_val_acc)                      # Simpan val accuracy ke riwayat

        print(
            f"{epoch:02d}/{EPOCHS:02d}      | "
            f"{epoch_train_loss:<12.4f} | "
            f"{epoch_train_acc:>6.2f}%      | "
            f"{epoch_val_loss:<12.4f} | "
            f"{epoch_val_acc:>6.2f}%"
        )

        # Checkpoint: Save model when validation loss reaches new low OR high accuracy with balanced loss
        is_best_loss = epoch_val_loss < best_val_loss                 # Cek apakah val_loss mencetak rekor terendah baru
        is_top_acc = (epoch_val_acc >= best_val_acc) and (epoch_val_loss < 0.5)  # Atau akurasi top dengan loss sehat

        if is_best_loss or is_top_acc:                                # Jika salah satu kondisi terbaik terpenuhi
            if is_best_loss:                                          # Perbarui rekor val_loss terendah
                best_val_loss = epoch_val_loss                        # Simpan angka val_loss baru
            if epoch_val_acc > best_val_acc:                          # Perbarui rekor akurasi validasi tertinggi
                best_val_acc = epoch_val_acc                          # Simpan angka val_acc baru
            best_epoch = epoch                                        # Catat nomor epoch terbaik

            with open(best_model_path, "wb") as f:                    # Buka file checkpoint dalam mode tulis biner
                torch.save({                                          # Simpan dictionary bobot & metadata training
                    "epoch": best_epoch,                              # Epoch saat checkpoint disimpan
                    "model_state_dict": model.state_dict(),           # Seluruh bobot parameter PureCNN
                    "optimizer_state_dict": optimizer.state_dict(),   # State optimizer Adam
                    "val_loss": epoch_val_loss,                       # Nilai validation loss saat disimpan
                    "val_accuracy": epoch_val_acc,                    # Nilai validation accuracy saat disimpan
                    "classes": classes                                # Urutan nama kelas ['defect_ring', 'normal_ring']
                }, f)

    print("----------------------------------------------------------------------")
    print(f"\n[INFO] Best Epoch Selected           : {best_epoch:02d}")
    print(f"[INFO] Best Validation Accuracy      : {best_val_acc:.2f}%")
    print(f"[INFO] Lowest Validation Loss        : {best_val_loss:.4f}")
    print(f"[INFO] Optimal model checkpoint saved: {best_model_path}")

    # -------------------------------------------------------------
    # 6. GENERATE AND SAVE TRAINING CURVES
    # -------------------------------------------------------------
    epochs_range = range(1, EPOCHS + 1)                               # Sumbu X dari epoch 1 hingga EPOCHS
    plt.figure(figsize=(12, 5))                                       # Buat kanvas gambar ukuran 12x5 inci

    # Loss Curve
    plt.subplot(1, 2, 1)                                              # Pilih panel kiri (1 baris, 2 kolom, indeks 1)
    plt.plot(epochs_range, history["train_loss"], label="Train Loss", color="royalblue", linewidth=2)
    plt.plot(epochs_range, history["val_loss"], label="Val Loss", color="crimson", linewidth=2, linestyle="--")
    plt.title("Loss vs. Epochs", fontsize=12, fontweight="bold")      # Judul grafik loss
    plt.xlabel("Epochs")                                              # Label sumbu X
    plt.ylabel("Loss (Cross-Entropy)")                                # Label sumbu Y
    plt.legend()                                                      # Tampilkan legenda garis
    plt.grid(True, linestyle=":", alpha=0.6)                          # Tampilkan garis bantu grid tipis

    # Accuracy Curve
    plt.subplot(1, 2, 2)                                              # Pilih panel kanan (indeks 2)
    plt.plot(epochs_range, history["train_acc"], label="Train Accuracy", color="royalblue", linewidth=2)
    plt.plot(epochs_range, history["val_acc"], label="Val Accuracy", color="crimson", linewidth=2, linestyle="--")
    plt.title("Accuracy vs. Epochs", fontsize=12, fontweight="bold")  # Judul grafik akurasi
    plt.xlabel("Epochs")                                              # Label sumbu X
    plt.ylabel("Accuracy (%)")                                        # Label sumbu Y
    plt.legend()                                                      # Tampilkan legenda garis
    plt.grid(True, linestyle=":", alpha=0.6)                          # Tampilkan garis bantu grid tipis

    plt.tight_layout()                                                # Rapikan jarak antar subplot agar tidak bertabrakan
    history_plot_path = RESULTS_DIR / "03_training_history.png"       # Path output gambar kurva training
    plt.savefig(history_plot_path, dpi=150)                           # Simpan gambar dengan resolusi 150 DPI
    plt.close()                                                       # Tutup figure matplotlib untuk membebaskan RAM

    print(f"[INFO] Updated training plot saved to: {history_plot_path}")
    print("=== [STAGE 3] SUCCESS: Training pipeline complete ===")


if __name__ == "__main__":                                            # Jalankan hanya jika dieksekusi langsung
    train_model()                                                     # Mulai pipeline pelatihan model
