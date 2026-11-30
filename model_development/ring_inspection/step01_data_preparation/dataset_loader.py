"""Tahap 1: Persiapan & pemuatan dataset citra 512x512 dengan filter CLAHE."""

from pathlib import Path                                              # Library untuk mengelola alamat folder/file secara aman lintas OS
import numpy as np                                                    # Library array numerik (mengubah gambar PIL menjadi matriks angka)
import cv2                                                            # Library OpenCV (digunakan untuk filter CLAHE)
from PIL import Image                                                 # Library Pillow untuk membuka/mengonversi objek gambar PIL
from torchvision import datasets, transforms                          # Modul torchvision untuk membaca folder dataset & transformasi citra
from torch.utils.data import DataLoader                               # Pembungkus dataset agar bisa dimuat per batch saat training/evaluasi

# Direktori utama ring_inspection dan lokasi folder hasil pembagian dataset
BASE_DIR = Path(__file__).resolve().parent.parent                     # Naik 2 tingkat dari file ini -> folder ring_inspection
DATASET_SPLIT_DIR = BASE_DIR / "dataset_split"                        # Lokasi folder dataset_split (berisi train, val, test)
RESULTS_DIR = BASE_DIR / "results"                                    # Lokasi folder results untuk menyimpan output evaluasi
RESULTS_DIR.mkdir(parents=True, exist_ok=True)                        # Buat folder results otomatis jika belum ada


class ApplyCLAHE:
    """Filter CLAHE kustom untuk meratakan kontras & pencahayaan permukaan logam."""

    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit                                  # Batas penguatan kontras agar noise tidak ikut membesar
        self.tile_grid_size = tile_grid_size                          # Ukuran grid lokal (8x8 petak) untuk pemerataan kontras
        self.clahe = cv2.createCLAHE(                                 # Inisialisasi objek CLAHE dari OpenCV
            clipLimit=clip_limit,                                     # Terapkan parameter batas klip kontras
            tileGridSize=tile_grid_size,                              # Terapkan parameter ukuran grid lokal
        )

    def __call__(self, img):
        np_img = np.array(img)                                        # Ubah gambar PIL menjadi array angka NumPy (2D grayscale)
        eq_img = self.clahe.apply(np_img)                             # Terapkan pemerataan kontras lokal CLAHE pada matriks piksel
        return Image.fromarray(eq_img)                                # Kembalikan hasil array menjadi objek gambar PIL lagi


def get_data_transforms(image_size=(512, 512)):
    """Urutan 5 tahap prapemrosesan gambar sebelum masuk ke model CNN."""
    return transforms.Compose([                                       # Gabungkan beberapa langkah transformasi berurutan
        transforms.Grayscale(num_output_channels=1),                  # 1. Ubah citra ke grayscale (1 kanal warna)
        ApplyCLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),            # 2. Ratakan kontras & pencahayaan logam dengan CLAHE
        transforms.Resize(image_size),                                # 3. Samakan resolusi gambar menjadi 512x512 piksel
        transforms.ToTensor(),                                        # 4. Ubah ke Tensor PyTorch & skala piksel ke [0.0 .. 1.0]
        transforms.Normalize(mean=[0.5], std=[0.5])                   # 5. Geser rentang nilai ke [-1.0 .. +1.0] agar training stabil
    ])


def get_data_loaders(batch_size=16, image_size=(512, 512)):
    """Membaca folder train/val/test dan membungkusnya ke DataLoader per batch."""
    transform = get_data_transforms(image_size)                       # Siapkan pipeline prapemrosesan 512x512

    # ImageFolder otomatis membaca subfolder kelas & memberi label urut A-Z: defect_ring=0, normal_ring=1
    train_dataset = datasets.ImageFolder(root=str(DATASET_SPLIT_DIR / "train"), transform=transform)  # Muat data latih
    val_dataset   = datasets.ImageFolder(root=str(DATASET_SPLIT_DIR / "val"),   transform=transform)  # Muat data validasi
    test_dataset  = datasets.ImageFolder(root=str(DATASET_SPLIT_DIR / "test"),  transform=transform)  # Muat data uji

    # Bagi dataset per batch (misal 16 gambar sekali proses); hanya data train yang diacak tiap epoch
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)   # Acak urutan saat training
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)  # Urutan tetap saat validasi
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)  # Urutan tetap saat evaluasi test

    classes = train_dataset.classes                                   # Ambil daftar nama kelas: ['defect_ring', 'normal_ring']
    return train_loader, val_loader, test_loader, classes             # Kembalikan ketiga DataLoader dan daftar kelasnya


def verify_and_preview():
    """Menguji loader agar memastikan ukuran tensor 512x512 dan rentang nilai benar."""
    print("=== [TAHAP 1] VERIFIKASI DATA LOADER RESOLUSI 512x512 ===")
    train_loader, val_loader, test_loader, classes = get_data_loaders(  # Panggil loader dengan konfigurasi standar
        batch_size=16, image_size=(512, 512)                          # Ukuran batch 16 dan resolusi 512x512
    )

    print(f"Kelas terdeteksi: {classes}")                             # Tampilkan nama kelas
    print(f"Jumlah Train : {len(train_loader.dataset)} citra ({len(train_loader)} batch)")  # type: ignore[arg-type]
    print(f"Jumlah Val   : {len(val_loader.dataset)} citra ({len(val_loader)} batch)")      # type: ignore[arg-type]
    print(f"Jumlah Test  : {len(test_loader.dataset)} citra ({len(test_loader)} batch)")    # type: ignore[arg-type]

    # Ambil 1 batch contoh pertama dari train_loader untuk mengecek dimensi tensor dan nilai piksel min/max
    images, _labels = next(iter(train_loader))                        # Ambil batch pertama dari iterator train_loader
    print(f"\nBentuk tensor batch: {images.shape} (Batch, Channel, Height, Width)")  # Harus (16, 1, 512, 512)
    print(f"Rentang nilai piksel: min = {images.min().item():.3f}, max = {images.max().item():.3f}")  # Harus sekitar [-1, 1]
    print("=== [TAHAP 1] VERIFIKASI SELESAI: DataLoader 512x512 siap digunakan ===")


# Jalankan verify_and_preview() hanya jika file ini dijalankan langsung (bukan saat di-import oleh train.py/evaluate.py)
if __name__ == "__main__":                                            # Titik masuk eksekusi skrip langsung
    verify_and_preview()                                              # Panggil fungsi verifikasi loader
