"""Tahap 1: Persiapan & pemuatan dataset citra 512x512 dengan filter CLAHE."""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Direktori utama ring_inspection dan lokasi dataset_split
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_SPLIT_DIR = BASE_DIR / "dataset_split"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


class ApplyCLAHE:
    """Filter CLAHE kustom untuk meratakan kontras & pencahayaan permukaan logam."""

    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img):
        np_img = np.array(img)              # Ubah gambar PIL menjadi array angka NumPy
        eq_img = self.clahe.apply(np_img)   # Terapkan pemerataan kontras lokal CLAHE
        return Image.fromarray(eq_img)      # Kembalikan lagi sebagai gambar PIL


def get_data_transforms(image_size=(512, 512)):
    """Urutan 5 tahap prapemrosesan gambar sebelum masuk ke model CNN."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),          # 1. Ubah ke hitam-putih (1 kanal)
        ApplyCLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),    # 2. Normalkan kontras/pencahayaan
        transforms.Resize(image_size),                        # 3. Samakan ukuran ke 512x512 piksel
        transforms.ToTensor(),                                # 4. Ubah ke Tensor PyTorch [0.0 .. 1.0]
        transforms.Normalize(mean=[0.5], std=[0.5])           # 5. Geser rentang nilai ke [-1.0 .. +1.0]
    ])


def get_data_loaders(batch_size=16, image_size=(512, 512)):
    """Membaca folder train/val/test dan membungkusnya ke DataLoader per batch."""
    transform = get_data_transforms(image_size)

    # ImageFolder otomatis memberi label urut A-Z: defect_ring=0, normal_ring=1
    train_dataset = datasets.ImageFolder(root=str(DATASET_SPLIT_DIR / "train"), transform=transform)
    val_dataset   = datasets.ImageFolder(root=str(DATASET_SPLIT_DIR / "val"),   transform=transform)
    test_dataset  = datasets.ImageFolder(root=str(DATASET_SPLIT_DIR / "test"),  transform=transform)

    # Bagi per batch (isi 16 gambar); hanya data train yang diacak tiap epoch
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    classes = train_dataset.classes  # ['defect_ring', 'normal_ring']
    return train_loader, val_loader, test_loader, classes


def verify_and_preview():
    """Menguji loader agar memastikan ukuran tensor 512x512 dan rentang nilai benar."""
    print("=== [TAHAP 1] VERIFIKASI DATA LOADER RESOLUSI 512x512 ===")
    train_loader, val_loader, test_loader, classes = get_data_loaders(batch_size=16, image_size=(512, 512))

    print(f"Kelas terdeteksi: {classes}")
    print(f"Jumlah Train : {len(train_loader.dataset)} citra ({len(train_loader)} batch)")  # type: ignore[arg-type]
    print(f"Jumlah Val   : {len(val_loader.dataset)} citra ({len(val_loader)} batch)")      # type: ignore[arg-type]
    print(f"Jumlah Test  : {len(test_loader.dataset)} citra ({len(test_loader)} batch)")    # type: ignore[arg-type]

    # Ambil 1 batch contoh untuk mengecek dimensi tensor dan nilai piksel min/max
    images, _labels = next(iter(train_loader))
    print(f"\nBentuk tensor batch: {images.shape} (Batch, Channel, Height, Width)")
    print(f"Rentang nilai piksel: min = {images.min().item():.3f}, max = {images.max().item():.3f}")
    print("=== [TAHAP 1] VERIFIKASI SELESAI: DataLoader 512x512 siap digunakan ===")


if __name__ == "__main__":
    verify_and_preview()
