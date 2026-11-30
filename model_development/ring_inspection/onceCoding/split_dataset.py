"""Membagi dataset teraugmentasi ke folder train (01-17), val (18-20), dan test (21-24)."""

import shutil                                                         # Library untuk menyalin file (copy2 mempertahankan metadata)
from pathlib import Path                                              # Library untuk mengelola alamat folder/file

# BASE_DIR = folder ring_inspection (naik 2 folder dari script ini)
BASE_DIR = Path(__file__).resolve().parent.parent                     # Path absolut ke folder ring_inspection
RAW_DIR = BASE_DIR / "dataset_raw"                                    # Folder sumber berisi gambar hasil augmentasi
SPLIT_DIR = BASE_DIR / "dataset_split"                                # Folder tujuan hasil pembagian train/val/test

CATEGORIES = ["defect_ring", "normal_ring"]                           # Nama 2 folder kelas
EXTS = {".jpg", ".jpeg", ".png"}                                      # Ekstensi gambar yang diizinkan

# Aturan pembagian berdasarkan nomor ID sampel (01..24) agar tidak terjadi data leakage
SPLITS = {
    "train": set(range(1, 18)),                                       # ID 01 sampai 17 masuk ke train
    "val": set(range(18, 21)),                                        # ID 18 sampai 20 masuk ke val
    "test": set(range(21, 25)),                                       # ID 21 sampai 24 masuk ke test
}


def get_split(file_path):
    parts = file_path.stem.split("_")                                 # Pecah nama file berdasarkan "_", misal "defect_01_rot90" -> ["defect", "01", "rot90"]
    if len(parts) < 2 or not parts[1][:2].isdigit():                  # Pastikan bagian kedua diawali 2 digit angka
        return None                                                   # Jika format nama tidak sesuai, kembalikan None (kosong)
    sample_id = int(parts[1][:2])                                     # Ubah teks angka ("01") menjadi integer (1)
    for split_name, ids in SPLITS.items():                            # Cek nomor sampel masuk kelompok mana
        if sample_id in ids:                                          # Jika ID cocok dengan set di split ini
            return split_name                                         # Kembalikan "train", "val", atau "test"
    return None                                                       # Kembalikan None jika ID di luar rentang 01..24


def split_category(folder_name):
    src_folder = RAW_DIR / folder_name                                # Alamat folder sumber, misal .../dataset_raw/defect_ring
    if not src_folder.exists():                                       # Cek apakah folder sumber ada
        print(f"Directory not found: {src_folder}")                   # Info jika folder sumber tidak ditemukan
        return                                                        # Keluar dari fungsi lebih awal

    # Buat otomatis folder tujuan train/val/test jika belum ada
    for split_name in SPLITS:                                         # Iterasi tiap nama split (train, val, test)
        (SPLIT_DIR / split_name / folder_name).mkdir(parents=True, exist_ok=True)  # Buat folder beserta induknya

    counts = {"train": 0, "val": 0, "test": 0}                        # Penghitung jumlah file per split
    files = [p for p in src_folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS]  # Kumpulkan semua file gambar valid
    print(f"\nProcessing {folder_name} ({len(files)} files)...")

    for src in files:                                                 # Loop semua gambar di folder sumber
        target = get_split(src)                                       # Tentukan tujuan ("train", "val", atau "test")
        if target:                                                    # Jika tujuannya valid (bukan None)
            shutil.copy2(src, SPLIT_DIR / target / folder_name / src.name)  # Salin file ke folder tujuan
            counts[target] += 1                                       # Tambah hitungan sesuai folder tujuannya

    print(f"-> Train: {counts['train']} | Val: {counts['val']} | Test: {counts['test']} | Total: {sum(counts.values())}")


def main():
    print("=== STARTING DATASET SPLIT ===")
    for folder_name in CATEGORIES:                                    # Jalankan pembagian untuk defect_ring lalu normal_ring
        split_category(folder_name)                                   # Proses penyalinan untuk satu kelas
    print("\n=== COMPLETED ===")


# Jalankan main() hanya jika file ini dieksekusi langsung
if __name__ == "__main__":                                            # Titik masuk eksekusi skrip langsung
    main()                                                            # Panggil fungsi utama
