"""Merapikan nama file mentah dan membuat 8 variasi augmentasi per gambar."""

from pathlib import Path                                              # Library untuk mengelola alamat folder/file (seperti path di C++)
from PIL import Image, ImageEnhance                                   # Library Pillow untuk olah gambar (putar, flip, kecerahan)

# Lokasi folder dataset_raw (naik 2 folder dari file ini -> masuk ke dataset_raw)
RAW_DIR = Path(__file__).resolve().parent.parent / "dataset_raw"      # Path absolut ke folder dataset_raw

# Daftar pasangan (nama_subfolder, awalan_nama_file)
CATEGORIES = [("defect_ring", "defect"), ("normal_ring", "normal")]   # Pasangan folder kelas dan prefix nama file

# Ekstensi gambar yang diizinkan (set = kumpulan unik)
EXTS = {".jpg", ".jpeg", ".png"}                                      # Filter ekstensi file gambar yang valid


def get_images(folder):
    files = []                                                        # Wadah kosong untuk menampung path gambar (seperti vector<Path>)
    for p in folder.iterdir():                                        # Baca semua isi folder satu per satu
        # Ambil hanya file gambar (.jpg/.jpeg/.png) dan abaikan file sementara "temp_"
        if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith("temp_"):
            files.append(p)                                           # Masukkan ke list (seperti push_back di C++)
    return sorted(files)                                              # Urutkan sesuai abjad lalu kembalikan hasilnya


def rename_files(folder, prefix):
    raw_files = get_images(folder)                                    # Ambil daftar gambar mentah di folder target
    print(f"\nProcessing {folder.name} ({len(raw_files)} raw files)...")

    # Tahap 1: Ubah semua nama ke "temp_" dulu supaya tidak bentrok nama saat diurutkan
    temp_paths = []                                                   # List penampung alamat file sementara
    for i, old_path in enumerate(raw_files, start=1):                 # Loop dengan nomor urut i mulai dari 1
        temp_path = folder / f"temp_{prefix}_{i:02d}.jpg"             # Format 2 digit, misal temp_defect_01.jpg
        old_path.rename(temp_path)                                    # Ganti nama file di folder menjadi nama sementara
        temp_paths.append(temp_path)                                  # Catat alamat file sementara ke list

    # Tahap 2: Ubah dari "temp_" ke nama resmi final (defect_01.jpg, defect_02.jpg, dst.)
    final_paths = []                                                  # List penampung alamat file final
    for i, temp_path in enumerate(temp_paths, start=1):               # Loop lagi semua file sementara
        final_path = folder / f"{prefix}_{i:02d}.jpg"                 # Buat nama final, misal defect_01.jpg
        temp_path.rename(final_path)                                  # Ganti nama file di folder menjadi nama final
        final_paths.append(final_path)                                # Catat alamat file final untuk proses augmentasi

    print(f"-> Renamed {len(final_paths)} files to {prefix}_01.jpg .. {prefix}_{len(final_paths):02d}.jpg")
    return final_paths                                                # Kembalikan daftar path final ke pemanggil


def augment_images(folder, image_paths):
    created = 0                                                       # Penghitung jumlah gambar baru hasil augmentasi
    for path in image_paths:                                          # Loop setiap gambar asli yang sudah rapi namanya
        with Image.open(path) as img:                                 # Buka gambar (otomatis ditutup saat blok selesai)
            rgb = img.convert("RGB")                                  # Pastikan format warna 3 kanal (Red, Green, Blue)
            rot90 = rgb.rotate(90)                                    # Simpan hasil putar 90 derajat (dipakai ulang di bawah)

            # Kamus (dictionary) berisi 8 variasi transformasi: {"akhiran_nama": objek_gambar}
            variants = {
                "rot90": rot90,                                                           # Putar 90 derajat
                "rot180": rgb.rotate(180),                                                # Putar 180 derajat
                "rot270": rgb.rotate(270),                                                # Putar 270 derajat
                "flipH": rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT),                  # Cermin kiri-kanan
                "flipV": rgb.transpose(Image.Transpose.FLIP_TOP_BOTTOM),                  # Cermin atas-bawah
                "rot90_flipH": rot90.transpose(Image.Transpose.FLIP_LEFT_RIGHT),          # Putar 90 + cermin
                "bright_up": ImageEnhance.Brightness(rgb).enhance(1.15),                  # Kecerahan +15%
                "bright_down": ImageEnhance.Brightness(rgb).enhance(0.85),                # Kecerahan -15%
            }

            # Simpan ke-8 variasi ke folder yang sama (path.stem = nama file tanpa .jpg)
            for suffix, variant in variants.items():                  # Iterasi setiap pasangan akhiran dan objek gambar
                variant.save(folder / f"{path.stem}_{suffix}.jpg", quality=95)  # Simpan ke JPEG kualitas 95
                created += 1                                          # Tambah counter +1 setiap berhasil simpan

    print(f"-> Augmentation complete: +{created} images (Total: {len(list(folder.iterdir()))})")


def main():
    print("=== STARTING DATASET RENAMING & AUGMENTATION ===")
    for folder_name, prefix in CATEGORIES:                            # Jalankan untuk defect_ring lalu normal_ring
        folder = RAW_DIR / folder_name                                # Gabungkan alamat dataset_raw + nama folder kelas
        if not folder.exists():                                       # Cek apakah foldernya ada di laptop
            print(f"Directory not found: {folder}")                   # Info jika folder tidak ditemukan
            continue                                                  # Lewati ke kategori berikutnya jika folder tidak ada
        final_paths = rename_files(folder, prefix)                    # Langkah 1: rapikan nama file
        augment_images(folder, final_paths)                           # Langkah 2: buat 8x variasi gambar
    print("\n=== COMPLETED ===")


# Jalankan main() hanya jika file ini dieksekusi langsung (bukan di-import file lain)
if __name__ == "__main__":                                            # Titik masuk eksekusi skrip langsung
    main()                                                            # Panggil fungsi utama
