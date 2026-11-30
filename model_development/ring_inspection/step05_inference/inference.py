"""
STAGE 5: DUAL-MODE INDUSTRIAL INFERENCE & QUALITY INSPECTION
------------------------------------------------------------
Provides both Offline (File Upload / Manual Selection) and Online (Real-Time Camera)
quality inspection capabilities using the trained Pure CNN architecture:

1. Mode 1: File Upload / Offline Inspection
   - Select image via native Windows file dialog or command-line path.
   - Standardized preprocessing: Grayscale 1-channel, 128x128 resize, [0.0, 1.0] tensor.
   - Softmax decision with confidence percentage and latency measurement.
   - Generates visual inspection card saved to results/05_inference_result.png.

2. Mode 2: Real-Time Live Camera Inspection
   - Streams live video from USB webcam or industrial camera via OpenCV.
   - Displays a center inspection reticle (Region of Interest - ROI).
   - Real-time continuous inference with HUD overlay:
     * Green Reticle: PASS (NORMAL)
     * Red Reticle: REJECT (DEFECT)
     * Real-time FPS and latency (ms) counters.
   - Interactive controls: [Q] Quit, [S] Save Snapshot, [SPACE] Freeze/Inspect frame.
"""

import sys                                                            # Modul sistem untuk pengaturan sys.path impor
import time                                                           # Pengukur waktu proses & FPS kamera
import argparse                                                       # Parser argumen baris perintah (CLI)
from pathlib import Path                                              # Pengelola path file/folder lintas OS
from PIL import Image                                                 # Library Pillow untuk manipulasi citra
import torch                                                          # Framework PyTorch untuk inferensi CNN
import torch.nn.functional as F                                       # Fungsi Softmax PyTorch
from torchvision import transforms                                    # Pipeline transformasi citra torchvision
import matplotlib.pyplot as plt                                       # Library plotting kartu hasil inspeksi

# Ensure project root is in sys.path for robust package imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent                 # Folder akar modul ring_inspection
if str(PROJECT_ROOT) not in sys.path:                                 # Cek apakah PROJECT_ROOT sudah terdaftar
    sys.path.insert(0, str(PROJECT_ROOT))                             # Daftarkan agar impor step02_model_architecture valid

from step02_model_architecture.pure_cnn import PureCNN                # Impor arsitektur PureCNN

# Target classes matching dataset indexing
CLASS_NAMES = ["defect_ring", "normal_ring"]                          # Indeks 0 = defect_ring, 1 = normal_ring

# Standardized preprocessing transform identical to training validation pipeline
INFERENCE_TRANSFORM = transforms.Compose([                            # Pipeline transformasi gambar untuk CLI/kamera
    transforms.Grayscale(num_output_channels=1),                      # Ubah ke grayscale 1 kanal
    transforms.Resize((128, 128)),                                    # Ubah ukuran citra ke 128x128 piksel
    transforms.ToTensor(),                                            # Konversi ke Tensor PyTorch [0.0 .. 1.0]
])


class RingDefectDetector:
    """
    Industrial defect inspection engine powered by Pure CNN architecture.
    """

    def __init__(self, checkpoint_path=None, device=None):
        """
        Initializes the model, loads checkpoint weights, and sets eval mode.
        """
        self.device = device or torch.device(                         # Pilih GPU CUDA jika tersedia, else CPU
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.checkpoint_path = checkpoint_path or (                   # Lokasi default bobot model terbaik
            PROJECT_ROOT / "saved_models" / "pure_cnn_best.pt"
        )

        if not self.checkpoint_path.exists():                         # Hentikan dengan pesan jelas jika bobot belum ada
            raise FileNotFoundError(
                f"Model checkpoint not found at: {self.checkpoint_path}\n"
                "Please run training first: python step03_training/train.py"
            )

        # Initialize network architecture
        self.model = PureCNN(num_classes=len(CLASS_NAMES)).to(self.device)  # Inisialisasi PureCNN di device

        # Load pre-trained weights
        checkpoint = torch.load(                                      # Muat file bobot .pt dari disk
            self.checkpoint_path, map_location=self.device
        )
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])  # Muat state_dict dari checkpoint dictionary
        else:
            self.model.load_state_dict(checkpoint)                    # Muat langsung jika hanya berupa state_dict

        self.model.eval()                                             # Set mode evaluasi (nonaktifkan dropout)

    def predict_image(self, pil_image):
        """
        Runs inference directly on an in-memory PIL image.

        Args:
            pil_image (PIL.Image.Image): Input image.

        Returns:
            dict: Inspection prediction, decision, probabilities, and latency.
        """
        tensor_img = INFERENCE_TRANSFORM(pil_image).unsqueeze(0).to(self.device)  # Tambah dimensi batch (1, 1, H, W)

        start_time = time.perf_counter()                              # Catat waktu mulai inferensi
        with torch.no_grad():                                         # Matikan autograd demi kecepatan
            outputs = self.model(tensor_img)                          # Forward pass menghasilkan skor logits
            probabilities = F.softmax(outputs, dim=1).cpu().numpy()[0]  # Ubah logits ke probabilitas (%)
        end_time = time.perf_counter()                                # Catat waktu selesai inferensi

        latency_ms = (end_time - start_time) * 1000.0                 # Hitung latensi dalam milidetik
        predicted_idx = int(probabilities.argmax())                   # Ambil indeks probabilitas terbesar
        predicted_label = CLASS_NAMES[predicted_idx]                  # Ambil nama kelas prediksi
        confidence = float(probabilities[predicted_idx]) * 100.0      # Konversi skor keyakinan ke persen

        is_defect = (predicted_label == "defect_ring")                # Tandai True jika prediksi defect_ring
        decision = "REJECT (DEFECT)" if is_defect else "PASS (NORMAL)"  # Label keputusan QC

        return {                                                      # Kembalikan hasil prediksi lengkap
            "predicted_class": predicted_label,
            "decision": decision,
            "confidence": confidence,
            "probabilities": {
                CLASS_NAMES[i]: float(probabilities[i]) * 100.0
                for i in range(len(CLASS_NAMES))
            },
            "latency_ms": latency_ms,
            "raw_image": pil_image
        }

    def predict_file(self, image_path):
        """
        Runs inference on an image file loaded from disk.
        """
        image_path = Path(image_path)                                 # Konversi string path menjadi objek Path
        if not image_path.exists():                                   # Validasi keberadaan file gambar
            raise FileNotFoundError(f"Target image not found at: {image_path}")

        pil_img = Image.open(image_path).convert("RGB")               # Buka file gambar dan konversi ke RGB
        res = self.predict_image(pil_img)                             # Jalankan inferensi pada gambar tersebut
        res["image_path"] = str(image_path)                           # Sertakan alamat file sumber ke hasil
        return res                                                    # Kembalikan dictionary hasil inspeksi


def visualize_inspection(results, output_path=None):
    """
    Renders an inspection dashboard for visual quality control logging.
    """
    output_path = output_path or (                                    # Tentukan lokasi default output visualisasi
        PROJECT_ROOT / "results" / "05_inference_result.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)             # Buat folder results jika belum tersedia

    n_samples = len(results)                                          # Hitung jumlah sampel yang akan ditampilkan
    fig, axes = plt.subplots(1, n_samples, figsize=(5.5 * n_samples, 5.5))  # Buat subplot berdampingan
    if n_samples == 1:                                                # Pastikan axes selalu berupa list saat 1 sampel
        axes = [axes]

    for ax, res in zip(axes, results):                                # Iterasi tiap panel dan hasil inspeksi
        img = res["raw_image"]                                        # Ambil citra asli
        decision = res["decision"]                                    # Ambil teks keputusan
        confidence = res["confidence"]                                # Ambil persentase keyakinan
        latency = res["latency_ms"]                                   # Ambil waktu proses (ms)

        is_defect = "REJECT" in decision                              # Cek apakah keputusan REJECT
        badge_color = "#D32F2F" if is_defect else "#2E7D32"           # Merah untuk REJECT, hijau untuk PASS

        ax.imshow(img, cmap="gray")                                   # Tampilkan gambar pada subplot
        ax.axis("off")                                                # Sembunyikan angka sumbu X dan Y

        title_text = f"[{decision}]\nConf: {confidence:.2f}% | Latency: {latency:.2f} ms"
        ax.set_title(                                                 # Pasang judul status di atas gambar
            title_text,
            fontsize=11,
            fontweight="bold",
            color=badge_color,
            pad=10
        )

    plt.tight_layout()                                                # Rapikan tata letak margin
    try:
        plt.savefig(output_path, dpi=200, bbox_inches="tight")        # Simpan kartu inspeksi 200 DPI
        print(f"\n[INFO] Inspection visualization saved to: {output_path}")
    except PermissionError:                                           # Tangani jika file sedang dibuka di viewer
        alt_path = output_path.parent / "05_inference_result_latest.png"
        plt.savefig(alt_path, dpi=200, bbox_inches="tight")           # Simpan ke file cadangan
        print(f"\n[INFO] Primary file locked. Saved to: {alt_path}")
    plt.close()                                                       # Tutup figure matplotlib


def open_file_dialog_and_inspect(detector):
    """
    Opens native OS file chooser to allow uploading and inspecting any bearing photo.
    """
    try:
        import tkinter as tk                                          # Library GUI bawaan Python untuk dialog file
        from tkinter import filedialog                                # Modul pemilih file native Windows
    except ImportError:                                               # Tangani jika tkinter tidak tersedia
        print("[ERROR] Tkinter is not available. Please pass --image path/to/file instead.")
        return

    root = tk.Tk()                                                    # Buat jendela akar Tkinter sementara
    root.withdraw()                                                   # Sembunyikan jendela utama kosong
    root.attributes("-topmost", True)                                 # Pastikan dialog muncul di paling depan layar

    print("\n[INFO] Opening file selection dialog. Please choose a bearing image...")
    file_path = filedialog.askopenfilename(                           # Tampilkan dialog pilih file gambar
        title="Select Bearing Image for Inspection",
        filetypes=[
            ("Image Files", "*.jpg;*.jpeg;*.png;*.bmp;*.tiff"),
            ("All Files", "*.*")
        ]
    )
    root.destroy()                                                    # Hancurkan jendela Tkinter setelah selesai

    if not file_path:                                                 # Jika pengguna menekan Cancel
        print("[INFO] No file selected. Canceled.")
        return

    print(f"\n[INSPECTING] File: {file_path}")
    res = detector.predict_file(file_path)                            # Jalankan prediksi pada file terpilih

    print("\n" + "=" * 60)
    print("                QC INSPECTION REPORT")
    print("=" * 60)
    print(f"File       : {Path(file_path).name}")
    print(f"Decision   : {res['decision']}")
    print(f"Confidence : {res['confidence']:.2f}%")
    print(f"Latency    : {res['latency_ms']:.2f} ms")
    print(f"Breakdown  : Defect: {res['probabilities']['defect_ring']:.2f}% | "
          f"Normal: {res['probabilities']['normal_ring']:.2f}%")
    print("=" * 60)

    visualize_inspection([res])                                       # Simpan kartu hasil visualisasi


def run_realtime_camera(detector, camera_index=0):
    """
    Streams live video from camera, crops inspection center ROI, and overlays real-time HUD.
    """
    try:
        import cv2                                                    # Impor OpenCV untuk akses kamera webcam
    except ImportError:                                               # Tampilkan pesan instalasi jika cv2 tidak ada
        print("\n" + "=" * 65)
        print("[ERROR] OpenCV (cv2) is not installed in your Python environment.")
        print("To enable real-time camera inspection, please install it via:")
        print("    pip install opencv-python")
        print("=" * 65 + "\n")
        return

    cap = cv2.VideoCapture(camera_index)                              # Buka koneksi ke kamera sesuai indeks
    if not cap.isOpened():                                            # Cek apakah kamera berhasil dibuka
        print(f"[ERROR] Could not open camera with index {camera_index}.")
        print("Please ensure your webcam or USB camera is connected and not in use by another app.")
        return

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)                            # Atur lebar tangkapan kamera ke 640 px
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)                           # Atur tinggi tangkapan kamera ke 480 px

    print("\n" + "=" * 65)
    print("       STAGE 5: REAL-TIME CAMERA QC INSPECTION STARTED")
    print("=" * 65)
    print("Controls:")
    print("  [Q]     : Quit inspection stream")
    print("  [S]     : Save current frame snapshot to results/")
    print("  [SPACE] : Pause / Resume live inspection")
    print("=" * 65 + "\n")

    is_paused = False                                                 # Status jeda tampilan kamera
    prev_frame_time = time.time()                                     # Penanda waktu untuk menghitung FPS
    last_res = None                                                   # Penyimpan hasil prediksi frame terakhir

    while True:                                                       # Loop pembacaan frame kamera secara terus-menerus
        if not is_paused:                                             # Jika tidak sedang di-pause
            ret, frame = cap.read()                                   # Ambil satu frame gambar dari kamera
            if not ret:                                               # Hentikan jika gagal membaca frame
                print("[ERROR] Failed to grab frame from camera.")
                break

            # Frame dimensions
            h, w, _ = frame.shape                                     # Ambil tinggi & lebar frame kamera

            # Define central inspection Region of Interest (ROI) - square box
            box_size = int(min(h, w) * 0.60)                          # Ukuran kotak fokus ROI = 60% sisi terpendek
            x1 = (w - box_size) // 2                                  # Koordinat X kiri kotak ROI di tengah layar
            y1 = (h - box_size) // 2                                  # Koordinat Y atas kotak ROI di tengah layar
            x2 = x1 + box_size                                        # Koordinat X kanan kotak ROI
            y2 = y1 + box_size                                        # Koordinat Y bawah kotak ROI

            # Extract ROI and convert to PIL Image
            roi = frame[y1:y2, x1:x2]                                 # Potong area gambar di dalam kotak ROI
            rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)            # Konversi warna BGR OpenCV ke RGB
            pil_roi = Image.fromarray(rgb_roi)                        # Ubah array ROI menjadi objek PIL Image

            # Perform inference on central ROI
            last_res = detector.predict_image(pil_roi)                # Prediksi cacat pada area ROI tersebut

        curr_frame_time = time.time()                                 # Catat waktu frame saat ini
        fps = 1.0 / max(curr_frame_time - prev_frame_time, 1e-5)      # Hitung Frame Per Second (hindari bagi nol)
        prev_frame_time = curr_frame_time                             # Perbarui waktu frame sebelumnya

        display_frame = frame.copy()                                  # Salin frame untuk menggambar overlay HUD

        if last_res is not None:                                      # Jika sudah ada hasil prediksi
            is_defect = "REJECT" in last_res["decision"]              # Cek apakah hasil prediksi REJECT
            hud_color = (0, 0, 220) if is_defect else (0, 180, 0)     # Merah untuk Defect, Hijau untuk Normal (BGR)

            # Draw central targeting reticle
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), hud_color, 3)  # Gambar kotak bidik ROI

            # Draw top HUD Banner
            cv2.rectangle(display_frame, (0, 0), (w, 55), (20, 20, 20), -1)  # Pita gelap banner di atas
            banner_text = f"DECISION: {last_res['decision']} | CONF: {last_res['confidence']:.1f}%"
            cv2.putText(display_frame, banner_text, (15, 35),         # Tulis status keputusan & confidence
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, hud_color, 2, cv2.LINE_AA)

            # Draw bottom telemetry info
            telemetry_text = f"Latency: {last_res['latency_ms']:.1f}ms | FPS: {fps:.1f} | [Q]: Quit [S]: Save [SPACE]: Freeze"
            cv2.putText(display_frame, telemetry_text, (15, h - 15),  # Tulis latensi, FPS, dan tombol kontrol
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

            if is_paused:                                             # Tampilkan label jika mode pause aktif
                cv2.putText(display_frame, "[PAUSED / INSPECTION FROZEN]", (x1 + 10, y1 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Industrial Quality Control - Bearing Defect Inspection", display_frame)

        key = cv2.waitKey(1) & 0xFF                                   # Baca tombol keyboard yang ditekan (1 ms)
        if key == ord('q') or key == 27:                              # Tekan 'q' atau ESC untuk keluar
            break
        elif key == ord(' '):                                         # Tekan Spasi untuk pause/lanjut
            is_paused = not is_paused
        elif key == ord('s'):                                         # Tekan 's' untuk simpan snapshot frame
            snap_path = PROJECT_ROOT / "results" / f"snapshot_{int(time.time())}.jpg"
            cv2.imwrite(str(snap_path), display_frame)                # Simpan frame beranotasi ke folder results/
            print(f"[SNAPSHOT] Saved inspection frame to: {snap_path}")

    cap.release()                                                     # Lepaskan perangkat kamera
    cv2.destroyAllWindows()                                           # Tutup seluruh jendela tampilan OpenCV
    print("[INFO] Real-time camera inspection session ended.")


def run_automated_demo(detector):
    """
    Demonstrates inspection on unseen test set samples.
    """
    test_dir = PROJECT_ROOT / "dataset_split" / "test"                # Lokasi folder dataset uji
    defect_samples = list((test_dir / "defect_ring").glob("*.jpg"))   # Ambil daftar sampel cacat
    normal_samples = list((test_dir / "normal_ring").glob("*.jpg"))   # Ambil daftar sampel normal

    if not defect_samples or not normal_samples:                      # Cek ketersediaan sampel uji
        print("[WARN] Test directory samples not found.")
        return

    selected = [defect_samples[0], normal_samples[0]]                 # Ambil 1 sampel defect dan 1 sampel normal
    results = []                                                      # Penampung hasil inspeksi demo

    print("\n" + "=" * 65)
    print("         RUNNING AUTOMATED TEST DATASET DEMO")
    print("=" * 65)

    for path in selected:                                             # Uji kedua sampel terpilih
        res = detector.predict_file(path)                             # Jalankan inferensi dari file
        results.append(res)                                           # Simpan hasil ke list
        marker = "[REJECT]" if "REJECT" in res["decision"] else "[PASS]"
        print(f"\nSample     : {path.name}")
        print(f"Status     : {marker} {res['decision']}")
        print(f"Confidence : {res['confidence']:.2f}%")
        print(f"Latency    : {res['latency_ms']:.2f} ms")
        print(f"Breakdown  : Defect: {res['probabilities']['defect_ring']:.2f}% | "
              f"Normal: {res['probabilities']['normal_ring']:.2f}%")

    print("\n" + "=" * 65)
    visualize_inspection(results)                                     # Buat gambar kartu perbandingan demo


def main():
    parser = argparse.ArgumentParser(                                 # Siapkan parser argumen CLI
        description="Industrial Ring Defect Inspection System"
    )
    parser.add_argument("--image", type=str, default=None, help="Path to single image file for inspection")
    parser.add_argument("--upload", action="store_true", help="Open Windows File Dialog to select and upload an image")
    parser.add_argument("--camera", action="store_true", help="Start Real-Time Camera / Webcam inspection stream")
    parser.add_argument("--camera-id", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--demo", action="store_true", help="Run automated inspection on test dataset samples")
    args = parser.parse_args()                                        # Baca argumen dari terminal

    detector = RingDefectDetector()                                   # Inisialisasi detektor model PureCNN

    if args.image:                                                    # Jika argumen --image diberikan
        res = detector.predict_file(args.image)                       # Prediksi file gambar dari argumen
        print("\n" + "=" * 55)
        print("          INSPECTION REPORT")
        print("=" * 55)
        print(f"File       : {res['image_path']}")
        print(f"Decision   : {res['decision']}")
        print(f"Confidence : {res['confidence']:.2f}%")
        print(f"Latency    : {res['latency_ms']:.2f} ms")
        print("=" * 55)
        visualize_inspection([res])
        return

    if args.upload:                                                   # Jika argumen --upload diberikan
        open_file_dialog_and_inspect(detector)                        # Buka dialog pilih file Windows
        return

    if args.camera:                                                   # Jika argumen --camera diberikan
        run_realtime_camera(detector, camera_index=args.camera_id)    # Mulai inspeksi kamera langsung
        return

    if args.demo:                                                     # Jika argumen --demo diberikan
        run_automated_demo(detector)                                  # Jalankan demo otomatis pada sampel uji
        return

    # Interactive Menu if launched without CLI arguments
    print("\n" + "=" * 60)
    print("   INDUSTRIAL QUALITY INSPECTION SYSTEM: BEARING DEFECT")
    print("=" * 60)
    print("  [1] Upload / Select Image File (Windows File Dialog)")
    print("  [2] Real-Time Camera Inspection (Live Webcam Feed)")
    print("  [3] Automated Demo on Unseen Test Dataset Samples")
    print("  [0] Exit")
    print("=" * 60)

    try:
        choice = input("Enter your choice [1/2/3/0]: ").strip()       # Baca pilihan menu pengguna dari terminal
    except (EOFError, KeyboardInterrupt):                             # Tangani jika pengguna membatalkan input (Ctrl+C)
        return

    if choice == "1":                                                 # Pilihan 1: dialog pilih file
        open_file_dialog_and_inspect(detector)
    elif choice == "2":                                               # Pilihan 2: kamera real-time
        run_realtime_camera(detector, camera_index=args.camera_id)
    elif choice == "3":                                               # Pilihan 3: demo otomatis dataset test
        run_automated_demo(detector)
    else:                                                             # Pilihan 0 atau lainnya: keluar
        print("[INFO] Exiting inspection system. Goodbye.")


if __name__ == "__main__":                                            # Jalankan main() hanya jika skrip dipanggil langsung
    main()                                                            # Eksekusi program CLI
