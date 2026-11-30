"""
STAGE 6: INDUSTRIAL WEB INSPECTION APPLICATION WITH DEFECT LOCALIZATION
-----------------------------------------------------------------------
Flask-powered web interface for bearing defect classification:
1. Provides clean, modern UI featuring Google Font 'Poppins'.
2. Supports Dual Testing Modes:
   - File Upload (Drag & Drop or File Chooser)
   - Real-time Browser Webcam (Live snapshot capture)
   - One-click Sample Presets (from unseen Test set)
3. Connects directly to the Stage 5 Pure CNN Explainable AI (Grad-CAM) engine.
4. Generates side-by-side comparison:
   - Original Inspection Image
   - QC Red Dots Annotated Image (showing exact defect locations)
5. Returns real-time decision, confidence breakdown, and latency (ms).
"""

import io                                                             # Buffer memori biner untuk encode gambar Base64
import sys                                                            # Modul sistem untuk pengaturan sys.path impor
import time                                                           # Pengukur latensi inferensi berpresisi tinggi
import socket                                                         # Modul jaringan standar
import base64                                                         # Encoder/decoder gambar Base64 untuk API web
from pathlib import Path                                              # Pengelola path file/folder lintas OS
from PIL import Image                                                 # Library Pillow untuk membaca/menulis citra
from flask import Flask, render_template, request, jsonify, send_file  # Komponen web server Flask

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent                 # Folder akar ring_inspection
if str(PROJECT_ROOT) not in sys.path:                                 # Cek apakah PROJECT_ROOT sudah terdaftar
    sys.path.insert(0, str(PROJECT_ROOT))                             # Tambahkan agar impor step05_inference berhasil

from step05_inference.defect_localizer import DefectLocalizer         # Impor mesin inferensi & metrologi Ring

app = Flask(                                                          # Inisialisasi aplikasi Flask standalone Ring
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),         # Lokasi folder template HTML
    static_folder=str(Path(__file__).parent / "static")               # Lokasi folder aset statis CSS/JS
)

# Initialize localizer with best checkpoint
try:
    localizer = DefectLocalizer()                                     # Muat model PureCNN & siapkan DefectLocalizer
    print("[INFO] Explainable AI Localizer initialized successfully for Web Application.")
except Exception as e:                                                # Tangkap error jika bobot belum ada atau rusak
    localizer = None                                                  # Tandai localizer belum siap
    print(f"[WARN] Could not initialize localizer: {e}")


def pil_to_base64(pil_img, format="JPEG"):
    """
    Encodes a PIL image into a Base64 data URL string for web rendering.
    """
    buffer = io.BytesIO()                                             # Buat buffer memori RAM sementara
    pil_img.save(buffer, format=format, quality=92)                   # Simpan citra PIL ke buffer sebagai JPEG kualitas 92
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")     # Encode byte menjadi teks Base64 UTF-8
    return f"data:image/jpeg;base64,{encoded}"                        # Kembalikan string Data URL siap tampil di <img>


@app.route("/")
def index():
    """
    Renders main inspection dashboard.
    """
    return render_template("index.html")                              # Render halaman utama dashboard inspeksi


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Accepts image file or base64 data URL, runs Pure CNN inference + Grad-CAM localization,
    and returns dual images (original + red dot annotated) along with QC telemetry.
    """
    if localizer is None:                                             # Tolak permintaan jika model gagal dimuat saat startup
        return jsonify({"error": "Model checkpoint is not loaded. Train the model first."}), 500

    pil_img = None                                                    # Variabel penampung citra input PIL

    # Handle standard multipart file upload
    if "file" in request.files:                                       # Jika klien mengirim file lewat form multipart
        file = request.files["file"]                                  # Ambil objek file dari request
        if file.filename != "":                                       # Pastikan nama file tidak kosong
            try:
                pil_img = Image.open(file.stream).convert("RGB")      # Buka stream gambar & konversi ke RGB
            except Exception as e:                                    # Tangani file korup atau bukan gambar
                return jsonify({"error": f"Invalid image file format: {str(e)}"}), 400

    # Handle base64 encoded image (e.g. from browser webcam capture)
    elif request.is_json and "image_base64" in request.json:          # Jika klien mengirim JSON berisi Base64 (kamera)
        data_url = request.json["image_base64"]                       # Ambil string data URL Base64
        try:
            if "," in data_url:                                       # Pisahkan header "data:image/...;base64," jika ada
                header, encoded = data_url.split(",", 1)              # Ambil bagian payload Base64 saja
            else:
                encoded = data_url                                    # Gunakan langsung jika tanpa header Data URL
            img_bytes = base64.b64decode(encoded)                     # Dekode teks Base64 kembali menjadi byte gambar
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")  # Buka sebagai citra PIL RGB
        except Exception as e:                                        # Tangani jika string Base64 tidak valid
            return jsonify({"error": f"Failed to decode base64 image: {str(e)}"}), 400

    if pil_img is None:                                               # Kembalikan HTTP 400 jika tidak ada gambar dikirim
        return jsonify({"error": "No image provided. Please upload an image or use webcam."}), 400

    # Sensitivity configuration (lower = catches more fine/subtle defects)
    sensitivity = 0.25                                                # Nilai sensitivitas bawaan
    if "sensitivity" in request.form:                                 # Cek parameter sensitivitas dari form-data
        try:
            sensitivity = float(request.form["sensitivity"])          # Konversi ke float
        except ValueError:                                            # Abaikan jika input bukan angka
            pass
    elif request.is_json and "sensitivity" in request.json:           # Cek parameter sensitivitas dari body JSON
        try:
            sensitivity = float(request.json["sensitivity"])          # Konversi ke float
        except ValueError:
            pass

    # Resolusi matriks metrologi (fiksasi default 512x512)
    VALID_GRID_DIMS = {128, 256, 512, 1024, 2048, 4096}               # Daftar resolusi grid matriks yang diizinkan
    grid_dim = 512                                                    # Resolusi default matriks disparitas 512x512
    if "grid_dim" in request.form:                                    # Cek parameter grid_dim dari form-data
        try:
            gd = int(request.form["grid_dim"])                        # Konversi ke integer
            if gd in VALID_GRID_DIMS:                                 # Gunakan hanya jika termasuk resolusi valid
                grid_dim = gd
        except ValueError:
            pass
    elif request.is_json and "grid_dim" in request.json:              # Cek parameter grid_dim dari body JSON
        try:
            gd = int(request.json["grid_dim"])                        # Konversi ke integer
            if gd in VALID_GRID_DIMS:                                 # Validasi terhadap set resolusi
                grid_dim = gd
        except ValueError:
            pass

    # Run inference + defect localization
    start_time = time.perf_counter()                                  # Catat waktu mulai inferensi
    result = localizer.inspect_and_mark(                              # Jalankan klasifikasi CNN + matriks + bounding box
        pil_img, sensitivity=sensitivity, grid_dim=grid_dim
    )
    end_time = time.perf_counter()                                    # Catat waktu selesai inferensi
    latency_ms = (end_time - start_time) * 1000.0                     # Hitung total latensi dalam milidetik

    orig_b64 = pil_to_base64(result["original_image"])                # Encode citra input asli ke Base64
    annotated_b64 = pil_to_base64(result["annotated_image"])          # Encode citra hasil beranotasi ke Base64

    # Encode all multi-layer metrology views
    views_b64 = {                                                     # Encode seluruh lapisan filter & matriks ke Base64
        name: pil_to_base64(img) for name, img in result.get("views", {}).items()
    }

    return jsonify({                                                  # Kembalikan respons JSON terstruktur ke frontend
        "status": "success",                                          # Status eksekusi berhasil
        "decision": result["decision"],                               # Keputusan QC: PASS / REJECT
        "is_defect": result["is_defect"],                             # Boolean status cacat
        "confidence": round(result["confidence"], 2),                 # Persentase keyakinan dibulatkan 2 desimal
        "predicted_class": result["predicted_class"],                 # Nama kelas prediksi ('defect_ring'/'normal_ring')
        "latency_ms": round(latency_ms, 2),                           # Waktu proses dalam ms
        "num_defect_markers": result["num_defect_markers"],           # Jumlah kotak cacat terdeteksi
        "original_image": orig_b64,                                   # Gambar asli Base64
        "annotated_image": annotated_b64,                             # Gambar beranotasi kotak merah Base64
        "views": views_b64,                                           # Semua layer filter (CLAHE, Black-Hat, Sobel, Matrix)
        "metrics": result.get("metrics", {}),                         # Ringkasan metrik numerik matriks
        "filter_metadata": result.get("filter_metadata", {}),         # Penjelasan ilmiah tiap filter industri
        "probabilities": {                                            # Distribusi probabilitas kedua kelas
            k: round(v, 2) for k, v in result["probabilities"].items()
        }
    })


@app.route("/api/sample/<sample_type>")
def get_sample(sample_type):
    """
    Returns a sample image from the test set for quick testing.
    sample_type: 'defect' or 'normal'
    """
    test_dir = PROJECT_ROOT / "dataset_split" / "test"                # Lokasi folder dataset uji
    target_folder = "defect_ring" if sample_type == "defect" else "normal_ring"  # Pilih subfolder kelas
    folder_path = test_dir / target_folder                            # Gabungkan path lengkap folder sampel

    if not folder_path.exists():                                      # Jika folder test tidak ditemukan
        return jsonify({"error": "Sample folder not found"}), 404

    samples = list(folder_path.glob("*.jpg"))                         # Ambil daftar seluruh gambar .jpg di folder
    if not samples:                                                   # Jika folder kosong
        return jsonify({"error": "No samples available"}), 404

    return send_file(str(samples[0]), mimetype="image/jpeg")          # Kirim gambar pertama sebagai file JPEG


@app.route("/api/analytics/confusion_matrix")
def get_confusion_matrix_img():
    """
    Returns the scientifically computed Confusion Matrix image (Stage 4).
    """
    cm_path = PROJECT_ROOT / "results" / "04_confusion_matrix.png"    # Path gambar Confusion Matrix Stage 4
    if cm_path.exists():                                              # Jika file tersedia
        return send_file(str(cm_path), mimetype="image/png")          # Kirim file PNG ke browser
    return jsonify({"error": "Confusion matrix image not found"}), 404


@app.route("/api/analytics/training_history")
def get_training_history_img():
    """
    Returns the 15-Epoch Training Loss & Validation Accuracy curve (Stage 3).
    """
    hist_path = PROJECT_ROOT / "results" / "03_training_history.png"  # Path gambar kurva loss & akurasi Stage 3
    if hist_path.exists():                                            # Jika file tersedia
        return send_file(str(hist_path), mimetype="image/png")        # Kirim file PNG ke browser
    return jsonify({"error": "Training history image not found"}), 404


@app.route("/api/analytics/metrics")
def get_benchmark_metrics():
    """
    Returns quantitative academic metrics for Master's Degree (S2) defense presentation.
    """
    return jsonify({                                                  # Kembalikan ringkasan metrik akademik dalam JSON
        "dataset": {
            "total_images": 432,                                      # Total citra hasil augmentasi 9x
            "resolution": "1200x1200 Native px",                      # Resolusi asli kamera smartphone
            "train": 306,                                             # Jumlah data training
            "val": 54,                                                # Jumlah data validasi
            "test": 72,                                               # Jumlah data uji
            "balance": "50% Normal vs 50% Defect (Symmetrical)"       # Komposisi kelas seimbang
        },
        "model": {
            "architecture": "Pure 7-Stage CNN (From Scratch)",        # Nama arsitektur model
            "input_resolution": "512x512 Grayscale CLAHE",            # Resolusi input ke CNN
            "trainable_parameters": 585250,                           # Total bobot terlatih
            "model_size_mb": 2.24,                                    # Ukuran arsitektur bobot
            "best_epoch": 14,                                         # Epoch terbaik saat validasi
            "val_accuracy": 100.00                                    # Akurasi validasi terbaik (%)
        },
        "test_performance": {
            "total_test_samples": 72,                                 # Total sampel uji
            "overall_accuracy": 95.83,                                # Akurasi uji keseluruhan (%)
            "normal_precision": 92.31,                                # Presisi kelas normal (%)
            "normal_recall": 100.00,                                  # Recall kelas normal (%)
            "defect_precision": 100.00,                               # Presisi kelas cacat (%)
            "defect_recall": 91.67,                                   # Recall kelas cacat (%)
            "false_positive_rate": 0.00,                              # Tingkat false positive (%)
            "confusion_matrix": {
                "tp_defect": 33,                                      # True Positive cacat
                "fn_defect": 3,                                       # False Negative cacat
                "tn_normal": 36,                                      # True Negative normal
                "fp_normal": 0                                        # False Positive normal
            }
        }
    })


if __name__ == "__main__":                                            # Jalankan server jika app.py dipanggil langsung
    from step06_web_app.ssl_util import get_or_create_ssl_cert, get_local_ip  # Impor utilitas SSL & IP lokal

    use_https = "--https" in sys.argv                                 # Cek flag --https di command line
    local_ip = get_local_ip()                                         # Ambil IP LAN komputer
    ssl_context = None                                                # Default tanpa SSL

    if use_https:                                                     # Jika mode HTTPS diminta
        certs = get_or_create_ssl_cert()                              # Siapkan sertifikat self-signed
        if certs:                                                     # Jika berhasil dibuat/dimuat
            ssl_context = certs                                       # Pasang tuple path sertifikat

    print("\n" + "=" * 68)
    print("      BEARING DEFECT INSPECTION WEB APPLICATION RUNNING")
    print("=" * 68)
    if use_https:                                                     # Cetak info URL HTTPS
        print("   Mode: [HTTPS - SECURE FOR MOBILE CAMERAS]")
        print(f"   [Laptop Browser]     https://localhost:5000")
        print(f"   [Mobile Same Wi-Fi]  https://{local_ip}:5000")
    else:                                                             # Cetak info URL HTTP
        print("   Mode: [HTTP - STANDARD LOCAL]")
        print("   [Laptop Browser]     http://localhost:5000")
        print(f"   [Mobile Same Wi-Fi]  http://{local_ip}:5000")
        print("\n   TIPS: Jalankan dengan --https untuk mengaktifkan kamera di HP:")
        print("      python app.py --https")
    print("=" * 68)
    print("   Press CTRL+C in terminal to stop the server.\n")

    if ssl_context:                                                   # Jalankan Flask dengan HTTPS
        app.run(host="0.0.0.0", port=5000, debug=False, ssl_context=ssl_context)
    else:                                                             # Jalankan Flask dengan HTTP standar
        app.run(host="0.0.0.0", port=5000, debug=False)
