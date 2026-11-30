"""
STATISTICAL ANALYSIS, CORRELATION MATRIX & VISUAL DASHBOARD FOR RING
----------------------------------------------------------------------------
Generates quantitative statistics and visual figures across the Test Dataset:
1. Correlation Matrix Heatmap (CNN Prob, Sobel Gradient, Black-Hat p95,
   Disparity Matrix Mean/Max, Box Count, Ground Truth).
2. 4-Panel Statistical Dashboard:
   - Confusion Matrix (Dual-Gate) & Classification Metrics
   - Scatter Plot: CNN Defect Probability (%) vs Sobel Gradient (Gate 2 Th=26.0)
   - Feature Distribution (Normal vs Defect)
   - Gate Contribution & Average Defect Boxes per Class
3. Exports figures to `results/ring_correlation_matrix.png` and
   `results/ring_statistical_dashboard.png`.
"""

import sys                                                            # Modul sistem untuk pengaturan path impor
import csv                                                            # Modul standar Python untuk menulis file CSV
from pathlib import Path                                              # Pengelola alamat folder/file lintas OS
import numpy as np                                                    # Library numerik untuk array & korelasi Pearson
import matplotlib.pyplot as plt                                       # Library untuk menggambar heatmap & dashboard 4-panel

# Ensure Unified_Inspection root is on sys.path
RING_ROOT = Path(__file__).resolve().parent.parent                    # Folder akar modul ring_inspection
UNIFIED_ROOT = RING_ROOT.parent.parent                                # Folder akar proyek Unified_Inspection
if str(UNIFIED_ROOT) not in sys.path:                                 # Pastikan Unified_Inspection ada di sys.path
    sys.path.insert(0, str(UNIFIED_ROOT))                             # Daftarkan agar impor unified_app berhasil
if str(RING_ROOT) not in sys.path:                                    # Pastikan ring_inspection ada di sys.path
    sys.path.insert(0, str(RING_ROOT))                                # Daftarkan agar impor modul lokal berhasil

from unified_app.adapters.ring_adapter import RingAdapter             # Impor adapter Ring yang menjalankan Dual-Gate lengkap


def compute_pearson_corr(data_matrix: np.ndarray) -> np.ndarray:
    """Computes Pearson correlation matrix for columns of data_matrix."""
    return np.corrcoef(data_matrix, rowvar=False)                     # Hitung matriks korelasi Pearson antar kolom fitur


def main():
    test_dir = RING_ROOT / "dataset_split" / "test"                   # Lokasi folder dataset uji (72 citra)
    results_dir = RING_ROOT / "results"                               # Folder tujuan ekspor grafik & CSV statistik
    results_dir.mkdir(parents=True, exist_ok=True)                    # Buat folder results jika belum ada

    if not test_dir.exists():                                         # Validasi keberadaan folder dataset uji
        print(f"[ERROR] Test dataset directory not found: {test_dir}")
        return                                                        # Keluar jika dataset tidak ditemukan

    print("=== [RING STATISTICAL REPORT] Initializing RingAdapter ===")
    adapter = RingAdapter()                                           # Inisialisasi RingAdapter (memuat model & localizer)
    if not adapter.is_ready:                                          # Periksa apakah model berhasil dimuat
        print(f"[ERROR] RingAdapter failed to load: {adapter.load_error}")
        return                                                        # Hentikan jika gagal memuat model

    records = []                                                      # Penampung hasil metrik kuantitatif per citra
    class_map = [("defect_ring", 1), ("normal_ring", 0)]              # Pemetaan folder kelas -> label biner (1=Defect, 0=Normal)

    for folder_name, gt_label in class_map:                           # Loop masing-masing folder kelas uji
        folder = test_dir / folder_name                               # Path lengkap folder kelas
        if not folder.exists():                                       # Lewati jika subfolder tidak ada
            continue
        img_paths = sorted(                                           # Ambil semua file citra valid & urutkan berdasarkan nama
            [p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
        )
        print(f"Processing {len(img_paths)} images from '{folder_name}'...")
        for p in img_paths:                                           # Evaluasi tiap citra satu per satu
            res = adapter.inspect(p.read_bytes(), grid_dim=512)       # Jalankan pipeline inspeksi penuh (grid 512x512)
            if res.get("status") != "success":                        # Lewati jika inferensi gagal
                continue
            m = res["metrics"]                                        # Ambil kamus metrik metrologi dari hasil inspeksi
            records.append({                                          # Simpan rekap angka citra ini ke records
                "filename": p.name,                                   # Nama file citra uji
                "ground_truth": gt_label,                             # Label asli (1=defect, 0=normal)
                "pred_label": 1 if res["is_defect"] else 0,           # Label prediksi sistem Dual-Gate
                "cnn_defect_prob": m["defect_probability"],           # Probabilitas cacat dari Pure CNN (%)
                "sobel_gradient": m["sobel_surface_gradient"],        # Gradien permukaan Sobel (Gate 2)
                "blackhat_p95": m["blackhat_p95_disparity"],          # Persentil ke-95 disparitas Black-Hat
                "matrix_mean": m["matrix_mean"],                      # Nilai rata-rata matriks disparitas
                "matrix_max": m["matrix_max"],                        # Nilai maksimum matriks disparitas
                "num_boxes": m["anomaly_boxes_count"],                # Jumlah kotak anomali yang terdeteksi
                "gate_info": res["gate_info"],                        # Informasi gate pemicu keputusan
                "latency_ms": res["processing_ms"],                   # Waktu proses inferensi (milidetik)
            })

    if not records:                                                   # Pastikan minimal ada 1 gambar berhasil diproses
        print("[ERROR] No test images were processed.")
        return

    # Save CSV summary
    csv_path = results_dir / "ring_statistical_summary.csv"           # Path file CSV ringkasan statistik
    with open(csv_path, "w", newline="", encoding="utf-8") as f:      # Buka file CSV untuk ditulis
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))  # Buat writer CSV sesuai nama kolom dictionary
        writer.writeheader()                                          # Tulis baris header kolom
        writer.writerows(records)                                     # Tulis seluruh baris data hasil uji

    # Extract arrays
    gt = np.array([r["ground_truth"] for r in records])               # Array ground truth (N,)
    pred = np.array([r["pred_label"] for r in records])               # Array prediksi sistem (N,)
    cnn_prob = np.array([r["cnn_defect_prob"] for r in records])      # Array probabilitas CNN (%)
    sobel = np.array([r["sobel_gradient"] for r in records])          # Array skor gradien Sobel
    bh_p95 = np.array([r["blackhat_p95"] for r in records])           # Array fitur Black-Hat p95
    mat_mean = np.array([r["matrix_mean"] for r in records])          # Array rata-rata matriks disparitas
    mat_max = np.array([r["matrix_max"] for r in records])            # Array nilai puncak matriks disparitas
    num_boxes = np.array([r["num_boxes"] for r in records])           # Array jumlah kotak anomali
    latency = np.array([r["latency_ms"] for r in records])            # Array latensi proses (ms)

    # Confusion Matrix & Classification Metrics
    tp = int(np.sum((gt == 1) & (pred == 1)))                         # True Positive: Defect diprediksi Defect
    fn = int(np.sum((gt == 1) & (pred == 0)))                         # False Negative: Defect diprediksi Normal
    fp = int(np.sum((gt == 0) & (pred == 1)))                         # False Positive: Normal diprediksi Defect
    tn = int(np.sum((gt == 0) & (pred == 0)))                         # True Negative: Normal diprediksi Normal

    acc = (tp + tn) / len(gt) * 100.0                                 # Akurasi keseluruhan (%)
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0         # Presisi kelas Defect (%)
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0          # Recall kelas Defect (%)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0 # Skor harmonik F1-Score (%)

    # Gate counts
    gate_counts = {}                                                  # Kamus penghitung kontribusi tiap Gate keputusan
    for r in records:                                                 # Loop semua catatan citra
        g = r["gate_info"]                                            # Ambil nama gate keputusan
        gate_counts[g] = gate_counts.get(g, 0) + 1                    # Tambah hitungan untuk gate tersebut

    print("\n=== QUANTITATIVE SUMMARY (N = {}) ===".format(len(records)))
    print(f"Accuracy : {acc:.2f}% | Precision: {prec:.2f}% | Recall: {rec:.2f}% | F1-Score: {f1:.2f}%")
    print(f"Confusion: TP={tp}, FN={fn}, FP={fp}, TN={tn}")
    print(f"Avg Latency: {np.mean(latency):.2f} ms (std: {np.std(latency):.2f} ms)")
    print(f"Gate Breakdown: {gate_counts}")
    print(f"Avg Defect Boxes -> Defect: {np.mean(num_boxes[gt==1]):.2f} | Normal: {np.mean(num_boxes[gt==0]):.2f}")

    # -------------------------------------------------------------------------
    # FIGURE 1: CORRELATION MATRIX HEATMAP
    # -------------------------------------------------------------------------
    feat_names = [                                                    # Daftar label fitur pada sumbu matriks korelasi
        "Ground Truth",
        "CNN Prob (%)",
        "Sobel Grad",
        "Black-Hat p95",
        "Matrix Mean",
        "Matrix Max",
        "Defect Boxes",
    ]
    data_mat = np.column_stack([gt, cnn_prob, sobel, bh_p95, mat_mean, mat_max, num_boxes])  # Gabung fitur jadi matriks Nx7
    corr = compute_pearson_corr(data_mat)                             # Hitung koefisien korelasi Pearson 7x7

    fig, ax = plt.subplots(figsize=(8.5, 7))                          # Buat kanvas gambar korelasi 8.5x7 inci
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)          # Plot heatmap merah-biru rentang [-1, +1]
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)          # Tambahkan batang skala warna
    cbar.set_label("Pearson Correlation (r)", fontsize=10)            # Beri label pada colorbar

    ax.set_xticks(np.arange(len(feat_names)))                         # Set posisi tick sumbu X
    ax.set_yticks(np.arange(len(feat_names)))                         # Set posisi tick sumbu Y
    ax.set_xticklabels(feat_names, rotation=30, ha="right", fontsize=10)  # Pasang label fitur sumbu X
    ax.set_yticklabels(feat_names, fontsize=10)                       # Pasang label fitur sumbu Y
    ax.set_title(                                                     # Judul utama matriks korelasi
        f"Matriks Korelasi Fitur Inspeksi Ring (N={len(records)})",
        fontsize=12, fontweight="bold", pad=14
    )

    for i in range(len(feat_names)):                                  # Loop baris matriks korelasi
        for j in range(len(feat_names)):                              # Loop kolom matriks korelasi
            val = corr[i, j]                                          # Ambil nilai koefisien korelasi (i, j)
            txt_color = "white" if abs(val) > 0.55 else "black"       # Pilih kontras warna angka agar terbaca jelas
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")

    plt.tight_layout()                                                # Rapikan margin agar label tidak terpotong
    corr_path = results_dir / "ring_correlation_matrix.png"           # Path output matriks korelasi
    plt.savefig(corr_path, dpi=180)                                   # Simpan gambar 180 DPI
    plt.close(fig)                                                    # Tutup figure untuk membebaskan memori

    # -------------------------------------------------------------------------
    # FIGURE 2: 4-PANEL STATISTICAL DASHBOARD
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))                  # Buat grid 2x2 untuk 4 panel grafik statistik
    fig.suptitle(                                                     # Judul besar di atas dashboard
        f"Dashboard Statistik & Performa Modul Ring (N={len(records)} Test Images)",
        fontsize=14, fontweight="bold", y=0.98
    )

    # Panel 1: Confusion Matrix
    ax1 = axes[0, 0]                                                  # Pilih panel kiri-atas
    cm = np.array([[tp, fn], [fp, tn]])                               # Susun matriks 2x2 hasil prediksi
    ax1.imshow(cm, cmap="Blues")                                      # Plot heatmap biru
    ax1.set_xticks([0, 1])                                            # Posisi tick X
    ax1.set_yticks([0, 1])                                            # Posisi tick Y
    ax1.set_xticklabels(["Pred: Defect", "Pred: Normal"])             # Label kolom prediksi
    ax1.set_yticklabels(["Actual: Defect", "Actual: Normal"])         # Label baris aktual
    ax1.set_title(f"Confusion Matrix\nAcc={acc:.2f}% | Prec={prec:.2f}% | Rec={rec:.2f}% | F1={f1:.2f}%", fontsize=10.5, fontweight="bold")
    for i in range(2):                                                # Tulis angka jumlah sampel di tiap sel Confusion Matrix
        for j in range(2):
            c_txt = "white" if cm[i, j] > cm.max() / 2 else "black"   # Warna teks kontras
            ax1.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=c_txt, fontsize=15, fontweight="bold")

    # Panel 2: Scatter Plot CNN Prob vs Sobel Gradient
    ax2 = axes[0, 1]                                                  # Pilih panel kanan-atas
    ax2.scatter(cnn_prob[gt == 1], sobel[gt == 1], c="#DC2626", alpha=0.8, label="Actual: Defect", edgecolors="k", s=55)
    ax2.scatter(cnn_prob[gt == 0], sobel[gt == 0], c="#059669", alpha=0.8, label="Actual: Normal", edgecolors="k", s=55)
    ax2.axvline(50.0, color="#2563EB", linestyle="--", linewidth=1.2, label="Gate 1 CNN (50%)")
    ax2.axhline(26.0, color="#D97706", linestyle="--", linewidth=1.2, label="Gate 2 Sobel (26.0)")
    ax2.set_xlabel("Pure CNN Defect Probability (%)")                 # Label sumbu X scatter plot
    ax2.set_ylabel("Sobel Surface Gradient")                          # Label sumbu Y scatter plot
    ax2.set_title("Sebaran Keputusan Gate 1 (CNN) vs Gate 2 (Sobel)", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5, loc="upper left")                        # Tampilkan legenda di pojok kiri atas
    ax2.grid(True, alpha=0.25)                                        # Grid tipis latar belakang

    # Panel 3: Boxplot Comparison (Sobel & Matrix Mean)
    ax3 = axes[1, 0]                                                  # Pilih panel kiri-bawah
    box_data = [                                                      # Kumpulan data distribusi fitur Normal vs Defect
        sobel[gt == 0], sobel[gt == 1],
        mat_mean[gt == 0], mat_mean[gt == 1],
    ]
    bp = ax3.boxplot(                                                 # Gambar boxplot perbandingan sebaran nilai
        box_data, patch_artist=True,
        tick_labels=["Sobel\n(Normal)", "Sobel\n(Defect)", "Matrix Mean\n(Normal)", "Matrix Mean\n(Defect)"]
    )
    colors_bp = ["#A7F3D0", "#FECACA", "#A7F3D0", "#FECACA"]          # Warna hijau untuk Normal, merah untuk Defect
    for patch, color in zip(bp["boxes"], colors_bp):                  # Terapkan warna ke tiap kotak boxplot
        patch.set_facecolor(color)
    ax3.set_title("Distribusi Fitur Metrologi: Normal vs Defect", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Nilai Fitur")                                     # Label sumbu Y boxplot
    ax3.grid(True, axis="y", alpha=0.25)                              # Grid horizontal tipis

    # Panel 4: Gate Contribution & Mean Stats Bar Chart
    ax4 = axes[1, 1]                                                  # Pilih panel kanan-bawah
    labels_g = list(gate_counts.keys())                               # Nama kategori Gate keputusan
    vals_g = [gate_counts[k] for k in labels_g]                       # Jumlah citra pada masing-masing Gate
    bars = ax4.bar(range(len(labels_g)), vals_g, color=["#2563EB", "#059669", "#D97706"][:len(labels_g)], edgecolor="black")
    ax4.set_xticks(range(len(labels_g)))                              # Posisi label sumbu X bar chart
    ax4.set_xticklabels(labels_g, rotation=12, ha="right", fontsize=9)
    ax4.set_ylabel("Jumlah Citra Test")                               # Label sumbu Y bar chart
    ax4.set_title("Kontribusi Gate Keputusan pada Dataset Test", fontsize=10.5, fontweight="bold")
    for bar, v in zip(bars, vals_g):                                  # Tulis jumlah & persentase di atas tiap batang
        ax4.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v} ({v/len(records)*100:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax4.set_ylim(0, max(vals_g) * 1.18)                               # Beri ruang atas agar angka tidak terpotong
    ax4.grid(True, axis="y", alpha=0.25)                              # Grid horizontal tipis

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))                      # Atur layout agar tidak menabrak judul utama
    dash_path = results_dir / "ring_statistical_dashboard.png"        # Path output gambar dashboard 4-panel
    plt.savefig(dash_path, dpi=180)                                   # Simpan gambar dashboard 180 DPI
    plt.close(fig)                                                    # Tutup figure matplotlib

    print(f"\n[SAVED] {corr_path}")
    print(f"[SAVED] {dash_path}")
    print(f"[SAVED] {csv_path}")


if __name__ == "__main__":                                            # Jalankan hanya saat skrip dipanggil langsung
    main()                                                            # Eksekusi pembuatan laporan statistik
