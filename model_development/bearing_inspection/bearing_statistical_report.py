"""
STATISTICAL ANALYSIS, CORRELATION MATRIX & VISUAL DASHBOARD FOR BEARING
-----------------------------------------------------------------------
Mirrors Ring's quantitative evaluation pipeline across Test Dataset:
1. Evaluates BearingAdapter + raw Pure-NumPy CNN features across casting_512x512
   Test split (N=197, seed=42; falls back to dataset/bearing if unavailable).
2. Exports per-image metrics table to `results/bearing_statistical_summary.csv`.
3. Generates Pearson Correlation Matrix heatmap (`results/bearing_correlation_matrix.png`)
   across Ground Truth, CNN Defective Prob (%), CAM Hotspots, Blur Score, Brightness,
   Contrast (Std), and Mean Edge Gradient.
4. Generates 4-Panel Statistical Dashboard (`results/bearing_statistical_dashboard.png`)
   and standalone Confusion Matrix (`results/bearing_confusion_matrix.png`).
"""

import csv
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

BEARING_ROOT = Path(__file__).resolve().parent
UNIFIED_ROOT = BEARING_ROOT.parent.parent
if str(UNIFIED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNIFIED_ROOT))
if str(BEARING_ROOT) not in sys.path:
    sys.path.insert(0, str(BEARING_ROOT))

from unified_app.adapters.bearing_adapter import BearingAdapter
from cnn.dataset_loader import CastingDatasetLoader


def compute_image_texture_stats(img_bytes_path: Path):
    """Computes grayscale contrast (std) and finite-difference edge gradient mean in pure NumPy."""
    with Image.open(img_bytes_path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float32)
    contrast_std = float(np.std(gray))
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_grad = float(np.mean(np.sqrt(gx * gx + gy * gy)))
    return contrast_std, edge_grad


def compute_pearson_corr(data_matrix: np.ndarray) -> np.ndarray:
    """Computes Pearson correlation matrix safely across feature columns."""
    corr = np.corrcoef(data_matrix, rowvar=False)
    return np.nan_to_num(corr, nan=0.0)


def main():
    results_dir = BEARING_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pt_path = BEARING_ROOT / "weights" / "casting_cnn_v1.pt"
    json_path = BEARING_ROOT / "weights" / "casting_cnn_v1_meta.json"

    # 1. Load metadata from unified .pt checkpoint (or legacy JSON)
    import json
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False) if pt_path.exists() else {}
    meta = ckpt.get("metadata", {}) if isinstance(ckpt, dict) else {}
    if not meta and json_path.exists():
        meta = json.loads(json_path.read_text(encoding="utf-8"))

    # 2. Collect Test items (prefer official casting_512x512 N=197 split; fallback to dataset/bearing N=80)
    official_dir = BEARING_ROOT / "casting_512x512"
    test_items = []
    if official_dir.exists():
        loader = CastingDatasetLoader(dataset_dir=official_dir)
        splits = loader.get_splits(seed=42)
        for it in splits["test"]:
            test_items.append((it["path"], 1 if it["label"] == "Defective" else 0))
    else:
        sample_dir = UNIFIED_ROOT / "dataset" / "bearing"
        for folder_name, gt in [("defect", 1), ("normal", 0)]:
            folder = sample_dir / folder_name
            if folder.exists():
                for p in sorted(folder.iterdir()):
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                        test_items.append((p, gt))

    if not test_items:
        print("[ERROR] No Bearing test images found.")
        return

    print(f"=== [BEARING STATISTICAL REPORT] Evaluating BearingAdapter on N={len(test_items)} images ===")
    adapter = BearingAdapter()
    if not adapter.is_ready:
        print(f"[ERROR] BearingAdapter not ready: {adapter.load_error}")
        return

    records = []
    for p, gt in test_items:
        res = adapter.inspect(p.read_bytes(), sensitivity="standard")
        if res.get("status") not in ("success", "classified", "review_required"):
            continue
        q = res.get("quality_details", {})
        def_prob = float(res.get("probabilities", {}).get("Defective", 0.0))
        contrast_std, edge_grad = compute_image_texture_stats(p)
        pred_cnn = 1 if def_prob >= 50.0 else 0

        records.append({
            "filename": p.name,
            "ground_truth": gt,
            "pred_cnn": pred_cnn,
            "decision": res.get("decision", "UNKNOWN"),
            "cnn_defect_prob": round(def_prob, 2),
            "cam_boxes": int(res.get("num_defect_markers", 0)),
            "blur_score": round(float(q.get("blur_score", 0.0)), 2),
            "mean_brightness": round(float(q.get("mean_brightness", 0.0)), 2),
            "contrast_std": round(contrast_std, 2),
            "edge_gradient": round(edge_grad, 2),
            "latency_ms": round(float(res.get("processing_ms", 0.0)), 2),
        })

    if not records:
        print("[ERROR] No images processed.")
        return

    # Save CSV summary
    csv_path = results_dir / "bearing_statistical_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    gt_arr = np.array([r["ground_truth"] for r in records])
    pred_arr = np.array([r["pred_cnn"] for r in records])
    prob_arr = np.array([r["cnn_defect_prob"] for r in records])
    box_arr = np.array([r["cam_boxes"] for r in records])
    blur_arr = np.array([r["blur_score"] for r in records])
    bright_arr = np.array([r["mean_brightness"] for r in records])
    std_arr = np.array([r["contrast_std"] for r in records])
    edge_arr = np.array([r["edge_gradient"] for r in records])
    ms_arr = np.array([r["latency_ms"] for r in records])

    # Metrics from official checkpoint metadata if matching N, else live count
    tp = int(np.sum((gt_arr == 1) & (pred_arr == 1)))
    fn = int(np.sum((gt_arr == 1) & (pred_arr == 0)))
    fp = int(np.sum((gt_arr == 0) & (pred_arr == 1)))
    tn = int(np.sum((gt_arr == 0) & (pred_arr == 0)))
    acc = (tp + tn) / len(records) * 100.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Decision policy distribution
    dec_counts = {}
    for r in records:
        d = r["decision"]
        dec_counts[d] = dec_counts.get(d, 0) + 1

    print(
        f"=== [BEARING STATS] N={len(records)} | Acc={acc:.2f}% | Prec={prec:.2f}% | Rec={rec:.2f}% | F1={f1:.2f}% "
        f"| TP={tp}, FN={fn}, FP={fp}, TN={tn} | Avg ms={np.mean(ms_arr):.2f} ==="
    )

    # -------------------------------------------------------------------------
    # FIGURE 1: STANDALONE CONFUSION MATRIX (used by PPTX & Web)
    # -------------------------------------------------------------------------
    cm_plot = np.array([[tp, fn], [fp, tn]])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cm_plot, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Defect", "Pred: Normal"], fontsize=10)
    ax.set_yticklabels(["Actual: Defect", "Actual: Normal"], fontsize=10)
    ax.set_title(
        f"Confusion Matrix - Bearing (N={len(records)} Test)\nAcc={acc:.2f}% | Prec={prec:.2f}% | Rec={rec:.2f}%",
        fontsize=11, fontweight="bold", pad=10,
    )
    for i in range(2):
        for j in range(2):
            c_txt = "white" if cm_plot[i, j] > cm_plot.max() / 2 else "black"
            ax.text(j, i, f"{cm_plot[i, j]}", ha="center", va="center", color=c_txt, fontsize=16, fontweight="bold")
    plt.tight_layout()
    cm_out = results_dir / "bearing_confusion_matrix.png"
    plt.savefig(cm_out, dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 2: PEARSON CORRELATION MATRIX HEATMAP (Mirrors Ring)
    # -------------------------------------------------------------------------
    feat_names = [
        "Ground Truth",
        "CNN Prob (%)",
        "CAM Boxes",
        "Blur Score",
        "Brightness",
        "Contrast (Std)",
        "Edge Gradient",
    ]
    data_mat = np.column_stack([gt_arr, prob_arr, box_arr, blur_arr, bright_arr, std_arr, edge_arr])
    corr = compute_pearson_corr(data_mat)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (r)", fontsize=10)

    ax.set_xticks(np.arange(len(feat_names)))
    ax.set_yticks(np.arange(len(feat_names)))
    ax.set_xticklabels(feat_names, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(feat_names, fontsize=10)
    ax.set_title(
        f"Matriks Korelasi Fitur Inspeksi Bearing (N={len(records)})",
        fontsize=12, fontweight="bold", pad=14,
    )
    for i in range(len(feat_names)):
        for j in range(len(feat_names)):
            val = corr[i, j]
            txt_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")

    plt.tight_layout()
    corr_out = results_dir / "bearing_correlation_matrix.png"
    plt.savefig(corr_out, dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 3: 4-PANEL STATISTICAL DASHBOARD (Mirrors Ring)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        f"Dashboard Statistik & Performa Modul Bearing (N={len(records)} Test Images)",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # Panel 1: Confusion Matrix
    ax1 = axes[0, 0]
    ax1.imshow(cm_plot, cmap="Blues")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Pred: Defect", "Pred: Normal"])
    ax1.set_yticklabels(["Actual: Defect", "Actual: Normal"])
    ax1.set_title(f"Confusion Matrix\nAcc={acc:.2f}% | Prec={prec:.2f}% | Rec={rec:.2f}% | F1={f1:.2f}%", fontsize=10.5, fontweight="bold")
    for i in range(2):
        for j in range(2):
            c_txt = "white" if cm_plot[i, j] > cm_plot.max() / 2 else "black"
            ax1.text(j, i, f"{cm_plot[i, j]}", ha="center", va="center", color=c_txt, fontsize=15, fontweight="bold")

    # Panel 2: Scatter Plot CNN Prob vs Edge Gradient / Quality Gate
    ax2 = axes[0, 1]
    ax2.scatter(prob_arr[gt_arr == 1], edge_arr[gt_arr == 1], c="#DC2626", alpha=0.75, label="Actual: Defect", edgecolors="k", s=48)
    ax2.scatter(prob_arr[gt_arr == 0], edge_arr[gt_arr == 0], c="#059669", alpha=0.75, label="Actual: Normal", edgecolors="k", s=48)
    ax2.axvline(50.0, color="#2563EB", linestyle="--", linewidth=1.2, label="Decision Threshold (50%)")
    ax2.axvline(70.0, color="#D97706", linestyle=":", linewidth=1.2, label="Confidence Gate (70%)")
    ax2.set_xlabel("Pure-NumPy CNN Defective Probability (%)")
    ax2.set_ylabel("Surface Edge Gradient (NumPy)")
    ax2.set_title("Sebaran Probabilitas CNN vs Gradien Permukaan", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5, loc="best")
    ax2.grid(True, alpha=0.25)

    # Panel 3: Boxplot Quality & Texture Features (Normal vs Defect)
    ax3 = axes[1, 0]
    bp = ax3.boxplot(
        [std_arr[gt_arr == 0], std_arr[gt_arr == 1], blur_arr[gt_arr == 0], blur_arr[gt_arr == 1]],
        patch_artist=True,
        tick_labels=["Contrast\n(Normal)", "Contrast\n(Defect)", "Blur Score\n(Normal)", "Blur Score\n(Defect)"],
    )
    for patch, color in zip(bp["boxes"], ["#A7F3D0", "#FECACA", "#A7F3D0", "#FECACA"]):
        patch.set_facecolor(color)
    ax3.set_title("Distribusi Fitur Citra & Quality Gate: Normal vs Defect", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Nilai Fitur")
    ax3.grid(True, axis="y", alpha=0.25)

    # Panel 4: Decision Policy Breakdown
    ax4 = axes[1, 1]
    labels_d = list(dec_counts.keys())
    vals_d = [dec_counts[k] for k in labels_d]
    bars = ax4.bar(range(len(labels_d)), vals_d, color=["#2563EB", "#059669", "#D97706"][:len(labels_d)], edgecolor="black")
    ax4.set_xticks(range(len(labels_d)))
    ax4.set_xticklabels(labels_d, rotation=10, ha="right", fontsize=9)
    ax4.set_ylabel("Jumlah Citra Test")
    ax4.set_title("Distribusi Status Keputusan & Quality Gate", fontsize=10.5, fontweight="bold")
    for bar, v in zip(bars, vals_d):
        ax4.text(bar.get_x() + bar.get_width() / 2, v + max(vals_d) * 0.02, f"{v} ({v/len(records)*100:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax4.set_ylim(0, max(vals_d) * 1.18)
    ax4.grid(True, axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    dash_out = results_dir / "bearing_statistical_dashboard.png"
    plt.savefig(dash_out, dpi=180)
    plt.close(fig)

    print(f"[SAVED] {cm_out}")
    print(f"[SAVED] {corr_out}")
    print(f"[SAVED] {dash_out}")
    print(f"[SAVED] {csv_path}")


if __name__ == "__main__":
    main()
