"""
STATISTICAL ANALYSIS, CORRELATION MATRIX & VISUAL DASHBOARD FOR PLASTIC
-----------------------------------------------------------------------
Mirrors Ring's quantitative evaluation pipeline across Test Dataset (N=40):
1. Evaluates PlasticAdapter & raw FPN Center/Geometry activations on dataset/test
   (with COCO Ground Truth boxes; falls back to dataset/plastic if needed).
2. Exports per-image quantitative table to `results/plastic_statistical_summary.csv`.
3. Generates Pearson Correlation Matrix heatmap (`results/plastic_correlation_matrix.png`)
   across Ground Truth, FPN Peak Score (%), FPN Mean Activation, Pred Boxes,
   Defect Area (%), Mean Box Conf (%), and COCO GT Boxes.
4. Generates 4-Panel Statistical Dashboard (`results/plastic_statistical_dashboard.png`)
   and standalone Confusion Matrix (`results/plastic_confusion_matrix.png`).
"""

import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

PLASTIC_ROOT = Path(__file__).resolve().parent
UNIFIED_ROOT = PLASTIC_ROOT.parent.parent
if str(UNIFIED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNIFIED_ROOT))
if str(PLASTIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLASTIC_ROOT))

from unified_app.adapters.plastic_adapter import PlasticAdapter
from models.detector import prepare, STRIDE


def load_coco_gt_counts(test_dir: Path) -> dict:
    """Loads ground-truth box counts per filename from COCO annotations if available."""
    ann_path = test_dir / "_annotations.coco.json"
    if not ann_path.exists():
        return {}
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    counts_by_id = {}
    for a in coco.get("annotations", []):
        if a.get("category_id") == 2:  # 'not ok' (defect)
            counts_by_id[a["image_id"]] = counts_by_id.get(a["image_id"], 0) + 1
    return {im["file_name"]: counts_by_id.get(im["id"], 0) for im in coco.get("images", [])}


def extract_fpn_heatmap_stats(model, side: int, img_path: Path):
    """Computes real FPN center-heatmap peak (%) and mean activation without synthetic floor."""
    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    tensor, _ = prepare(im, side)
    margin = 64
    trim = margin // STRIDE
    with torch.inference_mode():
        expanded = nn.functional.pad(tensor[None], (margin,) * 4, mode="reflect")
        heat, _ = model(expanded)
        heat = heat[:, :, trim:-trim, trim:-trim]
        probs = heat.sigmoid().squeeze()
        peak_pct = float(probs.max().item()) * 100.0
        mean_pct = float(probs.mean().item()) * 100.0
    return peak_pct, mean_pct, im.size


def compute_pearson_corr(data_matrix: np.ndarray) -> np.ndarray:
    """Computes Pearson correlation matrix safely across feature columns."""
    corr = np.corrcoef(data_matrix, rowvar=False)
    return np.nan_to_num(corr, nan=0.0)


def main():
    results_dir = PLASTIC_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    coco_test_dir = PLASTIC_ROOT / "dataset" / "test"
    dataset_dir = coco_test_dir if coco_test_dir.exists() else (UNIFIED_ROOT / "dataset" / "plastic")
    gt_count_map = load_coco_gt_counts(dataset_dir)

    adapter = PlasticAdapter()
    if not adapter.is_ready or adapter.bundle is None:
        print(f"[ERROR] PlasticAdapter not ready: {adapter.load_error}")
        return

    model, side, threshold = adapter.bundle
    records = []

    for folder_name, gt in [("defect", 1), ("normal", 0)]:
        folder = dataset_dir / folder_name
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            res = adapter.inspect(p.read_bytes())
            if res.get("status") != "success":
                continue

            peak_pct, mean_pct, (w, h) = extract_fpn_heatmap_stats(model, side, p)
            boxes = res.get("defect_boxes", [])
            img_area = max(1.0, float(w * h))
            box_area_pct = sum(
                max(0.0, b["xyxy"][2] - b["xyxy"][0]) * max(0.0, b["xyxy"][3] - b["xyxy"][1])
                for b in boxes
            ) / img_area * 100.0
            mean_box_conf = float(np.mean([b["confidence"] for b in boxes])) if boxes else 0.0
            gt_boxes = gt_count_map.get(p.name, 1 if gt == 1 else 0)

            records.append({
                "filename": p.name,
                "ground_truth": gt,
                "pred_label": 1 if res.get("is_defect") else 0,
                "fpn_peak_score": round(peak_pct, 2),
                "fpn_mean_act": round(mean_pct, 4),
                "pred_boxes": int(res.get("num_defect_markers", 0)),
                "defect_area_pct": round(box_area_pct, 3),
                "mean_box_conf": round(mean_box_conf, 2),
                "gt_boxes": int(gt_boxes),
                "decision": res.get("decision", "UNKNOWN"),
                "latency_ms": round(float(res.get("processing_ms", 0.0)), 2),
            })

    if not records:
        print("[ERROR] No plastic test images processed.")
        return

    # Save CSV summary
    csv_path = results_dir / "plastic_statistical_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    gt_arr = np.array([r["ground_truth"] for r in records])
    pred_arr = np.array([r["pred_label"] for r in records])
    peak_arr = np.array([r["fpn_peak_score"] for r in records])
    mean_arr = np.array([r["fpn_mean_act"] for r in records])
    box_arr = np.array([r["pred_boxes"] for r in records])
    area_arr = np.array([r["defect_area_pct"] for r in records])
    mconf_arr = np.array([r["mean_box_conf"] for r in records])
    gtbox_arr = np.array([r["gt_boxes"] for r in records])
    ms_arr = np.array([r["latency_ms"] for r in records])

    tp = int(np.sum((gt_arr == 1) & (pred_arr == 1)))
    fn = int(np.sum((gt_arr == 1) & (pred_arr == 0)))
    fp = int(np.sum((gt_arr == 0) & (pred_arr == 1)))
    tn = int(np.sum((gt_arr == 0) & (pred_arr == 0)))

    acc = (tp + tn) / len(records) * 100.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    print(f"=== [PLASTIC STATS] N={len(records)} | Acc={acc:.2f}% | Prec={prec:.2f}% | Rec={rec:.2f}% | F1={f1:.2f}% | TP={tp}, FN={fn}, FP={fp}, TN={tn} | Avg ms={np.mean(ms_arr):.2f} ===")

    # -------------------------------------------------------------------------
    # FIGURE 1: STANDALONE CONFUSION MATRIX
    # -------------------------------------------------------------------------
    cm_plot = np.array([[tp, fn], [fp, tn]])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cm_plot, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Defect", "Pred: Normal"], fontsize=10)
    ax.set_yticklabels(["Actual: Defect", "Actual: Normal"], fontsize=10)
    ax.set_title(
        f"Confusion Matrix - Plastic (N={len(records)} Test)\nAcc={acc:.2f}% | Prec={prec:.2f}% | Rec={rec:.2f}%",
        fontsize=11, fontweight="bold", pad=10,
    )
    for i in range(2):
        for j in range(2):
            c_txt = "white" if cm_plot[i, j] > cm_plot.max() / 2 else "black"
            ax.text(j, i, f"{cm_plot[i, j]}", ha="center", va="center", color=c_txt, fontsize=16, fontweight="bold")
    plt.tight_layout()
    cm_out = results_dir / "plastic_confusion_matrix.png"
    plt.savefig(cm_out, dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 2: PEARSON CORRELATION MATRIX HEATMAP (Mirrors Ring)
    # -------------------------------------------------------------------------
    feat_names = [
        "Ground Truth",
        "FPN Peak (%)",
        "FPN Mean (%)",
        "Pred Boxes",
        "Defect Area (%)",
        "Mean Box Conf",
        "GT Boxes",
    ]
    data_mat = np.column_stack([gt_arr, peak_arr, mean_arr, box_arr, area_arr, mconf_arr, gtbox_arr])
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
        f"Matriks Korelasi Fitur Inspeksi Plastic (N={len(records)})",
        fontsize=12, fontweight="bold", pad=14,
    )
    for i in range(len(feat_names)):
        for j in range(len(feat_names)):
            val = corr[i, j]
            txt_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")

    plt.tight_layout()
    corr_out = results_dir / "plastic_correlation_matrix.png"
    plt.savefig(corr_out, dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 3: 4-PANEL STATISTICAL DASHBOARD (Mirrors Ring)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        f"Dashboard Statistik & Performa Modul Plastic FPN CNN (N={len(records)} Test Images)",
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

    # Panel 2: Scatter Plot FPN Peak Score vs Defect Area (%)
    ax2 = axes[0, 1]
    ax2.scatter(peak_arr[gt_arr == 1], area_arr[gt_arr == 1], c="#DC2626", alpha=0.85, label="Actual: Defect", edgecolors="k", s=55)
    ax2.scatter(peak_arr[gt_arr == 0], area_arr[gt_arr == 0], c="#059669", alpha=0.85, label="Actual: Normal", edgecolors="k", s=55)
    ax2.axvline(threshold * 100.0, color="#2563EB", linestyle="--", linewidth=1.2, label=f"Cutoff Threshold ({threshold*100:.1f}%)")
    ax2.set_xlabel("FPN Peak Center Score (%)")
    ax2.set_ylabel("Total Detected Defect Area (%)")
    ax2.set_title("Sebaran Skor Center-Point FPN vs Luas Area Cacat", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.grid(True, alpha=0.25)

    # Panel 3: Boxplot Comparison (FPN Peak Score & Pred Boxes)
    ax3 = axes[1, 0]
    bp = ax3.boxplot(
        [peak_arr[gt_arr == 0], peak_arr[gt_arr == 1], box_arr[gt_arr == 0], box_arr[gt_arr == 1]],
        patch_artist=True,
        tick_labels=["Peak (%)\nNormal", "Peak (%)\nDefect", "Pred Boxes\nNormal", "Pred Boxes\nDefect"],
    )
    for patch, color in zip(bp["boxes"], ["#A7F3D0", "#FECACA", "#A7F3D0", "#FECACA"]):
        patch.set_facecolor(color)
    ax3.set_title("Distribusi Aktivasi Center-Point & Kotak NMS: Normal vs Defect", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Nilai Fitur")
    ax3.grid(True, axis="y", alpha=0.25)

    # Panel 4: Bar Chart Avg Boxes vs GT Boxes
    ax4 = axes[1, 1]
    labels_b = ["Normal (Pred)", "Defect (Pred)", "Defect (GT COCO)"]
    means_b = [
        float(np.mean(box_arr[gt_arr == 0])),
        float(np.mean(box_arr[gt_arr == 1])),
        float(np.mean(gtbox_arr[gt_arr == 1])),
    ]
    bars = ax4.bar(labels_b, means_b, color=["#A7F3D0", "#FECACA", "#BFDBFE"], edgecolor="black")
    for b, m in zip(bars, means_b):
        ax4.text(b.get_x() + b.get_width() / 2, m + 0.15, f"{m:.2f} box", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax4.set_ylabel("Rata-rata Jumlah Kotak per Citra")
    ax4.set_title("Rata-rata Kotak Terdeteksi (NMS) vs Ground Truth COCO", fontsize=10.5, fontweight="bold")
    ax4.set_ylim(0, max(means_b) * 1.22 + 0.5)
    ax4.grid(True, axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    dash_out = results_dir / "plastic_statistical_dashboard.png"
    plt.savefig(dash_out, dpi=180)
    plt.close(fig)

    print(f"[SAVED] {cm_out}")
    print(f"[SAVED] {corr_out}")
    print(f"[SAVED] {dash_out}")
    print(f"[SAVED] {csv_path}")


if __name__ == "__main__":
    main()
