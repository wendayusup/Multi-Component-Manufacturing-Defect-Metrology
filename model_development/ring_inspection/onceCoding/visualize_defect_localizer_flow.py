"""Visualisasi alur bertahap (Step-by-Step Flow) DefectLocalizer pada 1 citra uji (defect_21.jpg) ke dalam 1 file PNG."""

import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

# Akar modul ring_inspection (naik 2 level dari onceCoding/)
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from step05_inference.defect_localizer import (
    CLASS_NAMES,
    DefectLocalizer,
    INFERENCE_TRANSFORM,
)


def extract_pipeline_stages(localizer: DefectLocalizer, image_path: Path, grid_dim: int = 512):
    """Menjalankan seluruh tahapan DefectLocalizer dan menyimpan setiap output perantaranya."""
    pil_image = Image.open(image_path).convert("RGB")
    orig_np = np.array(pil_image)
    h, w = orig_np.shape[:2]
    orig_hw = (h, w)

    # Tahap 1-2: Grayscale & CLAHE Global
    gray_raw = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
    clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe_obj.apply(gray_raw)

    # Tahap 3: Canny Edge + Pembersihan Noise (<60 piksel) untuk pembentukan masker
    edges = cv2.Canny(gray_clahe, 30, 90)
    num_labels, labels_e, stats_e, _ = cv2.connectedComponentsWithStats(edges)
    clean_edges = np.zeros_like(edges)
    for i in range(1, num_labels):
        if stats_e[i, cv2.CC_STAT_AREA] >= 60:
            clean_edges[labels_e == i] = 255

    # Tahap 4: Masker Donat Cincin (_extract_ring_mask) + Erosi Tepi (mask_inner)
    ring_mask = localizer._extract_ring_mask(gray_clahe, orig_hw)
    mask_res = cv2.resize(ring_mask, (grid_dim, grid_dim), interpolation=cv2.INTER_NEAREST) > 0.5
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    mask_inner = cv2.erode(mask_res.astype(np.uint8), k_erode) > 0

    # Visual masker donat + garis batas dalam (mask_inner)
    mask_vis = np.zeros((grid_dim, grid_dim, 3), dtype=np.uint8)
    mask_vis[mask_res] = [71, 85, 105]       # Area tepi yang dikikis erosi (abu-abu gelap)
    mask_vis[mask_inner] = [226, 232, 240]   # Area badan logam aktif (putih terang)

    # Gate 1: Inferensi Pure CNN 512x512
    tensor_img = INFERENCE_TRANSFORM(pil_image).unsqueeze(0).to(localizer.device)
    with torch.no_grad():
        logits = localizer.model(tensor_img)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(probs.argmax())
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0
    is_defect = pred_label == "defect_ring"
    decision = "REJECT (DEFECT)" if is_defect else "PASS (NORMAL)"

    # Tahap 5: Black-Hat Multi-Skala (5x5 60% + 9x9 40%) di dalam mask_inner
    gray_res = cv2.resize(gray_clahe, (grid_dim, grid_dim)).astype(np.float32) / 255.0
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    bh_combined = (cv2.morphologyEx(gray_res, cv2.MORPH_BLACKHAT, k5) * 0.60) + (
        cv2.morphologyEx(gray_res, cv2.MORPH_BLACKHAT, k9) * 0.40
    )
    bh_ring_only = bh_combined * mask_inner
    bh_vis = cv2.normalize(bh_ring_only, np.zeros_like(bh_ring_only), 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Tahap 6: Matriks Disparitas & Kotak Deteksi dari DefectLocalizer resmi
    matrix_vals, boxes = localizer._compute_matrix_and_bounding_boxes(
        gray_clahe, orig_hw, ring_mask, is_defect=is_defect, grid_dim=grid_dim
    )
    matrix_grid_rgb = np.array(localizer._render_matrix_grid_view(matrix_vals, grid_dim=grid_dim, out_size=1024))

    # Tahap 7: Visualisasi Kepadatan Penduduk (Klaster >= 30 sel vs Noise < 30 sel)
    anom = (matrix_vals >= 46) & mask_inner
    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(anom.astype(np.uint8))
    cluster_vis = np.full((grid_dim, grid_dim, 3), [15, 23, 42], dtype=np.uint8)
    cluster_vis[mask_inner] = [30, 41, 59]  # Latar ring redup agar klaster menonjol

    valid_clusters = 0
    noise_clusters = 0
    for i in range(1, num_cc):
        area = int(cc_stats[i, cv2.CC_STAT_AREA])
        cmask = cc_labels == i
        has_red = bool(np.any(matrix_vals[cmask] >= 66))
        if is_defect and area >= 30 and (has_red or area >= 55):
            cluster_vis[cmask] = [239, 68, 68]  # Klaster padat valid -> Merah Terang
            valid_clusters += 1
        elif (not is_defect) and area >= 120 and int(np.sum(matrix_vals[cmask] >= 66)) >= 30:
            cluster_vis[cmask] = [239, 68, 68]
            valid_clusters += 1
        else:
            cluster_vis[cmask] = [148, 163, 184]  # Noise terisolasi dibuang -> Abu-abu redup
            noise_clusters += 1

    # Gambar kotak kandidat di atas visualisasi klaster
    for (bx1, by1, bx2, by2) in boxes:
        gx1 = int(bx1 * grid_dim / w)
        gy1 = int(by1 * grid_dim / h)
        gx2 = int(bx2 * grid_dim / w)
        gy2 = int(by2 * grid_dim / h)
        cv2.rectangle(cluster_vis, (gx1, gy1), (gx2, gy2), (250, 204, 21), 2)  # Kotak kuning penanda klaster terpilih

    # Tahap 8: Output Final dengan Bounding Box Merah & Status REJECT
    final_annotated_rgb = np.array(localizer._draw_boxes_on_image(orig_np, boxes, is_defect=is_defect))

    return {
        "image_name": image_path.name,
        "orig_shape": (w, h),
        "orig_rgb": orig_np,
        "gray_clahe": gray_clahe,
        "clean_edges": clean_edges,
        "mask_vis": mask_vis,
        "bh_vis": bh_vis,
        "matrix_grid_rgb": matrix_grid_rgb,
        "cluster_vis": cluster_vis,
        "final_annotated_rgb": final_annotated_rgb,
        "boxes": boxes,
        "valid_clusters": valid_clusters,
        "noise_clusters": noise_clusters,
        "matrix_max": int(np.max(matrix_vals)),
        "matrix_mean": round(float(np.mean(matrix_vals[matrix_vals > 0])), 2) if np.sum(matrix_vals > 0) > 0 else 0.0,
        "defect_prob": round(float(probs[0]) * 100.0, 2),
        "normal_prob": round(float(probs[1]) * 100.0, 2),
        "confidence": confidence,
        "decision": decision,
        "is_defect": is_defect,
    }


def render_flow_figure(stages: dict, output_path: Path):
    """Merender 8 tahapan DefectLocalizer ke dalam 1 gambar alur (flow) PNG resolusi tinggi."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    fig = plt.figure(figsize=(20, 11.2), facecolor="#0B1120")

    # Header Utama
    fig.text(
        0.5, 0.955,
        f"ALUR PROSES DEFECT LOCALIZER & METROLOGI (SAMPEL: {stages['image_name']})",
        ha="center", va="center", fontsize=17, fontweight="bold", color="#F8FAFC"
    )
    fig.text(
        0.5, 0.922,
        f"Gate 1 (Pure CNN 512x512) -> Prob Defect: {stages['defect_prob']:.2f}% | Prob Normal: {stages['normal_prob']:.2f}%   "
        f"|   Metrik Matriks: Max={stages['matrix_max']}/99, Mean={stages['matrix_mean']}   "
        f"|   Box Cacat: {len(stages['boxes'])} Region",
        ha="center", va="center", fontsize=11.5, color="#94A3B8"
    )

    # Pill Decision Badge di kanan atas
    badge_bg = "#DC2626" if stages["is_defect"] else "#16A34A"
    fig.text(
        0.975, 0.942,
        f"DECISION: {stages['decision']}",
        ha="right", va="center", fontsize=12.5, fontweight="bold", color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.55", facecolor=badge_bg, edgecolor="#FCA5A5" if stages["is_defect"] else "#86EFAC", linewidth=1.8)
    )

    # Definisi 8 langkah (2 baris x 4 kolom)
    steps_spec = [
        ("1. INPUT CITRA ASLI", f"RGB Asli ({stages['orig_shape'][0]}x{stages['orig_shape'][1]} px)\nBebas manipulasi blur", stages["orig_rgb"], None),
        ("2. GRAYSCALE + CLAHE", "1 Kanal + CLAHE (2.0, 8x8)\nMeratakan silau logam", stages["gray_clahe"], "gray"),
        ("3. TEPI CANNY & CLEANING", "Canny(30, 90) + Filter\nHapus noise area < 60 px", stages["clean_edges"], "gray"),
        ("4. MASKER DONAT RING", "Dilasi + Closing + Erosi 19x19\nPutih = Logam | Hitam = Latar", stages["mask_vis"], None),
        ("5. BLACK-HAT MULTI-SKALA", "0.60*k5 + 0.40*k9 di mask_inner\nIsolasi cerukan/baret gelap", stages["bh_vis"], "inferno"),
        ("6. MATRIKS DISPARITAS 512x512", "Skala 0-99 (262.144 sel)\nBiru=Normal, Kuning=Noda, Merah=Baret", stages["matrix_grid_rgb"], None),
        ("7. KEPADATAN PENDUDUK", f"Connected Components (>=30 sel)\n{stages['valid_clusters']} Klaster -> IoU Merge {len(stages['boxes'])} Box | {stages['noise_clusters']} Noise", stages["cluster_vis"], None),
        ("8. HASIL AKHIR & DECISION", f"Bounding Box + Gate 1 CNN\n{len(stages['boxes'])} Box Merah -> {stages['decision']}", stages["final_annotated_rgb"], None),
    ]

    axes = []
    left_margin = 0.035
    col_w = 0.205
    col_gap = 0.037
    row_ys = [0.515, 0.055]
    row_h = 0.305

    for idx, (title, subtitle, img, cmap) in enumerate(steps_spec):
        row = idx // 4
        col = idx % 4
        x0 = left_margin + col * (col_w + col_gap)
        y0 = row_ys[row]

        ax = fig.add_axes([x0, y0, col_w, row_h])
        ax.set_facecolor("#1E293B")
        if cmap:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])

        # Warna bingkai khusus untuk langkah akhir
        border_col = "#EF4444" if (idx == 7 and stages["is_defect"]) else "#334155"
        border_lw = 2.6 if idx == 7 else 1.4
        for spine in ax.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(border_lw)

        # Judul & subjudul terpisah rapi di atas kotak gambar tanpa tumpang tindih
        ax.text(0.5, 1.135, title, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=11.0, fontweight="bold", color="#F8FAFC")
        ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.6, color="#CBD5E1", linespacing=1.25)
        axes.append(ax)

    # Panah horizontal antar langkah di Baris 1 (1->2->3->4) dan Baris 2 (5->6->7->8)
    arrow_kw = dict(arrowstyle="Simple,tail_width=2.5,head_width=9,head_length=9", color="#38BDF8", alpha=0.95)
    for r in range(2):
        for c in range(3):
            idx_a = r * 4 + c
            idx_b = idx_a + 1
            pos_a = axes[idx_a].get_position()
            pos_b = axes[idx_b].get_position()
            y_mid = pos_a.y0 + pos_a.height * 0.5
            arr = FancyArrowPatch(
                (pos_a.x1 + 0.004, y_mid),
                (pos_b.x0 - 0.004, y_mid),
                transform=fig.transFigure,
                **arrow_kw
            )
            fig.add_artist(arr)

    # Panah siku-siku (orthogonal) di lorong tengah antara Baris 1 dan Baris 2 (Step 4 -> Step 5)
    pos4 = axes[3].get_position()
    pos5 = axes[4].get_position()
    x4_mid = pos4.x0 + pos4.width * 0.5
    x5_mid = pos5.x0 + pos5.width * 0.5
    y_corridor = 0.470
    y_start = pos4.y0 - 0.008
    y_end = pos5.y1 + 0.072  # Berhenti tepat di atas label Step 5 tanpa menabrak teks

    # Segmen garis oranye dari Step 4 -> kiri ke Step 5
    fig.add_artist(plt.Line2D([x4_mid, x4_mid, x5_mid], [y_start, y_corridor, y_corridor],
                              transform=fig.transFigure, color="#F59E0B", linewidth=2.8))
    arr_down = FancyArrowPatch(
        (x5_mid, y_corridor + 0.002),
        (x5_mid, y_end),
        transform=fig.transFigure,
        arrowstyle="Simple,tail_width=2.5,head_width=9,head_length=8",
        color="#F59E0B",
        alpha=0.98,
    )
    fig.add_artist(arr_down)

    # Label kecil di bawah figure
    fig.text(
        0.5, 0.02,
        "Pipeline Unified Visual Inspection (Ring Module) — Step 1-4: Segmentasi Masker CLAHE  |  Step 5-8: Metrologi Black-Hat, Kepadatan Penduduk & Bounding Box Pure CNN",
        ha="center", va="center", fontsize=10, color="#64748B"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    sample_path = BASE_DIR / "dataset_split" / "test" / "defect_ring" / "defect_21.jpg"
    output_path = BASE_DIR / "results" / "05_defect_localizer_flow_defect21.png"

    if not sample_path.exists():
        print(f"[ERROR] Sampel tidak ditemukan: {sample_path}")
        return

    print(f"[INFO] Memuat DefectLocalizer dan memproses sampel: {sample_path.name}")
    localizer = DefectLocalizer()
    stages = extract_pipeline_stages(localizer, sample_path, grid_dim=512)
    render_flow_figure(stages, output_path)

    print(f"[INFO] Prediksi Pure CNN : {stages['decision']} ({stages['confidence']:.2f}%)")
    print(f"[INFO] Klaster & Box     : {len(stages['boxes'])} box cacat (noise dibuang: {stages['noise_clusters']})")
    print(f"[SUCCESS] Gambar flow bertahap disimpan ke: {output_path}")


if __name__ == "__main__":
    main()
