"""
calculate_region_scores.py
Menghitung skor akhir region (Persamaan 2) untuk sampel gambar coretan anak.

Formula: S_r = alpha * R_ink + (1 - alpha) * min(1.0, R_area * beta)
         dengan alpha = 0.7, beta = 5.0

Output (folder output/):
  1. region_scores_table.md   — tabel Markdown siap paste ke BAB 4
  2. region_scores_table.csv  — data numerik
  3. region_annotated.png     — gambar dengan bounding box berlabel nomor urut
  4. region_01.png ... region_10.png — crop tiap region secara individual

Cara pakai:
  1. Taruh 1 gambar di folder input/
  2. Jalankan: python calculate_region_scores.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ─── Konstanta (sesuai BAB 3 Tabel 3.8 dan extract_regions.py) ───────────────
ALPHA      = 0.7
BETA       = 5.0
DILATE     = 7
CLOSE_ITER = 2
OPEN_ITER  = 0
MIN_AREA   = 300
MERGE_IOU  = 0.25
TOP_K      = 10

# ─── Path ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).parent
INPUT_DIR   = SCRIPT_DIR / "input"
OUTPUT_DIR  = SCRIPT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ─── Fungsi Utilitas ──────────────────────────────────────────────────────────

def iou_xyxy(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


def merge_boxes(boxes: List[List[int]], iou_thr: float = 0.15) -> List[List[int]]:
    if len(boxes) <= 1:
        return boxes
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        new_boxes: List[List[int]] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            a = boxes[i]
            x1, y1, x2, y2 = a
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                b = boxes[j]
                if iou_xyxy(a, b) >= iou_thr:
                    x1 = min(x1, b[0]); y1 = min(y1, b[1])
                    x2 = max(x2, b[2]); y2 = max(y2, b[3])
                    used[j] = True
                    merged = True
            new_boxes.append([x1, y1, x2, y2])
        boxes = new_boxes
    return boxes


def clamp_xyxy(box: List[int], w: int, h: int) -> List[int]:
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, w - 1)); y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w)); y2 = max(y1 + 1, min(y2, h))
    return [x1, y1, x2, y2]


def detect_regions_with_intermediates(img_bgr: np.ndarray) -> List[dict]:
    """
    Deteksi region tinta dan kembalikan semua nilai intermediate untuk Persamaan (2).
    Mengembalikan list of dict dengan kunci:
      x1, y1, x2, y2, R_ink, R_area,
      comp_a (=alpha*R_ink), comp_b_inner (=min(1.0, R_area*beta)),
      comp_b (=(1-alpha)*comp_b_inner), S_r
    """
    h, w = img_bgr.shape[:2]
    total_area = float(w * h)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Auto-invert: gambar coretan anak biasanya tinta gelap di latar putih
    inv = gray.mean() > 127
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_ink = (255 - mask) if inv else mask.copy()

    # Operasi morfologi: close + open (parameter sesuai BAB 3 Tabel 3.8)
    if DILATE > 0:
        k = max(1, DILATE)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        for _ in range(CLOSE_ITER):
            mask_ink = cv2.morphologyEx(mask_ink, cv2.MORPH_CLOSE, kernel)
        for _ in range(OPEN_ITER):
            mask_ink = cv2.morphologyEx(mask_ink, cv2.MORPH_OPEN, kernel)

    # Temukan kontur dan buat bounding box awal
    cnts, _ = cv2.findContours(mask_ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: List[List[int]] = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh < MIN_AREA:
            continue
        raw_boxes.append([x, y, x + bw, y + bh])

    if not raw_boxes:
        return []

    # Merge bounding box yang tumpang tindih
    merged = merge_boxes(raw_boxes, iou_thr=MERGE_IOU)

    # Hitung nilai intermediate untuk setiap box setelah merge
    results: List[dict] = []
    for box in merged:
        x1, y1, x2, y2 = clamp_xyxy(box, w, h)
        roi = mask_ink[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        bw = x2 - x1; bh = y2 - y1
        area = max(1, bw * bh)

        R_ink  = float((roi > 0).mean())
        R_area = area / total_area

        comp_a        = ALPHA * R_ink                        # α · R_ink
        comp_b_inner  = min(1.0, R_area * BETA)             # min(1.0, R_area × β)
        comp_b        = (1.0 - ALPHA) * comp_b_inner        # (1-α) · min(...)
        S_r           = comp_a + comp_b                      # S_r

        results.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "R_ink":         round(R_ink,        4),
            "R_area":        round(R_area,        4),
            "comp_a":        round(comp_a,        4),
            "comp_b_inner":  round(comp_b_inner,  4),
            "comp_b":        round(comp_b,        4),
            "S_r":           round(S_r,           4),
        })

    # Urutkan berdasarkan S_r descending, ambil Top-K
    results.sort(key=lambda d: d["S_r"], reverse=True)
    return results[:TOP_K]


# ─── Output 1: Tabel Markdown ─────────────────────────────────────────────────

def write_markdown_table(regions: List[dict], image_name: str) -> None:
    lines = [
        "# Perhitungan Skor Akhir Region — Persamaan (2)\n",
        f"**Gambar sampel**: `{image_name}`  ",
        f"**Parameter**: α = {ALPHA}, β = {BETA}  ",
        f"**Formula**: $S_r = \\alpha \\cdot R_{{ink}} + (1 - \\alpha) \\cdot \\min(1.0,\\ R_{{area}} \\times \\beta)$\n",
        "| Region ke- | $R_{ink}$ | $R_{area}$ | $\\alpha \\cdot R_{ink}$ | $\\min(1.0,\\ R_{area} \\times \\beta)$ | $(1-\\alpha) \\cdot \\min(1.0,\\ R_{area} \\times \\beta)$ | $S_r$ (Hasil Akhir) |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for i, r in enumerate(regions, start=1):
        lines.append(
            f"| {i} | {r['R_ink']:.4f} | {r['R_area']:.4f} | "
            f"{r['comp_a']:.4f} | {r['comp_b_inner']:.4f} | "
            f"{r['comp_b']:.4f} | **{r['S_r']:.4f}** |"
        )
    lines.append("\n> Keterangan: Region diurutkan berdasarkan nilai $S_r$ dari tertinggi ke terendah.")
    lines.append(f"> α = {ALPHA} (bobot ink ratio), β = {BETA} (faktor normalisasi area)")

    out_path = OUTPUT_DIR / "region_scores_table.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Tabel Markdown  → {out_path}")


# ─── Output 1b: CSV ───────────────────────────────────────────────────────────

def write_csv(regions: List[dict], image_name: str) -> None:
    out_path = OUTPUT_DIR / "region_scores_table.csv"
    fieldnames = ["region", "x1", "y1", "x2", "y2",
                  "R_ink", "R_area", "alpha_R_ink",
                  "min_1_R_area_x_beta", "(1-alpha)_min", "S_r"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, r in enumerate(regions, start=1):
            writer.writerow({
                "region":               i,
                "x1":                   r["x1"],  "y1": r["y1"],
                "x2":                   r["x2"],  "y2": r["y2"],
                "R_ink":                r["R_ink"],
                "R_area":               r["R_area"],
                "alpha_R_ink":          r["comp_a"],
                "min_1_R_area_x_beta":  r["comp_b_inner"],
                "(1-alpha)_min":        r["comp_b"],
                "S_r":                  r["S_r"],
            })
    print(f"[OK] CSV             → {out_path}")


# ─── Output 2: Gambar Anotasi ─────────────────────────────────────────────────

# Palet warna untuk bounding box (RGB)
COLORS = [
    (220, 50,  50),  # merah
    (50,  150, 220), # biru
    (50,  200,  80), # hijau
    (220, 160,  30), # kuning
    (160,  60, 200), # ungu
    (30,  200, 200), # cyan
    (220, 100,  30), # oranye
    (120, 200,  50), # hijau muda
    (200,  50, 150), # pink
    (100, 100, 220), # biru muda
]


def draw_annotated(img_bgr: np.ndarray, regions: List[dict]) -> np.ndarray:
    """Gambar bounding box berlabel nomor urut pada gambar asli."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb).convert("RGB")
    draw = ImageDraw.Draw(pil_img)

    # Coba load font sistem; fallback ke default PIL
    font_label = None
    font_rank  = None
    for font_path in [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]:
        if os.path.exists(font_path):
            try:
                font_label = ImageFont.truetype(font_path, size=18)
                font_rank  = ImageFont.truetype(font_path, size=22)
                break
            except Exception:
                pass
    if font_label is None:
        font_label = ImageFont.load_default()
        font_rank  = font_label

    for i, r in enumerate(regions):
        color = COLORS[i % len(COLORS)]
        x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]

        # Gambar bounding box (2 piksel)
        for thickness in range(2):
            draw.rectangle(
                [x1 - thickness, y1 - thickness,
                 x2 + thickness, y2 + thickness],
                outline=color
            )

        # Label: nomor urut
        label = str(i + 1)
        # Background kotak kecil untuk label
        try:
            bbox_text = draw.textbbox((0, 0), label, font=font_rank)
            tw = bbox_text[2] - bbox_text[0]
            th = bbox_text[3] - bbox_text[1]
        except AttributeError:
            tw, th = font_rank.getsize(label)

        pad = 3
        lx = max(0, x1)
        ly = max(0, y1 - th - pad * 2)
        draw.rectangle([lx, ly, lx + tw + pad * 2, ly + th + pad * 2], fill=color)
        draw.text((lx + pad, ly + pad), label, fill=(255, 255, 255), font=font_rank)

    return np.array(pil_img)


def write_annotated(img_bgr: np.ndarray, regions: List[dict]) -> None:
    annotated = draw_annotated(img_bgr, regions)
    out_path = OUTPUT_DIR / "region_annotated.png"
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), annotated_bgr)
    print(f"[OK] Gambar anotasi  → {out_path}")


# ─── Output 3: Crop Individual ────────────────────────────────────────────────

def write_crops(img_bgr: np.ndarray, regions: List[dict]) -> None:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    for i, r in enumerate(regions, start=1):
        x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]
        crop = pil_img.crop((x1, y1, x2, y2))
        out_path = OUTPUT_DIR / f"region_{i:02d}.png"
        crop.save(str(out_path))
        print(f"[OK] Crop region {i:2d}   → {out_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def find_input_image() -> Path:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    candidates = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in exts
    )
    if not candidates:
        print("[ERROR] Tidak ada gambar di folder input/")
        print("        Taruh satu file gambar (JPG/PNG/BMP) di:")
        print(f"        {INPUT_DIR}")
        sys.exit(1)
    if len(candidates) > 1:
        print(f"[INFO] Ditemukan {len(candidates)} gambar. Memproses: {candidates[0].name}")
    return candidates[0]


def main() -> None:
    print("=" * 60)
    print("Perhitungan Skor Akhir Region — Persamaan (2)")
    print(f"Formula: S_r = {ALPHA}·R_ink + {1 - ALPHA}·min(1.0, R_area×{BETA})")
    print("=" * 60)

    img_path = find_input_image()
    print(f"\n[INFO] Memproses gambar: {img_path.name}")

    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"[ERROR] Gagal membaca gambar: {img_path}")
        sys.exit(1)
    h, w = img_bgr.shape[:2]
    print(f"[INFO] Ukuran gambar : {w} × {h} piksel")

    # Deteksi region dan hitung nilai intermediate
    regions = detect_regions_with_intermediates(img_bgr)
    if not regions:
        print("[ERROR] Tidak ada region yang terdeteksi pada gambar ini.")
        print("        Pastikan gambar memiliki goresan tinta yang cukup jelas.")
        sys.exit(1)

    n = len(regions)
    print(f"[INFO] Region terdeteksi (Top-{TOP_K}): {n} region\n")

    # Cetak ringkasan ke konsol
    header = f"{'Rank':>5}  {'R_ink':>7}  {'R_area':>8}  {'α·R_ink':>8}  {'min(...)':>8}  {'(1-α)·min':>10}  {'S_r':>7}"
    print(header)
    print("-" * len(header))
    for i, r in enumerate(regions, start=1):
        print(
            f"{i:5d}  {r['R_ink']:7.4f}  {r['R_area']:8.4f}  "
            f"{r['comp_a']:8.4f}  {r['comp_b_inner']:8.4f}  "
            f"{r['comp_b']:10.4f}  {r['S_r']:7.4f}"
        )

    print()

    # Tulis semua output
    write_markdown_table(regions, img_path.name)
    write_csv(regions, img_path.name)
    write_annotated(img_bgr, regions)
    write_crops(img_bgr, regions)

    print(f"\n✓ Selesai! Semua output tersimpan di: {OUTPUT_DIR}")
    print("  Salin isi region_scores_table.md ke BAB 4 (sub-poin 4.2.2.1)")


if __name__ == "__main__":
    main()
