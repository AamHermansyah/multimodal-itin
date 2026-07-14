"""
calculate_zscore_labels.py
Menghitung transformasi Z-Score (Persamaan 18) dan pemetaan 8 label emosi VA
untuk sampel teks refleksi anak.

Formula: Z = (x - μ) / σ
  - μ dan σ dihitung dari himpunan latih KIDO (va_train.csv)
  - Threshold: Z ≥ 0.5 → High | Z ≤ -0.5 → Low | lainnya → Mid

Pemetaan 8 label (Tabel 3.6 BAB 3):
  High V + High A → Excited   |  High V + Mid A → Happy    |  High V + Low A → Relaxed
  Mid  V + High A → Angry     |  Mid  V + Low A → Calm     |  Mid  V + Mid A → Calm
  Low  V + High A → Tense     |  Low  V + Mid A → Sad      |  Low  V + Low A → Depressed

Output (folder output/):
  1. zscore_labels_table.md   — tabel Markdown siap paste ke BAB 4
  2. zscore_labels_table.csv  — data numerik

Cara pakai:
  1. Edit input/texts.txt (satu teks per baris)
  2. Jalankan: python calculate_zscore_labels.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ─── Path ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent          # c:\...\Program\
INPUT_DIR    = SCRIPT_DIR / "input"
OUTPUT_DIR   = SCRIPT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

VA_MODEL_DIR  = PROJECT_ROOT / "Dataset" / "Checkpoints" / "va_regressor"
VA_TRAIN_CSV  = PROJECT_ROOT / "Dataset" / "VA" / "va_train.csv"
TEXTS_FILE    = INPUT_DIR / "texts.txt"

# ─── Konstanta ────────────────────────────────────────────────────────────────
MAX_LEN    = 128
BATCH_SIZE = 32

# Z-score thresholds (sesuai BAB 3)
Z_HIGH =  0.5
Z_LOW  = -0.5

# Pemetaan level → label emosi (Tabel 3.6 BAB 3)
LABEL_MAP: Dict[Tuple[str, str], str] = {
    ("High", "High"): "Excited",
    ("High", "Mid"):  "Happy",
    ("High", "Low"):  "Relaxed",
    ("Mid",  "High"): "Angry",
    ("Mid",  "Low"):  "Calm",
    ("Mid",  "Mid"):  "Calm",      # edge case — default ke Calm
    ("Low",  "High"): "Tense",
    ("Low",  "Mid"):  "Sad",
    ("Low",  "Low"):  "Depressed",
}


# ─── Fungsi Utilitas ──────────────────────────────────────────────────────────

def z_to_level(z: float) -> str:
    if z >= Z_HIGH:
        return "High"
    elif z <= Z_LOW:
        return "Low"
    return "Mid"


def load_texts(path: Path) -> List[str]:
    """Baca teks dari file .txt, satu teks per baris."""
    if not path.exists():
        print(f"[ERROR] File tidak ditemukan: {path}")
        print("        Buat file texts.txt di folder input/ (satu teks per baris)")
        sys.exit(1)
    lines = path.read_text(encoding="utf-8").splitlines()
    texts = [l.strip() for l in lines if l.strip()]
    if not texts:
        print("[ERROR] File texts.txt kosong atau tidak memiliki teks yang valid.")
        sys.exit(1)
    return texts


def load_va_model(device: torch.device):
    """Load VA Regressor dari checkpoint."""
    if not VA_MODEL_DIR.exists():
        print(f"[ERROR] Checkpoint VA Regressor tidak ditemukan: {VA_MODEL_DIR}")
        print("        Pastikan training VA Regressor telah selesai (train_va_regressor.py)")
        sys.exit(1)
    print(f"[INFO] Memuat VA Regressor dari: {VA_MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(str(VA_MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(VA_MODEL_DIR))
    model.to(device).eval()
    return tokenizer, model


def load_label_scale() -> Optional[Dict]:
    scale_path = VA_MODEL_DIR / "label_scale.json"
    if scale_path.exists():
        with open(scale_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def denormalize(preds: np.ndarray, label_scale: Dict) -> np.ndarray:
    vmin = label_scale["valence"]["min"]; vmax = label_scale["valence"]["max"]
    amin = label_scale["arousal"]["min"]; amax = label_scale["arousal"]["max"]
    out = preds.copy()
    out[:, 0] = out[:, 0] * (vmax - vmin) + vmin
    out[:, 1] = out[:, 1] * (amax - amin) + amin
    return out


@torch.no_grad()
def predict_va(texts: List[str], tokenizer, model, device: torch.device) -> np.ndarray:
    """Prediksi Valence dan Arousal untuk list teks. Return array (N, 2)."""
    all_preds = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits.detach().cpu().numpy()
        all_preds.append(logits)
    return np.vstack(all_preds)


def compute_train_stats() -> Tuple[float, float, float, float]:
    """
    Hitung μ dan σ Valence + Arousal dari va_train.csv.
    Ini adalah statistik populasi yang digunakan untuk z-score normalisasi.
    """
    if not VA_TRAIN_CSV.exists():
        print(f"[ERROR] File va_train.csv tidak ditemukan: {VA_TRAIN_CSV}")
        print("        Pastikan extract_va.py telah dijalankan sebelumnya.")
        sys.exit(1)
    df = pd.read_csv(VA_TRAIN_CSV)
    mu_v  = float(df["valence"].mean())
    sig_v = float(df["valence"].std(ddof=0))   # populasi (ddof=0 konsisten dengan numpy)
    mu_a  = float(df["arousal"].mean())
    sig_a = float(df["arousal"].std(ddof=0))
    return mu_v, sig_v, mu_a, sig_a


# ─── Output 1: Tabel Markdown ─────────────────────────────────────────────────

def write_markdown_table(
    rows: List[dict],
    mu_v: float, sig_v: float,
    mu_a: float, sig_a: float,
) -> None:
    lines = [
        "# Perhitungan Transformasi Z-Score — Persamaan (18)\n",
        f"**Statistik himpunan latih KIDO**: μ_V = {mu_v:.4f} (σ_V = {sig_v:.4f}) | μ_A = {mu_a:.4f} (σ_A = {sig_a:.4f})  ",
        f"**Formula**: $Z = \\frac{{x - \\mu}}{{\\sigma}}$  ",
        f"**Threshold**: Z ≥ {Z_HIGH} → *High* | Z ≤ {Z_LOW} → *Low* | lainnya → *Mid*\n",
        "| No | Teks Refleksi | $V$ | $Z_V = \\frac{V - \\mu_V}{\\sigma_V}$ | Level $V$ | $A$ | $Z_A = \\frac{A - \\mu_A}{\\sigma_A}$ | Level $A$ | Label Emosi |",
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in rows:
        # Potong teks jika terlalu panjang untuk tabel
        text_display = r["text"]
        if len(text_display) > 55:
            text_display = text_display[:52] + "..."
        # Tambahkan tanda + untuk Z positif agar mudah dibaca
        zv_str = f"+{r['Z_V']:.3f}" if r["Z_V"] >= 0 else f"{r['Z_V']:.3f}"
        za_str = f"+{r['Z_A']:.3f}" if r["Z_A"] >= 0 else f"{r['Z_A']:.3f}"
        lines.append(
            f"| {r['no']} | \"{text_display}\" | {r['V']:.4f} | {zv_str} | "
            f"*{r['level_V']}* | {r['A']:.4f} | {za_str} | "
            f"*{r['level_A']}* | **{r['label']}** |"
        )
    lines.append(
        "\n> Keterangan: V = Valence, A = Arousal (skala 1–5). "
        "Z-Score dihitung menggunakan statistik populasi himpunan latih KIDO (N=9.228)."
    )
    out_path = OUTPUT_DIR / "zscore_labels_table.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Tabel Markdown  → {out_path}")


# ─── Output 2: CSV ────────────────────────────────────────────────────────────

def write_csv(rows: List[dict]) -> None:
    out_path = OUTPUT_DIR / "zscore_labels_table.csv"
    fieldnames = ["no", "text", "V", "mu_V", "sigma_V", "Z_V", "level_V",
                  "A", "mu_A", "sigma_A", "Z_A", "level_A", "label"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] CSV             → {out_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("Perhitungan Transformasi Z-Score — Persamaan (18)")
    print(f"Formula: Z = (x - μ) / σ")
    print("=" * 60)

    # Load teks input
    texts = load_texts(TEXTS_FILE)
    print(f"\n[INFO] Jumlah teks   : {len(texts)} teks\n")

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device        : {device}")

    # Load VA Regressor
    tokenizer, model = load_va_model(device)
    label_scale = load_label_scale()
    if label_scale:
        print("[INFO] label_scale.json ditemukan — denormalisasi aktif")

    # Prediksi V dan A
    print(f"[INFO] Memprediksi VA untuk {len(texts)} teks...")
    preds = predict_va(texts, tokenizer, model, device)
    if label_scale:
        preds = denormalize(preds, label_scale)

    # Hitung statistik himpunan latih
    print(f"[INFO] Memuat statistik himpunan latih dari: {VA_TRAIN_CSV.name}")
    mu_v, sig_v, mu_a, sig_a = compute_train_stats()
    print(f"[INFO] μ_V = {mu_v:.4f}, σ_V = {sig_v:.4f}")
    print(f"[INFO] μ_A = {mu_a:.4f}, σ_A = {sig_a:.4f}\n")

    # Hitung Z-score dan tentukan label
    rows: List[dict] = []
    for i, (text, (V, A)) in enumerate(zip(texts, preds), start=1):
        Z_V    = (V - mu_v)  / sig_v if sig_v > 0 else 0.0
        Z_A    = (A - mu_a)  / sig_a if sig_a > 0 else 0.0
        lv     = z_to_level(Z_V)
        la     = z_to_level(Z_A)
        label  = LABEL_MAP.get((lv, la), "Calm")
        rows.append({
            "no":      i,
            "text":    text,
            "V":       round(float(V),    4),
            "mu_V":    round(mu_v,        4),
            "sigma_V": round(sig_v,       4),
            "Z_V":     round(float(Z_V),  4),
            "level_V": lv,
            "A":       round(float(A),    4),
            "mu_A":    round(mu_a,        4),
            "sigma_A": round(sig_a,       4),
            "Z_A":     round(float(Z_A),  4),
            "level_A": la,
            "label":   label,
        })

    # Cetak ringkasan ke konsol
    print(f"{'No':>3}  {'V':>6}  {'Z_V':>7}  {'LvV':>4}  {'A':>6}  {'Z_A':>7}  {'LvA':>4}  Label")
    print("-" * 65)
    for r in rows:
        zv_str = f"+{r['Z_V']:.3f}" if r["Z_V"] >= 0 else f"{r['Z_V']:.3f}"
        za_str = f"+{r['Z_A']:.3f}" if r["Z_A"] >= 0 else f"{r['Z_A']:.3f}"
        print(
            f"{r['no']:3d}  {r['V']:6.4f}  {zv_str:>7}  {r['level_V']:>4}  "
            f"{r['A']:6.4f}  {za_str:>7}  {r['level_A']:>4}  {r['label']}"
        )
    print()

    # Tulis output
    write_markdown_table(rows, mu_v, sig_v, mu_a, sig_a)
    write_csv(rows)

    print(f"\n✓ Selesai! Semua output tersimpan di: {OUTPUT_DIR}")
    print("  Salin isi zscore_labels_table.md ke BAB 4 (sub-poin 4.3.4.1)")


if __name__ == "__main__":
    main()
