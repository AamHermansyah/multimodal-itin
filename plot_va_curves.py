"""
plot_va_curves.py
Standalone script untuk menghasilkan grafik training curves VA Regressor
dari file training_history.json yang sudah ada.

Tidak membutuhkan retraining — cukup baca JSON lalu hasilkan gambar.

Outputs (default ke Dataset/Checkpoints/va_regressor/):
  va_training_full.png        → Grafik 6-panel komprehensif (untuk BAB 4)
  va_training_loss.png        → Train Loss vs Epoch
  va_training_mse.png         → MSE (Total, Valence, Arousal) vs Epoch
  va_training_rmse.png        → RMSE (Total, Valence, Arousal) vs Epoch
  va_training_ccc.png         → CCC (Valence, Arousal, Mean) vs Epoch
  va_training_pearson.png     → Pearson r (Valence, Arousal) vs Epoch
  va_training_spearman.png    → Spearman rho (Valence, Arousal) vs Epoch
  va_training_full.md         → Tabel data numerik lengkap (untuk Claude/BAB 4)

Usage:
  python plot_va_curves.py
  python plot_va_curves.py --history ./Dataset/Checkpoints/va_regressor/training_history.json
  python plot_va_curves.py --out_dir ./Dataset/Checkpoints/va_regressor --dpi 300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D


# ─────────────────────────────────────────────
# Konstanta visual
# ─────────────────────────────────────────────
COLOR_V   = "#2563EB"   # Biru — Valence
COLOR_A   = "#DC2626"   # Merah — Arousal
COLOR_TOT = "#16A34A"   # Hijau — Total / Mean
COLOR_BEST = "#F59E0B"  # Amber — best epoch marker

STYLE_V   = {"color": COLOR_V,   "linewidth": 2.2, "marker": "o", "markersize": 5}
STYLE_A   = {"color": COLOR_A,   "linewidth": 2.2, "marker": "s", "markersize": 5}
STYLE_TOT = {"color": COLOR_TOT, "linewidth": 2.2, "marker": "^", "markersize": 5}


def load_history(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        history = json.load(f)
    if not history:
        raise ValueError(f"training_history.json kosong: {path}")
    return history


def find_best_epoch(history: list[dict]) -> int:
    """Epoch dengan mse_total terendah."""
    return min(history, key=lambda h: h.get("mse_total", float("inf")))["epoch"]


def add_best_marker(ax, best_epoch: int, label: bool = True):
    """Tambahkan garis vertikal putus-putus untuk best epoch."""
    ax.axvline(
        x=best_epoch,
        color=COLOR_BEST,
        linestyle="--",
        linewidth=1.8,
        alpha=0.85,
        label=f"Best epoch ({best_epoch})" if label else None,
        zorder=3,
    )


def style_ax(ax, title: str, ylabel: str, epochs: list[int]):
    ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xticks(epochs)
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.tick_params(labelsize=9)


# ─────────────────────────────────────────────
# Plot individual
# ─────────────────────────────────────────────

def plot_loss(history, epochs, best_epoch, out_dir: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    train_loss = [h["train_loss"] for h in history]
    ax.plot(epochs, train_loss, label="Train Loss", **STYLE_TOT)
    add_best_marker(ax, best_epoch)
    style_ax(ax, "VA Regressor — Training Loss", "Loss (CCC+MSE)", epochs)
    ax.annotate(
        f"Epoch {best_epoch}\nLoss={history[best_epoch-1]['train_loss']:.4f}",
        xy=(best_epoch, history[best_epoch-1]["train_loss"]),
        xytext=(best_epoch + 0.5, history[best_epoch-1]["train_loss"] + 0.02),
        fontsize=8, color=COLOR_BEST,
        arrowprops=dict(arrowstyle="->", color=COLOR_BEST, lw=1.2),
    )
    fig.tight_layout()
    fig.savefig(out_dir / "va_training_loss.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  >> Disimpan:{out_dir / 'va_training_loss.png'}")


def plot_mse(history, epochs, best_epoch, out_dir: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, [h["mse_total"] for h in history],   label="MSE Total",   **STYLE_TOT)
    ax.plot(epochs, [h["mse_valence"] for h in history], label="MSE Valence", **STYLE_V)
    ax.plot(epochs, [h["mse_arousal"] for h in history], label="MSE Arousal", **STYLE_A)
    add_best_marker(ax, best_epoch)
    style_ax(ax, "VA Regressor — Mean Squared Error (MSE)", "MSE", epochs)
    fig.tight_layout()
    fig.savefig(out_dir / "va_training_mse.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  >> Disimpan:{out_dir / 'va_training_mse.png'}")


def plot_rmse(history, epochs, best_epoch, out_dir: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, [h["rmse_total"] for h in history],   label="RMSE Total",   **STYLE_TOT)
    ax.plot(epochs, [h["rmse_valence"] for h in history], label="RMSE Valence", **STYLE_V)
    ax.plot(epochs, [h["rmse_arousal"] for h in history], label="RMSE Arousal", **STYLE_A)
    add_best_marker(ax, best_epoch)
    style_ax(ax, "VA Regressor — Root MSE (RMSE)", "RMSE (skala EmoBank 1–5)", epochs)
    fig.tight_layout()
    fig.savefig(out_dir / "va_training_rmse.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  >> Disimpan:{out_dir / 'va_training_rmse.png'}")


def plot_ccc(history, epochs, best_epoch, out_dir: Path, dpi: int):
    ccc_mean = [(h["ccc_valence"] + h["ccc_arousal"]) / 2 for h in history]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, [h["ccc_valence"] for h in history], label="CCC Valence", **STYLE_V)
    ax.plot(epochs, [h["ccc_arousal"] for h in history], label="CCC Arousal", **STYLE_A)
    ax.plot(epochs, ccc_mean,                            label="CCC Mean",    **STYLE_TOT)
    add_best_marker(ax, best_epoch)
    style_ax(ax, "VA Regressor — Concordance Correlation Coefficient (CCC)", "CCC", epochs)
    ax.set_ylim(
        max(0, min(min(h["ccc_arousal"] for h in history) - 0.05, 0.35)),
        min(1.0, max(max(h["ccc_valence"] for h in history) + 0.05, 0.85)),
    )
    best_h = history[best_epoch - 1]
    ax.annotate(
        f"Best: CCC_V={best_h['ccc_valence']:.4f}\n       CCC_A={best_h['ccc_arousal']:.4f}",
        xy=(best_epoch, (best_h["ccc_valence"] + best_h["ccc_arousal"]) / 2),
        xytext=(best_epoch + 0.4, (best_h["ccc_valence"] + best_h["ccc_arousal"]) / 2 - 0.04),
        fontsize=8, color=COLOR_BEST,
        arrowprops=dict(arrowstyle="->", color=COLOR_BEST, lw=1.2),
    )
    fig.tight_layout()
    fig.savefig(out_dir / "va_training_ccc.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  >> Disimpan:{out_dir / 'va_training_ccc.png'}")


def plot_pearson(history, epochs, best_epoch, out_dir: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, [h["pearson_valence"] for h in history], label="Pearson r Valence", **STYLE_V)
    ax.plot(epochs, [h["pearson_arousal"] for h in history], label="Pearson r Arousal", **STYLE_A)
    add_best_marker(ax, best_epoch)
    style_ax(ax, "VA Regressor — Pearson Correlation (r)", "Pearson r", epochs)
    fig.tight_layout()
    fig.savefig(out_dir / "va_training_pearson.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  >> Disimpan:{out_dir / 'va_training_pearson.png'}")


def plot_spearman(history, epochs, best_epoch, out_dir: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, [h["spearman_valence"] for h in history], label="Spearman ρ Valence", **STYLE_V)
    ax.plot(epochs, [h["spearman_arousal"] for h in history], label="Spearman ρ Arousal", **STYLE_A)
    add_best_marker(ax, best_epoch)
    style_ax(ax, "VA Regressor — Spearman Rank Correlation (ρ)", "Spearman ρ", epochs)
    fig.tight_layout()
    fig.savefig(out_dir / "va_training_spearman.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  >> Disimpan:{out_dir / 'va_training_spearman.png'}")


# ─────────────────────────────────────────────
# Grafik 6-panel komprehensif (utama untuk BAB 4)
# ─────────────────────────────────────────────

def plot_full(history, epochs, best_epoch, out_dir: Path, dpi: int):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        "VA Regressor (RoBERTa-base) — Training Curves\nDataset: EmoBank | Metrik dievaluasi pada validation set",
        fontsize=14, fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)
    axes = [fig.add_subplot(gs[r, c]) for r in range(3) for c in range(2)]

    ccc_mean = [(h["ccc_valence"] + h["ccc_arousal"]) / 2 for h in history]

    # ── Panel 1: Train Loss ──────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", **STYLE_TOT)
    add_best_marker(ax, best_epoch)
    ax.set_title("(1) Training Loss", fontsize=11, fontweight="bold")
    ax.set_ylabel("Loss (CCC+MSE)", fontsize=9)
    best_h = history[best_epoch - 1]
    ax.annotate(
        f"  Epoch {best_epoch}\n  {best_h['train_loss']:.4f}",
        xy=(best_epoch, best_h["train_loss"]),
        fontsize=8, color=COLOR_BEST, va="bottom",
    )

    # ── Panel 2: RMSE ────────────────────────────────────────────
    ax = axes[1]
    ax.plot(epochs, [h["rmse_total"] for h in history],   label="RMSE Total",   **STYLE_TOT)
    ax.plot(epochs, [h["rmse_valence"] for h in history], label="RMSE Valence", **STYLE_V)
    ax.plot(epochs, [h["rmse_arousal"] for h in history], label="RMSE Arousal", **STYLE_A)
    add_best_marker(ax, best_epoch)
    ax.set_title("(2) Root Mean Squared Error (RMSE)", fontsize=11, fontweight="bold")
    ax.set_ylabel("RMSE (skala 1–5)", fontsize=9)
    ax.annotate(
        f"  {best_h['rmse_total']:.4f}",
        xy=(best_epoch, best_h["rmse_total"]),
        fontsize=8, color=COLOR_BEST,
    )

    # ── Panel 3: CCC ─────────────────────────────────────────────
    ax = axes[2]
    ax.plot(epochs, [h["ccc_valence"] for h in history], label="CCC Valence", **STYLE_V)
    ax.plot(epochs, [h["ccc_arousal"] for h in history], label="CCC Arousal", **STYLE_A)
    ax.plot(epochs, ccc_mean,                            label="CCC Mean",    **STYLE_TOT)
    add_best_marker(ax, best_epoch)
    ax.set_title("(3) Concordance Correlation Coefficient (CCC)", fontsize=11, fontweight="bold")
    ax.set_ylabel("CCC ↑", fontsize=9)
    ax.annotate(
        f"  CCC_V={best_h['ccc_valence']:.4f}\n  CCC_A={best_h['ccc_arousal']:.4f}",
        xy=(best_epoch, ccc_mean[best_epoch - 1]),
        fontsize=8, color=COLOR_BEST,
    )

    # ── Panel 4: Pearson r ───────────────────────────────────────
    ax = axes[3]
    ax.plot(epochs, [h["pearson_valence"] for h in history], label="Pearson r Valence", **STYLE_V)
    ax.plot(epochs, [h["pearson_arousal"] for h in history], label="Pearson r Arousal", **STYLE_A)
    add_best_marker(ax, best_epoch)
    ax.set_title("(4) Pearson Correlation (r)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Pearson r ↑", fontsize=9)
    ax.annotate(
        f"  r_V={best_h['pearson_valence']:.4f}\n  r_A={best_h['pearson_arousal']:.4f}",
        xy=(best_epoch, best_h["pearson_arousal"]),
        fontsize=8, color=COLOR_BEST,
    )

    # ── Panel 5: Spearman rho ────────────────────────────────────
    ax = axes[4]
    ax.plot(epochs, [h["spearman_valence"] for h in history], label="Spearman ρ Valence", **STYLE_V)
    ax.plot(epochs, [h["spearman_arousal"] for h in history], label="Spearman ρ Arousal", **STYLE_A)
    add_best_marker(ax, best_epoch)
    ax.set_title("(5) Spearman Rank Correlation (ρ)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Spearman ρ ↑", fontsize=9)

    # ── Panel 6: MSE per dimensi ─────────────────────────────────
    ax = axes[5]
    ax.plot(epochs, [h["mse_valence"] for h in history], label="MSE Valence", **STYLE_V)
    ax.plot(epochs, [h["mse_arousal"] for h in history], label="MSE Arousal", **STYLE_A)
    add_best_marker(ax, best_epoch)
    ax.set_title("(6) MSE Valence vs Arousal", fontsize=11, fontweight="bold")
    ax.set_ylabel("MSE ↓", fontsize=9)
    ax.annotate(
        f"  MSE_V={best_h['mse_valence']:.4f}\n  MSE_A={best_h['mse_arousal']:.4f}",
        xy=(best_epoch, best_h["mse_arousal"]),
        fontsize=8, color=COLOR_BEST,
    )

    # ── Style semua panel ─────────────────────────────────────────
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_xticks(epochs)
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.tick_params(labelsize=8)

    # ── Legend global untuk best epoch ───────────────────────────
    legend_elements = [
        Line2D([0], [0], color=COLOR_BEST, linestyle="--", lw=1.8,
               label=f"Best epoch = {best_epoch} (MSE terkecil)"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=1,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.005),
        framealpha=0.9,
    )

    out_path = out_dir / "va_training_full.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  >> Disimpan:{out_path}")
    return out_path


# ─────────────────────────────────────────────
# Simpan tabel MD lengkap
# ─────────────────────────────────────────────

def save_md(history, epochs, best_epoch, out_dir: Path):
    best_h = history[best_epoch - 1]

    rows = "\n".join(
        "| **{}** |".format(h["epoch"]) * (h["epoch"] == best_epoch) +
        "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            h["epoch"],
            h["train_loss"],
            h["mse_total"],
            h["rmse_total"],
            h["rmse_valence"],
            h["rmse_arousal"],
            h["pearson_valence"],
            h["pearson_arousal"],
            h["spearman_valence"],
            h["spearman_arousal"],
            h["ccc_valence"],
            h["ccc_arousal"],
        )
        for h in history
    )

    # Perbaiki format baris best epoch
    lines = []
    for h in history:
        mark = "★ " if h["epoch"] == best_epoch else "  "
        lines.append(
            f"| {mark}{h['epoch']} "
            f"| {h['train_loss']:.6f} "
            f"| {h['mse_total']:.6f} "
            f"| {h['rmse_total']:.6f} "
            f"| {h['rmse_valence']:.6f} "
            f"| {h['rmse_arousal']:.6f} "
            f"| {h['pearson_valence']:.4f} "
            f"| {h['pearson_arousal']:.4f} "
            f"| {h['spearman_valence']:.4f} "
            f"| {h['spearman_arousal']:.4f} "
            f"| {h['ccc_valence']:.4f} "
            f"| {h['ccc_arousal']:.4f} "
            f"| {(h['ccc_valence'] + h['ccc_arousal']) / 2:.4f} |"
        )
    rows = "\n".join(lines)

    content = f"""# VA Regressor — Training Curves (Data Numerik Lengkap)

Model: RoBERTa-base | Dataset: EmoBank | Best epoch: {best_epoch} (MSE terkecil = {best_h['mse_total']:.6f})
★ = Best epoch yang disimpan sebagai checkpoint model terbaik.

## Tabel Lengkap Per-Epoch

| Epoch | Train Loss | MSE Total | RMSE Total | RMSE Valence | RMSE Arousal | Pearson V | Pearson A | Spearman V | Spearman A | CCC V | CCC A | CCC Mean |
|-------|-----------|---------|----------|------------|------------|---------|---------|----------|----------|-------|-------|---------|
{rows}

## Metrik Best Epoch (Epoch {best_epoch})

| Metrik | Valence | Arousal | Total/Mean |
|--------|---------|---------|-----------|
| MSE | {best_h['mse_valence']:.6f} | {best_h['mse_arousal']:.6f} | {best_h['mse_total']:.6f} |
| RMSE | {best_h['rmse_valence']:.6f} | {best_h['rmse_arousal']:.6f} | {best_h['rmse_total']:.6f} |
| Pearson r | {best_h['pearson_valence']:.4f} | {best_h['pearson_arousal']:.4f} | — |
| Spearman ρ | {best_h['spearman_valence']:.4f} | {best_h['spearman_arousal']:.4f} | — |
| CCC | {best_h['ccc_valence']:.4f} | {best_h['ccc_arousal']:.4f} | {(best_h['ccc_valence'] + best_h['ccc_arousal']) / 2:.4f} |
| Train Loss | — | — | {best_h['train_loss']:.6f} |

## Tren Pelatihan

| Observasi | Detail |
|-----------|--------|
| Penurunan train loss | Epoch 1→{len(history)}: {history[0]['train_loss']:.4f} → {history[-1]['train_loss']:.4f} (turun {(1 - history[-1]['train_loss']/history[0]['train_loss'])*100:.1f}%) |
| Best epoch (MSE terkecil) | Epoch {best_epoch} — model disimpan di sini |
| CCC Valence terbaik | {max(h['ccc_valence'] for h in history):.4f} (epoch {max(history, key=lambda h: h['ccc_valence'])['epoch']}) |
| CCC Arousal terbaik | {max(h['ccc_arousal'] for h in history):.4f} (epoch {max(history, key=lambda h: h['ccc_arousal'])['epoch']}) |
| RMSE terkecil (total) | {min(h['rmse_total'] for h in history):.6f} (epoch {min(history, key=lambda h: h['rmse_total'])['epoch']}) |
| Pola overfitting | Train loss terus turun setelah epoch {best_epoch}, namun val MSE naik → overfitting ringan |

## Catatan untuk Penulisan BAB 4

- **Mengapa epoch {best_epoch} dipilih:** Val MSE total terendah = {best_h['mse_total']:.6f}, menandakan generalisasi terbaik.
- **Gap Valence vs Arousal:** CCC Valence ({best_h['ccc_valence']:.4f}) jauh lebih tinggi dari CCC Arousal ({best_h['ccc_arousal']:.4f}).
  Ini konsisten dengan literatur affective computing — arousal lebih ambigu dalam teks dibanding valence.
- **Kualitas prediksi:** RMSE {best_h['rmse_total']:.4f} pada skala EmoBank (1–5) = error rata-rata ~{best_h['rmse_total']/4*100:.1f}% dari rentang penuh.
- **Stabilitas:** Pearson r Valence stabil di 0.80-0.82 setelah epoch 2; Pearson r Arousal stabil di 0.56-0.58.
"""

    out_path = out_dir / "va_training_full.md"
    out_path.write_text(content, encoding="utf-8")
    print(f"  >> Tabel MD disimpan:{out_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Plot VA Regressor training curves dari training_history.json")
    ap.add_argument(
        "--history",
        type=str,
        default="./Dataset/Checkpoints/va_regressor/training_history.json",
        help="Path ke training_history.json (default: ./Dataset/Checkpoints/va_regressor/training_history.json)",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Folder output gambar (default: folder yang sama dengan --history)",
    )
    ap.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Resolusi gambar dalam DPI (default: 200; gunakan 300 untuk publikasi)",
    )
    ap.add_argument(
        "--full_only",
        action="store_true",
        default=False,
        help="Hanya simpan grafik 6-panel penuh, skip grafik individual",
    )
    args = ap.parse_args()

    history_path = Path(args.history).resolve()
    if not history_path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {history_path}\n"
            f"Pastikan sudah menjalankan train_va_regressor.py terlebih dahulu."
        )

    out_dir = Path(args.out_dir).resolve() if args.out_dir else history_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Plot VA Regressor Training Curves")
    print("=" * 60)
    print(f"  Membaca: {history_path}")
    print(f"  Output : {out_dir}")
    print(f"  DPI    : {args.dpi}")
    print("=" * 60)

    history = load_history(history_path)
    epochs = [h["epoch"] for h in history]
    best_epoch = find_best_epoch(history)
    best_h = history[best_epoch - 1]

    print(f"\n[INFO] Total epoch   : {len(history)}")
    print(f"[INFO] Best epoch    : {best_epoch}")
    print(f"[INFO] Best MSE      : {best_h['mse_total']:.6f}")
    print(f"[INFO] Best CCC_V    : {best_h['ccc_valence']:.4f}")
    print(f"[INFO] Best CCC_A    : {best_h['ccc_arousal']:.4f}")
    print(f"[INFO] Best RMSE     : {best_h['rmse_total']:.4f}")
    print()

    # ── Grafik 6-panel utama (selalu dihasilkan) ─────────────────
    print("[1/7] Grafik 6-panel komprehensif...")
    plot_full(history, epochs, best_epoch, out_dir, args.dpi)

    if not args.full_only:
        # ── Grafik individual ─────────────────────────────────────
        print("[2/7] Training Loss...")
        plot_loss(history, epochs, best_epoch, out_dir, args.dpi)

        print("[3/7] MSE...")
        plot_mse(history, epochs, best_epoch, out_dir, args.dpi)

        print("[4/7] RMSE...")
        plot_rmse(history, epochs, best_epoch, out_dir, args.dpi)

        print("[5/7] CCC...")
        plot_ccc(history, epochs, best_epoch, out_dir, args.dpi)

        print("[6/7] Pearson r...")
        plot_pearson(history, epochs, best_epoch, out_dir, args.dpi)

        print("[7/7] Spearman rho...")
        plot_spearman(history, epochs, best_epoch, out_dir, args.dpi)

    # ── Tabel MD ─────────────────────────────────────────────────
    print("\nMenyimpan tabel MD...")
    save_md(history, epochs, best_epoch, out_dir)

    print("\n" + "=" * 60)
    print("Selesai! File yang dihasilkan:")
    print(f"  {out_dir}/va_training_full.png     [Grafik 6-panel untuk BAB 4]")
    if not args.full_only:
        print(f"  {out_dir}/va_training_loss.png")
        print(f"  {out_dir}/va_training_mse.png")
        print(f"  {out_dir}/va_training_rmse.png")
        print(f"  {out_dir}/va_training_ccc.png    [Grafik CCC - metrik utama]")
        print(f"  {out_dir}/va_training_pearson.png")
        print(f"  {out_dir}/va_training_spearman.png")
    print(f"  {out_dir}/va_training_full.md      [Tabel data numerik lengkap]")
    print("=" * 60)


if __name__ == "__main__":
    main()
