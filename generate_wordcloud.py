"""
generate_wordcloud.py
Menghasilkan word cloud dua panel (Happiness | Sadness) dari seluruh
teks refleksi dataset KIDO (train + test) dan menyimpan statistik
top-20 kata per kelas ke file Markdown.

Output:
  Dataset/Results/kido_wordcloud.png
  Dataset/Results/kido_wordcloud.md
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import pandas as pd
from wordcloud import WordCloud

# ── Paths ──────────────────────────────────────────────────────────────────
TRAIN_CSV = Path("Dataset/Texts/Emotion_Train.csv")
TEST_CSV  = Path("Dataset/Texts/Emotion_Test.csv")
OUT_DIR   = Path("Dataset/Results")
OUT_PNG   = OUT_DIR / "kido_wordcloud.png"
OUT_MD    = OUT_DIR / "kido_wordcloud.md"

# ── Config ─────────────────────────────────────────────────────────────────
TOP_N = 20
CUSTOM_STOPWORDS = {
    "one", "like", "get", "also", "go", "make", "would", "could",
    "want", "see", "know", "come", "take", "think", "day", "time",
    "got", "feel", "felt", "us", "even", "still", "always",
}

# ── Download NLTK stopwords (sekali saja) ─────────────────────────────────
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords  # noqa: E402

STOPWORDS = set(stopwords.words("english")) | CUSTOM_STOPWORDS


def load_data() -> pd.DataFrame:
    cols = ["id", "text_tr", "text_en", "label", "empty"]
    train = pd.read_csv(TRAIN_CSV, header=None, names=cols)
    test  = pd.read_csv(TEST_CSV,  header=None, names=cols)
    df = pd.concat([train, test], ignore_index=True)
    df = df.dropna(subset=["text_en", "label"])
    df["label"] = df["label"].str.strip()
    return df


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return tokens


def build_counter(texts: pd.Series) -> Counter:
    counter: Counter = Counter()
    for t in texts:
        counter.update(tokenize(str(t)))
    return counter


def make_wordcloud(counter: Counter, colormap: str) -> WordCloud:
    wc = WordCloud(
        width=700,
        height=450,
        background_color="white",
        colormap=colormap,
        max_words=150,
        prefer_horizontal=0.85,
        collocations=False,
    )
    wc.generate_from_frequencies(dict(counter))
    return wc


def save_png(wc_happy: WordCloud, wc_sad: WordCloud) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, wc, title in zip(
        axes,
        [wc_happy, wc_sad],
        ["Happiness", "Sadness"],
    ):
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=16, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Gambar disimpan -> {OUT_PNG}")


def save_md(counter_h: Counter, counter_s: Counter) -> None:
    lines = ["# Word Cloud — Top-20 Kata Teks Refleksi Dataset KIDO\n"]

    for label, counter in [("Happiness", counter_h), ("Sadness", counter_s)]:
        total = sum(counter.values())
        top   = counter.most_common(TOP_N)

        lines.append(f"## {label}\n")
        lines.append(f"**Total token (setelah hapus stopwords): {total:,}**\n")
        lines.append("| Peringkat | Kata | Frekuensi |")
        lines.append("|---|---|---|")
        for rank, (word, freq) in enumerate(top, 1):
            lines.append(f"| {rank} | {word} | {freq:,} |")
        lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Statistik disimpan -> {OUT_MD}")


def print_stats(counter_h: Counter, counter_s: Counter) -> None:
    for label, counter in [("Happiness", counter_h), ("Sadness", counter_s)]:
        print(f"\n=== Top-{TOP_N} kata — {label} ===")
        for rank, (word, freq) in enumerate(counter.most_common(TOP_N), 1):
            print(f"  {rank:>2}. {word:<20} {freq:>5}")


# ── Main ───────────────────────────────────────────────────────────────────
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    happy_texts = df.loc[df["label"] == "Happiness", "text_en"]
    sad_texts   = df.loc[df["label"] == "Sadness",   "text_en"]

    print(f"Total sampel: {len(df):,}  |  Happiness: {len(happy_texts):,}  |  Sadness: {len(sad_texts):,}")

    counter_h = build_counter(happy_texts)
    counter_s = build_counter(sad_texts)

    wc_happy = make_wordcloud(counter_h, colormap="YlGn")
    wc_sad   = make_wordcloud(counter_s, colormap="Blues")

    save_png(wc_happy, wc_sad)
    save_md(counter_h, counter_s)
    print_stats(counter_h, counter_s)


if __name__ == "__main__":
    main()
