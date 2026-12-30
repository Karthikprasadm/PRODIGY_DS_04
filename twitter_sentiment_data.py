"""Twitter Entity Sentiment Analysis (TextBlob & VADER Benchmark).

Loads headerless UTF-8 training and validation datasets, preserves all four
ground-truth classes (Positive, Negative, Neutral, Irrelevant) for exploratory
and per-entity analysis, benchmarks TextBlob vs VADER on the 3-class polarity
subset, and exports publication-ready visualizations to ``outputs/``.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

# Standard class orders and color palette
ALL_CLASSES = ["Negative", "Neutral", "Positive", "Irrelevant"]
POLARITY_CLASSES = ["Negative", "Neutral", "Positive"]
SENTIMENT_MAPPING = {"Negative": -1, "Neutral": 0, "Positive": 1}
CLASS_COLORS = {
    "Negative": "#d9534f",
    "Neutral": "#6c757d",
    "Positive": "#2a9d8f",
    "Irrelevant": "#9b8ea9",
}

SCORE_THRESHOLD = 0.05
RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "twitter_training.csv"
VAL_PATH = BASE_DIR / "twitter_validation.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

COLUMN_NAMES = ["Tweet_ID", "Entity", "Sentiment", "Text"]

# Regex patterns used solely for cleaning text prior to WordCloud generation.
# Raw tweet text is kept intact for VADER so casing, punctuation, and emojis count.
URL_RE = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+|medal\.tv/\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\s?\w+")
DOMAIN_NOISE_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|org|net|tv|gg|io|co|uk|be|ly)\S*", re.IGNORECASE)
APOSTROPHE_RE = re.compile(r"['’`]")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Twitter sentiment analysis, TextBlob vs VADER benchmark, and generate charts."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib windows interactively after saving figures to outputs/.",
    )
    return parser.parse_args()


def load_dataset(path: Path, label: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load a headerless UTF-8 Twitter sentiment CSV and report data quality stats."""
    raw_bytes = path.read_bytes()
    strict_utf8_ok = True
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        strict_utf8_ok = False

    df = pd.read_csv(
        path,
        header=None,
        names=COLUMN_NAMES,
        encoding="utf-8",
        encoding_errors="replace",
    )
    raw_rows = len(df)
    null_text = int(df["Text"].isna().sum())
    empty_text = int((df["Text"].dropna().str.strip() == "").sum())
    exact_dups_raw = int(df.duplicated().sum())
    replacement_chars = int(df["Text"].dropna().str.contains("\ufffd", na=False).sum())

    # Validate unexpected labels
    unexpected = sorted(set(df["Sentiment"].dropna().unique()) - set(ALL_CLASSES))
    if unexpected:
        raise ValueError(f"Unexpected sentiment labels in {label}: {unexpected}")

    clean_df = df.dropna(subset=["Text"]).copy()
    clean_df["Text"] = clean_df["Text"].astype(str)
    clean_df = clean_df[clean_df["Text"].str.strip() != ""].reset_index(drop=True)
    clean_df["Sentiment_Score"] = clean_df["Sentiment"].map(SENTIMENT_MAPPING)
    clean_df["Is_Polarity_Class"] = clean_df["Sentiment"].isin(POLARITY_CLASSES)

    exact_dups_clean = int(clean_df[COLUMN_NAMES].duplicated().sum())

    stats = {
        "raw_rows": raw_rows,
        "null_text": null_text,
        "empty_text": empty_text,
        "clean_rows": len(clean_df),
        "exact_dups_raw": exact_dups_raw,
        "exact_dups_clean": exact_dups_clean,
        "replacement_chars": replacement_chars,
        "strict_utf8_ok": int(strict_utf8_ok),
        "entities": int(clean_df["Entity"].nunique()),
        "irrelevant_rows": int((clean_df["Sentiment"] == "Irrelevant").sum()),
        "polarity_rows": int(clean_df["Is_Polarity_Class"].sum()),
    }
    return clean_df, stats


def print_dataset_summary(label: str, df: pd.DataFrame, stats: dict[str, int]) -> None:
    print(f"\n[{label}]")
    print(f"  UTF-8 strict decode ok : {bool(stats['strict_utf8_ok'])}")
    print(f"  Raw rows (header=None) : {stats['raw_rows']:,}")
    print(f"  Null Text rows dropped : {stats['null_text']:,}")
    print(f"  Blank Text rows dropped: {stats['empty_text']:,}")
    print(f"  Clean non-empty rows   : {stats['clean_rows']:,}")
    print(f"  Exact dup rows (clean) : {stats['exact_dups_clean']:,} (raw: {stats['exact_dups_raw']:,})")
    print(f"  Source U+FFFD rows     : {stats['replacement_chars']:,}")
    print(f"  Unique entities        : {stats['entities']}")
    print(f"  3-class polarity rows  : {stats['polarity_rows']:,}")
    print(f"  Irrelevant rows        : {stats['irrelevant_rows']:,} (kept for EDA, excluded from 3-class eval)")
    counts = df["Sentiment"].value_counts()
    for cls in ALL_CLASSES:
        n = int(counts.get(cls, 0))
        pct = 100.0 * n / len(df)
        print(f"    - {cls:<10}: {n:>6,} ({pct:5.2f}%)")


def score_dataframe(df: pd.DataFrame, analyzer) -> pd.DataFrame:
    """Compute TextBlob polarity, VADER compound score, and thresholded labels."""
    from textblob import TextBlob

    texts = df["Text"].tolist()
    df = df.copy()
    df["TextBlob_Polarity"] = [TextBlob(t).sentiment.polarity for t in texts]
    df["VADER_Compound"] = [analyzer.polarity_scores(t)["compound"] for t in texts]
    df["TextBlob_Pred"] = scores_to_labels(df["TextBlob_Polarity"].to_numpy(), SCORE_THRESHOLD)
    df["VADER_Pred"] = scores_to_labels(df["VADER_Compound"].to_numpy(), SCORE_THRESHOLD)
    return df


def scores_to_labels(scores: np.ndarray, threshold: float = SCORE_THRESHOLD) -> np.ndarray:
    return np.where(
        scores > threshold,
        "Positive",
        np.where(scores < -threshold, "Negative", "Neutral"),
    )


def compute_metrics(y_true: pd.Series, y_pred: pd.Series, labels: list[str] = POLARITY_CLASSES) -> dict:
    """Compute confusion matrix, accuracy, and per-class/macro/weighted PRF metrics."""
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx_map[t], idx_map[p]] += 1

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total else 0.0

    per_class = {}
    supports = cm.sum(axis=1)
    for i, lbl in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(supports[i])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[lbl] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    macro_p = float(np.mean([per_class[l]["precision"] for l in labels]))
    macro_r = float(np.mean([per_class[l]["recall"] for l in labels]))
    macro_f1 = float(np.mean([per_class[l]["f1"] for l in labels]))
    weighted_f1 = float(sum(per_class[l]["f1"] * per_class[l]["support"] for l in labels) / total) if total else 0.0

    return {
        "confusion_matrix": cm,
        "accuracy": accuracy,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "support": total,
    }


def print_classification_report(name: str, metrics: dict, labels: list[str] = POLARITY_CLASSES) -> None:
    print(f"\n  {name} (n={metrics['support']:,}, threshold=+/-{SCORE_THRESHOLD:.2f})")
    print(f"    {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("    " + "-" * 54)
    for lbl in labels:
        row = metrics["per_class"][lbl]
        print(
            f"    {lbl:<10} {row['precision']:>10.4f} {row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} {row['support']:>10,}"
        )
    print("    " + "-" * 54)
    print(f"    {'Accuracy':<10} {'':>10} {'':>10} {metrics['accuracy']:>10.4f} {metrics['support']:>10,}")
    print(
        f"    {'Macro Avg':<10} {metrics['macro_precision']:>10.4f} "
        f"{metrics['macro_recall']:>10.4f} {metrics['macro_f1']:>10.4f} {metrics['support']:>10,}"
    )
    print(f"    {'Weighted':<10} {'':>10} {'':>10} {metrics['weighted_f1']:>10.4f} {metrics['support']:>10,}")


def compute_entity_breakdown(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-entity counts, class shares, and net sentiment (%Pos - %Neg)."""
    counts = pd.crosstab(train_df["Entity"], train_df["Sentiment"]).reindex(columns=ALL_CLASSES, fill_value=0)
    counts["Total"] = counts.sum(axis=1)
    for cls in ALL_CLASSES:
        counts[f"Pct_{cls}"] = 100.0 * counts[cls] / counts["Total"]
    counts["Net_Sentiment"] = counts["Pct_Positive"] - counts["Pct_Negative"]
    return counts.sort_values("Net_Sentiment", ascending=False)


def clean_text_for_wordcloud(series: pd.Series) -> str:
    """Clean tweet text specifically for WordCloud rendering."""
    cleaned_parts = []
    for text in series:
        s = text.replace("\ufffd", " ")
        s = URL_RE.sub(" ", s)
        s = DOMAIN_NOISE_RE.sub(" ", s)
        s = MENTION_RE.sub(" ", s)
        s = APOSTROPHE_RE.sub("", s)
        s = NON_ALPHA_RE.sub(" ", s)
        s = re.sub(r"\s+", " ", s).strip().lower()
        if s:
            cleaned_parts.append(s)
    return " ".join(cleaned_parts)


def plot_sentiment_distribution(train_df: pd.DataFrame, val_df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="white")
    datasets = [
        (train_df, f"Training Set (n = {len(train_df):,})", axes[0]),
        (val_df, f"Validation Set (n = {len(val_df):,})", axes[1]),
    ]

    for df, title, ax in datasets:
        counts = df["Sentiment"].value_counts().reindex(ALL_CLASSES, fill_value=0)
        colors = [CLASS_COLORS[c] for c in ALL_CLASSES]
        bars = ax.bar(ALL_CLASSES, counts.values, color=colors, width=0.62, edgecolor="#2c3e50", linewidth=0.5)
        ymax = max(counts.values) * 1.18
        ax.set_ylim(0, ymax)
        for bar, val in zip(bars, counts.values):
            pct = 100.0 * val / len(df)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax * 0.02,
                f"{val:,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#222222",
            )
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
        ax.set_ylabel("Tweet Count", fontsize=10.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Twitter Entity Sentiment Distribution (All 4 Ground-Truth Classes)",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Note: Both CSVs are headerless UTF-8. Null/blank text rows removed from training (686 null, 172 blank).",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_polarity_comparison(train_df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white", sharey=True)
    configs = [
        ("TextBlob_Polarity", "TextBlob Polarity Score", axes[0]),
        ("VADER_Compound", "VADER Compound Score", axes[1]),
    ]
    palette = [CLASS_COLORS[c] for c in ALL_CLASSES]

    for col, title, ax in configs:
        sns.violinplot(
            data=train_df,
            x="Sentiment",
            y=col,
            hue="Sentiment",
            order=ALL_CLASSES,
            hue_order=ALL_CLASSES,
            palette=palette,
            inner="box",
            cut=0,
            linewidth=0.9,
            density_norm="width",
            legend=False,
            ax=ax,
        )
        ax.axhline(0.0, color="#333333", linestyle="-", linewidth=0.9, alpha=0.7)
        ax.axhline(SCORE_THRESHOLD, color="#2a9d8f", linestyle="--", linewidth=0.9, alpha=0.75, label=f"+{SCORE_THRESHOLD:.2f} threshold")
        ax.axhline(-SCORE_THRESHOLD, color="#d9534f", linestyle="--", linewidth=0.9, alpha=0.75, label=f"-{SCORE_THRESHOLD:.2f} threshold")

        # Annotate median per class
        medians = train_df.groupby("Sentiment")[col].median()
        for i, cls in enumerate(ALL_CLASSES):
            med = medians[cls]
            ax.text(
                i,
                -1.13,
                f"med: {med:+.2f}",
                ha="center",
                va="center",
                fontsize=8.8,
                color="#333333",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#f4f6f7", edgecolor="#cccccc", linewidth=0.5),
            )

        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
        ax.set_xlabel("Ground-Truth Label", fontsize=10.5)
        ax.set_ylabel("Score (-1.0 to +1.0)" if ax is axes[0] else "", fontsize=10.5)
        ax.set_ylim(-1.22, 1.12)
        ax.grid(axis="y", linestyle=":", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is axes[1]:
            ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        f"Score Distributions by Ground-Truth Sentiment — Training Set (n = {len(train_df):,})",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Violin plots show kernel density; inner boxes show IQR and median. VADER concentrates strongly near -1/0/+1 compared to TextBlob.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_entity_sentiment(entity_df: pd.DataFrame, total_train: int, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    ordered = entity_df.sort_values("Net_Sentiment", ascending=True)
    colors = ["#2a9d8f" if v >= 0 else "#d9534f" for v in ordered["Net_Sentiment"]]

    fig, ax = plt.subplots(figsize=(12, 9.5), facecolor="white")
    bars = ax.barh(ordered.index, ordered["Net_Sentiment"], color=colors, height=0.72, edgecolor="#2c3e50", linewidth=0.35)
    ax.axvline(0, color="#222222", linewidth=1.0)

    xmin, xmax = ordered["Net_Sentiment"].min(), ordered["Net_Sentiment"].max()
    pad = max(abs(xmin), abs(xmax)) * 0.2
    ax.set_xlim(xmin - pad, xmax + pad)

    for bar, val in zip(bars, ordered["Net_Sentiment"]):
        offset = 0.7 if val >= 0 else -0.7
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.1f}%",
            va="center",
            ha=ha,
            fontsize=8.2,
            color="#222222",
        )

    ax.set_title(
        "Net Sentiment by Entity — All 32 Entities (Training Set)",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Net Sentiment Score (% Positive - % Negative)", fontsize=10.5, labelpad=8)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.01,
        f"Training set n = {total_train:,} (all 4 classes included in denominator). Teal = net positive, Red = net negative.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.98])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _make_truncated_cmap(name: str, low: float = 0.42, high: float = 0.95):
    """Return a matplotlib colormap clipped away from white for readable wordclouds."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_dark", base(np.linspace(low, high, 256)))


def plot_wordclouds(train_df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    from wordcloud import STOPWORDS, WordCloud

    custom_stopwords = set(STOPWORDS) | {
        "amp", "rt", "unk", "http", "https", "www", "com", "twitter", "pic", "status",
        "co", "rhandlerr", "im", "dont", "cant", "thats", "youre", "ive", "didnt",
        "doesnt", "isnt", "wasnt", "werent", "wont", "wouldnt", "couldnt", "shouldnt",
        "hasnt", "havent", "hadnt", "arent", "aint", "youll", "theyre", "theyve",
        "weve", "hes", "shes", "its", "lets", "theres", "heres", "whats", "whos",
        "ill", "id", "got", "one", "will", "now", "like", "just", "get", "go",
        "going", "know", "really", "even", "still", "make", "time", "day", "today",
        "see", "new", "good", "bad", "back", "game", "play",
    }

    pos_series = train_df[train_df["Sentiment"] == "Positive"]["Text"]
    neg_series = train_df[train_df["Sentiment"] == "Negative"]["Text"]
    pos_text = clean_text_for_wordcloud(pos_series)
    neg_text = clean_text_for_wordcloud(neg_series)

    pos_cmap = _make_truncated_cmap("YlGnBu", low=0.45, high=0.95)
    neg_cmap = _make_truncated_cmap("Reds", low=0.45, high=0.95)

    wc_pos = WordCloud(
        width=900,
        height=500,
        background_color="white",
        colormap=pos_cmap,
        stopwords=custom_stopwords,
        max_words=130,
        min_word_length=3,
        collocations=False,
        random_state=RANDOM_STATE,
    ).generate(pos_text)

    wc_neg = WordCloud(
        width=900,
        height=500,
        background_color="white",
        colormap=neg_cmap,
        stopwords=custom_stopwords,
        max_words=130,
        min_word_length=3,
        collocations=False,
        random_state=RANDOM_STATE,
    ).generate(neg_text)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor="white")
    axes[0].imshow(wc_pos, interpolation="bilinear")
    axes[0].set_title(f"Positive Tweets (n = {len(pos_series):,})", fontsize=13, fontweight="bold", color="#1b6b63", pad=10)
    axes[0].axis("off")

    axes[1].imshow(wc_neg, interpolation="bilinear")
    axes[1].set_title(f"Negative Tweets (n = {len(neg_series):,})", fontsize=13, fontweight="bold", color="#9e2a2b", pad=10)
    axes[1].axis("off")

    fig.suptitle(
        "Most Frequent Terms in Positive vs. Negative Tweets (Cleaned Text)",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.02,
        "URLs, pic.twitter.com links, @mentions, U+FFFD chars, contractions, and anonymized handles removed prior to rendering.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(tb_metrics: dict, vader_metrics: dict, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), facecolor="white")
    items = [
        ("TextBlob", tb_metrics, "Blues", axes[0]),
        ("VADER", vader_metrics, "GnBu", axes[1]),
    ]

    for name, metrics, cmap, ax in items:
        cm = metrics["confusion_matrix"]
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0
        annot = np.array(
            [[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
        )
        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap=cmap,
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=POLARITY_CLASSES,
            yticklabels=POLARITY_CLASSES,
            linewidths=0.8,
            linecolor="white",
            annot_kws={"size": 10, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{name}\nAccuracy: {metrics['accuracy'] * 100:.2f}% | Macro F1: {metrics['macro_f1']:.3f}",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Predicted Label", fontsize=10.5)
        ax.set_ylabel("True Label" if ax is axes[0] else "", fontsize=10.5)

    fig.suptitle(
        f"Validation Confusion Matrices — 3-Class Polarity Subset (n = {tb_metrics['support']:,}, threshold = +/-{SCORE_THRESHOLD:.2f})",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Cell shading reflects row-normalized recall (% of each true class). Irrelevant tweets (n = 172) excluded from 3-class polarity evaluation.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.91])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")

    t0 = time.perf_counter()
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("TWITTER ENTITY SENTIMENT ANALYSIS — TEXTBLOB & VADER BENCHMARK")
    print("=" * 72)

    train_df, train_stats = load_dataset(TRAIN_PATH, "Training")
    val_df, val_stats = load_dataset(VAL_PATH, "Validation")
    print_dataset_summary("Training Set (twitter_training.csv)", train_df, train_stats)
    print_dataset_summary("Validation Set (twitter_validation.csv)", val_df, val_stats)

    print(f"\n[Scoring] Computing TextBlob Polarity & VADER Compound scores (threshold = +/-{SCORE_THRESHOLD:.2f})...")
    t_score = time.perf_counter()
    analyzer = SentimentIntensityAnalyzer()
    train_df = score_dataframe(train_df, analyzer)
    val_df = score_dataframe(val_df, analyzer)
    print(f"  Scoring completed in {time.perf_counter() - t_score:.2f}s")

    # 3-class evaluation subsets
    val_3c = val_df[val_df["Is_Polarity_Class"]].copy()
    train_3c = train_df[train_df["Is_Polarity_Class"]].copy()

    print("\n" + "=" * 72)
    print(f"VALIDATION BENCHMARK (3-Class Polarity Subset: Positive / Neutral / Negative, n={len(val_3c):,})")
    print(f"Classification rule: score > +{SCORE_THRESHOLD:.2f} => Positive, score < -{SCORE_THRESHOLD:.2f} => Negative, else Neutral")
    print("=" * 72)

    tb_val_metrics = compute_metrics(val_3c["Sentiment"], val_3c["TextBlob_Pred"])
    vader_val_metrics = compute_metrics(val_3c["Sentiment"], val_3c["VADER_Pred"])
    print_classification_report("TextBlob (Validation)", tb_val_metrics)
    print_classification_report("VADER (Validation)", vader_val_metrics)

    tb_val_corr = val_3c["TextBlob_Polarity"].corr(val_3c["Sentiment_Score"])
    vader_val_corr = val_3c["VADER_Compound"].corr(val_3c["Sentiment_Score"])
    print(f"\n  Pearson r vs. ground-truth label (-1/0/+1) on validation:")
    print(f"    TextBlob : {tb_val_corr:.4f}")
    print(f"    VADER    : {vader_val_corr:.4f}")

    # Compact training-set reference benchmark
    tb_train_metrics = compute_metrics(train_3c["Sentiment"], train_3c["TextBlob_Pred"])
    vader_train_metrics = compute_metrics(train_3c["Sentiment"], train_3c["VADER_Pred"])
    tb_train_corr = train_3c["TextBlob_Polarity"].corr(train_3c["Sentiment_Score"])
    vader_train_corr = train_3c["VADER_Compound"].corr(train_3c["Sentiment_Score"])

    print("\n[Training Set Reference — 3-Class Subset]")
    print(f"  n = {len(train_3c):,} (excluded {train_stats['irrelevant_rows']:,} Irrelevant tweets)")
    print(f"  TextBlob : Accuracy = {tb_train_metrics['accuracy']*100:.2f}%, Macro F1 = {tb_train_metrics['macro_f1']:.4f}, r = {tb_train_corr:.4f}")
    print(f"  VADER    : Accuracy = {vader_train_metrics['accuracy']*100:.2f}%, Macro F1 = {vader_train_metrics['macro_f1']:.4f}, r = {vader_train_corr:.4f}")

    # Per-entity breakdown
    entity_df = compute_entity_breakdown(train_df)
    print("\n" + "=" * 72)
    print(f"PER-ENTITY SENTIMENT BREAKDOWN (All {len(entity_df)} Entities, Training n={len(train_df):,})")
    print("=" * 72)
    print("  Top 5 Most Positive Entities (Net = %Positive - %Negative):")
    for ent, row in entity_df.head(5).iterrows():
        print(
            f"    {ent:<34} Net: {row['Net_Sentiment']:+6.2f}% "
            f"(Pos {row['Pct_Positive']:5.1f}% | Neg {row['Pct_Negative']:5.1f}% | n={int(row['Total']):,})"
        )
    print("  Top 5 Most Negative Entities (Net = %Positive - %Negative):")
    for ent, row in entity_df.tail(5).iloc[::-1].iterrows():
        print(
            f"    {ent:<34} Net: {row['Net_Sentiment']:+6.2f}% "
            f"(Pos {row['Pct_Positive']:5.1f}% | Neg {row['Pct_Negative']:5.1f}% | n={int(row['Total']):,})"
        )

    # Save charts
    print("\n[Charts] Generating visualizations in outputs/...")
    chart_paths = [
        OUTPUT_DIR / "sentiment_distribution.png",
        OUTPUT_DIR / "polarity_comparison.png",
        OUTPUT_DIR / "entity_sentiment.png",
        OUTPUT_DIR / "positive_negative_wordclouds.png",
        OUTPUT_DIR / "model_confusion_validation.png",
    ]
    plot_sentiment_distribution(train_df, val_df, chart_paths[0])
    plot_polarity_comparison(train_df, chart_paths[1])
    plot_entity_sentiment(entity_df, len(train_df), chart_paths[2])
    plot_wordclouds(train_df, chart_paths[3])
    plot_confusion_matrices(tb_val_metrics, vader_val_metrics, chart_paths[4])

    for p in chart_paths:
        print(f"  Saved: {p.relative_to(BASE_DIR)} ({p.stat().st_size:,} bytes)")

    if args.show:
        import matplotlib.pyplot as plt
        import matplotlib.image as mpimg

        for p in chart_paths:
            fig = plt.figure(figsize=(10, 6))
            plt.imshow(mpimg.imread(p))
            plt.axis("off")
            plt.title(p.name)
            plt.tight_layout()
        plt.show()

    print(f"\nCompleted successfully in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
