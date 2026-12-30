# Twitter Entity Sentiment Analysis

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Exploratory sentiment analysis and lexicon-model benchmark on the **Twitter Entity Sentiment Analysis** dataset, comparing **TextBlob** and **VADER** across 32 gaming and tech entities with reproducible, publication-ready charts saved to `outputs/`.

---

## Key Improvements & Data Quality Fixes

- **Headerless CSV loading (`header=None`)**: Both `twitter_training.csv` (74,682 rows) and `twitter_validation.csv` (1,000 rows) contain no header row; passing `header=None` prevents silently dropping the first tweet from each file.
- **UTF-8 encoding**: Both files decode cleanly as strict UTF-8 (`encoding="utf-8", encoding_errors="replace"`), eliminating `latin1` mojibake (smart quotes, apostrophes, and emojis such as `🤣`). Nine literal `U+FFFD` replacement characters present in the source training CSV are stripped before WordCloud rendering.
- **Explicit 4-class label handling**: All four labels (`Negative`, `Neutral`, `Positive`, `Irrelevant`) are retained for overall distribution and per-entity breakdowns. For 3-class polarity benchmarking (`Negative` / `Neutral` / `Positive`), `Irrelevant` rows are explicitly separated (`12,842` in cleaned training, `172` in validation) rather than silently dropped to `NaN`.
- **Full validation benchmark**: Uses the previously unused `twitter_validation.csv` set, `Entity` column, `VADER_Compound`, and `Sentiment_Score` to benchmark TextBlob vs. VADER with full classification reports, Pearson correlation, and confusion matrices.
- **Readable visualizations**: Replaces an unreadable 74k-point scatter band with violin + inner boxplot score distributions, adds side-by-side training/validation counts, ranks all 32 entities by net sentiment, removes URL/handle/contraction artifacts from WordClouds, and writes all charts headlessly to `outputs/` (`--show` opens interactive windows).

---

## Dataset Summary

| Split | Raw Rows | Null / Blank Dropped | Clean Rows | Exact Duplicates (Clean) | Entities | 3-Class Polarity | Irrelevant |
|---|---:|---:|---:|---:|---:|---:|---:|
| `twitter_training.csv` | 74,682 | 686 null / 172 blank | 73,824 | 2,340 | 32 | 60,982 | 12,842 (17.4%) |
| `twitter_validation.csv` | 1,000 | 0 / 0 | 1,000 | 0 | 32 | 828 | 172 (17.2%) |

### Class Distribution (Clean Non-Empty Rows)

| Class | Training Count | Training Share | Validation Count | Validation Share |
|---|---:|---:|---:|---:|
| Negative | 22,312 | 30.22% | 266 | 26.60% |
| Neutral | 18,051 | 24.45% | 285 | 28.50% |
| Positive | 20,619 | 27.93% | 277 | 27.70% |
| Irrelevant | 12,842 | 17.40% | 172 | 17.20% |

![Sentiment Distribution](outputs/sentiment_distribution.png)

---

## TextBlob vs. VADER Benchmark

Both lexicons are evaluated on the **3-class polarity subset** using an identical threshold rule:
- `score > +0.05` → `Positive`
- `score < -0.05` → `Negative`
- `-0.05 ≤ score ≤ +0.05` → `Neutral`

### Validation Set (`n = 828`, excluding `172` Irrelevant tweets)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Pearson r |
|---|---:|---:|---:|---:|---:|---:|
| **TextBlob** | **48.19%** | 0.4731 | 0.4838 | **0.4724** | **0.4707** | 0.3601 |
| **VADER** | **48.19%** | 0.4554 | 0.4871 | 0.4392 | 0.4353 | **0.4072** |

Per-class validation breakdown:

| Model | Class | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| TextBlob | Negative | 0.5097 | 0.4925 | 0.5010 | 266 |
| TextBlob | Neutral | 0.4000 | 0.2947 | 0.3394 | 285 |
| TextBlob | Positive | 0.5097 | 0.6643 | 0.5768 | 277 |
| VADER | Negative | 0.4909 | 0.6090 | 0.5436 | 266 |
| VADER | Neutral | 0.3778 | 0.1193 | 0.1813 | 285 |
| VADER | Positive | 0.4975 | 0.7329 | 0.5927 | 277 |

*Reference on training 3-class subset (`n = 60,982`):* **TextBlob** accuracy `47.74%` (Macro F1 `0.4699`, `r = 0.3720`) vs. **VADER** accuracy `49.94%` (Macro F1 `0.4691`, `r = 0.4091`).

**Key takeaway:** Both models tie at **48.19%** validation accuracy, yet behave very differently. **VADER** correlates more strongly with human polarity (`r = 0.4072` vs. `0.3601`) and captures more extreme tweets (Negative recall `60.9%`, Positive recall `73.3%`), but aggressively misclassifies Neutral tweets (only `11.9%` Neutral recall). **TextBlob** assigns far more scores near zero, giving higher Macro F1 (`0.4724`) and Weighted F1 (`0.4707`). Neither rule-based lexicon solves sarcasm, domain slang, or entity-specific sentiment—making supervised fine-tuning the clear next step for higher accuracy.

![Validation Confusion Matrices](outputs/model_confusion_validation.png)

![Score Distributions by Ground-Truth Label](outputs/polarity_comparison.png)

---

## Per-Entity Sentiment Highlights (Training Set, `n = 73,824`)

Net sentiment is calculated as `% Positive − % Negative` across all 4 classes for each of the 32 entities.

| Rank | Most Positive Entities | Net | Pos % | Neg % | Tweets |
|---:|---|---:|---:|---:|---:|
| 1 | `AssassinsCreed` | **+47.65%** | 64.4% | 16.8% | 2,231 |
| 2 | `RedDeadRedemption(RDR)` | **+27.69%** | 41.3% | 13.6% | 2,246 |
| 3 | `Borderlands` | **+25.92%** | 44.6% | 18.7% | 2,280 |
| 4 | `Cyberpunk2077` | **+24.98%** | 42.0% | 17.1% | 2,250 |
| 5 | `PlayStation5(PS5)` | **+21.07%** | 40.9% | 19.8% | 2,288 |

| Rank | Most Negative Entities | Net | Pos % | Neg % | Tweets |
|---:|---|---:|---:|---:|---:|
| 1 | `MaddenNFL` | **-54.56%** | 16.7% | 71.3% | 2,370 |
| 2 | `NBA2K` | **-44.58%** | 18.1% | 62.7% | 2,342 |
| 3 | `FIFA` | **-29.05%** | 21.2% | 50.3% | 2,320 |
| 4 | `TomClancysRainbowSix` | **-25.66%** | 21.6% | 47.3% | 2,354 |
| 5 | `johnson&johnson` | **-24.78%** | 11.6% | 36.4% | 2,324 |

![Net Sentiment by Entity](outputs/entity_sentiment.png)

---

## Word Clouds (Cleaned Text)

URLs, `pic.twitter.com` / `medal.tv` links, `@mentions`, anonymized `RhandlerR` handles, literal `U+FFFD` characters, contraction fragments, and common stopwords are removed before rendering while keeping raw text untouched for VADER scoring.

![Positive vs Negative WordClouds](outputs/positive_negative_wordclouds.png)

---

## Project Structure

```text
PRODIGY_DS_04/
├── twitter_sentiment_data.py          # Main analysis, benchmark & plotting script
├── twitter_training.csv               # Headerless UTF-8 training dataset (74,682 rows)
├── twitter_validation.csv             # Headerless UTF-8 validation dataset (1,000 rows)
├── outputs/
│   ├── sentiment_distribution.png     # 4-class train vs validation distribution
│   ├── polarity_comparison.png        # TextBlob vs VADER score violin/box plots
│   ├── entity_sentiment.png           # All 32 entities ranked by net sentiment
│   ├── positive_negative_wordclouds.png
│   └── model_confusion_validation.png # Validation confusion matrices (3-class)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Installation & Usage

```bash
pip install -r requirements.txt
python twitter_sentiment_data.py
```

By default the script runs headlessly (`Agg` backend) and saves all five charts to `outputs/`. Pass `--show` to open interactive Matplotlib windows after saving:

```bash
python twitter_sentiment_data.py --show
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
