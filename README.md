# Twitter Sentiment Analysis

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive project for performing sentiment analysis on Twitter data using Python. This project utilizes both TextBlob and VADER sentiment analysis tools and provides insightful visualizations, including sentiment distribution plots and word clouds.

---

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Data Format](#data-format)
- [Customization](#customization)
- [License](#license)

---

## Overview

This project analyzes the sentiment of tweets, classifying them as Positive, Negative, or Neutral. It demonstrates how to preprocess data, apply multiple sentiment analysis techniques, and visualize the results for better understanding and presentation.

## Project Structure

- `twitter_sentiment_data.py` — Main script for data processing, sentiment analysis, and visualization.
- `twitter_training.csv` — Training dataset containing tweets and their sentiment labels.
- `twitter_validation.csv` — Validation dataset for further analysis or model evaluation.

## Features

- Data cleaning and preprocessing
- Sentiment polarity calculation using TextBlob
- Sentiment scoring using VADER
- Sentiment distribution visualization (count plot)
- Word cloud generation for positive tweets
- Sentiment polarity scatter plot

## Installation

1. Clone this repository or download the files to your local machine.
2. Install the required Python packages:

   ```bash
   pip install textblob vaderSentiment wordcloud matplotlib seaborn pandas numpy
   ```

## Usage

1. Ensure all required packages are installed (see above).
2. Place the `twitter_training.csv` file in the project directory.
3. Run the script:

   ```bash
   python twitter_sentiment_data.py
   ```

4. The script will display the following visualizations:
   - Sentiment distribution (count plot)
   - Word cloud of positive tweets
   - Sentiment polarity scatter plot

## Data Format

The CSV files should have the following columns:

| Column     | Description                              |
|------------|------------------------------------------|
| Tweet_ID   | Unique identifier for each tweet         |
| Entity     | The subject or topic of the tweet        |
| Sentiment  | Sentiment label (Positive/Negative/Neutral) |
| Text       | The tweet content                        |

## Customization

- **Analyze a different dataset:** Change the `file_path` variable in `twitter_sentiment_data.py` to point to your dataset.
- **Save plots:** Replace `plt.show()` with `plt.savefig('filename.png')` in the script to save plots as image files instead of displaying them.
- **Extend analysis:** Modify or add new visualizations and analyses as needed.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details. 