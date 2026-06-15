# Amazon Product Intelligence
### What separates a genuinely helpful review from the noise?

**Tools:** Python · pandas · VADER · TF-IDF · scikit-learn · nltk  
**Dataset:** [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) · 393,933 reviews across 67,624 products (1999–2012)

---

## Business Problem

> *An e-commerce marketplace wants to surface the most helpful product reviews to the top of the page immediately, before they accumulate votes. Can we predict review helpfulness from text and metadata alone, and rank products by their true quality rather than their raw average?*

---

## Key Findings

| Finding | Business Implication |
|---------|---------------------|
| **64% of reviews are 5-star** (J-curve bias confirmed) | Raw average ratings overstate product quality; Bayesian scoring is essential |
| **1-star reviews are voted more helpful** than 5-star reviews | Critical reviews carry more decision-making value per vote |
| **Long reviews are 82% helpful** vs 72% for short ones | Review length is a strong helpfulness signal |
| **44.5% of 1-star reviews have positive VADER text** | Customers soften negative experiences in language even when giving low stars |
| **Helpfulness model AUC: 0.828** | Sufficient for production deployment to surface quality reviews early |

---

## Standout Analyses

### Bayesian Product Ranking
A product with 4.9★ from 3 reviews is not better than 4.7★ from 800 reviews. Using the IMDB Weighted Rating formula, every product receives a score that accounts for review volume, pulling low-count outliers toward the global mean and giving high-volume products their true rank.

![Bayesian Ranking](assets/bayesian_ranking.png)

### Sentiment vs Stars: Where They Disagree
VADER sentiment scoring reveals that star ratings and actual text tone frequently diverge. Nearly half of all 1-star reviews contain *positive-sounding language*, with customers hedging or softening their disappointment. This has real implications for any model that treats star ratings as ground truth.

![Sentiment vs Stars](assets/sentiment_vs_stars.png)

### Helpfulness Analysis
Reviews with ≥5 helpfulness votes are analysed to uncover what structural features predict whether a review will be voted useful, before it has any votes at all.

![Helpfulness Analysis](assets/helpfulness_analysis.png)

### Word Intelligence
The vocabulary of satisfaction vs disappointment, after aggressive stopword removal and lemmatisation: showing the exact words that define each extreme.

![Word Frequency](assets/word_frequency.png)

### Helpfulness Prediction Model
TF-IDF (3,000 features, unigrams + bigrams) combined with metadata features (star rating, review length, year, summary presence) fed into a Logistic Regression classifier.

![Helpfulness Model](assets/helpfulness_model.png)

---

## Model Performance

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.828** |
| Method | TF-IDF + metadata → Logistic Regression |
| Target | Will this review be voted ≥80% helpful? |
| Training set | Reviews with ≥5 helpfulness votes |

---

## How to Run

```bash
git clone https://github.com/Jaslinegati/amazon-product-intelligence
python3.11 -m venv .venv
.venv/Scripts/pip install -r requirements.txt

# Download dataset from Kaggle into data/raw/
# https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
# File needed: Reviews.csv

jupyter lab
```

---

*Prepared by Jasline Mwita · Data Analyst & Data Scientist*
