# 📰 TruthLens: Fake vs Real News Text Classifier App

An end-to-end Machine Learning and Natural Language Processing (NLP) system that detects and classifies news articles as **Fake** or **Real**. Built using Python, Scikit-learn, Regular Expressions (`re`), TF-IDF Vectorization, Multinomial Naive Bayes, Logistic Regression, and Streamlit.

---

## 📌 Table of Contents
1. [Project Overview & Problem Statement](#-project-overview--problem-statement)
2. [Key Objectives](#-key-objectives)
3. [Dataset Description](#-dataset-description)
4. [Dataset Preparation & Deduplication](#-dataset-preparation--deduplication)
5. [Text Preprocessing Pipeline (Regex)](#-text-preprocessing-pipeline-regex)
6. [Feature Extraction (TF-IDF Vectorization)](#-feature-extraction-tf-idf-vectorization)
7. [Machine Learning Algorithms](#-machine-learning-algorithms)
   - [Multinomial Naive Bayes](#1-multinomial-naive-bayes-multinomialnb)
   - [Logistic Regression](#2-logistic-regression-logisticregression)
8. [Actual Model Evaluation & Comparison](#-actual-model-evaluation--comparison)
9. [Best Model Justification](#-best-model-justification)
10. [Streamlit Web Application](#-streamlit-web-application)
11. [Project Folder Structure](#-project-folder-structure)
12. [Installation & Setup Instructions](#-installation--setup-instructions)
13. [How to Run the Project](#-how-to-run-the-project)
14. [Future Improvements](#-future-improvements)

---

## 🎯 Project Overview & Problem Statement

In the digital era, misinformation and fabricated news propagate rapidly across online platforms, causing widespread social, economic, and political consequences. Distinguishing legitimate, verified journalistic reporting from fabricated or sensationalized articles manually is impractical at scale.

**Problem Statement:**
Develop a complete, automated machine learning pipeline to clean raw news text using Regular Expressions, generate TF-IDF numerical feature vectors, train and evaluate Multinomial Naive Bayes and Logistic Regression classifiers, and deploy an interactive Streamlit web application that predicts whether a given headline or article is **Fake News** or **Real News** with probability confidence scores.

---

## 🎯 Key Objectives
- **Data Integrity:** Preserve original dataset files while systematically combining and deduplicating records.
- **Robust Preprocessing:** Strip HTML tags, URLs, email addresses, punctuation noise, and extraneous characters using regular expressions.
- **Zero Data Leakage:** Ensure TF-IDF vectorization is fitted strictly on the training set.
- **Algorithmic Rigor:** Train and evaluate both generative/probabilistic (`MultinomialNB`) and discriminative (`LogisticRegression`) classifiers on the exact same data split.
- **Explainability:** Provide clear explanations, confidence breakdowns, and educational context for college-level faculty review.
- **Interactive Web App:** Deliver an intuitive Streamlit interface featuring real-time inference, model comparison, and interactive performance dashboards.

---

## 📁 Dataset Description

- **Source:** [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- **Original Files:**
  - `Fake.csv`: 23,481 articles labeled as Fake.
  - `True.csv`: 21,417 articles labeled as Real.
- **Original Columns:**
  - `title`: The headline of the news article.
  - `text`: The full body content of the news article.
  - `subject`: The thematic category (e.g., Politics, World News, Government).
  - `date`: The publication date.

---

## 🔄 Dataset Preparation & Deduplication

During inspection, extensive duplicate articles were discovered across both raw datasets. The dataset preparation pipeline executes the following:
1. Loads `Fake.csv` and `True.csv` without modifying original files.
2. Appends target label: `'Fake'` for Fake news, `'Real'` for True news.
3. Concatenates both dataframes (44,898 total raw records).
4. Drops duplicate rows based on matching `title` and `text` (5,793 duplicates removed).
5. Filters out blank rows where both headline and text are empty.
6. Shuffles the combined records using a fixed random seed (`random_state=42`) for reproducibility.
7. Saves the intermediate combined dataset to `dataset/combined_news.csv` (39,105 rows).

---

## 🧹 Text Preprocessing Pipeline (Regex)

Raw text contains HTML artifacts, URLs, news agency datelines, and punctuation that introduce noise. A dedicated regex cleaning function (`clean_text_regex`) standardizes the text:

1. **Lowercasing:** Converts all characters to lowercase to unify vocabulary (e.g., *"Trump"* and *"trump"*).
2. **URL Removal:** Matches and deletes web addresses (`re.sub(r'https?://\S+|www\.\S+|ftp://\S+', ' ', text)`).
3. **HTML Tag & Entity Stripping:** Removes `<...>` tags and entity codes like `&amp;`, `&nbsp;`.
4. **Email Address Removal:** Strips `[\w\.-]+@[\w\.-]+\.\w+`.
5. **Punctuation & Special Character Removal:** Replaces non-alphabetic characters (`[^a-zA-Z\s]`) with spaces, preserving clean word boundaries while stripping publisher stamps (such as `[Reuters]`, `(Reuters)`).
6. **Whitespace Normalization:** Collapses consecutive tabs, spaces, and linebreaks into a single space.
7. **Headline & Body Concatenation:** Combines headline (`title`) and article body (`text`) into `cleaned_text` so that both contribute to classification.
8. Saves the final processed dataset to `dataset/cleaned_news.csv` (**39,100 clean records**).

---

## 🧮 Feature Extraction (TF-IDF Vectorization)

Machine learning classifiers require numerical representations. We use **Term Frequency-Inverse Document Frequency (TF-IDF)**:

$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

- **Stratified Split:** 80% training (31,280 samples) and 20% testing (7,820 samples) maintaining class proportions (`random_state=42`).
- **Strict Fitting:** The `TfidfVectorizer` is fitted **strictly on the training data**, and then used to transform both training and testing sets.
- **Parameters Configured:**
  - `ngram_range=(1, 2)`: Captures single keywords (*"election"*) and bigram phrases (*"white house"*, *"breaking news"*).
  - `max_features=10,000`: Retains the top 10,000 most predictive features.
  - `stop_words='english'`: Discards non-informative grammatical stop words.
  - `min_df=2`, `max_df=0.95`: Prunes one-off typos and corpus-wide terms.

---

## 🤖 Machine Learning Algorithms

### 1. Multinomial Naive Bayes (`MultinomialNB`)
- **Concept:** A probabilistic generative classifier based on Bayes' Theorem:
  $$P(\text{Class} | \text{Features}) = \frac{P(\text{Class}) \prod_{i=1}^n P(x_i | \text{Class})}{P(\text{Features})}$$
- **Laplace Smoothing ($\alpha = 1.0$):** Adds pseudocounts to avoid zero probabilities for words unseen in a specific class during training.
- **Characteristics:** Extremely fast training, lightweight memory footprint, highly effective baseline for high-dimensional text.

### 2. Logistic Regression (`LogisticRegression`)
- **Concept:** A linear discriminative classifier that models the log-odds of a news article being Real vs. Fake using the sigmoid function:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}, \quad z = \mathbf{w}^T \mathbf{x} + b$$
- **Optimization:** Solved via the L-BFGS optimizer with L2 weight regularization (`C=1.0`, `max_iter=1000`).
- **Characteristics:** Directly models decision boundaries without assuming word independence; highly resilient to collinearity in sparse TF-IDF matrices.

---

## 📊 Actual Model Evaluation & Comparison

Both models were evaluated on the exact same unseen testing set (**7,820 articles**).

### Performance Summary Table

| Model | Accuracy | Precision (Real) | Recall (Real) | F1-Score (Real) | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | 95.28% | 95.83% | 95.45% | 95.64% | 95.25% |
| **Logistic Regression** | **98.84%** | **98.34%** | **99.53%** | **98.93%** | **98.83%** |

### Confusion Matrix Breakdown (7,820 Test Samples)

- **Multinomial Naive Bayes:**
  - True Negatives (Fake identified as Fake): 3,405
  - False Positives (Fake misclassified as Real): 176
  - False Negatives (Real misclassified as Fake): 193
  - True Positives (Real identified as Real): 4,046

- **Logistic Regression:**
  - True Negatives (Fake identified as Fake): 3,510
  - False Positives (Fake misclassified as Real): 71
  - False Negatives (Real misclassified as Fake): 20
  - True Positives (Real identified as Real): 4,219

*(Visualizations saved in `outputs/confusion_matrix.png` and `outputs/model_comparison.png`)*

---

## 🏆 Best Model Justification

**Logistic Regression is selected as the production model for TruthLens.**

**Justification:**
1. **Superior Accuracy & F1-score:** Logistic Regression achieved **98.84% Accuracy** and **98.93% F1-score**, outperforming Naive Bayes by +3.56% and +3.29% respectively.
2. **Exceptional Recall (99.53%):** Only 20 out of 4,239 real news articles were incorrectly flagged as fake.
3. **Low False Positive Rate:** Only 71 fake articles managed to evade detection out of 3,581 fake samples.
4. **Relaxed Independence Assumption:** While Naive Bayes assumes all words are mutually independent, Logistic Regression learns relative weights for correlated n-grams (e.g. *"white house"*, *"sources say"*).

---

## 💻 Streamlit Web Application

The interactive web application (`app.py`) features:
1. **News Prediction Tab:**
   - Input fields for Headline and Article Body.
   - Pre-loaded one-click sample articles for instant evaluation.
   - Distinct color-coded result banners (**FAKE NEWS** / **REAL NEWS**).
   - Prediction confidence scores and probability progress bars.
   - Collapsible expander showing preprocessed regex tokens.
   - Academic disclaimer clarifying algorithmic probability vs factual truth.
2. **Model Performance Dashboard Tab:**
   - Live KPI cards, actual evaluation metrics table, side-by-side confusion matrix heatmaps, and comparison bar charts.
3. **Exploratory Data Analysis (EDA) Tab:**
   - Class balance breakdown, headline & article length distribution charts, and top keyword frequency plots.
4. **About Project Tab:**
   - In-depth documentation of dataset, regex preprocessing, TF-IDF formulas, algorithm mechanics, and tech stack.

---

## 📂 Project Folder Structure

```text
IDS PROJECT/
│
├── dataset/
│   ├── Fake.csv                       # Original fake news dataset
│   ├── True.csv                       # Original real news dataset
│   ├── combined_news.csv              # Combined & deduplicated dataset (39,105 rows)
│   └── cleaned_news.csv               # Regex cleaned dataset (39,100 rows)
│
├── notebooks/
│   └── eda.ipynb                      # Jupyter notebook with step-by-step EDA & plots
│
├── src/
│   ├── data_preprocessing.py          # Dataset loading, deduplication & regex cleaning
│   ├── eda.py                         # EDA functions and plot generators
│   ├── model_training.py              # TF-IDF, model training, evaluation & artifact persistence
│   └── prediction.py                  # Inference API with artifact caching & error handling
│
├── models/
│   ├── naive_bayes_model.pkl          # Trained MultinomialNB model
│   ├── logistic_regression_model.pkl  # Trained Logistic Regression model
│   ├── tfidf_vectorizer.pkl           # Fitted TF-IDF vectorizer (10,000 features)
│   ├── best_model.pkl                 # Best performing model (Logistic Regression)
│   └── model_metadata.json            # Model parameters, evaluation metrics & metadata
│
├── outputs/
│   ├── class_distribution.png         # Bar & donut chart of Fake vs Real counts
│   ├── headline_length_distribution.png # Histogram of headline word lengths
│   ├── article_length_distribution.png  # Histogram of article body lengths
│   ├── top_words_fake.png             # Top 20 most frequent words in Fake news
│   ├── top_words_real.png             # Top 20 most frequent words in Real news
│   ├── confusion_matrix.png           # Side-by-side confusion matrix heatmaps
│   ├── model_comparison.png           # Grouped bar chart comparing model metrics
│   └── evaluation_results.csv         # Exported CSV containing accuracy, precision, recall, F1
│
├── test_pipeline.py                   # Automated 14-point verification test script
├── app.py                             # Interactive Streamlit Web Application
├── requirements.txt                   # Project dependencies
├── README.md                          # Comprehensive project documentation
└── .gitignore                         # Git ignore configuration
```

---

## 🛠️ Installation & Setup Instructions

### 1. Prerequisites
- Python 3.10+ (Tested on Python 3.12)
- Git (optional)

### 2. Clone or Open Project Directory
```bash
cd "c:\Users\itsme\Desktop\IDS PROJECT"
```

### 3. Create and Activate a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run the Project

### Step 1: Run the Complete Machine Learning Pipeline (Optional - Already Pre-Trained)
If you wish to re-execute data preparation, text cleaning, and model training:
```bash
# 1. Combine datasets and apply regex cleaning
python src/data_preprocessing.py

# 2. Generate EDA visualizations
python src/eda.py

# 3. Train models and generate evaluation metrics
python src/model_training.py
```

### Step 2: Run Automated Verification Tests
```bash
python test_pipeline.py
```
*(All 14 unit and pipeline verification checks should pass with green checkmarks)*

### Step 3: Launch the Streamlit Web Application
```bash
python -m streamlit run app.py
```
After running, open your web browser and navigate to:
```text
http://localhost:8501
```

---

## 🔮 Future Improvements

1. **Transformer-Based Models:** Fine-tune pre-trained language models (BERT, RoBERTa, DeBERTa) to capture deep semantic dependencies and subtle contextual nuances.
2. **Cross-Domain Testing:** Evaluate the classifier on modern contemporary news datasets (2024–2026) to assess out-of-distribution domain generalization.
3. **Claim & Entity Verification:** Integrate external knowledge graphs and fact-checking APIs (Google Fact Check Tools, PolitiFact) to cross-reference factual assertions against live databases.
4. **Explainable AI (XAI):** Integrate SHAP (SHapley Additive exPlanations) or LIME to highlight specific trigger words contributing to the prediction in the UI.

---
*Developed as an Academic Data Science and Machine Learning Demonstration Project.*
