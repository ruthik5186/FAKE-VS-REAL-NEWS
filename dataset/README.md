# Dataset Directory

Due to GitHub's file size limits (files exceeding 50MB/100MB cannot be pushed directly via standard git), the full raw and preprocessed CSV files are stored locally and excluded from version control:

- `Fake.csv` (~62.8 MB) — Original Kaggle Fake News dataset
- `True.csv` (~53.6 MB) — Original Kaggle Real News dataset
- `combined_news.csv` (~99.9 MB) — Combined, deduplicated dataset (39,105 rows)
- `cleaned_news.csv` (~194.5 MB) — Regex-cleaned text dataset (39,100 rows)

### Dataset Source
Download the original dataset from Kaggle:
👉 [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

Place `Fake.csv` and `True.csv` into this `dataset/` directory.

### Generating Combined and Cleaned Data
To regenerate `combined_news.csv` and `cleaned_news.csv`, run:
```bash
python src/data_preprocessing.py
```
This script handles missing values, drops duplicates, cleans text via regex, and saves the cleaned dataset.

The deployed Streamlit application uses pre-trained serialized model weights and TF-IDF matrices from the `models/` directory, so raw CSV files are not required at runtime.
