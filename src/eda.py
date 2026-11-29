"""
Exploratory Data Analysis (EDA) Module
---------------------------------------
This module performs comprehensive exploratory data analysis on the news dataset:
1. Dataset summary statistics (counts, missing values, duplicates).
2. Class distribution analysis (Fake vs Real).
3. Text length distributions (headline and article word counts).
4. Word frequency analysis and top vocabulary by class.
5. High-resolution visualizations saved to the outputs/ directory.
"""

import os
from collections import Counter
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/script plotting
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.feature_extraction import text


def set_plot_style():
    """Configures modern styling for Matplotlib and Seaborn figures."""
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.titlesize': 16,
        'figure.dpi': 150
    })


def plot_class_distribution(df: pd.DataFrame, output_dir: str):
    """
    Plots the count and percentage breakdown of Fake vs Real news articles.
    Saves figure to output_dir/class_distribution.png.
    """
    counts = df['label'].value_counts()
    colors = ['#e74c3c', '#2ecc71'] if counts.index[0] == 'Fake' else ['#2ecc71', '#e74c3c']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # 1. Bar Chart
    sns.barplot(x=counts.index, y=counts.values, palette=colors, ax=ax1)
    ax1.set_title("Class Distribution (Counts)", pad=15, fontweight='bold')
    ax1.set_xlabel("News Category")
    ax1.set_ylabel("Number of Articles")
    for p in ax1.patches:
        ax1.annotate(f"{int(p.get_height()):,}", 
                     (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                     ha='center', va='center', color='white', fontweight='bold', fontsize=12)
        
    # 2. Donut / Pie Chart
    ax2.pie(counts.values, labels=counts.index, autopct='%1.1f%%', startangle=140, 
            colors=colors, explode=(0.04, 0.04), textprops={'fontsize': 12, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    ax2.set_title("Class Percentage Breakdown", pad=15, fontweight='bold')
    
    plt.tight_layout()
    out_path = os.path.join(output_dir, "class_distribution.png")
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def plot_length_distributions(df: pd.DataFrame, output_dir: str):
    """
    Plots the word count distributions for news headlines and article bodies,
    separated by Fake and Real categories.
    """
    # Calculate word counts
    df['title_word_count'] = df['title'].fillna('').apply(lambda x: len(x.split()))
    df['text_word_count'] = df['text'].fillna('').apply(lambda x: len(x.split()))
    
    # 1. Headline Length Distribution
    plt.figure(figsize=(11, 5))
    sns.histplot(data=df, x='title_word_count', hue='label', bins=40, kde=True,
                 palette={'Fake': '#e74c3c', 'Real': '#2ecc71'}, element='step', common_norm=False)
    plt.title("Headline Length Distribution (Word Count)", fontsize=14, fontweight='bold', pad=12)
    plt.xlabel("Headline Word Count")
    plt.ylabel("Density / Frequency")
    plt.xlim(0, 45)
    plt.tight_layout()
    out_headline = os.path.join(output_dir, "headline_length_distribution.png")
    plt.savefig(out_headline, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_headline}")
    
    # 2. Article Length Distribution (Capped at 99th percentile for clean display)
    cap_val = int(df['text_word_count'].quantile(0.98))
    filtered_df = df[df['text_word_count'] <= cap_val]
    
    plt.figure(figsize=(11, 5))
    sns.histplot(data=filtered_df, x='text_word_count', hue='label', bins=50, kde=True,
                 palette={'Fake': '#e74c3c', 'Real': '#2ecc71'}, element='step', common_norm=False)
    plt.title("Article Body Length Distribution (Word Count)", fontsize=14, fontweight='bold', pad=12)
    plt.xlabel("Article Body Word Count")
    plt.ylabel("Density / Frequency")
    plt.tight_layout()
    out_article = os.path.join(output_dir, "article_length_distribution.png")
    plt.savefig(out_article, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_article}")


def get_top_n_words(corpus: pd.Series, n=20, stop_words=None):
    """Extracts top n most frequent words from a text series excluding stopwords."""
    if stop_words is None:
        stop_words = list(text.ENGLISH_STOP_WORDS)
        
    stop_words_set = set(stop_words).union({'said', 'reuters', 'trump', 'clinton', 'us', 'year', 'state', 'people', 'new'})
    
    word_counter = Counter()
    for text_sample in corpus.dropna():
        tokens = text_sample.split()
        filtered = [w for w in tokens if len(w) > 2 and w not in stop_words_set]
        word_counter.update(filtered)
        
    return word_counter.most_common(n)


def plot_top_words(df: pd.DataFrame, output_dir: str, n=20):
    """
    Plots horizontal bar charts of the top N most frequent words
    in Fake and Real news articles.
    """
    fake_words = get_top_n_words(df[df['label'] == 'Fake']['cleaned_text'], n=n)
    real_words = get_top_n_words(df[df['label'] == 'Real']['cleaned_text'], n=n)
    
    # Fake News Top Words
    plt.figure(figsize=(10, 7))
    words, counts = zip(*fake_words)
    sns.barplot(x=list(counts), y=list(words), palette='Reds_r')
    plt.title(f"Top {n} Most Frequent Words in Fake News", fontsize=14, fontweight='bold', pad=12)
    plt.xlabel("Frequency Count")
    plt.ylabel("Words")
    plt.tight_layout()
    out_fake = os.path.join(output_dir, "top_words_fake.png")
    plt.savefig(out_fake, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_fake}")
    
    # Real News Top Words
    plt.figure(figsize=(10, 7))
    words, counts = zip(*real_words)
    sns.barplot(x=list(counts), y=list(words), palette='Greens_r')
    plt.title(f"Top {n} Most Frequent Words in Real News", fontsize=14, fontweight='bold', pad=12)
    plt.xlabel("Frequency Count")
    plt.ylabel("Words")
    plt.tight_layout()
    out_real = os.path.join(output_dir, "top_words_real.png")
    plt.savefig(out_real, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_real}")


def run_eda(cleaned_csv_path: str, output_dir: str):
    """Main function to run EDA and generate all analysis artifacts."""
    print(f"Reading cleaned dataset from: {cleaned_csv_path}")
    df = pd.read_csv(cleaned_csv_path)
    os.makedirs(output_dir, exist_ok=True)
    
    set_plot_style()
    
    print("\n--- Summary Statistics ---")
    print(f"Total Records: {len(df):,}")
    print(f"Missing Values:\n{df.isnull().sum()}")
    print(f"Duplicate cleaned_text rows: {df['cleaned_text'].duplicated().sum():,}")
    print(f"Class Breakdown:\n{df['label'].value_counts()}")
    
    print("\n--- Generating Visualizations ---")
    plot_class_distribution(df, output_dir)
    plot_length_distributions(df, output_dir)
    plot_top_words(df, output_dir, n=20)
    print("\nEDA Visualizations successfully generated and saved to outputs/!")


if __name__ == "__main__":
    cleaned_path = os.path.join("dataset", "cleaned_news.csv")
    output_folder = "outputs"
    run_eda(cleaned_path, output_folder)
