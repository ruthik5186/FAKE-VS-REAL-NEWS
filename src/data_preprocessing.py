"""
Data Preprocessing Module
-------------------------
This module provides functions for:
1. Loading and combining raw Fake and True news datasets.
2. Handling missing values and removing duplicate records.
3. Dedicated Regular Expression (Regex) text cleaning pipeline.
4. Generating the combined and cleaned datasets.
"""

import os
import re
import pandas as pd
import numpy as np


def clean_text_regex(text: str) -> str:
    """
    Cleans and normalizes news text using Regular Expressions (Regex).
    
    Steps:
    1. Safe handling of None, NaN, or non-string inputs.
    2. Convert all text to lowercase.
    3. Remove URLs (http, https, www, ftp).
    4. Remove HTML tags and HTML entities.
    5. Remove email addresses.
    6. Remove unwanted special characters, symbols, and punctuation.
    7. Remove standalone numbers/digits to focus on semantic vocabulary.
    8. Normalize multiple whitespaces into a single space and strip.
    
    Parameters:
        text (str): Raw input news text or headline.
        
    Returns:
        str: Cleaned, normalized string.
    """
    if text is None or not isinstance(text, str):
        return ""
    
    # 1. Convert to lowercase
    text = text.lower()
    
    # 2. Remove URLs (http, https, www, etc.)
    text = re.sub(r'https?://\S+|www\.\S+|ftp://\S+', ' ', text)
    
    # 3. Remove HTML tags and entities
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'&\w+;', ' ', text)
    
    # 4. Remove email addresses
    text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', ' ', text)
    
    # 5. Remove unwanted special characters and symbols, keeping only letters and spaces
    # This also removes bracketed publisher tags like [Reuters], (Reuters), etc.
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # 6. Normalize multiple whitespaces and strip leading/trailing whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def load_and_combine_data(fake_csv_path: str, true_csv_path: str, output_csv_path: str = None, random_state: int = 42) -> pd.DataFrame:
    """
    Loads Fake.csv and True.csv, assigns class labels ('Fake' and 'Real'),
    combines them, shuffles with a fixed random seed, removes duplicates,
    handles missing or empty fields, and saves the combined dataset.
    
    Parameters:
        fake_csv_path (str): Filepath to Fake.csv
        true_csv_path (str): Filepath to True.csv
        output_csv_path (str, optional): Destination filepath for combined_news.csv
        random_state (int): Random seed for reproducible shuffling
        
    Returns:
        pd.DataFrame: Combined, deduplicated, and shuffled DataFrame
    """
    print(f"Loading Fake news from: {fake_csv_path}")
    df_fake = pd.read_csv(fake_csv_path)
    print(f"Loaded {len(df_fake)} fake news records.")
    
    print(f"Loading Real news from: {true_csv_path}")
    df_true = pd.read_csv(true_csv_path)
    print(f"Loaded {len(df_true)} real news records.")
    
    # Assign labels
    df_fake['label'] = 'Fake'
    df_true['label'] = 'Real'
    
    # Concatenate both datasets
    df_combined = pd.concat([df_fake, df_true], ignore_index=True)
    print(f"Total records before deduplication: {len(df_combined)}")
    
    # Handle missing / null values in text and title columns
    df_combined['title'] = df_combined['title'].fillna('')
    df_combined['text'] = df_combined['text'].fillna('')
    
    # Remove duplicates based on title and text
    initial_count = len(df_combined)
    df_combined = df_combined.drop_duplicates(subset=['title', 'text'])
    duplicates_removed = initial_count - len(df_combined)
    print(f"Duplicate records removed: {duplicates_removed}. Remaining records: {len(df_combined)}")
    
    # Remove records where both title and text are completely blank
    df_combined = df_combined[~((df_combined['title'].str.strip() == '') & (df_combined['text'].str.strip() == ''))]
    
    # Shuffle dataset for random distribution of classes
    df_combined = df_combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    
    # Save if output path provided
    if output_csv_path:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        df_combined.to_csv(output_csv_path, index=False)
        print(f"Saved combined dataset to: {output_csv_path}")
        
    return df_combined


def create_cleaned_dataset(combined_df_or_path, output_csv_path: str = None) -> pd.DataFrame:
    """
    Applies the regex text-cleaning pipeline to the combined dataset.
    Combines headline ('title') and article body ('text') into 'cleaned_text'.
    Preserves original columns ('title', 'text', 'subject', 'date', 'label').
    
    Parameters:
        combined_df_or_path: pd.DataFrame or path to combined_news.csv
        output_csv_path (str, optional): Destination filepath for cleaned_news.csv
        
    Returns:
        pd.DataFrame: Cleaned dataset containing 'cleaned_text' column
    """
    if isinstance(combined_df_or_path, str):
        df = pd.read_csv(combined_df_or_path)
    else:
        df = combined_df_or_path.copy()
        
    print(f"Applying Regex cleaning on {len(df)} records...")
    
    # Safely combine title and text with space separation
    combined_raw_text = df['title'].fillna('') + ' ' + df['text'].fillna('')
    
    # Apply regex cleaning
    df['cleaned_text'] = combined_raw_text.apply(clean_text_regex)
    
    # Filter out any rows where cleaned_text resulted in empty string
    empty_cleaned_mask = df['cleaned_text'].str.strip() == ''
    empty_count = empty_cleaned_mask.sum()
    if empty_count > 0:
        print(f"Removing {empty_count} rows with empty cleaned_text.")
        df = df[~empty_cleaned_mask].reset_index(drop=True)
        
    print(f"Cleaned dataset shape: {df.shape}")
    
    if output_csv_path:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        df.to_csv(output_csv_path, index=False)
        print(f"Saved cleaned dataset to: {output_csv_path}")
        
    return df


if __name__ == "__main__":
    fake_path = os.path.join("dataset", "Fake.csv")
    true_path = os.path.join("dataset", "True.csv")
    combined_path = os.path.join("dataset", "combined_news.csv")
    cleaned_path = os.path.join("dataset", "cleaned_news.csv")
    
    print("--- Phase 1: Combine Datasets ---")
    combined_df = load_and_combine_data(fake_path, true_path, combined_path)
    
    print("\n--- Phase 3: Text Preprocessing using Regex ---")
    cleaned_df = create_cleaned_dataset(combined_df, cleaned_path)
    print("\nData preprocessing complete!")
