"""
Verification Script for Cleaned Dataset
Author: Antigravity Assistant
Description: Checks the cleaned dataset for completeness, verifying 0 missing values,
             correct data types, and displays statistical summaries.
"""

import pandas as pd


def verify_cleaned_dataset(file_path="cleaned_dataset.csv"):
    print("=" * 60)
    print("VERIFYING CLEANED DATASET")
    print("=" * 60)

    # 1. Load dataset
    df = pd.read_csv(file_path)
    print(f"File: {file_path}")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")

    # 2. Check for missing values
    missing_count = df.isnull().sum().sum()
    print(f"Total Missing Values: {missing_count}")
    if missing_count == 0:
        print("[SUCCESS] No missing values found!")
    else:
        print("[WARNING] Found missing values:")
        print(df.isnull().sum())

    # 3. Check for duplicates
    dup_count = df.duplicated().sum()
    print(f"Total Duplicate Rows: {dup_count}")

    # 4. Data types
    print("\nData Types:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col}: {dtype}")

    # 5. First 5 rows
    print("\nFirst 5 Rows:")
    print(df.head())

    # 6. Statistical Summary
    print("\nSummary Statistics:")
    print(df.describe().round(2))

    print("\n" + "=" * 60)
    print("ALL CHECKS COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    verify_cleaned_dataset()
