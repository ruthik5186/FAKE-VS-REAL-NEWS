"""
Data Cleaning Script for Student Study Habits & AI Impact Dataset
Author: Antigravity Assistant
Description: Cleans the dataset by removing duplicates, handling missing values,
             stripping extra spaces, validating ranges, and exporting to cleaned_dataset.csv.
"""

import pandas as pd


def clean_data(input_file="student_study_habits_ai_impact.csv", output_file="cleaned_dataset.csv"):
    print("=" * 60)
    print("STEP 1: Loading Dataset...")
    print("=" * 60)
    df = pd.read_csv(input_file)
    print(f"Loaded '{input_file}' successfully!")
    print(f"Initial Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

    # Display initial missing values
    print("Missing Values Before Cleaning:")
    print(df.isnull().sum())
    print("-" * 60)

    print("\nSTEP 2: Cleaning Column Names & Text Fields...")
    print("=" * 60)
    # Remove any unwanted leading/trailing whitespace
    df.columns = df.columns.str.strip()
    df["Student_ID"] = df["Student_ID"].astype(str).str.strip()
    df["AI_Usage_Purpose"] = df["AI_Usage_Purpose"].astype(str).str.strip()
    print("Column names and text fields trimmed successfully.")

    print("\nSTEP 3: Checking & Removing Duplicate Rows...")
    print("=" * 60)
    duplicates_count = df.duplicated().sum()
    print(f"Number of duplicate rows found: {duplicates_count}")
    if duplicates_count > 0:
        df = df.drop_duplicates()
        print(f"Duplicates removed. Remaining rows: {len(df)}")
    else:
        print("No duplicate rows found.")

    print("\nSTEP 4: Handling Missing Values...")
    print("=" * 60)
    # 4a. If AI_Usage_Purpose is 'Not Used', AI_Tools_Usage_Hours should naturally be 0.0
    not_used_mask = (df["AI_Usage_Purpose"] == "Not Used") & (df["AI_Tools_Usage_Hours"].isnull())
    not_used_fixed = not_used_mask.sum()
    df.loc[not_used_mask, "AI_Tools_Usage_Hours"] = 0.0
    print(f"Filled {not_used_fixed} missing AI_Tools_Usage_Hours with 0.0 for students who do 'Not Used' AI.")

    # 4b. Fill remaining AI_Tools_Usage_Hours based on median for each AI purpose group
    df["AI_Tools_Usage_Hours"] = df["AI_Tools_Usage_Hours"].fillna(
        df.groupby("AI_Usage_Purpose")["AI_Tools_Usage_Hours"].transform("median")
    )

    # 4c. Fill other numeric columns with their column median (robust to outliers)
    numeric_columns = [
        "Study_Hours_Per_Day",
        "Attendance_Percentage",
        "Sleep_Hours_Per_Night",
        "Previous_GPA",
    ]

    for col in numeric_columns:
        median_value = round(df[col].median(), 2)
        missing_count = df[col].isnull().sum()
        df[col] = df[col].fillna(median_value)
        print(f"Filled {missing_count} missing values in '{col}' with median: {median_value}")

    print("\nSTEP 5: Formatting & Data Range Verification...")
    print("=" * 60)
    # Round all floating point columns to 2 decimal places for clean formatting
    float_cols = df.select_dtypes(include=["float64"]).columns
    df[float_cols] = df[float_cols].round(2)

    # Range assertions / checks to ensure data integrity
    assert (df["Study_Hours_Per_Day"] >= 0).all(), "Found negative Study Hours!"
    assert (df["Attendance_Percentage"] >= 0).all() and (df["Attendance_Percentage"] <= 100).all(), "Invalid Attendance!"
    assert (df["AI_Tools_Usage_Hours"] >= 0).all(), "Found negative AI Tools Usage!"
    assert (df["Sleep_Hours_Per_Night"] >= 0).all() and (df["Sleep_Hours_Per_Night"] <= 24).all(), "Invalid Sleep Hours!"
    assert (df["Previous_GPA"] >= 0).all() and (df["Previous_GPA"] <= 4.0).all(), "Invalid GPA!"
    assert (df["Final_Exam_Score"] >= 0).all() and (df["Final_Exam_Score"] <= 100).all(), "Invalid Exam Score!"

    print("All range and integrity checks passed successfully!")

    print("\nSTEP 6: Saving Cleaned Dataset...")
    print("=" * 60)
    df.to_csv(output_file, index=False)
    print(f"Cleaned dataset saved to: {output_file}")

    print("\nSTEP 7: Cleaning Summary")
    print("=" * 60)
    print(f"Total Rows: {len(df)}")
    print(f"Total Columns: {len(df.columns)}")
    print(f"Remaining Missing Values: {df.isnull().sum().sum()}")
    print("=" * 60)

    return df


if __name__ == "__main__":
    clean_data()
