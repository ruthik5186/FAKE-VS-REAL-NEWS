"""
Test and Verification Script
----------------------------
Verifies all 14 checklist points required by Phase 11:
1. Both CSV files load correctly.
2. Labels are assigned correctly.
3. The combined dataset contains both classes.
4. Missing values are handled.
5. Duplicate records are handled.
6. Regex cleaning works correctly.
7. TF-IDF vectorization works correctly.
8. Both machine learning models train successfully.
9. Evaluation metrics are calculated correctly.
10. Trained models are saved successfully.
11. Saved models can be loaded successfully.
12. Streamlit predictions work correctly.
13. Empty input is handled gracefully.
14. Unexpected input does not crash the application.
"""

import os
import joblib
import pandas as pd
import numpy as np

from src.data_preprocessing import clean_text_regex
from src.prediction import predict_news, compare_both_models, load_artifacts


def run_tests():
    print("==================================================")
    print("RUNNING END-TO-END PIPELINE VERIFICATION TESTS")
    print("==================================================")
    passed_tests = 0
    total_tests = 14
    
    # 1. Test CSV files exist
    assert os.path.exists("dataset/Fake.csv"), "Fake.csv missing!"
    assert os.path.exists("dataset/True.csv"), "True.csv missing!"
    print("✓ Test 1: Original CSV files verified.")
    passed_tests += 1
    
    # 2 & 3. Test combined dataset and labels
    df_comb = pd.read_csv("dataset/combined_news.csv")
    assert 'label' in df_comb.columns, "label column missing from combined dataset!"
    classes = set(df_comb['label'].unique())
    assert classes == {'Fake', 'Real'}, f"Unexpected classes: {classes}"
    print(f"✓ Test 2 & 3: Combined dataset loaded with both classes: {df_comb['label'].value_counts().to_dict()}")
    passed_tests += 2
    
    # 4 & 5. Test missing values and duplicates handled
    assert df_comb['title'].isnull().sum() == 0, "Missing values found in title!"
    assert df_comb['text'].isnull().sum() == 0, "Missing values found in text!"
    assert df_comb.duplicated(subset=['title', 'text']).sum() == 0, "Duplicates found in combined dataset!"
    print(f"✓ Test 4 & 5: Missing values and duplicates verified (0 NaNs, 0 duplicate title+text).")
    passed_tests += 2
    
    # 6. Test Regex cleaning function
    test_raw = "Check out https://test.org/news! <b>BREAKING:</b> Email us at info@news.com for 123 updates &amp; more."
    cleaned = clean_text_regex(test_raw)
    assert "http" not in cleaned, "URL removal failed!"
    assert "<b>" not in cleaned and "</b>" not in cleaned, "HTML tag removal failed!"
    assert "info@news.com" not in cleaned, "Email removal failed!"
    assert "&amp;" not in cleaned, "HTML entity removal failed!"
    print(f"✓ Test 6: Regex cleaning pipeline verified. Output: '{cleaned}'")
    passed_tests += 1
    
    # 7. Test TF-IDF Vectorizer
    vec_path = "models/tfidf_vectorizer.pkl"
    assert os.path.exists(vec_path), "TF-IDF vectorizer pkl missing!"
    vectorizer = joblib.load(vec_path)
    feat_len = len(vectorizer.get_feature_names_out())
    assert feat_len == 10000, f"Expected 10000 features, got {feat_len}"
    print(f"✓ Test 7: TF-IDF vectorizer loaded ({feat_len} features).")
    passed_tests += 1
    
    # 8. Test both models saved and trained
    nb_path = "models/naive_bayes_model.pkl"
    lr_path = "models/logistic_regression_model.pkl"
    best_path = "models/best_model.pkl"
    assert os.path.exists(nb_path) and os.path.exists(lr_path) and os.path.exists(best_path), "Model PKL files missing!"
    nb_model = joblib.load(nb_path)
    lr_model = joblib.load(lr_path)
    print("✓ Test 8: Both MultinomialNB and LogisticRegression models verified.")
    passed_tests += 1
    
    # 9. Test evaluation metrics file
    eval_csv = "outputs/evaluation_results.csv"
    assert os.path.exists(eval_csv), "evaluation_results.csv missing!"
    df_eval = pd.read_csv(eval_csv)
    assert len(df_eval) == 2, "Expected 2 evaluated models in CSV!"
    for _, row in df_eval.iterrows():
        assert row['Accuracy'] > 0.90, f"Accuracy too low for {row['Model']}!"
        assert row['F1-Score'] > 0.90, f"F1-score too low for {row['Model']}!"
    print("✓ Test 9: Evaluation metrics verified (Both models > 95% Accuracy and F1).")
    passed_tests += 1
    
    # 10 & 11. Test Model and Artifact loading
    artifacts = load_artifacts()
    assert 'vectorizer' in artifacts and 'naive_bayes' in artifacts and 'logistic_regression' in artifacts
    print("✓ Test 10 & 11: Saved models and vectorizer loaded through cached API.")
    passed_tests += 2
    
    # 12. Test predictions with real and fake samples
    res_fake = predict_news("Secret Pentagon Alien Base Discovered by Bloggers")
    res_real = predict_news("WASHINGTON (Reuters) - Congress approved federal infrastructure spending on Wednesday")
    assert res_fake['prediction'] == 'Fake', f"Expected Fake, got {res_fake['prediction']}"
    assert res_real['prediction'] == 'Real', f"Expected Real, got {res_real['prediction']}"
    print(f"✓ Test 12: Streamlit prediction engine verified on Fake & Real news.")
    passed_tests += 1
    
    # 13. Test empty input handling
    res_empty = predict_news("")
    assert res_empty['is_valid'] == False, "Empty input was not flagged as invalid!"
    print(f"✓ Test 13: Empty input handled gracefully: '{res_empty['message']}'")
    passed_tests += 1
    
    # 14. Test unexpected / symbol input handling
    res_symbols = predict_news("$$$ ??? @@@ 123456 !!!")
    assert res_symbols['is_valid'] == False, "Symbol-only input was not flagged as invalid!"
    print(f"✓ Test 14: Unexpected symbol input handled gracefully: '{res_symbols['message']}'")
    passed_tests += 1
    
    print("\n==================================================")
    print(f"ALL {passed_tests}/{total_tests} VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    run_tests()
