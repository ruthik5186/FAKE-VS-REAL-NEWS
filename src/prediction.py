"""
Prediction Inference Module
---------------------------
Provides a clean, robust, and cached API for:
1. Loading trained models (Naive Bayes, Logistic Regression, Best Model) and TF-IDF vectorizer.
2. Cleaning unseen input text using the exact same Regex preprocessing pipeline.
3. Transforming text to TF-IDF vectors.
4. Returning class prediction ('Fake' or 'Real') alongside prediction probabilities and confidence scores.
5. Gracefully handling edge cases (empty strings, whitespace-only, unexpected characters).
"""

import os
import json
import joblib
import numpy as np

# Import regex cleaning function to maintain preprocessing consistency
try:
    from src.data_preprocessing import clean_text_regex
except ImportError:
    from data_preprocessing import clean_text_regex


# Global cache for loaded models and vectorizer
_MODEL_CACHE = {}


def get_project_root() -> str:
    """Returns the absolute root directory of the project."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, ".."))


def load_artifacts(models_dir: str = None) -> dict:
    """
    Loads trained models, TF-IDF vectorizer, and metadata.
    Caches artifacts in memory for fast inference.
    """
    global _MODEL_CACHE
    if _MODEL_CACHE:
        return _MODEL_CACHE
    
    if models_dir is None:
        models_dir = os.path.join(get_project_root(), "models")
        
    vec_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    nb_path = os.path.join(models_dir, "naive_bayes_model.pkl")
    lr_path = os.path.join(models_dir, "logistic_regression_model.pkl")
    best_path = os.path.join(models_dir, "best_model.pkl")
    meta_path = os.path.join(models_dir, "model_metadata.json")
    
    if not os.path.exists(vec_path):
        raise FileNotFoundError(f"TF-IDF Vectorizer not found at: {vec_path}. Please train models first.")
        
    vectorizer = joblib.load(vec_path)
    nb_model = joblib.load(nb_path)
    lr_model = joblib.load(lr_path)
    best_model = joblib.load(best_path)
    
    metadata = {}
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
            
    _MODEL_CACHE = {
        'vectorizer': vectorizer,
        'naive_bayes': nb_model,
        'logistic_regression': lr_model,
        'best_model': best_model,
        'metadata': metadata
    }
    return _MODEL_CACHE


def predict_news(
    text: str,
    headline: str = "",
    model_choice: str = "Logistic Regression"
) -> dict:
    """
    Predicts whether a given news article / headline is Fake or Real.
    
    Parameters:
        text (str): News article body text.
        headline (str): News article headline / title (optional).
        model_choice (str): One of ['Logistic Regression', 'Multinomial Naive Bayes', 'Best Model'].
        
    Returns:
        dict: {
            'prediction': 'Fake' or 'Real',
            'confidence': float (0.0 to 1.0),
            'probabilities': {'Fake': float, 'Real': float},
            'cleaned_text': str,
            'model_used': str,
            'is_valid': bool,
            'message': str
        }
    """
    # Safe combination of headline and body text
    combined_input = f"{headline.strip()} {text.strip()}".strip()
    
    if not combined_input:
        return {
            'prediction': None,
            'confidence': 0.0,
            'probabilities': {'Fake': 0.0, 'Real': 0.0},
            'cleaned_text': '',
            'model_used': model_choice,
            'is_valid': False,
            'message': "Input is empty. Please enter a headline or article text."
        }
        
    # Clean text using the identical regex cleaning function
    cleaned = clean_text_regex(combined_input)
    
    if not cleaned:
        return {
            'prediction': None,
            'confidence': 0.0,
            'probabilities': {'Fake': 0.0, 'Real': 0.0},
            'cleaned_text': '',
            'model_used': model_choice,
            'is_valid': False,
            'message': "Input contains only punctuation, numbers, or symbols. Please provide meaningful text."
        }
        
    # Load cached artifacts
    artifacts = load_artifacts()
    vectorizer = artifacts['vectorizer']
    
    # Map model choice
    if "naive" in model_choice.lower():
        model = artifacts['naive_bayes']
        model_name = "Multinomial Naive Bayes"
    elif "logistic" in model_choice.lower():
        model = artifacts['logistic_regression']
        model_name = "Logistic Regression"
    else:
        model = artifacts['best_model']
        model_name = artifacts['metadata'].get('best_model', "Best Model (Logistic Regression)")
        
    # Transform using fitted TF-IDF vectorizer
    X_tfidf = vectorizer.transform([cleaned])
    
    # Predict
    pred_label = model.predict(X_tfidf)[0]
    
    # Probabilities
    classes = list(model.classes_)  # ['Fake', 'Real']
    probs = model.predict_proba(X_tfidf)[0]
    prob_dict = {cls: float(prob) for cls, prob in zip(classes, probs)}
    confidence = prob_dict[pred_label]
    
    return {
        'prediction': pred_label,
        'confidence': confidence,
        'probabilities': prob_dict,
        'cleaned_text': cleaned,
        'model_used': model_name,
        'is_valid': True,
        'message': "Prediction successful."
    }


def compare_both_models(text: str, headline: str = "") -> dict:
    """Runs predictions through both Naive Bayes and Logistic Regression for direct comparison."""
    res_nb = predict_news(text, headline, model_choice="Multinomial Naive Bayes")
    res_lr = predict_news(text, headline, model_choice="Logistic Regression")
    
    return {
        'Multinomial Naive Bayes': res_nb,
        'Logistic Regression': res_lr
    }


if __name__ == "__main__":
    # Self-test sample articles
    test_fake = (
        "BREAKING: Pope Francis Shocks World, Endorses Donald Trump for President! "
        "VATICAN CITY - In a stunning move that has caught observers off guard, the Pope released an official statement..."
    )
    test_real = (
        "WASHINGTON (Reuters) - The U.S. Senate passed a bipartisan spending bill on Thursday, "
        "averting a partial government shutdown after lawmakers reached a compromise on federal budget allocations."
    )
    
    print("--- Testing Prediction Engine ---")
    print("1. Testing Fake Sample:")
    res1 = predict_news(test_fake)
    print(f"Prediction: {res1['prediction']} | Confidence: {res1['confidence']*100:.2f}% | Model: {res1['model_used']}")
    
    print("\n2. Testing Real Sample:")
    res2 = predict_news(test_real)
    print(f"Prediction: {res2['prediction']} | Confidence: {res2['confidence']*100:.2f}% | Model: {res2['model_used']}")
    
    print("\n3. Testing Model Comparison:")
    comp = compare_both_models(test_fake)
    for m, r in comp.items():
        print(f"{m} -> {r['prediction']} ({r['confidence']*100:.2f}%)")
