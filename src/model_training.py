"""
Model Training and Evaluation Module
------------------------------------
This module handles:
1. Loading the preprocessed cleaned dataset.
2. Stratified Train-Test splitting (80:20 ratio, fixed random seed).
3. TF-IDF feature extraction (fitted strictly on training data).
4. Training Multinomial Naive Bayes and Logistic Regression classifiers.
5. Evaluating both models using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
6. Generating and saving evaluation charts (confusion matrices, performance comparison).
7. Persisting trained models and vectorizer using Joblib into models/.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def load_dataset(cleaned_csv_path: str) -> pd.DataFrame:
    """Loads the preprocessed news dataset."""
    print(f"Loading cleaned dataset from: {cleaned_csv_path}")
    df = pd.read_csv(cleaned_csv_path)
    # Ensure cleaned_text and label are valid strings
    df = df.dropna(subset=['cleaned_text', 'label']).reset_index(drop=True)
    print(f"Dataset shape: {df.shape} (Fake: {(df['label'] == 'Fake').sum()}, Real: {(df['label'] == 'Real').sum()})")
    return df


def split_and_vectorize(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42, max_features: int = 10000):
    """
    Splits the dataset using stratified sampling, then fits TF-IDF vectorizer
    ONLY on the training split to avoid data leakage.
    
    Parameters:
        df (pd.DataFrame): Dataset with 'cleaned_text' and 'label'
        test_size (float): Proportion of dataset to include in test split (default: 0.20)
        random_state (int): Reproducibility seed (default: 42)
        max_features (int): Maximum vocabulary features for TF-IDF (default: 10000)
        
    Returns:
        X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer
    """
    X = df['cleaned_text']
    y = df['label']
    
    print(f"\nPerforming Stratified Train-Test Split (Train: {int((1-test_size)*100)}%, Test: {int(test_size*100)}%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
    print(f"Training samples: {len(X_train):,}, Testing samples: {len(X_test):,}")
    
    print("\nFitting TF-IDF Vectorizer strictly on training data...")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words='english',
        min_df=2,
        max_df=0.95
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"TF-IDF feature matrix shape - Train: {X_train_tfidf.shape}, Test: {X_test_tfidf.shape}")
    
    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer


def train_naive_bayes(X_train, y_train):
    """Trains a Multinomial Naive Bayes classifier."""
    print("\n[1/2] Training Multinomial Naive Bayes Classifier...")
    model = MultinomialNB(alpha=1.0)
    model.fit(X_train, y_train)
    print("Multinomial Naive Bayes training complete.")
    return model


def train_logistic_regression(X_train, y_train, random_state: int = 42):
    """Trains a Logistic Regression classifier."""
    print("\n[2/2] Training Logistic Regression Classifier...")
    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        solver='lbfgs',
        C=1.0
    )
    model.fit(X_train, y_train)
    print("Logistic Regression training complete.")
    return model


def evaluate_model(model, X_test, y_test, model_name: str):
    """
    Calculates key evaluation metrics for a trained classifier.
    
    Returns:
        dict: dictionary containing metric values and predictions
    """
    y_pred = model.predict(X_test)
    
    # Calculate metrics (weighted and macro to provide complete picture)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label='Real', average='binary')
    rec = recall_score(y_test, y_pred, pos_label='Real', average='binary')
    f1 = f1_score(y_test, y_pred, pos_label='Real', average='binary')
    
    f1_macro = f1_score(y_test, y_pred, average='macro')
    prec_macro = precision_score(y_test, y_pred, average='macro')
    rec_macro = recall_score(y_test, y_pred, average='macro')
    
    cm = confusion_matrix(y_test, y_pred, labels=['Fake', 'Real'])
    report = classification_report(y_test, y_pred, target_names=['Fake', 'Real'], digits=4)
    
    print(f"\n==================== {model_name} Evaluation ====================")
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall   : {rec * 100:.2f}%")
    print(f"F1-Score : {f1 * 100:.2f}%")
    print(f"Macro F1 : {f1_macro * 100:.2f}%")
    print("\nClassification Report:\n", report)
    
    return {
        'model_name': model_name,
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1_score': float(f1),
        'f1_macro': float(f1_macro),
        'precision_macro': float(prec_macro),
        'recall_macro': float(rec_macro),
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'y_pred': y_pred
    }


def save_evaluation_charts(results: list, output_dir: str):
    """Generates and saves confusion matrix heatmaps and comparison bar charts with clean gridlines."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # 1. Confusion Matrix Heatmaps (Side-by-side with cell border gridlines)
    fig, axes = plt.subplots(1, len(results), figsize=(12, 5))
    if len(results) == 1:
        axes = [axes]
        
    for ax, res in zip(axes, results):
        cm = np.array(res['confusion_matrix'])
        sns.heatmap(
            cm, annot=True, fmt=',d', cmap='Blues',
            xticklabels=['Fake', 'Real'],
            yticklabels=['Fake', 'Real'],
            cbar=False, ax=ax,
            linewidths=2.5, linecolor='#94a3b8',
            annot_kws={'size': 14, 'weight': 'bold'}
        )
        ax.set_title(f"Confusion Matrix: {res['model_name']}", fontsize=13, fontweight='bold', pad=12)
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight='bold')
        ax.set_ylabel("True Label", fontsize=11, fontweight='bold')
        
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {cm_path}")
    
    # 2. Model Performance Comparison Chart with distinct grid lines
    metrics_data = []
    for res in results:
        metrics_data.append({
            'Model': res['model_name'],
            'Accuracy': res['accuracy'],
            'Precision': res['precision'],
            'Recall': res['recall'],
            'F1-Score': res['f1_score']
        })
    df_metrics = pd.DataFrame(metrics_data)
    
    # Save CSV
    csv_path = os.path.join(output_dir, "evaluation_results.csv")
    df_metrics.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    
    # Melt for Seaborn grouped bar plot
    df_melted = df_metrics.melt(id_vars=['Model'], var_name='Metric', value_name='Score')
    
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=df_melted, x='Metric', y='Score', hue='Model', palette=['#3498db', '#2ecc71'])
    plt.title("Model Performance Comparison (Testing Dataset)", fontsize=14, fontweight='bold', pad=15)
    plt.ylim(0.85, 1.02)
    plt.ylabel("Score (0.0 to 1.0)", fontsize=11, fontweight='bold')
    plt.xlabel("Evaluation Metric", fontsize=11, fontweight='bold')
    plt.legend(title="Algorithm", loc='lower right')
    
    # Enable clear grid lines behind the bars
    ax.set_axisbelow(True)
    ax.grid(True, which='major', linestyle='--', linewidth=0.8, alpha=0.7, color='#94a3b8', axis='y')
    ax.grid(True, which='major', linestyle=':', linewidth=0.6, alpha=0.4, color='#cbd5e1', axis='x')
    
    # Add numerical labels on top of bars
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(f"{height:.4f}", 
                        (p.get_x() + p.get_width() / 2., height + 0.005),
                        ha='center', va='bottom', fontsize=9, fontweight='bold', rotation=0)
            
    plt.tight_layout()
    comp_path = os.path.join(output_dir, "model_comparison.png")
    plt.savefig(comp_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {comp_path}")
    
    return df_metrics


def save_artifacts(models_dict: dict, vectorizer, best_model_name: str, metadata: dict, models_dir: str):
    """Saves all models, the vectorizer, and metadata using Joblib."""
    os.makedirs(models_dir, exist_ok=True)
    
    # Save TF-IDF Vectorizer
    vec_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    joblib.dump(vectorizer, vec_path)
    print(f"Saved fitted TF-IDF Vectorizer -> {vec_path}")
    
    # Save individual models
    nb_path = os.path.join(models_dir, "naive_bayes_model.pkl")
    joblib.dump(models_dict['Multinomial Naive Bayes'], nb_path)
    print(f"Saved Naive Bayes Model -> {nb_path}")
    
    lr_path = os.path.join(models_dir, "logistic_regression_model.pkl")
    joblib.dump(models_dict['Logistic Regression'], lr_path)
    print(f"Saved Logistic Regression Model -> {lr_path}")
    
    # Save Best Model
    best_path = os.path.join(models_dir, "best_model.pkl")
    joblib.dump(models_dict[best_model_name], best_path)
    print(f"Saved Best Model ({best_model_name}) -> {best_path}")
    
    # Save Model Metadata
    meta_path = os.path.join(models_dir, "model_metadata.json")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved Model Metadata -> {meta_path}")


def run_pipeline():
    """Executes the end-to-end training and evaluation pipeline."""
    cleaned_csv = os.path.join("dataset", "cleaned_news.csv")
    models_dir = "models"
    outputs_dir = "outputs"
    
    # 1. Load dataset
    df = load_dataset(cleaned_csv)
    
    # 2. Train-test split and TF-IDF feature extraction
    X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer = split_and_vectorize(
        df, test_size=0.20, random_state=42, max_features=10000
    )
    
    # 3. Model Training
    nb_model = train_naive_bayes(X_train_tfidf, y_train)
    lr_model = train_logistic_regression(X_train_tfidf, y_train, random_state=42)
    
    # 4. Evaluation
    nb_eval = evaluate_model(nb_model, X_test_tfidf, y_test, "Multinomial Naive Bayes")
    lr_eval = evaluate_model(lr_model, X_test_tfidf, y_test, "Logistic Regression")
    
    results = [nb_eval, lr_eval]
    
    # 5. Charts and Metrics Comparison
    df_metrics = save_evaluation_charts(results, outputs_dir)
    
    # 6. Select Best Model based on F1-score and Accuracy
    if lr_eval['f1_score'] >= nb_eval['f1_score']:
        best_model_name = "Logistic Regression"
        justification = (
            f"Logistic Regression achieved superior overall performance with Accuracy of "
            f"{lr_eval['accuracy']*100:.2f}% and F1-score of {lr_eval['f1_score']*100:.2f}%, "
            f"compared to Naive Bayes ({nb_eval['accuracy']*100:.2f}% Accuracy, {nb_eval['f1_score']*100:.2f}% F1-score). "
            f"Logistic Regression provides optimal trade-off between precision and recall on high-dimensional TF-IDF vectors."
        )
    else:
        best_model_name = "Multinomial Naive Bayes"
        justification = (
            f"Multinomial Naive Bayes achieved the highest F1-Score of {nb_eval['f1_score']*100:.2f}% "
            f"with an Accuracy of {nb_eval['accuracy']*100:.2f}%."
        )
        
    print(f"\n==================== BEST MODEL SELECTION ====================")
    print(f"Selected: {best_model_name}")
    print(f"Justification: {justification}")
    
    # 7. Metadata
    metadata = {
        'best_model': best_model_name,
        'justification': justification,
        'random_state': 42,
        'test_size': 0.20,
        'train_samples': int(X_train_tfidf.shape[0]),
        'test_samples': int(X_test_tfidf.shape[0]),
        'tfidf_max_features': 10000,
        'tfidf_ngram_range': [1, 2],
        'models': {
            'Multinomial Naive Bayes': {
                'accuracy': nb_eval['accuracy'],
                'precision': nb_eval['precision'],
                'recall': nb_eval['recall'],
                'f1_score': nb_eval['f1_score'],
                'confusion_matrix': nb_eval['confusion_matrix']
            },
            'Logistic Regression': {
                'accuracy': lr_eval['accuracy'],
                'precision': lr_eval['precision'],
                'recall': lr_eval['recall'],
                'f1_score': lr_eval['f1_score'],
                'confusion_matrix': lr_eval['confusion_matrix']
            }
        }
    }
    
    # 8. Save Artifacts
    models_dict = {
        'Multinomial Naive Bayes': nb_model,
        'Logistic Regression': lr_model
    }
    save_artifacts(models_dict, vectorizer, best_model_name, metadata, models_dir)
    print("\nTraining and evaluation pipeline completed successfully!")


if __name__ == "__main__":
    run_pipeline()
