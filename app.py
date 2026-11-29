"""
Fake vs Real News Detector - Streamlit Web Application
-------------------------------------------------------
An end-to-end Machine Learning web application that classifies news articles 
and headlines as Fake or Real using TF-IDF feature extraction, Multinomial 
Naive Bayes, and Logistic Regression models.
"""

import os
import json
import pandas as pd
import streamlit as st
from PIL import Image

# Import our modular prediction and preprocessing functions
from src.prediction import predict_news, compare_both_models, load_artifacts
from src.data_preprocessing import clean_text_regex

# Page configuration
st.set_page_config(
    page_title="TruthLens - Fake vs Real News Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling with Font Awesome Integration & Magnification-Proof Typography
st.markdown("""
<!-- Load Font Awesome 6 -->
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">

<style>
    /* Remove record screen option, hide unnecessary toolbar and status widgets */
    #MainMenu {visibility: hidden !important;}
    header[data-testid="stHeader"] {display: none !important;}
    div[data-testid="stToolbar"] {display: none !important;}
    button[title="Record a screencast"] {display: none !important;}
    footer {visibility: hidden !important;}

    /* Universal responsive text wrapping: Prevents text truncation into dots (...) when zoomed */
    * {
        box-sizing: border-box !important;
    }
    html, body, [class*="st-"] {
        text-overflow: clip !important;
        overflow-wrap: break-word !important;
        word-wrap: break-word !important;
    }
    p, span, div, h1, h2, h3, h4, h5, h6, label, button {
        white-space: normal !important;
        text-overflow: clip !important;
        overflow-wrap: break-word !important;
        word-wrap: break-word !important;
        word-break: normal !important;
    }
    
    /* Layout reflow protection for columns and cards upon zoom/magnification */
    div[data-testid="column"] {
        min-width: 0 !important;
        word-break: normal !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: clamp(1.2rem, 2.2vw, 2.1rem) !important;
        white-space: normal !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        text-overflow: clip !important;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: clamp(0.85rem, 1.1vw, 1.05rem) !important;
        white-space: normal !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        text-overflow: clip !important;
    }
    
    /* Headers */
    .main-header {
        font-size: clamp(1.6rem, 3.2vw, 2.4rem);
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.3rem;
        line-height: 1.25;
        white-space: normal !important;
        word-wrap: break-word !important;
    }
    .sub-header {
        font-size: clamp(0.95rem, 1.3vw, 1.15rem);
        color: #4B5563;
        margin-bottom: 1.5rem;
        line-height: 1.5;
        white-space: normal !important;
        word-wrap: break-word !important;
    }
    
    /* Result Cards */
    .pred-card-fake {
        background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
        border: 2px solid #EF4444;
        border-radius: 12px;
        padding: 20px;
        margin-top: 15px;
        margin-bottom: 15px;
        width: 100% !important;
        max-width: 100% !important;
        white-space: normal !important;
        word-wrap: break-word !important;
        overflow: visible !important;
    }
    .pred-card-real {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border: 2px solid #10B981;
        border-radius: 12px;
        padding: 20px;
        margin-top: 15px;
        margin-bottom: 15px;
        width: 100% !important;
        max-width: 100% !important;
        white-space: normal !important;
        word-wrap: break-word !important;
        overflow: visible !important;
    }
    .badge-fake {
        display: inline-block;
        background-color: #DC2626;
        color: white;
        padding: 8px 18px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: clamp(1rem, 1.4vw, 1.25rem);
        letter-spacing: 0.5px;
        white-space: normal !important;
        word-wrap: break-word !important;
    }
    .badge-real {
        display: inline-block;
        background-color: #059669;
        color: white;
        padding: 8px 18px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: clamp(1rem, 1.4vw, 1.25rem);
        letter-spacing: 0.5px;
        white-space: normal !important;
        word-wrap: break-word !important;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 15px;
    }
    .sidebar-brand i {
        font-size: 2.2rem;
        color: #2563EB;
    }
    .sidebar-brand-title {
        font-size: 1.6rem;
        font-weight: 800;
        color: #1E3A8A;
        line-height: 1.1;
    }
    .sidebar-brand-sub {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
    }
    .academic-box {
        background-color: #F8FAFC;
        border-left: 4px solid #2563EB;
        padding: 12px 14px;
        border-radius: 0 8px 8px 0;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_cached_artifacts():
    """Caches model and metadata loading across app sessions."""
    return load_artifacts()


# Load model artifacts
try:
    artifacts = get_cached_artifacts()
    metadata = artifacts.get('metadata', {})
except Exception as e:
    st.error(f"Error loading trained models: {e}. Please ensure models are trained and saved in `models/`.")
    st.stop()


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <i class="fa-solid fa-newspaper"></i>
        <div>
            <div class="sidebar-brand-title">TruthLens</div>
            <div class="sidebar-brand-sub">Fake vs Real News Classifier</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown('<h4><i class="fa-solid fa-sliders"></i> Model Configuration</h4>', unsafe_allow_html=True)
    model_choice = st.selectbox(
        "Choose Classification Model:",
        options=["Logistic Regression", "Multinomial Naive Bayes", "Compare Both Models"],
        index=0,
        help="Logistic Regression achieved 98.84% accuracy. Multinomial Naive Bayes achieved 95.28% accuracy."
    )
    
    st.markdown("---")
    st.markdown('<h4><i class="fa-solid fa-trophy" style="color: #F59E0B;"></i> Best Model</h4>', unsafe_allow_html=True)
    st.success(f"**{metadata.get('best_model', 'Logistic Regression')}**\n\n- **Accuracy:** 98.84%\n- **F1-Score:** 98.93%\n- **Test Split:** 7,820 samples")
    
    st.markdown("---")
    st.markdown("""
    <div class="academic-box">
        <div style="font-weight: 700; color: #1E293B;"><i class="fa-solid fa-graduation-cap"></i> Academic Project</div>
        <div style="font-size: 0.85rem; color: #475569; margin-top: 4px;">
            Department of Data Science<br>
            NLP & Text Classification System
        </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# Main Tabs Navigation
# ---------------------------------------------------------
tab_predict, tab_dashboard, tab_eda, tab_about = st.tabs([
    "🔍 News Prediction",
    "📊 Model Performance",
    "📈 Exploratory Data Analysis",
    "📖 About Project & Methodology"
])


# =========================================================
# TAB 1: NEWS PREDICTION
# =========================================================
with tab_predict:
    st.markdown('<div class="main-header"><i class="fa-solid fa-magnifying-glass" style="font-size: 2rem; color: #2563EB;"></i> Fake vs Real News Detector</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Classify news headlines and full articles in real-time using '
        'Natural Language Processing (NLP) and Machine Learning.</div>',
        unsafe_allow_html=True
    )
    
    # Preset sample selector for easy demonstration
    sample_options = {
        "Custom Input (Type or Paste Your Own)": {"headline": "", "text": ""},
        "Sample 1: Real News (International Politics)": {
            "headline": "U.S. Senate passes bipartisan budget compromise to avoid shutdown",
            "text": "WASHINGTON (Reuters) - The U.S. Senate passed a temporary federal spending package on Thursday evening, heading off a partial government shutdown after lawmakers from both parties agreed on discretionary spending caps."
        },
        "Sample 2: Fake News (Clickbait Sensationalism)": {
            "headline": "BREAKING: Secret Documents Prove Secret Space Force Found Alien Base!",
            "text": "In an explosive whistleblower reveal that mainstream media refuses to cover, classified Pentagon files leaked online expose secret lunar installations. Anonymous military officials claim global elites have been concealing evidence for decades!"
        },
        "Sample 3: Real News (Economic & Markets)": {
            "headline": "Federal Reserve holds interest rates steady amid slowing inflation",
            "text": "WASHINGTON (Reuters) - The Federal Reserve held its benchmark overnight interest rate steady on Wednesday, acknowledging that consumer price pressures have moderated while economic growth remains resilient."
        },
        "Sample 4: Fake News (Political Conspiracy)": {
            "headline": "BOMBSHELL: Top Politician Caught on Hidden Camera Admitting Election Hoax",
            "text": "A shocking undercover video released today by rogue patriotic bloggers shows high-level election staff laughing about discarding ballots in dumpsters. Social media accounts sharing the video are immediately banned by censorship cartels."
        }
    }
    
    st.markdown('<b><i class="fa-regular fa-lightbulb" style="color: #F59E0B;"></i> Quick Test: Choose a pre-loaded sample or select Custom Input:</b>', unsafe_allow_html=True)
    selected_sample = st.selectbox(
        "Select Sample",
        options=list(sample_options.keys()),
        index=0,
        label_visibility="collapsed"
    )
    
    default_headline = sample_options[selected_sample]["headline"]
    default_text = sample_options[selected_sample]["text"]
    
    col_input1, col_input2 = st.columns([1, 1])
    
    with col_input1:
        input_headline = st.text_input(
            "News Headline / Title:",
            value=default_headline,
            placeholder="e.g. White House announces new economic development initiative"
        )
        
    with col_input2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.caption("ℹ️ You can enter just a headline, just an article, or both for optimal accuracy.")
        
    input_text = st.text_area(
        "News Article Content:",
        value=default_text,
        height=180,
        placeholder="Paste the full news article text here..."
    )
    
    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        predict_button = st.button("Analyze & Predict", type="primary", use_container_width=True)
    with col_clear:
        if st.button("Clear Input", use_container_width=False):
            st.rerun()

    if predict_button:
        combined_raw = f"{input_headline.strip()} {input_text.strip()}".strip()
        
        if not combined_raw:
            st.warning("⚠️ Please provide a headline or article content to make a prediction.")
        else:
            if model_choice == "Compare Both Models":
                st.markdown('<h3><i class="fa-solid fa-scale-balanced" style="color: #2563EB;"></i> Side-by-Side Model Comparison</h3>', unsafe_allow_html=True)
                comp_results = compare_both_models(input_text, input_headline)
                
                col_m1, col_m2 = st.columns(2)
                
                for idx, (m_name, res) in enumerate(comp_results.items()):
                    with (col_m1 if idx == 0 else col_m2):
                        if not res['is_valid']:
                            st.error(res['message'])
                            continue
                            
                        is_real = res['prediction'] == 'Real'
                        card_class = "pred-card-real" if is_real else "pred-card-fake"
                        badge_class = "badge-real" if is_real else "badge-fake"
                        icon_tag = '<i class="fa-solid fa-circle-check"></i>' if is_real else '<i class="fa-solid fa-triangle-exclamation"></i>'
                        badge_label = f"{icon_tag} REAL NEWS" if is_real else f"{icon_tag} FAKE NEWS"
                        
                        st.markdown(f"""
                        <div class="{card_class}">
                            <div style="font-size: 0.95rem; font-weight: 700; color: #4B5563; margin-bottom: 8px;">
                                <i class="fa-solid fa-brain"></i> {m_name}
                            </div>
                            <span class="{badge_class}">{badge_label}</span>
                            <div style="margin-top: 14px; font-size: 1.15rem; font-weight: bold; white-space: normal;">
                                Model Confidence: <span style="color: {'#059669' if is_real else '#DC2626'}">{res['confidence']*100:.2f}%</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.progress(res['probabilities']['Real'], text=f"Real News Probability: {res['probabilities']['Real']*100:.2f}%")
                        st.progress(res['probabilities']['Fake'], text=f"Fake News Probability: {res['probabilities']['Fake']*100:.2f}%")
            else:
                res = predict_news(input_text, input_headline, model_choice=model_choice)
                
                if not res['is_valid']:
                    st.error(f"⚠️ {res['message']}")
                else:
                    is_real = res['prediction'] == 'Real'
                    card_class = "pred-card-real" if is_real else "pred-card-fake"
                    badge_class = "badge-real" if is_real else "badge-fake"
                    icon_tag = '<i class="fa-solid fa-circle-check"></i>' if is_real else '<i class="fa-solid fa-triangle-exclamation"></i>'
                    badge_label = f"{icon_tag} REAL NEWS" if is_real else f"{icon_tag} FAKE NEWS"
                    
                    st.markdown(f"""
                    <div class="{card_class}">
                        <div style="font-size: 0.95rem; font-weight: 700; color: #4B5563; margin-bottom: 8px;">
                            <i class="fa-solid fa-brain"></i> Analyzed using <b>{res['model_used']}</b>
                        </div>
                        <span class="{badge_class}">{badge_label}</span>
                        <div style="margin-top: 14px; font-size: 1.25rem; font-weight: 700; white-space: normal;">
                            Prediction Confidence: <span style="color: {'#059669' if is_real else '#DC2626'}">{res['confidence']*100:.2f}%</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    col_p1, col_p2 = st.columns(2)
                    with col_p1:
                        st.markdown("**Real News Probability:**")
                        st.progress(res['probabilities']['Real'])
                        st.caption(f"{res['probabilities']['Real']*100:.2f}%")
                    with col_p2:
                        st.markdown("**Fake News Probability:**")
                        st.progress(res['probabilities']['Fake'])
                        st.caption(f"{res['probabilities']['Fake']*100:.2f}%")
                        
                    # Preprocessing inspect expander
                    with st.expander("🔬 View Cleaned Regex Tokens & Pipeline Details"):
                        st.markdown("**Original Input Combined:**")
                        st.code(combined_raw[:300] + ("..." if len(combined_raw) > 300 else ""))
                        st.markdown("**After Lowercasing, URL/Tag/Punctuation Removal via Regex:**")
                        st.code(res['cleaned_text'][:300] + ("..." if len(res['cleaned_text']) > 300 else ""))
                        st.caption(f"Cleaned Token Count: {len(res['cleaned_text'].split())} words")

            # Academic Confidence Disclaimer
            st.info(
                "📌 **Data Science Interpretation Note:** The displayed **model confidence** indicates "
                "how strongly the input's statistical TF-IDF word distribution aligns with the linguistic patterns "
                "of articles in the training dataset. It represents algorithmic classification probability, "
                "not an independent verification of real-world factual ground truth."
            )


# =========================================================
# TAB 2: MODEL PERFORMANCE DASHBOARD
# =========================================================
with tab_dashboard:
    st.markdown('<div class="main-header"><i class="fa-solid fa-chart-column" style="font-size: 2rem; color: #2563EB;"></i> Model Performance Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Evaluation metrics calculated on the unseen 20% stratified test dataset '
        '(7,820 articles).</div>',
        unsafe_allow_html=True
    )
    
    # Metric KPI cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🏆 Best Accuracy", "98.84%", delta="Logistic Regression")
    with col2:
        st.metric("🎯 Top F1-Score", "98.93%", delta="Balanced Precision/Recall")
    with col3:
        st.metric("⚡ Naive Bayes Accuracy", "95.28%", delta="-3.56% vs LR", delta_color="normal")
    with col4:
        st.metric("📊 Test Split Size", "7,820", delta="Stratified 80:20 Split")
        
    st.markdown("---")
    
    # Comparison Table
    col_table, col_best = st.columns([3, 2])
    
    with col_table:
        st.markdown('<h4><i class="fa-solid fa-table"></i> Evaluation Metrics Comparison Table</h4>', unsafe_allow_html=True)
        csv_path = os.path.join("outputs", "evaluation_results.csv")
        if os.path.exists(csv_path):
            df_eval = pd.read_csv(csv_path)
            df_display = df_eval.copy()
            for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
                df_display[col] = df_display[col].apply(lambda x: f"{x*100:.2f}%")
            st.dataframe(df_display, use_container_width=True, hide_index=True)
        else:
            st.warning("Evaluation results CSV not found.")
            
    with col_best:
        st.markdown('<h4><i class="fa-solid fa-award" style="color: #F59E0B;"></i> Best Model Justification</h4>', unsafe_allow_html=True)
        st.markdown("""
        **Logistic Regression** was selected as the optimal production model:
        - **Accuracy:** **98.84%** vs 95.28% (MultinomialNB)
        - **Precision (Real):** **98.34%** (Extremely low false positives)
        - **Recall (Real):** **99.53%** (Near-zero false negatives)
        - **F1-Score:** **98.93%**
        
        *Justification:* Logistic Regression optimizes linear hyperplanes in high-dimensional sparse TF-IDF feature space (10,000 unigrams/bigrams), without the strict feature independence assumption made by Naive Bayes.
        """)
        
    st.markdown("---")
    
    # Evaluation Charts
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown('<h4><i class="fa-solid fa-chart-line"></i> Model Metric Comparison Chart (With Grids)</h4>', unsafe_allow_html=True)
        comp_img_path = os.path.join("outputs", "model_comparison.png")
        if os.path.exists(comp_img_path):
            st.image(comp_img_path, caption="Comparison of Accuracy, Precision, Recall, and F1-score with Grid Lines", use_container_width=True)
            
    with col_chart2:
        st.markdown('<h4><i class="fa-solid fa-border-all"></i> Confusion Matrix Heatmaps (With Grids)</h4>', unsafe_allow_html=True)
        cm_img_path = os.path.join("outputs", "confusion_matrix.png")
        if os.path.exists(cm_img_path):
            st.image(cm_img_path, caption="Confusion Matrices evaluated on 7,820 unseen test samples with Grid Borders", use_container_width=True)


# =========================================================
# TAB 3: EXPLORATORY DATA ANALYSIS (EDA)
# =========================================================
with tab_eda:
    st.markdown('<div class="main-header"><i class="fa-solid fa-chart-pie" style="font-size: 2rem; color: #2563EB;"></i> Exploratory Data Analysis (EDA)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Statistical exploration and linguistic pattern analysis '
        'of the combined 39,100 deduplicated news articles.</div>',
        unsafe_allow_html=True
    )
    
    # Overview stats
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.metric("Total Cleaned Articles", "39,100")
    with e2:
        st.metric("Real News Articles", "21,197 (54.2%)")
    with e3:
        st.metric("Fake News Articles", "17,903 (45.8%)")
    with e4:
        st.metric("Duplicates Removed", "5,798")
        
    st.markdown("---")
    
    # Class Distribution
    st.markdown('<h4><i class="fa-solid fa-chart-bar"></i> 1. Class Distribution Analysis</h4>', unsafe_allow_html=True)
    class_img = os.path.join("outputs", "class_distribution.png")
    if os.path.exists(class_img):
        st.image(class_img, use_container_width=True)
    st.caption(
        "Observation: The dataset contains a balanced distribution of 54.2% Real articles and 45.8% Fake articles. "
        "Because neither class is severely imbalanced, standard accuracy and macro F1-score are dependable performance metrics."
    )
    
    st.markdown("---")
    
    # Text Lengths
    st.markdown('<h4><i class="fa-solid fa-text-width"></i> 2. Text Length Distributions (Headlines vs Article Bodies)</h4>', unsafe_allow_html=True)
    c_len1, c_len2 = st.columns(2)
    with c_len1:
        hl_img = os.path.join("outputs", "headline_length_distribution.png")
        if os.path.exists(hl_img):
            st.image(hl_img, use_container_width=True)
            st.caption(
                "Observation: Fake news headlines exhibit significantly longer word counts and wider spread, "
                "characteristic of clickbait and emotionally charged phrasing."
            )
    with c_len2:
        art_img = os.path.join("outputs", "article_length_distribution.png")
        if os.path.exists(art_img):
            st.image(art_img, use_container_width=True)
            st.caption(
                "Observation: Both classes have healthy article lengths spanning 200–800 words, "
                "providing ample semantic context for TF-IDF feature extraction."
            )
            
    st.markdown("---")
    
    # Top Words
    st.markdown('<h4><i class="fa-solid fa-list-ol"></i> 3. Word Frequency and Vocabulary Analysis</h4>', unsafe_allow_html=True)
    c_w1, c_w2 = st.columns(2)
    with c_w1:
        tw_fake = os.path.join("outputs", "top_words_fake.png")
        if os.path.exists(tw_fake):
            st.image(tw_fake, use_container_width=True)
            st.caption("Top informative keywords in Fake News: sensationalized, opinionated, and narrative-focused.")
    with c_w2:
        tw_real = os.path.join("outputs", "top_words_real.png")
        if os.path.exists(tw_real):
            st.image(tw_real, use_container_width=True)
            st.caption("Top informative keywords in Real News: institutional, governance, legislative, and formal.")


# =========================================================
# TAB 4: ABOUT PROJECT & METHODOLOGY
# =========================================================
with tab_about:
    st.markdown('<div class="main-header"><i class="fa-solid fa-book-open" style="font-size: 2rem; color: #2563EB;"></i> About the Project & Technical Methodology</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Comprehensive documentation of the machine learning pipeline, '
        'algorithms, and implementation decisions.</div>',
        unsafe_allow_html=True
    )
    
    st.markdown("""
    ### 1. Problem Statement
    In modern digital media, misleading and fabricated news articles proliferate rapidly across online networks. 
    The objective of this project is to develop an automated Natural Language Processing (NLP) system capable of 
    discriminating between legitimate news reporting and fake articles based on linguistic styling, vocabulary, and semantic signals.

    ---
    ### 2. Dataset Overview
    - **Source:** [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
    - **Original Files:** `Fake.csv` (23,481 articles) and `True.csv` (21,417 articles).
    - **Preprocessing & Deduplication:** 5,793 duplicate records were removed. Empty articles were filtered, yielding a final dataset of **39,100 clean records**.
    - **Features:** Article Title, Body Text, Category Subject, and Publication Date.

    ---
    ### 3. Text Preprocessing with Regular Expressions (`re`)
    To convert unstructured text into standardized machine-learning-ready tokens, a custom Regex pipeline executes:
    1. **Lowercasing:** Normalizes vocabulary across all cases.
    2. **URL Removal:** `https?://\\S+|www\\.\\S+` eliminates web links.
    3. **HTML Tag Stripping:** `<.*?>` and entity escapes (`&amp;`, `&nbsp;`) are purged.
    4. **Email Address Removal:** `[\\w\\.-]+@[\\w\\.-]+\\.\\w+` removes email artifacts.
    5. **Punctuation & Noise Removal:** `[^a-zA-Z\\s]` preserves standard alphabetical tokens while eliminating bracketed news agency stamps and formatting artifacts.
    6. **Whitespace Normalization:** Multiple consecutive spaces, newlines, and tabs are collapsed.

    ---
    ### 4. Feature Extraction: TF-IDF Vectorization
    Raw text cannot be processed directly by numerical classifiers. We employ **Term Frequency-Inverse Document Frequency (TF-IDF)**:
    $$\\text{TF-IDF}(t, d, D) = \\text{TF}(t, d) \\times \\log\\left(\\frac{1 + |D|}{1 + |\\{d \\in D : t \\in d\\}|}\\right) + 1$$
    - **Parameters Configured:**
      - `ngram_range=(1, 2)`: Captures both unigrams (*"senate"*, *"compromise"*) and contextual bigrams (*"white house"*, *"breaking news"*).
      - `max_features=10,000`: Retains the top 10,000 most informative n-grams.
      - `stop_words='english'`: Discards low-information syntax words.
      - `min_df=2`, `max_df=0.95`: Eliminates rare typos and overly generic corpus terms.
      - **Zero Data Leakage:** The vectorizer was fitted strictly on the 80% training split.

    ---
    ### 5. Classification Algorithms
    #### A. Multinomial Naive Bayes (`MultinomialNB`)
    - Probabilistic classifier rooted in Bayes' Theorem with the naive assumption of conditional word independence:
      $$P(c|d) \\propto P(c) \\prod_{i=1}^n P(w_i | c)$$
    - **Laplace Smoothing ($\\alpha = 1.0$):** Prevents zero-probability errors for unseen words.
    - **Performance:** **95.28% Accuracy**, **95.64% F1-score**. Fast, lightweight, and effective for high-dimensional text.

    #### B. Logistic Regression (`LogisticRegression`)
    - Linear classification model that maps linear feature combinations through the logistic sigmoid function:
      $$P(y=1|x) = \\frac{1}{1 + e^{-(\\beta_0 + \\sum \\beta_i x_i)}}$$
    - **Optimization:** Trained using the L-BFGS solver with L2 regularization (`C=1.0`, `max_iter=1000`).
    - **Performance:** **98.84% Accuracy**, **98.93% F1-score**. Superior precision and recall on high-dimensional sparse TF-IDF vectors.

    ---
    ### 6. Technology Stack
    - **Language:** Python 3.12
    - **Core ML & NLP:** Scikit-learn, NumPy, Pandas
    - **Text Cleaning:** Python Regular Expressions (`re`)
    - **Model Persistence:** Joblib
    - **Visualization:** Matplotlib, Seaborn
    - **Icons:** Font Awesome 6
    - **Web Framework:** Streamlit
    """)
