"""
Generate Official Project Documentation (DOCX)
-----------------------------------------------
This script generates a formal academic project report in Microsoft Word (.docx) format
conforming to the Official Project Documentation Guidelines:
1. Title Page
2. Abstract (150-200 words)
3. Problem Statement & Business/Domain Context
4. Objectives & Research Questions
5. Dataset Description & Data Dictionary
6. Tech Stack & Libraries
7. Methodology & Data Science Pipeline
8. Results, Visualizations & Comparative Analysis (including embedded charts and tables)
9. Conclusion, Limitations & Future Scope
10. References

Formatting:
- Font: Times New Roman
- Body: 12 pt, 1.5 line spacing, Justified alignment
- Headings: 14-16 pt Bold, Black (No blue boxes or colored banner backgrounds)
- Visuals: Properly numbered, centered, and captioned
"""

import os
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn


def set_cell_background(cell, hex_color):
    """Sets background shading color for a table cell."""
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Sets internal padding for a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def add_academic_heading(doc, text, level=1):
    """Adds a clean, classic academic heading without colored background boxes."""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = True
    
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.bold = True
    run.font.color.rgb = RGBColor(0, 0, 0)  # Strict black, no blue boxes
    
    if level == 1:
        run.font.size = Pt(16)
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(6)
    elif level == 2:
        run.font.size = Pt(14)
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
    else:
        run.font.size = Pt(12)
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(2)
        
    return p


def add_body_paragraph(doc, text, bold_prefix=None, space_after=6):
    """Adds a standard body paragraph with 12pt Times New Roman, 1.5 line spacing, justified."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = 'Times New Roman'
        r_pre.font.size = Pt(12)
        r_pre.bold = True
        r_pre.font.color.rgb = RGBColor(0, 0, 0)
        
    r_body = p.add_run(text)
    r_body.font.name = 'Times New Roman'
    r_body.font.size = Pt(12)
    r_body.font.color.rgb = RGBColor(0, 0, 0)
    
    return p


def add_bullet_item(doc, bold_prefix, text):
    """Adds an academic bullet item with justified alignment and 1.5 line spacing."""
    p = doc.add_paragraph(style='List Bullet')
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = 'Times New Roman'
        r_pre.font.size = Pt(12)
        r_pre.bold = True
        r_pre.font.color.rgb = RGBColor(0, 0, 0)
        
    r_body = p.add_run(text)
    r_body.font.name = 'Times New Roman'
    r_body.font.size = Pt(12)
    r_body.font.color.rgb = RGBColor(0, 0, 0)
    return p


def add_caption(doc, caption_text):
    """Adds a centered, formal caption for tables and figures."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.line_spacing = 1.15
    
    run = p.add_run(caption_text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(10.5)
    run.bold = True
    run.font.color.rgb = RGBColor(50, 50, 50)
    return p


def build_documentation_docx(output_path="Project_Documentation_Fake_vs_Real_News.docx"):
    print("Building formal Project Documentation (.docx)...")
    doc = Document()
    
    # Configure standard 1-inch margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        
    # =========================================================================
    # 1. TITLE PAGE
    # =========================================================================
    p_title_space = doc.add_paragraph()
    p_title_space.paragraph_format.space_before = Pt(72)
    
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.line_spacing = 1.2
    p_title.paragraph_format.space_after = Pt(18)
    r_title = p_title.add_run("FAKE VS REAL NEWS TEXT CLASSIFIER APP")
    r_title.font.name = 'Times New Roman'
    r_title.font.size = Pt(24)
    r_title.bold = True
    r_title.font.color.rgb = RGBColor(0, 0, 0)
    
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(48)
    r_sub = p_sub.add_run("A Natural Language Processing & Machine Learning Classification System\nUtilizing TF-IDF Feature Extraction, Multinomial Naive Bayes, and Logistic Regression")
    r_sub.font.name = 'Times New Roman'
    r_sub.font.size = Pt(13)
    r_sub.font.color.rgb = RGBColor(60, 60, 60)
    
    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.line_spacing = 1.5
    p_meta.paragraph_format.space_before = Pt(48)
    
    metadata_lines = [
        ("Student Name: ", "Gugulothu Ruthik Naik"),
        ("Roll Number: ", "22BD1A6618"),
        ("Department / Program: ", "Department of Data Science (B.Tech)"),
        ("Academic Subject: ", "Introduction to Data Science / Natural Language Processing"),
        ("Project Mentor: ", "Faculty Supervisor, Department of Data Science"),
        ("Institution: ", "School of Computer Science and Engineering"),
        ("Date of Submission: ", "November 2026")
    ]
    
    for label, val in metadata_lines:
        r_lbl = p_meta.add_run(label)
        r_lbl.font.name = 'Times New Roman'
        r_lbl.font.size = Pt(12)
        r_lbl.bold = True
        
        r_val = p_meta.add_run(val + "\n")
        r_val.font.name = 'Times New Roman'
        r_val.font.size = Pt(12)
        r_val.bold = False
        
    doc.add_page_break()
    
    # =========================================================================
    # 2. ABSTRACT (150 - 200 words strictly verified)
    # =========================================================================
    add_academic_heading(doc, "2. Abstract", level=1)
    
    abstract_text = (
        "This project presents an automated machine learning system that classifies digital news articles and "
        "headlines as authentic or fabricated. The study utilizes the Kaggle Fake and Real News dataset, "
        "comprising 44,898 initial records. A rigorous data preparation pipeline removed 5,793 duplicate entries "
        "and applied regular expressions to strip uniform resource locators, hyper-text markup tags, email "
        "addresses, and punctuation noise, resulting in 39,100 clean records. Cleaned titles and article bodies were "
        "vectorized through term frequency-inverse document frequency extraction, capturing 10,000 unigram and bigram "
        "features. Using a stratified 80:20 partition with 7,820 holdout testing samples, two classification models "
        "were trained: Multinomial Naive Bayes and Logistic Regression. Multinomial Naive Bayes recorded an accuracy of "
        "95.28% and an F1-score of 95.64%. Logistic Regression achieved superior performance, recording 98.84% accuracy, "
        "98.34% precision, 99.53% recall, and an F1-score of 98.93%. The trained vectorizer and optimal model were serialized "
        "using Joblib and deployed within an interactive, responsive Streamlit web application. The platform provides real-time "
        "inference, class probability scores, side-by-side model evaluation, and an exploratory analytics dashboard."
    )
    # Verification of word count:
    words = abstract_text.split()
    print(f"Abstract Word Count: {len(words)} words (Requirement: 150-200 words)")
    add_body_paragraph(doc, abstract_text)
    
    # =========================================================================
    # 3. PROBLEM STATEMENT & BUSINESS / DOMAIN CONTEXT
    # =========================================================================
    add_academic_heading(doc, "3. Problem Statement & Business / Domain Context", level=1)
    
    add_body_paragraph(
        doc,
        "The proliferation of fabricated news across digital channels undermines public trust, influences electoral processes, "
        "and distorts economic markets. Modern digital media consumers encounter thousands of unverified headlines and articles "
        "daily across social platforms, aggregators, and messaging applications. Manual human fact-checking organizations cannot "
        "evaluate this volume of textual data in real time, creating an urgent operational need for automated natural language "
        "processing filters."
    )
    add_body_paragraph(
        doc,
        "The problem addressed in this project is the automated binary classification of news text into either authentic (Real) "
        "or fabricated (Fake) categories. The primary target audience includes digital media consumers, academic evaluators, "
        "content moderators, and news aggregation platforms seeking automated screening tools. The real-world impact of addressing "
        "this issue lies in minimizing the spread of intentional disinformation, enhancing reader media literacy, and establishing "
        "transparent classification pipelines that expose the linguistic and stylistic markers separating sensationalist clickbait "
        "from verified journalistic reporting."
    )
    
    # =========================================================================
    # 4. OBJECTIVES & RESEARCH QUESTIONS
    # =========================================================================
    add_academic_heading(doc, "4. Objectives & Research Questions", level=1)
    
    add_body_paragraph(doc, "The primary objectives of this study are as follows:")
    add_bullet_item(doc, "Objective 1: ", "Design and implement a deterministic regular expression text-cleaning pipeline to standardize unstructured news headlines and article bodies.")
    add_bullet_item(doc, "Objective 2: ", "Construct a high-dimensional TF-IDF vectorization matrix that captures both unigrams and contextual bigrams while avoiding data leakage.")
    add_bullet_item(doc, "Objective 3: ", "Train, validate, and compare probabilistic (Multinomial Naive Bayes) and linear discriminative (Logistic Regression) classifiers on identical data splits.")
    add_bullet_item(doc, "Objective 4: ", "Identify the optimal model using formal classification metrics: Accuracy, Precision, Recall, F1-Score, and Confusion Matrix analysis.")
    add_bullet_item(doc, "Objective 5: ", "Deploy the selected model within a production-ready, interactive Streamlit web application providing real-time inference and model transparency.")
    
    add_academic_heading(doc, "Research Questions & Hypotheses", level=2)
    add_bullet_item(doc, "RQ 1: ", "Does concatenating news headlines with full article bodies yield higher classification performance than evaluating headlines alone?")
    add_bullet_item(doc, "RQ 2: ", "How does the conditional feature independence assumption of Naive Bayes compare against Logistic Regression when handling sparse 10,000-dimensional TF-IDF matrices?")
    add_bullet_item(doc, "RQ 3: ", "What distinctive lexical and length characteristics distinguish fake news headlines from legitimate news headlines?")
    
    # =========================================================================
    # 5. DATASET DESCRIPTION & DATA DICTIONARY
    # =========================================================================
    add_academic_heading(doc, "5. Dataset Description & Data Dictionary", level=1)
    
    add_body_paragraph(
        doc,
        "The project utilizes the public Kaggle Fake and Real News dataset provided by Clément Bisaillon. The source data consists "
        "of two independent CSV files: Fake.csv, containing 23,481 records of fabricated articles collected from unreliable websites "
        "and flagged by fact-checking platforms; and True.csv, containing 21,417 records of verified real news articles primarily "
        "sourced from Reuters news wire releases published between 2015 and 2018."
    )
    
    # Table 1: Raw Data Distribution
    t1 = doc.add_table(rows=1, cols=4)
    t1.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t1.rows[0].cells
    hdr_titles = ["File Name", "Raw Record Count", "Assigned Class Label", "File Size"]
    for i, title in enumerate(hdr_titles):
        hdr[i].text = title
        set_cell_background(hdr[i], "E2E8F0")
        set_cell_margins(hdr[i], top=120, bottom=120, left=150, right=150)
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = 'Times New Roman'
            r.font.size = Pt(11)
            r.bold = True
            r.font.color.rgb = RGBColor(0, 0, 0)
            
    raw_data_rows = [
        ["Fake.csv", "23,481", "Fake", "62.8 MB"],
        ["True.csv", "21,417", "Real", "53.6 MB"],
        ["Total / Combined", "44,898", "Both Classes", "116.4 MB"]
    ]
    for row_data in raw_data_rows:
        row = t1.add_row()
        for idx, val in enumerate(row_data):
            cell = row.cells[idx]
            cell.text = val
            set_cell_margins(cell, top=100, bottom=100, left=150, right=150)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10.5)
                r.font.color.rgb = RGBColor(0, 0, 0)
                
    add_caption(doc, "Table 1: Raw Dataset File Distribution and Assigned Labels")
    
    add_academic_heading(doc, "Data Dictionary", level=2)
    add_body_paragraph(
        doc,
        "The schema of the combined and cleaned news dataset is documented in Table 2 below. Following cleaning, the dataset "
        "comprises 39,100 rows and 6 features."
    )
    
    # Table 2: Data Dictionary
    t2 = doc.add_table(rows=1, cols=5)
    t2.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr2 = t2.rows[0].cells
    hdr2_titles = ["Column Name", "Data Type", "Role", "Description", "Example"]
    for i, title in enumerate(hdr2_titles):
        hdr2[i].text = title
        set_cell_background(hdr2[i], "E2E8F0")
        set_cell_margins(hdr2[i], top=120, bottom=120, left=150, right=150)
        p = hdr2[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = 'Times New Roman'
            r.font.size = Pt(11)
            r.bold = True
            r.font.color.rgb = RGBColor(0, 0, 0)
            
    dict_rows = [
        ["title", "String", "Input Feature", "Original headline text", "U.S. budget fight looms"],
        ["text", "String", "Input Feature", "Full body paragraph content", "WASHINGTON (Reuters) - ..."],
        ["subject", "Categorical", "Metadata", "Domain thematic category", "politicsNews, worldnews"],
        ["date", "String", "Metadata", "Article publication dateline", "December 31, 2017"],
        ["label", "Categorical", "Target Variable", "Ground-truth classification", "Fake, Real"],
        ["cleaned_text", "String", "Processed Feature", "Regex-normalized composite input", "budget fight looms republicans ..."]
    ]
    for row_data in dict_rows:
        row = t2.add_row()
        for idx, val in enumerate(row_data):
            cell = row.cells[idx]
            cell.text = val
            set_cell_margins(cell, top=100, bottom=100, left=150, right=150)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx in [1, 2] else WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10.5)
                r.font.color.rgb = RGBColor(0, 0, 0)
                
    add_caption(doc, "Table 2: Data Dictionary for the Processed News Dataset")
    
    add_academic_heading(doc, "Data Quality Issues Identified and Addressed", level=2)
    add_bullet_item(doc, "Duplicate Content: ", "5,793 duplicate records were detected across titles and article bodies. These were eliminated using drop_duplicates(subset=['title', 'text']) to prevent data inflation.")
    add_bullet_item(doc, "Empty Text Records: ", "5 articles contained empty string content after symbol removal and were pruned, ensuring that zero null records entered vectorization.")
    add_bullet_item(doc, "Publisher Datelines: ", "Real news articles from Reuters routinely featured structured prefixes such as 'WASHINGTON (Reuters) -'. The regex pipeline stripped brackets and symbols to prevent the model from memorizing simple attribution tags.")
    
    # =========================================================================
    # 6. TECH STACK & LIBRARIES
    # =========================================================================
    add_academic_heading(doc, "6. Tech Stack & Libraries", level=1)
    
    add_body_paragraph(
        doc,
        "The technical architecture of this project relies exclusively on open-source Python libraries and frameworks, "
        "ensuring reproducibility, modular design, and transparent algorithm execution."
    )
    
    # Table 3: Tech Stack
    t3 = doc.add_table(rows=1, cols=4)
    t3.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr3 = t3.rows[0].cells
    hdr3_titles = ["Component", "Technology / Library", "Version", "Functional Responsibility"]
    for i, title in enumerate(hdr3_titles):
        hdr3[i].text = title
        set_cell_background(hdr3[i], "E2E8F0")
        set_cell_margins(hdr3[i], top=120, bottom=120, left=150, right=150)
        p = hdr3[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = 'Times New Roman'
            r.font.size = Pt(11)
            r.bold = True
            r.font.color.rgb = RGBColor(0, 0, 0)
            
    stack_rows = [
        ["Programming Language", "Python", "3.12.10", "Core execution environment and modular scripts"],
        ["Data Manipulation", "Pandas & NumPy", "3.0.5 / 2.5.2", "Data ingestion, deduplication, array operations"],
        ["Text Preprocessing", "re (Regular Expressions)", "Standard", "Regex tokenization, URL/HTML/symbol stripping"],
        ["Feature Engineering", "Scikit-learn (TfidfVectorizer)", "1.9.1", "N-gram extraction, TF-IDF feature computation"],
        ["Machine Learning", "Scikit-learn", "1.9.1", "MultinomialNB and LogisticRegression implementations"],
        ["Model Persistence", "Joblib", "1.6.0", "Binary serialization of fitted models and vectorizers"],
        ["Data Visualization", "Matplotlib & Seaborn", "3.11.1 / 0.13.2", "Statistical distributions, heatmaps, and charts"],
        ["Application Frontend", "Streamlit", "1.67.0", "Responsive web UI, probability meters, tabs"],
        ["Iconography", "Font Awesome", "6.5.1", "Interface iconography via CDN stylesheet"]
    ]
    for row_data in stack_rows:
        row = t3.add_row()
        for idx, val in enumerate(row_data):
            cell = row.cells[idx]
            cell.text = val
            set_cell_margins(cell, top=100, bottom=100, left=150, right=150)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx == 2 else WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0, 0, 0)
                
    add_caption(doc, "Table 3: Technical Stack and Library Dependencies")
    
    # =========================================================================
    # 7. METHODOLOGY & DATA SCIENCE PIPELINE
    # =========================================================================
    add_academic_heading(doc, "7. Methodology & Data Science Pipeline", level=1)
    
    add_body_paragraph(
        doc,
        "The project follows a modular, five-stage data science architecture: data ingestion and deduplication, regex-based text "
        "normalization, stratified feature vectorization, classification modeling, and deployment inference."
    )
    
    add_academic_heading(doc, "Stage 1: Ingestion, Labeling, and Shuffling", level=2)
    add_body_paragraph(
        doc,
        "Raw records from Fake.csv and True.csv were assigned categorical target labels ('Fake' and 'Real' respectively). "
        "The two datasets were concatenated into a unified DataFrame of 44,898 records. Duplicate checking on the composite "
        "key of headline and body text removed 5,793 records. The consolidated data was shuffled with a seed of 42 to ensure "
        "homogeneous class distribution and stored as dataset/combined_news.csv."
    )
    
    add_academic_heading(doc, "Stage 2: Regular Expression Text Cleaning Pipeline", level=2)
    add_body_paragraph(
        doc,
        "Raw textual data contains formatting artifacts that degrade vectorizer vocabulary efficiency. A dedicated function "
        "(clean_text_regex) executes the following deterministic cleaning steps:"
    )
    add_bullet_item(doc, "1. Case Normalization: ", "All characters are converted to lowercase to unify token representation (e.g., 'Election' and 'election' map to the same feature index).")
    add_bullet_item(doc, "2. URL Removal: ", "Web links matching 'https?://\\S+|www\\.\\S+|ftp://\\S+' are stripped.")
    add_bullet_item(doc, "3. HTML & Entity Stripping: ", "Markup tags matching '<.*?>' and escaped HTML entities ('&\\w+;') are removed.")
    add_bullet_item(doc, "4. Email Redaction: ", "Email patterns matching '[\\w\\.-]+@[\\w\\.-]+\\.\\w+' are deleted.")
    add_bullet_item(doc, "5. Character Filtering: ", "Non-alphabetical characters matching '[^a-zA-Z\\s]' are converted to spaces, eliminating punctuation, numerical noise, and bracketed news tags.")
    add_bullet_item(doc, "6. Whitespace Collapse: ", "Multiple consecutive whitespace tokens are collapsed into a single space, followed by trimming.")
    add_body_paragraph(
        doc,
        "The title and article body are concatenated as f'{title} {text}', ensuring both headline framing and body content inform "
        "classification. The resulting dataset contains 39,100 records and is saved as dataset/cleaned_news.csv."
    )
    
    add_academic_heading(doc, "Stage 3: Stratified Splitting and TF-IDF Feature Extraction", level=2)
    add_body_paragraph(
        doc,
        "To prevent data leakage, train-test splitting was performed prior to fitting the feature vectorizer. An 80:20 stratified split "
        "(random_state=42) produced 31,280 training samples and 7,820 holdout testing samples. Class balance was preserved across both partitions "
        "(54.2% Real, 45.8% Fake)."
    )
    add_body_paragraph(
        doc,
        "Feature extraction was implemented using Scikit-learn's TfidfVectorizer. The mathematical formulation balances term frequency "
        "with inverse document frequency:"
    )
    add_body_paragraph(
        doc,
        "TF-IDF(t, d, D) = TF(t, d) * [log((1 + |D|) / (1 + |{d in D : t in d}|)) + 1]",
        bold_prefix="Mathematical Formula: "
    )
    add_body_paragraph(
        doc,
        "The vectorizer parameters were configured as follows: ngram_range=(1, 2) to capture single tokens ('senate') and contextual phrases "
        "('white house', 'breaking news'); max_features=10,000 to retain the most informative features; stop_words='english' to prune low-information "
        "grammar words; and min_df=2 with max_df=0.95 to exclude rare typos and corpus-wide terms. The vectorizer was fitted strictly on the "
        "training set and subsequently transformed both partitions."
    )
    
    add_academic_heading(doc, "Stage 4: Model Training and Selection Rationale", level=2)
    add_body_paragraph(
        doc,
        "Two distinct algorithmic paradigms were evaluated on the extracted features:"
    )
    add_bullet_item(doc, "1. Multinomial Naive Bayes (Generative Probabilistic): ", "Models document class probabilities by assuming conditional feature independence given the class. Laplace smoothing (alpha=1.0) was applied to eliminate zero probabilities for unobserved vocabulary terms.")
    add_bullet_item(doc, "2. Logistic Regression (Discriminative Linear): ", "Estimates class posterior probabilities via the logistic sigmoid function: P(y=1|x) = 1 / (1 + exp(-(w^T x + b))). The model was trained using the L-BFGS solver with L2 regularization (C=1.0, max_iter=1000).")
    
    # =========================================================================
    # 8. RESULTS, VISUALIZATIONS & COMPARATIVE ANALYSIS
    # =========================================================================
    add_academic_heading(doc, "8. Results, Visualizations & Comparative Analysis", level=1)
    
    add_body_paragraph(
        doc,
        "Both models were evaluated on the identical 7,820 holdout test samples. The evaluation metrics were calculated directly "
        "from model predictions without data fabrication."
    )
    
    # Table 4: Evaluation Results Table
    t4 = doc.add_table(rows=1, cols=6)
    t4.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr4 = t4.rows[0].cells
    hdr4_titles = ["Model", "Accuracy", "Precision (Real)", "Recall (Real)", "F1-Score (Real)", "Macro F1-Score"]
    for i, title in enumerate(hdr4_titles):
        hdr4[i].text = title
        set_cell_background(hdr4[i], "E2E8F0")
        set_cell_margins(hdr4[i], top=120, bottom=120, left=150, right=150)
        p = hdr4[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = 'Times New Roman'
            r.font.size = Pt(10.5)
            r.bold = True
            r.font.color.rgb = RGBColor(0, 0, 0)
            
    eval_rows = [
        ["Multinomial Naive Bayes", "95.28%", "95.83%", "95.45%", "95.64%", "95.25%"],
        ["Logistic Regression (Best)", "98.84%", "98.34%", "99.53%", "98.93%", "98.83%"]
    ]
    for row_data in eval_rows:
        row = t4.add_row()
        for idx, val in enumerate(row_data):
            cell = row.cells[idx]
            cell.text = val
            set_cell_margins(cell, top=100, bottom=100, left=150, right=150)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10)
                if "Best" in row_data[0]:
                    r.bold = True
                r.font.color.rgb = RGBColor(0, 0, 0)
                
    add_caption(doc, "Table 4: Comparative Performance Metrics on Holdout Test Partition (7,820 Samples)")
    
    add_academic_heading(doc, "Error Analysis & Confusion Matrix Breakdown", level=2)
    add_body_paragraph(
        doc,
        "The test partition contains 3,581 ground-truth Fake news articles and 4,239 ground-truth Real news articles. "
        "A granular confusion matrix inspection reveals:"
    )
    add_bullet_item(doc, "Multinomial Naive Bayes: ", "Produced 3,405 True Negatives, 4,046 True Positives, 176 False Positives (Fake classified as Real), and 193 False Negatives (Real classified as Fake).")
    add_bullet_item(doc, "Logistic Regression: ", "Produced 3,510 True Negatives, 4,219 True Positives, 71 False Positives, and only 20 False Negatives out of 4,239 real articles.")
    add_body_paragraph(
        doc,
        "Logistic Regression reduced false negatives by 89.6% compared to Naive Bayes, demonstrating near-perfect recall (99.53%) "
        "on verified reporting. Furthermore, false positives were reduced from 176 to 71."
    )
    
    # Embed Confusion Matrix and Model Comparison
    cm_path = os.path.join("outputs", "confusion_matrix.png")
    if os.path.exists(cm_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        doc.add_picture(cm_path, width=Inches(5.8))
        add_caption(doc, "Figure 1: Confusion Matrix Heatmaps for Naive Bayes and Logistic Regression with Cell Grid Borders")
        
    comp_path = os.path.join("outputs", "model_comparison.png")
    if os.path.exists(comp_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        doc.add_picture(comp_path, width=Inches(5.5))
        add_caption(doc, "Figure 2: Model Performance Metrics Comparison with Horizontal and Vertical Gridlines")
        
    add_academic_heading(doc, "Exploratory Visualizations", level=2)
    add_body_paragraph(
        doc,
        "Statistical exploration of the news dataset revealed distinct structural differences between the two classes."
    )
    
    class_img = os.path.join("outputs", "class_distribution.png")
    if os.path.exists(class_img):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        doc.add_picture(class_img, width=Inches(5.5))
        add_caption(doc, "Figure 3: Class Count and Percentage Breakdown Across the Deduplicated Dataset")
        
    hl_img = os.path.join("outputs", "headline_length_distribution.png")
    if os.path.exists(hl_img):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        doc.add_picture(hl_img, width=Inches(5.5))
        add_caption(doc, "Figure 4: Headline Word Count Distribution (Fake vs. Real News)")
        
    add_body_paragraph(
        doc,
        "As illustrated in Figure 4, fake news headlines exhibit a wider, right-skewed length distribution, averaging 14 to 22 words "
        "and frequently using capitalized sensationalism. Conversely, real news headlines adhere to strict journalistic conciseness, "
        "averaging 9 to 12 words."
    )
    
    # =========================================================================
    # 9. CONCLUSION, LIMITATIONS & FUTURE SCOPE
    # =========================================================================
    add_academic_heading(doc, "9. Conclusion, Limitations & Future Scope", level=1)
    
    add_academic_heading(doc, "Actionable Takeaways", level=2)
    add_bullet_item(doc, "1. Linear Classifiers on TF-IDF: ", "Logistic Regression achieved 98.84% accuracy, confirming that linear discriminative boundaries perform exceptionally well in high-dimensional sparse text representations.")
    add_bullet_item(doc, "2. Importance of Deduplication: ", "Removing 5,793 duplicate records prior to splitting was critical to ensure honest performance estimation without artificial memorization.")
    add_bullet_item(doc, "3. Combined Headline and Body: ", "Providing composite text input enables the model to leverage both sensationalist headline phrasing and body lexical patterns.")
    
    add_academic_heading(doc, "Project Limitations", level=2)
    add_bullet_item(doc, "1. Temporal Domain Restriction: ", "The training dataset reflects news events from 2015 to 2018. Out-of-distribution articles covering contemporary 2024-2026 political events may encounter lower prediction confidence.")
    add_bullet_item(doc, "2. Stylistic vs. Factual Verification: ", "The model identifies statistical and stylistic markers of fake reporting. It does not query real-time external databases to verify whether specific factual statements are true.")
    add_bullet_item(doc, "3. Publisher Attribution Bias: ", "Wire reporting formats (e.g. standard journalistic syntax) provide strong indicators that may not generalize to casual blog or social media posts.")
    
    add_academic_heading(doc, "Future Scope", level=2)
    add_bullet_item(doc, "1. Transformer Fine-Tuning: ", "Fine-tune pretrained language models (DistilBERT, RoBERTa) to capture deep semantic dependencies and contextual nuance beyond n-grams.")
    add_bullet_item(doc, "2. External Knowledge-Graph Fact Checking: ", "Integrate fact-checking APIs (Google Fact Check Tools, ClaimReview) to cross-reference named entities and factual assertions against live sources.")
    add_bullet_item(doc, "3. Model Explainability: ", "Incorporate SHAP (SHapley Additive exPlanations) or LIME into the Streamlit interface to highlight exact trigger words influencing predictions.")
    
    # =========================================================================
    # 10. REFERENCES
    # =========================================================================
    add_academic_heading(doc, "10. References", level=1)
    
    references = [
        "Bisaillon, C. (2020). Fake and Real News Dataset. Kaggle. Retrieved from https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
        "Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to Information Retrieval. Cambridge University Press.",
        "Rish, I. (2001). An empirical study of the naive Bayes classifier. IJCAI 2001 Workshop on Empirical Methods in Artificial Intelligence, 3(22), 41-46.",
        "Hosmer Jr, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied Logistic Regression (Vol. 398). John Wiley & Sons.",
        "Streamlit Inc. (2024). Streamlit Documentation. Retrieved from https://docs.streamlit.io/"
    ]
    for idx, ref in enumerate(references, 1):
        p_ref = doc.add_paragraph()
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ref.paragraph_format.line_spacing = 1.5
        p_ref.paragraph_format.space_after = Pt(6)
        
        r_num = p_ref.add_run(f"[{idx}] ")
        r_num.font.name = 'Times New Roman'
        r_num.font.size = Pt(11)
        r_num.bold = True
        r_num.font.color.rgb = RGBColor(0, 0, 0)
        
        r_txt = p_ref.add_run(ref)
        r_txt.font.name = 'Times New Roman'
        r_txt.font.size = Pt(11)
        r_txt.font.color.rgb = RGBColor(0, 0, 0)
        
    # Save the document
    doc.save(output_path)
    print(f"Project documentation successfully generated and saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    build_documentation_docx()
