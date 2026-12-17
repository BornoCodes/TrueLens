# TrueLens
Cse425 project
# 🔍 TrueLens — A Neural Network-Based Fake News and Misleading Headline Detector

**Python · Deep Learning · TensorFlow/Keras · BiLSTM · Siamese BiLSTM · CNN · NLP · Streamlit**

TrueLens is a neural network-based fake news and misleading headline detection system designed to analyze online news articles and headlines. It uses deep learning models to identify fabricated news patterns, misleading headline–article relationships, and sensationalized clickbait language.

The project combines three independent detection models: a **BiLSTM Fake News Detector**, a **Siamese BiLSTM Headline–Article Consistency Detector**, and a **CNN-based Clickbait Detector**. The models analyze different aspects of news content and provide separate predictions to help readers evaluate online information.

> **Important:** TrueLens identifies patterns learned from labeled datasets. It does not independently verify facts. Its predictions are indicators for readers, not definitive verdicts about the truthfulness of a news story.

---

## Table of Contents

1. [Problem Statement & Project Vision](#1-problem-statement--project-vision)
2. [Project Objectives & Scope](#2-project-objectives--scope)
3. [Architecture & Tech Stack](#3-architecture--tech-stack)
4. [Core Detection Features](#4-core-detection-features)
5. [Proposed Model Architectures](#5-proposed-model-architectures)
6. [Data Preprocessing & Training](#6-data-preprocessing--training)
7. [Datasets](#7-datasets)
8. [Model Evaluation](#8-model-evaluation)
9. [Explainability & Prediction Analysis](#9-explainability--prediction-analysis)
10. [System Workflow](#10-system-workflow)
11. [Research Contribution & Questions](#11-research-contribution--questions)
12. [Limitations](#12-limitations)
13. [How to Run the Project](#13-how-to-run-the-project)
14. [Future Improvements](#14-future-improvements)

---

## 1. Problem Statement & Project Vision

Online news platforms and social media allow information to spread rapidly. However, this also increases the circulation of fabricated news, exaggerated headlines, misleading content, and clickbait.

Many readers make judgments based only on headlines. Even when the full article is available, distinguishing genuine reporting from misleading or fabricated information can be difficult.

TrueLens addresses three separate problems:

- **Fake News Detection:** Identifies patterns associated with fabricated news by analyzing the full article.
- **Headline–Article Consistency:** Determines whether a headline is supported by its corresponding article, contradicts it, or lacks sufficient supporting information.
- **Clickbait Detection:** Identifies sensational, exaggerated, and curiosity-driven language in headlines.

The project aims to provide:

- Independent credibility-related predictions.
- Deep learning-based text classification.
- Headline and article relationship analysis.
- Identification of sensationalized headlines.
- Explainable predictions through influential word highlights.
- A user-friendly web application for news analysis.
- Evaluation of model performance on unfamiliar datasets.

## 2. Project Objectives & Scope

The project is divided into three main detection tasks.

| **#** | **Task** | **Objective** | **Priority** |
|---|---|---|---|
| T1 | Fake News Detection | Classify full news articles as likely fake or likely genuine. | Main |
| T2 | Headline–Article Consistency | Determine whether a headline accurately represents its article. | Main |
| T3 | Clickbait Detection | Identify sensational and curiosity-driven headlines. | Extension |

Additional research objectives:

- Compare neural network models with TF-IDF and Logistic Regression baselines.
- Test the fake news detector on datasets different from its training data.
- Investigate the influence of publisher names and source-specific information.
- Analyze the performance of models on imbalanced classes.
- Highlight influential words and phrases behind predictions.
- Validate text explanations through word-removal experiments.
- Integrate the trained models into a Streamlit web application.

## 3. Architecture & Tech Stack

### Technologies Used

| **Technology** | **Purpose** |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Neural network development and training |
| BiLSTM | Contextual text classification |
| Siamese BiLSTM | Headline–article comparison |
| CNN | Clickbait headline classification |
| Scikit-learn | Baseline models and evaluation metrics |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical operations |
| NLTK / spaCy | Text preprocessing and tokenization |
| GloVe | Pretrained word embeddings |
| Matplotlib | Data visualization and performance analysis |
| Streamlit | Interactive web application |
| Google Colab | GPU-based model training |
| Kaggle Notebooks | Backup training environment |

### Core System Components

- **Fake News Detection System:** Processes full news articles using a BiLSTM with an attention layer.
- **Headline Consistency System:** Uses shared BiLSTM encoders to compare headline and article representations.
- **Clickbait Detection System:** Uses a 1D CNN to identify local linguistic patterns in headlines.
- **Preprocessing System:** Handles text cleaning, tokenization, padding, truncation, and word embeddings.
- **Baseline Classification System:** Uses TF-IDF and Logistic Regression for comparison.
- **Evaluation System:** Calculates accuracy, precision, recall, macro F1-score, and confusion matrices.
- **Explainability System:** Highlights influential words and evaluates them through word-removal experiments.
- **Web Application:** Displays model predictions, scores, and text highlights through Streamlit.

## 4. Core Detection Features

The project is divided into three major detection features.

| **#** | **Feature** | **Description** |
|---|---|---|
| F1 | Fake News Detection | Analyzes the full article using a BiLSTM with attention and classifies it as likely fake or likely genuine. |
| F2 | Headline–Article Consistency | Compares a headline with its article using a Siamese BiLSTM and identifies supported, contradictory or misleading, and insufficient-information relationships. |
| F3 | Clickbait Detection | Analyzes headline language using a 1D CNN to identify sensational, exaggerated, and curiosity-driven expressions. |

### Independent Detection Outputs

Each model produces its own prediction rather than combining all results into a single fake or genuine label.

| **Detection Task** | **Possible Output** |
|---|---|
| Fake News Detection | Likely Fake / Likely Genuine |
| Headline Consistency | Supported / Contradictory or Misleading / Insufficient Information |
| Clickbait Detection | Clickbait / Not Clickbait |

This separation allows a genuine article to have a misleading headline or a clickbait-style headline without automatically labeling the entire article as fake.

## 5. Proposed Model Architectures

### F1. Fake News Detection — BiLSTM with Attention

**Input:** Full news article.

The BiLSTM model processes article text in both forward and backward directions to capture contextual relationships between words.

**Architecture:**

`Article Text → Embedding Layer → BiLSTM → Attention Layer → Dense/Sigmoid`

**Output:**

- Likely Fake
- Likely Genuine

**Main Components:**

- GloVe word embeddings represent input words.
- BiLSTM captures contextual information in both directions.
- Attention assigns weights to different parts of the article.
- Sigmoid output produces a binary classification score.

The model will learn linguistic and contextual patterns from labeled fake and genuine news articles.

### F2. Headline–Article Consistency — Siamese BiLSTM

**Input:** News headline and corresponding full article.

The Siamese architecture uses two BiLSTM encoders with shared weights. One processes the headline, while the other processes the article.

Let:

- `u` = Headline representation.
- `v` = Article representation.

The classifier receives four combined representations:

1. Headline vector (`u`).
2. Article vector (`v`).
3. Absolute difference (`|u - v|`).
4. Element-wise product (`u * v`).

**Architecture:**

`Headline → Shared BiLSTM Encoder → u`

`Article → Shared BiLSTM Encoder → v`

`[u, v, |u-v|, u*v] → Dense Layers → Softmax`

**Output:**

- Supported
- Contradictory or Misleading
- Insufficient Information

The original Fake News Challenge dataset contains four labels. These will be mapped into three categories.

| **Original FNC-1 Label** | **TrueLens Label** |
|---|---|
| Agree | Supported |
| Disagree | Contradictory or Misleading |
| Discussion | Insufficient Information |
| Unrelated | Insufficient Information |

The contradictory class is expected to be the most difficult to detect because it contains significantly fewer training examples.

### F3. Clickbait Detection — 1D CNN (Extension)

**Input:** Headline text.

The CNN model identifies local linguistic patterns commonly associated with clickbait headlines.

**Architecture:**

`Headline → Embedding → 1D CNN → Pooling → Dense Layer → Sigmoid`

The CNN will use multiple filter widths to capture different combinations of words and expressions.

**Output:**

- Clickbait
- Not Clickbait

This feature is planned as an extension after the two main detection models are developed.

## 6. Data Preprocessing & Training

### Text Preprocessing

All datasets will undergo preprocessing before being passed to the neural network models.

- Clean and normalize text.
- Remove unnecessary punctuation and formatting.
- Tokenize articles and headlines.
- Convert text into numerical sequences.
- Apply padding and truncation to fixed input lengths.
- Use pretrained GloVe embeddings for word representations.
- Remove publisher names, datelines, and other source markers to reduce source-specific memorization.

### Model Training

The models will use the following training techniques:

| **Technique** | **Purpose** |
|---|---|
| Adam Optimizer | Updates model weights during training |
| Cross-Entropy Loss | Measures classification errors |
| Dropout | Reduces overfitting |
| Early Stopping | Stops training when validation performance stops improving |
| Class Weights | Addresses imbalanced training labels |
| Model Checkpoints | Saves trained model states regularly |

Since free GPU access is not guaranteed, checkpoints will be saved throughout training to avoid losing progress.

### Baseline Models

Each neural network will be compared against a traditional machine learning baseline.

**Baseline Pipeline:**

`Text → TF-IDF Vectorization → Logistic Regression → Prediction`

This comparison will help determine whether the proposed neural architectures provide meaningful improvements over traditional classification methods.

## 7. Datasets

The project uses publicly available datasets for each detection task.

| **#** | **Dataset** | **Approximate Size** | **Purpose** |
|---|---|---|---|
| D1 | WELFake | 72,000 articles | Main fake news training and testing |
| D2 | FakeNewsNet | Depends on recovered articles | Cross-dataset generalization testing |
| D3 | Fake News Challenge (FNC-1) | 50,000 headline–article pairs | Headline consistency detection |
| D4 | Chakraborty et al. (2016) Clickbait Dataset | 32,000 headlines | Clickbait detection |

### Dataset Details

**D1 — WELFake**

- Main dataset for fake news detection.
- Contains labeled fake and genuine news articles.
- Approximately 72,000 articles.
- Available through Zenodo.
- A sample of dataset labels will be manually inspected before training.

**D2 — FakeNewsNet**

- Used to test the generalization ability of the fake news detector.
- Article content will be collected from available links.
- Some links may no longer be accessible.
- Duplicate articles already present in WELFake will be removed.
- Tweet data and Twitter API access are not required.

If insufficient articles can be recovered, the ISOT dataset will be considered as an alternative cross-dataset evaluation source, with duplicates removed.

**D3 — Fake News Challenge (FNC-1)**

- Used for headline–article consistency detection.
- Contains approximately 50,000 training headline–article pairs.
- Originally contains four stance labels.
- Labels will be mapped into three TrueLens output categories.

**D4 — Clickbait Dataset by Chakraborty et al. (2016)**

- Used for clickbait headline detection.
- Contains approximately 32,000 balanced headlines.
- Used for the optional CNN extension.

## 8. Model Evaluation

The models will be evaluated using standard classification metrics.

| **Metric** | **Purpose** |
|---|---|
| Accuracy | Measures the overall proportion of correct predictions |
| Precision | Measures how many predicted positive samples are actually positive |
| Recall | Measures how many actual positive samples are correctly identified |
| Macro F1-Score | Calculates the average F1-score across classes with equal importance |
| Confusion Matrix | Shows correct and incorrect predictions for each class |

### Evaluation Strategy

- Split datasets into training, validation, and testing sets.
- Train each neural network using its corresponding dataset.
- Compare neural network results with TF-IDF and Logistic Regression baselines.
- Analyze class-wise performance.
- Investigate false positives and false negatives.
- Evaluate fake news detection on unfamiliar datasets.

**Macro F1-score** will receive particular attention in headline consistency detection because the contradictory class is expected to be significantly underrepresented.

### Cross-Dataset Evaluation

The fake news detector will be trained using WELFake and tested on a separate dataset, such as FakeNewsNet or ISOT.

This experiment will investigate whether the model learns general fake news patterns or relies heavily on dataset-specific and publisher-specific clues.

## 9. Explainability & Prediction Analysis

TrueLens aims to provide explanations alongside its predictions.

### Influential Word Highlighting

- Attention weights will be used to highlight influential words and phrases in the fake news model.
- Headline consistency and clickbait models will also provide text highlights using suitable interpretation methods.

### Word-Removal Experiments

To evaluate the usefulness of highlighted words:

1. Generate a prediction using the original text.
2. Identify the highlighted words and phrases.
3. Remove selected influential words.
4. Run the model again.
5. Compare the original and modified predictions.

This experiment will help determine whether highlighted words meaningfully influence the model's output.

### Source Bias Analysis

The fake news detector will be evaluated with and without publisher names, datelines, and other source markers.

Comparing these results will help identify how much the model's performance depends on source-specific information.

## 10. System Workflow

The proposed TrueLens system follows these steps:

1. User enters a news headline and its corresponding article.
2. Input text is cleaned, tokenized, and converted into numerical sequences.
3. The full article is passed to the BiLSTM fake news detector.
4. The headline and article are passed to the Siamese BiLSTM consistency detector.
5. The headline is passed to the CNN clickbait detector.
6. Each model independently generates a prediction and score.
7. Influential words and phrases are highlighted.
8. All detection results are displayed through the Streamlit web application.

### Application Output

The application will display:

| **Component** | **Displayed Information** |
|---|---|
| Fake News Detector | Likely fake / likely genuine and model score |
| Headline Consistency | Supported / contradictory or misleading / insufficient information |
| Clickbait Detector | Clickbait / not clickbait and model score |
| Text Highlights | Influential words and phrases |
| Overall Analysis | Separate results from all available detection models |

The application will present the predictions as independent indicators rather than a definitive judgment about the news.

## 11. Research Contribution & Questions

TrueLens does not propose a completely new neural network architecture. Its potential research contribution focuses on combining established models and evaluating their effectiveness.

### Potential Research Contributions

**1. Independent Credibility Signals**

The system provides separate predictions for fabricated news patterns, headline consistency, and clickbait language instead of merging them into a single classification.

**2. Source Bias Analysis**

Comparing performance with and without source-specific markers will help identify how much the fake news detector relies on publisher-related information.

**3. Generalization Study**

Cross-dataset testing will measure how well the fake news model performs on unfamiliar news sources and datasets.

**4. Explanation Validation**

Word-removal experiments will investigate whether highlighted words and phrases genuinely influence model predictions.

### Research Questions

1. How well does a BiLSTM-based fake news detector generalize beyond its training dataset?
2. How much of its performance comes from source-specific clues?
3. How effectively can a Siamese BiLSTM identify misleading relationships between headlines and articles?
4. Do highlighted words and phrases meaningfully influence the model's predictions?

## 12. Limitations

- The initial system focuses on English-language news.
- Predictions depend on the quality and representativeness of labeled training datasets.
- The system does not independently verify facts or establish the truthfulness of an article.
- Class imbalance may affect the detection of contradictory headlines.
- Some FakeNewsNet article links may no longer be accessible.
- Free GPU availability on Google Colab and Kaggle is not guaranteed.
- Attention weights and text highlights do not necessarily provide complete or causal explanations of model decisions.

## 13. How to Run the Project

### Prerequisites

- Python 3.10 or newer.
- pip package manager.
- Git.
- Google Colab or Kaggle account (for optional GPU training).

### Clone the Repository

```bash
git clone https://github.com/your-username/TrueLens.git
cd TrueLens
```

### Create a Virtual Environment

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install tensorflow pandas numpy scikit-learn nltk spacy matplotlib streamlit
```

### Run the Streamlit Application

Once the application and trained models are available:

```bash
streamlit run app.py
```

> **Note:** The installation and execution instructions will be updated as development progresses and the final project structure is established.

## 14. Future Improvements

- Expand detection capabilities to additional languages.
- Experiment with Transformer-based architectures such as BERT.
- Improve cross-dataset generalization.
- Explore more advanced explainability techniques.
- Improve detection of subtle headline contradictions.
- Expand clickbait detection to different forms of sensationalized content.
- Develop a browser extension for analyzing online news.
- Improve the Streamlit interface with interactive prediction visualizations.
- Evaluate the models on more diverse and recently published news datasets.

---

### 🔍 TrueLens

**Look Beyond the Headline. Analyze Beyond the Story.**
