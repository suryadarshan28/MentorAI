# Mentor AI

**An AI-powered Adaptive Learning and Competency Assessment Platform for Computer Science and Engineering Students.**

## Overview

Mentor AI aims to personalise the learning experience by analysing student performance, estimating competency, identifying knowledge gaps and recommending suitable learning activities.

The project combines custom-trained machine learning models, deep learning, recommendation systems, generative AI, retrieval-augmented generation and intelligent agents into an end-to-end adaptive learning platform.

## Project Objectives

- Predict student performance using machine learning.
- Estimate student knowledge and competency using deep learning.
- Identify weak concepts and knowledge gaps.
- Recommend personalised learning activities.
- Generate context-aware explanations using RAG.
- Develop an intelligent agent for adaptive learning and assessment.
- Deploy a scalable and reliable AI application.

## Technology Stack

| Technology | Purpose | Status |
|---|---|---|
| Python | Core development | In use |
| NumPy | Numerical computation | In use |
| Pandas | Data processing | In use |
| Matplotlib | Data visualisation | In use |
| Scikit-learn | Machine learning | In use |
| PyTorch | Deep learning | Planned |
| LLMs | Generative AI | Planned |
| Vector Database | Semantic retrieval | Planned |
| AI Agents | Adaptive learning decisions | Planned |
| FastAPI | Backend APIs | Planned |
| Docker | Containerisation | Planned |

## Dataset

The initial machine learning experiments use the HELP-DKT programming submission dataset.

- Total submissions: 9,119
- Unique students: 608
- Programming challenges: 6
- Correct submissions: 2,162
- Incorrect submissions: 6,957
- Training samples: 7,173
- Testing samples: 1,946

Dataset source: https://github.com/liangyubuaa/HELP-DKT

Raw datasets are not included in this repository.

## Machine Learning Experiments

The following models have been implemented and evaluated:

- Dummy Classifier
- Logistic Regression
- Random Forest
- Class-balanced Logistic Regression
- Class-balanced Random Forest

Student-based splitting and five-fold grouped cross-validation are used to prevent student-level data leakage.

### Current Best Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Number of trees | 200 |
| Classification threshold | 0.30 |
| Selected features | challenge_id, attempt |

### Validation Results

| Metric | Value |
|---|---:|
| Accuracy | 85.40% |
| Precision | 74.60% |
| Recall | 59.38% |
| F1-score | 0.6613 |
| Balanced accuracy | 76.50% |
| ROC-AUC | 0.8821 |
| Brier score | 0.0976 |

These results represent grouped cross-validation performance. Independent test evaluation is pending.

### Feature Selection

The original seven input features were reduced to two without any observed reduction in the reported validation metrics.

This represents a 71.43% reduction in the number of input features.

### Hyperparameter Tuning

Performed GridSearchCV with 5-fold GroupKFold
cross-validation.

- Hyperparameter combinations: 18
- Cross-validation fits: 90
- Selection metric: Brier score

#### Best Hyperparameters

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | None |
| max_features | sqrt |
| min_samples_leaf | 1 |
| random_state | 42 |

#### Results

- Mean Brier Score: 0.097626
- Mean ROC-AUC: 0.883669

The original Random Forest hyperparameters were
retained because none of the tested configurations
achieved a better Brier score.

### Probability Calibration and Final Model Selection

Compared three probability estimation approaches using
nested student-grouped cross-validation.

| Method | Brier Score | ROC-AUC |
|---|---:|---:|
| Uncalibrated | 0.097626 | 0.882116 |
| Sigmoid | 0.099700 | 0.882171 |
| Isotonic | 0.097687 | 0.881491 |

The uncalibrated Random Forest was selected because
it achieved the lowest validation Brier score.

Threshold optimisation confirmed a classification
threshold of 0.30, achieving an F1-score of 0.6613.

The final model was trained using all 7,173 training
submissions. Independent test evaluation is pending.

### Current Limitations

The current model predicts submission correctness for known programming challenges. It does not yet estimate overall student competency or concept-level mastery.

## Project Structure

```text
MentorAI/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── src/
│   ├── explore_data.py
│   ├── preprocess_data.py
│   ├── eda.py
│   ├── visualize_data.py
│   ├── feature_engineering.py
│   ├── split_data.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── optimize_threshold.py
│   └── feature_selection.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Development Roadmap

- [x] Project environment setup
- [x] Dataset acquisition
- [x] Data preprocessing
- [x] Exploratory data analysis
- [x] Feature engineering
- [x] Student-based data splitting
- [x] Baseline model implementation
- [x] Machine learning model training
- [x] Grouped cross-validation
- [x] Class imbalance handling
- [x] Threshold optimisation
- [x] Feature selection
- [x] Hyperparameter tuning
- [x] Probability calibration
- [ ] Independent test evaluation
- [ ] Deep knowledge tracing
- [ ] Recommendation system
- [ ] Generative AI integration
- [ ] RAG pipeline
- [ ] Agentic AI architecture
- [ ] Backend development
- [ ] Frontend development
- [ ] AI system evaluation
- [ ] MLOps and deployment
- [ ] Real-world user evaluation

## Environment Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Dataset preparation and complete reproduction instructions will be updated as development progresses.

## Project Status

Under active development.

This project follows an incremental, experiment-driven approach with an emphasis on reproducibility, model evaluation and practical AI engineering.

## Author

**Suryadarshan K J**

B.Tech Computer Science and Engineering

Aspiring Applied AI Engineer
