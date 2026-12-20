# CreditLens: Smart Credit Risk Checker

CreditLens is a machine learning-based credit risk assessment application that evaluates potential credit card default risk and provides portfolio-level insights. It uses classification algorithms to generate customer risk scores and support risk-based review.

## Project Overview

The project uses the UCI Default of Credit Card Clients dataset to explore credit default patterns, compare machine learning models, and develop a credit risk assessment application.

The final application uses a **Regularized Decision Tree** to generate customer risk scores and classify customers into risk categories.

## Key Features

- **Customer Risk Assessment:** Enter customer financial and repayment details to obtain a model score and risk classification.
- **Decision Path Explanation:** View the decision rules followed by the Decision Tree for an individual assessment.
- **Portfolio Analytics:** Explore risk distribution, repayment patterns, credit limits, and actual default outcomes.
- **Model Comparison:** Compare Gaussian Naive Bayes, Decision Tree, and K-Nearest Neighbours.
- **Threshold Optimization:** Select a classification threshold using validation data and an illustrative false-negative to false-positive cost ratio.

## Machine Learning Approach

The project compares three classification algorithms:

1. Gaussian Naive Bayes
2. Decision Tree
3. K-Nearest Neighbours (KNN)

The final model is a Regularized Decision Tree, selected based on validation PR-AUC, cost-sensitive threshold evaluation, and a stability check.

The classification threshold was selected using validation data under an illustrative false-negative to false-positive cost ratio of 5:1.

### Final Model Performance

| Metric | Test Result |
|---|---:|
| PR-AUC | 0.5203 |
| ROC-AUC | 0.7623 |
| Precision | 32.26% |
| Recall | 82.53% |
| F1-Score | 0.4639 |

The classification threshold was selected using validation data. The cost analysis assumes a false-negative cost five times the false-positive cost; this is an illustrative project assumption.

## Dataset

**UCI Default of Credit Card Clients Dataset**

- 30,000 customer records
- 23 predictive input features after removing the ID column
- Target variable: credit card default payment next month
- Stratified training, validation, and test splits

Dataset source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

## Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Data Preprocessing:** SciPy
- **Data Visualization:** Matplotlib, Seaborn, Altair
- **Web Application:** Streamlit
- **Model Persistence:** Joblib
- **Dataset:** UCI Machine Learning Repository

## Project Structure

```text
CreditLens/
├── app.py
├── data/
│   ├── credit_default_raw.csv
│   └── processed/
├── models/
│   └── decision_tree_regularized_tuned.joblib
├── results/
│   ├── figures/
│   ├── eda_summary.csv
│   ├── final_test_evaluation.csv
│   ├── model_comparison.csv
│   ├── portfolio_scored.csv
│   └── threshold_optimization.csv
├── src/
│   ├── download_dataset.py
│   ├── eda.py
│   ├── evaluate_final_model.py
│   ├── inspect_dataset.py
│   ├── optimize_threshold.py
│   ├── prepare_data.py
│   ├── preprocessing.py
│   ├── score_portfolio.py
│   └── tune_models.py
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Vansh-Talwar/CreditLens.git
cd CreditLens
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## Important Limitations

- The model is trained on historical data and may not generalize to current lending environments.
- Decision Tree scores are not calibrated real-world default probabilities.
- The classification threshold and cost ratio are illustrative assumptions.
- Risk categories are intended as review signals, not automatic loan approval or rejection decisions.
- The test split was used in an earlier project iteration; current model selection and threshold optimization use validation data.

## Author

**Vansh Talwar**

GitHub: [Vansh-Talwar](https://github.com/Vansh-Talwar)