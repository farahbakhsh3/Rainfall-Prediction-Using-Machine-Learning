# Rainfall Prediction Using Machine Learning

Predict rainfall based on weather data using a fully controlled machine learning workflow.  
This project emphasizes transparency, reproducibility, and careful model evaluation.

---

## Table of Contents

- [Project Overview](#project-overview)  
- [Key Features](#key-features)  
- [Installation](#installation)  
- [Usage](#usage)  
- [Data](#data)  
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)  
- [Models and Comparison](#models-and-comparison)  
- [Evaluation](#evaluation)  
- [Feature Importance](#feature-importance)  
- [Results](#results)  
- [Screenshots](#screenshots)  
- [License](#license)

---

## Project Overview

This project predicts whether it will rain based on meteorological features. The workflow is fully **manual** and allows complete control over preprocessing, model training, and evaluation.  

---

## Key Features

- Manual preprocessing: median imputation + scaling  
- Class imbalance handling  
- Cross-validation with ROC-AUC scoring  
- Hyperparameter tuning for multiple models  
- Comparison of multiple models: Logistic Regression, SVM, MLP, Decision Tree, XGBoost  
- Feature importance visualization for tree-based models  
- EDA plots in grids  
- ROC and Precision-Recall curves for best model  

---

## Installation

1. Clone the repository:  
```bash
git clone https://github.com/farahbakhsh3/rainfall-prediction-using-machine-learning.git
```

2. Install dependencies (Python 3.10+ recommended):  
```bash
pip install -r requirements.txt
```

**requirements.txt**
```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
```

---

## Usage

Run the main script:

```bash
python main.py
```

This will:

1. Load and clean `Rainfall.csv`  
2. Perform EDA with grid plots (saved to `screenshots/`)  
3. Preprocess features (imputation + scaling)  
4. Train and tune multiple models  
5. Compare models using cross-validation ROC-AUC  
6. Display and save ROC & Precision-Recall curves for the best model  

---

## Data

The dataset `Rainfall.csv` should contain:

| Column | Description |
|--------|-------------|
| day | Day identifier |
| meteorological features | e.g., maxtemp, mintemp, etc. |
| rainfall | Target variable (Yes/No) |

> Preprocessing converts `rainfall` to binary: 1 = Yes, 0 = No.

---

## Exploratory Data Analysis (EDA)

EDA visualizations include:

- Target distribution (pie chart)  
- Feature distributions per class (KDE plots)  
- Boxplots of features vs. target  
- Feature correlation heatmap  

All plots are displayed in **subplot grids** and saved to `screenshots/`.

---

## Models and Comparison

Models trained and tuned:

- Logistic Regression  
- Support Vector Machine (SVM)  
- Multi-Layer Perceptron (MLP) with optimized GridSearch  
- Decision Tree  
- XGBoost  

The best model is automatically selected based on cross-validation ROC-AUC.

---

## Evaluation

For the best model:

- ROC curve and Precision-Recall curve are plotted and saved  
- Cross-validation and validation metrics are printed  

---

## Feature Importance

For models that support it (Decision Tree, XGBoost):

- Top 10 important features are visualized in a horizontal bar plot and saved to `screenshots/`  
- For MLP, permutation importance or SHAP can be used separately  

---

## Results

After training and tuning:

- Best model is automatically selected  
- Cross-validation ROC-AUC scores of all models are printed  
- Evaluation plots of the best model are displayed and saved  

---

## Screenshots

Example plots (saved automatically to `screenshots/`):

## Screenshots

Target Distribution:  
![Target Distribution](screenshots/target_distribution.png)  

Feature Distributions:  
![Feature Distributions](screenshots/feature_distributions.png)  

Boxplots:  
![Boxplots](screenshots/boxplots.png)  

Correlation Heatmap:  
![Correlation Heatmap](screenshots/correlation_heatmap.png)

- ROC Curve of Best Model:
![ROC Curve of Best Model](screenshots/roc_curve_LogisticRegression.png)  
- Precision-Recall Curve:
![Precision-Recall Curve](screenshots/pr_curve_LogisticRegression.png)  

---
## License
This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.  
You are free to use, modify, and distribute this project under the terms of GPL-3.0.

For more details, see: [https://www.gnu.org/licenses/gpl-3.0.en.html](https://www.gnu.org/licenses/gpl-3.0.en.html)


---
