"""
Rainfall Prediction
=======================

Full ML workflow with:
- Manual preprocessing (imputation + scaling)
- EDA plots saved to screenshots/
- Model comparison with cross-validation ROC-AUC
- Hyperparameter tuning for all models including optimized MLP
- ROC & PR curve visualization for best model
"""

# =========================
# Imports
# =========================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# =========================
# Screenshot folder
# =========================
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# =========================
# Data Utilities
# =========================
def load_and_clean_data(path):
    df = pd.read_csv(path)
    df.rename(str.strip, axis="columns", inplace=True)
    df["rainfall"] = df["rainfall"].map({"Yes": 1, "No": 0})
    return df

def split_features_target(df):
    X = df.drop(columns=["rainfall", "day"])
    y = df["rainfall"]
    return X, y

# =========================
# Preprocessing
# =========================
class Preprocessor:
    def __init__(self):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.num_cols = None

    def fit(self, X):
        self.num_cols = X.select_dtypes(include=np.number).columns
        X_num = X[self.num_cols]
        X_imputed = self.imputer.fit_transform(X_num)
        self.scaler.fit(X_imputed)

    def transform(self, X):
        X_num = X[self.num_cols]
        X_imputed = self.imputer.transform(X_num)
        X_scaled = self.scaler.transform(X_imputed)
        return X_scaled

# =========================
# EDA functions (grid)
# =========================
def plot_target_distribution_grid(y, save_path=None):
    fig, ax = plt.subplots(figsize=(5,5))
    counts = y.value_counts()
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", colors=["lightblue", "salmon"])
    ax.set_title("Target Distribution (Rainfall)")
    if save_path: plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_feature_distributions_grid(X, y, num_features=6, save_path=None):
    features = X.select_dtypes(include=np.number).columns[:num_features]
    n_rows = (len(features) + 2) // 3
    n_cols = min(3, len(features))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*5, n_rows*4))
    axes = axes.flatten()
    for i, col in enumerate(features):
        sns.kdeplot(X[col][y==0], label="No Rain", fill=True, ax=axes[i])
        sns.kdeplot(X[col][y==1], label="Rain", fill=True, ax=axes[i])
        axes[i].set_title(f"{col} Distribution")
        axes[i].legend()
    for j in range(i+1, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    if save_path: plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_boxplots_grid(X, y, num_features=6, save_path=None):
    features = X.select_dtypes(include=np.number).columns[:num_features]
    n_rows = (len(features) + 2) // 3
    n_cols = min(3, len(features))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*5, n_rows*4))
    axes = axes.flatten()
    for i, col in enumerate(features):
        sns.boxplot(x=y, y=X[col], ax=axes[i])
        axes[i].set_title(f"{col} vs Rainfall")
        axes[i].set_xlabel("Rainfall")
    for j in range(i+1, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    if save_path: plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_correlation_heatmap_grid(X, save_path=None):
    corr = X.select_dtypes(include=np.number).corr()
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.5, annot=True)
    plt.title("Feature Correlation Heatmap")
    if save_path: plt.savefig(save_path, bbox_inches='tight')
    plt.show()

# =========================
# Model Configurations
# =========================
def get_model_configs():
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000),
            {"C": [0.1, 1, 10]}
        ),
        "SVM": (
            SVC(kernel="rbf", probability=True),
            {"C": [0.5, 1, 2], "gamma": ["scale", "auto"]}
        ),
        "MLP": (
            MLPClassifier(max_iter=1000, random_state=42, early_stopping=True, validation_fraction=0.1),
            {
                "hidden_layer_sizes": [(32,), (64,), (128,), (64,32), (128,64)],
                "activation": ["relu", "tanh"],
                "alpha": [1e-4, 1e-3, 1e-2],
                "solver": ["adam"],
                "learning_rate": ["constant", "adaptive"],
                "learning_rate_init": [1e-3]
            }
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [3, 5, 7]}
        ),
        "XGBoost": (
            XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=42),
            {"n_estimators": [100, 300], "max_depth": [3,5], "learning_rate": [0.05,0.1]}
        )
    }

# =========================
# Model Comparison Engine
# =========================
class ModelComparator:
    def __init__(self):
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        self.results = []
        self.best_models = {}

    def train_and_tune(self, name, model, param_grid, X, y):
        gs = GridSearchCV(estimator=model, param_grid=param_grid, scoring="roc_auc", cv=self.cv, n_jobs=-1)
        gs.fit(X, y)
        self.results.append({"model": name, "best_cv_roc_auc": gs.best_score_})
        self.best_models[name] = gs.best_estimator_

    def run(self, model_configs, X, y):
        for name, (model, params) in model_configs.items():
            print(f"Training model: {name}")
            self.train_and_tune(name, model, params, X, y)

    def summary(self):
        return pd.DataFrame(self.results).sort_values(by="best_cv_roc_auc", ascending=False)

    def best_model(self):
        best_name = self.summary().iloc[0]["model"]
        return best_name, self.best_models[best_name]

# =========================
# Evaluation
# =========================
def evaluate_model(model, X_val, y_val, model_name):
    roc_path = os.path.join(SCREENSHOT_DIR, f"roc_curve_{model_name}.png")
    pr_path = os.path.join(SCREENSHOT_DIR, f"pr_curve_{model_name}.png")

    RocCurveDisplay.from_estimator(model, X_val, y_val)
    plt.title(f"ROC Curve - {model_name}")
    plt.savefig(roc_path, bbox_inches='tight')
    plt.show()

    PrecisionRecallDisplay.from_estimator(model, X_val, y_val)
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.savefig(pr_path, bbox_inches='tight')
    plt.show()

# =========================
# Main Execution
# =========================
def main():
    df = load_and_clean_data("Rainfall.csv")
    X, y = split_features_target(df)

    # =========================
    # Exploratory Data Analysis (Grid plots saved)
    # =========================
    plot_target_distribution_grid(y, save_path=os.path.join(SCREENSHOT_DIR, "target_distribution.png"))
    plot_feature_distributions_grid(X, y, num_features=9, save_path=os.path.join(SCREENSHOT_DIR, "feature_distributions.png"))
    plot_boxplots_grid(X, y, num_features=9, save_path=os.path.join(SCREENSHOT_DIR, "boxplots.png"))
    plot_correlation_heatmap_grid(X, save_path=os.path.join(SCREENSHOT_DIR, "correlation_heatmap.png"))

    # =========================
    # Train/Validation split
    # =========================
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # =========================
    # Preprocessing
    # =========================
    preprocessor = Preprocessor()
    preprocessor.fit(X_train)
    X_train_prep = preprocessor.transform(X_train)
    X_val_prep = preprocessor.transform(X_val)

    # =========================
    # Model Training and Comparison
    # =========================
    model_configs = get_model_configs()
    comparator = ModelComparator()
    comparator.run(model_configs, X_train_prep, y_train)

    results = comparator.summary()
    print("\nModel comparison (ROC-AUC):")
    print(results)

    best_name, best_model = comparator.best_model()
    print(f"\nBest model selected: {best_name}")

    # =========================
    # Evaluation of Best Model
    # =========================
    evaluate_model(best_model, X_val_prep, y_val, best_name)

if __name__ == "__main__":
    main()
