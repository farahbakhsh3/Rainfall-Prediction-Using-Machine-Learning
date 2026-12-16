# Rainfall Prediction Using Machine Learning

A Python workflow for exploratory analysis, preprocessing, model comparison, hyperparameter tuning, and evaluation of rainfall classification models.

## Project contents

- `RainfallPredict.py`: main analysis and training workflow.
- `rainfall.csv`: input dataset.
- `screenshots/`: saved exploratory-analysis and evaluation plots.
- `LICENSE`: GNU General Public License v3.0.

The main script uses pandas and NumPy for data handling, Matplotlib and Seaborn for plots, and scikit-learn plus XGBoost for model training and evaluation.

## Requirements

Use Python with the following packages installed:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

## Run

Run the script from the repository root so that the relative dataset and output paths resolve correctly:

```bash
python RainfallPredict.py
```

The script reads `rainfall.csv` from the current working directory and creates the `screenshots/` directory if it does not exist.

## Workflow

1. Load the CSV file, trim whitespace from column names, and map the `rainfall` target values `Yes` and `No` to binary labels.
2. Remove the `day` identifier and separate the target from the meteorological features.
3. Create a stratified training/validation split.
4. Fit median imputation and standard scaling on the training data, then transform both partitions.
5. Compare Logistic Regression, SVM, MLP, Decision Tree, and XGBoost models using a five-fold stratified cross-validation ROC-AUC score and grid search.
6. Select the model with the highest cross-validation ROC-AUC and display ROC and Precision-Recall evaluation plots for the validation partition.

Exploratory plots include target distribution, feature distributions, boxplots, and a feature-correlation heatmap. The script saves these plots under `screenshots/`.

## Dataset expectations

The CSV must contain a `rainfall` column with `Yes` or `No` values and a `day` identifier column. Other columns are treated as numeric model features by the preprocessing implementation. Missing numeric values are imputed using the median.

## Important implementation notes

- The script uses relative paths. Start it from the repository root.
- The current workflow uses a fixed random seed for the split, cross-validation, and selected estimators where configured.
- The saved evaluation curves are generated from the selected model after fitting on the preprocessed training partition.
- This is an experimental machine-learning project, not a production weather-forecasting service. Model quality depends on the dataset and its temporal and geographic representativeness.

## License

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).
