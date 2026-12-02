# AI Data Analyst — corrected v14 build

## Pipeline
CSV upload → duplicate removal → missing-value imputation → IQR outlier filtering on continuous numeric columns → target selection → grouped categorical analysis → numeric-only Pearson → one-hot feature space → LASSO/L1 selection → automatic Gradient Boosting prediction.

## Categorical handling
- Accepted categorical predictor columns are one-hot encoded with **all observed levels**, including the all-zero-in-other-columns reference case (for example, every Iris species level has its own indicator).
- Frequency encoding is not used. Columns over the one-hot category limit or identifier-like columns are excluded as a whole, with a reason shown. If the total feature space is too large, entire categorical source columns are excluded; individual dummy levels are never silently dropped.
- The selected target and all of its encoded levels are excluded from the predictor matrix to prevent target leakage.

## Pearson and categorical association
- Pearson correlation uses numerical columns only; class-coded numeric targets are excluded from Pearson when detected as classification targets. This keeps the matrix readable and avoids treating nominal class codes as continuous measurements.
- Categorical columns stay grouped in Categorical Analysis. Pairwise categorical associations are reported separately with Cramér's V (0–1), not mixed into Pearson.

## Feature selection and prediction
- Continuous numeric targets use LASSO regression for feature selection. Categorical targets use L1-regularised logistic feature selection, including multiclass targets.
- The prediction pipeline fits preprocessing and selection on the training split only. The same fitted selector removes zeroed transformed features from test evaluation. The final pipeline is refitted on all labelled rows after evaluation.
- The new-record form contains only original source columns with at least one retained transformed feature. If one category indicator is retained, the original categorical input is still needed to determine which indicator is active.
- Prediction uses **Gradient Boosting only**. The target determines the model automatically: Gradient Boosting Classifier for classification and Gradient Boosting Regressor for regression. Only this target-matched Gradient Boosting model is used.
- Held-out metrics are reported (Accuracy/weighted F1/confusion matrix for classification; MAE/RMSE/R² for regression). Results depend on dataset quality and representativeness.

## Run
```bash
py -3.13 -m pip install -r requirements.txt
py -3.13 app.py
```
Then open `http://127.0.0.1:5000`.

## Validation performed for this build
Python syntax and JavaScript syntax checks passed. Programmatic pipeline checks passed for Iris multiclass classification and a synthetic mixed-data regression dataset. The full Flask browser/API session could not be run in the build environment because Flask could not be installed there.
