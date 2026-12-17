# Air Quality Early Warning System

An end-to-end machine learning project that predicts whether the Air Quality Index (AQI) in six hours will exceed the public-health warning threshold of **AQI > 100**.

The repository contains an hourly, city-level air-quality dataset, an exploratory and modeling notebook, and a portable command-line training pipeline based on a radial-basis-function (RBF) Support Vector Machine (SVM).

## Project Summary

| Item | Details |
|---|---|
| Dataset | `Air_Quality.csv` |
| Observations | 52,560 hourly rows |
| Coverage | 6 cities × 8,760 hours |
| Period | 2025-01-01 to 2025-12-31 |
| Prediction horizon | 6 hours |
| Positive target | `AQI six hours later > 100` |
| Model | RBF-kernel SVM |
| Class balancing | SMOTE applied only to training data |
| Validation | Per-city chronological 80/20 holdout |

## Dataset

The source file is a complete, single-year hourly time series with no missing values and no duplicate City/Date pairs.

| Column | Meaning | Example range |
|---|---|---:|
| `Date` | UTC timestamp | 2025-01-01 to 2025-12-31 |
| `City` | Observation location | Brasilia, Cairo, Dubai, London, New York, Sydney |
| `CO` | Carbon monoxide concentration | 52.0–1621.0 |
| `NO2` | Nitrogen dioxide concentration | 0.0–127.1 |
| `SO2` | Sulfur dioxide concentration | 0.3–478.0 |
| `O3` | Ozone concentration | 0.0–288.0 |
| `PM2.5` | Particles smaller than 2.5 micrometers | 0.0–104.3 |
| `PM10` | Particles smaller than 10 micrometers | 0.0–470.3 |
| `AQI` | Reported air quality index | 7.6–152.25 |

The current AQI target is highly imbalanced: only **831 of 52,560 rows (1.58%)** are unsafe six hours later. Of the 52,524 usable forecast rows after the six-hour shift, 770 unsafe observations occur in training and 61 occur in testing with the default split.

## Problem Definition

Given sensor measurements and the city at an hour $t$, the model estimates:

$$
y_t = \begin{cases}
1 & \text{if } AQI_{t+6} > 100 \\
0 & \text{otherwise}
\end{cases}
$$

A predicted `1` is interpreted as an early-warning unsafe event. AQI 100 is used as the binary decision threshold; it does not imply the same health meaning in every jurisdiction or AQI standard.

## Feature Engineering

`main.py` uses two types of predictors:

- **Raw measurements:** `CO`, `NO2`, `SO2`, `O3`, `PM2.5`, `PM10`, and current `AQI`.
- **Three-hour rolling averages:** `PM2.5_3H_Avg`, `PM10_3H_Avg`, `NO2_3H_Avg`, and `O3_3H_Avg`.
- **Categorical location:** `City`, encoded with one-hot encoding.

The notebook also visualizes correlations and pollutant distributions. For rolling features, data is grouped by city and sorted chronologically before the rolling-window calculation, preventing observations from being mixed across cities.

## Modeling Pipeline

The training pipeline follows this order:

1. Validate required columns and null values.
2. Parse dates and sort each city chronologically.
3. Compute within-city three-hour rolling averages.
4. Shift AQI backward by six hours to create the future target.
5. Split the final 20% of each city's timeline into the test set.
6. Standardize numerical features.
7. One-hot encode city names.
8. Apply SMOTE only to training data.
9. Train an RBF-kernel SVM with balanced class weights.
10. Evaluate precision, recall, F1, confusion matrix, and ROC-AUC.

The chronological split is important for time-series validity: a random split could place almost identical adjacent observations in both training and test sets.

## Repository Structure

```text
.
├── Air_Quality.csv       # Hourly six-city pollutant and AQI dataset
├── AQI.ipynb             # Exploratory analysis and SVM notebook
├── main.py               # Portable command-line training pipeline
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
├── .gitignore
└── artifacts/            # Generated model and evaluation files (ignored by Git)
```

## Installation

Recommended: Python 3.10 or newer.

```bash
cd air-quality-index-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the Model

Run from the project root:

```bash
python main.py
```

Useful options:

```bash
python main.py --data Air_Quality.csv --output-dir artifacts --test-size 0.20 --c 1.0 --gamma scale --seed 42
```

To train without creating plots:

```bash
python main.py --no-plots
```

The CLI writes:

- `artifacts/svm_early_warning.joblib` — complete fitted preprocessing + SMOTE + SVM pipeline.
- `artifacts/model_metadata.json` — features, split sizes, target configuration, metrics, and class counts.
- `artifacts/confusion_matrix.png` — test-set confusion matrix.
- `artifacts/feature_distributions.png` — distributions for selected features.

## Using the Saved Model

A saved pipeline expects a pandas DataFrame containing the required raw feature names and `City`:

```python
import joblib
import pandas as pd

pipeline = joblib.load("artifacts/svm_early_warning.joblib")

# Include all raw features and the city used during training.
sample = pd.DataFrame([{
    "CO": 300.0,
    "NO2": 40.0,
    "SO2": 8.0,
    "O3": 70.0,
    "PM2.5": 35.0,
    "PM10": 55.0,
    "AQI": 95.0,
    "PM2.5_3H_Avg": 33.0,
    "PM10_3H_Avg": 52.0,
    "NO2_3H_Avg": 38.0,
    "O3_3H_Avg": 68.0,
    "City": "London",
}])

prediction = pipeline.predict(sample)[0]
probability = pipeline.predict_proba(sample)[0, 1]
print("Unsafe warning:", bool(prediction))
print("Unsafe probability:", round(probability, 4))
```

If city names outside the training set are supplied, the fitted one-hot encoder ignores unknown categories instead of failing.

## Default Validation Results

A validation run using the current dataset and default parameters produced:

| Metric | Safe class | Unsafe class |
|---|---:|---:|
| Precision | 1.00 | 0.86 |
| Recall | 1.00 | 0.93 |
| F1-score | 1.00 | 0.90 |
| Support | 10,445 | 61 |

- **Accuracy:** 99.88%
- **ROC-AUC:** 0.9998
- **Training rows:** 42,018
- **Test rows:** 10,506

The unsafe class recall is strong, meaning the model identifies most future unsafe events. However, for a public warning system, precision and recall should be reviewed against the operational cost of false alarms and missed warnings.

> These metrics describe one chronological holdout. They are not a guarantee of future performance, and should be reproduced under additional cross-validation or rolling-origin evaluation before operational use.

## Notebook

Open `AQI.ipynb` with Jupyter:

```bash
jupyter notebook AQI.ipynb
```

The notebook contains:

- Dataset loading and chronological sorting
- Three-hour rolling features
- Six-hour future target construction
- Pollutant correlation heatmap
- Safe-versus-unsafe PM2.5 distribution
- Chronological train/test split
- Standardization and SMOTE
- RBF-SVM training
- Classification report and confusion matrix
- ROC curve
- Two-feature PM2.5 versus NO2 decision boundary

The notebook has also been upgraded so SMOTE is applied only after the train/test split and the split is chronological rather than random.

## Evaluation Guidance

For this task, accuracy alone is misleading because nearly every observation is in the safe class. In future experiments, prioritize:

- **Recall for unsafe events:** missed hazardous periods are costly.
- **Precision for unsafe events:** excessive false alarms reduce trust.
- **ROC-AUC and PR-AUC:** PR-AUC is especially informative for rare positives.
- **False-negative rate:** the number of hazardous events missed by the system.
- **Rolling-origin validation:** repeatedly train on earlier periods and test on later periods.

Useful next experiments include hyperparameter search, cost-sensitive thresholds, multiple warning horizons, city-specific validation, and temporal cross-validation.

## Limitations

- The dataset is synthetic or preprocessed and may not reflect real-world sensor drift or missing-sensor behavior.
- AQI is sometimes derived from the included pollutants, so using current AQI as a feature may make forecasting easier than a sensor-only deployment.
- SMOTE synthesizes training observations and can amplify patterns that are not present in real future data.
- City one-hot encoding does not learn shared environmental patterns across locations as effectively as a model with explicit geographic or climate features.
- The data is a complete year; performance across years, seasons, or new cities is unknown.
- This project is an educational early-warning prototype, not a certified public-health alert system.

## License

No license has been declared in the repository. Add a license before redistributing or publishing a model trained from the project data.
