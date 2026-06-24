# Wine Quality Predictor

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web_App-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-189FDD)](https://xgboost.readthedocs.io/)

An end-to-end machine learning project that predicts the quality score of red wine from 11 physicochemical measurements. It covers the complete workflow—from downloading and validating the data to preprocessing, model training, evaluation, artifact management, and browser-based inference.

## Highlights

- Downloads the [UCI Red Wine Quality dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv) automatically.
- Validates every input column and data type against a YAML schema.
- Uses a reproducible 80/20 train-test split (`random_state=42`).
- Applies `log1p` transformation to skewed chemical measurements.
- Trains an `XGBRegressor` inside a reusable scikit-learn pipeline.
- Records RMSE, MAE, and R² metrics as JSON.
- Serves predictions through a responsive Flask web interface.
- Keeps paths, schema, and model parameters outside the source code in YAML files.

## System workflow

```mermaid
flowchart TD
    A[UCI red wine CSV] --> B[Data ingestion]
    B --> C{Schema validation}
    C -->|Valid| D[80/20 train-test split]
    C -->|Invalid| X[Validation status: false]
    D --> E[Fit selective log1p preprocessor]
    E --> F[Train XGBRegressor pipeline]
    F --> G[(model.joblib)]
    D --> H[Test set]
    G --> I[Model evaluation]
    H --> I
    I --> J[(metrics.json)]
    K[Wine properties from web form] --> L[Flask prediction route]
    L --> G
    G --> M[Predicted quality score]
```

The saved `model.joblib` contains both preprocessing and regression, so training and inference use the same transformations.

## Model performance

The current recorded run produced:

| Metric | Score |
|---|---:|
| RMSE | 0.5450 |
| MAE | 0.4162 |
| R² | 0.5455 |

Results are written to `artifacts/model_evaluation/metrics.json` whenever the training pipeline runs. Scores can vary if the data, dependencies, preprocessing, or model parameters change.

## Quick start

### 1. Clone and enter the repository

```bash
git clone https://github.com/Sula-bh/e2e-wine-quality-prediction.git
cd e2e-wine-quality-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train and evaluate the model

```bash
python main.py
```

This runs all five stages in order and creates the required files under `artifacts/`.

### 5. Start the web application

```bash
python app.py
```

Open [http://localhost:8080](http://localhost:8080), enter the wine measurements, and select **Predict Quality**.

> The model must be trained before starting the application because Flask loads `artifacts/model_trainer/model.joblib` during startup.

## Training pipeline

| Stage | Responsibility | Main output |
|---|---|---|
| Data ingestion | Downloads the semicolon-delimited source dataset | `artifacts/data_ingestion/winequality-red.csv` |
| Data validation | Checks columns and dtypes against `schema.yaml` | `artifacts/data_validation/status.txt` |
| Data transformation | Splits the dataset and fits the preprocessor | `train.csv`, `test.csv`, `preprocessor.joblib` |
| Model training | Fits and serializes the preprocessing/model pipeline | `artifacts/model_trainer/model.joblib` |
| Model evaluation | Calculates regression metrics on the test set | `artifacts/model_evaluation/metrics.json` |

The `log1p` transform is applied to:

- chlorides
- residual sugar
- sulphates
- total sulfur dioxide
- free sulfur dioxide

All remaining feature columns pass through unchanged.

## Prediction inputs

The model estimates the `quality` target from these features:

| Feature | Feature | Feature |
|---|---|---|
| fixed acidity | volatile acidity | citric acid |
| residual sugar | chlorides | free sulfur dioxide |
| total sulfur dioxide | density | pH |
| sulphates | alcohol | |

The prediction is a continuous regression output and is displayed to two decimal places in the web UI.

## Configuration

The project separates configuration into three files:

- `config/config.yaml` — data sources, stage directories, artifact paths, and transformed columns.
- `params.yaml` — XGBoost hyperparameters.
- `schema.yaml` — expected dataset columns, dtypes, and target column.

Current model parameters:

```yaml
XGBRegressor:
  n_estimators: 500
  learning_rate: 0.01
  max_depth: 8
  subsample: 0.8
  colsample_bytree: 0.7
```

Edit these YAML files to experiment without changing the pipeline implementation, then rerun `python main.py`.

## Project structure

```text
e2e-wine-quality-prediction/
├── app.py                       # Flask application and routes
├── main.py                      # Training pipeline entry point
├── config/config.yaml           # Stage and artifact configuration
├── params.yaml                  # Model hyperparameters
├── schema.yaml                  # Dataset contract
├── requirements.txt
├── research/trials.ipynb        # Experimentation notebook
├── static/css/styles.css        # Web UI styling
├── templates/                   # Flask HTML templates
└── src/wineQPredictor/
    ├── components/              # Stage implementations
    ├── config/                  # Configuration manager
    ├── constants/               # Shared file paths
    ├── entity/                  # Typed configuration objects
    ├── pipeline/                # Training stages and prediction pipeline
    └── utils/                   # YAML, JSON, joblib, and filesystem helpers
```

Generated models, datasets, metrics, and logs are intentionally kept out of source code. The `artifacts/` directory can be regenerated by running the training pipeline.

## Web routes

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Displays the prediction form |
| `GET`, `POST` | `/predict` | Displays the form or generates a prediction |
| `GET` | `/train` | Runs the training pipeline from the application process |

For normal development, prefer `python main.py` for training: it streams logs directly to the terminal and makes failures easier to diagnose.

## Troubleshooting

- **`FileNotFoundError` for `model.joblib`:** run `python main.py` before `python app.py`.
- **Dataset download fails:** confirm that the machine can reach the UCI dataset URL configured in `config/config.yaml`.
- **PowerShell blocks virtual-environment activation:** use `Set-ExecutionPolicy -Scope Process Bypass`, then activate the environment again.
- **Port 8080 is busy:** stop the process using the port or change the port in the final line of `app.py`.
