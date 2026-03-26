# Intrusion Detection System MLOps Project

This project implements an end-to-end MLOps pipeline for binary intrusion detection using the NSL-KDD dataset.

## Architecture & Features

- **Data Ingestion & Preprocessing**: Loads NSL-KDD dataset and standardizes/encodes it for modeling.
- **Model Training**: Trains Logistic Regression and Random Forest models.
- **Experiment Tracking**: Integrated with **MLflow** for tracking metrics (F1, AUC, Precision, Recall, Accuracy, Confusion Matrix).
- **FastAPI Model Serving**: Hosts the trained model and features prediction over an API.
- **Drift Detection**: Detects data drift and concept drift over simulated streaming data using **Evidently AI**.
- **Automated Retraining**: Uses **Apache Airflow** DAGs to schedule automated retraining.
- **Dockerized Infrastructure**: A comprehensive `docker-compose` setup hosting FastAPI, MLflow, Airflow, and Postgres.

## Directory Structure

```text
.
├── api/
│   └── main.py              # FastAPI service
├── dags/
│   └── retrain_dag.py       # Airflow DAG for retraining
├── data/                    # Dataset will be downloaded here
├── models/                  # MLflow artifacts & trained models
├── monitoring_reports/      # Evidently AI drift reports (HTML)
├── src/
│   ├── config.py            # Global configuration & paths
│   ├── download_data.py     # Download NSL-KDD script
│   ├── preprocess.py        # Transformation and encoding
│   ├── train.py             # Model training and MLflow tracking
│   └── monitoring.py        # Evidently drift report generation
├── tests/
│   └── test_pipeline.py     # Pytest unit tests
├── docker-compose.yml       # Stack configuration
├── Dockerfile               # API Container image setup
├── requirements.txt         # Python dependencies
└── sample_payload.json      # Sample request payload for POST /predict
```

## Quickstart

### 1. Start the Infrastructure (Docker Compose)

Run the entire stack containing Airflow, FastAPI API, Postgres Database, and MLflow using Docker Compose:

```bash
docker-compose up --build -d
```

Services will be available at:
- **FastAPI API**: http://localhost:8000 (Swagger: http://localhost:8000/docs)
- **MLflow Tracking Server**: http://localhost:5000
- **Airflow Webserver**: http://localhost:8080 (User: `admin`, Password: `admin` in most setups through `standalone` but typically check container logs)

### 2. Prepare Data & Train Models

You can use the Airflow webserver to run the DAG `retrain_ids_model` which handles download, preprocessing, and training automatically!

Alternatively, you could run the scripts inside the API container directly:

```bash
docker-compose exec api python src/download_data.py
docker-compose exec api python src/train.py
```

### 3. Drift Monitoring

To generate drift reports and simulate traffic windows:

```bash
docker-compose exec api python src/monitoring.py
```

The resulting HTML reports will be stored locally inside `./monitoring_reports`.

### 4. Running inference

Once the model has trained (the API pulls `models/model.joblib`), you can predict using the API:

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d @sample_payload.json
```

It will return:
```json
{
  "predictions": [
    {
      "record_index": 0,
      "prediction": 0,
      "prediction_label": "normal",
      "confidence": 0.99
    }
  ]
}
```

### 5. Running Tests

To run the unit tests natively using pytest within the application container:

```bash
docker-compose exec api pytest tests/
```
