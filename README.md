# MLOps Pipeline — Production-Grade End-to-End ML System

A fully containerised, observable, and automatically retrained machine learning
system built with scikit-learn, MLflow, FastAPI, Airflow, Kubernetes, GitHub
Actions, Prometheus, Grafana, and Evidently AI.

---

## Architecture

```
                   ┌──────────────────────────────────────────────┐
                   │              GitHub Actions CI/CD             │
                   │  lint → test → train → docker build → deploy │
                   └───────────────────┬──────────────────────────┘
                                       │
         ┌─────────────────────────────▼─────────────────────────────┐
         │                   Kubernetes  (mlops namespace)           │
         │                                                           │
         │  ┌──────────────┐    ┌──────────────┐                    │
         │  │  mlops-api   │    │  mlops-api   │  stable  (90%)     │
         │  │  (stable)    │    │  (canary)    │  canary  (10%)     │
         │  └──────┬───────┘    └──────┬───────┘                    │
         │         └──────────┬────────┘                            │
         │              nginx Ingress                                │
         │                                                           │
         │  ┌──────────────┐    ┌──────────────┐                    │
         │  │   MLflow     │    │  Prometheus  │──► Grafana         │
         │  │  Tracking +  │    │  (scrapes    │    (dashboards)    │
         │  │  Registry    │    │   /metrics)  │                    │
         │  └──────────────┘    └──────────────┘                    │
         └───────────────────────────────────────────────────────────┘
                                       ▲
         ┌─────────────────────────────┴─────────────────────────────┐
         │                         Airflow                           │
         │  retrain_pipeline        (weekly)                         │
         │  drift_detection_pipeline (daily) ──► triggers retrain   │
         └───────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
mlops-project/
├── data/                              # Raw + synthetic datasets
├── models/                            # Serialised joblib model artefacts
├── reports/                           # Evidently drift HTML/JSON reports
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py                  # CSV / synthetic data loading
│   │   ├── preprocess.py              # Imputation, scaling, 3-way split
│   │   └── drift.py                   # Evidently AI drift detection
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py                   # Training pipeline + MLflow tracking
│   │   ├── evaluate.py                # Metrics: accuracy/F1/ROC-AUC/confusion matrix
│   │   └── predict.py                 # Thread-safe ModelStore singleton
│   ├── api/
│   │   ├── __init__.py
│   │   └── app.py                     # FastAPI: /predict /predict_proba /metrics /health /ready
│   └── utils/
│       ├── __init__.py
│       ├── logger.py                  # Structured logging (ISO-8601, env-driven level)
│       └── metrics.py                 # Prometheus exposition format metrics registry
├── airflow/dags/
│   ├── retrain_pipeline.py            # Weekly retraining DAG (F1 gate + email notify)
│   └── drift_detection_pipeline.py   # Daily drift DAG → auto-triggers retrain
├── docker/
│   └── Dockerfile                     # Multi-stage build (builder + runtime, non-root)
├── k8s/
│   ├── deployment.yaml                # 2-replica deployment + ConfigMap + PVC
│   ├── service.yaml                   # Namespace + ClusterIP + nginx Ingress
│   ├── hpa.yaml                       # CPU+memory autoscaler + PodDisruptionBudget
│   ├── monitoring.yaml                # Prometheus + Grafana + RBAC + pre-built dashboard
│   └── canary.yaml                    # Canary deployment + nginx weight-based ingress + HPA
├── .github/workflows/
│   └── ci-cd.yaml                     # 5-job pipeline: lint→test→train→docker→deploy
├── requirements.txt
├── main.py                            # CLI entrypoint for training
└── README.md
```

---

## Quick Start (Local)

### Prerequisites

- Python 3.10+
- Docker 24+
- `kubectl` (for Kubernetes deployment)

### 1. Install

```bash
git clone https://github.com/your-org/mlops-project.git
cd mlops-project

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
export MLFLOW_TRACKING_URI=mlruns
export MODEL_DIR=models
export DATA_DIR=data
export LOG_LEVEL=INFO
export RANDOM_STATE=42
```

### 3. Train

```bash
# Synthetic data (default)
python main.py

# Real CSV
python main.py --data-source data/my_dataset.csv

# Override hyperparameters
python main.py --n-estimators 300 --max-depth 15

# Skip Model Registry (dev mode)
python main.py --no-register
```

### 4. MLflow UI

```bash
mlflow ui --backend-store-uri mlruns --port 5000
# Open http://localhost:5000
```

### 5. Start API server

```bash
MODEL_STRATEGY=disk MODEL_DIR=models \
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

### 6. Test API

```bash
# Health
curl http://localhost:8000/health

# Readiness
curl http://localhost:8000/ready

# Prometheus metrics
curl http://localhost:8000/metrics

# Predict
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [{
      "feature_0": 0.5,  "feature_1": -1.2, "feature_2": 0.3,
      "feature_3": 1.1,  "feature_4": -0.5, "feature_5": 0.8,
      "feature_6": -0.2, "feature_7": 0.9,  "feature_8": -1.0,
      "feature_9": 0.4,  "feature_10": 0.1, "feature_11": -0.7,
      "feature_12": 0.6, "feature_13": -0.3,"feature_14": 0.2,
      "feature_15": 0.7, "feature_16": -0.1,"feature_17": 0.5,
      "feature_18": -0.8,"feature_19": 0.3
    }]
  }'

# Probabilities
curl -X POST http://localhost:8000/predict_proba \
  -H "Content-Type: application/json" \
  -d '{"instances": [{"feature_0": 0.5, "feature_1": -1.2}]}'
```

### 7. Drift detection

```bash
python -m src.data.drift \
  --reference data/synthetic_dataset.csv \
  --current   data/production_sample.csv \
  --output-dir reports/ \
  --mlflow
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `mlruns` | MLflow server URI or local dir |
| `MLFLOW_EXPERIMENT_NAME` | `mlops-classification` | Experiment name |
| `MODEL_REGISTRY_NAME` | `production-classifier` | Registered model name |
| `MODEL_DIR` | `models` | Directory for joblib artefacts |
| `DATA_DIR` | `data` | Directory for datasets |
| `MODEL_STRATEGY` | `disk` | `disk` or `registry` |
| `MODEL_STAGE` | `Staging` | MLflow model stage to load |
| `LOG_LEVEL` | `INFO` | Python log level |
| `RANDOM_STATE` | `42` | Global random seed |
| `TEST_SIZE` | `0.2` | Fraction of data for test split |
| `VAL_SIZE` | `0.1` | Fraction of train for val split |
| `RF_N_ESTIMATORS` | `200` | RandomForest estimators |
| `RF_MAX_DEPTH` | `10` | RandomForest max depth |
| `DRIFT_THRESHOLD` | `0.3` | Drift share triggering retraining |
| `MIN_ACCEPTABLE_F1` | `0.80` | Minimum F1 before Airflow aborts |
| `REPORTS_DIR` | `reports` | Evidently report output directory |
| `APP_ENV` | `production` | Hides Swagger UI in production |
| `PORT` | `8000` | API server port |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `ALERT_EMAIL` | `mlops@example.com` | Airflow email alert recipient |

---

## Docker

```bash
# Build
docker build -f docker/Dockerfile -t mlops-api:local .

# Run (disk strategy)
docker run --rm -p 8000:8000 \
  -v $(pwd)/models:/app/models:ro \
  -e MODEL_STRATEGY=disk \
  mlops-api:local

# Run (registry strategy)
docker run --rm -p 8000:8000 \
  -e MODEL_STRATEGY=registry \
  -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  -e MODEL_STAGE=Production \
  mlops-api:local
```

---

## Kubernetes

```bash
# 1. Namespace + services
kubectl apply -f k8s/service.yaml

# 2. ConfigMap + PVC + Deployment
kubectl apply -f k8s/deployment.yaml

# 3. Autoscaler + PodDisruptionBudget
kubectl apply -f k8s/hpa.yaml

# 4. Prometheus + Grafana stack
kubectl apply -f k8s/monitoring.yaml

# 5. Watch rollout
kubectl rollout status deployment/mlops-api -n mlops

# 6. Port-forward API
kubectl port-forward svc/mlops-api 8000:80 -n mlops

# 7. Port-forward Grafana (admin / changeme-in-production)
kubectl port-forward svc/grafana 3000:3000 -n mlops

# 8. Port-forward Prometheus
kubectl port-forward svc/prometheus 9090:9090 -n mlops
```

---

## Canary Deployment

```bash
# Deploy canary (10% traffic)
kubectl apply -f k8s/canary.yaml

# Watch both stable and canary pods
kubectl get pods -n mlops -l app=mlops-api -w

# Adjust canary traffic weight to 25%
kubectl annotate ingress mlops-api-canary-ingress -n mlops \
  nginx.ingress.kubernetes.io/canary-weight=25 --overwrite

# PROMOTE: update stable image then delete canary
kubectl set image deployment/mlops-api \
  mlops-api=your-dockerhub-user/mlops-api:canary -n mlops
kubectl delete -f k8s/canary.yaml

# ROLLBACK: simply delete canary
kubectl delete -f k8s/canary.yaml
```

---

## CI/CD — Required GitHub Secrets

| Secret | Description |
|---|---|
| `DOCKERHUB_USERNAME` | DockerHub account username |
| `DOCKERHUB_TOKEN` | DockerHub access token |
| `KUBE_CONFIG_STAGING` | Base64-encoded kubeconfig for staging cluster |

Pipeline jobs: `lint → test → train → docker → deploy-staging`

---

## Airflow

```bash
export AIRFLOW_HOME=$(pwd)/airflow
airflow db init
airflow users create \
  --username admin --password admin \
  --firstname Admin --lastname User \
  --role Admin --email admin@example.com

airflow webserver --port 8080 &
airflow scheduler &
# Open http://localhost:8080
```

Enable DAGs:
- `retrain_pipeline` — weekly retraining with F1 gate
- `drift_detection_pipeline` — daily drift check, auto-triggers retrain

---

## API Reference

### POST /predict

```json
// Request
{"instances": [{"feature_0": 0.5, "feature_1": -1.2, ...}]}

// Response
{
  "predictions": [1],
  "model": "disk",
  "request_id": "a3f9c1d2-...",
  "latency_ms": 4.231
}
```

### POST /predict_proba

```json
// Response
{
  "probabilities": [[0.12, 0.88]],
  "model": "disk",
  "request_id": "b4e2d3f1-...",
  "latency_ms": 5.102
}
```

Response headers: `X-Request-ID`, `X-Latency-Ms`

---

## Troubleshooting

**`No *.joblib model files found`** — Run `python main.py` first.

**`Model is not loaded`** — Check `MODEL_DIR` env var and ensure the artefact is accessible.

**MLflow Registry errors** — Use `--no-register` for local dev, or point `MLFLOW_TRACKING_URI` to a running server.

**Kubernetes pods `Pending`** — `model-store-pvc` needs `ReadOnlyMany` storage class. Use `emptyDir` for local clusters.

**Canary ingress not splitting traffic** — Confirm nginx-ingress controller is installed: `kubectl get ingressclass`.

**Drift report empty** — Ensure `evidently==0.4.30` is installed and reference/current DataFrames share the same column schema.
