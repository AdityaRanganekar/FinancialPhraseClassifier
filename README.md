# Financial Phrase Classifier

Production-hardened financial sentiment classification service powered by fine-tuned [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert), Hugging Face Datasets, FastAPI, MLflow, Docker, and AWS CI/CD.

Classifies financial headlines, market commentary, and news snippets into **bearish** (`0`), **bullish** (`1`), or **neutral** (`2`), backed by an offline behavioral `pytest` suite, `lifespan`-cached CPU inference, and automated ECR + Elastic Beanstalk deployment.

---

## Architecture

```mermaid
flowchart TD
    subgraph Training["Offline GPU Fine-Tuning & Batch Evaluation"]
        HF[("Hugging Face Hub<br/>zeroshot/twitter-financial-news-sentiment")] --> S1["Stage 1: DataIngestion<br/>src/components/data_ingestion.py"]
        S1 --> S2["Stage 2: DataTransformation<br/>src/components/data_transformation.py"]
        S2 -.->|"Bypassed in main.py<br/>(2-step CPU smoke check)"| S3["Stage 3: ModelTrainer<br/>src/components/model_trainer.py"]
        NB["Colab T4 GPU Training<br/>research/financialphraser.ipynb"] -->|"3-epoch FinBERT weights"| S3Store[("Amazon S3<br/>s3://$S3_BUCKET_NAME/finbert-model/")]
        M[("artifacts/model_trainer/<br/>finbert-model (419 MiB)")] --> S4["Stage 4: ModelEvaluation<br/>src/components/model_evaluation.py"]
        S2 --> S4
        S4 --> MJ["artifacts/model_evaluation/metrics.json"]
        S4 -->|"Remote only if MLFLOW_TRACKING_URI<br/>uses http/https/databricks"| MLF[("MLflow / DagsHub Registry<br/>FinBERT_Sentiment_Model")]
    end

    subgraph CICD["GitHub Actions CI/CD (.github/workflows/main.yml)"]
        PUSH["Push to main<br/>(ignores README.md, research/**)"] --> CI["CI Job: flake8 + pytest tests/ -v"]
        CI --> CD["CD Job: aws s3 sync weights<br/>docker build -> ECR -> Elastic Beanstalk"]
        S3Store --> CD
    end

    subgraph Serving["FastAPI Service (app.py -> Uvicorn :8000)"]
        LIFE["lifespan startup<br/>Preload PredictionPipeline once"] --> STATE["app.state.predictor"]
        REQ["POST /predict<br/>(1..2000 chars, non-blank)"] --> THREAD["Threadpool handler (def)<br/>truncation=True, max_length=512"]
        STATE --> THREAD
        THREAD --> RESP["JSON: text, sentiment, confidence"]
        HEALTH["GET /health"] --> STATE
        TRAIN["POST /train (X-API-Key)<br/>BackgroundTasks"] -->|"Runs main.py & reloads predictor"| STATE
    end
```

### Pipeline Stages (`main.py`)

Running `python main.py` executes three active stages sequentially:

1. **Stage 1 — Data Ingestion** ([`src/components/data_ingestion.py`](src/components/data_ingestion.py)): Downloads `zeroshot/twitter-financial-news-sentiment` (`9,543` train / `2,388` validation examples) from the Hugging Face Hub and persists it as an Arrow `DatasetDict` under `artifacts/data_ingestion/financial_dataset` (skips download if the directory already exists).
2. **Stage 2 — Data Transformation** ([`src/components/data_transformation.py`](src/components/data_transformation.py)): Tokenizes the `text` column in batches with the `ProsusAI/finbert` WordPiece tokenizer (`truncation=True`, `max_length=512`), saving `artifacts/data_transformation/finbert_dataset`. Dynamic batch padding is deferred to `DataCollatorWithPadding` at training/evaluation time.
3. **Stage 3 — Model Trainer (Intentionally Bypassed)** ([`src/components/model_trainer.py`](src/components/model_trainer.py)): Commented out in [`main.py`](main.py). Because local CPU execution is hardware-constrained, `ModelTrainer.train()` is implemented only as a 2-step, 10-sample CPU smoke check (`per_device_train_batch_size=2`, `max_steps=2`, `save_strategy="no"`, `use_cpu=True`). Production weights were fine-tuned across 3 epochs on a Colab T4 GPU in [`research/financialphraser.ipynb`](research/financialphraser.ipynb) and synced from S3 into `artifacts/model_trainer/finbert-model`.
4. **Stage 4 — Model Evaluation** ([`src/components/model_evaluation.py`](src/components/model_evaluation.py)): Evaluates `artifacts/model_trainer/finbert-model` against all `2,388` validation examples on CPU (`per_device_eval_batch_size=16`), computes accuracy and macro F1, saves `artifacts/model_evaluation/metrics.json`, and logs params/metrics/model to MLflow (registering `FinBERT_Sentiment_Model` only when `MLFLOW_TRACKING_URI` is set with an `http`, `https`, or `databricks` scheme).

---

## Model Performance & Metrics Reconciliation

Both the Colab GPU training progression ([`research/financialphraser.ipynb`](research/financialphraser.ipynb)) and the locally evaluated deployed model artifact (`artifacts/model_evaluation/metrics.json`) are reported transparently below (`N = 2,388` validation samples across `347` bearish, `475` bullish, and `1,566` neutral examples):

| Source / Checkpoint | Validation Loss | Accuracy | Macro F1 | Notes |
| --- | ---: | ---: | ---: | --- |
| Colab Notebook — Epoch 1 (step `597`) | `0.3886` | `85.34%` (`0.8534`) | `0.8075` | Lowest validation loss; restored by `load_best_model_at_end=True` in notebook cell outputs |
| Colab Notebook — Epoch 2 (step `1194`) | `0.3970` | `87.77%` (`0.8777`) | `0.8390` | Peak validation macro F1 during Colab run |
| Colab Notebook — Epoch 3 (step `1791`) | `0.4596` | `87.77%` (`0.8777`) | `0.8386` | Final Colab training epoch (`368.9 s` total T4 GPU train runtime) |
| **Deployed On-Disk Artifact (`metrics.json`)** | — | **`87.81%` (`0.8781`)** | **`0.8384`** | **Evaluated locally by `ModelEvaluation` on `artifacts/model_trainer/finbert-model`** |

Per-class metrics from the Epoch-1 restored Colab confusion matrix (`N = 2,388`):

| Sentiment Class | Support | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: | ---: |
| `bearish` (`0`) | `347` | `0.63` | `0.87` | `0.73` |
| `bullish` (`1`) | `475` | `0.83` | `0.74` | `0.79` |
| `neutral` (`2`) | `1,566` | `0.93` | `0.88` | `0.91` |

### Verified Local Smoke Predictions (On-Disk Artifact)

Observed directly via `TestClient(app)` against `artifacts/model_trainer/finbert-model`:

| Sample Input | Predicted Sentiment | Confidence |
| --- | --- | ---: |
| `"Operating margins expanded by 120 bps due to aggressive supply chain restructuring."` | `bearish` | `0.8210` (`0.821`) |
| `"The company reported a massive 25% surge in Q3 revenue, easily beating all analyst expectations."` | `bullish` | `0.9724` |
| `"The quarterly board meeting is scheduled for Tuesday at 10 a.m."` | `neutral` | `0.9961` |

*(Note: In the earlier Epoch-1 restored Colab notebook cell, the first sample returned `bearish` with confidence `0.9221`.)*

---

## Quick Start

### 1. Local Setup

Python `3.12` is used across local development, Docker, and CI.

```bash
git clone https://github.com/AdityaRanganekar/FinancialPhraseClassifier.git
cd FinancialPhraseClassifier
python3.12 -m venv venv
source venv/bin/activate
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

### 2. Run Data Prep & Model Evaluation Pipeline

```bash
python main.py
```

Ensure the fine-tuned model weights exist at `artifacts/model_trainer/finbert-model/`. To retrain from scratch on GPU, run [`research/financialphraser.ipynb`](research/financialphraser.ipynb).

### 3. Start the FastAPI Service

```bash
python app.py
```

The API listens on `http://localhost:8000` with interactive Swagger documentation at [`http://localhost:8000/docs`](http://localhost:8000/docs).

### 4. Docker

```bash
docker build -t financial-phrase-classifier .
docker run --rm -p 8000:8000 financial-phrase-classifier
```

[`Dockerfile`](Dockerfile) installs CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) and bakes `artifacts/model_trainer/finbert-model/` into the container while excluding `tests/`, `research/`, `logs/`, and intermediate datasets via [`.dockerignore`](.dockerignore).

---

## API Reference

| Method | Endpoint | Auth | Behavior |
| --- | --- | --- | --- |
| `GET` | `/` | Public | Returns JSON service status (`{"message": "Financial Sentiment API is running. Visit /docs for the Swagger UI."}`) |
| `GET` | `/health` | Public | Readiness check returning `{"status": "ok", "model_loaded": bool}` |
| `POST` | `/predict` | Public | Validates `text` (`1..2000` chars, non-whitespace), truncates at `512` BERT tokens, returns `text`, `sentiment`, and `confidence` rounded to 4 decimals (`503` if model unloaded, `422` on invalid input, sanitized `500` on inference error) |
| `POST` | `/train` | Optional `X-API-Key` | Verifies `X-API-Key` with `hmac.compare_digest` when `TRAIN_API_KEY` is set (`401` otherwise), schedules `main.py` in `BackgroundTasks`, and reloads `app.state.predictor` (`GET /train` returns `405`) |

### `curl` Examples

```bash
# Readiness check
curl -s http://localhost:8000/health
# {"status":"ok","model_loaded":true}

# Predict sentiment
curl -s -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"The company reported a massive 25% surge in Q3 revenue, easily beating all analyst expectations."}'
# {"text":"The company reported a massive 25% surge in Q3 revenue, easily beating all analyst expectations.","sentiment":"bullish","confidence":0.9724}

# Trigger background pipeline (when TRAIN_API_KEY is configured)
curl -s -X POST "http://localhost:8000/train" \
  -H "X-API-Key: <your-train-api-key>"
# {"message":"Pipeline execution scheduled in the background."}
```

---

## Configuration & Environment Variables

| Variable | Scope | Default | Purpose |
| --- | --- | --- | --- |
| `MLFLOW_TRACKING_URI` | Runtime (`main.py`) | `""` (local) | Remote MLflow/DagsHub tracking & registry URI (`http`, `https`, or `databricks` scheme registers `FinBERT_Sentiment_Model`; unset skips remote registration) |
| `TRAIN_API_KEY` | Runtime (`app.py`) | `""` (disabled) | Required `X-API-Key` secret for `POST /train` when set |
| `ALLOWED_ORIGINS` | Runtime (`app.py`) | `http://localhost:8000,http://localhost:5173` | Comma-separated CORS origins (`allow_credentials` disabled automatically if `*` is present) |
| `ENABLE_FILE_LOGGING` | Runtime (`logger.py`) | Unset (`false`) | Set to `1`, `true`, or `yes` to additionally write `logs/YYYY_MM_DD_HH_MM_SS.log` alongside stdout |
| `AWS_ACCESS_KEY_ID` | GitHub Actions Secret | — | IAM key for S3 model sync, ECR push, and Elastic Beanstalk deploy |
| `AWS_SECRET_ACCESS_KEY` | GitHub Actions Secret | — | IAM secret key for AWS CI/CD steps |
| `AWS_REGION` | GitHub Actions Secret | — | Target AWS region |
| `S3_BUCKET_NAME` | GitHub Actions Secret | — | S3 bucket hosting `finbert-model/` weights |
| `ECR_REPOSITORY_NAME` | GitHub Actions Secret | — | Amazon ECR repository name |
| `EB_APP_NAME` | GitHub Actions Secret | — | AWS Elastic Beanstalk application name |
| `EB_ENV_NAME` | GitHub Actions Secret | — | AWS Elastic Beanstalk environment name |

Hyperparameters and artifact paths are managed in [`params.yaml`](params.yaml) and [`config/config.yaml`](config/config.yaml).

---

## Testing & Code Quality

The repository ships a zero-network offline behavioral test suite under [`tests/`](tests/) configured via [`pytest.ini`](pytest.ini) (mocking model weights, Hugging Face datasets, and MLflow calls so CI completes in seconds without downloading the 419 MiB model):

```bash
flake8 src tests app.py main.py --count --select=E9,F63,F7,F82 --show-source --statistics
pytest tests/ -v
```

- [`tests/test_api.py`](tests/test_api.py): `GET /`, `GET /health`, singleton `lifespan` model preloading, `503` unloaded handling, `1..2000` / whitespace `422` validation, sanitized `500` errors, `POST /train` `X-API-Key` auth + `BackgroundTasks` + `405` on `GET /train`, and CORS origin enforcement.
- [`tests/test_prediction_and_eval.py`](tests/test_prediction_and_eval.py): Explicit `truncation=True, max_length=512` forwarding in `PredictionPipeline.predict()`, metric calculation accuracy, and MLflow local SQLite vs. remote registry gating.
- [`tests/test_utils_and_exception.py`](tests/test_utils_and_exception.py): `PhraserException` active-traceback and no-traceback safety, YAML/JSON utilities, and stdout-only default logging without `logs/` pollution.

---

## Tech Stack

- **ML & NLP:** PyTorch (CPU wheel in Docker), Hugging Face `transformers`, `datasets`, `evaluate`, `accelerate`, `scikit-learn`, `numpy`, `pandas`
- **Serving & Validation:** FastAPI, Uvicorn, Pydantic v2, Starlette `CORSMiddleware`
- **Config & Tracking:** MLflow (DagsHub remote registry), `PyYAML`, `python-box`, `ensure`
- **Packaging & Deployment:** Docker (`python:3.12-slim`), GitHub Actions (`flake8` + `pytest` CI, S3 + Amazon ECR + AWS Elastic Beanstalk CD)

---

## Project Structure

```text
.
├── app.py                              # FastAPI inference & background pipeline service
├── main.py                             # Sequential pipeline runner (Stages 1, 2, 4)
├── config/config.yaml                  # Artifact paths, HF dataset, and model checkpoint config
├── params.yaml                         # Reference Colab training hyperparameters
├── requirements.txt                    # Production Python dependencies (compatible ranges)
├── setup.py                            # Setuptools package metadata
├── pytest.ini                          # Pytest rootpath and test discovery config
├── Dockerfile                          # CPU-only Python 3.12 container definition
├── .dockerignore                       # Excludes dev/raw artifacts while retaining finbert-model
├── .gitignore                          # Excludes env files, artifacts, logs, caches, dossiers
├── .github/workflows/main.yml          # CI (flake8 + pytest) & CD (S3 -> ECR -> Elastic Beanstalk)
├── src/
│   ├── components/
│   │   ├── data_ingestion.py           # Hugging Face dataset downloader
│   │   ├── data_transformation.py      # Batch FinBERT WordPiece tokenizer
│   │   ├── model_trainer.py            # 2-step CPU smoke trainer (bypassed in main.py)
│   │   └── model_evaluation.py         # Validation evaluation + MLflow tracking/registry
│   ├── pipeline/prediction.py          # Fine-tuned FinBERT pipeline wrapper (512-token truncation)
│   ├── config/__init__.py              # ConfigurationManager (YAML + env -> dataclasses)
│   ├── entity/__init__.py              # Stage configuration dataclasses
│   ├── constants/__init__.py           # Config/params file paths
│   ├── logger/logger.py                # Stdout-first FinBERTLogger (+ optional file handler)
│   ├── exception/exception.py          # PhraserException with safe traceback extraction
│   └── utils/common.py                 # Runtime-checked YAML/JSON helpers
├── tests/                              # Offline behavioral test suite (12 tests)
├── research/                           # Stage prototypes & Colab T4 training notebook
└── LICENSE                             # GNU GPLv3
```

---

## License

Released under the GNU General Public License v3.0. See [`LICENSE`](LICENSE).
