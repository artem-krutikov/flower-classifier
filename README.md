# 🌸 Flower Classifier - MLOps Portfolio Exercise

A web app that classifies an uploaded flower photo into 5 classes
(daisy, dandelion, roses, sunflowers, tulips), built with a full MLOps workflow.

**Live demo (Google Cloud Run):** https://flower-web-118880417947.europe-west1.run.app

**Docker image:** [cmertenok/flower-web](https://hub.docker.com/r/cmertenok/flower-web)

**Model registry (Hugging Face):** [cmertenok/flower-classifier](https://huggingface.co/cmertenok/flower-classifier)

## Tools

| Tool | Used for |
|---|---|
| Git + GitHub | Version control of code |
| DVC | Versioning of the dataset (`data.dvc`) and the trained model (`models.dvc`) |
| Hydra | All paths, data and model parameters in `conf/config.yaml` |
| MLflow | Experiment tracking: parameters, metrics, plots and model artifacts |
| Optuna | Advanced hyperparameter tuning (Hydra sweeper plugin) |
| FastAPI | Web app with upload page and JSON API |
| pytest + flake8 | Unit tests (98% coverage) and PEP 8 checks |
| Docker + Docker Hub | Container image of the web app |
| GitHub Actions | CI/CD: lint + tests, Docker build + smoke test + push |
| Hugging Face Hub | Model registry, the Docker build downloads the model from here |
| Google Cloud Run | Cloud deployment |

## Project structure

```
flower-classifier/
├── .github/workflows/
│   ├── tests.yml               # lint + unit tests on every push
│   └── build.yml               # build, smoke test and push Docker image
├── conf/
│   ├── config.yaml             # default Hydra configuration
│   └── experiment/
│       ├── grid_search.yaml    # Hydra grid search
│       └── optuna_search.yaml  # Optuna search
├── src/flower_classifier/
│   ├── flower_data.py          # download, split, augment, load data
│   ├── flower_model.py         # build, train, evaluate, log to MLflow
│   ├── flower_evaluation.py    # plots, confusion matrix, report
│   ├── flower_predictor.py     # load model + predict one image
│   └── flower_web.py           # FastAPI web app
├── tests/                      # pytest unit tests
├── data.dvc / models.dvc       # DVC pointers to data and model
├── Dockerfile
├── requirements.txt            # training dependencies
├── requirements-test.txt       # + test tools
├── requirements-web.txt        # only what the web app needs
└── pyproject.toml
```

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-test.txt
python -m pip install -e .
```

## 1. Data

```powershell
python -m flower_classifier.flower_data
```

- The original photos are **first split** into train / validation / test (70 / 15 / 15),
  and **only then** augmented. So no copy of a validation or test photo is in the training set.
- Only the train set gets 5 extra augmented copies per photo:
  random rotation, random crop, **horizontal flip** and **contrast** (the last two were added).
- The `data/` folder is tracked with DVC (`dvc add data`, local remote).

## 2. Training and experiment tracking

```powershell
python -m mlflow ui                              # terminal 1, open http://localhost:5000
python -m flower_classifier.flower_model         # terminal 2
```

Model: MobileNetV2 (ImageNet weights, frozen) + Dense + Dropout + Dense (softmax),
with early stopping. Every run logs to MLflow:
- parameters and the full Hydra config,
- train/validation accuracy and loss per epoch, test accuracy and loss,
- plots: training curves and confusion matrix,
- classification report (precision, recall, f1 per class),
- the trained `.keras` model and class names.

Every parameter can be changed from the command line, for example:
`python -m flower_classifier.flower_model model.epochs=3`

## 3. Hyperparameter tuning

```powershell
python -m flower_classifier.flower_model +experiment=grid_search
python -m flower_classifier.flower_model +experiment=optuna_search
```

- **Grid search** (Hydra multirun): learning rate × dropout = 4 runs.
- **Optuna** (Hydra Optuna sweeper): 6 trials, learning rate (log scale), dropout and dense units
  sampled from ranges; Optuna maximises the best validation accuracy.
- Parameters are chosen on the **validation** set; the test set is only used for the final evaluation.

| Search | best val accuracy | test accuracy | dense units | dropout | learning rate |
|---|---|---|---|---|---|
| **Grid search (chosen)** | **0.896** | 0.921 | 512 | 0.2 | 0.001 |
| Optuna | 0.894 | 0.912 | 128 | 0.43 | 0.00084 |

Both searches end up very close, so the chosen parameters are close to the best.

**Final model:** test accuracy **0.907**.
Train accuracy (~99%) is higher than validation accuracy (~88%), so there is some overfitting;
dropout and early stopping (best weights restored) reduce it.

## 4. Web app

```powershell
python -m fastapi dev src\flower_classifier\flower_web.py
```

| Endpoint | Description |
|---|---|
| `GET /` | Upload page |
| `POST /result` | Prediction as an HTML page (photo + probability bars) |
| `POST /predict` | Prediction as JSON (validated with Pydantic) |
| `GET /health` | Health check |
| `GET /docs` | Automatic API documentation |

Architecture: `flower_predictor.py` (model logic) is separate from `flower_web.py` (web logic),
so the model can be replaced without changing the web app. The model is loaded only once (`lru_cache`).

## 5. Tests

```powershell
python -m flake8 src tests
python -m pytest --cov=src --cov-report=term-missing
```

23 tests, **98% coverage**. The tests use small fake photos and a tiny model,
so they run in a few seconds and also work in GitHub Actions without the real data.

## 6. Docker

```powershell
docker build -t cmertenok/flower-web .
docker run -p 8000:8000 cmertenok/flower-web
```

- Only the inference code and dependencies are in the image (no training data, no MLflow/DVC).
- The model is downloaded from the Hugging Face model registry during the build
  (`--build-arg MODEL_REPO=...` to use another model).
- The app runs as a non-root user and reads its port from `$PORT` (default 8000).

## 7. CI/CD (GitHub Actions)

- `tests.yml` — on every push: flake8 + pytest, fails if coverage < 75%.
- `build.yml` — on push to `main`: build the image, **smoke test** it (`/health` must answer),
  then push it to Docker Hub with two tags: `latest` and the commit SHA (easy rollback).
- `monitor.yml` — every day (and on demand): checks that the live site answers
  `/health` and returns a prediction for a test image.

## 8. Cloud deployment

Deployed on **Google Cloud Run** (region europe-west1):

```bash
gcloud run deploy flower-web --source . --region europe-west1 --memory 2Gi --allow-unauthenticated
```

## 9. Limitations

The model only knows 5 flower classes. Any other image (for example a burger)
is still classified as one of these flowers, but with a low confidence.