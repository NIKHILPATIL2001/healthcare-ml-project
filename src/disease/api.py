"""
FastAPI inference server for the Heart Disease prediction model.

Endpoints
---------
GET  /health   — liveness + model metadata (version, git_sha, loaded_at)
POST /predict  — single-patient inference with strict input validation

The model and metadata are loaded once at startup from artifacts/models/v1/
to avoid cold-start latency per request.

Security & correctness notes:
  - Input validation is enforced by Pydantic v2 at the schema layer.
  - Unknown fields are rejected with a 422 error (extra="forbid").
  - The disclaimer field in every response explicitly states this is not for
    clinical deployment.
  - No authentication is implemented here; add an API key middleware or
    OAuth2 dependency before exposing this to external traffic.
"""

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.config import MODELS_DIR
from src.disease.schema import PatientFeatures, PredictionResponse, probability_to_risk_level
from src.logger import get_logger

log = get_logger("disease.api")

# ---------------------------------------------------------------------------
# State — loaded once at startup
# ---------------------------------------------------------------------------
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artefacts at startup; release on shutdown."""
    _load_artefacts()
    yield
    _state.clear()
    log.info("API shutdown — model unloaded.")


def _load_artefacts() -> None:
    """Load model, feature names, and metadata from the versioned artefact dir."""
    model_path = MODELS_DIR / "model.joblib"
    metadata_path = MODELS_DIR / "metadata.json"
    feature_names_path = MODELS_DIR / "feature_names.json"

    if not model_path.exists():
        log.error(
            "Model not found at %s. Run 'python main.py section2' to train and save it.",
            model_path,
        )
        raise RuntimeError(f"Model file not found: {model_path}")

    _state["model"] = joblib.load(model_path)
    _state["loaded_at"] = datetime.now(timezone.utc).isoformat()

    if metadata_path.exists():
        _state["metadata"] = json.loads(metadata_path.read_text())
    else:
        _state["metadata"] = {}

    if feature_names_path.exists():
        _state["feature_names"] = json.loads(feature_names_path.read_text())
    else:
        _state["feature_names"] = {}

    log.info(
        "Model loaded — version=%s  calibration=%s  threshold=%.4f  test_auc=%.4f",
        _state["metadata"].get("version", "unknown"),
        _state["metadata"].get("calibration_method", "unknown"),
        _state["metadata"].get("test_metrics", {}).get("threshold", 0.5),
        _state["metadata"].get("test_metrics", {}).get("roc_auc", 0.0),
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Heart Disease Prediction API",
    description=(
        "Research-grade inference API for the UCI Heart Disease prediction model. "
        "**Not intended for clinical use.** All predictions carry an explicit disclaimer."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", summary="Health check and model metadata")
def health() -> dict:
    """
    Returns service health status and loaded model metadata.

    Useful for monitoring, canary checks, and confirming which model version
    is serving traffic.
    """
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    meta = _state.get("metadata", {})
    return {
        "status": "ok",
        "model_version": meta.get("version", "unknown"),
        "model_class": meta.get("model_class", "unknown"),
        "calibration_method": meta.get("calibration_method", "unknown"),
        "git_sha": meta.get("git_sha", "unknown"),
        "test_roc_auc": meta.get("test_metrics", {}).get("roc_auc"),
        "loaded_at": _state.get("loaded_at"),
    }


@app.post("/predict", response_model=PredictionResponse, summary="Predict heart disease risk")
def predict(patient: PatientFeatures) -> PredictionResponse:
    """
    Predict heart disease probability for a single patient.

    Input is validated against the PatientFeatures schema (physiological ranges
    + categorical constraints). Returns a calibrated probability, binary
    prediction at the trained threshold, risk level, and a mandatory disclaimer.
    """
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    model = _state["model"]
    meta = _state.get("metadata", {})
    threshold = meta.get("test_metrics", {}).get("threshold", 0.5)

    # Convert input to DataFrame matching the training feature order
    input_dict = patient.model_dump()
    log.debug("Predict input: %s", input_dict)
    df = pd.DataFrame([input_dict])

    try:
        proba = float(model.predict_proba(df)[0, 1])
    except Exception as exc:
        log.error("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

    prediction = int(proba >= threshold)
    risk_level = probability_to_risk_level(proba)

    log.info(
        "Prediction — prob=%.4f  pred=%d  risk=%s  (threshold=%.3f)",
        proba, prediction, risk_level, threshold,
    )

    return PredictionResponse(
        probability=round(proba, 4),
        prediction=prediction,
        risk_level=risk_level,
        model_version=meta.get("version", "v1"),
        calibration_method=meta.get("calibration_method", "unknown"),
    )
