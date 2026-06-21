import os
import logging
import time
import traceback
from typing import List, Optional, Union
from contextlib import asynccontextmanager

import numpy as np
import shap
import xgboost as xgb
import joblib
import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from pydantic.types import conlist

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sleep_api")

# ---------------------------------------------------------------------------
# Model loading (fake loaders used as placeholders for real models)
# ---------------------------------------------------------------------------
MODEL_DIR = os.environ.get("MODEL_DIR", "./models")
SLEEP_STAGES = ["Wake", "N1", "N2", "N3", "REM"]


def load_cnn_lstm_model(path: str):
    """Load a CNN-LSTM Keras model. Falls back to a simple mock model."""
    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(path)
        logger.info("CNN-LSTM model loaded from %s", path)
        return model
    except Exception as exc:
        logger.warning("Could not load CNN-LSTM model: %s", exc)
        return _MockCNNLSTMModel()


def load_xgboost_model(path: str):
    """Load an XGBoost model. Falls back to a simple mock model."""
    try:
        model = xgb.Booster()
        model.load_model(path)
        logger.info("XGBoost model loaded from %s", path)
        return model
    except Exception as exc:
        logger.warning("Could not load XGBoost model: %s", exc)
        return _MockXGBoostModel()


class _MockCNNLSTMModel:
    """Mock CNN-LSTM model for demonstration."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        batch_size = x.shape[0]
        logits = np.random.randn(batch_size, len(SLEEP_STAGES))
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return probs


class _MockXGBoostModel:
    """Mock XGBoost model for demonstration."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.random.rand(x.shape[0])

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probs = np.random.rand(x.shape[0], 2)
        return probs / probs.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    cnn_path = os.path.join(MODEL_DIR, "cnn_lstm", "model.keras")
    xgb_path = os.path.join(MODEL_DIR, "xgboost", "model.json")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

    app.state.cnn_lstm_model = load_cnn_lstm_model(cnn_path)
    app.state.xgboost_model = load_xgboost_model(xgb_path)
    app.state.scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

    # SHAP background for XGBoost explainability
    app.state.shap_background = np.random.randn(20, 10).astype(np.float32)
    try:
        app.state.shap_explainer = shap.TreeExplainer(app.state.xgboost_model)
    except Exception as exc:
        logger.warning("TreeExplainer failed: %s. Using KernelExplainer.", exc)
        app.state.shap_explainer = shap.KernelExplainer(
            app.state.xgboost_model.predict, app.state.shap_background
        )

    logger.info("API startup complete. Models loaded.")
    yield
    logger.info("API shutdown.")


app = FastAPI(
    title="Sleep Stage & Multimodal Correlation API",
    description="API serving CNN-LSTM sleep stage prediction and XGBoost multimodal correlation with SHAP explanations.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error("Unhandled error [trace_id=%s]: %s\n%s", trace_id, exc, traceback.format_exc())
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "Internal server error.",
            "trace_id": trace_id,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.warning("HTTP error [trace_id=%s]: %s", trace_id, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "trace_id": trace_id,
        },
    )


# ---------------------------------------------------------------------------
# Middlewares
# ---------------------------------------------------------------------------
@app.middleware("http")
async def trace_and_log(request: Request, call_next):
    trace_id = f"{time.time():.6f}-{id(request)}"
    request.state.trace_id = trace_id
    start = time.time()
    logger.info("Request [trace_id=%s] %s %s", trace_id, request.method, request.url.path)
    response = await call_next(request)
    elapsed = time.time() - start
    logger.info(
        "Response [trace_id=%s] status=%s duration=%.3fs",
        trace_id,
        response.status_code,
        elapsed,
    )
    return response


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class SingleSleepEpoch(BaseModel):
    epoch: conlist(float, min_length=1) = Field(..., description="1-D EEG/signal epoch values")

    @validator("epoch")
    def validate_epoch(cls, v):
        if not all(isinstance(x, (int, float)) for x in v):
            raise ValueError("All epoch values must be numeric")
        return [float(x) for x in v]


class SleepPredictionRequest(BaseModel):
    data: List[SingleSleepEpoch] = Field(..., description="Batch of signal epochs")
    return_probabilities: bool = Field(True, description="Return class probabilities")

    @validator("data")
    def validate_batch_size(cls, v):
        if len(v) == 0:
            raise ValueError("Batch cannot be empty")
        if len(v) > 500:
            raise ValueError("Batch size cannot exceed 500")
        return v


class SleepPredictionResponse(BaseModel):
    predictions: List[str] = Field(..., description="Predicted sleep stage labels")
    probabilities: Optional[List[List[float]]] = Field(None, description="Class probabilities")
    model: str = Field("CNN-LSTM", description="Model identifier")


class MultimodalFeatureVector(BaseModel):
    features: conlist(float, min_length=1) = Field(..., description="Multimodal feature vector")

    @validator("features")
    def validate_features(cls, v):
        if not all(isinstance(x, (int, float)) for x in v):
            raise ValueError("All feature values must be numeric")
        return [float(x) for x in v]


class MultimodalCorrelationRequest(BaseModel):
    data: List[MultimodalFeatureVector] = Field(..., description="Batch of multimodal feature vectors")
    return_shap: bool = Field(False, description="Also return SHAP values")

    @validator("data")
    def validate_batch_size(cls, v):
        if len(v) == 0:
            raise ValueError("Batch cannot be empty")
        if len(v) > 500:
            raise ValueError("Batch size cannot exceed 500")
        return v


class MultimodalCorrelationResponse(BaseModel):
    correlation_scores: List[float] = Field(..., description="XGBoost prediction scores")
    shap_values: Optional[List[List[float]]] = Field(None, description="SHAP values per sample")
    model: str = Field("XGBoost", description="Model identifier")


class ShapExplanationRequest(BaseModel):
    data: List[MultimodalFeatureVector] = Field(..., description="Batch of multimodal feature vectors")

    @validator("data")
    def validate_batch_size(cls, v):
        if len(v) == 0:
            raise ValueError("Batch cannot be empty")
        if len(v) > 100:
            raise ValueError("Batch size cannot exceed 100 for SHAP explanations")
        return v


class ShapExplanationResponse(BaseModel):
    shap_values: List[List[float]] = Field(..., description="SHAP values per sample")
    base_value: float = Field(..., description="Expected value of the model")
    feature_names: List[str] = Field(default_factory=lambda: [f"feature_{i}" for i in range(10)])


class HealthResponse(BaseModel):
    status: str
    cnn_lstm_ready: bool
    xgboost_ready: bool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def preprocess_sleep_batch(request: SleepPredictionRequest) -> np.ndarray:
    lengths = [len(item.epoch) for item in request.data]
    if len(set(lengths)) != 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="All epochs in the batch must have the same length",
        )
    arr = np.array([item.epoch for item in request.data], dtype=np.float32)
    if arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)  # (batch, timesteps, channels)
    return arr


def preprocess_multimodal_batch(request: Union[MultimodalCorrelationRequest, ShapExplanationRequest]) -> np.ndarray:
    lengths = [len(item.features) for item in request.data]
    if len(set(lengths)) != 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="All feature vectors in the batch must have the same length",
        )
    arr = np.array([item.features for item in request.data], dtype=np.float32)
    if app.state.scaler is not None:
        try:
            arr = app.state.scaler.transform(arr)
        except Exception as exc:
            logger.warning("Scaler transform failed: %s", exc)
    return arr


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Check API and model health status."""
    cnn_ready = hasattr(app.state, "cnn_lstm_model") and app.state.cnn_lstm_model is not None
    xgb_ready = hasattr(app.state, "xgboost_model") and app.state.xgboost_model is not None
    return HealthResponse(
        status="healthy" if cnn_ready and xgb_ready else "degraded",
        cnn_lstm_ready=cnn_ready,
        xgboost_ready=xgb_ready,
    )


@app.post(
    "/predict/sleep-stages",
    response_model=SleepPredictionResponse,
    tags=["CNN-LSTM"],
    summary="Predict sleep stages from signal epochs",
)
async def predict_sleep_stages(payload: SleepPredictionRequest):
    """Predict sleep stages for a batch of EEG/signal epochs using CNN-LSTM."""
    try:
        x = preprocess_sleep_batch(payload)
        probs = app.state.cnn_lstm_model.predict(x)
        preds = [SLEEP_STAGES[int(np.argmax(p))] for p in probs]
        response = SleepPredictionResponse(
            predictions=preds,
            model="CNN-LSTM",
        )
        if payload.return_probabilities:
            response.probabilities = probs.tolist()
        return response
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error during sleep stage prediction: %s", traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(exc)}",
        )


@app.post(
    "/predict/correlation",
    response_model=MultimodalCorrelationResponse,
    tags=["XGBoost"],
    summary="Multimodal correlation scores with optional SHAP values",
)
async def predict_correlation(payload: MultimodalCorrelationRequest):
    """Compute multimodal correlation scores via XGBoost, optionally returning SHAP values."""
    try:
        x = preprocess_multimodal_batch(payload)
        scores = app.state.xgboost_model.predict(x)
        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        else:
            scores = list(scores)

        shap_values = None
        if payload.return_shap:
            shap_values = app.state.shap_explainer.shap_values(x).tolist()

        return MultimodalCorrelationResponse(
            correlation_scores=scores,
            shap_values=shap_values,
            model="XGBoost",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error during correlation prediction: %s", traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Correlation prediction failed: {str(exc)}",
        )


@app.post(
    "/explain/shap",
    response_model=ShapExplanationResponse,
    tags=["Explainability"],
    summary="Explain XGBoost predictions with SHAP values",
)
async def explain_shap(payload: ShapExplanationRequest):
    """Return SHAP values for a batch of multimodal feature vectors."""
    try:
        x = preprocess_multimodal_batch(payload)
        explainer = app.state.shap_explainer
        shap_values = explainer.shap_values(x)
        base_value = float(
            explainer.expected_value
            if not isinstance(explainer.expected_value, list)
            else explainer.expected_value[0]
        )
        n_features = x.shape[1]
        feature_names = [f"feature_{i}" for i in range(n_features)]
        return ShapExplanationResponse(
            shap_values=np.atleast_2d(shap_values).tolist(),
            base_value=base_value,
            feature_names=feature_names,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error during SHAP explanation: %s", traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"SHAP explanation failed: {str(exc)}",
        )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)