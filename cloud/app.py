import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import keras
import numpy as np
import psutil
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_PATH = ROOT_DIR / "artifacts" / "teacher_warmup_100" / "teacher.keras"
DEFAULT_THRESHOLD_PATH = ROOT_DIR / "artifacts" / "teacher_warmup_100" / "threshold.json"
DEFAULT_NORM_PATH = ROOT_DIR / "data" / "processed" / "warmup_100" / "normalization.json"


class PredictRequest(BaseModel):
    window: list[float] | list[list[float]]
    already_normalized: bool = True
    session_mean: list[float] | None = None
    threshold_mode: Literal["p99", "p95"] = "p99"
    device_id: str | None = None
    sample_id: int | None = None


class PredictResponse(BaseModel):
    mse: float
    is_anomaly: bool
    threshold: float
    threshold_mode: str
    inference_ms: float
    server_rss_mb: float
    device_id: str | None = None
    sample_id: int | None = None


def _get_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    rss_bytes = process.memory_info().rss
    return float(rss_bytes / (1024.0 * 1024.0))


def parse_window(
    window: list[float] | list[list[float]],
    already_normalized: bool,
    session_mean: list[float] | None,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    window_size: int = 32,
    num_features: int = 8,
) -> np.ndarray:
    """Converte a janela enviada (256 flat ou 32x8) em tensor (1, 32, 1, 8) float32."""
    expected_total = window_size * num_features
    arr = np.asarray(window, dtype=np.float32)

    if arr.ndim == 1:
        if arr.size != expected_total:
            raise HTTPException(
                status_code=422,
                detail=f"Vetor window 1D deve ter {expected_total} elementos, recebido {arr.size}.",
            )
        matrix = arr.reshape(window_size, num_features)
    elif arr.ndim == 2:
        if tuple(arr.shape) != (window_size, num_features):
            raise HTTPException(
                status_code=422,
                detail=f"Matriz window 2D deve ter formato ({window_size}, {num_features}), recebido {tuple(arr.shape)}.",
            )
        matrix = arr
    else:
        raise HTTPException(
            status_code=422,
            detail=f"window deve ser 1D ({expected_total}) ou 2D ({window_size}x{num_features}), recebido ndim={arr.ndim}.",
        )

    if not already_normalized:
        if session_mean is not None:
            mean_arr = np.asarray(session_mean, dtype=np.float32)
            if tuple(mean_arr.shape) != (num_features,):
                raise HTTPException(
                    status_code=422,
                    detail=f"session_mean deve ter {num_features} elementos, recebido {tuple(mean_arr.shape)}.",
                )
        else:
            mean_arr = norm_mean

        if not np.all(np.isfinite(mean_arr)):
            raise HTTPException(status_code=422, detail="session_mean contem valores nao finitos.")

        safe_std = np.where(norm_std > 1e-8, norm_std, 1.0).astype(np.float32)
        matrix = (matrix - mean_arr) / safe_std

    if not np.all(np.isfinite(matrix)):
        raise HTTPException(status_code=422, detail="window contem NaN ou infinito.")

    return matrix.reshape(1, window_size, 1, num_features).astype(np.float32)


def load_cloud_state() -> dict:
    """Carrega o Teacher float32, limiares e parametros de normalizacao em memoria."""
    model_path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    threshold_path = Path(os.environ.get("THRESHOLD_PATH", str(DEFAULT_THRESHOLD_PATH)))
    norm_path = Path(os.environ.get("NORM_PATH", str(DEFAULT_NORM_PATH)))

    if not model_path.is_file():
        raise FileNotFoundError(f"Modelo Teacher nao encontrado: {model_path}")
    if not threshold_path.is_file():
        raise FileNotFoundError(f"Limiares nao encontrados: {threshold_path}")
    if not norm_path.is_file():
        raise FileNotFoundError(f"Normalizacao nao encontrada: {norm_path}")

    with open(threshold_path, "r", encoding="utf-8") as f:
        thresholds = json.load(f)
    with open(norm_path, "r", encoding="utf-8") as f:
        norm_info = json.load(f)

    model = keras.models.load_model(model_path, compile=False)
    window_size = int(norm_info.get("window_size", 32))
    num_features = len(norm_info.get("feature_names", [])) or 8

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[1, window_size, 1, num_features], dtype=tf.float32)
        ]
    )
    def infer_fn(x_tensor):
        return model(x_tensor, training=False)

    # Aquecimento para evitar latencia de tracing na primeira requisicao real
    warmup_input = tf.zeros([1, window_size, 1, num_features], dtype=tf.float32)
    _ = infer_fn(warmup_input)

    return {
        "model": model,
        "infer_fn": infer_fn,
        "model_name": str(model.name),
        "model_size_kb": round(model_path.stat().st_size / 1024.0, 2),
        "protocol": str(norm_info.get("protocol", "unknown")),
        "window_size": window_size,
        "num_features": num_features,
        "threshold_p99": float(thresholds["threshold_p99"]),
        "threshold_p95": float(thresholds["threshold_p95"]),
        "norm_mean": np.asarray(norm_info["mean"], dtype=np.float32),
        "norm_std": np.asarray(norm_info["std"], dtype=np.float32),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.cloud = load_cloud_state()
    yield
    app.state.cloud = None


app = FastAPI(
    title="SKAB Teacher Anomaly Detection Cloud API",
    description="Inferencia remota do Autoencoder Teacher float32 para comparacao Nuvem vs. Borda.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    state = app.state.cloud
    return {
        "status": "ok",
        "model_name": state["model_name"],
        "dtype": "float32",
        "protocol": state["protocol"],
        "window_size": state["window_size"],
        "num_features": state["num_features"],
        "threshold_p99": state["threshold_p99"],
        "threshold_p95": state["threshold_p95"],
        "model_size_kb": state["model_size_kb"],
        "server_rss_mb": round(_get_rss_mb(), 2),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    state = app.state.cloud
    x_tensor_np = parse_window(
        window=payload.window,
        already_normalized=payload.already_normalized,
        session_mean=payload.session_mean,
        norm_mean=state["norm_mean"],
        norm_std=state["norm_std"],
        window_size=state["window_size"],
        num_features=state["num_features"],
    )

    t0 = time.perf_counter()
    x_hat = state["infer_fn"](tf.convert_to_tensor(x_tensor_np, dtype=tf.float32)).numpy()
    mse = float(np.mean((x_tensor_np - x_hat) ** 2))
    inference_ms = (time.perf_counter() - t0) * 1000.0

    if payload.threshold_mode == "p95":
        threshold = state["threshold_p95"]
    else:
        threshold = state["threshold_p99"]

    return PredictResponse(
        mse=mse,
        is_anomaly=bool(mse > threshold),
        threshold=float(threshold),
        threshold_mode=payload.threshold_mode,
        inference_ms=round(inference_ms, 4),
        server_rss_mb=round(_get_rss_mb(), 2),
        device_id=payload.device_id,
        sample_id=payload.sample_id,
    )
