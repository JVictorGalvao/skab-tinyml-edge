"""Testes unitarios da API FastAPI do Teacher na nuvem."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from fastapi.testclient import TestClient

from cloud.app import app

TEACHER_DIR = ROOT_DIR / "artifacts" / "teacher_warmup_100"
DATA_DIR = ROOT_DIR / "data" / "processed" / "warmup_100"


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["dtype"] == "float32"
    assert body["protocol"] == "warmup_100"
    assert body["window_size"] == 32
    assert body["num_features"] == 8
    assert body["server_rss_mb"] > 0.0


def test_predict_flat_and_matrix_match_saved_teacher_scores() -> None:
    with np.load(DATA_DIR / "skab_windows.npz") as dat:
        x_test = dat["X_test"]
    with np.load(TEACHER_DIR / "scores.npz") as sc:
        saved_scores = sc["test_scores"]
    thresholds = json.loads((TEACHER_DIR / "threshold.json").read_text(encoding="utf-8"))
    thr_p99 = float(thresholds["threshold_p99"])

    sample_indices = [0, 500, 12000]
    with TestClient(app) as client:
        for idx in sample_indices:
            sample = x_test[idx]  # (32, 1, 8)
            flat_window = [float(v) for v in sample.reshape(-1)]
            mat_window = [[float(v) for v in row] for row in sample.reshape(32, 8)]

            resp_flat = client.post(
                "/predict",
                json={"window": flat_window, "device_id": "pytest", "sample_id": idx},
            )
            resp_mat = client.post(
                "/predict",
                json={"window": mat_window, "device_id": "pytest", "sample_id": idx},
            )

            assert resp_flat.status_code == 200
            assert resp_mat.status_code == 200

            b_flat = resp_flat.json()
            b_mat = resp_mat.json()

            assert np.isclose(b_flat["mse"], float(saved_scores[idx]), rtol=1e-4, atol=1e-4)
            assert np.isclose(b_mat["mse"], float(saved_scores[idx]), rtol=1e-4, atol=1e-4)
            assert b_flat["is_anomaly"] == (b_flat["mse"] > thr_p99)
            assert b_flat["threshold_mode"] == "p99"
            assert b_flat["inference_ms"] >= 0.0
            assert b_flat["server_rss_mb"] > 0.0


def test_predict_p95_and_raw_normalization() -> None:
    norm = json.loads((DATA_DIR / "normalization.json").read_text(encoding="utf-8"))
    norm_std = np.asarray(norm["std"], dtype=np.float32)

    with np.load(DATA_DIR / "skab_windows.npz") as dat:
        sample = dat["X_test"][10].reshape(32, 8)

    session_mean = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    raw_window = sample * norm_std + np.asarray(session_mean, dtype=np.float32)
    raw_flat = [float(v) for v in raw_window.reshape(-1)]

    with TestClient(app) as client:
        r_norm = client.post(
            "/predict",
            json={
                "window": [float(v) for v in sample.reshape(-1)],
                "already_normalized": True,
                "threshold_mode": "p95",
            },
        )
        r_raw = client.post(
            "/predict",
            json={
                "window": raw_flat,
                "already_normalized": False,
                "session_mean": session_mean,
                "threshold_mode": "p95",
            },
        )

    assert r_norm.status_code == 200
    assert r_raw.status_code == 200
    b_norm = r_norm.json()
    b_raw = r_raw.json()
    assert b_raw["threshold_mode"] == "p95"
    assert np.isclose(b_raw["mse"], b_norm["mse"], rtol=1e-4, atol=1e-4)


def test_predict_rejects_invalid_shape() -> None:
    with TestClient(app) as client:
        resp = client.post("/predict", json={"window": [0.1] * 10})
    assert resp.status_code == 422
