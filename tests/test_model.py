"""Testes automatizados das arquiteturas, metricas e baseline Teacher."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from tensorflow import keras

from model.architectures import build_student_autoencoder, build_teacher_autoencoder
from model.metrics import (
    calibrate_threshold,
    compare_scores,
    estimate_model_complexity,
    evaluate_binary_scores,
    reconstruction_mse,
)

TEACHER_DIR = ROOT_DIR / "artifacts" / "teacher"
PROCESSED_NPZ = ROOT_DIR / "data" / "processed" / "skab_windows.npz"


def test_architectures_shapes_ops_and_scale() -> None:
    teacher = build_teacher_autoencoder()
    student = build_student_autoencoder()

    assert teacher.output_shape == (None, 32, 1, 8)
    assert student.output_shape == (None, 32, 1, 8)

    forbidden = (
        keras.layers.Conv2DTranspose,
        keras.layers.LSTM,
        keras.layers.GRU,
        keras.layers.SimpleRNN,
    )
    for model in (teacher, student):
        for layer in model.layers:
            assert not isinstance(layer, forbidden), (
                f"Camada proibida {type(layer).__name__} encontrada em {model.name}."
            )

    t_comp = estimate_model_complexity(teacher)
    s_comp = estimate_model_complexity(student)
    assert t_comp["params"] > 10 * s_comp["params"]

    pruned_student = build_student_autoencoder(filters=(8, 12, 4, 12, 8))
    assert pruned_student.output_shape == (None, 32, 1, 8)
    assert estimate_model_complexity(pruned_student)["params"] < s_comp["params"]


def test_estimate_model_complexity_exact_conv2d() -> None:
    inp = keras.Input(shape=(10, 1, 4))
    out = keras.layers.Conv2D(6, (3, 1), strides=(2, 1), padding="same")(inp)
    tiny = keras.Model(inp, out)

    comp = estimate_model_complexity(tiny)
    # Saida tem shape (None, 5, 1, 6); kernel (3, 1), C_in=4 -> MACs = 5*1*6*3*1*4 = 360.
    assert comp["macs"] == 360
    assert comp["flops"] == 720
    # Params: weights (3*1*4*6 = 72) + bias (6) = 78.
    assert comp["params"] == 78
    assert comp["trainable_params"] == 78


def test_metrics_and_score_comparison_synthetic() -> None:
    x_true = np.zeros((4, 32, 1, 8), dtype=np.float32)
    x_pred = np.zeros_like(x_true)
    x_pred[2:] = 2.0
    mse = reconstruction_mse(x_true, x_pred)
    np.testing.assert_allclose(mse, [0.0, 0.0, 4.0, 4.0], rtol=1e-6)

    thr = calibrate_threshold(np.array([0.1, 0.2, 0.3, 0.4]), percentile=50.0)
    assert np.isclose(thr, 0.25)

    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.05, 0.10, 0.90, 0.95], dtype=np.float64)
    ev = evaluate_binary_scores(y, scores, threshold=0.5)
    assert ev["roc_auc"] == 1.0
    assert ev["pr_auc"] == 1.0
    assert ev["f1"] == 1.0
    assert ev["fpr"] == 0.0
    assert ev["far"] == 0.0
    assert ev["mar"] == 0.0
    assert ev["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}

    cmp_res = compare_scores(
        scores,
        np.array([0, 0, 1, 1]),
        scores + 0.01,
        np.array([0, 0, 1, 1]),
    )
    assert np.isclose(cmp_res["score_mae"], 0.01)
    assert cmp_res["decision_agreement"] == 1.0


def test_teacher_artifacts_exist_and_reproduce_val_scores() -> None:
    for fname in ("teacher.keras", "history.json", "threshold.json", "metrics.json", "scores.npz"):
        assert (TEACHER_DIR / fname).is_file(), f"Artefato ausente: {fname}"

    metrics = json.loads((TEACHER_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["dtype"] == "float32"
    assert metrics["complexity"]["params"] > 100_000

    with np.load(PROCESSED_NPZ) as data:
        x_val_batch = data["X_val"][:32]
    with np.load(TEACHER_DIR / "scores.npz") as sc:
        saved_val_scores = sc["val_scores"][:32]

    loaded = keras.models.load_model(TEACHER_DIR / "teacher.keras")
    preds = loaded.predict(x_val_batch, batch_size=32, verbose=0)
    recomputed = reconstruction_mse(x_val_batch, preds)
    np.testing.assert_allclose(recomputed, saved_val_scores, rtol=1e-5, atol=1e-5)


def test_teacher_protocol_comparison_artifacts_exist() -> None:
    for subdir in ("teacher", "teacher_multi_regime", "teacher_warmup_100"):
        adir = ROOT_DIR / "artifacts" / subdir
        assert (adir / "metrics.json").is_file(), f"metrics.json ausente em {subdir}."
        assert (adir / "scores.npz").is_file(), f"scores.npz ausente em {subdir}."
        met = json.loads((adir / "metrics.json").read_text(encoding="utf-8"))
        assert "overall" in met["evaluation_p99"]
        assert "roc_auc" in met["evaluation_p99"]["overall"]


def test_student_and_pruned_artifacts_exist_and_shrink_complexity() -> None:
    teacher_m = json.loads((ROOT_DIR / "artifacts" / "teacher_warmup_100" / "metrics.json").read_text(encoding="utf-8"))
    no_kd_m = json.loads((ROOT_DIR / "artifacts" / "student_no_kd_warmup_100" / "metrics.json").read_text(encoding="utf-8"))
    kd_m = json.loads((ROOT_DIR / "artifacts" / "student_kd_warmup_100" / "metrics.json").read_text(encoding="utf-8"))
    p30_m = json.loads((ROOT_DIR / "artifacts" / "student_kd_pruned30_warmup_100" / "metrics.json").read_text(encoding="utf-8"))
    p50_m = json.loads((ROOT_DIR / "artifacts" / "student_kd_pruned50_warmup_100" / "metrics.json").read_text(encoding="utf-8"))

    assert (ROOT_DIR / "artifacts" / "student_no_kd_warmup_100" / "student.keras").is_file()
    assert (ROOT_DIR / "artifacts" / "student_kd_warmup_100" / "student.keras").is_file()
    assert (ROOT_DIR / "artifacts" / "student_kd_pruned30_warmup_100" / "student_pruned.keras").is_file()
    assert (ROOT_DIR / "artifacts" / "student_kd_pruned50_warmup_100" / "student_pruned.keras").is_file()

    assert kd_m["complexity"]["params"] == no_kd_m["complexity"]["params"]
    assert kd_m["complexity"]["macs"] < teacher_m["complexity"]["macs"]
    assert p30_m["complexity"]["params"] < kd_m["complexity"]["params"]
    assert p50_m["complexity"]["params"] < p30_m["complexity"]["params"]
    assert p50_m["pruned_filters"] == [8, 12, 4, 12, 8]


def test_int8_artifacts_have_valid_ops_and_low_degradation() -> None:
    for subdir in (
        "student_kd_int8_warmup_100",
        "student_kd_pruned30_int8_warmup_100",
        "student_kd_pruned50_int8_warmup_100",
    ):
        adir = ROOT_DIR / "artifacts" / subdir
        assert (adir / "model_float32.tflite").is_file()
        assert (adir / "model_int8.tflite").is_file()
        assert (adir / "metrics.json").is_file()
        assert (adir / "threshold.json").is_file()
        assert (adir / "scores.npz").is_file()

        met = json.loads((adir / "metrics.json").read_text(encoding="utf-8"))
        insp = met["tflite_inspection"]
        assert insp["has_transpose_conv"] is False
        assert insp["input_dtype"] == "int8"
        assert insp["output_dtype"] == "int8"
        assert met["sizes_bytes"]["tflite_int8"] < met["sizes_bytes"]["tflite_float32"]
        assert met["roc_auc_drop_vs_float"] <= 0.10


def test_exported_c_headers_match_tflite_binary() -> None:
    inc_dir = ROOT_DIR / "firmware" / "pico_w_skab" / "include"
    model_data_h = inc_dir / "model_data.h"
    model_params_h = inc_dir / "model_params.h"
    test_samples_h = inc_dir / "skab_test_samples.h"
    tflite_path = ROOT_DIR / "artifacts" / "student_kd_pruned50_int8_warmup_100" / "model_int8.tflite"

    assert model_data_h.is_file()
    assert model_params_h.is_file()
    assert test_samples_h.is_file()

    expected_len = tflite_path.stat().st_size
    data_txt = model_data_h.read_text(encoding="utf-8")
    hex_tokens = re.findall(r"0x[0-9a-f]{2}", data_txt)
    len_match = re.search(r"g_skab_model_data_len\s*=\s*(\d+);", data_txt)
    assert len_match is not None and int(len_match.group(1)) == expected_len
    assert len(hex_tokens) == expected_len

    params_txt = model_params_h.read_text(encoding="utf-8")
    assert "#define SKAB_WINDOW_SIZE 32" in params_txt
    assert "#define SKAB_NUM_FEATURES 8" in params_txt


def test_ablation_summary_has_all_five_seeds_and_eight_stages() -> None:
    ab_dir = ROOT_DIR / "artifacts" / "ablation_warmup_100"
    assert (ab_dir / "ablation_summary.json").is_file()
    assert (ab_dir / "ablation_summary.csv").is_file()
    assert (ab_dir / "ablation_per_seed.csv").is_file()

    payload = json.loads((ab_dir / "ablation_summary.json").read_text(encoding="utf-8"))
    assert payload["seeds"] == [2024, 2022, 2013, 2006, 1990]
    assert len(payload["summary"]) == 8
    assert len(payload["per_seed"]) == 40
    for item in payload["summary"]:
        assert item["n_seeds"] == 5
        assert item["roc_auc_mean"] > 0.6
