"""Testes automatizados do pipeline de dados do SKAB (todos os protocolos)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

from data.prepare_skab import (
    EXPERIMENT_GROUPS,
    FEATURE_COLS,
    MULTI_REGIME_TRAIN_FILES,
    PROTOCOLS,
    create_causal_windows,
)

RAW_SKAB_DIR = ROOT_DIR / "data" / "raw" / "SKAB"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def test_all_protocols_artifacts_shapes_and_finite_values() -> None:
    for proto in PROTOCOLS:
        pdir = PROCESSED_DIR / proto
        norm_path = pdir / "normalization.json"
        npz_path = pdir / "skab_windows.npz"
        assert norm_path.is_file(), f"normalization.json ausente em {proto}."
        assert npz_path.is_file(), f"skab_windows.npz ausente em {proto}."

        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        assert norm["protocol"] == proto
        assert norm["feature_names"] == FEATURE_COLS
        assert len(norm["mean"]) == 8
        assert len(norm["std"]) == 8

        with np.load(npz_path) as data:
            for key in (
                "X_train",
                "X_val",
                "X_test",
                "y_test",
                "cp_test",
                "test_groups",
                "test_files",
            ):
                assert key in data, f"Array ausente ({key}) em {proto}."

            for split in ("X_train", "X_val", "X_test"):
                arr = data[split]
                assert arr.ndim == 4
                assert arr.shape[1:] == (32, 1, 8)
                assert arr.dtype == np.float32
                assert np.all(np.isfinite(arr)), f"Valores nao finitos em {proto}/{split}."

            assert len(data["y_test"]) == len(data["X_test"])
            assert len(data["cp_test"]) == len(data["X_test"])
            assert len(data["test_groups"]) == len(data["X_test"])
            assert len(data["test_files"]) == len(data["X_test"])


def test_normalization_computed_only_on_train_raw_anomaly_free() -> None:
    norm = json.loads(
        (PROCESSED_DIR / "anomaly_free" / "normalization.json").read_text(encoding="utf-8")
    )
    af_path = RAW_SKAB_DIR / "anomaly-free" / "anomaly-free.csv"
    df_af = pd.read_csv(af_path, sep=";")
    df_af["datetime"] = pd.to_datetime(df_af["datetime"])
    df_af = df_af.sort_values("datetime").reset_index(drop=True)

    split_idx = norm["train_raw_rows"]
    assert split_idx + norm["val_raw_rows"] == len(df_af)

    train_raw = df_af[FEATURE_COLS].to_numpy(dtype=np.float64)[:split_idx]
    expected_mean = np.mean(train_raw, axis=0)
    expected_std = np.maximum(np.std(train_raw, axis=0, ddof=0), 1e-8)

    np.testing.assert_allclose(norm["mean"], expected_mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(norm["std"], expected_std, rtol=1e-12, atol=1e-12)


def test_multi_regime_disjoint_files_and_train_only_stats() -> None:
    pdir = PROCESSED_DIR / "multi_regime"
    norm = json.loads((pdir / "normalization.json").read_text(encoding="utf-8"))
    train_files = set(norm["train_files"])
    test_files = set(norm["test_files"])

    assert train_files.isdisjoint(test_files), "Vazamento entre arquivos de treino e teste!"
    assert len(test_files) == 25
    assert set(MULTI_REGIME_TRAIN_FILES).issubset(train_files)

    with np.load(pdir / "skab_windows.npz") as data:
        unique_npz_test = set(str(f) for f in data["test_files"])
        assert unique_npz_test == test_files

    # Recalcula media/desvio apenas sobre os 80% iniciais dos prefixos normais de treino.
    train_parts = []
    af_df = pd.read_csv(RAW_SKAB_DIR / "anomaly-free" / "anomaly-free.csv", sep=";")
    af_df["datetime"] = pd.to_datetime(af_df["datetime"])
    af_df = af_df.sort_values("datetime").reset_index(drop=True)
    af_vals = af_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    train_parts.append(af_vals[: int(len(af_vals) * 0.8)])

    for rel in MULTI_REGIME_TRAIN_FILES:
        df_e = pd.read_csv(RAW_SKAB_DIR / rel, sep=";")
        df_e["datetime"] = pd.to_datetime(df_e["datetime"])
        df_e = df_e.sort_values("datetime").reset_index(drop=True)
        first_a = int(df_e.index[df_e["anomaly"] == 1][0])
        pref = df_e.iloc[:first_a][FEATURE_COLS].to_numpy(dtype=np.float64)
        train_parts.append(pref[: int(len(pref) * 0.8)])

    train_concat = np.concatenate(train_parts, axis=0)
    np.testing.assert_allclose(norm["mean"], train_concat.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        norm["std"], np.maximum(train_concat.std(axis=0, ddof=0), 1e-8), rtol=1e-12, atol=1e-12
    )


def test_warmup_100_has_zero_warmup_anomalies_and_exact_counts() -> None:
    pdir = PROCESSED_DIR / "warmup_100"
    norm = json.loads((pdir / "normalization.json").read_text(encoding="utf-8"))
    assert norm["warmup_steps"] == 100
    assert norm["warmup_anomalies_count"] == 0
    assert norm["mean"] == [0.0] * 8

    expected_windows = 0
    for group in EXPERIMENT_GROUPS:
        for csv_path in sorted((RAW_SKAB_DIR / group).glob("*.csv")):
            df = pd.read_csv(csv_path, sep=";")
            assert (df["anomaly"].iloc[:100] == 0).all(), f"Anomalia no warmup de {csv_path}"
            expected_windows += len(df) - 100 - 32 + 1

    with np.load(pdir / "skab_windows.npz") as data:
        assert len(data["X_test"]) == expected_windows


def test_test_windows_never_cross_file_boundaries() -> None:
    expected_windows = 0
    for group in EXPERIMENT_GROUPS:
        for csv_path in sorted((RAW_SKAB_DIR / group).glob("*.csv")):
            df = pd.read_csv(csv_path, sep=";")
            if len(df) >= 32:
                expected_windows += len(df) - 32 + 1

    with np.load(PROCESSED_DIR / "anomaly_free" / "skab_windows.npz") as data:
        assert len(data["X_test"]) == expected_windows


def test_create_causal_windows_uses_last_timestamp_label() -> None:
    T, F = 40, 8
    values = np.arange(T * F, dtype=np.float32).reshape(T, F)
    labels = np.zeros(T, dtype=np.int8)
    labels[31] = 1
    cps = np.zeros(T, dtype=np.int8)
    cps[32] = 1

    x_w, y_w, cp_w = create_causal_windows(
        values, window_size=32, stride=1, labels=labels, changepoints=cps
    )
    assert x_w.shape == (T - 32 + 1, 32, 1, F)
    assert y_w is not None and cp_w is not None
    assert y_w[0] == 1
    assert y_w[1] == 0
    assert cp_w[0] == 0
    assert cp_w[1] == 1

    x_empty, y_empty, _ = create_causal_windows(values[:10], window_size=32, labels=labels[:10])
    assert x_empty.shape == (0, 32, 1, F)
    assert y_empty is not None and y_empty.shape == (0,)


def test_context_file_is_gitignored() -> None:
    if shutil.which("git") and (ROOT_DIR / ".git").exists():
        res = subprocess.run(
            ["git", "check-ignore", "-q", "docs/CONTEXTO_PROJETO.md"],
            cwd=ROOT_DIR,
            check=False,
        )
        assert res.returncode == 0, "docs/CONTEXTO_PROJETO.md deve estar no .gitignore."
    else:
        gitignore_lines = [
            line.strip() for line in (ROOT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
        ]
        assert "docs/CONTEXTO_PROJETO.md" in gitignore_lines
