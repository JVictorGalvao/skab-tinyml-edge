"""Pre-processamento sem vazamento e janelamento causal do dataset SKAB."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from data.download_skab import SKAB_COMMIT
except ImportError:
    from download_skab import SKAB_COMMIT

FEATURE_COLS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]
EXPERIMENT_GROUPS = ("valve1", "valve2", "other")
STD_FLOOR = 1e-8
PROTOCOLS = ("anomaly_free", "multi_regime", "warmup_100")

# Selecao estratificada (~25% = 9/34 experimentos) usada na Tentativa 2 (multi_regime):
# - valve1 (vazao ~32): 4 de 16 arquivos (25%) -> 12 ineditos no teste
# - valve2 (vazao ~32): 1 de 4 arquivos (25%) -> 3 ineditos no teste
# - other regime vazao ~76.5 (1..4.csv): 2 de 4 arquivos (2.csv fica no teste por falha precoce em t=104)
# - other regime vazao ~126 (5..14.csv): 2 de 10 arquivos (20%) -> 8 ineditos no teste
# Total: 9 arquivos cedendo apenas prefixos normais ao treino/val; 25 arquivos 100% ineditos no teste.
MULTI_REGIME_TRAIN_FILES = (
    "valve1/0.csv",
    "valve1/1.csv",
    "valve1/2.csv",
    "valve1/3.csv",
    "valve2/0.csv",
    "other/1.csv",
    "other/3.csv",
    "other/5.csv",
    "other/10.csv",
)


def create_causal_windows(
    values: np.ndarray,
    window_size: int,
    stride: int = 1,
    labels: np.ndarray | None = None,
    changepoints: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Fatia uma serie (T, F) em janelas causais (N, window_size, 1, F)."""
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size e stride devem ser maiores que zero.")

    arr = np.asarray(values, dtype=np.float32)
    num_rows, num_features = arr.shape
    if num_rows < window_size:
        empty_x = np.empty((0, window_size, 1, num_features), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.int8) if labels is not None else None
        empty_cp = np.empty((0,), dtype=np.int8) if changepoints is not None else None
        return empty_x, empty_y, empty_cp

    windows_list = []
    end_indices = []
    for start in range(0, num_rows - window_size + 1, stride):
        windows_list.append(arr[start : start + window_size])
        end_indices.append(start + window_size - 1)

    windows = np.stack(windows_list, axis=0)
    # Formato (N, T, 1, F) para usar Conv2D(k, 1) compativel com CMSIS-NN no Pico.
    windows = windows.reshape(-1, window_size, 1, num_features).astype(np.float32)

    y_win = np.asarray(labels, dtype=np.int8)[end_indices] if labels is not None else None
    cp_win = (
        np.asarray(changepoints, dtype=np.int8)[end_indices]
        if changepoints is not None
        else None
    )
    return windows, y_win, cp_win


def _load_sorted_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def _iter_experiment_files(skab_dir: Path) -> list[tuple[str, str, Path]]:
    items = []
    for group in EXPERIMENT_GROUPS:
        for csv_path in sorted((skab_dir / group).glob("*.csv")):
            items.append((group, f"{group}/{csv_path.name}", csv_path))
    return items


def _window_many(
    series_list: list[np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
) -> np.ndarray:
    chunks = []
    for raw_vals in series_list:
        norm_vals = ((raw_vals - mean) / std).astype(np.float32)
        x_w, _, _ = create_causal_windows(norm_vals, window_size, stride)
        if len(x_w) > 0:
            chunks.append(x_w)
    return np.concatenate(chunks, axis=0)


def _build_test_windows(
    file_items: list[tuple[str, str, Path]],
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int,
    stride: int,
    warmup_steps: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    x_parts = []
    y_parts = []
    cp_parts = []
    group_parts = []
    file_parts = []
    warmup_anomalies_count = 0

    for group, file_rel, csv_path in file_items:
        df_exp = _load_sorted_csv(csv_path)
        raw_vals = df_exp[FEATURE_COLS].to_numpy(dtype=np.float64)
        labels = df_exp["anomaly"].to_numpy(dtype=np.int8)
        cps = df_exp["changepoint"].to_numpy(dtype=np.int8)

        if warmup_steps > 0:
            warmup_anomalies_count += int((labels[:warmup_steps] == 1).sum())
            session_mean = np.mean(raw_vals[:warmup_steps], axis=0)
            raw_vals = raw_vals[warmup_steps:]
            labels = labels[warmup_steps:]
            cps = cps[warmup_steps:]
        else:
            session_mean = mean

        norm_vals = ((raw_vals - session_mean) / std).astype(np.float32)
        x_w, y_w, cp_w = create_causal_windows(
            norm_vals, window_size=window_size, stride=stride, labels=labels, changepoints=cps
        )
        if len(x_w) == 0:
            continue

        n_w = len(x_w)
        x_parts.append(x_w)
        y_parts.append(y_w)
        cp_parts.append(cp_w)
        group_parts.append(np.full(n_w, group))
        file_parts.append(np.full(n_w, file_rel))

    return (
        np.concatenate(x_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.concatenate(cp_parts, axis=0),
        np.concatenate(group_parts, axis=0),
        np.concatenate(file_parts, axis=0),
        warmup_anomalies_count,
    )


def _save_outputs(
    target_dirs: list[Path],
    norm_payload: dict,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cp_test: np.ndarray,
    test_groups: np.ndarray,
    test_files: np.ndarray,
) -> tuple[Path, Path]:
    first_norm = None
    first_npz = None
    for folder in target_dirs:
        folder.mkdir(parents=True, exist_ok=True)
        norm_path = folder / "normalization.json"
        npz_path = folder / "skab_windows.npz"
        norm_path.write_text(json.dumps(norm_payload, indent=2), encoding="utf-8")
        np.savez_compressed(
            npz_path,
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_test=y_test,
            cp_test=cp_test,
            test_groups=test_groups,
            test_files=test_files,
        )
        if first_norm is None:
            first_norm = norm_path
            first_npz = npz_path

    normal_test = X_test[y_test == 0]
    p1, p50, p99 = np.percentile(normal_test, [1.0, 50.0, 99.0])
    anom_count = int((y_test == 1).sum())
    anom_pct = (anom_count / len(y_test)) * 100.0 if len(y_test) > 0 else 0.0

    print(f"\n=== Protocolo: {norm_payload['protocol']} ===")
    print(f"  X_train={X_train.shape} | X_val={X_val.shape} | X_test={X_test.shape}")
    print(f"  Anomalias teste: {anom_count}/{len(y_test)} ({anom_pct:.2f}%)")
    print(f"  Z-score normal teste: p1={p1:.2f}, p50={p50:.2f}, p99={p99:.2f}, max|z|={np.max(np.abs(normal_test)):.2f}")
    print(f"  Salvo em: {first_npz}")
    return first_norm, first_npz


def _prepare_anomaly_free(
    skab_dir: Path, out_dir: Path, window_size: int, stride: int, val_ratio: float
) -> tuple[Path, Path]:
    df_af = _load_sorted_csv(skab_dir / "anomaly-free" / "anomaly-free.csv")
    af_vals = df_af[FEATURE_COLS].to_numpy(dtype=np.float64)

    split_idx = int(len(af_vals) * (1.0 - val_ratio))
    train_raw = af_vals[:split_idx]
    val_raw = af_vals[split_idx:]

    mean = np.mean(train_raw, axis=0)
    std = np.maximum(np.std(train_raw, axis=0, ddof=0), STD_FLOOR)

    X_train = _window_many([train_raw], mean, std, window_size, stride)
    X_val = _window_many([val_raw], mean, std, window_size, stride)

    all_exps = _iter_experiment_files(skab_dir)
    X_test, y_test, cp_test, test_groups, test_files, _ = _build_test_windows(
        all_exps, mean, std, window_size, stride
    )

    test_rel_list = []
    for _, rel, _ in all_exps:
        test_rel_list.append(rel)

    norm_payload = {
        "protocol": "anomaly_free",
        "feature_names": FEATURE_COLS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "window_size": int(window_size),
        "stride": int(stride),
        "val_ratio": float(val_ratio),
        "train_raw_rows": int(len(train_raw)),
        "val_raw_rows": int(len(val_raw)),
        "train_files": ["anomaly-free/anomaly-free.csv"],
        "test_files": test_rel_list,
        "skab_commit": SKAB_COMMIT,
    }
    return _save_outputs(
        [out_dir / "anomaly_free", out_dir],
        norm_payload,
        X_train,
        X_val,
        X_test,
        y_test,
        cp_test,
        test_groups,
        test_files,
    )


def _prepare_multi_regime(
    skab_dir: Path, out_dir: Path, window_size: int, stride: int, val_ratio: float
) -> tuple[Path, Path]:
    df_af = _load_sorted_csv(skab_dir / "anomaly-free" / "anomaly-free.csv")
    train_series = [("anomaly-free/anomaly-free.csv", df_af[FEATURE_COLS].to_numpy(dtype=np.float64))]

    all_exps = _iter_experiment_files(skab_dir)
    exp_map = {}
    for _, rel, path in all_exps:
        exp_map[rel] = path

    for rel in MULTI_REGIME_TRAIN_FILES:
        df_exp = _load_sorted_csv(exp_map[rel])
        anom_indices = df_exp.index[df_exp["anomaly"] == 1]
        first_anom = int(anom_indices[0]) if len(anom_indices) > 0 else len(df_exp)
        prefix = df_exp.iloc[:first_anom]
        train_series.append((rel, prefix[FEATURE_COLS].to_numpy(dtype=np.float64)))

    train_parts = []
    val_parts = []
    train_files = []
    train_rows = 0
    val_rows = 0
    for rel, vals in train_series:
        split_idx = int(len(vals) * (1.0 - val_ratio))
        train_parts.append(vals[:split_idx])
        val_parts.append(vals[split_idx:])
        train_files.append(rel)
        train_rows += split_idx
        val_rows += len(vals) - split_idx

    train_concat = np.concatenate(train_parts, axis=0)
    mean = np.mean(train_concat, axis=0)
    std = np.maximum(np.std(train_concat, axis=0, ddof=0), STD_FLOOR)

    X_train = _window_many(train_parts, mean, std, window_size, stride)
    X_val = _window_many(val_parts, mean, std, window_size, stride)

    train_set = set(MULTI_REGIME_TRAIN_FILES)
    test_exps = []
    test_rel_list = []
    for item in all_exps:
        if item[1] not in train_set:
            test_exps.append(item)
            test_rel_list.append(item[1])

    X_test, y_test, cp_test, test_groups, test_files, _ = _build_test_windows(
        test_exps, mean, std, window_size, stride
    )

    norm_payload = {
        "protocol": "multi_regime",
        "feature_names": FEATURE_COLS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "window_size": int(window_size),
        "stride": int(stride),
        "val_ratio": float(val_ratio),
        "train_raw_rows": int(train_rows),
        "val_raw_rows": int(val_rows),
        "train_files": train_files,
        "test_files": test_rel_list,
        "skab_commit": SKAB_COMMIT,
    }
    return _save_outputs(
        [out_dir / "multi_regime"],
        norm_payload,
        X_train,
        X_val,
        X_test,
        y_test,
        cp_test,
        test_groups,
        test_files,
    )


def _prepare_warmup(
    skab_dir: Path, out_dir: Path, window_size: int, stride: int, warmup_steps: int
) -> tuple[Path, Path]:
    df_af = _load_sorted_csv(skab_dir / "anomaly-free" / "anomaly-free.csv")
    af_vals = df_af[FEATURE_COLS].to_numpy(dtype=np.float64)

    pseudo_sessions_total = 8
    pseudo_sessions_train = 6
    pseudo_sessions_val = 2
    chunks = np.array_split(af_vals, pseudo_sessions_total)

    train_centered = []
    val_centered = []
    train_rows = 0
    val_rows = 0
    for idx in range(len(chunks)):
        chunk = chunks[idx]
        session_mean = np.mean(chunk[:warmup_steps], axis=0)
        centered = chunk[warmup_steps:] - session_mean
        if idx < pseudo_sessions_train:
            train_centered.append(centered)
            train_rows += len(centered)
        else:
            val_centered.append(centered)
            val_rows += len(centered)

    train_concat = np.concatenate(train_centered, axis=0)
    zero_mean = np.zeros(len(FEATURE_COLS), dtype=np.float64)
    std = np.maximum(np.std(train_concat, axis=0, ddof=0), STD_FLOOR)

    X_train = _window_many(train_centered, zero_mean, std, window_size, stride)
    X_val = _window_many(val_centered, zero_mean, std, window_size, stride)

    all_exps = _iter_experiment_files(skab_dir)
    X_test, y_test, cp_test, test_groups, test_files, warmup_anoms = _build_test_windows(
        all_exps, zero_mean, std, window_size, stride, warmup_steps=warmup_steps
    )

    test_rel_list = []
    for _, rel, _ in all_exps:
        test_rel_list.append(rel)

    norm_payload = {
        "protocol": "warmup_100",
        "centering": "session_warmup_mean",
        "warmup_steps": int(warmup_steps),
        "warmup_anomalies_count": int(warmup_anoms),
        "pseudo_sessions_total": pseudo_sessions_total,
        "pseudo_sessions_train": pseudo_sessions_train,
        "pseudo_sessions_val": pseudo_sessions_val,
        "feature_names": FEATURE_COLS,
        "mean": [0.0] * len(FEATURE_COLS),
        "std": std.tolist(),
        "window_size": int(window_size),
        "stride": int(stride),
        "train_raw_rows": int(train_rows),
        "val_raw_rows": int(val_rows),
        "train_files": ["anomaly-free/anomaly-free.csv"],
        "test_files": test_rel_list,
        "skab_commit": SKAB_COMMIT,
    }
    return _save_outputs(
        [out_dir / "warmup_100"],
        norm_payload,
        X_train,
        X_val,
        X_test,
        y_test,
        cp_test,
        test_groups,
        test_files,
    )


def prepare_skab(
    raw_dir: Path,
    out_dir: Path,
    protocol: str = "all",
    window_size: int = 32,
    stride: int = 1,
    val_ratio: float = 0.2,
    warmup_steps: int = 100,
) -> dict[str, tuple[Path, Path]]:
    """Prepara um ou todos os protocolos do SKAB sem vazamento."""
    skab_dir = raw_dir / "SKAB"
    selected = PROTOCOLS if protocol == "all" else (protocol,)
    results = {}
    for proto in selected:
        if proto == "anomaly_free":
            results[proto] = _prepare_anomaly_free(skab_dir, out_dir, window_size, stride, val_ratio)
        elif proto == "multi_regime":
            results[proto] = _prepare_multi_regime(skab_dir, out_dir, window_size, stride, val_ratio)
        elif proto == "warmup_100":
            results[proto] = _prepare_warmup(skab_dir, out_dir, window_size, stride, warmup_steps)
        else:
            raise ValueError(f"Protocolo desconhecido: {proto}")
    return results


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Prepara janelas causais do SKAB.")
    parser.add_argument("--protocol", choices=("anomaly_free", "multi_regime", "warmup_100", "all"), default="all")
    args = parser.parse_args()
    prepare_skab(base / "raw", base / "processed", protocol=args.protocol)
