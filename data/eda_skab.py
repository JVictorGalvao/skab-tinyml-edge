"""Analise exploratoria rapida (EDA) do dataset SKAB."""

import json
from pathlib import Path

import pandas as pd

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


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def _sensor_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    stats = {}
    for col in FEATURE_COLS:
        values = df[col]
        stats[col] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return stats


def _group_summary(dfs: list[pd.DataFrame]) -> dict:
    df_all = pd.concat(dfs, ignore_index=True)
    has_labels = "anomaly" in df_all.columns

    if has_labels:
        cols = FEATURE_COLS + ["anomaly", "changepoint"]
        anom = int((df_all["anomaly"] == 1).sum())
        cp = int((df_all["changepoint"] == 1).sum())
    else:
        cols = FEATURE_COLS
        anom = 0
        cp = 0

    rows = int(len(df_all))
    anomaly_rate = float(anom / rows) if rows > 0 else 0.0

    return {
        "files": len(dfs),
        "rows": rows,
        "nan_count": int(df_all[cols].isna().sum().sum()),
        "anomaly_rows": anom,
        "anomaly_rate": anomaly_rate,
        "changepoint_rows": cp,
    }


def run_eda(
    skab_dir: Path = Path("data/raw/SKAB"),
    out_path: Path = Path("data/processed/eda_summary.json"),
) -> dict:
    """Executa EDA sobre todos os arquivos do SKAB e salva resumo JSON."""
    df_af = _read_csv(skab_dir / "anomaly-free" / "anomaly-free.csv")

    groups_summary = {
        "anomaly-free": _group_summary([df_af]),
    }
    all_exp_dfs = []

    for group in EXPERIMENT_GROUPS:
        group_dfs = []
        for csv_path in sorted((skab_dir / group).glob("*.csv")):
            df = _read_csv(csv_path)
            group_dfs.append(df)
            all_exp_dfs.append(df)
        groups_summary[group] = _group_summary(group_dfs)

    df_exp = pd.concat(all_exp_dfs, ignore_index=True)
    experiments_total = _group_summary([df_exp])
    experiments_total["files"] = len(all_exp_dfs)
    experiments_total["normal_rows"] = int((df_exp["anomaly"] == 0).sum())

    summary = {
        "feature_cols": FEATURE_COLS,
        "groups": groups_summary,
        "experiments_total": experiments_total,
        "sensor_stats": {
            "anomaly_free": _sensor_stats(df_af),
            "experiments_normal": _sensor_stats(df_exp[df_exp["anomaly"] == 0]),
            "experiments_anomaly": _sensor_stats(df_exp[df_exp["anomaly"] == 1]),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    res = run_eda(base / "raw" / "SKAB", base / "processed" / "eda_summary.json")
    print("=== Resumo por Grupo ===")
    print(pd.DataFrame(res["groups"]).T)
    print("\n=== Sensores: anomaly-free ===")
    print(pd.DataFrame(res["sensor_stats"]["anomaly_free"]).T.round(4))
    print("\n=== Sensores: experimentos normais (y=0) ===")
    print(pd.DataFrame(res["sensor_stats"]["experiments_normal"]).T.round(4))
