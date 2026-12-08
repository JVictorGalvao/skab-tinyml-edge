"""Treinamento e avaliacao do baseline Teacher Conv2D(k, 1) float32 no SKAB."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from tensorflow import keras

from model.architectures import build_teacher_autoencoder
from model.metrics import (
    calibrate_threshold,
    estimate_model_complexity,
    evaluate_with_groups,
    reconstruction_mse,
)

DEFAULT_SEED = 2024
DEFAULT_SEEDS = (2024, 2022, 2013, 2006, 1990)


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _format_metrics_row(label: str, m: dict) -> str:
    return (
        f"  {label:<10} | n={m['n_samples']:>5} (anom={m['n_anomalies']:>5}) | "
        f"ROC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | "
        f"F1={m['f1']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
        f"FAR/FPR={m['far']:.4f} | MAR={m['mar']:.4f} | OracleF1={m['oracle_best_f1']:.4f}"
    )


def train_teacher(
    data_path: Path,
    out_dir: Path,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Treina o Autoencoder Teacher float32 e salva todos os artefatos de baseline."""
    # 1. Fixar seeds e carregar janelas de treino, validacao e teste
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    with np.load(data_path) as data:
        X_train = data["X_train"]
        X_val = data["X_val"]
        X_test = data["X_test"]
        y_test = data["y_test"]
        test_groups = data["test_groups"]

    # 2. Montar modelo Teacher e configurar parada antecipada / reducao de LR
    model = build_teacher_autoencoder(input_shape=tuple(X_train.shape[1:]))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5
        ),
    ]

    # 3. Treinar reconstruindo X_train -> X_train (apenas dados normais)
    t0 = time.perf_counter()
    hist = model.fit(
        X_train,
        X_train,
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    train_time_s = time.perf_counter() - t0

    # 4. Calcular MSE de reconstrucao, calibrar limiar na validacao e avaliar teste
    val_pred = model.predict(X_val, batch_size=256, verbose=0)
    test_pred = model.predict(X_test, batch_size=256, verbose=0)

    val_scores = reconstruction_mse(X_val, val_pred)
    test_scores = reconstruction_mse(X_test, test_pred)

    threshold_p99 = calibrate_threshold(val_scores, percentile=99.0)
    threshold_p95 = calibrate_threshold(val_scores, percentile=95.0)

    eval_p99 = evaluate_with_groups(y_test, test_scores, threshold_p99, groups=test_groups)
    eval_p95 = evaluate_with_groups(y_test, test_scores, threshold_p95, groups=test_groups)
    complexity = estimate_model_complexity(model)

    # 5. Salvar modelo, historico, limiares, metricas e escores
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "teacher.keras"
    model.save(model_path)
    keras_size_kb = float(model_path.stat().st_size / 1024.0)

    history_payload = {}
    for key, vals in hist.history.items():
        float_vals = []
        for v in vals:
            float_vals.append(float(v))
        history_payload[key] = float_vals

    epochs_ran = len(history_payload.get("loss", []))
    val_losses = history_payload.get("val_loss", [])
    best_val_loss = float(min(val_losses)) if len(val_losses) > 0 else None

    history_payload["epochs_ran"] = int(epochs_ran)
    history_payload["best_val_loss"] = best_val_loss
    history_payload["train_time_s"] = float(train_time_s)
    history_payload["seed"] = int(seed)
    history_payload["batch_size"] = int(batch_size)
    history_payload["initial_lr"] = float(lr)
    _save_json(out_dir / "history.json", history_payload)

    threshold_payload = {
        "default_percentile": 99,
        "threshold_p99": float(threshold_p99),
        "threshold_p95": float(threshold_p95),
        "val_score_mean": float(np.mean(val_scores)),
        "val_score_std": float(np.std(val_scores)),
        "val_score_max": float(np.max(val_scores)),
    }
    _save_json(out_dir / "threshold.json", threshold_payload)

    metrics_payload = {
        "model_name": model.name,
        "dtype": "float32",
        "keras_size_kb": keras_size_kb,
        "train_time_s": float(train_time_s),
        "epochs_ran": int(epochs_ran),
        "best_val_loss": best_val_loss,
        "complexity": complexity,
        "thresholds": threshold_payload,
        "evaluation_p99": eval_p99,
        "evaluation_p95": eval_p95,
    }
    _save_json(out_dir / "metrics.json", metrics_payload)

    np.savez_compressed(
        out_dir / "scores.npz",
        val_scores=val_scores.astype(np.float64),
        test_scores=test_scores.astype(np.float64),
    )

    print("\n=== Resumo Baseline Teacher (float32) ===")
    print(
        f"  Params={complexity['params']:,} | MACs={complexity['macs']:,} | "
        f"FLOPs={complexity['flops']:,} | .keras={keras_size_kb:.2f} KB"
    )
    print(
        f"  Epocas={epochs_ran}/{epochs} | Tempo={train_time_s:.2f}s | "
        f"Best val_loss={best_val_loss:.6f}"
    )
    print(
        f"  Val scores: mean={threshold_payload['val_score_mean']:.6f} | "
        f"p95={threshold_p95:.6f} | p99={threshold_p99:.6f}"
    )

    for pct_label, ev in (("p99", eval_p99), ("p95", eval_p95)):
        print(f"\n--- Avaliacao no Teste SKAB (limiar {pct_label}) ---")
        print(_format_metrics_row("OVERALL", ev["overall"]))
        for g_name, g_m in ev["by_group"].items():
            print(_format_metrics_row(g_name, g_m))

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina o Teacher float32 no SKAB.")
    parser.add_argument(
        "--data-path", type=Path, default=ROOT_DIR / "data" / "processed" / "skab_windows.npz"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT_DIR / "artifacts" / "teacher"
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    train_teacher(
        data_path=args.data_path,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
