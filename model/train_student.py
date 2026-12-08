"""Treinamento do Autoencoder Student (controle sem KD e com Destilacao de Conhecimento)."""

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

from model.architectures import build_student_autoencoder
from model.metrics import (
    calibrate_threshold,
    compare_scores,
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


def _parse_filters(raw: str) -> tuple[int, ...]:
    partes = raw.split(",")
    valores = []
    for p in partes:
        valores.append(int(p.strip()))
    return tuple(valores)


def train_student(
    data_path: Path,
    out_dir: Path,
    teacher_dir: Path | None = None,
    alpha: float = 0.5,
    filters: tuple[int, ...] = (16, 24, 8, 24, 16),
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Treina o Student compacto (sem KD se alpha=1.0, ou com KD combinando X e X_hat_T)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha deve estar entre 0 e 1, recebido {alpha}.")

    # 1. Fixar seeds e carregar os dados ja preparados
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    with np.load(data_path) as data:
        X_train = data["X_train"]
        X_val = data["X_val"]
        X_test = data["X_test"]
        y_test = data["y_test"]
        test_groups = data["test_groups"]

    # 2. Montar o alvo de treino:
    # Minimizar alpha*MSE(X, X_S) + (1-alpha)*MSE(X_T, X_S) tem exatamente o mesmo
    # gradiente que MSE(alpha*X + (1-alpha)*X_T, X_S).
    use_kd = teacher_dir is not None and alpha < 1.0
    if use_kd:
        teacher_model = keras.models.load_model(teacher_dir / "teacher.keras")
        teacher_pred = teacher_model.predict(X_train, batch_size=256, verbose=0)
        y_target = (alpha * X_train + (1.0 - alpha) * teacher_pred).astype(np.float32)
    else:
        y_target = X_train

    # 3. Construir Student e treinar com validacao sempre na reconstrucao real de X_val
    model = build_student_autoencoder(
        input_shape=tuple(X_train.shape[1:]),
        filters=filters,
        name="student_kd_ae" if use_kd else "student_no_kd_ae",
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5
        ),
    ]

    t0 = time.perf_counter()
    hist = model.fit(
        X_train,
        y_target,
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

    # 5. Medir fidelidade frente ao Teacher (MAE de escores e concordancia de decisoes)
    fidelity = None
    if teacher_dir is not None and (teacher_dir / "scores.npz").is_file():
        with np.load(teacher_dir / "scores.npz") as t_sc:
            t_test_scores = t_sc["test_scores"]
        t_thr = json.loads((teacher_dir / "threshold.json").read_text(encoding="utf-8"))

        t_preds_p99 = (t_test_scores > t_thr["threshold_p99"]).astype(np.int8)
        s_preds_p99 = (test_scores > threshold_p99).astype(np.int8)

        t_preds_p95 = (t_test_scores > t_thr["threshold_p95"]).astype(np.int8)
        s_preds_p95 = (test_scores > threshold_p95).astype(np.int8)

        fidelity = {
            "p99": compare_scores(t_test_scores, t_preds_p99, test_scores, s_preds_p99),
            "p95": compare_scores(t_test_scores, t_preds_p95, test_scores, s_preds_p95),
        }

    # 6. Salvar artefatos do Student em out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "student.keras"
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
    history_payload["alpha"] = float(alpha)
    history_payload["use_kd"] = bool(use_kd)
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
        "use_kd": bool(use_kd),
        "alpha": float(alpha),
        "filters": [int(f) for f in filters],
        "keras_size_kb": keras_size_kb,
        "train_time_s": float(train_time_s),
        "epochs_ran": int(epochs_ran),
        "best_val_loss": best_val_loss,
        "complexity": complexity,
        "thresholds": threshold_payload,
        "evaluation_p99": eval_p99,
        "evaluation_p95": eval_p95,
        "fidelity_vs_teacher": fidelity,
    }
    _save_json(out_dir / "metrics.json", metrics_payload)

    np.savez_compressed(
        out_dir / "scores.npz",
        val_scores=val_scores.astype(np.float64),
        test_scores=test_scores.astype(np.float64),
    )

    modo = f"KD (alpha={alpha})" if use_kd else "Sem KD (controle)"
    print(f"\n=== Resumo Student [{modo}] ===")
    print(
        f"  Filtros={list(filters)} | Params={complexity['params']:,} | "
        f"MACs={complexity['macs']:,} | FLOPs={complexity['flops']:,} | .keras={keras_size_kb:.2f} KB"
    )
    print(
        f"  Epocas={epochs_ran}/{epochs} | Tempo={train_time_s:.2f}s | Best val_loss={best_val_loss:.6f}"
    )
    if fidelity is not None:
        f99 = fidelity["p99"]
        f95 = fidelity["p95"]
        print(
            f"  Fidelidade vs Teacher -> MAE={f99['score_mae']:.6f} | "
            f"Concordancia(p99)={f99['decision_agreement'] * 100:.2f}% | "
            f"Concordancia(p95)={f95['decision_agreement'] * 100:.2f}%"
        )

    for pct_label, ev in (("p99", eval_p99), ("p95", eval_p95)):
        print(f"\n--- Avaliacao no Teste SKAB (limiar {pct_label}) ---")
        print(_format_metrics_row("OVERALL", ev["overall"]))
        for g_name, g_m in ev["by_group"].items():
            print(_format_metrics_row(g_name, g_m))

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina o Student (sem KD ou com KD).")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=ROOT_DIR / "data" / "processed" / "warmup_100" / "skab_windows.npz",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--teacher-dir", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--filters", type=str, default="16,24,8,24,16")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    train_student(
        data_path=args.data_path,
        out_dir=args.out_dir,
        teacher_dir=args.teacher_dir,
        alpha=args.alpha,
        filters=_parse_filters(args.filters),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
