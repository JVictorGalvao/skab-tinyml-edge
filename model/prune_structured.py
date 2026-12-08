"""Poda estruturada fisica por norma L1 de filtros + fine-tuning para o Student."""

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
PRUNABLE_LAYERS = ("enc_conv1", "enc_conv2", "bottleneck", "dec_conv1", "dec_conv2")
OUTPUT_LAYER = "dec_out"


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _format_metrics_row(label: str, m: dict) -> str:
    return (
        f"  {label:<10} | n={m['n_samples']:>5} (anom={m['n_anomalies']:>5}) | "
        f"ROC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | "
        f"F1={m['f1']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
        f"FAR/FPR={m['far']:.4f} | MAR={m['mar']:.4f} | OracleF1={m['oracle_best_f1']:.4f}"
    )


def select_filters_by_l1(
    kernel: np.ndarray, prune_ratio: float, min_filters: int = 4
) -> np.ndarray:
    """Seleciona os indices dos filtros com maior norma L1 na dimensao de saida."""
    if not 0.0 <= prune_ratio < 1.0:
        raise ValueError(f"prune_ratio deve estar em [0, 1), recebido {prune_ratio}.")

    c_out = kernel.shape[3]
    l1_norms = np.sum(np.abs(kernel), axis=(0, 1, 2))
    keep_count = int(round(c_out * (1.0 - prune_ratio)))
    if keep_count < min_filters:
        keep_count = min_filters
    if keep_count > c_out:
        keep_count = c_out

    top_indices = np.argsort(l1_norms)[-keep_count:]
    return np.sort(top_indices)


def build_pruned_student(
    base_model: keras.Model, prune_ratio: float, min_filters: int = 4
) -> tuple[keras.Model, tuple[int, ...], tuple[int, ...]]:
    """Constroi um Student fisicamente menor e copia os pesos sobreviventes."""
    original_filters = []
    pruned_filters = []
    keep_indices = {}

    for layer_name in PRUNABLE_LAYERS:
        layer = base_model.get_layer(layer_name)
        kernel, _ = layer.get_weights()
        original_filters.append(int(kernel.shape[3]))
        keep = select_filters_by_l1(kernel, prune_ratio=prune_ratio, min_filters=min_filters)
        keep_indices[layer_name] = keep
        pruned_filters.append(int(len(keep)))

    pct = int(round(prune_ratio * 100))
    pruned_model = build_student_autoencoder(
        input_shape=tuple(base_model.input_shape[1:]),
        filters=tuple(pruned_filters),
        name=f"student_pruned_{pct}",
    )

    # Copia os pesos fatiando canais de entrada (eixo 2) e canais de saida (eixo 3).
    prev_keep = None
    for layer_name in PRUNABLE_LAYERS:
        old_kernel, old_bias = base_model.get_layer(layer_name).get_weights()
        curr_keep = keep_indices[layer_name]

        if prev_keep is None:
            new_kernel = old_kernel[:, :, :, curr_keep]
        else:
            sliced_in = old_kernel[:, :, prev_keep, :]
            new_kernel = sliced_in[:, :, :, curr_keep]

        new_bias = old_bias[curr_keep]
        pruned_model.get_layer(layer_name).set_weights([new_kernel, new_bias])
        prev_keep = curr_keep

    # Camada de saida mantem os 8 sensores intactos, mas ajusta os canais vindos de dec_conv2.
    out_kernel, out_bias = base_model.get_layer(OUTPUT_LAYER).get_weights()
    new_out_kernel = out_kernel[:, :, prev_keep, :]
    pruned_model.get_layer(OUTPUT_LAYER).set_weights([new_out_kernel, out_bias])

    return pruned_model, tuple(original_filters), tuple(pruned_filters)


def prune_and_finetune(
    base_model_path: Path,
    data_path: Path,
    out_dir: Path,
    prune_ratio: float = 0.3,
    teacher_dir: Path | None = None,
    alpha: float = 0.5,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 5e-4,
    min_filters: int = 4,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Aplica poda estruturada L1 em um Student treinado e executa fine-tuning."""
    # 1. Fixar seeds e carregar dados e modelo base
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    with np.load(data_path) as data:
        X_train = data["X_train"]
        X_val = data["X_val"]
        X_test = data["X_test"]
        y_test = data["y_test"]
        test_groups = data["test_groups"]

    base_model = keras.models.load_model(base_model_path)

    # 2. Podar filtros fisicamente e medir perda na validacao antes do fine-tuning
    model, original_filters, pruned_filters = build_pruned_student(
        base_model, prune_ratio=prune_ratio, min_filters=min_filters
    )

    val_pred_before = model.predict(X_val, batch_size=256, verbose=0)
    val_loss_before_finetune = float(np.mean(reconstruction_mse(X_val, val_pred_before)))

    # 3. Montar alvo (KD ou reconstrucao pura) e fazer fine-tuning
    use_kd = teacher_dir is not None and alpha < 1.0
    if use_kd:
        teacher_model = keras.models.load_model(teacher_dir / "teacher.keras")
        teacher_pred = teacher_model.predict(X_train, batch_size=256, verbose=0)
        y_target = (alpha * X_train + (1.0 - alpha) * teacher_pred).astype(np.float32)
    else:
        y_target = X_train

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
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

    # 4. Recalibrar limiar na validacao e avaliar no teste
    val_pred = model.predict(X_val, batch_size=256, verbose=0)
    test_pred = model.predict(X_test, batch_size=256, verbose=0)

    val_scores = reconstruction_mse(X_val, val_pred)
    test_scores = reconstruction_mse(X_test, test_pred)

    threshold_p99 = calibrate_threshold(val_scores, percentile=99.0)
    threshold_p95 = calibrate_threshold(val_scores, percentile=95.0)

    eval_p99 = evaluate_with_groups(y_test, test_scores, threshold_p99, groups=test_groups)
    eval_p95 = evaluate_with_groups(y_test, test_scores, threshold_p95, groups=test_groups)
    complexity = estimate_model_complexity(model)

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

    # 5. Salvar artefatos do modelo podado
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "student_pruned.keras"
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
    history_payload["val_loss_before_finetune"] = val_loss_before_finetune
    history_payload["train_time_s"] = float(train_time_s)
    history_payload["seed"] = int(seed)
    history_payload["prune_ratio"] = float(prune_ratio)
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
        "prune_ratio": float(prune_ratio),
        "original_filters": list(original_filters),
        "pruned_filters": list(pruned_filters),
        "use_kd": bool(use_kd),
        "alpha": float(alpha),
        "keras_size_kb": keras_size_kb,
        "train_time_s": float(train_time_s),
        "epochs_ran": int(epochs_ran),
        "val_loss_before_finetune": val_loss_before_finetune,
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

    pct = int(round(prune_ratio * 100))
    print(f"\n=== Resumo Student Podado ({pct}% L1) ===")
    print(f"  Filtros: {list(original_filters)} -> {list(pruned_filters)}")
    print(
        f"  Params={complexity['params']:,} | MACs={complexity['macs']:,} | "
        f"FLOPs={complexity['flops']:,} | .keras={keras_size_kb:.2f} KB"
    )
    print(
        f"  val_loss antes={val_loss_before_finetune:.6f} -> depois={best_val_loss:.6f} | "
        f"Epocas={epochs_ran}/{epochs} | Tempo={train_time_s:.2f}s"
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
    parser = argparse.ArgumentParser(description="Poda estruturada L1 + fine-tuning.")
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=ROOT_DIR / "data" / "processed" / "warmup_100" / "skab_windows.npz",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prune-ratio", type=float, default=0.3)
    parser.add_argument("--teacher-dir", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-filters", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    prune_and_finetune(
        base_model_path=args.base_model,
        data_path=args.data_path,
        out_dir=args.out_dir,
        prune_ratio=args.prune_ratio,
        teacher_dir=args.teacher_dir,
        alpha=args.alpha,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_filters=args.min_filters,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
