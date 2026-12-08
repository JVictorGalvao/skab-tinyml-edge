"""Metricas de deteccao de anomalias, comparacao Nuvem vs Borda e complexidade."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from tensorflow import keras


def reconstruction_mse(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    """Calcula o Erro Quadratico Medio (MSE) por janela em float64."""
    true_f64 = np.asarray(x_true, dtype=np.float64)
    pred_f64 = np.asarray(x_pred, dtype=np.float64)
    axes = tuple(range(1, true_f64.ndim))
    return np.mean((true_f64 - pred_f64) ** 2, axis=axes)


def calibrate_threshold(val_scores: np.ndarray, percentile: float = 99.0) -> float:
    """Calibra o limiar de anomalia a partir de um percentil da validacao normal."""
    scores_f64 = np.asarray(val_scores, dtype=np.float64)
    return float(np.percentile(scores_f64, percentile))


def evaluate_binary_scores(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict:
    """Calcula metricas de deteccao binaria + melhor F1 oraculo para diagnostico."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)
    preds = (s_arr > float(threshold)).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    mar = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_arr, s_arr))
    pr_auc = float(average_precision_score(y_arr, s_arr))

    # Diagnostico: melhor F1 possivel na curva Precision-Recall.
    pr_prec, pr_rec, pr_thr = precision_recall_curve(y_arr, s_arr)
    prec_t = pr_prec[:-1]
    rec_t = pr_rec[:-1]
    denom = prec_t + rec_t
    f1_curve = np.where(denom > 0.0, 2.0 * prec_t * rec_t / np.maximum(denom, 1e-12), 0.0)

    if len(f1_curve) > 0:
        best_idx = int(np.argmax(f1_curve))
        oracle_best_f1 = float(f1_curve[best_idx])
        oracle_threshold = float(pr_thr[best_idx])
    else:
        oracle_best_f1 = f1
        oracle_threshold = float(threshold)

    return {
        "n_samples": int(len(y_arr)),
        "n_anomalies": int((y_arr == 1).sum()),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold": float(threshold),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "far": fpr,
        "mar": mar,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "oracle_best_f1": oracle_best_f1,
        "oracle_threshold": oracle_threshold,
    }


def evaluate_with_groups(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    groups: np.ndarray | None = None,
) -> dict:
    """Avalia metricas globalmente e por grupo (valve1, valve2, other)."""
    result = {
        "overall": evaluate_binary_scores(y_true, scores, threshold),
        "by_group": {},
    }
    if groups is not None:
        groups_arr = np.asarray(groups)
        for group_name in sorted(np.unique(groups_arr)):
            mask = groups_arr == group_name
            result["by_group"][str(group_name)] = evaluate_binary_scores(
                y_true[mask], scores[mask], threshold
            )
    return result


def compare_scores(
    ref_scores: np.ndarray,
    ref_preds: np.ndarray,
    opt_scores: np.ndarray,
    opt_preds: np.ndarray,
) -> dict:
    """Compara fidelidade entre escores e decisoes de dois modelos (ex.: Nuvem vs Borda)."""
    r_s = np.asarray(ref_scores, dtype=np.float64)
    o_s = np.asarray(opt_scores, dtype=np.float64)
    r_p = np.asarray(ref_preds, dtype=np.int8)
    o_p = np.asarray(opt_preds, dtype=np.int8)

    diff = r_s - o_s
    return {
        "score_mae": float(np.mean(np.abs(diff))),
        "score_rmse": float(np.sqrt(np.mean(diff**2))),
        "decision_agreement": float(np.mean(r_p == o_p)),
    }


def _layer_io_shapes(layer: keras.layers.Layer) -> tuple[tuple, tuple]:
    """Extrai (input_shape, output_shape) de forma compativel com Keras 3."""
    in_shape = getattr(layer.input, "shape", None)
    out_shape = getattr(layer.output, "shape", None)
    if in_shape is None:
        in_shape = getattr(layer, "input_shape", None)
    if out_shape is None:
        out_shape = getattr(layer, "output_shape", None)
    return tuple(in_shape), tuple(out_shape)


def estimate_model_complexity(model: keras.Model) -> dict:
    """Calcula total de parametros, MACs e FLOPs (2 * MACs) por inferencia."""
    macs = 0
    for layer in model.layers:
        if isinstance(layer, keras.layers.Conv2D):
            in_shape, out_shape = _layer_io_shapes(layer)
            _, h_out, w_out, c_out = out_shape
            c_in = in_shape[-1]
            k_h, k_w = layer.kernel_size
            groups = getattr(layer, "groups", 1) or 1
            macs += (
                int(h_out)
                * int(w_out)
                * int(c_out)
                * int(k_h)
                * int(k_w)
                * (int(c_in) // int(groups))
            )
        elif isinstance(layer, keras.layers.Dense):
            in_shape, out_shape = _layer_io_shapes(layer)
            in_features = int(in_shape[-1])
            out_features = int(out_shape[-1])
            spatial_mult = 1
            for dim in out_shape[1:-1]:
                if dim is not None:
                    spatial_mult *= int(dim)
            macs += spatial_mult * in_features * out_features

    trainable_params = 0
    for w in model.trainable_weights:
        trainable_params += int(np.prod(w.shape))

    non_trainable_params = 0
    for w in model.non_trainable_weights:
        non_trainable_params += int(np.prod(w.shape))

    total_params = trainable_params + non_trainable_params
    return {
        "params": total_params,
        "trainable_params": trainable_params,
        "macs": int(macs),
        "flops": int(2 * macs),
    }
