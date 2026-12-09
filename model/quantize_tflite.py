import argparse
import json
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter, OpResolverType

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.metrics import (
    calibrate_threshold,
    compare_scores,
    estimate_model_complexity,
    evaluate_with_groups,
    reconstruction_mse,
)

DEFAULT_SEED = 2024


class _TFLMExportModule(tf.Module):
    """Espelho sequencial do Autoencoder Keras usando tf.image.resize(nearest) para TFLM."""

    def __init__(self, keras_model: keras.Model) -> None:
        super().__init__()
        self.steps = []
        input_shape = tuple(int(d) for d in keras_model.input_shape[1:])
        self.input_shape_static = input_shape

        for layer in keras_model.layers:
            if isinstance(layer, keras.layers.InputLayer):
                continue
            elif isinstance(layer, keras.layers.Conv2D):
                weights = layer.get_weights()
                kernel = tf.constant(weights[0], dtype=tf.float32)
                bias = tf.constant(weights[1], dtype=tf.float32)
                padding = str(layer.padding).upper()
                act_name = getattr(layer.activation, "__name__", "linear")
                self.steps.append(
                    (
                        "conv2d",
                        kernel,
                        bias,
                        int(layer.strides[0]),
                        int(layer.strides[1]),
                        padding,
                        act_name,
                    )
                )
            elif isinstance(layer, keras.layers.UpSampling2D):
                out_shape = layer.output.shape
                target_h = int(out_shape[1])
                target_w = int(out_shape[2])
                self.steps.append(("resize_nearest", target_h, target_w))
            else:
                raise ValueError(
                    f"Camada nao suportada na exportacao TFLM: {type(layer).__name__}"
                )

    @tf.autograph.experimental.do_not_convert
    def _forward(self, x: tf.Tensor) -> tf.Tensor:
        h = x
        for step in self.steps:
            kind = step[0]
            if kind == "conv2d":
                _, kernel, bias, sh, sw, padding, act_name = step
                h = tf.nn.conv2d(h, kernel, strides=[1, sh, sw, 1], padding=padding)
                h = tf.nn.bias_add(h, bias)
                if act_name == "relu":
                    h = tf.nn.relu(h)
                elif act_name != "linear":
                    raise ValueError(f"Ativacao nao suportada: {act_name}")
            elif kind == "resize_nearest":
                _, target_h, target_w = step
                h = tf.image.resize(h, size=[target_h, target_w], method="nearest")
        return h

    def get_concrete(self):
        spec = tf.TensorSpec(shape=[1, *self.input_shape_static], dtype=tf.float32)
        fn = tf.function(self._forward, input_signature=[spec])
        return fn.get_concrete_function()


def _build_tflm_export_module(keras_model: keras.Model):
    """Constroi modulo TFLM equivalente (CONV_2D + RESIZE_NEAREST_NEIGHBOR) e valida paridade float32."""
    module = _TFLMExportModule(keras_model)
    concrete_fn = module.get_concrete()

    rng = np.random.default_rng(DEFAULT_SEED)
    probe = rng.standard_normal((1, *module.input_shape_static)).astype(np.float32)
    y_keras = keras_model(probe, training=False).numpy()
    y_export = concrete_fn(tf.constant(probe)).numpy()
    max_diff = float(np.max(np.abs(y_keras - y_export)))
    if max_diff >= 1e-5:
        raise ValueError(
            f"Divergencia inesperada na exportacao TFLM float32: max_diff={max_diff:.6e}"
        )

    return module, concrete_fn


def convert_to_tflite_float32(keras_model: keras.Model) -> bytes:
    """Converte um modelo Keras para FlatBuffer TFLite em float32 (compativel com TFLM)."""
    module, concrete_fn = _build_tflm_export_module(keras_model)
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn], module)
    return converter.convert()


def convert_to_tflite_int8(
    keras_model: keras.Model,
    x_calib: np.ndarray,
    num_samples: int = 500,
    seed: int = DEFAULT_SEED,
) -> bytes:
    """Converte um modelo Keras para TFLite INT8 completo (CONV_2D + RESIZE_NEAREST_NEIGHBOR)."""
    rng = np.random.default_rng(seed)
    total = len(x_calib)
    sample_count = min(num_samples, total)
    chosen_indices = rng.choice(total, size=sample_count, replace=False)

    def representative_dataset():
        for idx in chosen_indices:
            sample = x_calib[idx : idx + 1].astype(np.float32)
            yield [sample]

    module, concrete_fn = _build_tflm_export_module(keras_model)
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn], module)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def inspect_tflite_model(tflite_path: Path) -> dict:
    """Inspeciona tipos de entrada/saída, parâmetros de quantização e operadores TFLite."""
    interpreter = Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_scale, in_zero = input_details["quantization"]
    out_scale, out_zero = output_details["quantization"]

    ops_list = []
    if hasattr(interpreter, "_get_ops_details"):
        raw_ops = interpreter._get_ops_details()
        for op in raw_ops:
            op_name = op.get("op_name", "UNKNOWN")
            if op_name not in ops_list:
                ops_list.append(op_name)

    has_transpose_conv = "TRANSPOSE_CONV" in ops_list
    has_tile = "TILE" in ops_list
    tflm_compatible = (not has_transpose_conv) and (not has_tile)

    return {
        "input_dtype": str(np.dtype(input_details["dtype"])),
        "input_shape": [int(dim) for dim in input_details["shape"]],
        "input_scale": float(in_scale),
        "input_zero_point": int(in_zero),
        "output_dtype": str(np.dtype(output_details["dtype"])),
        "output_shape": [int(dim) for dim in output_details["shape"]],
        "output_scale": float(out_scale),
        "output_zero_point": int(out_zero),
        "ops": ops_list,
        "has_transpose_conv": has_transpose_conv,
        "has_tile": has_tile,
        "tflm_compatible": tflm_compatible,
    }


def run_tflite_int8_inference(tflite_path: Path, x_data: np.ndarray) -> np.ndarray:
    """Executa inferência INT8 real e retorna o MSE de reconstrução no domínio float32."""
    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_index = input_details["index"]
    out_index = output_details["index"]
    in_scale, in_zero = input_details["quantization"]
    out_scale, out_zero = output_details["quantization"]

    preds = np.empty_like(x_data, dtype=np.float32)
    n_samples = len(x_data)

    for i in range(n_samples):
        sample = x_data[i : i + 1].astype(np.float32)
        q_in = np.clip(np.round(sample / in_scale + in_zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(in_index, q_in)
        interpreter.invoke()
        q_out = interpreter.get_tensor(out_index)
        preds[i] = (q_out[0].astype(np.float32) - out_zero) * out_scale

    return reconstruction_mse(x_data, preds)


def _compare_with_reference(
    ref_dir: Path | None,
    test_scores: np.ndarray,
    test_preds_p99: np.ndarray,
    test_preds_p95: np.ndarray,
) -> dict | None:
    """Compara scores e decisões de um modelo quantizado contra uma referência salva."""
    if ref_dir is None:
        return None

    scores_file = ref_dir / "scores.npz"
    threshold_file = ref_dir / "threshold.json"
    metrics_file = ref_dir / "metrics.json"
    if not scores_file.exists() or not threshold_file.exists():
        return None

    ref_data = np.load(scores_file)
    ref_scores = ref_data["test_scores"]
    with open(threshold_file, "r", encoding="utf-8") as f:
        ref_thresh = json.load(f)

    ref_p99 = float(ref_thresh["threshold_p99"])
    ref_p95 = float(ref_thresh["threshold_p95"])
    ref_preds_p99 = (ref_scores > ref_p99).astype(int)
    ref_preds_p95 = (ref_scores > ref_p95).astype(int)

    comp_p99 = compare_scores(ref_scores, ref_preds_p99, test_scores, test_preds_p99)
    comp_p95 = compare_scores(ref_scores, ref_preds_p95, test_scores, test_preds_p95)

    ref_roc_auc = None
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            ref_metrics = json.load(f)
        ref_roc_auc = float(ref_metrics["evaluation_p99"]["overall"]["roc_auc"])

    return {
        "ref_dir": str(ref_dir),
        "ref_roc_auc": ref_roc_auc,
        "p99": comp_p99,
        "p95": comp_p95,
    }


def quantize_and_evaluate(
    keras_model_path: str | Path,
    data_path: str | Path,
    out_dir: str | Path,
    teacher_dir: str | Path | None = None,
    float_ref_dir: str | Path | None = None,
    calib_samples: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Converte modelo Keras para TFLite float32/INT8, valida operadores e avalia no SKAB."""
    keras_path = Path(keras_model_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    data = np.load(data_path, allow_pickle=True)
    x_train = data["X_train"].astype(np.float32)
    x_val = data["X_val"].astype(np.float32)
    x_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(int)
    test_groups = data["test_groups"]

    keras_model = keras.models.load_model(keras_path, compile=False)
    complexity = estimate_model_complexity(keras_model)

    float32_bytes = convert_to_tflite_float32(keras_model)
    int8_bytes = convert_to_tflite_int8(
        keras_model, x_train, num_samples=calib_samples, seed=seed
    )

    float32_path = out_path / "model_float32.tflite"
    int8_path = out_path / "model_int8.tflite"
    float32_path.write_bytes(float32_bytes)
    int8_path.write_bytes(int8_bytes)

    tflite_info = inspect_tflite_model(int8_path)

    val_scores = run_tflite_int8_inference(int8_path, x_val)
    test_scores = run_tflite_int8_inference(int8_path, x_test)

    threshold_p99 = calibrate_threshold(val_scores, percentile=99.0)
    threshold_p95 = calibrate_threshold(val_scores, percentile=95.0)

    thresholds = {
        "default_percentile": 99,
        "threshold_p99": float(threshold_p99),
        "threshold_p95": float(threshold_p95),
        "val_score_mean": float(np.mean(val_scores)),
        "val_score_std": float(np.std(val_scores)),
        "val_score_max": float(np.max(val_scores)),
    }
    with open(out_path / "threshold.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    eval_p99 = evaluate_with_groups(y_test, test_scores, threshold_p99, test_groups)
    eval_p95 = evaluate_with_groups(y_test, test_scores, threshold_p95, test_groups)

    preds_p99 = (test_scores > threshold_p99).astype(int)
    preds_p95 = (test_scores > threshold_p95).astype(int)

    float_ref = _compare_with_reference(
        Path(float_ref_dir) if float_ref_dir else None,
        test_scores,
        preds_p99,
        preds_p95,
    )
    teacher_ref = _compare_with_reference(
        Path(teacher_dir) if teacher_dir else None,
        test_scores,
        preds_p99,
        preds_p95,
    )

    int8_roc = float(eval_p99["overall"]["roc_auc"])
    roc_drop_vs_float = None
    if float_ref is not None and float_ref["ref_roc_auc"] is not None:
        roc_drop_vs_float = float_ref["ref_roc_auc"] - int8_roc

    np.savez_compressed(
        out_path / "scores.npz",
        val_scores=val_scores,
        test_scores=test_scores,
        y_test=y_test,
        test_groups=test_groups,
    )

    keras_bytes = keras_path.stat().st_size
    float32_size = float32_path.stat().st_size
    int8_size = int8_path.stat().st_size

    summary = {
        "keras_model": str(keras_path),
        "seed": int(seed),
        "calib_samples": int(min(calib_samples, len(x_train))),
        "complexity": complexity,
        "sizes_bytes": {
            "keras": int(keras_bytes),
            "tflite_float32": int(float32_size),
            "tflite_int8": int(int8_size),
        },
        "sizes_kb": {
            "keras": round(keras_bytes / 1024.0, 2),
            "tflite_float32": round(float32_size / 1024.0, 2),
            "tflite_int8": round(int8_size / 1024.0, 2),
        },
        "tflite_inspection": tflite_info,
        "thresholds": thresholds,
        "evaluation_p99": eval_p99,
        "evaluation_p95": eval_p95,
        "roc_auc_drop_vs_float": roc_drop_vs_float,
        "fidelity_vs_float": float_ref,
        "fidelity_vs_teacher": teacher_ref,
    }

    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Quantização PTQ INT8: {keras_path.parent.name}/{keras_path.name} ===")
    print(
        f"Tamanhos: .keras={summary['sizes_kb']['keras']:.2f} KB | "
        f".tflite float32={summary['sizes_kb']['tflite_float32']:.2f} KB | "
        f".tflite int8={summary['sizes_kb']['tflite_int8']:.2f} KB"
    )
    print(
        f"I/O INT8: input={tflite_info['input_dtype']} (scale={tflite_info['input_scale']:.6f}, zp={tflite_info['input_zero_point']}) | "
        f"output={tflite_info['output_dtype']} (scale={tflite_info['output_scale']:.6f}, zp={tflite_info['output_zero_point']})"
    )
    print(f"Operadores TFLite: {tflite_info['ops']} (tflm_compatible={tflite_info['tflm_compatible']})")
    if tflite_info["has_transpose_conv"]:
        print("ALERTA: Operador TRANSPOSE_CONV detectado no FlatBuffer!")
    if tflite_info["has_tile"]:
        print("ALERTA: Operador TILE detectado no FlatBuffer (nao suportado no pico-tflmicro)!")
    if roc_drop_vs_float is not None and roc_drop_vs_float > 0.10:
        print(f"ALERTA: Queda de ROC-AUC acima de 0.10 vs float32 ({roc_drop_vs_float:.4f})!")

    ov99 = eval_p99["overall"]
    ov95 = eval_p95["overall"]
    print(
        f"Desempenho INT8: ROC-AUC={ov99['roc_auc']:.4f} | PR-AUC={ov99['pr_auc']:.4f} | "
        f"F1(p99)={ov99['f1']:.4f} | F1(p95)={ov95['f1']:.4f} | "
        f"FAR(p99)={ov99['far']:.4f} | OracleF1={ov99['oracle_best_f1']:.4f}"
    )
    if float_ref is not None:
        print(
            f"Fidelidade vs float32: Concordância(p99)={float_ref['p99']['decision_agreement']:.2%} | "
            f"Concordância(p95)={float_ref['p95']['decision_agreement']:.2%} | "
            f"Queda ROC-AUC={roc_drop_vs_float:+.4f}"
        )
    if teacher_ref is not None:
        print(
            f"Fidelidade vs Teacher: Concordância(p99)={teacher_ref['p99']['decision_agreement']:.2%} | "
            f"Concordância(p95)={teacher_ref['p95']['decision_agreement']:.2%}"
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Converte modelo Keras para TFLite float32 e INT8 (PTQ) e avalia no SKAB."
    )
    parser.add_argument("--keras-model", required=True, help="Caminho para o arquivo .keras.")
    parser.add_argument(
        "--data-path",
        default="data/processed/warmup_100/skab_windows.npz",
        help="Caminho para skab_windows.npz.",
    )
    parser.add_argument("--out-dir", required=True, help="Diretório de saída dos artefatos INT8.")
    parser.add_argument(
        "--teacher-dir",
        default="artifacts/teacher_warmup_100",
        help="Diretório com artefatos do Teacher para comparação de concordância.",
    )
    parser.add_argument(
        "--float-ref-dir",
        default=None,
        help="Diretório com artefatos do Student float32 correspondente (padrão: pai do .keras).",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=500,
        help="Número de janelas de treino para calibração INT8.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    float_ref_dir = args.float_ref_dir
    if float_ref_dir is None:
        float_ref_dir = str(Path(args.keras_model).resolve().parent)

    quantize_and_evaluate(
        keras_model_path=args.keras_model,
        data_path=args.data_path,
        out_dir=args.out_dir,
        teacher_dir=args.teacher_dir,
        float_ref_dir=float_ref_dir,
        calib_samples=args.calib_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
