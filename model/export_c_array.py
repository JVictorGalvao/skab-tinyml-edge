import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.quantize_tflite import inspect_tflite_model, run_tflite_int8_inference

DEFAULT_SEED = 2024


def format_c_byte_array(data: bytes, bytes_per_line: int = 12) -> str:
    """Formata bytes em hexadecimal no padrão C/C++ (12 bytes por linha)."""
    lines = []
    total = len(data)
    for start in range(0, total, bytes_per_line):
        chunk = data[start : start + bytes_per_line]
        hex_items = []
        for b in chunk:
            hex_items.append(f"0x{b:02x}")
        line_str = "  " + ", ".join(hex_items)
        if start + bytes_per_line < total:
            line_str += ","
        lines.append(line_str)
    return "\n".join(lines)


def format_c_float_array(
    values: list[float] | np.ndarray,
    values_per_line: int = 8,
    indent: str = "  ",
) -> str:
    """Formata floats em notação científica float32 válida para C/C++."""
    flat = []
    for v in values:
        flat.append(float(v))

    lines = []
    total = len(flat)
    for start in range(0, total, values_per_line):
        chunk = flat[start : start + values_per_line]
        items = []
        for v in chunk:
            items.append(f"{v:.8e}f")
        line_str = indent + ", ".join(items)
        if start + values_per_line < total:
            line_str += ","
        lines.append(line_str)
    return "\n".join(lines)


def _select_balanced_for_class(
    y_test: np.ndarray,
    test_groups: np.ndarray,
    target_label: int,
    target_count: int,
    rng: np.random.Generator,
) -> list[int]:
    """Seleciona índices de uma classe distribuídos entre os grupos disponíveis."""
    if target_count <= 0:
        return []

    groups_present = []
    for g in test_groups:
        g_str = str(g)
        if g_str not in groups_present:
            groups_present.append(g_str)
    groups_present.sort()

    pools = {}
    for g_str in groups_present:
        group_indices = []
        for idx in range(len(y_test)):
            if int(y_test[idx]) == target_label and str(test_groups[idx]) == g_str:
                group_indices.append(idx)
        if len(group_indices) > 0:
            shuffled = rng.permutation(np.array(group_indices, dtype=np.int64))
            pools[g_str] = list(int(x) for x in shuffled)

    selected = []
    cursors = {}
    for g_str in pools:
        cursors[g_str] = 0

    active_groups = list(pools.keys())
    while len(selected) < target_count and len(active_groups) > 0:
        next_active = []
        for g_str in active_groups:
            if len(selected) >= target_count:
                break
            pos = cursors[g_str]
            pool = pools[g_str]
            if pos < len(pool):
                selected.append(pool[pos])
                cursors[g_str] = pos + 1
                if pos + 1 < len(pool):
                    next_active.append(g_str)
        active_groups = next_active

    selected.sort()
    return selected


def select_test_samples(
    y_test: np.ndarray,
    test_groups: np.ndarray,
    n_normal: int = 10,
    n_anomaly: int = 10,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Seleciona amostras normais e anômalas balanceadas por grupo de experimento."""
    rng = np.random.default_rng(seed)
    normal_indices = _select_balanced_for_class(
        y_test, test_groups, target_label=0, target_count=n_normal, rng=rng
    )
    anomaly_indices = _select_balanced_for_class(
        y_test, test_groups, target_label=1, target_count=n_anomaly, rng=rng
    )
    combined = normal_indices + anomaly_indices
    return np.array(combined, dtype=np.int64)


def write_model_data_header(tflite_path: Path, out_path: Path) -> int:
    """Gera model_data.h com o FlatBuffer INT8 alinhado em 16 bytes para TFLM."""
    model_bytes = tflite_path.read_bytes()
    body = format_c_byte_array(model_bytes, bytes_per_line=12)

    lines = [
        "#ifndef MODEL_DATA_H",
        "#define MODEL_DATA_H",
        "",
        "#include <stdint.h>",
        "",
        f"// Modelo TFLite INT8 gerado a partir de: {tflite_path.name}",
        "#ifdef __cplusplus",
        "alignas(16)",
        "#else",
        "__attribute__((aligned(16)))",
        "#endif",
        "const unsigned char g_skab_model_data[] = {",
        body,
        "};",
        f"const unsigned int g_skab_model_data_len = {len(model_bytes)};",
        "",
        "#endif  // MODEL_DATA_H",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return len(model_bytes)


def write_model_params_header(
    norm_info: dict,
    tflite_info: dict,
    thresholds: dict,
    source_dir: Path,
    out_path: Path,
) -> None:
    """Gera model_params.h com normalização SKAB, parâmetros INT8 e limiares."""
    window_size = int(norm_info["window_size"])
    feature_names = norm_info["feature_names"]
    num_features = len(feature_names)
    input_elements = window_size * num_features
    warmup_steps = int(norm_info.get("warmup_steps", 0))
    protocol = str(norm_info.get("protocol", "unknown"))
    centering = str(norm_info.get("centering", "none"))

    feature_literals = []
    for name in feature_names:
        feature_literals.append(f'"{name}"')
    features_block = "  " + ",\n  ".join(feature_literals)

    mean_block = format_c_float_array(norm_info["mean"], values_per_line=4, indent="  ")
    std_block = format_c_float_array(norm_info["std"], values_per_line=4, indent="  ")

    in_scale = float(tflite_info["input_scale"])
    in_zp = int(tflite_info["input_zero_point"])
    out_scale = float(tflite_info["output_scale"])
    out_zp = int(tflite_info["output_zero_point"])
    threshold_p99 = float(thresholds["threshold_p99"])
    threshold_p95 = float(thresholds["threshold_p95"])

    lines = [
        "#ifndef MODEL_PARAMS_H",
        "#define MODEL_PARAMS_H",
        "",
        "#include <stdint.h>",
        "",
        f"// Origem do modelo: {source_dir.name}",
        f"// Protocolo SKAB: {protocol} (centralizacao: {centering}, warmup: {warmup_steps})",
        "",
        f"#define SKAB_WINDOW_SIZE {window_size}",
        f"#define SKAB_NUM_FEATURES {num_features}",
        f"#define SKAB_INPUT_ELEMENTS {input_elements}",
        f"#define SKAB_WARMUP_STEPS {warmup_steps}",
        "",
        "static const char* const kSkabFeatureNames[SKAB_NUM_FEATURES] = {",
        features_block,
        "};",
        "",
        "static const float kSkabNormMean[SKAB_NUM_FEATURES] = {",
        mean_block,
        "};",
        "",
        "static const float kSkabNormStd[SKAB_NUM_FEATURES] = {",
        std_block,
        "};",
        "",
        f"static const float kSkabInputScale = {in_scale:.8e}f;",
        f"static const int32_t kSkabInputZeroPoint = {in_zp};",
        f"static const float kSkabOutputScale = {out_scale:.8e}f;",
        f"static const int32_t kSkabOutputZeroPoint = {out_zp};",
        "",
        f"static const float kSkabThresholdP99 = {threshold_p99:.8e}f;",
        f"static const float kSkabThresholdP95 = {threshold_p95:.8e}f;",
        "",
        "#endif  // MODEL_PARAMS_H",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_test_samples_header(
    x_samples: np.ndarray,
    y_samples: np.ndarray,
    groups_samples: np.ndarray,
    sample_indices: np.ndarray,
    expected_mse: np.ndarray,
    threshold_p99: float,
    threshold_p95: float,
    out_path: Path,
) -> None:
    """Gera skab_test_samples.h com janelas reais normalizadas e MSE esperado do Python."""
    n_samples = len(x_samples)
    window_elements = int(np.prod(x_samples.shape[1:]))

    idx_items = []
    label_items = []
    group_items = []
    mse_items = []
    pred99_items = []
    pred95_items = []

    for i in range(n_samples):
        idx_items.append(str(int(sample_indices[i])))
        label_items.append(str(int(y_samples[i])))
        group_items.append(f'"{groups_samples[i]}"')
        mse_val = float(expected_mse[i])
        mse_items.append(f"{mse_val:.8e}f")
        pred99_items.append("1" if mse_val > threshold_p99 else "0")
        pred95_items.append("1" if mse_val > threshold_p95 else "0")

    window_blocks = []
    for i in range(n_samples):
        flat_sample = x_samples[i].reshape(-1)
        body = format_c_float_array(flat_sample, values_per_line=8, indent="    ")
        closing = "  }," if i < n_samples - 1 else "  }"
        window_blocks.append(f"  {{  // Amostra {i} (indice teste={int(sample_indices[i])}, y={int(y_samples[i])}, grupo={groups_samples[i]})\n{body}\n{closing}")

    lines = [
        "#ifndef SKAB_TEST_SAMPLES_H",
        "#define SKAB_TEST_SAMPLES_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define SKAB_NUM_TEST_SAMPLES {n_samples}",
        f"#define SKAB_TEST_WINDOW_ELEMENTS {window_elements}",
        "",
        "static const uint32_t kSkabTestSampleIndices[SKAB_NUM_TEST_SAMPLES] = {",
        "  " + ", ".join(idx_items),
        "};",
        "",
        "static const uint8_t kSkabTestLabels[SKAB_NUM_TEST_SAMPLES] = {",
        "  " + ", ".join(label_items),
        "};",
        "",
        "static const char* const kSkabTestGroups[SKAB_NUM_TEST_SAMPLES] = {",
        "  " + ", ".join(group_items),
        "};",
        "",
        "static const float kSkabTestExpectedMse[SKAB_NUM_TEST_SAMPLES] = {",
        format_c_float_array(expected_mse, values_per_line=4, indent="  "),
        "};",
        "",
        "static const uint8_t kSkabTestExpectedPredP99[SKAB_NUM_TEST_SAMPLES] = {",
        "  " + ", ".join(pred99_items),
        "};",
        "",
        "static const uint8_t kSkabTestExpectedPredP95[SKAB_NUM_TEST_SAMPLES] = {",
        "  " + ", ".join(pred95_items),
        "};",
        "",
        "// Janelas ja pre-processadas na ordem NHWC [t * 8 + sensor]",
        "static const float kSkabTestWindows[SKAB_NUM_TEST_SAMPLES][SKAB_TEST_WINDOW_ELEMENTS] = {",
        "\n".join(window_blocks),
        "};",
        "",
        "#endif  // SKAB_TEST_SAMPLES_H",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def export_c_headers(
    int8_dir: str | Path,
    data_dir: str | Path,
    out_dir: str | Path,
    n_normal: int = 10,
    n_anomaly: int = 10,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Exporta model_data.h, model_params.h e skab_test_samples.h para a Pico W."""
    src_dir = Path(int8_dir)
    proc_dir = Path(data_dir)
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    tflite_path = src_dir / "model_int8.tflite"
    threshold_path = src_dir / "threshold.json"
    norm_path = proc_dir / "normalization.json"
    windows_path = proc_dir / "skab_windows.npz"

    if not tflite_path.exists():
        raise FileNotFoundError(f"Modelo INT8 não encontrado: {tflite_path}")
    if not norm_path.exists():
        raise FileNotFoundError(f"Normalização não encontrada: {norm_path}")

    with open(threshold_path, "r", encoding="utf-8") as f:
        thresholds = json.load(f)
    with open(norm_path, "r", encoding="utf-8") as f:
        norm_info = json.load(f)

    data = np.load(windows_path, allow_pickle=True)
    x_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(int)
    test_groups = data["test_groups"]

    if tuple(x_test.shape[1:]) != (32, 1, 8):
        raise ValueError(f"Formato inesperado em X_test: {x_test.shape}")

    tflite_info = inspect_tflite_model(tflite_path)
    sample_indices = select_test_samples(
        y_test, test_groups, n_normal=n_normal, n_anomaly=n_anomaly, seed=seed
    )

    x_sel = x_test[sample_indices]
    y_sel = y_test[sample_indices]
    groups_sel = test_groups[sample_indices]

    expected_mse = run_tflite_int8_inference(tflite_path, x_sel)

    in_scale = float(tflite_info["input_scale"])
    in_zp = int(tflite_info["input_zero_point"])
    raw_q = np.round(x_sel / in_scale + in_zp)
    clamped_count = int(np.sum((raw_q < -128) | (raw_q > 127)))

    model_data_path = dest_dir / "model_data.h"
    model_params_path = dest_dir / "model_params.h"
    test_samples_path = dest_dir / "skab_test_samples.h"

    model_len = write_model_data_header(tflite_path, model_data_path)
    write_model_params_header(
        norm_info=norm_info,
        tflite_info=tflite_info,
        thresholds=thresholds,
        source_dir=src_dir,
        out_path=model_params_path,
    )
    write_test_samples_header(
        x_samples=x_sel,
        y_samples=y_sel,
        groups_samples=groups_sel,
        sample_indices=sample_indices,
        expected_mse=expected_mse,
        threshold_p99=float(thresholds["threshold_p99"]),
        threshold_p95=float(thresholds["threshold_p95"]),
        out_path=test_samples_path,
    )

    group_counts = {}
    for g in groups_sel:
        g_str = str(g)
        group_counts[g_str] = group_counts.get(g_str, 0) + 1

    manifest = {
        "source_int8_dir": str(src_dir),
        "source_data_dir": str(proc_dir),
        "out_dir": str(dest_dir),
        "seed": int(seed),
        "model_data_bytes": int(model_len),
        "header_sizes_bytes": {
            "model_data.h": int(model_data_path.stat().st_size),
            "model_params.h": int(model_params_path.stat().st_size),
            "skab_test_samples.h": int(test_samples_path.stat().st_size),
        },
        "num_test_samples": int(len(sample_indices)),
        "num_normal_samples": int(np.sum(y_sel == 0)),
        "num_anomaly_samples": int(np.sum(y_sel == 1)),
        "group_counts": group_counts,
        "clamped_input_elements": clamped_count,
        "expected_mse_normal_min_max": [
            float(np.min(expected_mse[y_sel == 0])) if np.any(y_sel == 0) else 0.0,
            float(np.max(expected_mse[y_sel == 0])) if np.any(y_sel == 0) else 0.0,
        ],
        "expected_mse_anomaly_min_max": [
            float(np.min(expected_mse[y_sel == 1])) if np.any(y_sel == 1) else 0.0,
            float(np.max(expected_mse[y_sel == 1])) if np.any(y_sel == 1) else 0.0,
        ],
    }

    with open(src_dir / "export_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n=== Exportação C/C++ para Pico W: {src_dir.name} ===")
    print(f"model_data.h: {model_len} bytes do FlatBuffer ({model_data_path.stat().st_size / 1024:.2f} KB em texto C)")
    print(f"model_params.h: {model_params_path.stat().st_size / 1024:.2f} KB")
    print(f"skab_test_samples.h: {test_samples_path.stat().st_size / 1024:.2f} KB ({len(sample_indices)} janelas)")
    print(f"Amostras selecionadas: {manifest['num_normal_samples']} normais + {manifest['num_anomaly_samples']} anômalas | grupos={group_counts}")
    print(f"Elementos saturados em [-128, 127] nas amostras: {clamped_count} / {x_sel.size}")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exporta modelo TFLite INT8, parâmetros e amostras de teste para cabeçalhos C/C++."
    )
    parser.add_argument(
        "--int8-dir",
        default="artifacts/student_kd_pruned50_int8_warmup_100",
        help="Diretório com model_int8.tflite e threshold.json.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed/warmup_100",
        help="Diretório com normalization.json e skab_windows.npz.",
    )
    parser.add_argument(
        "--out-dir",
        default="firmware/pico_w_skab/include",
        help="Diretório de saída dos cabeçalhos .h.",
    )
    parser.add_argument("--n-normal", type=int, default=10)
    parser.add_argument("--n-anomaly", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    export_c_headers(
        int8_dir=args.int8_dir,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        n_normal=args.n_normal,
        n_anomaly=args.n_anomaly,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
