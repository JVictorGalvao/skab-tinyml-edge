import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import keras
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.prune_structured import prune_and_finetune
from model.quantize_tflite import quantize_and_evaluate
from model.train_student import train_student
from model.train_teacher import train_teacher

DEFAULT_SEEDS = (2024, 2022, 2013, 2006, 1990)

STAGES = [
    ("teacher", "Teacher (float32)"),
    ("student_no_kd", "Student sem KD (fp32)"),
    ("student_kd", "Student + KD (fp32)"),
    ("student_kd_pruned30", "Student + KD + Poda 30% (fp32)"),
    ("student_kd_pruned50", "Student + KD + Poda 50% (fp32)"),
    ("student_kd_int8", "Student + KD (INT8)"),
    ("student_kd_pruned30_int8", "Student + KD + Poda 30% (INT8)"),
    ("student_kd_pruned50_int8", "Student + KD + Poda 50% (INT8)"),
]

EXISTING_2024_DIRS = {
    "teacher": "teacher_warmup_100",
    "student_no_kd": "student_no_kd_warmup_100",
    "student_kd": "student_kd_warmup_100",
    "student_kd_pruned30": "student_kd_pruned30_warmup_100",
    "student_kd_pruned50": "student_kd_pruned50_warmup_100",
    "student_kd_int8": "student_kd_int8_warmup_100",
    "student_kd_pruned30_int8": "student_kd_pruned30_int8_warmup_100",
    "student_kd_pruned50_int8": "student_kd_pruned50_int8_warmup_100",
}

NUMERIC_FIELDS = [
    "params",
    "macs",
    "keras_size_kb",
    "tflite_int8_kb",
    "deploy_size_kb",
    "roc_auc",
    "pr_auc",
    "f1_p99",
    "f1_p95",
    "far_p99",
    "mar_p99",
    "oracle_f1",
    "roc_other",
    "roc_valve1",
    "roc_valve2",
    "agreement_teacher_p99",
    "agreement_float_p99",
    "roc_drop_vs_float",
]


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def seed_existing_2024_artifacts(ablation_dir: Path, root_artifacts: Path) -> None:
    """Reaproveita artefatos ja gerados para seed=2024 evitando retreino desnecessario."""
    seed_2024_dir = ablation_dir / "seed_2024"
    seed_2024_dir.mkdir(parents=True, exist_ok=True)

    for stage_key, src_name in EXISTING_2024_DIRS.items():
        src_dir = root_artifacts / src_name
        dst_dir = seed_2024_dir / stage_key
        if (dst_dir / "metrics.json").exists():
            continue
        if (src_dir / "metrics.json").exists():
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)


def run_seed_pipeline(
    seed: int,
    data_path: Path,
    ablation_dir: Path,
    force: bool = False,
) -> dict:
    """Executa ou carrega os 8 estagios da ablacao para uma seed especifica."""
    seed_dir = ablation_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    stage_metrics = {}

    teacher_dir = seed_dir / "teacher"
    if (teacher_dir / "metrics.json").exists() and not force:
        stage_metrics["teacher"] = _load_json(teacher_dir / "metrics.json")
    else:
        stage_metrics["teacher"] = train_teacher(
            data_path=data_path,
            out_dir=teacher_dir,
            seed=seed,
        )
        keras.backend.clear_session()

    student_no_kd_dir = seed_dir / "student_no_kd"
    if (student_no_kd_dir / "metrics.json").exists() and not force:
        stage_metrics["student_no_kd"] = _load_json(student_no_kd_dir / "metrics.json")
    else:
        stage_metrics["student_no_kd"] = train_student(
            data_path=data_path,
            out_dir=student_no_kd_dir,
            teacher_dir=teacher_dir,
            alpha=1.0,
            seed=seed,
        )
        keras.backend.clear_session()

    student_kd_dir = seed_dir / "student_kd"
    if (student_kd_dir / "metrics.json").exists() and not force:
        stage_metrics["student_kd"] = _load_json(student_kd_dir / "metrics.json")
    else:
        stage_metrics["student_kd"] = train_student(
            data_path=data_path,
            out_dir=student_kd_dir,
            teacher_dir=teacher_dir,
            alpha=0.5,
            seed=seed,
        )
        keras.backend.clear_session()

    base_student_keras = student_kd_dir / "student.keras"

    pruned30_dir = seed_dir / "student_kd_pruned30"
    if (pruned30_dir / "metrics.json").exists() and not force:
        stage_metrics["student_kd_pruned30"] = _load_json(pruned30_dir / "metrics.json")
    else:
        stage_metrics["student_kd_pruned30"] = prune_and_finetune(
            base_model_path=base_student_keras,
            data_path=data_path,
            out_dir=pruned30_dir,
            prune_ratio=0.3,
            teacher_dir=teacher_dir,
            alpha=0.5,
            seed=seed,
        )
        keras.backend.clear_session()

    pruned50_dir = seed_dir / "student_kd_pruned50"
    if (pruned50_dir / "metrics.json").exists() and not force:
        stage_metrics["student_kd_pruned50"] = _load_json(pruned50_dir / "metrics.json")
    else:
        stage_metrics["student_kd_pruned50"] = prune_and_finetune(
            base_model_path=base_student_keras,
            data_path=data_path,
            out_dir=pruned50_dir,
            prune_ratio=0.5,
            teacher_dir=teacher_dir,
            alpha=0.5,
            seed=seed,
        )
        keras.backend.clear_session()

    int8_specs = [
        ("student_kd_int8", student_kd_dir / "student.keras", student_kd_dir),
        ("student_kd_pruned30_int8", pruned30_dir / "student_pruned.keras", pruned30_dir),
        ("student_kd_pruned50_int8", pruned50_dir / "student_pruned.keras", pruned50_dir),
    ]

    for stage_key, keras_path, float_ref_dir in int8_specs:
        out_stage_dir = seed_dir / stage_key
        if (out_stage_dir / "metrics.json").exists() and not force:
            stage_metrics[stage_key] = _load_json(out_stage_dir / "metrics.json")
        else:
            stage_metrics[stage_key] = quantize_and_evaluate(
                keras_model_path=keras_path,
                data_path=data_path,
                out_dir=out_stage_dir,
                teacher_dir=teacher_dir,
                float_ref_dir=float_ref_dir,
                seed=seed,
            )
            keras.backend.clear_session()

    return stage_metrics


def extract_stage_row(
    seed: int,
    stage_key: str,
    label: str,
    metrics: dict,
) -> dict:
    """Extrai um registro tabular padronizado a partir do metrics.json de um estagio."""
    comp = metrics["complexity"]
    ev99_all = metrics["evaluation_p99"]["overall"]
    ev99_groups = metrics["evaluation_p99"]["by_group"]
    ev95_all = metrics["evaluation_p95"]["overall"]

    if "sizes_kb" in metrics:
        keras_size_kb = float(metrics["sizes_kb"]["keras"])
        tflite_int8_kb = float(metrics["sizes_kb"]["tflite_int8"])
        deploy_size_kb = tflite_int8_kb
    else:
        keras_size_kb = float(metrics["keras_size_kb"])
        tflite_int8_kb = None
        deploy_size_kb = keras_size_kb

    agreement_teacher_p99 = None
    if metrics.get("fidelity_vs_teacher") is not None:
        agreement_teacher_p99 = float(
            metrics["fidelity_vs_teacher"]["p99"]["decision_agreement"]
        )

    agreement_float_p99 = None
    if metrics.get("fidelity_vs_float") is not None:
        agreement_float_p99 = float(
            metrics["fidelity_vs_float"]["p99"]["decision_agreement"]
        )

    roc_drop_vs_float = metrics.get("roc_auc_drop_vs_float")
    if roc_drop_vs_float is not None:
        roc_drop_vs_float = float(roc_drop_vs_float)

    return {
        "seed": int(seed),
        "stage": stage_key,
        "label": label,
        "params": int(comp["params"]),
        "macs": int(comp["macs"]),
        "keras_size_kb": keras_size_kb,
        "tflite_int8_kb": tflite_int8_kb,
        "deploy_size_kb": deploy_size_kb,
        "roc_auc": float(ev99_all["roc_auc"]),
        "pr_auc": float(ev99_all["pr_auc"]),
        "f1_p99": float(ev99_all["f1"]),
        "f1_p95": float(ev95_all["f1"]),
        "far_p99": float(ev99_all["far"]),
        "mar_p99": float(ev99_all["mar"]),
        "oracle_f1": float(ev99_all["oracle_best_f1"]),
        "roc_other": float(ev99_groups["other"]["roc_auc"]),
        "roc_valve1": float(ev99_groups["valve1"]["roc_auc"]),
        "roc_valve2": float(ev99_groups["valve2"]["roc_auc"]),
        "agreement_teacher_p99": agreement_teacher_p99,
        "agreement_float_p99": agreement_float_p99,
        "roc_drop_vs_float": roc_drop_vs_float,
    }


def aggregate_ablation(per_seed_rows: list[dict], seeds: list[int]) -> list[dict]:
    """Agrega media e desvio padrao amostral entre seeds para cada estagio."""
    summary_rows = []

    for stage_key, label in STAGES:
        matching_rows = []
        for row in per_seed_rows:
            if row["stage"] == stage_key:
                matching_rows.append(row)

        entry = {
            "stage": stage_key,
            "label": label,
            "n_seeds": len(matching_rows),
            "seeds": list(seeds),
        }

        for field in NUMERIC_FIELDS:
            vals = []
            for row in matching_rows:
                val = row[field]
                if val is not None:
                    vals.append(float(val))

            if len(vals) == 0:
                entry[f"{field}_mean"] = None
                entry[f"{field}_std"] = None
            elif len(vals) == 1:
                entry[f"{field}_mean"] = vals[0]
                entry[f"{field}_std"] = 0.0
            else:
                arr = np.array(vals, dtype=np.float64)
                entry[f"{field}_mean"] = float(np.mean(arr))
                entry[f"{field}_std"] = float(np.std(arr, ddof=1))

        summary_rows.append(entry)

    return summary_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if len(rows) == 0:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean_row = {}
            for k, v in row.items():
                if isinstance(v, list):
                    clean_row[k] = ",".join(str(x) for x in v)
                else:
                    clean_row[k] = v
            writer.writerow(clean_row)


def run_ablation(
    data_path: str | Path,
    out_dir: str | Path,
    seeds: list[int],
    force: bool = False,
    reuse_seed_2024: bool = True,
) -> dict:
    """Executa a ablacao multi-seed e salva tabelas por seed e resumida."""
    data_file = Path(data_path)
    ablation_dir = Path(out_dir)
    ablation_dir.mkdir(parents=True, exist_ok=True)

    if reuse_seed_2024 and (2024 in seeds) and not force:
        seed_existing_2024_artifacts(ablation_dir, ROOT_DIR / "artifacts")

    per_seed_rows = []
    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================")
        metrics_by_stage = run_seed_pipeline(
            seed=seed,
            data_path=data_file,
            ablation_dir=ablation_dir,
            force=force,
        )
        for stage_key, label in STAGES:
            row = extract_stage_row(
                seed=seed,
                stage_key=stage_key,
                label=label,
                metrics=metrics_by_stage[stage_key],
            )
            per_seed_rows.append(row)

    summary_rows = aggregate_ablation(per_seed_rows, seeds)

    _write_csv(ablation_dir / "ablation_per_seed.csv", per_seed_rows)
    _write_csv(ablation_dir / "ablation_summary.csv", summary_rows)

    payload = {
        "data_path": str(data_file),
        "seeds": list(seeds),
        "stages": [key for key, _ in STAGES],
        "summary": summary_rows,
        "per_seed": per_seed_rows,
    }
    with open(ablation_dir / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== Resumo Multi-Seed (media ± desvio) ===")
    for item in summary_rows:
        conc_str = "-"
        if item["agreement_teacher_p99_mean"] is not None:
            conc_str = (
                f"{item['agreement_teacher_p99_mean']:.2%}±"
                f"{item['agreement_teacher_p99_std']:.2%}"
            )
        print(
            f"{item['label']:<34} | "
            f"Size={item['deploy_size_kb_mean']:>7.2f}±{item['deploy_size_kb_std']:.2f} KB | "
            f"Params={item['params_mean']:>7.0f} | "
            f"ROC={item['roc_auc_mean']:.4f}±{item['roc_auc_std']:.4f} | "
            f"PR={item['pr_auc_mean']:.4f}±{item['pr_auc_std']:.4f} | "
            f"F1(p99)={item['f1_p99_mean']:.4f}±{item['f1_p99_std']:.4f} | "
            f"Concord={conc_str}"
        )

    return payload


def _parse_seeds(raw: str) -> list[int]:
    seeds = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned:
            seeds.append(int(cleaned))
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa ablacao multi-seed completa do funil Teacher-Student-Poda-INT8."
    )
    parser.add_argument(
        "--data-path",
        default="data/processed/warmup_100/skab_windows.npz",
        help="Caminho para skab_windows.npz.",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/ablation_warmup_100",
        help="Diretorio de saida da ablacao multi-seed.",
    )
    parser.add_argument(
        "--seeds",
        default="2024,2022,2013,2006,1990",
        help="Lista de seeds separadas por virgula.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reexecuta todos os estagios mesmo que metrics.json ja exista.",
    )
    parser.add_argument(
        "--no-reuse-2024",
        action="store_true",
        help="Nao copiar os artefatos previos da seed 2024.",
    )
    args = parser.parse_args()

    seeds = _parse_seeds(args.seeds)
    run_ablation(
        data_path=args.data_path,
        out_dir=args.out_dir,
        seeds=seeds,
        force=args.force,
        reuse_seed_2024=not args.no_reuse_2024,
    )


if __name__ == "__main__":
    main()
