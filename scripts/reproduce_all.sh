#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

FULL_ABLATION=0
if [ "${1:-}" = "--full-ablation" ]; then
  FULL_ABLATION=1
elif [ -n "${1:-}" ]; then
  echo "Uso: $0 [--full-ablation]"
  exit 1
fi

if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  PYTHON_BIN="$(command -v python)"
fi

if [ -x "${ROOT_DIR}/.venv/bin/pytest" ]; then
  PYTEST_CMD=("${ROOT_DIR}/.venv/bin/pytest")
else
  PYTEST_CMD=("${PYTHON_BIN}" -m pytest)
fi

echo "=== [Reproduce] Python: ${PYTHON_BIN} | Full ablation: ${FULL_ABLATION} ==="

echo "[1/10] Baixando dataset SKAB (waico/SKAB v0.9)..."
"${PYTHON_BIN}" data/download_skab.py

echo "[2/10] Gerando janelas causais sem vazamento (anomaly_free, multi_regime, warmup_100)..."
"${PYTHON_BIN}" data/prepare_skab.py --protocol all

echo "[3/10] Treinando Teachers (seed=2024) nos tres protocolos..."
"${PYTHON_BIN}" model/train_teacher.py \
  --data-path data/processed/anomaly_free/skab_windows.npz \
  --out-dir artifacts/teacher \
  --seed 2024
"${PYTHON_BIN}" model/train_teacher.py \
  --data-path data/processed/multi_regime/skab_windows.npz \
  --out-dir artifacts/teacher_multi_regime \
  --seed 2024
"${PYTHON_BIN}" model/train_teacher.py \
  --data-path data/processed/warmup_100/skab_windows.npz \
  --out-dir artifacts/teacher_warmup_100 \
  --seed 2024

echo "[4/10] Treinando Students (sem KD e com KD, warmup_100, seed=2024)..."
"${PYTHON_BIN}" model/train_student.py \
  --data-path data/processed/warmup_100/skab_windows.npz \
  --out-dir artifacts/student_no_kd_warmup_100 \
  --alpha 1.0 \
  --seed 2024
"${PYTHON_BIN}" model/train_student.py \
  --data-path data/processed/warmup_100/skab_windows.npz \
  --out-dir artifacts/student_kd_warmup_100 \
  --teacher-dir artifacts/teacher_warmup_100 \
  --alpha 0.5 \
  --seed 2024

echo "[5/10] Aplicando Poda Estruturada (30% e 50% por norma L1) + fine-tuning..."
"${PYTHON_BIN}" model/prune_structured.py \
  --base-model artifacts/student_kd_warmup_100/student.keras \
  --data-path data/processed/warmup_100/skab_windows.npz \
  --out-dir artifacts/student_kd_pruned30_warmup_100 \
  --prune-ratio 0.3 \
  --teacher-dir artifacts/teacher_warmup_100 \
  --seed 2024
"${PYTHON_BIN}" model/prune_structured.py \
  --base-model artifacts/student_kd_warmup_100/student.keras \
  --data-path data/processed/warmup_100/skab_windows.npz \
  --out-dir artifacts/student_kd_pruned50_warmup_100 \
  --prune-ratio 0.5 \
  --teacher-dir artifacts/teacher_warmup_100 \
  --seed 2024

echo "[6/10] Quantizando modelos para TFLite Micro INT8 (CONV_2D + RESIZE_NEAREST_NEIGHBOR)..."
"${PYTHON_BIN}" model/quantize_tflite.py \
  --keras-model artifacts/student_kd_warmup_100/student.keras \
  --data-path data/processed/warmup_100/skab_windows.npz \
  --out-dir artifacts/student_kd_int8_warmup_100 \
  --teacher-dir artifacts/teacher_warmup_100 \
  --seed 2024
"${PYTHON_BIN}" model/quantize_tflite.py \
  --keras-model artifacts/student_kd_pruned30_warmup_100/student_pruned.keras \
  --data-path data/processed/warmup_100/skab_windows.npz \
  --out-dir artifacts/student_kd_pruned30_int8_warmup_100 \
  --teacher-dir artifacts/teacher_warmup_100 \
  --seed 2024
"${PYTHON_BIN}" model/quantize_tflite.py \
  --keras-model artifacts/student_kd_pruned50_warmup_100/student_pruned.keras \
  --data-path data/processed/warmup_100/skab_windows.npz \
  --out-dir artifacts/student_kd_pruned50_int8_warmup_100 \
  --teacher-dir artifacts/teacher_warmup_100 \
  --seed 2024

echo "[7/10] Exportando cabecalhos C/C++ para BitDogLab RP2040..."
"${PYTHON_BIN}" model/export_c_array.py \
  --int8-dir artifacts/student_kd_pruned50_int8_warmup_100 \
  --data-dir data/processed/warmup_100 \
  --out-dir firmware/pico_w_skab/include \
  --seed 2024

if [ "${FULL_ABLATION}" -eq 1 ]; then
  echo "[8/10] Executando ablacao multi-seed (2024,2022,2013,2006,1990)..."
  "${PYTHON_BIN}" model/evaluate_ablation.py --seeds 2024,2022,2013,2006,1990
else
  echo "[8/10] Modo rapido (--full-ablation nao informado): pulando treino de 5 seeds."
fi

if [ -f "artifacts/ablation_warmup_100/ablation_summary.csv" ]; then
  echo "[9/10] Consolidando benchmark e regenerando figuras finais (offline)..."
  "${PYTHON_BIN}" benchmark/run_final_benchmark.py --skip-live-cloud
else
  echo "[9/10] artifacts/ablation_warmup_100/ablation_summary.csv ausente (use --full-ablation para regerar benchmark)."
fi

echo "[10/10] Executando suite de testes pytest..."
if [ -f "artifacts/ablation_warmup_100/ablation_summary.json" ]; then
  "${PYTEST_CMD[@]}" tests/ -v
else
  "${PYTEST_CMD[@]}" tests/ -v -k "not test_ablation_summary"
fi

echo "=== Reproducao concluida com sucesso! ==="
