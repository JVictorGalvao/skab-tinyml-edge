#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

export PICO_SDK_PATH="${PICO_SDK_PATH:-${HOME}/pico/pico-sdk}"
export PICO_TFLMICRO_PATH="${PICO_TFLMICRO_PATH:-${HOME}/pico/pico-tflmicro}"
export PATH="${HOME}/pico/arm-gnu-toolchain/bin:${REPO_ROOT}/.venv/bin:${PATH}"

if [ ! -x "${HOME}/pico/pioasm/pioasm" ]; then
  echo "Compilando pioasm para o host (GCC 15 compat)..."
  cmake -S "${PICO_SDK_PATH}/tools/pioasm" -B "${HOME}/pico/pioasm-build" -G Ninja -DCMAKE_CXX_FLAGS="-include cstdint"
  cmake --build "${HOME}/pico/pioasm-build"
  mkdir -p "${HOME}/pico/pioasm"
  cp "${HOME}/pico/pioasm-build/pioasm" "${HOME}/pico/pioasm/pioasm"
fi

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
  -G Ninja \
  -DPICO_BOARD="${PICO_BOARD:-pico_w}" \
  -DPICO_SDK_PATH="${PICO_SDK_PATH}" \
  -DPICO_TFLMICRO_PATH="${PICO_TFLMICRO_PATH}"

cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo ""
echo "=== Tamanho dos binarios (Flash / SRAM estatica) ==="
arm-none-eabi-size "${BUILD_DIR}/skab_edge_bench.elf"
arm-none-eabi-size "${BUILD_DIR}/skab_bitdoglab_demo.elf"
ls -lh "${BUILD_DIR}/skab_edge_bench.uf2" "${BUILD_DIR}/skab_bitdoglab_demo.uf2"
