# TinyML na Borda (BitDogLab / Pico W) × Nuvem (Cloud Run) — SKAB

Projeto final da disciplina **Aprendizagem de Máquina para Dispositivos de Borda** (Mestrado 2026.2 — João Victor Rodrigues Galvão).

Compara ponta-a-ponta a detecção não-supervisionada de anomalias em séries temporais multivariadas industriais (**SKAB**, 8 sensores @ `1 Hz`, `32.947` janelas de teste no protocolo `warmup_100`) entre:
- **Nuvem (`Teacher` ConvAE `float32`):** servido em Docker + FastAPI no **Google Cloud Run** (`southamerica-east1`) via `HTTPS POST /predict`.
- **Borda (`Student + Destilação de Conhecimento + Poda Estruturada 50% + PTQ INT8`):** implantado em C/C++ com **`pico-tflmicro` + CMSIS-NN** na **BitDogLab v6.3 / Raspberry Pi Pico W (RP2040 Cortex-M0+, sem FPU)** com display OLED, LED RGB, Buzzer e publicação condicional de alertas via **MQTT**.

---

## Principais Resultados Medidos

| Métrica | Nuvem (*Teacher* `FP32`) | Borda (*Student+KD+Poda50* `INT8`) | Ganho da Borda |
|---|---:|---:|---:|
| **Latência na BitDogLab (`mean` / `p95`)** | `3.365,9 ms` / `3.523,3 ms` | **`5,538 ms` / `5,590 ms`** | **`607,8×` mais rápida** |
| **Tamanho do modelo** | `2.680,05 KB` (`.keras`) | **`7,00 KB`** (`7.168 B` TFLM `INT8`) | **`382,9×` menor** |
| **Parâmetros / MACs** | `222.056` / `2.662.400` | **`1.620` / `22.976`** | **`137,1×` / `115,9×` menor** |
| **RAM de inferência (`RSS` vs `tensor_arena`)** | `555,2 MB` | **`2,43 KB`** (`2.484 B`) | **`233.956×` menor** |
| **Tráfego TX (20 amostras pareadas)** | `46.608 B` (`HTTPS`) | **`565 B`** (`6` alertas `MQTT`) | **`82,5×` menos TX** |
| **Energia estimada / janela (datasheet)** | `1.444,0 mJ` | **`0,512 mJ`** | **`2.822×` menor** |
| **`ROC-AUC` / `PR-AUC` (`32.947` janelas)** | `0,6800` / `0,5705` | **`0,7517` / `0,6731`** | **`+0,0717` / `+0,1026`** |
| **`F1-Score` (`p99` / `p95`, `32.947` janelas)** | `0,3682` / `0,5174` | **`0,4861` / `0,6009`** | **`+0,1179` / `+0,0836`** |

![Síntese Executiva Borda vs Nuvem](docs/figures/03_gains_summary.png)

---

## Notebooks Executados

1. [notebooks/01_eda_skab.ipynb](notebooks/01_eda_skab.ipynb) — EDA e definição dos protocolos (`anomaly_free`, `multi_regime`, `warmup_100`)
2. [notebooks/02_ablation_tinyml.ipynb](notebooks/02_ablation_tinyml.ipynb) — Estudo de ablação multi-seed (`2024, 2022, 2013, 2006, 1990`), KD, Poda Estruturada e `PTQ INT8`
3. [notebooks/03_benchmark_edge_vs_cloud.ipynb](notebooks/03_benchmark_edge_vs_cloud.ipynb) — Benchmark Final Borda × Nuvem, tráfego 24h e análise energética

---

## Estrutura do Repositório

- `docs/figures/` — gráficos gerados pelos notebooks e pelo benchmark final (`01_*`, `02_*`, `03_*`)

- `data/` — download e janelamento causal (`32 × 8`) do SKAB sem vazamento (`prepare_skab.py`)
- `model/` — arquiteturas (`Conv2D(k, 1)`), treino *Teacher*, Destilação (*KD*), Poda Estruturada, Quantização `INT8` TFLM e exportação de headers C++
- `cloud/` — API FastAPI (`POST /predict`, `GET /health`), `Dockerfile` e deploy no Google Cloud Run (`deploy_cloud_run.sh`)
- `firmware/pico_w_skab/` — projeto C/C++ Pico SDK + `pico-tflmicro` (`skab_edge_bench.uf2` offline + `skab_bitdoglab_demo.uf2` com Wi-Fi, HTTPS TLS `MBEDTLS_ECP_NIST_OPTIM`, MQTT, OLED `SSD1306`, RGB, Buzzer e Botões)
  - *Nota:* copie `firmware/pico_w_skab/include/wifi_secrets.example.h` para `wifi_secrets.h` (ignorado pelo Git) antes de compilar a demo conectada.
- `benchmark/` — logs reais da BitDogLab (`paired_edge_vs_cloud_log.txt`), script reprodutível (`run_final_benchmark.py`) e dados consolidados (`final_benchmark_summary.json`, `final_comparison_table.csv`)
- `scripts/` — orquestrador de reprodução ponta-a-ponta (`reproduce_all.sh`)
- `Dockerfile` — container pronto (`python:3.12-slim` + `requirements-lock.txt`) para JupyterLab, pipeline ML e testes
- `tests/` — suíte automatizada (`test_data.py`, `test_model.py`, `test_cloud.py`, `test_benchmark.py`)

---

## Reprodução Rápida

O projeto usa **três escopos de avaliação sem *cherry-picking*** (todos com `seed=2024`):
- **`32.947` janelas (`warmup_100`):** avaliação completa de qualidade (`ROC-AUC`, `PR-AUC`, `F1`, matrizes de confusão).
- **`20` janelas embarcadas (`skab_test_samples.h`):** `10` normais + `10` anômalas em *round-robin* estratificado (`valve1: 6`, `valve2: 6`, `other: 8`) via `model/export_c_array.py`.
- **`50` janelas no Host → Cloud Run (`cloud_host_benchmark.json`):** `25` normais + `25` anômalas amostradas sem reposição via `benchmark/run_final_benchmark.py`.

### Opção 1 — Container Docker (recomendado para revisão / independe do Python local)

Os 3 notebooks em `notebooks/` já estão salvos executados com todos os gráficos e tabelas. Para abrir o JupyterLab em container ou reproduzir toda a pipeline do zero (download do SKAB → treino → KD → poda → `INT8` → testes):

```bash
# 1. Construir a imagem de reproducao
docker build -t skab-tinyml-repro .

# 2a. Abrir os 3 notebooks no navegador (http://localhost:8888)
docker run --rm -p 8888:8888 skab-tinyml-repro

# 2b. Ou reproduzir toda a pipeline ML (seed=2024) e rodar os testes em um comando
docker run --rm skab-tinyml-repro ./scripts/reproduce_all.sh
# (Opcional: incluir as 5 seeds completas da ablacao + 24/24 testes)
docker run --rm skab-tinyml-repro ./scripts/reproduce_all.sh --full-ablation
```

### Opção 2 — Ambiente local com `uv` (Python 3.12)

```bash
# 1. Criar venv Python 3.12 com dependencias congeladas
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt

# 2. Reproduzir toda a pipeline e validar os testes
./scripts/reproduce_all.sh           # ou --full-ablation para todas as 5 seeds
.venv/bin/pytest tests/ -v
```

### Opção 3 — API Cloud Run e Firmware RP2040 / BitDogLab

```bash
# Reprocessar figuras e consolidacao do benchmark (offline ou ao vivo no Cloud Run)
.venv/bin/python benchmark/run_final_benchmark.py --skip-live-cloud

# Customizar amostras embarcadas na placa e recompilar firmwares (requer Pico SDK + ARM GCC em ~/pico/)
.venv/bin/python model/export_c_array.py --seed 2024 --n-normal 10 --n-anomaly 10
cp firmware/pico_w_skab/include/wifi_secrets.example.h firmware/pico_w_skab/include/wifi_secrets.h
./firmware/pico_w_skab/build.sh

# (Opcional) Construir container da API FastAPI na nuvem
docker build -f cloud/Dockerfile -t skab-teacher-cloud:local .
```
