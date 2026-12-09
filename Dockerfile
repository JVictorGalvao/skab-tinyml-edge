FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

COPY requirements.txt requirements-lock.txt ./
RUN pip install --no-cache-dir -r requirements.txt httpx

COPY README.md .gitignore ./
COPY data/*.py ./data/
COPY model ./model/
COPY cloud ./cloud/
COPY benchmark ./benchmark/
COPY scripts ./scripts/
COPY notebooks ./notebooks/
COPY tests ./tests/
COPY docs/figures ./docs/figures/
COPY firmware/pico_w_skab/CMakeLists.txt firmware/pico_w_skab/build.sh ./firmware/pico_w_skab/
COPY firmware/pico_w_skab/include/lwipopts.h \
     firmware/pico_w_skab/include/mbedtls_config.h \
     firmware/pico_w_skab/include/model_data.h \
     firmware/pico_w_skab/include/model_params.h \
     firmware/pico_w_skab/include/skab_test_samples.h \
     firmware/pico_w_skab/include/wifi_secrets.example.h \
     ./firmware/pico_w_skab/include/
COPY firmware/pico_w_skab/src ./firmware/pico_w_skab/src/

RUN chmod +x scripts/reproduce_all.sh firmware/pico_w_skab/build.sh cloud/deploy_cloud_run.sh \
    && mkdir -p data/raw data/processed artifacts

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--IdentityProvider.token="]
