#!/usr/bin/env bash
set -euo pipefail

if ! command -v gcloud >/dev/null 2>&1 && [ -x "${HOME}/google-cloud-sdk/bin/gcloud" ]; then
  export PATH="${HOME}/google-cloud-sdk/bin:${PATH}"
fi

if ! command -v gcloud >/dev/null 2>&1; then
  echo "Erro: gcloud CLI nao encontrada no PATH."
  echo "Instale o Google Cloud SDK e rode: gcloud auth login"
  exit 1
fi

PROJECT_ID="${PROJECT_ID:-${1:-$(gcloud config get-value project 2>/dev/null || true)}}"
SERVICE_NAME="${SERVICE_NAME:-skab-teacher-cloud}"
REGION="${REGION:-southamerica-east1}"
REPO_NAME="${REPO_NAME:-skab-models}"

if [ -z "${PROJECT_ID}" ]; then
  echo "Uso: PROJECT_ID=seu-projeto-gcp ./cloud/deploy_cloud_run.sh"
  echo "Ou:  ./cloud/deploy_cloud_run.sh seu-projeto-gcp"
  exit 1
fi

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${SERVICE_NAME}:latest"

echo "1) Verificando repositorio Artifact Registry (${REPO_NAME} em ${REGION})"
if ! gcloud artifacts repositories describe "${REPO_NAME}" \
  --project "${PROJECT_ID}" \
  --location "${REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${REPO_NAME}" \
    --project "${PROJECT_ID}" \
    --location "${REGION}" \
    --repository-format=docker \
    --description="Imagens Docker do projeto SKAB TinyML"
fi

echo "2) Build da imagem no Cloud Build: ${IMAGE_URI}"
gcloud builds submit \
  --project "${PROJECT_ID}" \
  --config /dev/stdin . <<EOF
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-f', 'cloud/Dockerfile', '-t', '${IMAGE_URI}', '.']
images:
  - '${IMAGE_URI}'
EOF

echo "3) Deploy no Google Cloud Run (${REGION})"
gcloud run deploy "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --platform managed \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 2 \
  --allow-unauthenticated

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --format 'value(status.url)')"

echo ""
echo "Servico publicado em: ${SERVICE_URL}"
echo "Teste /health: curl -s ${SERVICE_URL}/health"
