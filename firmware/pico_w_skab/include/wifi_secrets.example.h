#ifndef WIFI_SECRETS_H
#define WIFI_SECRETS_H

// Copie este arquivo para wifi_secrets.h (gitignored) e preencha sua rede 2.4 GHz.
#define WIFI_SSID "SEU_SSID_2_4GHZ"
#define WIFI_PASSWORD "SUA_SENHA_WIFI"

// Endpoint publicado no Google Cloud Run (Etapa 4)
#define CLOUD_HOST "skab-teacher-cloud-5bmxp6jwoa-rj.a.run.app"
#define CLOUD_PORT 443
#define CLOUD_PATH "/predict"

// Broker MQTT publico para eventos na borda (apenas alertas compactos)
#define MQTT_BROKER_HOST "broker.hivemq.com"
#define MQTT_BROKER_PORT 1883
#define MQTT_TOPIC "skab/bitdoglab/events"

#endif  // WIFI_SECRETS_H
