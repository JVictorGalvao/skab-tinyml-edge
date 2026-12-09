#ifndef NET_CLIENT_H
#define NET_CLIENT_H

#include <cstddef>
#include <cstdint>

struct CloudPredictResult {
    bool ok;
    float mse;
    bool is_anomaly;
    float inference_ms;
    uint64_t rtt_us;
    uint32_t tx_bytes;
    uint32_t rx_bytes;
    int http_status;
    char error[64];
};

struct MqttPublishResult {
    bool ok;
    uint64_t latency_us;
    uint32_t tx_bytes;
    char error[64];
};

bool net_init_and_connect(
    const char* ssid,
    const char* password,
    uint32_t timeout_ms,
    char* ip_out,
    size_t ip_out_len
);

bool net_is_connected();

bool net_cloud_predict(
    const char* host,
    uint16_t port,
    const char* path,
    const float* window_256,
    uint32_t sample_id,
    CloudPredictResult* out_res
);

bool net_mqtt_publish_event(
    const char* broker_host,
    uint16_t broker_port,
    const char* topic,
    const char* payload,
    MqttPublishResult* out_res
);

#endif  // NET_CLIENT_H
