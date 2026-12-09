#include "net_client.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "lwip/altcp.h"
#include "lwip/altcp_tcp.h"
#include "lwip/altcp_tls.h"
#include "lwip/apps/mqtt.h"
#include "lwip/dns.h"
#include "lwip/ip_addr.h"
#include "lwip/pbuf.h"
#include "mbedtls/ssl.h"
#include "pico/cyw43_arch.h"
#include "pico/stdlib.h"

namespace {

constexpr uint32_t kDnsTimeoutMs = 8000;
constexpr uint32_t kHttpTimeoutMs = 15000;
constexpr uint32_t kMqttTimeoutMs = 8000;

bool g_cyw43_initialized = false;
bool g_wifi_connected = false;

char g_http_req_buf[4096];
char g_http_resp_buf[1536];

struct DnsState {
    volatile bool done;
    volatile bool ok;
    ip_addr_t addr;
};

void dns_found_cb(const char* /*name*/, const ip_addr_t* ipaddr, void* arg) {
    auto* st = static_cast<DnsState*>(arg);
    if (ipaddr != nullptr) {
        st->addr = *ipaddr;
        st->ok = true;
    } else {
        st->ok = false;
    }
    st->done = true;
}

bool resolve_host(const char* host, ip_addr_t* out_addr, char* err_buf, size_t err_len) {
    DnsState st = {false, false, {}};
    cyw43_arch_lwip_begin();
    err_t err = dns_gethostbyname(host, &st.addr, dns_found_cb, &st);
    cyw43_arch_lwip_end();

    if (err == ERR_OK) {
        *out_addr = st.addr;
        return true;
    }
    if (err != ERR_INPROGRESS) {
        std::snprintf(err_buf, err_len, "dns_err_%d", static_cast<int>(err));
        return false;
    }

    const uint64_t deadline = to_ms_since_boot(get_absolute_time()) + kDnsTimeoutMs;
    while (!st.done) {
        if (to_ms_since_boot(get_absolute_time()) >= deadline) {
            std::snprintf(err_buf, err_len, "dns_timeout");
            return false;
        }
        sleep_ms(10);
    }
    if (!st.ok) {
        std::snprintf(err_buf, err_len, "dns_failed");
        return false;
    }
    *out_addr = st.addr;
    return true;
}

struct HttpClientState {
    struct altcp_pcb* pcb;
    const char* req_data;
    uint32_t req_len;
    uint32_t req_sent;
    uint32_t resp_len;
    uint64_t t_connect_start_us;
    uint64_t handshake_us;
    volatile bool connected;
    volatile bool done;
    volatile bool failed;
    char error[64];
};

void send_pending_chunks(HttpClientState* st) {
    if (st->pcb == nullptr || st->req_sent >= st->req_len) {
        return;
    }
    while (st->req_sent < st->req_len) {
        u16_t avail = altcp_sndbuf(st->pcb);
        if (avail == 0) {
            break;
        }
        uint32_t remaining = st->req_len - st->req_sent;
        u16_t chunk = (remaining < avail) ? static_cast<u16_t>(remaining) : avail;
        constexpr u16_t kMaxChunk = 1024;
        if (chunk > kMaxChunk) {
            chunk = kMaxChunk;
        }
        err_t err = altcp_write(st->pcb, st->req_data + st->req_sent, chunk, TCP_WRITE_FLAG_COPY);
        if (err == ERR_MEM) {
            break;
        }
        if (err != ERR_OK) {
            st->failed = true;
            st->done = true;
            std::snprintf(st->error, sizeof(st->error), "altcp_write_%d", static_cast<int>(err));
            return;
        }
        st->req_sent += chunk;
    }
    altcp_output(st->pcb);
}

err_t http_connected_cb(void* arg, struct altcp_pcb* /*pcb*/, err_t err) {
    auto* st = static_cast<HttpClientState*>(arg);
    st->handshake_us = time_us_64() - st->t_connect_start_us;
    if (err != ERR_OK) {
        st->failed = true;
        st->done = true;
        std::snprintf(st->error, sizeof(st->error), "tls_conn_%d", static_cast<int>(err));
        return err;
    }
    st->connected = true;
    send_pending_chunks(st);
    return ERR_OK;
}

err_t http_sent_cb(void* arg, struct altcp_pcb* /*pcb*/, u16_t /*len*/) {
    auto* st = static_cast<HttpClientState*>(arg);
    send_pending_chunks(st);
    return ERR_OK;
}

err_t http_recv_cb(void* arg, struct altcp_pcb* pcb, struct pbuf* p, err_t err) {
    auto* st = static_cast<HttpClientState*>(arg);
    if (err != ERR_OK) {
        if (p != nullptr) {
            pbuf_free(p);
        }
        st->failed = true;
        st->done = true;
        std::snprintf(st->error, sizeof(st->error), "recv_err_%d", static_cast<int>(err));
        return err;
    }
    if (p == nullptr) {
        st->done = true;
        return ERR_OK;
    }
    if (st->resp_len + 1 < sizeof(g_http_resp_buf)) {
        uint32_t space = sizeof(g_http_resp_buf) - 1 - st->resp_len;
        u16_t copy_len = (p->tot_len < space) ? p->tot_len : static_cast<u16_t>(space);
        pbuf_copy_partial(p, g_http_resp_buf + st->resp_len, copy_len, 0);
        st->resp_len += copy_len;
        g_http_resp_buf[st->resp_len] = '\0';
    }
    altcp_recved(pcb, p->tot_len);
    pbuf_free(p);

    // Se Connection: close ainda estiver aberto mas o JSON ja chegou completo, encerra rapido
    const char* body = std::strstr(g_http_resp_buf, "\r\n\r\n");
    if (body != nullptr && std::strchr(body + 4, '}') != nullptr) {
        st->done = true;
    }
    return ERR_OK;
}

void http_err_cb(void* arg, err_t err) {
    auto* st = static_cast<HttpClientState*>(arg);
    st->pcb = nullptr;
    if (!st->done) {
        st->failed = true;
        st->done = true;
        std::snprintf(st->error, sizeof(st->error), "pcb_err_%d", static_cast<int>(err));
    }
}

bool parse_json_float(const char* json, const char* key, float* out_val) {
    const char* pos = std::strstr(json, key);
    if (pos == nullptr) {
        return false;
    }
    pos += std::strlen(key);
    while (*pos == ' ' || *pos == ':' || *pos == '\t') {
        pos++;
    }
    char* end_ptr = nullptr;
    float val = std::strtof(pos, &end_ptr);
    if (end_ptr == pos) {
        return false;
    }
    *out_val = val;
    return true;
}

bool parse_json_bool(const char* json, const char* key, bool* out_val) {
    const char* pos = std::strstr(json, key);
    if (pos == nullptr) {
        return false;
    }
    pos += std::strlen(key);
    while (*pos == ' ' || *pos == ':' || *pos == '\t') {
        pos++;
    }
    if (std::strncmp(pos, "true", 4) == 0) {
        *out_val = true;
        return true;
    }
    if (std::strncmp(pos, "false", 5) == 0) {
        *out_val = false;
        return true;
    }
    return false;
}

struct MqttSyncState {
    volatile bool connected;
    volatile bool published;
    volatile bool failed;
    volatile int status;
};

void mqtt_conn_cb(mqtt_client_t* /*client*/, void* arg, mqtt_connection_status_t status) {
    auto* st = static_cast<MqttSyncState*>(arg);
    st->status = static_cast<int>(status);
    if (status == MQTT_CONNECT_ACCEPTED) {
        st->connected = true;
    } else {
        st->failed = true;
    }
}

void mqtt_pub_cb(void* arg, err_t err) {
    auto* st = static_cast<MqttSyncState*>(arg);
    if (err == ERR_OK) {
        st->published = true;
    } else {
        st->failed = true;
    }
}

}  // namespace

bool net_init_and_connect(
    const char* ssid,
    const char* password,
    uint32_t timeout_ms,
    char* ip_out,
    size_t ip_out_len
) {
    if (ip_out != nullptr && ip_out_len > 0) {
        std::snprintf(ip_out, ip_out_len, "0.0.0.0");
    }
    if (ssid == nullptr || ssid[0] == '\0') {
        g_wifi_connected = false;
        return false;
    }

    if (!g_cyw43_initialized) {
        if (cyw43_arch_init() != 0) {
            return false;
        }
        cyw43_arch_enable_sta_mode();
        g_cyw43_initialized = true;
    }

    int rc = cyw43_arch_wifi_connect_timeout_ms(
        ssid, password, CYW43_AUTH_WPA2_AES_PSK, timeout_ms);
    if (rc != 0) {
        g_wifi_connected = false;
        return false;
    }

    g_wifi_connected = true;
    if (ip_out != nullptr && ip_out_len > 0) {
        const ip4_addr_t* ip = netif_ip4_addr(netif_default);
        if (ip != nullptr) {
            std::snprintf(ip_out, ip_out_len, "%s", ip4addr_ntoa(ip));
        }
    }
    return true;
}

bool net_is_connected() {
    return g_wifi_connected;
}

bool net_cloud_predict(
    const char* host,
    uint16_t port,
    const char* path,
    const float* window_256,
    uint32_t sample_id,
    CloudPredictResult* out_res
) {
    std::memset(out_res, 0, sizeof(*out_res));
    if (!g_wifi_connected) {
        std::snprintf(out_res->error, sizeof(out_res->error), "wifi_offline");
        return false;
    }

    // Monta JSON compacto (~2.2 KB) em buffer estatico para evitar estouro de pilha
    static char json_body[3200];
    int pos = std::snprintf(json_body, sizeof(json_body), "{\"window\":[");
    for (int i = 0; i < 256; ++i) {
        pos += std::snprintf(
            json_body + pos,
            sizeof(json_body) - static_cast<size_t>(pos),
            (i == 0) ? "%.5g" : ",%.5g",
            static_cast<double>(window_256[i]));
        if (pos >= static_cast<int>(sizeof(json_body) - 80)) {
            std::snprintf(out_res->error, sizeof(out_res->error), "json_overflow");
            return false;
        }
    }
    pos += std::snprintf(
        json_body + pos,
        sizeof(json_body) - static_cast<size_t>(pos),
        "],\"device_id\":\"bitdoglab-pico-w\",\"sample_id\":%lu}",
        static_cast<unsigned long>(sample_id));

    const int req_len = std::snprintf(
        g_http_req_buf,
        sizeof(g_http_req_buf),
        "POST %s HTTP/1.1\r\n"
        "Host: %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %d\r\n"
        "Connection: close\r\n\r\n"
        "%s",
        path,
        host,
        pos,
        json_body);

    if (req_len <= 0 || req_len >= static_cast<int>(sizeof(g_http_req_buf))) {
        std::snprintf(out_res->error, sizeof(out_res->error), "http_buf_overflow");
        return false;
    }

    out_res->tx_bytes = static_cast<uint32_t>(req_len);
    g_http_resp_buf[0] = '\0';

    const uint64_t t0 = time_us_64();

    ip_addr_t server_ip;
    if (!resolve_host(host, &server_ip, out_res->error, sizeof(out_res->error))) {
        out_res->rtt_us = time_us_64() - t0;
        return false;
    }
    const double dns_ms = static_cast<double>(time_us_64() - t0) / 1000.0;

    struct altcp_tls_config* tls_conf = altcp_tls_create_config_client(nullptr, 0);
    if (tls_conf == nullptr) {
        std::snprintf(out_res->error, sizeof(out_res->error), "tls_conf_alloc");
        out_res->rtt_us = time_us_64() - t0;
        return false;
    }

    HttpClientState st = {};
    st.req_data = g_http_req_buf;
    st.req_len = static_cast<uint32_t>(req_len);
    st.t_connect_start_us = time_us_64();

    cyw43_arch_lwip_begin();
    struct altcp_pcb* pcb = altcp_tls_new(tls_conf, IPADDR_TYPE_V4);
    if (pcb == nullptr) {
        cyw43_arch_lwip_end();
        altcp_tls_free_config(tls_conf);
        std::snprintf(out_res->error, sizeof(out_res->error), "altcp_tls_new_null");
        out_res->rtt_us = time_us_64() - t0;
        return false;
    }
    st.pcb = pcb;
    mbedtls_ssl_set_hostname(static_cast<mbedtls_ssl_context*>(altcp_tls_context(pcb)), host);
    altcp_arg(pcb, &st);
    altcp_recv(pcb, http_recv_cb);
    altcp_sent(pcb, http_sent_cb);
    altcp_err(pcb, http_err_cb);
    err_t conn_err = altcp_connect(pcb, &server_ip, port, http_connected_cb);
    cyw43_arch_lwip_end();

    if (conn_err != ERR_OK) {
        cyw43_arch_lwip_begin();
        if (st.pcb != nullptr) {
            altcp_arg(st.pcb, nullptr);
            altcp_close(st.pcb);
        }
        cyw43_arch_lwip_end();
        altcp_tls_free_config(tls_conf);
        std::snprintf(out_res->error, sizeof(out_res->error), "connect_%d", static_cast<int>(conn_err));
        out_res->rtt_us = time_us_64() - t0;
        return false;
    }

    const uint64_t deadline = to_ms_since_boot(get_absolute_time()) + kHttpTimeoutMs;
    while (!st.done) {
        if (to_ms_since_boot(get_absolute_time()) >= deadline) {
            st.failed = true;
            std::snprintf(st.error, sizeof(st.error), "http_timeout");
            break;
        }
        sleep_ms(5);
    }

    const uint64_t t1 = time_us_64();
    out_res->rtt_us = t1 - t0;
    out_res->rx_bytes = st.resp_len;

    cyw43_arch_lwip_begin();
    if (st.pcb != nullptr) {
        altcp_arg(st.pcb, nullptr);
        altcp_recv(st.pcb, nullptr);
        altcp_sent(st.pcb, nullptr);
        altcp_err(st.pcb, nullptr);
        altcp_close(st.pcb);
        st.pcb = nullptr;
    }
    cyw43_arch_lwip_end();
    altcp_tls_free_config(tls_conf);

    if (st.failed && st.resp_len == 0) {
        std::snprintf(out_res->error, sizeof(out_res->error), "%s", st.error);
        printf("[TLS-DBG] dns_ms=%.1f conn=%d hs_ms=%.1f sent=%lu/%lu resp=%lu err=%s\n",
               dns_ms,
               st.connected ? 1 : 0,
               static_cast<double>(st.handshake_us) / 1000.0,
               static_cast<unsigned long>(st.req_sent),
               static_cast<unsigned long>(st.req_len),
               static_cast<unsigned long>(st.resp_len),
               st.error);
        return false;
    }

    const char* status_ptr = std::strstr(g_http_resp_buf, "HTTP/1.");
    if (status_ptr != nullptr) {
        out_res->http_status = std::atoi(status_ptr + 9);
    }

    const char* body = std::strstr(g_http_resp_buf, "\r\n\r\n");
    if (body == nullptr) {
        std::snprintf(out_res->error, sizeof(out_res->error), "http_no_body");
        return false;
    }
    body += 4;

    bool ok_mse = parse_json_float(body, "\"mse\"", &out_res->mse);
    bool ok_anom = parse_json_bool(body, "\"is_anomaly\"", &out_res->is_anomaly);
    parse_json_float(body, "\"inference_ms\"", &out_res->inference_ms);

    if (!ok_mse || !ok_anom || out_res->http_status != 200) {
        std::snprintf(out_res->error, sizeof(out_res->error), "http_%d_parse", out_res->http_status);
        return false;
    }

    out_res->ok = true;
    return true;
}

bool net_mqtt_publish_event(
    const char* broker_host,
    uint16_t broker_port,
    const char* topic,
    const char* payload,
    MqttPublishResult* out_res
) {
    std::memset(out_res, 0, sizeof(*out_res));
    if (!g_wifi_connected) {
        std::snprintf(out_res->error, sizeof(out_res->error), "wifi_offline");
        return false;
    }

    const uint64_t t0 = time_us_64();
    ip_addr_t broker_ip;
    if (!resolve_host(broker_host, &broker_ip, out_res->error, sizeof(out_res->error))) {
        out_res->latency_us = time_us_64() - t0;
        return false;
    }

    cyw43_arch_lwip_begin();
    mqtt_client_t* client = mqtt_client_new();
    cyw43_arch_lwip_end();
    if (client == nullptr) {
        std::snprintf(out_res->error, sizeof(out_res->error), "mqtt_alloc");
        out_res->latency_us = time_us_64() - t0;
        return false;
    }

    struct mqtt_connect_client_info_t ci = {};
    ci.client_id = "bitdoglab-skab-pico-w";
    ci.keep_alive = 30;

    MqttSyncState st = {};
    cyw43_arch_lwip_begin();
    err_t conn_err = mqtt_client_connect(client, &broker_ip, broker_port, mqtt_conn_cb, &st, &ci);
    cyw43_arch_lwip_end();

    if (conn_err != ERR_OK) {
        cyw43_arch_lwip_begin();
        mqtt_client_free(client);
        cyw43_arch_lwip_end();
        std::snprintf(out_res->error, sizeof(out_res->error), "mqtt_conn_%d", static_cast<int>(conn_err));
        out_res->latency_us = time_us_64() - t0;
        return false;
    }

    const uint64_t deadline_conn = to_ms_since_boot(get_absolute_time()) + kMqttTimeoutMs;
    while (!st.connected && !st.failed) {
        if (to_ms_since_boot(get_absolute_time()) >= deadline_conn) {
            st.failed = true;
            break;
        }
        sleep_ms(10);
    }

    if (!st.connected) {
        cyw43_arch_lwip_begin();
        mqtt_disconnect(client);
        mqtt_client_free(client);
        cyw43_arch_lwip_end();
        std::snprintf(out_res->error, sizeof(out_res->error), "mqtt_handshake_%d", st.status);
        out_res->latency_us = time_us_64() - t0;
        return false;
    }

    const u16_t plen = static_cast<u16_t>(std::strlen(payload));
    out_res->tx_bytes = static_cast<uint32_t>(std::strlen(topic)) + plen + 4;

    cyw43_arch_lwip_begin();
    err_t pub_err = mqtt_publish(client, topic, payload, plen, 0, 0, mqtt_pub_cb, &st);
    cyw43_arch_lwip_end();

    if (pub_err == ERR_OK) {
        const uint64_t deadline_pub = to_ms_since_boot(get_absolute_time()) + kMqttTimeoutMs;
        while (!st.published && !st.failed) {
            if (to_ms_since_boot(get_absolute_time()) >= deadline_pub) {
                st.failed = true;
                break;
            }
            sleep_ms(5);
        }
    } else {
        st.failed = true;
    }

    cyw43_arch_lwip_begin();
    mqtt_disconnect(client);
    mqtt_client_free(client);
    cyw43_arch_lwip_end();

    out_res->latency_us = time_us_64() - t0;
    if (st.failed || !st.published) {
        std::snprintf(out_res->error, sizeof(out_res->error), "mqtt_pub_fail");
        return false;
    }

    out_res->ok = true;
    return true;
}
