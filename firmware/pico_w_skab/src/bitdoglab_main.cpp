#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "hardware/gpio.h"
#include "hardware/pwm.h"
#include "pico/stdlib.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "model_params.h"
#include "net_client.h"
#include "skab_test_samples.h"
#include "ssd1306.h"
#include "wifi_secrets.h"

namespace {

// Pinagem oficial da BitDogLab v6.3
constexpr uint kLedRedPin = 13;
constexpr uint kLedGreenPin = 11;
constexpr uint kLedBluePin = 12;
constexpr uint kBuzzerAPin = 21;
constexpr uint kButtonAPin = 5;
constexpr uint kButtonBPin = 6;

// arena_used_bytes observado na Etapa 5 = 2484 B; 4 KB deixa ~2 KB de folga
constexpr int kTensorArenaSize = 4 * 1024;
alignas(16) uint8_t g_tensor_arena[kTensorArenaSize];

enum class RunMode {
    EDGE = 0,
    CLOUD = 1,
};

struct EdgeInferenceResult {
    bool ok;
    float mse;
    bool is_anomaly;
    uint64_t invoke_us;
    uint64_t total_us;
};

struct UiStatus {
    RunMode mode;
    bool wifi_ok;
    char ip[24];
    int sample_idx;
    uint8_t label_y;
    const char* group;
    float mse;
    bool is_anomaly;
    double latency_ms;
    uint32_t tx_bytes;
    char note[24];
};

uint g_buzzer_slice = 0;
constexpr uint16_t kLedPwmWrap = 999;    // 1 kHz com clock PWM em 1 MHz
constexpr uint16_t kLedBrightness = 45;  // ~4.5% de brilho para evitar ofuscamento

void set_rgb(bool r, bool g, bool b) {
    pwm_set_gpio_level(kLedRedPin, r ? kLedBrightness : 0);
    pwm_set_gpio_level(kLedGreenPin, g ? kLedBrightness : 0);
    pwm_set_gpio_level(kLedBluePin, b ? kLedBrightness : 0);
}

void beep_buzzer(uint32_t duration_ms) {
    pwm_set_gpio_level(kBuzzerAPin, 250);
    sleep_ms(duration_ms);
    pwm_set_gpio_level(kBuzzerAPin, 0);
}

void init_peripherals() {
    // PWM 1 kHz nos pinos do LED RGB (GPIO 11=slice5B, 12=slice6A, 13=slice6B)
    const uint led_pins[3] = {kLedRedPin, kLedGreenPin, kLedBluePin};
    for (uint pin : led_pins) {
        gpio_set_function(pin, GPIO_FUNC_PWM);
    }
    pwm_config led_cfg = pwm_get_default_config();
    pwm_config_set_clkdiv(&led_cfg, 125.0f);  // 1 MHz
    pwm_config_set_wrap(&led_cfg, kLedPwmWrap);
    pwm_init(pwm_gpio_to_slice_num(kLedGreenPin), &led_cfg, true);
    pwm_init(pwm_gpio_to_slice_num(kLedRedPin), &led_cfg, true);

    gpio_init(kButtonAPin);
    gpio_set_dir(kButtonAPin, GPIO_IN);
    gpio_pull_up(kButtonAPin);

    gpio_init(kButtonBPin);
    gpio_set_dir(kButtonBPin, GPIO_IN);
    gpio_pull_up(kButtonBPin);

    // PWM 2 kHz no Buzzer A (GPIO 21)
    gpio_set_function(kBuzzerAPin, GPIO_FUNC_PWM);
    g_buzzer_slice = pwm_gpio_to_slice_num(kBuzzerAPin);
    pwm_config cfg = pwm_get_default_config();
    pwm_config_set_clkdiv(&cfg, 125.0f);  // 1 MHz
    pwm_config_set_wrap(&cfg, 499);       // 2 kHz
    pwm_init(g_buzzer_slice, &cfg, true);
    pwm_set_gpio_level(kBuzzerAPin, 0);

    set_rgb(false, false, true);
    ssd1306_init();
}

void render_oled(const UiStatus& st) {
    char line[32];
    ssd1306_clear();

    ssd1306_draw_text(0, 0, "SKAB BitDogLab TinyML");
    ssd1306_draw_text(0, 1, (st.mode == RunMode::EDGE) ? "Modo: BORDA INT8" : "Modo: NUVEM HTTPS");

    if (st.wifi_ok) {
        std::snprintf(line, sizeof(line), "IP:%s", st.ip);
    } else {
        std::snprintf(line, sizeof(line), "WiFi: OFFLINE");
    }
    ssd1306_draw_text(0, 2, line);

    std::snprintf(line, sizeof(line), "Am:%02d/%d (%s) y=%u",
                  st.sample_idx + 1, SKAB_NUM_TEST_SAMPLES, st.group,
                  static_cast<unsigned int>(st.label_y));
    ssd1306_draw_text(0, 3, line);

    std::snprintf(line, sizeof(line), "MSE: %.3f", static_cast<double>(st.mse));
    ssd1306_draw_text(0, 4, line);

    if (st.note[0] != '\0') {
        ssd1306_draw_text(0, 5, st.note);
    } else {
        ssd1306_draw_text(0, 5, st.is_anomaly ? "Status: ANOMALIA!" : "Status: NORMAL");
    }

    std::snprintf(line, sizeof(line), "Lat:%.2fms TX:%luB",
                  st.latency_ms, static_cast<unsigned long>(st.tx_bytes));
    ssd1306_draw_text(0, 6, line);
    ssd1306_draw_text(0, 7, "A:Prox  B:Borda/Nuvem");
    ssd1306_show();
}

EdgeInferenceResult run_edge_sample(
    tflite::MicroInterpreter& interpreter,
    TfLiteTensor* input_tensor,
    TfLiteTensor* output_tensor,
    int sample_idx
) {
    EdgeInferenceResult res = {false, 0.0f, false, 0, 0};
    const float in_scale = input_tensor->params.scale;
    const int32_t in_zp = input_tensor->params.zero_point;
    const float out_scale = output_tensor->params.scale;
    const int32_t out_zp = output_tensor->params.zero_point;

    const uint64_t t0_tot = time_us_64();
    for (int j = 0; j < SKAB_INPUT_ELEMENTS; ++j) {
        const float x_val = kSkabTestWindows[sample_idx][j];
        const long q_raw = std::lround(x_val / in_scale) + static_cast<long>(in_zp);
        const long q_clamped = std::clamp<long>(q_raw, -128L, 127L);
        input_tensor->data.int8[j] = static_cast<int8_t>(q_clamped);
    }

    const uint64_t t0_inv = time_us_64();
    const TfLiteStatus status = interpreter.Invoke();
    const uint64_t t1_inv = time_us_64();
    if (status != kTfLiteOk) {
        return res;
    }

    float sum_sq = 0.0f;
    for (int j = 0; j < SKAB_INPUT_ELEMENTS; ++j) {
        const float y_hat =
            (static_cast<float>(output_tensor->data.int8[j]) - static_cast<float>(out_zp)) *
            out_scale;
        const float diff = kSkabTestWindows[sample_idx][j] - y_hat;
        sum_sq += diff * diff;
    }
    const float mse = sum_sq / static_cast<float>(SKAB_INPUT_ELEMENTS);
    const uint64_t t1_tot = time_us_64();

    res.ok = true;
    res.mse = mse;
    res.is_anomaly = (mse > kSkabThresholdP99);
    res.invoke_us = t1_inv - t0_inv;
    res.total_us = t1_tot - t0_tot;
    return res;
}

void execute_single_sample(
    tflite::MicroInterpreter& interpreter,
    TfLiteTensor* input_tensor,
    TfLiteTensor* output_tensor,
    UiStatus& ui
) {
    const int idx = ui.sample_idx;
    ui.label_y = kSkabTestLabels[idx];
    ui.group = kSkabTestGroups[idx];
    ui.note[0] = '\0';

    if (ui.mode == RunMode::EDGE) {
        set_rgb(false, false, true);
        EdgeInferenceResult er = run_edge_sample(interpreter, input_tensor, output_tensor, idx);
        ui.mse = er.mse;
        ui.is_anomaly = er.is_anomaly;
        ui.latency_ms = static_cast<double>(er.total_us) / 1000.0;
        ui.tx_bytes = 0;

        if (er.is_anomaly && ui.wifi_ok) {
            char mqtt_payload[128];
            std::snprintf(
                mqtt_payload,
                sizeof(mqtt_payload),
                "{\"dev\":\"pico_w\",\"sample\":%lu,\"grp\":\"%s\",\"mse\":%.4f,\"anom\":1}",
                static_cast<unsigned long>(kSkabTestSampleIndices[idx]),
                ui.group,
                static_cast<double>(er.mse));
            MqttPublishResult mr = {};
            if (net_mqtt_publish_event(MQTT_BROKER_HOST, MQTT_BROKER_PORT, MQTT_TOPIC, mqtt_payload, &mr)) {
                ui.tx_bytes = mr.tx_bytes;
            }
        }

        if (er.is_anomaly) {
            set_rgb(true, false, false);
            beep_buzzer(80);
        } else {
            set_rgb(false, true, false);
        }

        printf("[EDGE] Am %02d idx=%lu y=%u grp=%-6s mse=%.4f anom=%d inv_us=%llu tot_us=%llu tx=%lu B\n",
               idx, static_cast<unsigned long>(kSkabTestSampleIndices[idx]),
               static_cast<unsigned int>(ui.label_y), ui.group,
               static_cast<double>(er.mse), er.is_anomaly ? 1 : 0,
               static_cast<unsigned long long>(er.invoke_us),
               static_cast<unsigned long long>(er.total_us),
               static_cast<unsigned long>(ui.tx_bytes));
    } else {
        if (!ui.wifi_ok) {
            std::snprintf(ui.note, sizeof(ui.note), "Erro: WiFi OFFLINE");
            ui.mse = 0.0f;
            ui.is_anomaly = false;
            ui.latency_ms = 0.0;
            ui.tx_bytes = 0;
            set_rgb(true, false, false);
            render_oled(ui);
            printf("[CLOUD] WiFi offline. Preencha wifi_secrets.h ou troque para BORDA.\n");
            return;
        }

        set_rgb(false, false, true);
        std::snprintf(ui.note, sizeof(ui.note), "Consultando Nuvem...");
        render_oled(ui);

        CloudPredictResult cr = {};
        bool ok = net_cloud_predict(
            CLOUD_HOST, CLOUD_PORT, CLOUD_PATH,
            kSkabTestWindows[idx], kSkabTestSampleIndices[idx], &cr);

        ui.note[0] = '\0';
        if (!ok) {
            std::snprintf(ui.note, sizeof(ui.note), "Err:%s", cr.error);
            ui.mse = 0.0f;
            ui.is_anomaly = false;
            ui.latency_ms = static_cast<double>(cr.rtt_us) / 1000.0;
            ui.tx_bytes = cr.tx_bytes;
            set_rgb(true, false, false);
            printf("[CLOUD-ERR] Am %02d err=%s rtt_ms=%.1f\n", idx, cr.error, ui.latency_ms);
        } else {
            ui.mse = cr.mse;
            ui.is_anomaly = cr.is_anomaly;
            ui.latency_ms = static_cast<double>(cr.rtt_us) / 1000.0;
            ui.tx_bytes = cr.tx_bytes;
            if (cr.is_anomaly) {
                set_rgb(true, false, false);
                beep_buzzer(80);
            } else {
                set_rgb(false, true, false);
            }
            printf("[CLOUD] Am %02d idx=%lu y=%u grp=%-6s mse=%.4f anom=%d rtt_ms=%.1f srv_ms=%.2f tx=%lu rx=%lu B\n",
                   idx, static_cast<unsigned long>(kSkabTestSampleIndices[idx]),
                   static_cast<unsigned int>(ui.label_y), ui.group,
                   static_cast<double>(cr.mse), cr.is_anomaly ? 1 : 0,
                   ui.latency_ms, static_cast<double>(cr.inference_ms),
                   static_cast<unsigned long>(cr.tx_bytes),
                   static_cast<unsigned long>(cr.rx_bytes));
        }
    }

    render_oled(ui);
}

void run_paired_benchmark(
    tflite::MicroInterpreter& interpreter,
    TfLiteTensor* input_tensor,
    TfLiteTensor* output_tensor,
    UiStatus& ui,
    bool do_edge,
    bool do_cloud
) {
    printf("\n====================================================================\n");
    printf("[BENCHMARK] BitDogLab RP2040 (%s%s%s) | %d amostras\n",
           do_edge ? "BORDA INT8" : "",
           (do_edge && do_cloud) ? " vs " : "",
           do_cloud ? "NUVEM HTTPS" : "",
           SKAB_NUM_TEST_SAMPLES);

    double sum_edge_ms = 0.0;
    double sum_cloud_ms = 0.0;
    double sum_srv_ms = 0.0;
    uint32_t total_edge_tx = 0;
    uint32_t total_cloud_tx = 0;
    uint32_t total_cloud_rx = 0;
    int cloud_ok_count = 0;
    int agree_count = 0;

    for (int i = 0; i < SKAB_NUM_TEST_SAMPLES; ++i) {
        EdgeInferenceResult er = {};
        uint32_t edge_tx_i = 0;
        if (do_edge) {
            er = run_edge_sample(interpreter, input_tensor, output_tensor, i);
            sum_edge_ms += static_cast<double>(er.total_us) / 1000.0;
            if (er.is_anomaly && ui.wifi_ok) {
                char mqtt_payload[128];
                std::snprintf(
                    mqtt_payload,
                    sizeof(mqtt_payload),
                    "{\"dev\":\"pico_w\",\"sample\":%lu,\"grp\":\"%s\",\"mse\":%.4f,\"anom\":1}",
                    static_cast<unsigned long>(kSkabTestSampleIndices[i]),
                    kSkabTestGroups[i],
                    static_cast<double>(er.mse));
                MqttPublishResult mr = {};
                if (net_mqtt_publish_event(MQTT_BROKER_HOST, MQTT_BROKER_PORT, MQTT_TOPIC, mqtt_payload, &mr)) {
                    edge_tx_i = mr.tx_bytes;
                }
            }
            total_edge_tx += edge_tx_i;
        }

        CloudPredictResult cr = {};
        if (do_cloud && ui.wifi_ok) {
            if (net_cloud_predict(
                    CLOUD_HOST, CLOUD_PORT, CLOUD_PATH,
                    kSkabTestWindows[i], kSkabTestSampleIndices[i], &cr)) {
                cloud_ok_count++;
                sum_cloud_ms += static_cast<double>(cr.rtt_us) / 1000.0;
                sum_srv_ms += static_cast<double>(cr.inference_ms);
                total_cloud_tx += cr.tx_bytes;
                total_cloud_rx += cr.rx_bytes;
                if (do_edge && (er.is_anomaly == cr.is_anomaly)) {
                    agree_count++;
                }
            }
        }

        printf("[ROW %02d] idx=%-5lu y=%u grp=%-6s | edge_mse=%9.4f edge_a=%d tot_ms=%5.2f edge_tx=%3lu | cloud_ok=%d cloud_mse=%9.4f cloud_a=%d rtt_ms=%6.1f srv_ms=%5.2f cloud_tx=%4lu\n",
               i,
               static_cast<unsigned long>(kSkabTestSampleIndices[i]),
               static_cast<unsigned int>(kSkabTestLabels[i]),
               kSkabTestGroups[i],
               static_cast<double>(er.mse), er.is_anomaly ? 1 : 0,
               static_cast<double>(er.total_us) / 1000.0,
               static_cast<unsigned long>(edge_tx_i),
               cr.ok ? 1 : 0,
               static_cast<double>(cr.mse), cr.is_anomaly ? 1 : 0,
               static_cast<double>(cr.rtt_us) / 1000.0,
               static_cast<double>(cr.inference_ms),
               static_cast<unsigned long>(cr.tx_bytes));
    }

    if (do_edge) {
        printf("[BENCH-EDGE] mean_total_ms=%.3f | total_mqtt_tx_bytes=%lu (20 amostras)\n",
               sum_edge_ms / SKAB_NUM_TEST_SAMPLES,
               static_cast<unsigned long>(total_edge_tx));
    }
    if (do_cloud && cloud_ok_count > 0) {
        printf("[BENCH-CLOUD] ok=%d/%d | mean_rtt_ms=%.1f | mean_srv_ms=%.2f | total_http_tx=%lu B | total_rx=%lu B\n",
               cloud_ok_count, SKAB_NUM_TEST_SAMPLES,
               sum_cloud_ms / cloud_ok_count,
               sum_srv_ms / cloud_ok_count,
               static_cast<unsigned long>(total_cloud_tx),
               static_cast<unsigned long>(total_cloud_rx));
    }
    if (do_edge && do_cloud && cloud_ok_count > 0) {
        printf("[BENCH-COMPARE] agreement=%d/%d (%.1f%%) | speedup=%.1fx | tx_reduction=%.1fx\n",
               agree_count, cloud_ok_count,
               (100.0 * agree_count) / cloud_ok_count,
               (sum_cloud_ms / cloud_ok_count) / (sum_edge_ms / SKAB_NUM_TEST_SAMPLES),
               (total_edge_tx > 0) ? (static_cast<double>(total_cloud_tx) / total_edge_tx) : 0.0);
    }
    printf("====================================================================\n");
}

void print_help() {
    printf("\nComandos disponiveis (serial ou botoes BitDogLab):\n");
    printf("  a / Botao A (GPIO5): avancar para proxima amostra no modo atual\n");
    printf("  m / Botao B (GPIO6): alternar BORDA <-> NUVEM e reexecutar a MESMA amostra\n");
    printf("  e                  : benchmark 20 amostras em MODO BORDA\n");
    printf("  c                  : benchmark 20 amostras em MODO NUVEM (Cloud Run)\n");
    printf("  b                  : benchmark pareado BORDA vs NUVEM (20 amostras)\n");
    printf("  h                  : mostrar este menu\n");
}

}  // namespace

int main() {
    stdio_init_all();
    init_peripherals();
    tflite::InitializeTarget();

    sleep_ms(2500);
    printf("\n[BOOT] SKAB BitDogLab Demo iniciando...\n");

    const tflite::Model* model = tflite::GetModel(g_skab_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("[FATAL] Schema TFLite incompativel.\n");
        set_rgb(true, false, false);
        while (true) {
            sleep_ms(1000);
        }
    }

    static tflite::MicroMutableOpResolver<2> resolver;
    if (resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddResizeNearestNeighbor() != kTfLiteOk) {
        printf("[FATAL] Erro ao registrar operadores.\n");
        set_rgb(true, false, false);
        while (true) {
            sleep_ms(1000);
        }
    }

    static tflite::MicroInterpreter interpreter(
        model, resolver, g_tensor_arena, kTensorArenaSize);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        printf("[FATAL] AllocateTensors falhou.\n");
        set_rgb(true, false, false);
        while (true) {
            sleep_ms(1000);
        }
    }

    TfLiteTensor* input_tensor = interpreter.input(0);
    TfLiteTensor* output_tensor = interpreter.output(0);
    printf("[TFLM] arena_used_bytes=%u / %d\n",
           static_cast<unsigned int>(interpreter.arena_used_bytes()), kTensorArenaSize);

    UiStatus ui = {};
    ui.mode = RunMode::EDGE;
    std::snprintf(ui.ip, sizeof(ui.ip), "0.0.0.0");
    ui.group = kSkabTestGroups[0];
    std::snprintf(ui.note, sizeof(ui.note), "Conectando WiFi...");
    render_oled(ui);

    if (WIFI_SSID[0] != '\0') {
        printf("[WIFI] Conectando em '%s'...\n", WIFI_SSID);
        ui.wifi_ok = net_init_and_connect(WIFI_SSID, WIFI_PASSWORD, 20000, ui.ip, sizeof(ui.ip));
        printf("[WIFI] %s (IP=%s)\n", ui.wifi_ok ? "CONECTADO" : "FALHOU", ui.ip);
    } else {
        ui.wifi_ok = false;
        printf("[WIFI] WIFI_SSID vazio em wifi_secrets.h (rodando em modo local).\n");
    }

    execute_single_sample(interpreter, input_tensor, output_tensor, ui);
    print_help();

    bool prev_a = true;
    bool prev_b = true;

    while (true) {
        int ch = getchar_timeout_us(0);
        if (ch == 'a' || ch == 'A') {
            ui.sample_idx = (ui.sample_idx + 1) % SKAB_NUM_TEST_SAMPLES;
            execute_single_sample(interpreter, input_tensor, output_tensor, ui);
        } else if (ch == 'm' || ch == 'M') {
            ui.mode = (ui.mode == RunMode::EDGE) ? RunMode::CLOUD : RunMode::EDGE;
            printf("[MODE] Agora em %s (reexecutando Am %02d)\n",
                   (ui.mode == RunMode::EDGE) ? "BORDA INT8" : "NUVEM HTTPS",
                   ui.sample_idx + 1);
            execute_single_sample(interpreter, input_tensor, output_tensor, ui);
        } else if (ch == 'e' || ch == 'E') {
            run_paired_benchmark(interpreter, input_tensor, output_tensor, ui, true, false);
        } else if (ch == 'c' || ch == 'C') {
            run_paired_benchmark(interpreter, input_tensor, output_tensor, ui, false, true);
        } else if (ch == 'b' || ch == 'B') {
            run_paired_benchmark(interpreter, input_tensor, output_tensor, ui, true, true);
        } else if (ch == 'h' || ch == 'H') {
            print_help();
        }

        bool btn_a = gpio_get(kButtonAPin);
        if (prev_a && !btn_a) {
            sleep_ms(30);
            if (!gpio_get(kButtonAPin)) {
                ui.sample_idx = (ui.sample_idx + 1) % SKAB_NUM_TEST_SAMPLES;
                execute_single_sample(interpreter, input_tensor, output_tensor, ui);
            }
        }
        prev_a = btn_a;

        bool btn_b = gpio_get(kButtonBPin);
        if (prev_b && !btn_b) {
            sleep_ms(30);
            if (!gpio_get(kButtonBPin)) {
                ui.mode = (ui.mode == RunMode::EDGE) ? RunMode::CLOUD : RunMode::EDGE;
                printf("[BTN-B] Modo alterado para %s (reexecutando Am %02d)\n",
                       (ui.mode == RunMode::EDGE) ? "BORDA INT8" : "NUVEM HTTPS",
                       ui.sample_idx + 1);
                execute_single_sample(interpreter, input_tensor, output_tensor, ui);
            }
        }
        prev_b = btn_b;

        sleep_ms(20);
    }
}
