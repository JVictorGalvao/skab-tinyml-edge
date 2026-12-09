#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "hardware/gpio.h"
#include "pico/stdlib.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "model_params.h"
#include "skab_test_samples.h"

namespace {

// Pinagem oficial da BitDogLab v6.3
constexpr uint kLedRedPin = 13;
constexpr uint kLedGreenPin = 11;
constexpr uint kLedBluePin = 12;
constexpr uint kButtonAPin = 5;

constexpr int kTensorArenaSize = 24 * 1024;
alignas(16) uint8_t g_tensor_arena[kTensorArenaSize];

void set_rgb(bool r, bool g, bool b) {
    gpio_put(kLedRedPin, r ? 1 : 0);
    gpio_put(kLedGreenPin, g ? 1 : 0);
    gpio_put(kLedBluePin, b ? 1 : 0);
}

void init_gpio() {
    gpio_init(kLedRedPin);
    gpio_set_dir(kLedRedPin, GPIO_OUT);
    gpio_init(kLedGreenPin);
    gpio_set_dir(kLedGreenPin, GPIO_OUT);
    gpio_init(kLedBluePin);
    gpio_set_dir(kLedBluePin, GPIO_OUT);

    gpio_init(kButtonAPin);
    gpio_set_dir(kButtonAPin, GPIO_IN);
    gpio_pull_up(kButtonAPin);

    set_rgb(false, false, true);
}

uint64_t percentile_sorted(const uint64_t* sorted_vals, int n, int pct) {
    if (n <= 0) {
        return 0;
    }
    int idx = (pct * (n - 1)) / 100;
    return sorted_vals[idx];
}

int run_benchmark(
    tflite::MicroInterpreter& interpreter,
    TfLiteTensor* input_tensor,
    TfLiteTensor* output_tensor
) {
    const float in_scale = input_tensor->params.scale;
    const int32_t in_zp = input_tensor->params.zero_point;
    const float out_scale = output_tensor->params.scale;
    const int32_t out_zp = output_tensor->params.zero_point;

    uint64_t invoke_us[SKAB_NUM_TEST_SAMPLES];
    uint64_t total_us[SKAB_NUM_TEST_SAMPLES];

    double sum_abs_err = 0.0;
    double max_abs_err = 0.0;
    int match_p99 = 0;
    int match_p95 = 0;

    printf("\n============================================================\n");
    printf("[SKAB-EDGE] TinyML Benchmark no RP2040 (INT8 + CMSIS-NN)\n");
    printf("[MODEL] flatbuffer_bytes=%u | arena_used_bytes=%u / %d\n",
           g_skab_model_data_len,
           static_cast<unsigned int>(interpreter.arena_used_bytes()),
           kTensorArenaSize);
    printf("[QUANT] in=(scale=%.8f, zp=%ld) | out=(scale=%.8f, zp=%ld)\n",
           static_cast<double>(in_scale), static_cast<long>(in_zp),
           static_cast<double>(out_scale), static_cast<long>(out_zp));
    printf("[THRESH] p99=%.6f | p95=%.6f | samples=%d\n",
           static_cast<double>(kSkabThresholdP99),
           static_cast<double>(kSkabThresholdP95),
           SKAB_NUM_TEST_SAMPLES);

    set_rgb(false, false, true);

    for (int s = 0; s < SKAB_NUM_TEST_SAMPLES; ++s) {
        const uint64_t t0_tot = time_us_64();

        for (int j = 0; j < SKAB_INPUT_ELEMENTS; ++j) {
            const float x_val = kSkabTestWindows[s][j];
            const long q_raw = std::lround(x_val / in_scale) + static_cast<long>(in_zp);
            const long q_clamped = std::clamp<long>(q_raw, -128L, 127L);
            input_tensor->data.int8[j] = static_cast<int8_t>(q_clamped);
        }

        const uint64_t t0_inv = time_us_64();
        const TfLiteStatus status = interpreter.Invoke();
        const uint64_t t1_inv = time_us_64();

        if (status != kTfLiteOk) {
            printf("[ERROR] Invoke() falhou na amostra %d (status=%d)\n", s, static_cast<int>(status));
            set_rgb(true, false, false);
            return 1;
        }

        float sum_sq = 0.0f;
        for (int j = 0; j < SKAB_INPUT_ELEMENTS; ++j) {
            const float y_hat =
                (static_cast<float>(output_tensor->data.int8[j]) - static_cast<float>(out_zp)) *
                out_scale;
            const float diff = kSkabTestWindows[s][j] - y_hat;
            sum_sq += diff * diff;
        }
        const float mse = sum_sq / static_cast<float>(SKAB_INPUT_ELEMENTS);
        const uint64_t t1_tot = time_us_64();

        invoke_us[s] = t1_inv - t0_inv;
        total_us[s] = t1_tot - t0_tot;

        const uint8_t pred_p99 = (mse > kSkabThresholdP99) ? 1 : 0;
        const uint8_t pred_p95 = (mse > kSkabThresholdP95) ? 1 : 0;
        if (pred_p99 == kSkabTestExpectedPredP99[s]) {
            match_p99++;
        }
        if (pred_p95 == kSkabTestExpectedPredP95[s]) {
            match_p95++;
        }

        const double abs_err = std::fabs(static_cast<double>(mse) - static_cast<double>(kSkabTestExpectedMse[s]));
        sum_abs_err += abs_err;
        if (abs_err > max_abs_err) {
            max_abs_err = abs_err;
        }

        printf("[SAMPLE %02d] idx=%lu y=%u grp=%-6s mse=%.6f py=%.6f err=%.2e p99=%u(py=%u) inv_us=%llu tot_us=%llu\n",
               s,
               static_cast<unsigned long>(kSkabTestSampleIndices[s]),
               static_cast<unsigned int>(kSkabTestLabels[s]),
               kSkabTestGroups[s],
               static_cast<double>(mse),
               static_cast<double>(kSkabTestExpectedMse[s]),
               abs_err,
               static_cast<unsigned int>(pred_p99),
               static_cast<unsigned int>(kSkabTestExpectedPredP99[s]),
               static_cast<unsigned long long>(invoke_us[s]),
               static_cast<unsigned long long>(total_us[s]));
    }

    uint64_t inv_sorted[SKAB_NUM_TEST_SAMPLES];
    uint64_t tot_sorted[SKAB_NUM_TEST_SAMPLES];
    double sum_inv = 0.0;
    double sum_tot = 0.0;
    for (int s = 0; s < SKAB_NUM_TEST_SAMPLES; ++s) {
        inv_sorted[s] = invoke_us[s];
        tot_sorted[s] = total_us[s];
        sum_inv += static_cast<double>(invoke_us[s]);
        sum_tot += static_cast<double>(total_us[s]);
    }
    std::sort(inv_sorted, inv_sorted + SKAB_NUM_TEST_SAMPLES);
    std::sort(tot_sorted, tot_sorted + SKAB_NUM_TEST_SAMPLES);

    const double mean_inv = sum_inv / SKAB_NUM_TEST_SAMPLES;
    const double mean_tot = sum_tot / SKAB_NUM_TEST_SAMPLES;
    const double mae_py = sum_abs_err / SKAB_NUM_TEST_SAMPLES;

    printf("[SUMMARY] invoke_us: min=%llu mean=%.1f p50=%llu p95=%llu max=%llu\n",
           static_cast<unsigned long long>(inv_sorted[0]),
           mean_inv,
           static_cast<unsigned long long>(percentile_sorted(inv_sorted, SKAB_NUM_TEST_SAMPLES, 50)),
           static_cast<unsigned long long>(percentile_sorted(inv_sorted, SKAB_NUM_TEST_SAMPLES, 95)),
           static_cast<unsigned long long>(inv_sorted[SKAB_NUM_TEST_SAMPLES - 1]));
    printf("[SUMMARY] total_us:  min=%llu mean=%.1f p50=%llu p95=%llu max=%llu\n",
           static_cast<unsigned long long>(tot_sorted[0]),
           mean_tot,
           static_cast<unsigned long long>(percentile_sorted(tot_sorted, SKAB_NUM_TEST_SAMPLES, 50)),
           static_cast<unsigned long long>(percentile_sorted(tot_sorted, SKAB_NUM_TEST_SAMPLES, 95)),
           static_cast<unsigned long long>(tot_sorted[SKAB_NUM_TEST_SAMPLES - 1]));
    printf("[PARITY] mae_vs_python=%.6e | max_abs_err=%.6e | agree_p99=%d/%d | agree_p95=%d/%d\n",
           mae_py,
           max_abs_err,
           match_p99, SKAB_NUM_TEST_SAMPLES,
           match_p95, SKAB_NUM_TEST_SAMPLES);
    printf("============================================================\n");

    set_rgb(false, true, false);
    return 0;
}

}  // namespace

int main() {
    stdio_init_all();
    init_gpio();
    tflite::InitializeTarget();

    // Aguarda enumeração da USB CDC serial
    sleep_ms(3000);

    const tflite::Model* model = tflite::GetModel(g_skab_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("[FATAL] Versao de schema incompativel: %lu != %d\n",
               static_cast<unsigned long>(model->version()), TFLITE_SCHEMA_VERSION);
        set_rgb(true, false, false);
        while (true) {
            sleep_ms(1000);
        }
    }

    static tflite::MicroMutableOpResolver<2> resolver;
    if (resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddResizeNearestNeighbor() != kTfLiteOk) {
        printf("[FATAL] Falha ao registrar operadores TFLM.\n");
        set_rgb(true, false, false);
        while (true) {
            sleep_ms(1000);
        }
    }

    static tflite::MicroInterpreter interpreter(
        model, resolver, g_tensor_arena, kTensorArenaSize);

    if (interpreter.AllocateTensors() != kTfLiteOk) {
        printf("[FATAL] AllocateTensors() falhou (kTensorArenaSize=%d).\n", kTensorArenaSize);
        set_rgb(true, false, false);
        while (true) {
            sleep_ms(1000);
        }
    }

    TfLiteTensor* input_tensor = interpreter.input(0);
    TfLiteTensor* output_tensor = interpreter.output(0);
    if (input_tensor->bytes != SKAB_INPUT_ELEMENTS || output_tensor->bytes != SKAB_INPUT_ELEMENTS) {
        printf("[FATAL] Tamanho de tensor inesperado: in=%u out=%u esperado=%d\n",
               static_cast<unsigned int>(input_tensor->bytes),
               static_cast<unsigned int>(output_tensor->bytes),
               SKAB_INPUT_ELEMENTS);
        set_rgb(true, false, false);
        while (true) {
            sleep_ms(1000);
        }
    }

    run_benchmark(interpreter, input_tensor, output_tensor);

    uint64_t last_hint_ms = to_ms_since_boot(get_absolute_time());
    bool prev_btn = true;

    while (true) {
        int ch = getchar_timeout_us(0);
        if (ch == 'r' || ch == 'R' || ch == '\n' || ch == '\r') {
            run_benchmark(interpreter, input_tensor, output_tensor);
            last_hint_ms = to_ms_since_boot(get_absolute_time());
        }

        bool btn = gpio_get(kButtonAPin);
        if (prev_btn && !btn) {
            sleep_ms(30);
            if (!gpio_get(kButtonAPin)) {
                run_benchmark(interpreter, input_tensor, output_tensor);
                last_hint_ms = to_ms_since_boot(get_absolute_time());
            }
        }
        prev_btn = btn;

        uint64_t now_ms = to_ms_since_boot(get_absolute_time());
        if (now_ms - last_hint_ms >= 10000) {
            printf("[READY] Pressione 'r'/Enter na serial ou Botao A (GPIO5) para rodar o benchmark novamente.\n");
            last_hint_ms = now_ms;
        }
        sleep_ms(20);
    }
}
