// upydnet-esp-example: ESP32-S3 / ESP32-P4 reference application.
//
// Loads the quantized µPyD-Net model from a flash partition, runs inference
// on a hardcoded 48x48 RGB test image, and prints the resulting depth map
// as ASCII art over UART along with profiling info.
//
// Build configurations:
//   idf.py set-target esp32s3 && idf.py build
//   idf.py set-target esp32p4 && idf.py build

#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>

#include "esp_log.h"
#include "esp_psram.h"
#include "esp_chip_info.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "dl_model_base.hpp"
#include "dl_tensor_base.hpp"

#include "test_image.h"

static const char *TAG = "upydnet";

// ASCII gradient: dense -> sparse, used to visualise the depth output.
// We cluster output values into bins by depth quantile and pick one of
// these characters per cell.
static const char *DEPTH_GLYPHS[] = {" ", "░", "▒", "▓", "█"};
constexpr int N_GLYPHS = sizeof(DEPTH_GLYPHS) / sizeof(DEPTH_GLYPHS[0]);

namespace {

void log_chip_and_memory()
{
    esp_chip_info_t chip;
    esp_chip_info(&chip);
    const char *family = (chip.model == CHIP_ESP32S3)   ? "ESP32-S3"
                        : (chip.model == CHIP_ESP32P4)  ? "ESP32-P4"
                        : "unknown";
    ESP_LOGI(TAG, "chip: %s, %d core(s), revision %d.%d", family,
             chip.cores, chip.revision / 100, chip.revision % 100);

    size_t internal_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    size_t spiram_free   = heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    ESP_LOGI(TAG, "free internal SRAM: %u B (%.1f KiB)",
             (unsigned)internal_free, internal_free / 1024.0);
    ESP_LOGI(TAG, "free PSRAM:         %u B (%.1f KiB)",
             (unsigned)spiram_free, spiram_free / 1024.0);
}

// Quantize the embedded uint8 RGB test image into the model's int8 input
// tensor. The image is HWC ([H][W][C] flat), and the .info shows the model
// expects 1x48x48x3 INT8 with exponent -7 (scale = 2^-7 = 1/128).
//
// Pipeline: uint8 [0,255]  ->  float [0,1]  ->  int8 = round(float / scale).
void fill_input_from_test_image(dl::TensorBase *input)
{
    const int H = UPYDNET_TEST_IMAGE_H;
    const int W = UPYDNET_TEST_IMAGE_W;
    const int C = UPYDNET_TEST_IMAGE_C;
    const int N = H * W * C;
    if ((int)input->size != N) {
        ESP_LOGE(TAG, "test image size %d != input tensor size %d",
                 N, (int)input->size);
        abort();
    }

    int8_t *dst = static_cast<int8_t *>(input->data);
    const float scale_inv = static_cast<float>(1 << -input->exponent); // = 1 / 2^exp
    for (int i = 0; i < N; ++i) {
        float f = static_cast<float>(upydnet_test_image[i]) / 255.0f;
        int q = static_cast<int>(roundf(f * scale_inv));
        if (q > 127)  q = 127;
        if (q < -128) q = -128;
        dst[i] = static_cast<int8_t>(q);
    }
}

// Print the (float-dequantized) depth map as ASCII art. We bin output values
// into N_GLYPHS quantiles so the rendering is robust to the model's
// unnormalised output range.
void print_depth_ascii(const std::vector<float> &depth, int H, int W)
{
    std::vector<float> sorted = depth;
    std::sort(sorted.begin(), sorted.end());
    auto threshold = [&](int k) {
        size_t idx = (sorted.size() - 1) * k / N_GLYPHS;
        return sorted[idx];
    };

    printf("--- depth map (%dx%d, ASCII):\n", H, W);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float v = depth[r * W + c];
            int g = N_GLYPHS - 1;
            for (int k = 1; k < N_GLYPHS; ++k) {
                if (v < threshold(k)) { g = k - 1; break; }
            }
            printf("%s", DEPTH_GLYPHS[g]);
        }
        printf("\n");
    }
    fflush(stdout);
}

void dequantize_output(dl::TensorBase *out, std::vector<float> &dst)
{
    const float scale = static_cast<float>(1.0 / (1 << -out->exponent)); // 2^exp
    int8_t *src = static_cast<int8_t *>(out->data);
    dst.resize(out->size);
    for (size_t i = 0; i < out->size; ++i) {
        dst[i] = src[i] * scale;
    }
}

void time_inference(dl::Model *model, int warmups, int iters)
{
    // Warm-up.
    for (int i = 0; i < warmups; ++i) {
        model->run();
    }

    // Timed runs.
    std::vector<int64_t> us; us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        int64_t t0 = esp_timer_get_time();
        model->run();
        us.push_back(esp_timer_get_time() - t0);
    }

    int64_t sum = 0; int64_t mn = us[0]; int64_t mx = us[0];
    for (auto x : us) { sum += x; if (x < mn) mn = x; if (x > mx) mx = x; }
    double mean = (double)sum / (double)iters;
    double var = 0;
    for (auto x : us) { double d = (double)x - mean; var += d * d; }
    var /= (double)iters;
    double sd = sqrt(var);

    ESP_LOGI(TAG, "latency over %d iters: mean=%.0f us  stdev=%.0f us  "
                  "min=%lld us  max=%lld us  (%.1f FPS at the mean)",
             iters, mean, sd, (long long)mn, (long long)mx, 1e6 / mean);
}

} // namespace

extern "C" void app_main(void)
{
    log_chip_and_memory();

    // Construct the model from the named flash partition. The third
    // arg is the model "version" within the partition (0 = first model).
    // The brief asks for ~200 KB internal RAM budget; with the GREEDY
    // memory manager and `internal_ram_in_use=false`, ESP-DL is free to
    // place activations in PSRAM if internal RAM is exhausted.
    ESP_LOGI(TAG, "loading model from flash partition `model`...");
    dl::Model *model = new dl::Model("model",
                                     fbs::MODEL_LOCATION_IN_FLASH_PARTITION,
                                     0,
                                     dl::MEMORY_MANAGER_GREEDY,
                                     nullptr,
                                     false);

    // Verify the model loaded correctly: this compares the inference output
    // against the test_values that were embedded at quantization time
    // (export_test_values=True in scripts/quantize.py). On a freshly
    // flashed model with the right rounding mode, this passes.
    ESP_LOGI(TAG, "running embedded test_values check (model->test()) ...");
    esp_err_t test_err = model->test();
    if (test_err == ESP_OK) {
        ESP_LOGI(TAG, "model->test() passed: on-device output matches "
                      "host-side reference within tolerance.");
    } else {
        ESP_LOGE(TAG, "model->test() FAILED (err=%d). On-device runtime is "
                      "configured differently from the quantization-time "
                      "reference. Check rounding mode / target match.",
                 test_err);
    }

    // Fetch input/output handles.
    auto inputs  = model->get_inputs();
    auto outputs = model->get_outputs();
    dl::TensorBase *in  = inputs.begin()->second;
    dl::TensorBase *out = outputs.begin()->second;

    // dl::ExponentInfo has operator int() for implicit conversion, but
    // variadic printf arguments do not trigger user-defined conversions.
    int in_exp  = static_cast<int>(in->exponent);
    int out_exp = static_cast<int>(out->exponent);
    ESP_LOGI(TAG, "input  tensor: size=%u, exponent=%d (scale = 2^%d)",
             (unsigned)in->size,  in_exp,  in_exp);
    ESP_LOGI(TAG, "output tensor: size=%u, exponent=%d (scale = 2^%d)",
             (unsigned)out->size, out_exp, out_exp);

    // Feed in our test image, run once for correctness.
    fill_input_from_test_image(in);
    model->run();

    // Render the result as ASCII art for visual sanity-checking.
    std::vector<float> depth;
    dequantize_output(out, depth);
    int H = UPYDNET_TEST_IMAGE_H, W = UPYDNET_TEST_IMAGE_W;
    print_depth_ascii(depth, H, W);

    // Time it.
    ESP_LOGI(TAG, "warming up + timing 100 iterations...");
    time_inference(model, /*warmups=*/10, /*iters=*/100);

    // Detailed profiling. profile() prints per-module + memory together.
    ESP_LOGI(TAG, "ESP-DL profile:");
    model->profile();

    delete model;
    ESP_LOGI(TAG, "done. spinning forever.");
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(10000));
    }
}
