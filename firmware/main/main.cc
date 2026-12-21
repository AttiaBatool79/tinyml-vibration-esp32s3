#include <algorithm>
#include <cmath>

#include "esp_log.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

#include "feature_config.h"
#include "features.h"
#include "model_data.h"
#include "test_windows.h"

namespace {

constexpr const char* kTag = "tinyml";
constexpr int kArenaSize = 8 * 1024;
alignas(16) uint8_t tensor_arena[kArenaSize];

}  // namespace

extern "C" void app_main(void) {
       const tflite::Model* model = tflite::GetModel(g_model_data);
    ESP_LOGI(kTag, "Model schema version %lu", static_cast<unsigned long>(model->version()));

    static tflite::MicroMutableOpResolver<4> resolver;
    resolver.AddFullyConnected();
    resolver.AddRelu();
    resolver.AddSoftmax();
    resolver.AddReshape();

    static tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, kArenaSize);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(kTag, "AllocateTensors failed, increase kArenaSize");
        return;
    }
    ESP_LOGI(kTag, "Model %u bytes, arena used %u of %d bytes",
             static_cast<unsigned>(g_model_data_len),
             static_cast<unsigned>(interpreter.arena_used_bytes()), kArenaSize);

    TfLiteTensor* input = interpreter.input(0);
    TfLiteTensor* output = interpreter.output(0);
    int correct = 0;

    for (int w = 0; w < kNumTestWindows; ++w) {
        float features[kNumFeatures];
        const int64_t t0 = esp_timer_get_time();
        ExtractFeatures(kTestWindows[w], features);
        const int64_t t1 = esp_timer_get_time();

        float max_diff = 0.0f;
        for (int i = 0; i < kNumFeatures; ++i) {
            max_diff = fmaxf(max_diff, fabsf(features[i] - kTestFeatures[w][i]));
            const float norm = (features[i] - kFeatureMean[i]) / kFeatureStd[i];
            const int q = static_cast<int>(lroundf(norm / input->params.scale)) +
                          input->params.zero_point;
            input->data.int8[i] = static_cast<int8_t>(std::clamp(q, -128, 127));
        }

        if (interpreter.Invoke() != kTfLiteOk) {
            ESP_LOGE(kTag, "Invoke failed");
            return;
        }
        const int64_t t2 = esp_timer_get_time();

        int best = 0;
        for (int i = 1; i < kNumLabels; ++i) {
            if (output->data.int8[i] > output->data.int8[best]) {
                best = i;
            }
        }
        const float confidence =
            (output->data.int8[best] - output->params.zero_point) * output->params.scale;
        const bool ok = (best == kTestLabels[w]);
        correct += ok ? 1 : 0;

        ESP_LOGI(kTag, "Window %d: expected %-9s predicted %-9s (%.2f) %s | feature diff %.4f | "
                 "features %lld us, inference %lld us",
                 w, kLabels[kTestLabels[w]], kLabels[best], confidence, ok ? "OK" : "WRONG",
                 max_diff, t1 - t0, t2 - t1);
    }

    ESP_LOGI(kTag, "Self-test: %d/%d correct", correct, kNumTestWindows);
}