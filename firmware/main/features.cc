#include "features.h"

#include <cmath>

namespace {

constexpr float kPi = 3.14159265358979f;
constexpr float kBinHz = static_cast<float>(kSampleRateHz) / kWindowSize;

float cos_table[kWindowSize];
float sin_table[kWindowSize];
float hann[kWindowSize];
bool tables_ready = false;

void InitTables() {
    for (int n = 0; n < kWindowSize; ++n) {
        cos_table[n] = cosf(2.0f * kPi * n / kWindowSize);
        sin_table[n] = sinf(2.0f * kPi * n / kWindowSize);
        hann[n] = 0.5f - 0.5f * cosf(2.0f * kPi * n / (kWindowSize - 1));  // same as np.hanning
    }
    tables_ready = true;
}

}  // namespace

void ExtractFeatures(const float window[kWindowSize][3], float out[kNumFeatures]) {
    if (!tables_ready) {
        InitTables();
    }

    float x[kWindowSize];
    int idx = 0;

    for (int axis = 0; axis < 3; ++axis) {
        // Remove the mean (gravity and tilt)
        float mean = 0.0f;
        for (int n = 0; n < kWindowSize; ++n) {
            mean += window[n][axis];
        }
        mean /= kWindowSize;

        float sum_sq = 0.0f;
        float max_v = -1e9f;
        float min_v = 1e9f;
        for (int n = 0; n < kWindowSize; ++n) {
            x[n] = window[n][axis] - mean;
            sum_sq += x[n] * x[n];
            max_v = fmaxf(max_v, x[n]);
            min_v = fminf(min_v, x[n]);
        }
        out[idx++] = sqrtf(sum_sq / kWindowSize);  // RMS
        out[idx++] = max_v - min_v;                // peak-to-peak

        // DFT of the Hann-windowed signal, bins 0..N/2 (1 Hz per bin)
        float band_power[kNumBands] = {};
        for (int k = 0; k <= kWindowSize / 2; ++k) {
            float re = 0.0f;
            float im = 0.0f;
            for (int n = 0; n < kWindowSize; ++n) {
                const float v = x[n] * hann[n];
                const int t = (k * n) % kWindowSize;
                re += v * cos_table[t];
                im -= v * sin_table[t];
            }
            const float power = (re * re + im * im) / kWindowSize;
            const float freq = k * kBinHz;
            for (int b = 0; b < kNumBands; ++b) {
                if (freq >= kBandsHz[b][0] && freq < kBandsHz[b][1]) {
                    band_power[b] += power;
                }
            }
        }
        for (int b = 0; b < kNumBands; ++b) {
            out[idx++] = log10f(band_power[b] + 1e-6f);
        }
    }
}