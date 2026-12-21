#pragma once

#include "feature_config.h"

// Computes the same features as python/features.py, in the same order:
// for each axis: RMS, peak-to-peak, then log10 FFT band energies.
// window: kWindowSize samples x 3 axes, in g.
void ExtractFeatures(const float window[kWindowSize][3], float out[kNumFeatures]);