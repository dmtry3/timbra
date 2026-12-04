#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace timbra {

// 60-harmonic additive synthesizer matching Magenta DDSP-VST at 16 kHz (160-sample / 10 ms hop).
class HarmonicSynth {
public:
    static constexpr size_t kNumHarmonics = 60;
    static constexpr size_t kHopSize = 160;
    static constexpr float  kSampleRate = 16000.0f;

    HarmonicSynth() {
        reset();
    }

    void reset() {
        prevF0_ = 0.0f;
        hasPrevF0_ = false;
        prevPhase_ = 0.0f;
        prevAmps_.fill(0.0f);
        output_.fill(0.0f);
    }

    // Render kHopSize samples at 16 kHz.
    // rawHarmonics: 60 values from DDSP decoder (will not be mutated).
    // amplitude: overall harmonic amplitude from decoder * harmonicGain * gate.
    // f0Hz: target fundamental frequency in Hz.
    // brightnessNorm: -1.0 .. +1.0 spectral tilt across harmonics.
    // outDisplayHarmonics: optional 16-element array filled with normalized display heights [0..1].
    const std::array<float, kHopSize>& render(const float* rawHarmonics,
                                              float amplitude,
                                              float f0Hz,
                                              float brightnessNorm,
                                              float* outDisplayHarmonics = nullptr) {
        std::array<float, kNumHarmonics> currAmps{};

        // 1. Remove harmonics above Nyquist (8 kHz at 16 kHz SR) and apply brightness tilt.
        const float nyquist = kSampleRate * 0.5f;
        const float tiltExp = brightnessNorm * 0.75f; // gentle spectral slope
        float sum = 0.0f;
        for (size_t h = 0; h < kNumHarmonics; ++h) {
            const float hNum = static_cast<float>(h + 1);
            const float freq = f0Hz * hNum;
            if (f0Hz <= 1.0f || freq >= nyquist || !std::isfinite(rawHarmonics[h]) || rawHarmonics[h] <= 0.0f) {
                currAmps[h] = 0.0f;
            } else {
                const float tilt = (tiltExp != 0.0f) ? std::pow(hNum, tiltExp) : 1.0f;
                const float val = rawHarmonics[h] * tilt;
                currAmps[h] = val;
                sum += val;
            }
        }

        // Normalize distribution so sum = 1, then scale by amplitude.
        if (sum > 1e-12f) {
            const float invSum = 1.0f / sum;
            for (size_t h = 0; h < kNumHarmonics; ++h) {
                currAmps[h] *= invSum * amplitude;
            }
        }

        // Populate 16 display bars (normalized to peak or scaled cleanly for UI).
        if (outDisplayHarmonics) {
            float maxH = 1e-6f;
            for (size_t h = 0; h < 16; ++h) {
                if (currAmps[h] > maxH) maxH = currAmps[h];
            }
            const float scale = (amplitude > 1e-4f) ? (1.0f / std::max(maxH, 0.05f)) : 0.0f;
            for (size_t h = 0; h < 16; ++h) {
                const float v = currAmps[h] * scale;
                outDisplayHarmonics[h] = std::clamp(v, 0.0f, 1.0f);
            }
        }

        // Avoid audible 20 ms frequency-sweep chirp on large note jumps (> ~2.5 semitones) or fresh starts.
        float startF0 = hasPrevF0_ ? prevF0_ : f0Hz;
        if (hasPrevF0_ && prevF0_ > 1.0f && f0Hz > 1.0f) {
            const float ratio = (f0Hz > prevF0_) ? (f0Hz / prevF0_) : (prevF0_ / f0Hz);
            if (ratio > 1.15f) {
                startF0 = f0Hz;
            }
        }
        hasPrevF0_ = (f0Hz > 1.0f);
        prevF0_ = f0Hz;

        const float twoPi = 6.28318530717958647692f;
        const float invHop = 1.0f / static_cast<float>(kHopSize);
        const float invSr = twoPi / kSampleRate;

        // Precompute interpolated fundamental phase trajectory for the hop.
        std::array<float, kHopSize> phases{};
        float phase = prevPhase_;
        for (size_t n = 0; n < kHopSize; ++n) {
            const float t = static_cast<float>(n) * invHop;
            const float f = startF0 + (f0Hz - startF0) * t;
            phase += f * invSr;
            if (phase >= twoPi) phase -= twoPi * std::floor(phase / twoPi);
            phases[n] = phase;
        }
        prevPhase_ = phase;

        // Additive synthesis across active harmonics.
        output_.fill(0.0f);
        for (size_t h = 0; h < kNumHarmonics; ++h) {
            const float a0 = prevAmps_[h];
            const float a1 = currAmps[h];
            if (a0 < 1e-7f && a1 < 1e-7f) continue;

            const float hMul = static_cast<float>(h + 1);
            const float da = (a1 - a0) * invHop;
            float a = a0;
            for (size_t n = 0; n < kHopSize; ++n) {
                output_[n] += a * std::sin(phases[n] * hMul);
                a += da;
            }
        }

        prevAmps_ = currAmps;
        return output_;
    }

private:
    float prevF0_{0.0f};
    bool  hasPrevF0_{false};
    float prevPhase_{0.0f};
    std::array<float, kNumHarmonics> prevAmps_{};
    std::array<float, kHopSize> output_{};
};

} // namespace timbra
