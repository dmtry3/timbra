#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace timbra {

// 60-harmonic additive synthesizer matching Magenta DDSP-VST at 16 kHz (160-sample / 10 ms hop).
// Uses Chebyshev recurrence sin(h*phi) = 2*cos(phi)*sin((h-1)*phi) - sin((h-2)*phi) so only ONE
// sin/cos pair is computed per sample instead of 60 std::sin() calls (~15x faster on ARM).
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

    const std::array<float, kHopSize>& render(const float* rawHarmonics,
                                              float amplitude,
                                              float f0Hz,
                                              float brightnessNorm,
                                              float* outDisplayHarmonics = nullptr) {
        std::array<float, kNumHarmonics> currAmps{};

        // 1. Soft Nyquist taper (4.8..7.6 kHz) + brightness spectral tilt.
        const float taperStart = 4800.0f;
        const float taperEnd   = 7600.0f;
        const float tiltExp    = brightnessNorm * 0.75f;
        float sum = 0.0f;
        size_t maxActiveH = 0;
        for (size_t h = 0; h < kNumHarmonics; ++h) {
            const float hNum = static_cast<float>(h + 1);
            const float freq = f0Hz * hNum;
            if (f0Hz <= 1.0f || freq >= taperEnd || !std::isfinite(rawHarmonics[h]) || rawHarmonics[h] <= 0.0f) {
                currAmps[h] = 0.0f;
            } else {
                float nyqGain = 1.0f;
                if (freq > taperStart) {
                    const float u = (freq - taperStart) / (taperEnd - taperStart);
                    nyqGain = 0.5f * (1.0f + std::cos(3.14159265358979323846f * u));
                }
                const float tilt = (tiltExp != 0.0f) ? std::pow(hNum, tiltExp) : 1.0f;
                const float val = rawHarmonics[h] * tilt * nyqGain;
                currAmps[h] = val;
                sum += val;
                maxActiveH = h + 1;
            }
        }

        if (sum > 1e-12f) {
            const float invSum = 1.0f / sum;
            for (size_t h = 0; h < maxActiveH; ++h) {
                currAmps[h] *= invSum * amplitude;
            }
        }

        if (outDisplayHarmonics) {
            float maxH = 1e-6f;
            for (size_t h = 0; h < 16; ++h) {
                if (currAmps[h] > maxH) maxH = currAmps[h];
            }
            const float scale = (amplitude > 1e-4f) ? (1.0f / std::max(maxH, 0.05f)) : 0.0f;
            for (size_t h = 0; h < 16; ++h) {
                outDisplayHarmonics[h] = std::clamp(currAmps[h] * scale, 0.0f, 1.0f);
            }
        }

        // Determine highest active harmonic across prev and curr.
        size_t activeCount = maxActiveH;
        for (size_t h = activeCount; h < kNumHarmonics; ++h) {
            if (prevAmps_[h] > 1e-7f) activeCount = h + 1;
        }

        output_.fill(0.0f);
        if (activeCount == 0) {
            hasPrevF0_ = (f0Hz > 1.0f);
            prevF0_ = f0Hz;
            prevAmps_ = currAmps;
            return output_;
        }

        const float twoPi = 6.28318530717958647692f;
        const float invHop = 1.0f / static_cast<float>(kHopSize);
        const float invSr = twoPi / kSampleRate;

        bool largeJump = false;
        if (hasPrevF0_ && prevF0_ > 1.0f && f0Hz > 1.0f) {
            const float ratio = (f0Hz > prevF0_) ? (f0Hz / prevF0_) : (prevF0_ / f0Hz);
            largeJump = (ratio > 1.15f);
        }

        if (largeJump) {
            constexpr size_t kXfade = 96; // 6 ms @ 16 kHz
            float oldPhase = prevPhase_;
            for (size_t n = 0; n < kXfade; ++n) {
                oldPhase += prevF0_ * invSr;
                if (oldPhase >= twoPi) oldPhase -= twoPi * std::floor(oldPhase / twoPi);
                const float fadeOut = 0.5f * (1.0f + std::cos(3.14159265358979323846f * static_cast<float>(n) / static_cast<float>(kXfade)));
                output_[n] += sumHarmonicsChebyshev(oldPhase, prevAmps_.data(), activeCount) * fadeOut;
            }

            float newPhase = 0.0f;
            for (size_t n = 0; n < kHopSize; ++n) {
                newPhase += f0Hz * invSr;
                if (newPhase >= twoPi) newPhase -= twoPi * std::floor(newPhase / twoPi);
                const float fadeIn = (n < kXfade)
                    ? 0.5f * (1.0f - std::cos(3.14159265358979323846f * static_cast<float>(n) / static_cast<float>(kXfade)))
                    : 1.0f;
                output_[n] += sumHarmonicsChebyshev(newPhase, currAmps.data(), maxActiveH) * fadeIn;
            }
            prevPhase_ = newPhase;
        } else {
            // Magenta DDSP-VST midwayLerp: interpolate smoothly over the first half of the hop
            // and hold the target over the second half to eliminate swooping artifacts.
            const float startF0 = (hasPrevF0_ && prevF0_ > 1.0f) ? prevF0_ : f0Hz;
            float phase = prevPhase_;
            const float invHalfHop = 2.0f * invHop;
            for (size_t n = 0; n < kHopSize; ++n) {
                const float t = std::min(1.0f, static_cast<float>(n) * invHalfHop);
                const float f = startF0 + (f0Hz - startF0) * t;
                phase += f * invSr;
                if (phase >= twoPi) phase -= twoPi * std::floor(phase / twoPi);

                const float c = std::cos(phase);
                const float twoC = 2.0f * c;
                float sPrev2 = 0.0f;            // sin(0 * phi)
                float sPrev1 = std::sin(phase); // sin(1 * phi)
                float acc = (prevAmps_[0] + (currAmps[0] - prevAmps_[0]) * t) * sPrev1;

                for (size_t h = 1; h < activeCount; ++h) {
                    const float sCurr = twoC * sPrev1 - sPrev2;
                    sPrev2 = sPrev1;
                    sPrev1 = sCurr;
                    const float a = prevAmps_[h] + (currAmps[h] - prevAmps_[h]) * t;
                    acc += a * sCurr;
                }
                output_[n] = acc;
            }
            prevPhase_ = phase;
        }

        hasPrevF0_ = (f0Hz > 1.0f);
        prevF0_ = f0Hz;
        prevAmps_ = currAmps;
        return output_;
    }

private:
    static inline float sumHarmonicsChebyshev(float phase, const float* amps, size_t count) {
        if (count == 0) return 0.0f;
        const float twoC = 2.0f * std::cos(phase);
        float sPrev2 = 0.0f;
        float sPrev1 = std::sin(phase);
        float acc = amps[0] * sPrev1;
        for (size_t h = 1; h < count; ++h) {
            const float sCurr = twoC * sPrev1 - sPrev2;
            sPrev2 = sPrev1;
            sPrev1 = sCurr;
            acc += amps[h] * sCurr;
        }
        return acc;
    }

    float prevF0_{0.0f};
    bool  hasPrevF0_{false};
    float prevPhase_{0.0f};
    std::array<float, kNumHarmonics> prevAmps_{};
    std::array<float, kHopSize> output_{};
};

} // namespace timbra
