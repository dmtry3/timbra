#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace timbra {

// 60-harmonic additive synthesizer matching Magenta DDSP-VST at 16 kHz (160-sample / 10 ms hop).
// Features:
// - Soft Nyquist cosine rolloff (4.8..7.6 kHz) so upper harmonics never pop in/out.
// - Smooth 6 ms (96-sample) dual-voice equal-power crossfade on large note jumps (>= 2.5 st)
//   for click-free, chirp-free acoustic legato transitions.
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
            }
        }

        if (sum > 1e-12f) {
            const float invSum = 1.0f / sum;
            for (size_t h = 0; h < kNumHarmonics; ++h) {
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

        const float twoPi = 6.28318530717958647692f;
        const float invHop = 1.0f / static_cast<float>(kHopSize);
        const float invSr = twoPi / kSampleRate;

        // Detect large note jump (> ~2.5 semitones): use dual-voice 6 ms cosine crossfade
        // instead of a frequency chirp or hard step!
        bool largeJump = false;
        if (hasPrevF0_ && prevF0_ > 1.0f && f0Hz > 1.0f) {
            const float ratio = (f0Hz > prevF0_) ? (f0Hz / prevF0_) : (prevF0_ / f0Hz);
            largeJump = (ratio > 1.15f);
        }

        output_.fill(0.0f);

        if (largeJump) {
            constexpr size_t kXfade = 96; // 6 ms @ 16 kHz
            // Fade out old note smoothly over 6 ms at prevF0_
            float oldPhase = prevPhase_;
            for (size_t n = 0; n < kXfade; ++n) {
                oldPhase += prevF0_ * invSr;
                if (oldPhase >= twoPi) oldPhase -= twoPi * std::floor(oldPhase / twoPi);
                const float fadeOut = 0.5f * (1.0f + std::cos(3.14159265358979323846f * static_cast<float>(n) / static_cast<float>(kXfade)));
                float s = 0.0f;
                for (size_t h = 0; h < kNumHarmonics; ++h) {
                    const float a = prevAmps_[h];
                    if (a > 1e-7f) s += a * std::sin(oldPhase * static_cast<float>(h + 1));
                }
                output_[n] += s * fadeOut;
            }

            // Fade in new note cleanly from phase 0 at f0Hz
            float newPhase = 0.0f;
            for (size_t n = 0; n < kHopSize; ++n) {
                newPhase += f0Hz * invSr;
                if (newPhase >= twoPi) newPhase -= twoPi * std::floor(newPhase / twoPi);
                const float fadeIn = (n < kXfade)
                    ? 0.5f * (1.0f - std::cos(3.14159265358979323846f * static_cast<float>(n) / static_cast<float>(kXfade)))
                    : 1.0f;
                float s = 0.0f;
                for (size_t h = 0; h < kNumHarmonics; ++h) {
                    const float a = currAmps[h];
                    if (a > 1e-7f) s += a * std::sin(newPhase * static_cast<float>(h + 1));
                }
                output_[n] += s * fadeIn;
            }
            prevPhase_ = newPhase;
        } else {
            const float startF0 = (hasPrevF0_ && prevF0_ > 1.0f) ? prevF0_ : f0Hz;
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
        }

        hasPrevF0_ = (f0Hz > 1.0f);
        prevF0_ = f0Hz;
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
