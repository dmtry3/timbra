#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace timbra {

// 60-harmonic additive synthesizer rendered directly at host sample rate (e.g. 48 kHz, 480-sample / 10 ms hop).
// Supports spectral Formant shifting and true-stereo 3-voice Ensemble unison via Chebyshev recurrence.
class HarmonicSynth {
public:
    static constexpr size_t kNumHarmonics = 60;

    HarmonicSynth() {
        setSampleRate(48000.0f, 480);
    }

    void setSampleRate(float sampleRate, size_t hopSize) {
        sampleRate_ = (sampleRate > 8000.0f) ? sampleRate : 48000.0f;
        hopSize_ = std::max<size_t>(64, hopSize);
        outL_.assign(hopSize_, 0.0f);
        outR_.assign(hopSize_, 0.0f);
        reset();
    }

    void reset() {
        prevF0_ = 0.0f;
        hasPrevF0_ = false;
        prevPhase_ = 0.0f;
        ensPhaseL_ = 1.04719755f; // 60 deg initial phase spread
        ensPhaseR_ = 2.09439510f; // 120 deg initial phase spread
        lfoPhaseL_ = 0.0f;
        lfoPhaseR_ = 1.57079633f;
        prevAmps_.fill(0.0f);
        std::fill(outL_.begin(), outL_.end(), 0.0f);
        std::fill(outR_.begin(), outR_.end(), 0.0f);
    }

    void render(const float* rawHarmonics,
                float amplitude,
                float f0Hz,
                float brightnessNorm,
                float formantNorm,
                float ensembleNorm,
                float* outDisplayHarmonics = nullptr,
                size_t maxHarmonics = kNumHarmonics,
                float maxFreqHz = 18500.0f) {
        std::array<float, kNumHarmonics> currAmps{};

        // 1. Formant spectral-envelope shift + soft Nyquist taper + brightness tilt.
        // formantNorm in [-1..+1]: +1 shifts formants UP (+9 st, smaller body), -1 shifts DOWN (-9 st, larger body).
        const float formantRatio = (std::fabs(formantNorm) > 1e-4f)
            ? std::pow(2.0f, -formantNorm * 0.75f)
            : 1.0f;

        const size_t harmLimit = std::clamp<size_t>(maxHarmonics, 8, kNumHarmonics);
        const float taperEnd   = std::min(maxFreqHz, sampleRate_ * 0.45f);
        const float taperStart = std::min(taperEnd * 0.76f, sampleRate_ * 0.34f);
        const float tiltExp    = brightnessNorm * 0.75f;
        float sum = 0.0f;
        size_t maxActiveH = 0;

        for (size_t h = 0; h < harmLimit; ++h) {
            const float hNum = static_cast<float>(h + 1);
            const float freq = f0Hz * hNum;
            if (f0Hz <= 1.0f || freq >= taperEnd) {
                currAmps[h] = 0.0f;
                continue;
            }

            // Sample rawHarmonics at formant-shifted harmonic index.
            float rawVal = 0.0f;
            if (formantRatio == 1.0f) {
                rawVal = rawHarmonics[h];
            } else {
                const float srcIdx = hNum * formantRatio - 1.0f;
                if (srcIdx <= 0.0f) {
                    rawVal = rawHarmonics[0] * std::max(0.15f, 1.0f + srcIdx * 0.5f);
                } else if (srcIdx >= static_cast<float>(kNumHarmonics - 1)) {
                    const float excess = srcIdx - static_cast<float>(kNumHarmonics - 1);
                    rawVal = rawHarmonics[kNumHarmonics - 1] * std::exp(-0.25f * excess);
                } else {
                    const size_t i0 = static_cast<size_t>(srcIdx);
                    const float frac = srcIdx - static_cast<float>(i0);
                    rawVal = rawHarmonics[i0] + (rawHarmonics[i0 + 1] - rawHarmonics[i0]) * frac;
                }
            }

            if (!std::isfinite(rawVal) || rawVal <= 0.0f) {
                currAmps[h] = 0.0f;
            } else {
                float nyqGain = 1.0f;
                if (freq > taperStart) {
                    const float u = (freq - taperStart) / (taperEnd - taperStart);
                    nyqGain = 0.5f * (1.0f + std::cos(3.14159265358979323846f * u));
                }
                const float tilt = (tiltExp != 0.0f) ? std::min(4.0f, std::pow(hNum, tiltExp)) : 1.0f;
                const float val = rawVal * tilt * nyqGain;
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

        std::fill(outL_.begin(), outL_.end(), 0.0f);
        std::fill(outR_.begin(), outR_.end(), 0.0f);
        if (activeCount == 0) {
            hasPrevF0_ = (f0Hz > 1.0f);
            prevF0_ = f0Hz;
            prevAmps_ = currAmps;
            return;
        }

        const float twoPi = 6.28318530717958647692f;
        const float invHop = 1.0f / static_cast<float>(hopSize_);
        const float invSr = twoPi / sampleRate_;
        const float ens = std::clamp(ensembleNorm, 0.0f, 1.0f);
        const bool useEnsemble = (ens > 0.001f);

        // Equal-power center/side blend so perceived loudness stays constant as Ensemble increases.
        const float centerGain = useEnsemble ? std::cos(ens * 0.65f) : 1.0f;
        const float sideGain   = useEnsemble ? (std::sin(ens * 0.65f) * 0.92f) : 0.0f;

        // Slow independent LFO drift (0.43 Hz L / 0.57 Hz R) for organic string/brass section shimmer.
        const float hopSec = static_cast<float>(hopSize_) / sampleRate_;
        lfoPhaseL_ += twoPi * 0.43f * hopSec;
        lfoPhaseR_ += twoPi * 0.57f * hopSec;
        if (lfoPhaseL_ >= twoPi) lfoPhaseL_ -= twoPi;
        if (lfoPhaseR_ >= twoPi) lfoPhaseR_ -= twoPi;

        const float baseCents = 4.0f + 13.0f * ens; // 4..17 cents
        const float detuneL = std::pow(2.0f, -(baseCents + 2.5f * std::sin(lfoPhaseL_)) / 1200.0f);
        const float detuneR = std::pow(2.0f, +(baseCents + 2.5f * std::sin(lfoPhaseR_)) / 1200.0f);

        bool largeJump = false;
        if (hasPrevF0_ && prevF0_ > 1.0f && f0Hz > 1.0f) {
            const float ratio = (f0Hz > prevF0_) ? (f0Hz / prevF0_) : (prevF0_ / f0Hz);
            largeJump = (ratio > 1.15f);
        }

        if (largeJump) {
            const size_t xfade = std::clamp(static_cast<size_t>(std::lround(0.006f * sampleRate_)),
                                            static_cast<size_t>(32), hopSize_);
            const float invXfade = 3.14159265358979323846f / static_cast<float>(xfade);
            float oldPhase = prevPhase_;
            for (size_t n = 0; n < xfade; ++n) {
                oldPhase += prevF0_ * invSr;
                if (oldPhase >= twoPi) oldPhase -= twoPi * std::floor(oldPhase / twoPi);
                const float fadeOut = 0.5f * (1.0f + std::cos(invXfade * static_cast<float>(n)));
                const float s = sumHarmonicsChebyshev(oldPhase, prevAmps_.data(), activeCount) * fadeOut;
                outL_[n] += s;
                outR_[n] += s;
            }

            float newPhase = 0.0f;
            float pL = ensPhaseL_;
            float pR = ensPhaseR_;
            for (size_t n = 0; n < hopSize_; ++n) {
                newPhase += f0Hz * invSr;
                if (newPhase >= twoPi) newPhase -= twoPi * std::floor(newPhase / twoPi);
                const float fadeIn = (n < xfade)
                    ? 0.5f * (1.0f - std::cos(invXfade * static_cast<float>(n)))
                    : 1.0f;
                const float cVal = sumHarmonicsChebyshev(newPhase, currAmps.data(), maxActiveH) * fadeIn;
                if (useEnsemble) {
                    pL += (f0Hz * detuneL) * invSr;
                    pR += (f0Hz * detuneR) * invSr;
                    if (pL >= twoPi) pL -= twoPi * std::floor(pL / twoPi);
                    if (pR >= twoPi) pR -= twoPi * std::floor(pR / twoPi);
                    const float sL = sumHarmonicsChebyshev(pL, currAmps.data(), maxActiveH) * fadeIn;
                    const float sR = sumHarmonicsChebyshev(pR, currAmps.data(), maxActiveH) * fadeIn;
                    outL_[n] += cVal * centerGain + sL * sideGain;
                    outR_[n] += cVal * centerGain + sR * sideGain;
                } else {
                    outL_[n] += cVal;
                    outR_[n] += cVal;
                }
            }
            prevPhase_ = newPhase;
            ensPhaseL_ = pL;
            ensPhaseR_ = pR;
        } else {
            const float startF0 = (hasPrevF0_ && prevF0_ > 1.0f) ? prevF0_ : f0Hz;
            float phase = prevPhase_;
            float pL = ensPhaseL_;
            float pR = ensPhaseR_;
            const float invHalfHop = 2.0f * invHop;

            for (size_t n = 0; n < hopSize_; ++n) {
                const float t = std::min(1.0f, static_cast<float>(n) * invHalfHop);
                const float f = startF0 + (f0Hz - startF0) * t;
                phase += f * invSr;
                if (phase >= twoPi) phase -= twoPi * std::floor(phase / twoPi);

                const float c = std::cos(phase);
                const float twoC = 2.0f * c;
                float sPrev2 = 0.0f;
                float sPrev1 = std::sin(phase);
                float a0 = prevAmps_[0] + (currAmps[0] - prevAmps_[0]) * t;
                float acc = a0 * sPrev1;

                if (!useEnsemble) {
                    for (size_t h = 1; h < activeCount; ++h) {
                        const float sCurr = twoC * sPrev1 - sPrev2;
                        sPrev2 = sPrev1;
                        sPrev1 = sCurr;
                        const float a = prevAmps_[h] + (currAmps[h] - prevAmps_[h]) * t;
                        acc += a * sCurr;
                    }
                    outL_[n] = acc;
                    outR_[n] = acc;
                } else {
                    pL += (f * detuneL) * invSr;
                    pR += (f * detuneR) * invSr;
                    if (pL >= twoPi) pL -= twoPi * std::floor(pL / twoPi);
                    if (pR >= twoPi) pR -= twoPi * std::floor(pR / twoPi);

                    const float twoCL = 2.0f * std::cos(pL);
                    const float twoCR = 2.0f * std::cos(pR);
                    float lPrev2 = 0.0f, lPrev1 = std::sin(pL);
                    float rPrev2 = 0.0f, rPrev1 = std::sin(pR);
                    float accL = a0 * lPrev1;
                    float accR = a0 * rPrev1;

                    // Compute center + L/R detuned voices in a single pass over amplitudes.
                    for (size_t h = 1; h < activeCount; ++h) {
                        const float sCurr = twoC * sPrev1 - sPrev2;
                        sPrev2 = sPrev1;
                        sPrev1 = sCurr;

                        const float lCurr = twoCL * lPrev1 - lPrev2;
                        lPrev2 = lPrev1;
                        lPrev1 = lCurr;

                        const float rCurr = twoCR * rPrev1 - rPrev2;
                        rPrev2 = rPrev1;
                        rPrev1 = rCurr;

                        const float a = prevAmps_[h] + (currAmps[h] - prevAmps_[h]) * t;
                        acc += a * sCurr;
                        // Gentle odd/even harmonic stereo widening on ensemble side voices.
                        if (h & 1u) {
                            accL += a * 1.10f * lCurr;
                            accR += a * 0.90f * rCurr;
                        } else {
                            accL += a * 0.90f * lCurr;
                            accR += a * 1.10f * rCurr;
                        }
                    }
                    outL_[n] = acc * centerGain + accL * sideGain;
                    outR_[n] = acc * centerGain + accR * sideGain;
                }
            }
            prevPhase_ = phase;
            ensPhaseL_ = pL;
            ensPhaseR_ = pR;
        }

        hasPrevF0_ = (f0Hz > 1.0f);
        prevF0_ = f0Hz;
        prevAmps_ = currAmps;
    }

    const std::vector<float>& outputL() const { return outL_; }
    const std::vector<float>& outputR() const { return outR_; }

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

    float sampleRate_{48000.0f};
    size_t hopSize_{480};
    float prevF0_{0.0f};
    bool  hasPrevF0_{false};
    float prevPhase_{0.0f};
    float ensPhaseL_{1.04719755f};
    float ensPhaseR_{2.09439510f};
    float lfoPhaseL_{0.0f};
    float lfoPhaseR_{1.57079633f};
    std::array<float, kNumHarmonics> prevAmps_{};
    std::vector<float> outL_;
    std::vector<float> outR_;
};

} // namespace timbra
