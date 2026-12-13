#pragma once

#include "MiniFFT.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>

namespace timbra {

// 65-band filtered white noise synthesizer matching Magenta DDSP-VST at 16 kHz (160-sample / 10 ms hop).
// Uses 50%-overlapped Hann overlap-add (OLA) across 320-sample frames so consecutive 10 ms hops are
// completely seamless with zero frame-boundary clicks or 100 Hz buzz.
class NoiseSynth {
public:
    static constexpr size_t kNumBands = 65;
    static constexpr size_t kIrSize = (kNumBands - 1) * 2; // 128
    static constexpr size_t kConvolveFftSize = 512;
    static constexpr size_t kHopSize = 160;
    static constexpr size_t kOlaSize = kHopSize * 2;       // 320 (50% overlap)

    NoiseSynth() : irFft_(kIrSize), convFft_(kConvolveFftSize) {
        const float twoPi = 6.28318530717958647692f;
        // Zero-phase Hann window of length 128 for FIR smoothing.
        for (size_t i = 0; i < kIrSize; ++i) {
            hannIr_[i] = 0.5f * (1.0f - std::cos(twoPi * static_cast<float>(i) / static_cast<float>(kIrSize)));
        }
        std::rotate(hannIr_.begin(), hannIr_.begin() + (kIrSize / 2), hannIr_.end());

        // 50%-overlap Hann crossfade window of length 320 (sums to exact 1.0 when overlapped by 160).
        for (size_t i = 0; i < kOlaSize; ++i) {
            olaWin_[i] = 0.5f * (1.0f - std::cos(twoPi * static_cast<float>(i) / static_cast<float>(kOlaSize)));
        }
        reset();
    }

    void reset() {
        rngState_ = 0x12345678u;
        overlapTail_.fill(0.0f);
        output_.fill(0.0f);
        irSpecValid_ = false;
    }

    const std::array<float, kHopSize>& render(const float* rawNoiseMags, float noiseGain, bool reuseIr = false) {
        // Fast skip when noise is effectively silent and overlap tail has decayed.
        float maxMag = 0.0f;
        for (size_t i = 0; i < kNumBands; ++i) {
            const float m = rawNoiseMags[i];
            if (std::isfinite(m) && m > maxMag) maxMag = m;
        }
        if (maxMag * noiseGain < 1e-6f) {
            bool tailActive = false;
            for (size_t i = 0; i < kHopSize; ++i) {
                output_[i] = overlapTail_[i];
                if (std::fabs(overlapTail_[i]) > 1e-7f) tailActive = true;
                overlapTail_[i] = 0.0f;
            }
            if (!tailActive) output_.fill(0.0f);
            irSpecValid_ = false;
            return output_;
        }

        if (!reuseIr || !irSpecValid_) {
            // 1. Build symmetric real magnitude spectrum for 128-point IFFT.
            irBuf_.fill(std::complex<float>(0.0f, 0.0f));
            for (size_t i = 0; i < kNumBands; ++i) {
                const float m = (std::isfinite(rawNoiseMags[i]) && rawNoiseMags[i] > 0.0f)
                                    ? (rawNoiseMags[i] * noiseGain)
                                    : 0.0f;
                irBuf_[i] = std::complex<float>(m, 0.0f);
                if (i > 0 && i < kNumBands - 1) {
                    irBuf_[kIrSize - i] = std::complex<float>(m, 0.0f);
                }
            }

            // 2. Inverse FFT -> zero-phase impulse response.
            irFft_.transform(irBuf_.data(), true);

            // 3. Apply zero-phase Hann window and rotate to causal form.
            std::array<float, kIrSize> ir{};
            for (size_t i = 0; i < kIrSize; ++i) {
                ir[i] = irBuf_[i].real() * hannIr_[i];
            }
            std::rotate(ir.begin(), ir.begin() + (kIrSize / 2), ir.end());

            // 4a. Precompute 512-point FFT of causal 128-sample IR.
            irSpec_.fill(std::complex<float>(0.0f, 0.0f));
            for (size_t i = 0; i < kIrSize; ++i) {
                irSpec_[i] = std::complex<float>(ir[i], 0.0f);
            }
            convFft_.transform(irSpec_.data(), false);
            irSpecValid_ = true;
        }

        // 4b. FFT-convolve uniform white noise [-1, 1] with cached IR spectrum.
        for (size_t i = 0; i < kConvolveFftSize; ++i) {
            noiseSpec_[i] = std::complex<float>(nextWhite(), 0.0f);
        }
        convFft_.transform(noiseSpec_.data(), false);

        for (size_t i = 0; i < kConvolveFftSize; ++i) {
            noiseSpec_[i] *= irSpec_[i];
        }
        convFft_.transform(noiseSpec_.data(), true);

        // 5. Delay-compensated 320-sample frame with 50% Hann overlap-add (seamless hops!).
        const size_t delay = (kIrSize - 1) / 2 - 1;
        for (size_t i = 0; i < kHopSize; ++i) {
            const float head = noiseSpec_[delay + i].real() * olaWin_[i];
            output_[i] = overlapTail_[i] + head;
            overlapTail_[i] = noiseSpec_[delay + kHopSize + i].real() * olaWin_[kHopSize + i];
        }
        return output_;
    }

private:
    float nextWhite() {
        uint32_t x = rngState_;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        rngState_ = x;
        return static_cast<float>(x) * (2.0f / 4294967295.0f) - 1.0f;
    }

    MiniFFT irFft_;
    MiniFFT convFft_;
    uint32_t rngState_{0x12345678u};
    std::array<float, kIrSize> hannIr_{};
    std::array<float, kOlaSize> olaWin_{};
    std::array<float, kHopSize> overlapTail_{};
    std::array<std::complex<float>, kIrSize> irBuf_{};
    std::array<std::complex<float>, kConvolveFftSize> irSpec_{};
    std::array<std::complex<float>, kConvolveFftSize> noiseSpec_{};
    std::array<float, kHopSize> output_{};
    bool irSpecValid_{false};
};

} // namespace timbra
