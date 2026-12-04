#pragma once

#include "MiniFFT.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>

namespace timbra {

// 65-band filtered white noise synthesizer matching Magenta DDSP-VST at 16 kHz (160-sample / 10 ms hop).
class NoiseSynth {
public:
    static constexpr size_t kNumBands = 65;
    static constexpr size_t kIrSize = (kNumBands - 1) * 2; // 128
    static constexpr size_t kConvolveFftSize = 512;
    static constexpr size_t kHopSize = 160;

    NoiseSynth() : irFft_(kIrSize), convFft_(kConvolveFftSize) {
        // Zero-phase Hann window of length 128.
        const float twoPi = 6.28318530717958647692f;
        for (size_t i = 0; i < kIrSize; ++i) {
            hann_[i] = 0.5f * (1.0f - std::cos(twoPi * static_cast<float>(i) / static_cast<float>(kIrSize)));
        }
        std::rotate(hann_.begin(), hann_.begin() + (kIrSize / 2), hann_.end());
        reset();
    }

    void reset() {
        rngState_ = 0x12345678u;
        output_.fill(0.0f);
    }

    const std::array<float, kHopSize>& render(const float* rawNoiseMags, float noiseGain) {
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
            ir[i] = irBuf_[i].real() * hann_[i];
        }
        std::rotate(ir.begin(), ir.begin() + (kIrSize / 2), ir.end());

        // 4. FFT-convolve uniform white noise [-1, 1] with causal 128-sample IR in 512-point FFT.
        irSpec_.fill(std::complex<float>(0.0f, 0.0f));
        for (size_t i = 0; i < kIrSize; ++i) {
            irSpec_[i] = std::complex<float>(ir[i], 0.0f);
        }
        convFft_.transform(irSpec_.data(), false);

        for (size_t i = 0; i < kConvolveFftSize; ++i) {
            noiseSpec_[i] = std::complex<float>(nextWhite(), 0.0f);
        }
        convFft_.transform(noiseSpec_.data(), false);

        for (size_t i = 0; i < kConvolveFftSize; ++i) {
            noiseSpec_[i] *= irSpec_[i];
        }
        convFft_.transform(noiseSpec_.data(), true);

        // 5. Compensate linear-phase group delay ((128 - 1) / 2 - 1 = 62) and crop 320 samples.
        const size_t delay = (kIrSize - 1) / 2 - 1;
        for (size_t i = 0; i < kHopSize; ++i) {
            output_[i] = noiseSpec_[delay + i].real();
        }
        return output_;
    }

private:
    float nextWhite() {
        // Fast xorshift32 PRNG in [-1, 1].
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
    std::array<float, kIrSize> hann_{};
    std::array<std::complex<float>, kIrSize> irBuf_{};
    std::array<std::complex<float>, kConvolveFftSize> irSpec_{};
    std::array<std::complex<float>, kConvolveFftSize> noiseSpec_{};
    std::array<float, kHopSize> output_{};
};

} // namespace timbra
