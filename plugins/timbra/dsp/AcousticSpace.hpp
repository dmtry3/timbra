#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace timbra {

// Compact, RT-safe 4-channel Hadamard FDN stereo acoustic body / chamber space.
// Designed specifically for acoustic DDSP instruments: warm early reflections, natural HF damping,
// zero metallic ringing, zero heap allocations during process().
class AcousticSpace {
public:
    AcousticSpace() {
        setSampleRate(48000.0f);
    }

    void setSampleRate(float sr) {
        sampleRate_ = (sr > 8000.0f) ? sr : 48000.0f;
        // Mutually prime-ish acoustic room delay times (ms): ~18.7, 26.3, 35.9, 47.1 ms.
        constexpr float kDelaysMs[4] = {18.7f, 26.3f, 35.9f, 47.1f};
        for (int c = 0; c < 4; ++c) {
            size_t len = static_cast<size_t>(std::lround(kDelaysMs[c] * 0.001f * sampleRate_));
            len = std::max<size_t>(64, len);
            lines_[c].assign(len, 0.0f);
            pos_[c] = 0;
        }
        // 1-pole HF damping filter cutoff ~4.2 kHz (wood/air absorption) + 180 Hz input HPF to keep low-end clean.
        const float fc = std::min(4200.0f, sampleRate_ * 0.25f);
        dampCoeff_ = 1.0f - std::exp(-6.28318530717958647692f * fc / sampleRate_);
        hpCoeff_ = 1.0f - std::exp(-6.28318530717958647692f * 180.0f / sampleRate_);
        reset();
    }

    void reset() {
        for (int c = 0; c < 4; ++c) {
            std::fill(lines_[c].begin(), lines_[c].end(), 0.0f);
            pos_[c] = 0;
            dampState_[c] = 0.0f;
        }
        hpStateL_ = 0.0f;
        hpStateR_ = 0.0f;
    }

    inline void process(float& inOutL, float& inOutR, float spaceNorm) {
        if (spaceNorm <= 0.001f) return;

        const float s = std::clamp(spaceNorm, 0.0f, 1.0f);
        // Feedback scales smoothly from tight acoustic body (0.34) to lush chamber hall (0.75).
        const float fb = 0.34f + 0.41f * s;
        // Gain-neutral dry/wet balance so Space adds depth without boosting or dipping loudness.
        const float dryGain = 1.0f - 0.10f * s;
        const float wetGain = 0.40f * std::pow(s, 0.85f);

        // High-pass reverb send at 180 Hz so Cello/Tuba/Bassoon low-end stays tight and clear.
        hpStateL_ += (inOutL - hpStateL_) * hpCoeff_;
        hpStateR_ += (inOutR - hpStateR_) * hpCoeff_;
        const float sendL = inOutL - hpStateL_;
        const float sendR = inOutR - hpStateR_;

        float d[4];
        for (int c = 0; c < 4; ++c) {
            const float raw = lines_[c][pos_[c]];
            dampState_[c] += (raw - dampState_[c]) * dampCoeff_;
            d[c] = dampState_[c];
        }

        // Normalized 4x4 Hadamard orthogonal feedback matrix (0.5 * H4).
        const float h0 = 0.5f * ( d[0] + d[1] + d[2] + d[3]);
        const float h1 = 0.5f * ( d[0] - d[1] + d[2] - d[3]);
        const float h2 = 0.5f * ( d[0] + d[1] - d[2] - d[3]);
        const float h3 = 0.5f * ( d[0] - d[1] - d[2] + d[3]);

        // Feed stereo input into alternating channels for wide stereo decorrelation.
        const float sendMono = 0.5f * (sendL + sendR);
        const float feed[4] = {
            sendL + h0 * fb,
            sendR + h1 * fb,
            sendMono + h2 * fb,
            (sendL - sendR) * 0.5f + h3 * fb
        };

        for (int c = 0; c < 4; ++c) {
            lines_[c][pos_[c]] = feed[c];
            if (++pos_[c] >= lines_[c].size()) pos_[c] = 0;
        }

        const float wetL = 0.5f * (d[0] + d[2] - d[3]);
        const float wetR = 0.5f * (d[1] - d[2] + d[3]);

        inOutL = inOutL * dryGain + wetL * wetGain;
        inOutR = inOutR * dryGain + wetR * wetGain;
    }

private:
    float sampleRate_{48000.0f};
    float dampCoeff_{0.4f};
    float hpCoeff_{0.02f};
    float hpStateL_{0.0f};
    float hpStateR_{0.0f};
    std::array<std::vector<float>, 4> lines_;
    std::array<size_t, 4> pos_{0, 0, 0, 0};
    std::array<float, 4> dampState_{0.0f, 0.0f, 0.0f, 0.0f};
};

} // namespace timbra
