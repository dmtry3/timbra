#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace timbra {

// Lightweight, allocation-free radix-2 FFT for small power-of-two sizes (128, 512).
class MiniFFT {
public:
    explicit MiniFFT(size_t n) : n_(n), bitrev_(n), twiddleFwd_(n / 2), twiddleInv_(n / 2) {
        size_t logN = 0;
        while ((size_t(1) << logN) < n_) ++logN;

        for (size_t i = 0; i < n_; ++i) {
            size_t r = 0;
            for (size_t b = 0; b < logN; ++b) {
                r = (r << 1) | ((i >> b) & 1u);
            }
            bitrev_[i] = r;
        }

        const float twoPi = 6.28318530717958647692f;
        for (size_t k = 0; k < n_ / 2; ++k) {
            const float angle = twoPi * static_cast<float>(k) / static_cast<float>(n_);
            twiddleFwd_[k] = std::complex<float>(std::cos(angle), -std::sin(angle));
            twiddleInv_[k] = std::complex<float>(std::cos(angle),  std::sin(angle));
        }
    }

    size_t size() const { return n_; }

    // In-place complex FFT (inverse = true scales by 1/N).
    void transform(std::complex<float>* data, bool inverse) const {
        for (size_t i = 0; i < n_; ++i) {
            const size_t j = bitrev_[i];
            if (i < j) std::swap(data[i], data[j]);
        }

        const auto& tw = inverse ? twiddleInv_ : twiddleFwd_;
        for (size_t len = 2; len <= n_; len <<= 1) {
            const size_t half = len >> 1;
            const size_t step = n_ / len;
            for (size_t i = 0; i < n_; i += len) {
                size_t twIdx = 0;
                for (size_t j = 0; j < half; ++j, twIdx += step) {
                    const std::complex<float> u = data[i + j];
                    const std::complex<float> v = data[i + j + half] * tw[twIdx];
                    data[i + j]        = u + v;
                    data[i + j + half] = u - v;
                }
            }
        }

        if (inverse) {
            const float invN = 1.0f / static_cast<float>(n_);
            for (size_t i = 0; i < n_; ++i) {
                data[i] *= invN;
            }
        }
    }

private:
    size_t n_;
    std::vector<size_t> bitrev_;
    std::vector<std::complex<float>> twiddleFwd_;
    std::vector<std::complex<float>> twiddleInv_;
};

} // namespace timbra
