#pragma once

#include <atomic>
#include <cstddef>
#include <cstring>
#include <vector>

namespace timbra {

// Lock-free Single-Producer Single-Consumer ring buffer for RT audio <-> worker thread.
// Supports peek() (reading a sliding window without consuming) + pop(hop) for overlapping frames.
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(size_t capacityPow2 = 32768)
        : mask_(capacityPow2 - 1), buffer_(capacityPow2, 0.0f) {}

    void clear() {
        readPos_.store(0, std::memory_order_relaxed);
        writePos_.store(0, std::memory_order_relaxed);
    }

    size_t availableRead() const {
        const size_t w = writePos_.load(std::memory_order_acquire);
        const size_t r = readPos_.load(std::memory_order_relaxed);
        return w - r;
    }

    size_t availableWrite() const {
        const size_t w = writePos_.load(std::memory_order_relaxed);
        const size_t r = readPos_.load(std::memory_order_acquire);
        return buffer_.size() - (w - r);
    }

    // Producer: push up to count samples. Returns actual pushed count.
    size_t push(const float* data, size_t count) {
        const size_t avail = availableWrite();
        const size_t n = count < avail ? count : avail;
        if (n == 0) return 0;

        const size_t w = writePos_.load(std::memory_order_relaxed);
        const size_t idx = w & mask_;
        const size_t first = std::min(n, buffer_.size() - idx);
        std::memcpy(buffer_.data() + idx, data, first * sizeof(float));
        if (n > first) {
            std::memcpy(buffer_.data(), data + first, (n - first) * sizeof(float));
        }
        writePos_.store(w + n, std::memory_order_release);
        return n;
    }

    // Producer: push count zeros (useful for priming initial latency / sliding window).
    size_t pushZeros(size_t count) {
        const size_t avail = availableWrite();
        const size_t n = count < avail ? count : avail;
        if (n == 0) return 0;

        const size_t w = writePos_.load(std::memory_order_relaxed);
        const size_t idx = w & mask_;
        const size_t first = std::min(n, buffer_.size() - idx);
        std::memset(buffer_.data() + idx, 0, first * sizeof(float));
        if (n > first) {
            std::memset(buffer_.data(), 0, (n - first) * sizeof(float));
        }
        writePos_.store(w + n, std::memory_order_release);
        return n;
    }

    // Consumer: copy count samples without advancing read pointer.
    bool peek(float* dst, size_t count) const {
        if (availableRead() < count) return false;
        const size_t r = readPos_.load(std::memory_order_relaxed);
        const size_t idx = r & mask_;
        const size_t first = std::min(count, buffer_.size() - idx);
        std::memcpy(dst, buffer_.data() + idx, first * sizeof(float));
        if (count > first) {
            std::memcpy(dst + first, buffer_.data(), (count - first) * sizeof(float));
        }
        return true;
    }

    // Consumer: advance read pointer by count samples.
    void discard(size_t count) {
        const size_t avail = availableRead();
        const size_t n = count < avail ? count : avail;
        const size_t r = readPos_.load(std::memory_order_relaxed);
        readPos_.store(r + n, std::memory_order_release);
    }

    // Consumer: pop up to count samples into dst. Returns actual popped count.
    size_t pop(float* dst, size_t count) {
        const size_t avail = availableRead();
        const size_t n = count < avail ? count : avail;
        if (n == 0) return 0;
        const size_t r = readPos_.load(std::memory_order_relaxed);
        const size_t idx = r & mask_;
        const size_t first = std::min(n, buffer_.size() - idx);
        std::memcpy(dst, buffer_.data() + idx, first * sizeof(float));
        if (n > first) {
            std::memcpy(dst + first, buffer_.data(), (n - first) * sizeof(float));
        }
        readPos_.store(r + n, std::memory_order_release);
        return n;
    }

private:
    size_t mask_;
    std::vector<float> buffer_;
    alignas(64) std::atomic<size_t> readPos_{0};
    alignas(64) std::atomic<size_t> writePos_{0};
};

} // namespace timbra
