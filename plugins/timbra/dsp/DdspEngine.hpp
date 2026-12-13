#pragma once

#include "AcousticSpace.hpp"
#include "HarmonicSynth.hpp"
#include "NoiseSynth.hpp"
#include "SpscRingBuffer.hpp"
#include "TfliteBridge.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace timbra {

struct EngineParams {
    std::atomic<int>   model{9};             // 0..10 (default 9 = Violin)
    std::atomic<float> pitchShift{0.0f};     // -24..24 st
    std::atomic<float> harmonicsDb{0.0f};    // -24..12 dB
    std::atomic<float> noiseDb{0.0f};        // -24..12 dB
    std::atomic<float> brightness{0.0f};     // -100..100 %
    std::atomic<float> inputGainDb{0.0f};    // -24..24 dB
    std::atomic<float> gateDb{-50.0f};       // -80..-10 dB
    std::atomic<float> pitchSmooth{25.0f};   // 0..100 %
    std::atomic<float> autotune{0.0f};       // 0..100 %
    std::atomic<float> attackMs{50.0f};      // 1..2000 ms
    std::atomic<float> decayMs{250.0f};      // 10..2000 ms
    std::atomic<float> sustainPct{85.0f};    // 0..100 %
    std::atomic<float> releaseMs{220.0f};    // 10..3000 ms
    std::atomic<float> formant{0.0f};        // -100..100 %
    std::atomic<float> ensemble{0.0f};       // 0..100 %
    std::atomic<float> space{0.0f};          // 0..100 %
    std::atomic<float> warmth{0.0f};         // 0..100 %
    std::atomic<int>   cpuMode{0};           // 0 = HQ (100 Hz), 1 = Eco (50 Hz), 2 = Ultra Eco (DSP F0 + 50 Hz)
};

struct EngineTelemetry {
    std::atomic<float> detectedPitch{0.0f};  // 0..127 MIDI (0 = unvoiced)
    std::atomic<float> pitchConf{0.0f};      // 0..1
    std::atomic<float> gateOpen{0.0f};       // 0..1
    std::atomic<float> noiseRatio{0.0f};     // 0..1
    std::array<std::atomic<float>, 16> harm{};

    EngineTelemetry() {
        for (auto& h : harm) h.store(0.0f, std::memory_order_relaxed);
    }
};

struct FrameBenchStats {
    double featUs = 0.0;
    double decUs = 0.0;
    double synthUs = 0.0;
    float rawF0Hz = 0.0f;
    float correctedF0Hz = 0.0f;
    float synthF0Hz = 0.0f;
    float loudnessDb = -80.0f;
    float periodicity = 0.0f;
    float adsrEnv = 0.0f;
    bool skippedSilence = false;
};

struct OfflineInitStatus {
    bool tfliteLoaded = false;
    bool featureExtractorReady = false;
    bool decoderReady = false;
    bool usingSynthetic = false;
};

// Simple 2nd-order Butterworth low-pass / high-pass filter.
class BiquadFilter {
public:
    void configureLpf(float cutoffHz, float sampleRate) {
        const float fc = std::clamp(cutoffHz, 20.0f, sampleRate * 0.45f);
        const float w0 = 6.28318530717958647692f * fc / sampleRate;
        const float cosW0 = std::cos(w0);
        const float alpha = std::sin(w0) / 1.4142135623730951f; // Q = 1/sqrt(2)
        const float b0 = (1.0f - cosW0) * 0.5f;
        const float b1 =  1.0f - cosW0;
        const float b2 = (1.0f - cosW0) * 0.5f;
        const float a0 =  1.0f + alpha;
        const float a1 = -2.0f * cosW0;
        const float a2 =  1.0f - alpha;
        b0_ = b0 / a0; b1_ = b1 / a0; b2_ = b2 / a0;
        a1_ = a1 / a0; a2_ = a2 / a0;
        reset();
    }

    void configureHpf(float cutoffHz, float sampleRate) {
        const float fc = std::clamp(cutoffHz, 15.0f, sampleRate * 0.45f);
        const float w0 = 6.28318530717958647692f * fc / sampleRate;
        const float cosW0 = std::cos(w0);
        const float alpha = std::sin(w0) / 1.4142135623730951f;
        const float b0 =  (1.0f + cosW0) * 0.5f;
        const float b1 = -(1.0f + cosW0);
        const float b2 =  (1.0f + cosW0) * 0.5f;
        const float a0 =   1.0f + alpha;
        const float a1 =  -2.0f * cosW0;
        const float a2 =   1.0f - alpha;
        b0_ = b0 / a0; b1_ = b1 / a0; b2_ = b2 / a0;
        a1_ = a1 / a0; a2_ = a2 / a0;
        reset();
    }

    void reset() { z1_ = z2_ = 0.0f; }

    inline float process(float x) {
        const float y = b0_ * x + z1_;
        z1_ = b1_ * x - a1_ * y + z2_;
        z2_ = b2_ * x - a2_ * y;
        return y;
    }

private:
    float b0_{1.0f}, b1_{0.0f}, b2_{0.0f}, a1_{0.0f}, a2_{0.0f};
    float z1_{0.0f}, z2_{0.0f};
};

class DdspEngine {
public:
    static constexpr float  kModelSampleRate = 16000.0f;
    static constexpr size_t kModelFrameSize  = 1024;
    static constexpr size_t kModelHopSize    = 160;  // 10 ms hop for low-latency live guitar playing
    static constexpr int    kModelCount      = 11;

    static constexpr const char* kModelNames[kModelCount] = {
        "Bassoon", "Clarinet", "Flute", "Melodica", "Saxophone",
        "Sitar", "Trombone", "Trumpet", "Tuba", "Violin", "Vowels"
    };

    // Per-model RMS level calibration (dB) measured via real-TFLite dsp_bench on Zynthian Pi 5,
    // aligning all 11 instruments around -20.5 dB RMS for seamless switching.
    static constexpr float kModelGainTrimDb[kModelCount] = {
        -1.5f,  // 0 Bassoon
         0.0f,  // 1 Clarinet
        +2.0f,  // 2 Flute
        +1.0f,  // 3 Melodica
        -1.5f,  // 4 Saxophone
        +2.8f,  // 5 Sitar
        +3.0f,  // 6 Trombone
        +0.5f,  // 7 Trumpet
        -1.5f,  // 8 Tuba
         0.0f,  // 9 Violin
        +3.2f   // 10 Vowels
    };

    DdspEngine() : inputRing_(32768), outputRingL_(32768), outputRingR_(32768) {}

    ~DdspEngine() {
        stop();
    }

    void setSampleRate(double sr) {
        const bool wasRunning = running_.load(std::memory_order_relaxed);
        if (wasRunning) stop();

        sampleRate_ = (sr > 8000.0) ? sr : 48000.0;
        userHopSize_   = static_cast<size_t>(std::llround(kModelHopSize   * sampleRate_ / kModelSampleRate));
        userFrameSize_ = static_cast<size_t>(std::llround(kModelFrameSize * sampleRate_ / kModelSampleRate));
        if (userHopSize_ < 64) userHopSize_ = 64;
        if (userFrameSize_ < userHopSize_) userFrameSize_ = userHopSize_;

        inHpf_.configureHpf(75.0f, static_cast<float>(sampleRate_));
        upLpf1_.configureLpf(6800.0f, static_cast<float>(sampleRate_));
        upLpf2_.configureLpf(6800.0f, static_cast<float>(sampleRate_));
        airHpf_.configureHpf(6800.0f, static_cast<float>(sampleRate_));
        airLpf_.configureLpf(13500.0f, static_cast<float>(sampleRate_));
        warmthLpfL_.configureLpf(280.0f, static_cast<float>(sampleRate_));
        warmthLpfR_.configureLpf(280.0f, static_cast<float>(sampleRate_));
        outDcHpfL_.configureHpf(25.0f, static_cast<float>(sampleRate_));
        outDcHpfR_.configureHpf(25.0f, static_cast<float>(sampleRate_));
        harmonicSynth_.setSampleRate(static_cast<float>(sampleRate_), userHopSize_);
        space_.setSampleRate(static_cast<float>(sampleRate_));

        if (wasRunning) start();
    }

    uint32_t getLatencyFrames() const {
        // 2 hops + 128-sample jitter cushion (~22.6 ms @ 48 kHz).
        return static_cast<uint32_t>(userHopSize_ * 2 + 128);
    }

    size_t getUserHopSize() const { return userHopSize_; }
    size_t getUserFrameSize() const { return userFrameSize_; }

    // Deterministic offline initialization for tools/dsp_bench (no worker thread).
    OfflineInitStatus initOffline(const std::string& modelDir, int modelIdx, bool allowSyntheticFallback = false) {
        stop();
        resetDspState();
        syntheticMode_ = false;

        OfflineInitStatus st{};
        const std::string dir = modelDir.empty() ? getBundleDirectory() : modelDir;
        st.tfliteLoaded = tflite_.load(dir);

        if (st.tfliteLoaded) {
            const std::string featPath = findModelFile(dir, "extract_features_micro.tflite");
            if (!featPath.empty()) {
                st.featureExtractorReady = featureExtractor_.load(tflite_, featPath, 1);
            }
            const int idx = std::clamp(modelIdx, 0, kModelCount - 1);
            params.model.store(idx, std::memory_order_relaxed);
            activeDecoder_ = getOrLoadDecoder(dir, idx);
            st.decoderReady = (activeDecoder_ != nullptr && activeDecoder_->ready());
        }

        if ((!st.featureExtractorReady || !st.decoderReady) && allowSyntheticFallback) {
            syntheticMode_ = true;
            st.usingSynthetic = true;
        }
        return st;
    }

    // Deterministic offline processing of a mono buffer (arbitrary length) -> stereo wet output.
    // Applies the exact same 75 Hz input HPF, sliding window, and processFrame() as real-time mode.
    void processOfflineBufferStereo(const std::vector<float>& monoIn,
                                    std::vector<float>& wetOutL,
                                    std::vector<float>& wetOutR,
                                    std::vector<FrameBenchStats>* perFrameStats = nullptr) {
        const size_t total = monoIn.size();
        wetOutL.assign(total, 0.0f);
        wetOutR.assign(total, 0.0f);
        if (perFrameStats) perFrameStats->clear();

        // Filter input through the same 75 Hz HPF used in pushInput().
        std::vector<float> filtered(userFrameSize_ - userHopSize_ + total, 0.0f);
        const size_t prefix = userFrameSize_ - userHopSize_;
        for (size_t i = 0; i < total; ++i) {
            filtered[prefix + i] = inHpf_.process(monoIn[i]);
        }

        std::vector<float> userFrame(userFrameSize_, 0.0f);
        std::array<float, kModelFrameSize> modelFrame{};
        std::vector<float> userOutHopL(userHopSize_, 0.0f);
        std::vector<float> userOutHopR(userHopSize_, 0.0f);

        for (size_t pos = 0; pos + userHopSize_ <= total; pos += userHopSize_) {
            std::copy(filtered.begin() + static_cast<std::ptrdiff_t>(pos),
                      filtered.begin() + static_cast<std::ptrdiff_t>(pos + userFrameSize_),
                      userFrame.begin());

            FrameBenchStats stats{};
            processFrame(userFrame, modelFrame, userOutHopL, userOutHopR, perFrameStats ? &stats : nullptr);
            std::copy(userOutHopL.begin(), userOutHopL.end(),
                      wetOutL.begin() + static_cast<std::ptrdiff_t>(pos));
            std::copy(userOutHopR.begin(), userOutHopR.end(),
                      wetOutR.begin() + static_cast<std::ptrdiff_t>(pos));

            if (perFrameStats) perFrameStats->push_back(stats);
        }
    }

    // Convenience mono wrapper (L+R)*0.5 for single-channel callers.
    void processOfflineBuffer(const std::vector<float>& monoIn,
                              std::vector<float>& wetOut,
                              std::vector<FrameBenchStats>* perFrameStats = nullptr) {
        std::vector<float> outL, outR;
        processOfflineBufferStereo(monoIn, outL, outR, perFrameStats);
        wetOut.resize(outL.size());
        for (size_t i = 0; i < outL.size(); ++i) wetOut[i] = 0.5f * (outL[i] + outR[i]);
    }

    void start() {
        if (running_.load(std::memory_order_relaxed)) return;

        inputRing_.clear();
        outputRingL_.clear();
        outputRingR_.clear();
        // Prime sliding window prefix and 1 hop + 128-sample jitter cushion of output latency.
        if (userFrameSize_ > userHopSize_) {
            inputRing_.pushZeros(userFrameSize_ - userHopSize_);
        }
        outputRingL_.pushZeros(userHopSize_ + 128);
        outputRingR_.pushZeros(userHopSize_ + 128);

        resetDspState();

        running_.store(true, std::memory_order_release);
        worker_ = std::thread(&DdspEngine::workerLoop, this);
    }

    void resetDspState() {
        inHpf_.reset();
        upLpf1_.reset();
        upLpf2_.reset();
        airHpf_.reset();
        airLpf_.reset();
        warmthLpfL_.reset();
        warmthLpfR_.reset();
        outDcHpfL_.reset();
        outDcHpfR_.reset();
        harmonicSynth_.reset();
        noiseSynth_.reset();
        space_.reset();
        smoothedMidi_ = 0.0f;
        heldMidi_ = 0.0f;
        heldLoudNorm_ = 0.0f;
        smoothedLoudNorm_ = 0.0f;
        smoothedAmp_ = 0.0f;
        smoothedHarm_.fill(0.0f);
        smoothedNoise_.fill(0.0f);
        pendingJumpMidi_ = 0.0f;
        pendingJumpFrames_ = 0;
        noteAgeFrames_ = 0;
        retriggerCooldown_ = 0;
        spaceTailFrames_ = 0;
        noteLocked_ = false;
        voicingEnv_ = 0.0f;
        prevVoicingEnv_ = 0.0f;
        modelFadeEnv_ = 1.0f;
        prevModelFadeEnv_ = 1.0f;
        prevLoudDb_ = -80.0f;
        lastOutSampleL_ = 0.0f;
        lastOutSampleR_ = 0.0f;
        gateState_ = false;
        adsrStage_ = AdsrStage::Idle;
        adsrEnv_ = 0.0f;
        prevAdsrEnv_ = 0.0f;
        confEnv_ = 0.0f;
        upHist_ = {0.0f, 0.0f, 0.0f};
        airRng_ = 0x9E3779B9u;
        ecoHopCounter_ = 0;
        hasLastFeat_ = false;
        hasLastDecCtrl_ = false;
        wasSilenceBypass_ = true;
        lastFeat_ = {};
        lastDecCtrl_ = {};
        lastPeriodicity_ = 0.0f;
    }

    void stop() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        if (worker_.joinable()) worker_.join();
    }

    // RT-safe: called from audio thread run(). Zero locks, zero allocations, zero syscalls.
    // Applies a 75 Hz high-pass filter before pushing to remove 50/60 Hz hum and guitar body/palm-mute thumps.
    void pushInput(const float* monoSamples, uint32_t frames) {
        constexpr uint32_t kBuf = 256;
        float filtered[kBuf];
        uint32_t off = 0;
        while (off < frames) {
            const uint32_t n = std::min(kBuf, frames - off);
            for (uint32_t i = 0; i < n; ++i) {
                filtered[i] = inHpf_.process(monoSamples[off + i]);
            }
            inputRing_.push(filtered, n);
            off += n;
        }
    }

    // RT-safe: called from audio thread run(). Fills wetOutL/wetOutR with synthesized stereo samples.
    void popOutput(float* wetOutL, float* wetOutR, uint32_t frames) {
        const size_t gotL = outputRingL_.pop(wetOutL, frames);
        const size_t gotR = outputRingR_.pop(wetOutR, frames);
        if (gotL > 0) lastOutSampleL_ = wetOutL[gotL - 1];
        if (gotR > 0) lastOutSampleR_ = wetOutR[gotR - 1];

        if (gotL < frames) {
            float s = lastOutSampleL_;
            for (size_t i = gotL; i < frames; ++i) {
                s *= 0.92f;
                wetOutL[i] = s;
            }
            lastOutSampleL_ = s;
        }
        if (gotR < frames) {
            float s = lastOutSampleR_;
            for (size_t i = gotR; i < frames; ++i) {
                s *= 0.92f;
                wetOutR[i] = s;
            }
            lastOutSampleR_ = s;
        }
    }

    EngineParams params;
    EngineTelemetry telemetry;

private:
    static bool fileExists(const std::string& p) {
        struct stat st{};
        return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    }

    static std::string findModelFile(const std::string& bundleDir, const std::string& filename) {
        std::vector<std::string> dirs = {
            "/zynthian/zynthian-my-data/files/timbra"
        };
        if (!bundleDir.empty()) {
            dirs.push_back(bundleDir + "/models");
            dirs.push_back(bundleDir);
        }
        dirs.push_back("models");

        for (const auto& d : dirs) {
            const std::string full = d + "/" + filename;
            if (fileExists(full)) return full;
        }
        return {};
    }

    static float dbToLin(float db) {
        return std::pow(10.0f, db * 0.05f);
    }

    static float hzToMidi(float hz) {
        if (hz <= 8.1757989f) return 0.0f;
        return 69.0f + 12.0f * std::log2(hz / 440.0f);
    }

    static float midiToHz(float midi) {
        return 440.0f * std::pow(2.0f, (midi - 69.0f) / 12.0f);
    }

    // Normalized Squared Difference Function (NSDF) peak near a target lag (in samples @ 16 kHz).
    // Uses a fixed 256-sample comparison window anchored at the newest samples so different lags
    // always evaluate the exact same audio segment (zero window-length bias on attacks).
    static float nsdfPeakNear(const std::array<float, kModelFrameSize>& x, int targetLag) {
        constexpr int kWin = 256;
        constexpr int kEnd = static_cast<int>(kModelFrameSize);
        if (targetLag < 8 || targetLag > (kEnd - kWin)) return -1.0f;

        float best = -1.0f;
        const int lagLo = std::max(8, targetLag - 2);
        const int lagHi = std::min(kEnd - kWin, targetLag + 2);
        const int baseStart = kEnd - kWin;

        for (int lag = lagLo; lag <= lagHi; ++lag) {
            float num = 0.0f;
            float den = 0.0f;
            for (int i = 0; i < kWin; ++i) {
                const float a = x[static_cast<size_t>(baseStart + i)];
                const float b = x[static_cast<size_t>(baseStart + i - lag)];
                num += a * b;
                den += a * a + b * b;
            }
            const float r = (den > 1e-10f) ? (2.0f * num / den) : 0.0f;
            if (r > best) best = r;
        }
        return best;
    }

    // Verify neural F0 against true waveform periodicity (YIN/MPM first-peak rule):
    // 1. Subharmonic (octave-down) rejection: any wave periodic at lag/2 is also periodic at lag.
    //    If lag/2 already has >= 90% of rCur (and > 0.72), the true fundamental is 1 octave UP (f0Hz * 2).
    // 2. 2nd-harmonic (octave-up) rejection: only drop an octave when lag correlation is weak (< 0.60)
    //    AND 2*lag is strongly periodic (> 0.75 and > rCur + 0.25).
    static float correctOctaveNsdf(const std::array<float, kModelFrameSize>& x, float f0Hz) {
        if (f0Hz < 45.0f || f0Hz > 1800.0f) return f0Hz;
        const int lag = static_cast<int>(std::lround(kModelSampleRate / f0Hz));
        const float rCur = nsdfPeakNear(x, lag);

        // 1. Catch octave-down (subharmonic) errors across the full guitar range.
        if (f0Hz < 500.0f && rCur > 0.50f) {
            const float rOct = nsdfPeakNear(x, lag / 2);
            if (rOct > 0.72f && rOct >= rCur * 0.90f) {
                return f0Hz * 2.0f;
            }
        }
        // 2. Catch genuine 2nd-harmonic (octave-up) errors on low strings.
        if (f0Hz * 0.5f >= 65.0f && rCur < 0.60f) {
            const float rSub = nsdfPeakNear(x, lag * 2);
            if (rSub > 0.75f && rSub > rCur + 0.25f) {
                return f0Hz * 0.5f;
            }
        }
        return f0Hz;
    }

    void workerLoop() {
        const std::string bundleDir = getBundleDirectory();
        tflite_.load(bundleDir);

        if (tflite_.loaded()) {
            const std::string featPath = findModelFile(bundleDir, "extract_features_micro.tflite");
            if (!featPath.empty()) {
                // Single-threaded is fastest (4.5 ms on Pi 5) and avoids XNNPACK multi-thread spin (~3.7x less CPU).
                featureExtractor_.load(tflite_, featPath, 1);
            }
        }

        int loadedModelIdx = -1;
        std::vector<float> userFrame(userFrameSize_, 0.0f);
        std::array<float, kModelFrameSize> modelFrame{};
        std::vector<float> userOutHopL(userHopSize_, 0.0f);
        std::vector<float> userOutHopR(userHopSize_, 0.0f);

        while (running_.load(std::memory_order_acquire)) {
            // 1. Check for model switch on worker thread (cached in RAM for instant re-selection).
            const int reqModel = std::clamp(params.model.load(std::memory_order_relaxed), 0, kModelCount - 1);
            if (reqModel != loadedModelIdx && tflite_.loaded()) {
                activeDecoder_ = getOrLoadDecoder(bundleDir, reqModel);
                if (activeDecoder_) activeDecoder_->reset();
                // Smooth 20 ms fade-in on model change to prevent any discontinuity.
                if (loadedModelIdx >= 0) {
                    modelFadeEnv_ = 0.0f;
                    prevModelFadeEnv_ = 0.0f;
                }
                loadedModelIdx = reqModel;
            }

            // 2. Process all available hops.
            bool didWork = false;
            while (inputRing_.availableRead() >= userFrameSize_ &&
                   outputRingL_.availableWrite() >= userHopSize_ &&
                   outputRingR_.availableWrite() >= userHopSize_) {
                didWork = true;
                if (!inputRing_.peek(userFrame.data(), userFrameSize_)) break;
                inputRing_.discard(userHopSize_);

                processFrame(userFrame, modelFrame, userOutHopL, userOutHopR);
                outputRingL_.push(userOutHopL.data(), userHopSize_);
                outputRingR_.push(userOutHopR.data(), userHopSize_);
            }

            if (!didWork) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        unloadAllDecoders();
        featureExtractor_.unload();
    }

    void processFrame(const std::vector<float>& userFrame,
                      std::array<float, kModelFrameSize>& modelFrame,
                      std::vector<float>& userOutHopL,
                      std::vector<float>& userOutHopR,
                      FrameBenchStats* benchStats = nullptr) {
        // 1. Downsample userFrame -> 1024 samples @ 16 kHz with pre-gain & anti-aliasing.
        const float inGain = dbToLin(params.inputGainDb.load(std::memory_order_relaxed));
        const double ratio = static_cast<double>(userFrameSize_ - 1) / static_cast<double>(kModelFrameSize - 1);

        // 5-tap Hann-windowed decimation filter when downsampling from >= 40 kHz to 16 kHz
        // to keep high-frequency guitar pick noise from aliasing into the pitch tracker.
        const bool decimate5 = (sampleRate_ >= 40000.0);
        for (size_t i = 0; i < kModelFrameSize; ++i) {
            const double pos = static_cast<double>(i) * ratio;
            const size_t idx = static_cast<size_t>(pos);
            const float frac = static_cast<float>(pos - static_cast<double>(idx));
            float s = 0.0f;
            if (decimate5 && idx >= 2 && idx + 2 < userFrameSize_) {
                s = 0.08f * userFrame[idx - 2] + 0.25f * userFrame[idx - 1]
                  + 0.34f * userFrame[idx]
                  + 0.25f * userFrame[idx + 1] + 0.08f * userFrame[idx + 2];
            } else {
                const float s0 = userFrame[idx];
                const float s1 = (idx + 1 < userFrameSize_) ? userFrame[idx + 1] : s0;
                s = s0 + (s1 - s0) * frac;
            }
            modelFrame[i] = std::clamp(s * inGain, -1.0f, 1.0f);
        }

        // If TFLite or models aren't available yet, output silence and zero telemetry cleanly.
        const int cpuMode = std::clamp(params.cpuMode.load(std::memory_order_relaxed), 0, 2);
        const bool needNeuralFeat = (cpuMode < 2);
        if (!syntheticMode_ && ((needNeuralFeat && !featureExtractor_.ready()) || !activeDecoder_ || !activeDecoder_->ready())) {
            std::fill(userOutHopL.begin(), userOutHopL.end(), 0.0f);
            std::fill(userOutHopR.begin(), userOutHopR.end(), 0.0f);
            telemetry.detectedPitch.store(0.0f, std::memory_order_relaxed);
            telemetry.pitchConf.store(0.0f, std::memory_order_relaxed);
            telemetry.gateOpen.store(0.0f, std::memory_order_relaxed);
            telemetry.noiseRatio.store(0.0f, std::memory_order_relaxed);
            for (auto& h : telemetry.harm) h.store(0.0f, std::memory_order_relaxed);
            return;
        }

        // Fast silence bypass: when completely idle (and any Space reverb tail has decayed) and input
        // is well below gate threshold, skip TFLite inference & synthesis so idle CPU is < 2%.
        const float gateThresh = params.gateDb.load(std::memory_order_relaxed);
        float sumSqIn = 0.0f;
        for (size_t i = 0; i < kModelFrameSize; ++i) sumSqIn += modelFrame[i] * modelFrame[i];
        const float inRmsDb = 10.0f * std::log10(sumSqIn / static_cast<float>(kModelFrameSize) + 1e-12f);

        if (adsrStage_ == AdsrStage::Idle && !gateState_ && inRmsDb < (gateThresh - 10.0f)) {
            prevLoudDb_ = inRmsDb;
            wasSilenceBypass_ = true;
            ecoHopCounter_ = 0;
            telemetry.detectedPitch.store(0.0f, std::memory_order_relaxed);
            telemetry.pitchConf.store(0.0f, std::memory_order_relaxed);
            telemetry.gateOpen.store(0.0f, std::memory_order_relaxed);
            telemetry.noiseRatio.store(0.0f, std::memory_order_relaxed);
            for (auto& h : telemetry.harm) h.store(0.0f, std::memory_order_relaxed);

            const float spaceNormIdle = std::clamp(params.space.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;
            if (spaceTailFrames_ > 0 && spaceNormIdle > 0.001f) {
                --spaceTailFrames_;
                for (size_t i = 0; i < userHopSize_; ++i) {
                    float yL = 0.0f, yR = 0.0f;
                    space_.process(yL, yR, spaceNormIdle);
                    userOutHopL[i] = outDcHpfL_.process(yL);
                    userOutHopR[i] = outDcHpfR_.process(yR);
                }
            } else {
                spaceTailFrames_ = 0;
                std::fill(userOutHopL.begin(), userOutHopL.end(), 0.0f);
                std::fill(userOutHopR.begin(), userOutHopR.end(), 0.0f);
            }
            if (benchStats) {
                benchStats->loudnessDb = inRmsDb;
                benchStats->skippedSilence = true;
            }
            return;
        }

        // In Eco (1) and Ultra Eco (2), run neural inference at 50 Hz (every 2nd 10 ms hop = 20 ms,
        // matching Magenta DDSP-VST's native frame rate), while always running immediately on wake from silence.
        const bool runInference = (cpuMode == 0) || wasSilenceBypass_ || !hasLastFeat_ || !hasLastDecCtrl_
                                  || ((ecoHopCounter_ & 1u) == 0u);
        wasSilenceBypass_ = false;
        ++ecoHopCounter_;

        // 2. Feature extraction (neural extract_features_micro or fast C++ MPM/NSDF in Ultra Eco).
        using Clock = std::chrono::steady_clock;
        const auto tFeat0 = benchStats ? Clock::now() : Clock::time_point{};
        AudioFeatures feat{};
        float rawF0BeforeNsdf = 0.0f;
        float dspPeriodicity = -1.0f;
        if (runInference) {
            if (syntheticMode_ || cpuMode == 2) {
                extractFastDspFeatures(modelFrame, inRmsDb, feat, dspPeriodicity);
                rawF0BeforeNsdf = feat.f0Hz;
            } else {
                featureExtractor_.call(modelFrame.data(), feat);
                rawF0BeforeNsdf = feat.f0Hz;
                if (feat.f0Hz >= 45.0f && feat.f0Hz <= 1800.0f) {
                    feat.f0Hz = correctOctaveNsdf(modelFrame, feat.f0Hz);
                }
            }
            lastFeat_ = feat;
            hasLastFeat_ = true;
        } else {
            feat = lastFeat_;
            rawF0BeforeNsdf = feat.f0Hz;
        }
        if (benchStats) {
            benchStats->featUs = std::chrono::duration<double, std::micro>(Clock::now() - tFeat0).count();
            benchStats->rawF0Hz = rawF0BeforeNsdf;
            benchStats->correctedF0Hz = feat.f0Hz;
            benchStats->loudnessDb = feat.loudnessDb;
        }

        // 3. Gate with 3 dB hysteresis + smooth ADSR envelope (10 ms frame step).
        const bool wasOpen = gateState_;
        if (!gateState_ && feat.loudnessDb > gateThresh) {
            gateState_ = true;
        } else if (gateState_ && feat.loudnessDb < (gateThresh - 3.0f)) {
            gateState_ = false;
        }

        const float attackMs   = std::clamp(params.attackMs.load(std::memory_order_relaxed), 1.0f, 2000.0f);
        const float decayMs    = std::clamp(params.decayMs.load(std::memory_order_relaxed), 10.0f, 2000.0f);
        const float sustainLvl = std::clamp(params.sustainPct.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;
        const float releaseMs  = std::clamp(params.releaseMs.load(std::memory_order_relaxed), 10.0f, 3000.0f);
        constexpr float kFrameMs = 10.0f;

        if (gateState_ && !wasOpen) {
            adsrStage_ = AdsrStage::Attack;
            noteAgeFrames_ = 0;
            noteLocked_ = false;
            pendingJumpFrames_ = 0;
        } else if (!gateState_ && wasOpen) {
            adsrStage_ = AdsrStage::Release;
            noteLocked_ = false;
            if (smoothedMidi_ > 1.0f) heldMidi_ = smoothedMidi_;
            heldLoudNorm_ = std::max(smoothedLoudNorm_, 0.25f);
        }

        // 4. Low-latency pitch tracking with attack periodicity lock, tail pitch freeze & squeak ceiling.
        const float rawMidi = hzToMidi(feat.f0Hz);
        // Restrict to musical instrument/guitar/voice range (65 Hz C2 .. 1600 Hz G6) to block high pick-scrape squeaks.
        const bool inPitchRange = (feat.f0Hz >= 65.0f && feat.f0Hz <= 1600.0f);
        const bool validPitch = inPitchRange && gateState_;

        // Compute real waveform periodicity (NSDF) for voicing filter, tail pitch freeze & pitch confidence.
        float periodicity = 0.0f;
        if (validPitch) {
            if (!runInference) {
                periodicity = lastPeriodicity_;
            } else if (dspPeriodicity >= 0.0f) {
                periodicity = std::clamp(dspPeriodicity, 0.0f, 1.0f);
                lastPeriodicity_ = periodicity;
            } else {
                const int lag = static_cast<int>(std::lround(kModelSampleRate / std::max(feat.f0Hz, 65.0f)));
                periodicity = std::clamp(nsdfPeakNear(modelFrame, lag), 0.0f, 1.0f);
                lastPeriodicity_ = periodicity;
            }
        } else {
            lastPeriodicity_ = 0.0f;
        }

        const float confTarget = validPitch ? periodicity : 0.0f;
        confEnv_ += (confTarget - confEnv_) * 0.35f;

        // Smooth voicing envelope: suppresses harmonic squeaks during fret buzz, finger slides, and dead mutes
        // while staying at 1.0 during clean ringing notes and Release tails.
        prevVoicingEnv_ = voicingEnv_;
        float voicingTarget = 0.0f;
        if (validPitch) {
            // Map periodicity [0.28 .. 0.58] -> [0.0 .. 1.0]
            voicingTarget = std::clamp((periodicity - 0.28f) / 0.30f, 0.0f, 1.0f);
        } else if (adsrStage_ == AdsrStage::Release) {
            voicingTarget = 1.0f;
        }
        const float vCoeff = (voicingTarget > voicingEnv_) ? 0.55f : 0.25f;
        voicingEnv_ += (voicingTarget - voicingEnv_) * vCoeff;

        const float dLoudDb = feat.loudnessDb - prevLoudDb_;
        prevLoudDb_ = feat.loudnessDb;

        float activeLoudNorm = feat.loudnessNorm;
        bool confirmedNoteJump = false;
        if (validPitch) {
            ++noteAgeFrames_;
            if (retriggerCooldown_ > 0) --retriggerCooldown_;
            const float smoothPct = std::clamp(params.pitchSmooth.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;

            // On fresh note onset, wait up to 2-3 frames until the string is cleanly periodic (NSDF >= 0.55).
            if (!noteLocked_) {
                if (periodicity >= 0.55f || noteAgeFrames_ >= 3) {
                    noteLocked_ = true;
                    smoothedMidi_ = rawMidi;
                    heldMidi_ = rawMidi;
                    pendingJumpFrames_ = 0;
                }
            } else if (periodicity >= 0.48f) {
                // Only update pitch when the waveform is genuinely periodic!
                // On noisy dying tails (periodicity < 0.48), FREEZE smoothedMidi_/heldMidi_ so the end of a note
                // never slips to a wrong pitch or squeak right before Release!
                const float signedJump = rawMidi - smoothedMidi_;
                const float jumpSt = std::fabs(signedJump);

                const bool isHarmonicError =
                    (noteAgeFrames_ > 8) && (
                        (std::fabs(signedJump - 12.0f) < 1.35f) ||
                        (std::fabs(signedJump + 12.0f) < 1.35f) ||
                        (std::fabs(signedJump - 19.0f) < 1.35f) ||
                        (std::fabs(signedJump - 24.0f) < 1.35f));

                if (smoothedMidi_ <= 1.0f) {
                    smoothedMidi_ = rawMidi;
                    pendingJumpFrames_ = 0;
                } else if (jumpSt >= 2.0f) {
                    // Always require at least 2 consecutive agreeing frames (20 ms) for any jump >= 2 st
                    // so a single-frame pitch glitch can NEVER squeak through!
                    const bool freshPick = (dLoudDb > 2.5f);
                    const int requiredFrames = (isHarmonicError && !freshPick) ? 10 : 2;

                    if (pendingJumpFrames_ > 0 && std::fabs(rawMidi - pendingJumpMidi_) < 1.5f) {
                        ++pendingJumpFrames_;
                        if (pendingJumpFrames_ >= requiredFrames) {
                            if (smoothPct < 0.80f) {
                                smoothedMidi_ = rawMidi;
                            } else {
                                const float alpha = 1.0f - std::pow(smoothPct, 0.35f) * 0.85f;
                                smoothedMidi_ += (rawMidi - smoothedMidi_) * alpha;
                            }
                            pendingJumpFrames_ = 0;
                            confirmedNoteJump = true;
                        }
                    } else {
                        pendingJumpMidi_ = rawMidi;
                        pendingJumpFrames_ = 1;
                    }
                } else {
                    pendingJumpFrames_ = 0;
                    if (smoothPct <= 0.01f) {
                        smoothedMidi_ = rawMidi;
                    } else {
                        const float alpha = 1.0f - std::pow(smoothPct, 0.35f) * 0.85f;
                        smoothedMidi_ += (rawMidi - smoothedMidi_) * alpha;
                    }
                }
                heldMidi_ = smoothedMidi_;
            } else {
                // Noisy/weak tail: hold last clean note rock-solid.
                pendingJumpFrames_ = 0;
            }

            // Smart ADSR retrigger: articulate fresh plucks/tonguing or confirmed note jumps while gate stays open
            // without zeroing adsrEnv_ (zero clicks, crisp plucked & wind articulation).
            if (noteLocked_ && retriggerCooldown_ == 0 && adsrStage_ != AdsrStage::Attack) {
                const bool freshTransient = (dLoudDb > 4.5f && feat.loudnessDb > (gateThresh + 8.0f));
                if (freshTransient || confirmedNoteJump) {
                    adsrStage_ = AdsrStage::Attack;
                    retriggerCooldown_ = 6; // 60 ms cooldown
                }
            }

            // Gentle guitar-friendly sustain leveling so bowed/wind instruments sing evenly as the string decays.
            const float shapedLoud = std::pow(std::clamp(feat.loudnessNorm, 0.0f, 1.0f), 0.82f);
            smoothedLoudNorm_ += (shapedLoud - smoothedLoudNorm_) * 0.35f;
            activeLoudNorm = smoothedLoudNorm_;
        } else if (adsrStage_ == AdsrStage::Release) {
            pendingJumpFrames_ = 0;
            smoothedMidi_ = heldMidi_;
            activeLoudNorm = heldLoudNorm_;
        }

        // Advance ADSR smoothly at 10 ms frame rate (wait 1-2 frames if fresh attack hasn't locked periodic pitch yet).
        prevAdsrEnv_ = adsrEnv_;
        switch (adsrStage_) {
        case AdsrStage::Idle:
            adsrEnv_ = 0.0f;
            break;
        case AdsrStage::Attack: {
            if (!noteLocked_) {
                adsrEnv_ = 0.0f;
                break;
            }
            const float step = kFrameMs / std::max(attackMs, 1.0f);
            adsrEnv_ += step;
            if (adsrEnv_ >= 1.0f) {
                adsrEnv_ = 1.0f;
                adsrStage_ = AdsrStage::Decay;
            }
            break;
        }
        case AdsrStage::Decay: {
            const float coeff = 1.0f - std::exp(-kFrameMs / std::max(decayMs * 0.35f, 1.0f));
            adsrEnv_ += (sustainLvl - adsrEnv_) * coeff;
            if (std::fabs(adsrEnv_ - sustainLvl) < 0.002f) {
                adsrEnv_ = sustainLvl;
                adsrStage_ = AdsrStage::Sustain;
            }
            break;
        }
        case AdsrStage::Sustain:
            adsrEnv_ += (sustainLvl - adsrEnv_) * 0.25f;
            break;
        case AdsrStage::Release: {
            const float coeff = 1.0f - std::exp(-kFrameMs / std::max(releaseMs * 0.35f, 1.0f));
            adsrEnv_ += (0.0f - adsrEnv_) * coeff;
            if (adsrEnv_ < 1e-4f) {
                adsrEnv_ = 0.0f;
                adsrStage_ = AdsrStage::Idle;
            }
            break;
        }
        }

        float procMidi = smoothedMidi_;
        const float autoTuneAmt = std::clamp(params.autotune.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;
        if (autoTuneAmt > 0.0f && procMidi > 1.0f) {
            const float nearest = std::round(procMidi);
            procMidi += (nearest - procMidi) * autoTuneAmt;
        }

        const float shiftSt = params.pitchShift.load(std::memory_order_relaxed);
        const float synthMidi = std::clamp(procMidi + shiftSt, 0.0f, 127.0f);
        const float synthF0Hz = (synthMidi > 1.0f) ? midiToHz(synthMidi) : 0.0f;
        const float synthF0Norm = synthMidi / 127.0f;

        // 5. Run DDSP GRU decoder (100 Hz in HQ, 50 Hz in Eco / Ultra Eco).
        const auto tDec0 = benchStats ? Clock::now() : Clock::time_point{};
        SynthesisControls ctrl{};
        if (runInference) {
            if (syntheticMode_) {
                decodeSyntheticControls(synthF0Norm, activeLoudNorm, ctrl);
            } else {
                activeDecoder_->call(synthF0Norm, activeLoudNorm, ctrl);
            }
            lastDecCtrl_ = ctrl;
            hasLastDecCtrl_ = true;
        } else {
            ctrl = lastDecCtrl_;
        }
        const auto tSynth0 = benchStats ? Clock::now() : Clock::time_point{};
        if (benchStats) {
            benchStats->decUs = std::chrono::duration<double, std::micro>(tSynth0 - tDec0).count();
            benchStats->synthF0Hz = synthF0Hz;
            benchStats->periodicity = periodicity;
            benchStats->adsrEnv = adsrEnv_;
        }

        // Smooth neural outputs (~25 ms EMA at 100 Hz) to eliminate frame-to-frame neural flutter/grain.
        constexpr float kAmpSmooth  = 0.38f;
        constexpr float kSpecSmooth = 0.34f;
        smoothedAmp_ += (ctrl.amplitude - smoothedAmp_) * kAmpSmooth;
        for (size_t i = 0; i < 60; ++i) {
            smoothedHarm_[i] += (ctrl.harmonics[i] - smoothedHarm_[i]) * kSpecSmooth;
        }
        for (size_t i = 0; i < 65; ++i) {
            smoothedNoise_[i] += (ctrl.noiseAmps[i] - smoothedNoise_[i]) * kSpecSmooth;
        }

        // 6. Stereo Harmonic synthesis directly at host SR (with Formant + Ensemble)
        //    + Noise synthesis at 16 kHz (upsampled with 4-point Hermite + LPF + band-limited 6.8..13.5 kHz air)
        //    + Gain-neutral Warmth (low-mid body + gentle analog saturation) + Stereo Acoustic Space (4-ch FDN).
        const int curModelIdx = std::clamp(params.model.load(std::memory_order_relaxed), 0, kModelCount - 1);
        const float modelTrim = dbToLin(kModelGainTrimDb[curModelIdx]);
        const float harmGain = dbToLin(params.harmonicsDb.load(std::memory_order_relaxed)) * modelTrim;
        const float noiseGain = dbToLin(params.noiseDb.load(std::memory_order_relaxed)) * modelTrim;
        const float brightNorm = std::clamp(params.brightness.load(std::memory_order_relaxed), -100.0f, 100.0f) * 0.01f;
        const float formantNorm = std::clamp(params.formant.load(std::memory_order_relaxed), -100.0f, 100.0f) * 0.01f;
        const float ensembleNorm = std::clamp(params.ensemble.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;
        const float spaceNorm = std::clamp(params.space.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;
        const float warmthNorm = std::clamp(params.warmth.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;

        if (adsrEnv_ > 1e-4f && spaceNorm > 0.001f) {
            spaceTailFrames_ = 160; // 1.6 s tail budget after note release
        }

        const size_t maxHarmonics = (cpuMode == 0) ? 60u : ((cpuMode == 1) ? 32u : 24u);
        const float maxHarmFreqHz = (cpuMode == 0) ? 18500.0f : ((cpuMode == 1) ? 13500.0f : 11500.0f);
        const bool reuseNoiseIr = (cpuMode >= 1) && !runInference;

        float displayHarm[16]{};
        harmonicSynth_.render(
            smoothedHarm_.data(), smoothedAmp_ * harmGain, synthF0Hz,
            brightNorm, formantNorm, ensembleNorm, displayHarm,
            maxHarmonics, maxHarmFreqHz);
        const auto& harmL = harmonicSynth_.outputL();
        const auto& harmR = harmonicSynth_.outputR();
        const auto& noiseAudio16k = noiseSynth_.render(smoothedNoise_.data(), noiseGain, reuseNoiseIr);

        // Scale display bars by current ADSR envelope so the spectrum fades smoothly on Release.
        for (int i = 0; i < 16; ++i) displayHarm[i] *= adsrEnv_;

        // Estimate top-band noise level (bands 57..64, ~7..8 kHz) for silky band-limited HF air (6.8..13.5 kHz).
        // Scaled to match NoiseSynth's 128-point IFFT normalization so vocal/bow air stays subtle and hiss-free.
        float topNoiseMag = 0.0f;
        for (size_t b = 57; b < 65; ++b) topNoiseMag += smoothedNoise_[b];
        topNoiseMag = (topNoiseMag * 0.125f) * noiseGain;
        const float airGain = (sampleRate_ > 24000.0 && cpuMode < 2)
            ? std::clamp(topNoiseMag * (0.065f + 0.045f * std::max(0.0f, brightNorm)), 0.0f, 0.045f)
            : 0.0f;

        // Smooth 20 ms fade-in after a model switch.
        prevModelFadeEnv_ = modelFadeEnv_;
        modelFadeEnv_ = std::min(1.0f, modelFadeEnv_ + 0.5f);

        // Gain-neutral Warmth waveshaper: preserves RMS at musical signal levels (~0.1..0.3)
        // while adding warm low-mid body (~280 Hz) and gentle 2nd/3rd harmonic glue.
        const bool useWarmth = (warmthNorm > 0.001f);
        const float warmDrive = 1.0f + 2.0f * warmthNorm;
        const float warmInvNorm = useWarmth ? (1.0f / (1.0f + 0.62f * (warmDrive - 1.0f))) : 1.0f;
        const float warmBodyGain = 0.22f * warmthNorm;
        const float warmAsym = 0.18f * warmthNorm;

        auto getNoiseSample = [&](int idx) -> float {
            if (idx < 0) {
                const int hIdx = 3 + idx;
                return upHist_[std::clamp(hIdx, 0, 2)];
            }
            return noiseAudio16k[std::min(static_cast<size_t>(idx), kModelHopSize - 1)];
        };

        float harmEnergy = 0.0f;
        float noiseEnergy = 0.0f;
        const float invUserHop = 1.0f / static_cast<float>(userHopSize_);
        const double upRatio = static_cast<double>(kModelHopSize) / static_cast<double>(userHopSize_);

        for (size_t i = 0; i < userHopSize_; ++i) {
            // Upsample 16 kHz noise -> host SR via 4-point Hermite + 4th-order Butterworth LPF (6.8 kHz).
            const double pos = static_cast<double>(i) * upRatio;
            const int idx = static_cast<int>(pos);
            const float t = static_cast<float>(pos - static_cast<double>(idx));

            const float ym1 = getNoiseSample(idx - 2);
            const float y0  = getNoiseSample(idx - 1);
            const float y1  = getNoiseSample(idx);
            const float y2  = getNoiseSample(idx + 1);

            const float c0 = y0;
            const float c1 = 0.5f * (y1 - ym1);
            const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
            const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
            const float cubicNoise = ((c3 * t + c2) * t + c1) * t + c0;
            float nSample = upLpf2_.process(upLpf1_.process(cubicNoise));

            if (airGain > 1e-6f) {
                nSample += airLpf_.process(airHpf_.process(nextAirWhite())) * airGain;
            }

            const float u = static_cast<float>(i) * invUserHop;
            const float env = prevAdsrEnv_ + (adsrEnv_ - prevAdsrEnv_) * u;
            const float vEnv = prevVoicingEnv_ + (voicingEnv_ - prevVoicingEnv_) * u;
            const float mFade = prevModelFadeEnv_ + (modelFadeEnv_ - prevModelFadeEnv_) * u;

            const float hL = harmL[i] * env * vEnv * mFade;
            const float hR = harmR[i] * env * vEnv * mFade;
            const float n = nSample * env * mFade;
            const float hMono = 0.5f * (hL + hR);
            harmEnergy += hMono * hMono;
            noiseEnergy += n * n;

            float yL = hL + n;
            float yR = hR + n;

            if (useWarmth) {
                yL += warmthLpfL_.process(yL) * warmBodyGain;
                yR += warmthLpfR_.process(yR) * warmBodyGain;
                yL = std::tanh(warmDrive * yL + warmAsym * yL * yL) * warmInvNorm;
                yR = std::tanh(warmDrive * yR + warmAsym * yR * yR) * warmInvNorm;
            }

            if (spaceNorm > 0.001f) {
                space_.process(yL, yR, spaceNorm);
            }

            yL = outDcHpfL_.process(yL);
            yR = outDcHpfR_.process(yR);

            // Gentle analog-style soft limiter above 0.85 to prevent harsh digital peak clipping.
            if (std::fabs(yL) > 0.85f) yL = 0.85f * std::tanh(yL / 0.85f);
            if (std::fabs(yR) > 0.85f) yR = 0.85f * std::tanh(yR / 0.85f);

            userOutHopL[i] = yL;
            userOutHopR[i] = yR;
        }
        upHist_[0] = noiseAudio16k[kModelHopSize - 3];
        upHist_[1] = noiseAudio16k[kModelHopSize - 2];
        upHist_[2] = noiseAudio16k[kModelHopSize - 1];

        if (benchStats) {
            benchStats->synthUs = std::chrono::duration<double, std::micro>(Clock::now() - tSynth0).count();
        }

        // 8. Publish telemetry for ~30 Hz Zynthian widget.
        const bool showPitch = (gateState_ || adsrEnv_ > 0.02f) && procMidi > 1.0f;
        telemetry.detectedPitch.store(showPitch ? std::clamp(procMidi, 0.0f, 127.0f) : 0.0f,
                                      std::memory_order_relaxed);
        telemetry.pitchConf.store(confEnv_, std::memory_order_relaxed);
        telemetry.gateOpen.store(adsrEnv_, std::memory_order_relaxed);
        const float totalEnergy = harmEnergy + noiseEnergy;
        const float nRatio = (totalEnergy > 1e-10f) ? (noiseEnergy / totalEnergy) : 0.0f;
        telemetry.noiseRatio.store(std::clamp(nRatio, 0.0f, 1.0f), std::memory_order_relaxed);
        for (size_t i = 0; i < 16; ++i) {
            telemetry.harm[i].store(displayHarm[i], std::memory_order_relaxed);
        }
    }

    DdspDecoder* getOrLoadDecoder(const std::string& bundleDir, int idx) {
        if (idx < 0 || idx >= kModelCount || !tflite_.loaded()) return nullptr;
        auto& slot = decoderCache_[static_cast<size_t>(idx)];
        if (slot && slot->ready()) return slot.get();

        const std::string fname = std::string(kModelNames[idx]) + ".tflite";
        const std::string path = findModelFile(bundleDir, fname);
        if (path.empty()) return nullptr;

        auto dec = std::make_unique<DdspDecoder>();
        if (!dec->load(tflite_, path, 1)) return nullptr;
        slot = std::move(dec);
        return slot.get();
    }

    void unloadAllDecoders() {
        activeDecoder_ = nullptr;
        for (auto& slot : decoderCache_) slot.reset();
    }

    float nextAirWhite() {
        uint32_t x = airRng_;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        airRng_ = x;
        return static_cast<float>(x) * (2.0f / 4294967295.0f) - 1.0f;
    }

    double sampleRate_{48000.0};
    size_t userHopSize_{480};
    size_t userFrameSize_{3072};

    SpscRingBuffer inputRing_;
    SpscRingBuffer outputRingL_;
    SpscRingBuffer outputRingR_;
    BiquadFilter inHpf_;
    BiquadFilter upLpf1_;
    BiquadFilter upLpf2_;
    BiquadFilter airHpf_;
    BiquadFilter airLpf_;
    BiquadFilter warmthLpfL_;
    BiquadFilter warmthLpfR_;
    BiquadFilter outDcHpfL_;
    BiquadFilter outDcHpfR_;
    HarmonicSynth harmonicSynth_;
    NoiseSynth noiseSynth_;
    AcousticSpace space_;

    TfliteApi tflite_;
    FeatureExtractor featureExtractor_;
    std::array<std::unique_ptr<DdspDecoder>, kModelCount> decoderCache_{};
    DdspDecoder* activeDecoder_{nullptr};

    enum class AdsrStage { Idle, Attack, Decay, Sustain, Release };

    float smoothedMidi_{0.0f};
    float heldMidi_{0.0f};
    float heldLoudNorm_{0.0f};
    float smoothedLoudNorm_{0.0f};
    float smoothedAmp_{0.0f};
    std::array<float, 60> smoothedHarm_{};
    std::array<float, 65> smoothedNoise_{};
    float pendingJumpMidi_{0.0f};
    int   pendingJumpFrames_{0};
    int   noteAgeFrames_{0};
    int   retriggerCooldown_{0};
    int   spaceTailFrames_{0};
    bool  noteLocked_{false};
    float voicingEnv_{0.0f};
    float prevVoicingEnv_{0.0f};
    float modelFadeEnv_{1.0f};
    float prevModelFadeEnv_{1.0f};
    float prevLoudDb_{-80.0f};
    float lastOutSampleL_{0.0f};
    float lastOutSampleR_{0.0f};
    bool  gateState_{false};
    AdsrStage adsrStage_{AdsrStage::Idle};
    float adsrEnv_{0.0f};
    float prevAdsrEnv_{0.0f};
    float confEnv_{0.0f};
    std::array<float, 3> upHist_{0.0f, 0.0f, 0.0f};
    uint32_t airRng_{0x9E3779B9u};
    uint32_t ecoHopCounter_{0};
    bool hasLastFeat_{false};
    bool hasLastDecCtrl_{false};
    bool wasSilenceBypass_{true};
    AudioFeatures lastFeat_{};
    SynthesisControls lastDecCtrl_{};
    float lastPeriodicity_{0.0f};

    // Fast 2-stage C++ MPM/NSDF pitch + RMS loudness extractor (~0.08-0.15 ms on Pi 5, ~30x faster than
    // extract_features_micro.tflite). Used in Ultra Eco mode and as offline benchmark fallback.
    static void extractFastDspFeatures(const std::array<float, kModelFrameSize>& x,
                                       float inRmsDb,
                                       AudioFeatures& out,
                                       float& outPeriodicity) {
        out.loudnessDb = std::clamp(inRmsDb, -80.0f, 0.0f);
        out.loudnessNorm = std::clamp((out.loudnessDb + 80.0f) / 80.0f, 0.0f, 1.0f);

        // Stage 1: Coarse NSDF scan over 65 Hz .. 1230 Hz (lags 13..246 @ 16 kHz) with stride-2 (128 MACs/lag).
        constexpr int kWin = 256;
        constexpr int kBase = static_cast<int>(kModelFrameSize) - kWin;
        float bestR = 0.0f;
        int bestLag = 0;
        std::array<float, 250> nsdf{};
        for (int lag = 13; lag <= 246; ++lag) {
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < kWin; i += 2) {
                const float a = x[static_cast<size_t>(kBase + i)];
                const float b = x[static_cast<size_t>(kBase + i - lag)];
                num += a * b;
                den += a * a + b * b;
            }
            const float r = (den > 1e-10f) ? (2.0f * num / den) : 0.0f;
            nsdf[static_cast<size_t>(lag)] = r;
            if (r > bestR) bestR = r;
        }

        // First strong peak above 0.85 * bestR (MPM rule) to avoid subharmonic lock.
        const float thresh = std::max(0.40f, bestR * 0.85f);
        for (int lag = 14; lag <= 245; ++lag) {
            const float r = nsdf[static_cast<size_t>(lag)];
            if (r >= thresh && r >= nsdf[static_cast<size_t>(lag - 1)] && r >= nsdf[static_cast<size_t>(lag + 1)]) {
                bestLag = lag;
                break;
            }
        }

        if (bestLag > 0) {
            // Stage 2: Full-resolution refinement around bestLag +/- 2 lags.
            const int lo = std::max(13, bestLag - 2);
            const int hi = std::min(246, bestLag + 2);
            float fine[5]{};
            int fineBestIdx = 0;
            float fineBestR = -1.0f;
            for (int lag = lo; lag <= hi; ++lag) {
                float num = 0.0f, den = 0.0f;
                for (int i = 0; i < kWin; ++i) {
                    const float a = x[static_cast<size_t>(kBase + i)];
                    const float b = x[static_cast<size_t>(kBase + i - lag)];
                    num += a * b;
                    den += a * a + b * b;
                }
                const float r = (den > 1e-10f) ? (2.0f * num / den) : 0.0f;
                const int idx = lag - lo;
                fine[idx] = r;
                if (r > fineBestR) {
                    fineBestR = r;
                    fineBestIdx = idx;
                }
            }
            const int refinedLag = lo + fineBestIdx;
            float delta = 0.0f;
            if (fineBestIdx > 0 && (lo + fineBestIdx) < hi) {
                const float y0 = fine[fineBestIdx - 1];
                const float y1 = fine[fineBestIdx];
                const float y2 = fine[fineBestIdx + 1];
                const float denom = 2.0f * (y0 - 2.0f * y1 + y2);
                if (std::fabs(denom) > 1e-8f) {
                    delta = std::clamp((y0 - y2) / denom, -0.5f, 0.5f);
                }
            }
            out.f0Hz = kModelSampleRate / (static_cast<float>(refinedLag) + delta);
            out.f0Norm = hzToMidi(out.f0Hz) / 127.0f;
            outPeriodicity = std::clamp(fineBestR, 0.0f, 1.0f);
        } else {
            out.f0Hz = 0.0f;
            out.f0Norm = 0.0f;
            outPeriodicity = 0.0f;
        }
    }

    // Offline-only synthetic DDSP decoder profile (violin-like harmonic spectrum + bow noise)
    // used only by tools/dsp_bench when libtensorflowlite_c.so is unavailable.
    static void decodeSyntheticControls(float f0Norm, float loudnessNorm, SynthesisControls& out) {
        const float l = std::clamp(loudnessNorm, 0.0f, 1.0f);
        out.amplitude = 0.35f * l * l;
        const float f0 = (f0Norm > 0.01f) ? midiToHz(f0Norm * 127.0f) : 220.0f;
        for (size_t h = 0; h < 60; ++h) {
            const float freq = f0 * static_cast<float>(h + 1);
            // Smooth violin-like formant envelope (body peaks around 450 Hz, 1100 Hz, 2600 Hz).
            const float rolloff = 1.0f / std::pow(static_cast<float>(h + 1), 1.15f);
            const float f1 = std::exp(-0.5f * std::pow((freq - 450.0f) / 180.0f, 2.0f));
            const float f2 = 0.7f * std::exp(-0.5f * std::pow((freq - 1150.0f) / 350.0f, 2.0f));
            const float f3 = 0.5f * std::exp(-0.5f * std::pow((freq - 2600.0f) / 700.0f, 2.0f));
            out.harmonics[h] = rolloff * (0.4f + f1 + f2 + f3);
        }
        for (size_t b = 0; b < 65; ++b) {
            const float normB = static_cast<float>(b) / 64.0f;
            // Subtle rosin/bow breath noise peaking in 2..6 kHz.
            out.noiseAmps[b] = 0.018f * l * (0.25f + 0.75f * std::sin(3.14159265f * normB));
        }
    }

    bool syntheticMode_{false};
    std::atomic<bool> running_{false};
    std::thread worker_;
};

} // namespace timbra
