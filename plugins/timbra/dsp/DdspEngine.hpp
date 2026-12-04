#pragma once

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

    DdspEngine() : inputRing_(32768), outputRing_(32768) {}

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
        outDcHpf_.configureHpf(25.0f, static_cast<float>(sampleRate_));

        if (wasRunning) start();
    }

    uint32_t getLatencyFrames() const {
        // 2 hops + 128-sample jitter cushion (~22.6 ms @ 48 kHz).
        return static_cast<uint32_t>(userHopSize_ * 2 + 128);
    }

    void start() {
        if (running_.load(std::memory_order_relaxed)) return;

        inputRing_.clear();
        outputRing_.clear();
        // Prime sliding window prefix and 1 hop + 128-sample jitter cushion of output latency.
        if (userFrameSize_ > userHopSize_) {
            inputRing_.pushZeros(userFrameSize_ - userHopSize_);
        }
        outputRing_.pushZeros(userHopSize_ + 128);

        inHpf_.reset();
        upLpf1_.reset();
        upLpf2_.reset();
        outDcHpf_.reset();
        harmonicSynth_.reset();
        noiseSynth_.reset();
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
        noteLocked_ = false;
        voicingEnv_ = 0.0f;
        prevVoicingEnv_ = 0.0f;
        prevLoudDb_ = -80.0f;
        lastOutSample_ = 0.0f;
        gateState_ = false;
        adsrStage_ = AdsrStage::Idle;
        adsrEnv_ = 0.0f;
        prevAdsrEnv_ = 0.0f;
        confEnv_ = 0.0f;
        upHist_ = {0.0f, 0.0f, 0.0f};

        running_.store(true, std::memory_order_release);
        worker_ = std::thread(&DdspEngine::workerLoop, this);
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

    // RT-safe: called from audio thread run(). Fills wetOut with synthesized mono samples.
    void popOutput(float* wetOut, uint32_t frames) {
        const size_t got = outputRing_.pop(wetOut, frames);
        if (got > 0) {
            lastOutSample_ = wetOut[got - 1];
        }
        if (got < frames) {
            // Smooth exponential decay instead of hard-stepping to 0.0 on a rare underrun.
            float s = lastOutSample_;
            for (size_t i = got; i < frames; ++i) {
                s *= 0.92f;
                wetOut[i] = s;
            }
            lastOutSample_ = s;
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
        std::array<float, kModelHopSize> synthHop{};
        std::vector<float> userOutHop(userHopSize_, 0.0f);

        while (running_.load(std::memory_order_acquire)) {
            // 1. Check for model switch on worker thread.
            const int reqModel = std::clamp(params.model.load(std::memory_order_relaxed), 0, kModelCount - 1);
            if (reqModel != loadedModelIdx && tflite_.loaded()) {
                const std::string fname = std::string(kModelNames[reqModel]) + ".tflite";
                const std::string path = findModelFile(bundleDir, fname);
                if (!path.empty() && decoder_.load(tflite_, path, 1)) {
                    loadedModelIdx = reqModel;
                } else {
                    decoder_.unload();
                    loadedModelIdx = reqModel;
                }
            }

            // 2. Process all available hops.
            bool didWork = false;
            while (inputRing_.availableRead() >= userFrameSize_ &&
                   outputRing_.availableWrite() >= userHopSize_) {
                didWork = true;
                if (!inputRing_.peek(userFrame.data(), userFrameSize_)) break;
                inputRing_.discard(userHopSize_);

                processFrame(userFrame, modelFrame, synthHop, userOutHop);
                outputRing_.push(userOutHop.data(), userHopSize_);
            }

            if (!didWork) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        decoder_.unload();
        featureExtractor_.unload();
    }

    void processFrame(const std::vector<float>& userFrame,
                      std::array<float, kModelFrameSize>& modelFrame,
                      std::array<float, kModelHopSize>& synthHop,
                      std::vector<float>& userOutHop) {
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
        if (!featureExtractor_.ready() || !decoder_.ready()) {
            std::fill(userOutHop.begin(), userOutHop.end(), 0.0f);
            telemetry.detectedPitch.store(0.0f, std::memory_order_relaxed);
            telemetry.pitchConf.store(0.0f, std::memory_order_relaxed);
            telemetry.gateOpen.store(0.0f, std::memory_order_relaxed);
            telemetry.noiseRatio.store(0.0f, std::memory_order_relaxed);
            for (auto& h : telemetry.harm) h.store(0.0f, std::memory_order_relaxed);
            return;
        }

        // Fast silence bypass: when completely idle and input is well below gate threshold,
        // skip TFLite inference & synthesis so idle CPU is < 2%.
        const float gateThresh = params.gateDb.load(std::memory_order_relaxed);
        float sumSqIn = 0.0f;
        for (size_t i = 0; i < kModelFrameSize; ++i) sumSqIn += modelFrame[i] * modelFrame[i];
        const float inRmsDb = 10.0f * std::log10(sumSqIn / static_cast<float>(kModelFrameSize) + 1e-12f);

        if (adsrStage_ == AdsrStage::Idle && !gateState_ && inRmsDb < (gateThresh - 10.0f)) {
            std::fill(userOutHop.begin(), userOutHop.end(), 0.0f);
            prevLoudDb_ = inRmsDb;
            telemetry.detectedPitch.store(0.0f, std::memory_order_relaxed);
            telemetry.pitchConf.store(0.0f, std::memory_order_relaxed);
            telemetry.gateOpen.store(0.0f, std::memory_order_relaxed);
            telemetry.noiseRatio.store(0.0f, std::memory_order_relaxed);
            for (auto& h : telemetry.harm) h.store(0.0f, std::memory_order_relaxed);
            return;
        }

        // 2. Feature extraction (extract_features_micro.tflite) + NSDF octave verification.
        AudioFeatures feat{};
        featureExtractor_.call(modelFrame.data(), feat);
        if (feat.f0Hz >= 45.0f && feat.f0Hz <= 1800.0f) {
            feat.f0Hz = correctOctaveNsdf(modelFrame, feat.f0Hz);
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
            const int lag = static_cast<int>(std::lround(kModelSampleRate / std::max(feat.f0Hz, 65.0f)));
            periodicity = std::clamp(nsdfPeakNear(modelFrame, lag), 0.0f, 1.0f);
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
        if (validPitch) {
            ++noteAgeFrames_;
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

        // 5. Run DDSP GRU decoder continuously so its recurrent timbre state stays natural and lush.
        SynthesisControls ctrl{};
        decoder_.call(synthF0Norm, activeLoudNorm, ctrl);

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

        // 6. Harmonic + Noise synthesis at 16 kHz (160 samples) with smooth per-sample ADSR shaping.
        const float harmGain = dbToLin(params.harmonicsDb.load(std::memory_order_relaxed));
        const float noiseGain = dbToLin(params.noiseDb.load(std::memory_order_relaxed));
        const float brightNorm = std::clamp(params.brightness.load(std::memory_order_relaxed), -100.0f, 100.0f) * 0.01f;

        float displayHarm[16]{};
        const auto& harmAudio = harmonicSynth_.render(
            smoothedHarm_.data(), smoothedAmp_ * harmGain, synthF0Hz, brightNorm, displayHarm);
        const auto& noiseAudio = noiseSynth_.render(smoothedNoise_.data(), noiseGain);

        // Scale display bars by current ADSR envelope so the spectrum fades smoothly on Release.
        for (int i = 0; i < 16; ++i) displayHarm[i] *= adsrEnv_;

        float harmEnergy = 0.0f;
        float noiseEnergy = 0.0f;
        const float invHop = 1.0f / static_cast<float>(kModelHopSize);
        for (size_t i = 0; i < kModelHopSize; ++i) {
            const float u = static_cast<float>(i) * invHop;
            const float env = prevAdsrEnv_ + (adsrEnv_ - prevAdsrEnv_) * u;
            const float vEnv = prevVoicingEnv_ + (voicingEnv_ - prevVoicingEnv_) * u;
            const float h = harmAudio[i] * env * vEnv;
            const float n = noiseAudio[i] * env;
            harmEnergy += h * h;
            noiseEnergy += n * n;
            synthHop[i] = h + n;
        }

        // 7. Upsample 160 samples @ 16 kHz -> userHopSize @ host SR using 4-point Hermite cubic
        //    interpolation + 4th-order Butterworth LPF (6.8 kHz) + 25 Hz DC blocker + gentle soft limiter.
        auto getSample = [&](int idx) -> float {
            if (idx < 0) {
                const int hIdx = 3 + idx;
                return upHist_[std::clamp(hIdx, 0, 2)];
            }
            return synthHop[std::min(static_cast<size_t>(idx), kModelHopSize - 1)];
        };

        const double upRatio = static_cast<double>(kModelHopSize) / static_cast<double>(userHopSize_);
        for (size_t i = 0; i < userHopSize_; ++i) {
            const double pos = static_cast<double>(i) * upRatio;
            const int idx = static_cast<int>(pos);
            const float t = static_cast<float>(pos - static_cast<double>(idx));

            const float ym1 = getSample(idx - 2);
            const float y0  = getSample(idx - 1);
            const float y1  = getSample(idx);
            const float y2  = getSample(idx + 1);

            const float c0 = y0;
            const float c1 = 0.5f * (y1 - ym1);
            const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
            const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
            const float cubic = ((c3 * t + c2) * t + c1) * t + c0;

            float y = outDcHpf_.process(upLpf2_.process(upLpf1_.process(cubic)));
            // Gentle analog-style soft limiter above 0.85 to prevent harsh digital peak clipping.
            if (std::fabs(y) > 0.85f) {
                y = 0.85f * std::tanh(y / 0.85f);
            }
            userOutHop[i] = y;
        }
        upHist_[0] = synthHop[kModelHopSize - 3];
        upHist_[1] = synthHop[kModelHopSize - 2];
        upHist_[2] = synthHop[kModelHopSize - 1];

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

    double sampleRate_{48000.0};
    size_t userHopSize_{960};
    size_t userFrameSize_{3072};

    SpscRingBuffer inputRing_;
    SpscRingBuffer outputRing_;
    BiquadFilter inHpf_;
    BiquadFilter upLpf1_;
    BiquadFilter upLpf2_;
    BiquadFilter outDcHpf_;
    HarmonicSynth harmonicSynth_;
    NoiseSynth noiseSynth_;

    TfliteApi tflite_;
    FeatureExtractor featureExtractor_;
    DdspDecoder decoder_;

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
    bool  noteLocked_{false};
    float voicingEnv_{0.0f};
    float prevVoicingEnv_{0.0f};
    float prevLoudDb_{-80.0f};
    float lastOutSample_{0.0f};
    bool  gateState_{false};
    AdsrStage adsrStage_{AdsrStage::Idle};
    float adsrEnv_{0.0f};
    float prevAdsrEnv_{0.0f};
    float confEnv_{0.0f};
    std::array<float, 3> upHist_{0.0f, 0.0f, 0.0f};

    std::atomic<bool> running_{false};
    std::thread worker_;
};

} // namespace timbra
