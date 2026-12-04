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

// Simple 2nd-order Butterworth low-pass filter for anti-aliasing / reconstruction.
class BiquadLpf {
public:
    void configure(float cutoffHz, float sampleRate) {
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
        b0_ = b0 / a0;
        b1_ = b1 / a0;
        b2_ = b2 / a0;
        a1_ = a1 / a0;
        a2_ = a2 / a0;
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
    static constexpr size_t kModelHopSize    = 320;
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

        downLpf_.configure(7200.0f, static_cast<float>(sampleRate_));
        upLpf_.configure(7200.0f, static_cast<float>(sampleRate_));

        if (wasRunning) start();
    }

    uint32_t getLatencyFrames() const {
        // 2 hops (40 ms @ 48 kHz = 1920 samples): 1 hop accumulation + 1 hop worker safety margin.
        return static_cast<uint32_t>(userHopSize_ * 2);
    }

    void start() {
        if (running_.load(std::memory_order_relaxed)) return;

        inputRing_.clear();
        outputRing_.clear();
        // Prime sliding window prefix and 1 hop of initial output latency.
        if (userFrameSize_ > userHopSize_) {
            inputRing_.pushZeros(userFrameSize_ - userHopSize_);
        }
        outputRing_.pushZeros(userHopSize_);

        downLpf_.reset();
        upLpf_.reset();
        harmonicSynth_.reset();
        noiseSynth_.reset();
        smoothedMidi_ = 0.0f;
        heldMidi_ = 0.0f;
        heldLoudNorm_ = 0.0f;
        smoothedLoudNorm_ = 0.0f;
        prevLoudDb_ = -80.0f;
        prevRawMidi_ = 0.0f;
        pitchLocked_ = false;
        onsetWaitFrames_ = 0;
        midiHist_ = {0.0f, 0.0f, 0.0f};
        midiHistCount_ = 0;
        gateState_ = false;
        adsrStage_ = AdsrStage::Idle;
        adsrEnv_ = 0.0f;
        prevAdsrEnv_ = 0.0f;
        confEnv_ = 0.0f;
        prevUpsampleSample_ = 0.0f;

        running_.store(true, std::memory_order_release);
        worker_ = std::thread(&DdspEngine::workerLoop, this);
    }

    void stop() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        if (worker_.joinable()) worker_.join();
    }

    // RT-safe: called from audio thread run(). Zero locks, zero allocations, zero syscalls.
    void pushInput(const float* monoSamples, uint32_t frames) {
        inputRing_.push(monoSamples, frames);
    }

    // RT-safe: called from audio thread run(). Fills wetOut with synthesized mono samples.
    void popOutput(float* wetOut, uint32_t frames) {
        const size_t got = outputRing_.pop(wetOut, frames);
        if (got < frames) {
            std::memset(wetOut + got, 0, (frames - got) * sizeof(float));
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

    void workerLoop() {
        const std::string bundleDir = getBundleDirectory();
        tflite_.load(bundleDir);

        if (tflite_.loaded()) {
            const std::string featPath = findModelFile(bundleDir, "extract_features_micro.tflite");
            if (!featPath.empty()) {
                featureExtractor_.load(tflite_, featPath, 2);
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
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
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

        // Apply LPF across only the newest hop for state continuity, or statelessly over window.
        // Simple per-frame linear resampling with gentle 3-tap box anti-alias when ratio >= 2.
        const bool decimate3 = (sampleRate_ >= 40000.0);
        for (size_t i = 0; i < kModelFrameSize; ++i) {
            const double pos = static_cast<double>(i) * ratio;
            const size_t idx = static_cast<size_t>(pos);
            const float frac = static_cast<float>(pos - static_cast<double>(idx));
            float s = 0.0f;
            if (decimate3 && idx >= 1 && idx + 1 < userFrameSize_) {
                s = 0.25f * userFrame[idx - 1] + 0.5f * userFrame[idx] + 0.25f * userFrame[idx + 1];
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

        // 2. Feature extraction (extract_features_micro.tflite).
        AudioFeatures feat{};
        featureExtractor_.call(modelFrame.data(), feat);

        // 3. Gate with 3 dB hysteresis + guitar pick onset re-trigger + ADSR envelope (20 ms frame step).
        const float gateThresh = params.gateDb.load(std::memory_order_relaxed);
        const bool wasOpen = gateState_;
        if (!gateState_ && feat.loudnessDb > gateThresh) {
            gateState_ = true;
        } else if (gateState_ && feat.loudnessDb < (gateThresh - 3.0f)) {
            gateState_ = false;
        }

        const float dLoudDb = feat.loudnessDb - prevLoudDb_;
        prevLoudDb_ = feat.loudnessDb;

        // Detect a fresh note: either gate just opened, or a strong pick transient while gate is already open.
        const bool pickRetrigger = gateState_ && wasOpen && (dLoudDb > 7.5f) && (feat.loudnessDb > gateThresh + 4.0f);
        const bool noteOnset = (gateState_ && !wasOpen) || pickRetrigger;

        const float attackMs   = std::clamp(params.attackMs.load(std::memory_order_relaxed), 1.0f, 2000.0f);
        const float decayMs    = std::clamp(params.decayMs.load(std::memory_order_relaxed), 10.0f, 2000.0f);
        const float sustainLvl = std::clamp(params.sustainPct.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;
        const float releaseMs  = std::clamp(params.releaseMs.load(std::memory_order_relaxed), 10.0f, 3000.0f);
        constexpr float kFrameMs = 20.0f;

        if (noteOnset) {
            // Clear stale pitch history so previous note never causes a glide on the new attack.
            midiHistCount_ = 0;
            pitchLocked_ = false;
            onsetWaitFrames_ = 0;
            if (!wasOpen) {
                adsrStage_ = AdsrStage::Attack;
            } else {
                // Soft re-attack on picked consecutive note (dip slightly only if attack is audible).
                adsrStage_ = AdsrStage::Attack;
                if (attackMs > 25.0f) adsrEnv_ *= 0.55f;
            }
        } else if (!gateState_ && wasOpen) {
            adsrStage_ = AdsrStage::Release;
            if (smoothedMidi_ > 1.0f) heldMidi_ = smoothedMidi_;
            heldLoudNorm_ = std::max(smoothedLoudNorm_, 0.25f);
        }

        // 4. Pitch tracking with onset stability lock, median glitch guard, and interval-aware smoothing.
        const float rawMidi = hzToMidi(feat.f0Hz);
        const bool validPitch = (feat.f0Hz >= 25.0f && feat.f0Hz <= 4200.0f && gateState_);

        const float confTarget = validPitch ? std::clamp((feat.loudnessDb - (gateThresh - 6.0f)) / 24.0f, 0.0f, 1.0f) : 0.0f;
        confEnv_ += (confTarget - confEnv_) * 0.45f;

        float activeLoudNorm = heldLoudNorm_;
        if (validPitch) {
            if (!pitchLocked_) {
                ++onsetWaitFrames_;
                // Lock onto the new note as soon as 2 consecutive frames agree within 1.5 st
                // (or after 3 frames max = 60 ms so we never stall).
                const bool stable = (onsetWaitFrames_ >= 2) && (std::fabs(rawMidi - prevRawMidi_) < 1.5f);
                if (stable || onsetWaitFrames_ >= 3) {
                    pitchLocked_ = true;
                    smoothedMidi_ = rawMidi;
                    heldMidi_ = rawMidi;
                    midiHist_ = {rawMidi, rawMidi, rawMidi};
                    midiHistCount_ = 3;
                }
            } else {
                // 3-frame median filter eliminates single-frame octave/transient spikes.
                midiHist_[0] = midiHist_[1];
                midiHist_[1] = midiHist_[2];
                midiHist_[2] = rawMidi;
                if (midiHistCount_ < 3) ++midiHistCount_;

                float medMidi = rawMidi;
                if (midiHistCount_ >= 3) {
                    float a = midiHist_[0], b = midiHist_[1], c = midiHist_[2];
                    if (a > b) std::swap(a, b);
                    if (b > c) std::swap(b, c);
                    if (a > b) std::swap(a, b);
                    medMidi = b;
                }

                const float smoothPct = std::clamp(params.pitchSmooth.load(std::memory_order_relaxed), 0.0f, 100.0f) * 0.01f;
                const float jumpSt = std::fabs(medMidi - smoothedMidi_);

                // Interval-aware smoothing:
                // - Small pitch changes (< 2.5 st, vibrato/bends): smooth with pitchSmooth.
                // - Distinct note jumps (>= 2.5 st): snap cleanly unless user explicitly cranks pitchSmooth > 80% for portamento.
                if (smoothedMidi_ <= 1.0f || smoothPct <= 0.01f || (jumpSt >= 2.5f && smoothPct < 0.80f)) {
                    smoothedMidi_ = medMidi;
                } else {
                    const float alpha = 1.0f - std::pow(smoothPct, 0.35f) * 0.88f;
                    smoothedMidi_ += (medMidi - smoothedMidi_) * alpha;
                }
                heldMidi_ = smoothedMidi_;
            }
            prevRawMidi_ = rawMidi;

            // Gentle loudness smoothing for expressive, steady bowing/breath.
            smoothedLoudNorm_ += (feat.loudnessNorm - smoothedLoudNorm_) * 0.55f;
            activeLoudNorm = smoothedLoudNorm_;
        } else if (adsrStage_ == AdsrStage::Release) {
            smoothedMidi_ = heldMidi_;
            activeLoudNorm = heldLoudNorm_;
        }

        // Advance ADSR (hold Attack at 0 during the 1-2 frame pick-transient settle so bogus pitch is muted).
        prevAdsrEnv_ = adsrEnv_;
        switch (adsrStage_) {
        case AdsrStage::Idle:
            adsrEnv_ = 0.0f;
            break;
        case AdsrStage::Attack: {
            if (!pitchLocked_ && !wasOpen) {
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
            adsrEnv_ += (sustainLvl - adsrEnv_) * 0.35f;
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

        // 5. DDSP decoder inference (skip when completely idle to save CPU).
        SynthesisControls ctrl{};
        if (adsrEnv_ > 1e-4f || prevAdsrEnv_ > 1e-4f) {
            decoder_.call(synthF0Norm, activeLoudNorm, ctrl);
        }

        // 6. Harmonic + Noise synthesis at 16 kHz (320 samples) with smooth per-sample ADSR shaping.
        const float harmGain = dbToLin(params.harmonicsDb.load(std::memory_order_relaxed));
        const float noiseGain = dbToLin(params.noiseDb.load(std::memory_order_relaxed));
        const float brightNorm = std::clamp(params.brightness.load(std::memory_order_relaxed), -100.0f, 100.0f) * 0.01f;

        float displayHarm[16]{};
        const auto& harmAudio = harmonicSynth_.render(
            ctrl.harmonics.data(), ctrl.amplitude * harmGain, synthF0Hz, brightNorm, displayHarm);
        const auto& noiseAudio = noiseSynth_.render(ctrl.noiseAmps.data(), noiseGain);

        // Scale display bars by current ADSR envelope so the spectrum fades smoothly on Release.
        for (int i = 0; i < 16; ++i) displayHarm[i] *= adsrEnv_;

        float harmEnergy = 0.0f;
        float noiseEnergy = 0.0f;
        const float invHop = 1.0f / static_cast<float>(kModelHopSize);
        for (size_t i = 0; i < kModelHopSize; ++i) {
            const float env = prevAdsrEnv_ + (adsrEnv_ - prevAdsrEnv_) * (static_cast<float>(i) * invHop);
            const float h = harmAudio[i] * env;
            const float n = noiseAudio[i] * env;
            harmEnergy += h * h;
            noiseEnergy += n * n;
            synthHop[i] = h + n;
        }

        // 7. Upsample 320 samples @ 16 kHz -> userHopSize @ host SR with reconstruction LPF.
        const double upRatio = static_cast<double>(kModelHopSize) / static_cast<double>(userHopSize_);
        for (size_t i = 0; i < userHopSize_; ++i) {
            const double pos = static_cast<double>(i) * upRatio;
            const size_t idx = static_cast<size_t>(pos);
            const float frac = static_cast<float>(pos - static_cast<double>(idx));
            const float s0 = (idx == 0) ? prevUpsampleSample_ : synthHop[idx - 1];
            const float s1 = (idx < kModelHopSize) ? synthHop[idx] : synthHop[kModelHopSize - 1];
            const float interp = s0 + (s1 - s0) * frac;
            userOutHop[i] = upLpf_.process(interp);
        }
        prevUpsampleSample_ = synthHop[kModelHopSize - 1];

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
    BiquadLpf downLpf_;
    BiquadLpf upLpf_;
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
    float prevLoudDb_{-80.0f};
    float prevRawMidi_{0.0f};
    bool  pitchLocked_{false};
    int   onsetWaitFrames_{0};
    std::array<float, 3> midiHist_{0.0f, 0.0f, 0.0f};
    int   midiHistCount_{0};
    bool  gateState_{false};
    AdsrStage adsrStage_{AdsrStage::Idle};
    float adsrEnv_{0.0f};
    float prevAdsrEnv_{0.0f};
    float confEnv_{0.0f};
    float prevUpsampleSample_{0.0f};

    std::atomic<bool> running_{false};
    std::thread worker_;
};

} // namespace timbra
