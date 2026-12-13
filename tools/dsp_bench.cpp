// Timbra offline DSP testbench & profiler.
// Compiles cleanly against plugins/timbra/dsp/DdspEngine.hpp with zero external dependencies.
// Usage:
//   ./bin/dsp_bench --suite [--model Violin] [--models-dir models] [--out-dir build/bench]
//   ./bin/dsp_bench --in guitar.wav --out out.wav [--model Violin] [--brightness 20]

#include "DdspEngine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

// Minimal PCM16 WAV reader (converts stereo to mono).
bool readWavMono(const std::string& path, std::vector<float>& outSamples, uint32_t& outSr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    char riff[4];
    uint32_t riffSize = 0;
    char wave[4];
    f.read(riff, 4);
    f.read(reinterpret_cast<char*>(&riffSize), 4);
    f.read(wave, 4);
    if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(wave, "WAVE", 4) != 0) return false;

    uint16_t audioFormat = 0, numChannels = 0, bitsPerSample = 0;
    uint32_t sampleRate = 0;
    std::vector<uint8_t> dataBytes;

    while (f) {
        char chunkId[4];
        uint32_t chunkSize = 0;
        f.read(chunkId, 4);
        f.read(reinterpret_cast<char*>(&chunkSize), 4);
        if (!f) break;

        if (std::memcmp(chunkId, "fmt ", 4) == 0) {
            std::vector<uint8_t> fmt(chunkSize);
            f.read(reinterpret_cast<char*>(fmt.data()), chunkSize);
            if (chunkSize >= 16) {
                std::memcpy(&audioFormat, fmt.data() + 0, 2);
                std::memcpy(&numChannels, fmt.data() + 2, 2);
                std::memcpy(&sampleRate, fmt.data() + 4, 4);
                std::memcpy(&bitsPerSample, fmt.data() + 14, 2);
            }
        } else if (std::memcmp(chunkId, "data", 4) == 0) {
            dataBytes.resize(chunkSize);
            f.read(reinterpret_cast<char*>(dataBytes.data()), chunkSize);
        } else {
            f.seekg(static_cast<std::streamoff>(chunkSize), std::ios::cur);
        }
        if (chunkSize & 1u) f.seekg(1, std::ios::cur);
    }

    if (audioFormat != 1 || bitsPerSample != 16 || numChannels == 0 || sampleRate == 0 || dataBytes.empty()) {
        return false;
    }

    const size_t frameBytes = static_cast<size_t>(numChannels) * 2;
    const size_t numFrames = dataBytes.size() / frameBytes;
    outSamples.resize(numFrames);
    const int16_t* pcm = reinterpret_cast<const int16_t*>(dataBytes.data());
    for (size_t i = 0; i < numFrames; ++i) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < numChannels; ++c) {
            acc += static_cast<float>(pcm[i * numChannels + c]) / 32768.0f;
        }
        outSamples[i] = acc / static_cast<float>(numChannels);
    }
    outSr = sampleRate;
    return true;
}

bool writeWavMono(const std::string& path, const std::vector<float>& samples, uint32_t sr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;

    const uint16_t numChannels = 1;
    const uint16_t bitsPerSample = 16;
    const uint32_t byteRate = sr * numChannels * (bitsPerSample / 8);
    const uint16_t blockAlign = numChannels * (bitsPerSample / 8);
    const uint32_t dataSize = static_cast<uint32_t>(samples.size() * sizeof(int16_t));
    const uint32_t riffSize = 36 + dataSize;

    f.write("RIFF", 4);
    f.write(reinterpret_cast<const char*>(&riffSize), 4);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    const uint32_t fmtSize = 16;
    const uint16_t audioFormat = 1;
    f.write(reinterpret_cast<const char*>(&fmtSize), 4);
    f.write(reinterpret_cast<const char*>(&audioFormat), 2);
    f.write(reinterpret_cast<const char*>(&numChannels), 2);
    f.write(reinterpret_cast<const char*>(&sr), 4);
    f.write(reinterpret_cast<const char*>(&byteRate), 4);
    f.write(reinterpret_cast<const char*>(&blockAlign), 2);
    f.write(reinterpret_cast<const char*>(&bitsPerSample), 2);
    f.write("data", 4);
    f.write(reinterpret_cast<const char*>(&dataSize), 4);

    for (float s : samples) {
        const float clamped = std::clamp(s, -1.0f, 1.0f);
        const int16_t pcm = static_cast<int16_t>(std::lround(clamped * 32767.0f));
        f.write(reinterpret_cast<const char*>(&pcm), 2);
    }
    return static_cast<bool>(f);
}

// Synthetic test signal generators @ sr.
std::vector<float> genSine(uint32_t sr, double sec, double freqHz, float amp = 0.5f) {
    const size_t n = static_cast<size_t>(sr * sec);
    std::vector<float> x(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sr;
        float env = 1.0f;
        if (t < 0.02) env = static_cast<float>(t / 0.02);
        else if (t > sec - 0.15) env = std::max(0.0f, static_cast<float>((sec - t) / 0.15));
        x[i] = amp * env * static_cast<float>(std::sin(2.0 * kPi * freqHz * t));
    }
    return x;
}

std::vector<float> genPluckDecay(uint32_t sr, double sec, double freqHz) {
    const size_t n = static_cast<size_t>(sr * sec);
    std::vector<float> x(n, 0.0f);
    uint32_t rng = 0xCAFEBABEu;
    auto white = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return static_cast<float>(rng) * (2.0f / 4294967295.0f) - 1.0f;
    };
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sr;
        if (t < 0.05) continue;
        const double tn = t - 0.05;
        const float env = static_cast<float>(std::exp(-tn * 2.1));
        const float pick = (tn < 0.012) ? (0.35f * white() * static_cast<float>(1.0 - tn / 0.012)) : 0.0f;
        double s = 0.0;
        for (int h = 1; h <= 10; ++h) {
            const double hDecay = std::exp(-tn * (0.4 * h));
            s += (hDecay / static_cast<double>(h)) * std::sin(2.0 * kPi * freqHz * h * tn);
        }
        x[i] = std::clamp(static_cast<float>(0.38 * env * s) + pick, -1.0f, 1.0f);
    }
    return x;
}

std::vector<float> genStaccato(uint32_t sr) {
    const double freqs[4] = {261.63, 329.63, 392.00, 523.25}; // C4 E4 G4 C5
    const double noteDur = 0.28;
    const double gapDur = 0.07;
    const double totalSec = 4 * (noteDur + gapDur) + 0.35;
    std::vector<float> x(static_cast<size_t>(sr * totalSec), 0.0f);
    for (int k = 0; k < 4; ++k) {
        const size_t start = static_cast<size_t>((k * (noteDur + gapDur) + 0.05) * sr);
        const size_t len = static_cast<size_t>(noteDur * sr);
        for (size_t i = 0; i < len && start + i < x.size(); ++i) {
            const double t = static_cast<double>(i) / sr;
            float env = 1.0f;
            if (t < 0.01) env = static_cast<float>(t / 0.01);
            else if (t > noteDur - 0.03) env = std::max(0.0f, static_cast<float>((noteDur - t) / 0.03));
            const double s = std::sin(2.0 * kPi * freqs[k] * t)
                           + 0.45 * std::sin(4.0 * kPi * freqs[k] * t)
                           + 0.25 * std::sin(6.0 * kPi * freqs[k] * t);
            x[start + i] = static_cast<float>(0.32 * env * s);
        }
    }
    return x;
}

std::vector<float> genVibrato(uint32_t sr, double sec, double baseHz) {
    const size_t n = static_cast<size_t>(sr * sec);
    std::vector<float> x(n, 0.0f);
    double phase = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sr;
        const double cents = 45.0 * std::sin(2.0 * kPi * 5.5 * t);
        const double f = baseHz * std::pow(2.0, cents / 1200.0);
        phase += 2.0 * kPi * f / sr;
        float env = 1.0f;
        if (t < 0.04) env = static_cast<float>(t / 0.04);
        else if (t > sec - 0.15) env = std::max(0.0f, static_cast<float>((sec - t) / 0.15));
        x[i] = 0.4f * env * static_cast<float>(std::sin(phase) + 0.35 * std::sin(2.0 * phase));
    }
    return x;
}

std::vector<float> genSilenceFloor(uint32_t sr, double sec) {
    const size_t n = static_cast<size_t>(sr * sec);
    std::vector<float> x(n, 0.0f);
    uint32_t rng = 0x13579BDFu;
    for (size_t i = 0; i < n; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const float w = static_cast<float>(rng) * (2.0f / 4294967295.0f) - 1.0f;
        x[i] = w * 0.00025f; // ~ -72 dBFS
    }
    return x;
}

struct Metrics {
    double rmsDb = -120.0;
    double peakDb = -120.0;
    double maxDelta = 0.0;
    double hfRatioPct = 0.0; // energy above 6.5 kHz / total energy (%)
    double avgFeatMs = 0.0;
    double avgDecMs = 0.0;
    double avgSynthMs = 0.0;
    double maxFrameMs = 0.0;
    double medianF0ErrCents = 0.0;
    int octaveErrors = 0;
    int nanCount = 0;
    int skippedFrames = 0;
    int activeFrames = 0;
};

Metrics analyzeOutput(const std::vector<float>& y,
                      const std::vector<timbra::FrameBenchStats>& stats,
                      uint32_t sr,
                      double expectedHz = 0.0) {
    Metrics m{};
    double sumSq = 0.0;
    double peak = 0.0;
    double maxDelta = 0.0;
    double prev = 0.0;

    // 2nd-order Butterworth HPF at 6.5 kHz to measure HF "air"/overtone energy.
    timbra::BiquadFilter hfFilter;
    hfFilter.configureHpf(6500.0f, static_cast<float>(sr));
    double hfSumSq = 0.0;

    for (size_t i = 0; i < y.size(); ++i) {
        const float s = y[i];
        if (!std::isfinite(s)) {
            ++m.nanCount;
            continue;
        }
        const double a = std::fabs(static_cast<double>(s));
        if (a > peak) peak = a;
        sumSq += static_cast<double>(s) * static_cast<double>(s);
        if (i > 0) {
            const double d = std::fabs(static_cast<double>(s) - prev);
            if (d > maxDelta) maxDelta = d;
        }
        prev = s;

        const float hf = hfFilter.process(s);
        hfSumSq += static_cast<double>(hf) * static_cast<double>(hf);
    }

    const double n = std::max<size_t>(1, y.size());
    m.rmsDb = 10.0 * std::log10(sumSq / n + 1e-12);
    m.peakDb = 20.0 * std::log10(peak + 1e-12);
    m.maxDelta = maxDelta;
    m.hfRatioPct = (sumSq > 1e-10) ? (100.0 * hfSumSq / sumSq) : 0.0;

    double sumFeat = 0.0, sumDec = 0.0, sumSynth = 0.0;
    std::vector<double> f0Errs;
    for (const auto& st : stats) {
        if (st.skippedSilence) {
            ++m.skippedFrames;
            continue;
        }
        ++m.activeFrames;
        sumFeat += st.featUs;
        sumDec += st.decUs;
        sumSynth += st.synthUs;
        const double totMs = (st.featUs + st.decUs + st.synthUs) * 0.001;
        if (totMs > m.maxFrameMs) m.maxFrameMs = totMs;

        if (expectedHz > 0.0 && st.adsrEnv > 0.25f && st.synthF0Hz > 20.0f) {
            const double cents = 1200.0 * std::log2(static_cast<double>(st.synthF0Hz) / expectedHz);
            f0Errs.push_back(std::fabs(cents));
            if (std::fabs(cents) > 500.0) ++m.octaveErrors;
        }
    }

    if (m.activeFrames > 0) {
        m.avgFeatMs = (sumFeat / m.activeFrames) * 0.001;
        m.avgDecMs = (sumDec / m.activeFrames) * 0.001;
        m.avgSynthMs = (sumSynth / m.activeFrames) * 0.001;
    }
    if (!f0Errs.empty()) {
        std::sort(f0Errs.begin(), f0Errs.end());
        m.medianF0ErrCents = f0Errs[f0Errs.size() / 2];
    }
    return m;
}

int parseModelIndex(const std::string& arg) {
    char* end = nullptr;
    const long v = std::strtol(arg.c_str(), &end, 10);
    if (end && *end == '\0' && v >= 0 && v < timbra::DdspEngine::kModelCount) {
        return static_cast<int>(v);
    }
    for (int i = 0; i < timbra::DdspEngine::kModelCount; ++i) {
        std::string name(timbra::DdspEngine::kModelNames[i]);
        std::string loA = arg, loB = name;
        std::transform(loA.begin(), loA.end(), loA.begin(), ::tolower);
        std::transform(loB.begin(), loB.end(), loB.begin(), ::tolower);
        if (loA == loB) return i;
    }
    return 9; // Violin default
}

void printRow(const std::string& name, const Metrics& m, bool hasExpectedF0) {
    std::printf("%-14s | %6.1f | %6.1f | %6.3f | %5.2f%% | %5.2f/%5.2f/%5.2f (max %5.2f) ms | ",
                name.c_str(), m.rmsDb, m.peakDb, m.maxDelta, m.hfRatioPct,
                m.avgFeatMs, m.avgDecMs, m.avgSynthMs, m.maxFrameMs);
    if (hasExpectedF0) {
        std::printf("F0err=%4.1fc octErr=%d ", m.medianF0ErrCents, m.octaveErrors);
    } else {
        std::printf("skip=%d/%d ", m.skippedFrames, m.skippedFrames + m.activeFrames);
    }
    std::printf("NaN=%d\n", m.nanCount);
}

} // namespace

int main(int argc, char** argv) {
    bool runSuite = false;
    bool allModels = false;
    bool forceNoTflite = false;
    std::string inWav, outWav, outDir;
    std::string modelsDir = "models";
    int modelIdx = 9; // Violin
    uint32_t sampleRate = 48000;
    float brightness = 0.0f;
    float pitchShift = 0.0f;
    float gateDb = -50.0f;
    float attackMs = 50.0f;
    float releaseMs = 220.0f;
    float formant = 0.0f;
    float ensemble = 0.0f;
    float space = 0.0f;
    float warmth = 0.0f;
    int cpuMode = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--suite") runSuite = true;
        else if (a == "--all-models") { runSuite = true; allModels = true; }
        else if (a == "--no-tflite") forceNoTflite = true;
        else if (a == "--in") inWav = next();
        else if (a == "--out") outWav = next();
        else if (a == "--out-dir") outDir = next();
        else if (a == "--models-dir") modelsDir = next();
        else if (a == "--model") modelIdx = parseModelIndex(next());
        else if (a == "--sr") sampleRate = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--brightness") brightness = std::strtof(next().c_str(), nullptr);
        else if (a == "--pitch-shift") pitchShift = std::strtof(next().c_str(), nullptr);
        else if (a == "--gate") gateDb = std::strtof(next().c_str(), nullptr);
        else if (a == "--attack") attackMs = std::strtof(next().c_str(), nullptr);
        else if (a == "--release") releaseMs = std::strtof(next().c_str(), nullptr);
        else if (a == "--formant") formant = std::strtof(next().c_str(), nullptr);
        else if (a == "--ensemble") ensemble = std::strtof(next().c_str(), nullptr);
        else if (a == "--space") space = std::strtof(next().c_str(), nullptr);
        else if (a == "--warmth") warmth = std::strtof(next().c_str(), nullptr);
        else if (a == "--cpu-mode") {
            const std::string m = next();
            if (m == "eco" || m == "ECO" || m == "1") cpuMode = 1;
            else if (m == "ultra" || m == "ULTRA" || m == "2") cpuMode = 2;
            else cpuMode = 0;
        }
        else if (a == "-h" || a == "--help") {
            std::printf("Timbra Offline DSP Testbench\n"
                        "  --suite                  Run built-in 5-signal test suite\n"
                        "  --all-models             Benchmark all 11 models on pluck_decay\n"
                        "  --in <in.wav>            Process input PCM16 WAV\n"
                        "  --out <out.wav>          Write output PCM16 WAV\n"
                        "  --out-dir <dir>          Save suite WAVs into directory\n"
                        "  --model <0..10|name>     Instrument model (default: Violin)\n"
                        "  --models-dir <dir>       Path to .tflite models (default: models)\n"
                        "  --sr <Hz>                Sample rate for suite (default: 48000)\n"
                        "  --no-tflite              Force synthetic DSP-only mode\n"
                        "  --brightness <-100..100> Brightness parameter\n"
                        "  --pitch-shift <-24..24>  Pitch shift in semitones\n"
                        "  --gate <-80..-10>        Gate threshold in dB\n");
            return 0;
        }
    }

    if (!runSuite && inWav.empty()) runSuite = true;
    if (!outDir.empty()) ::mkdir(outDir.c_str(), 0755);

    auto configureEngine = [&](timbra::DdspEngine& eng, int mIdx) -> timbra::OfflineInitStatus {
        eng.setSampleRate(static_cast<double>(sampleRate));
        eng.params.brightness.store(brightness, std::memory_order_relaxed);
        eng.params.pitchShift.store(pitchShift, std::memory_order_relaxed);
        eng.params.gateDb.store(gateDb, std::memory_order_relaxed);
        eng.params.attackMs.store(attackMs, std::memory_order_relaxed);
        eng.params.releaseMs.store(releaseMs, std::memory_order_relaxed);
        eng.params.formant.store(formant, std::memory_order_relaxed);
        eng.params.ensemble.store(ensemble, std::memory_order_relaxed);
        eng.params.space.store(space, std::memory_order_relaxed);
        eng.params.warmth.store(warmth, std::memory_order_relaxed);
        eng.params.cpuMode.store(cpuMode, std::memory_order_relaxed);
        if (forceNoTflite) {
            return eng.initOffline("__nonexistent__", mIdx, true);
        }
        return eng.initOffline(modelsDir, mIdx, true);
    };

    if (!inWav.empty()) {
        std::vector<float> monoIn;
        if (!readWavMono(inWav, monoIn, sampleRate)) {
            std::fprintf(stderr, "Error: failed to read PCM16 WAV '%s'\n", inWav.c_str());
            return 1;
        }
        timbra::DdspEngine eng;
        const auto st = configureEngine(eng, modelIdx);
        std::printf("Timbra DSP Bench | SR=%u Hz | Model=%s | Mode=%s\n",
                    sampleRate, timbra::DdspEngine::kModelNames[modelIdx],
                    st.usingSynthetic ? "Synthetic-DSP (no TFLite)" : "Real-TFLite");
        std::vector<float> wetOut;
        std::vector<timbra::FrameBenchStats> stats;
        eng.processOfflineBuffer(monoIn, wetOut, &stats);
        const Metrics m = analyzeOutput(wetOut, stats, sampleRate, 0.0);
        std::printf("%-14s | %6s | %6s | %6s | %6s | %-29s | %s\n",
                    "Case", "RMS dB", "PeakdB", "MaxΔy", "HF>6.5", "feat/dec/synth (max)", "Notes");
        printRow(inWav.substr(inWav.find_last_of('/') + 1), m, false);
        if (!outWav.empty()) {
            if (!writeWavMono(outWav, wetOut, sampleRate)) {
                std::fprintf(stderr, "Error: failed to write '%s'\n", outWav.c_str());
                return 1;
            }
            std::printf("Wrote %s\n", outWav.c_str());
        }
        return 0;
    }

    static const char* const kCpuNames[3] = {"HQ", "Eco", "Ultra"};
    timbra::DdspEngine eng;
    const auto st = configureEngine(eng, modelIdx);
    std::printf("Timbra DSP Bench | SR=%u Hz | Latency=%u smp (%.1f ms) | Model=%s | CPU=%s | Mode=%s\n",
                sampleRate, eng.getLatencyFrames(),
                1000.0 * eng.getLatencyFrames() / sampleRate,
                timbra::DdspEngine::kModelNames[modelIdx],
                kCpuNames[std::clamp(cpuMode, 0, 2)],
                st.usingSynthetic ? "Synthetic-DSP (no TFLite)" : "Real-TFLite");
    std::printf("------------------------------------------------------------------------------------------------------------\n");
    std::printf("%-14s | %6s | %6s | %6s | %6s | %-29s | %s\n",
                "Case", "RMS dB", "PeakdB", "MaxΔy", "HF>6.5", "feat/dec/synth (max)", "Notes");
    std::printf("------------------------------------------------------------------------------------------------------------\n");

    struct TestCase {
        std::string name;
        std::vector<float> audio;
        double expectedHz;
    };
    std::vector<TestCase> cases = {
        {"sine_440",      genSine(sampleRate, 1.5, 440.0),      440.0},
        {"pluck_220",     genPluckDecay(sampleRate, 2.0, 220.0), 220.0},
        {"staccato",      genStaccato(sampleRate),               0.0},
        {"vibrato_294",   genVibrato(sampleRate, 1.8, 293.66),   0.0},
        {"silence_floor", genSilenceFloor(sampleRate, 1.0),      0.0},
    };

    for (const auto& tc : cases) {
        eng.resetDspState();
        std::vector<float> wet;
        std::vector<timbra::FrameBenchStats> stats;
        eng.processOfflineBuffer(tc.audio, wet, &stats);
        const Metrics m = analyzeOutput(wet, stats, sampleRate, tc.expectedHz);
        printRow(tc.name, m, tc.expectedHz > 0.0);
        if (!outDir.empty()) {
            writeWavMono(outDir + "/" + tc.name + "_in.wav", tc.audio, sampleRate);
            writeWavMono(outDir + "/" + tc.name + "_out.wav", wet, sampleRate);
        }
    }

    if (allModels) {
        std::printf("\nAll-models level & CPU check (pluck_220):\n");
        const auto pluck = genPluckDecay(sampleRate, 1.5, 220.0);
        for (int i = 0; i < timbra::DdspEngine::kModelCount; ++i) {
            timbra::DdspEngine mEng;
            configureEngine(mEng, i);
            std::vector<float> wet;
            std::vector<timbra::FrameBenchStats> stats;
            mEng.processOfflineBuffer(pluck, wet, &stats);
            const Metrics m = analyzeOutput(wet, stats, sampleRate, 220.0);
            printRow(timbra::DdspEngine::kModelNames[i], m, true);
        }
    }

    return 0;
}
