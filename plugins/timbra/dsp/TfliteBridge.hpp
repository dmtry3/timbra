#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace timbra {

// Minimal TensorFlow Lite C API types (binary-compatible with tensorflow/lite/c/c_api.h).
struct TfLiteModel;
struct TfLiteInterpreterOptions;
struct TfLiteInterpreter;
struct TfLiteTensor;

enum TfLiteStatus : int {
    kTfLiteOk = 0,
    kTfLiteError = 1,
};

struct TfliteApi {
    void* handle = nullptr;

    TfLiteModel* (*ModelCreateFromFile)(const char* model_path) = nullptr;
    void (*ModelDelete)(TfLiteModel* model) = nullptr;

    TfLiteInterpreterOptions* (*InterpreterOptionsCreate)() = nullptr;
    void (*InterpreterOptionsDelete)(TfLiteInterpreterOptions* options) = nullptr;
    void (*InterpreterOptionsSetNumThreads)(TfLiteInterpreterOptions* options, int32_t num_threads) = nullptr;

    TfLiteInterpreter* (*InterpreterCreate)(const TfLiteModel* model,
                                            const TfLiteInterpreterOptions* optional_options) = nullptr;
    void (*InterpreterDelete)(TfLiteInterpreter* interpreter) = nullptr;
    TfLiteStatus (*InterpreterAllocateTensors)(TfLiteInterpreter* interpreter) = nullptr;
    TfLiteStatus (*InterpreterInvoke)(TfLiteInterpreter* interpreter) = nullptr;

    int32_t (*InterpreterGetInputTensorCount)(const TfLiteInterpreter* interpreter) = nullptr;
    TfLiteTensor* (*InterpreterGetInputTensor)(const TfLiteInterpreter* interpreter, int32_t input_index) = nullptr;
    int32_t (*InterpreterGetOutputTensorCount)(const TfLiteInterpreter* interpreter) = nullptr;
    const TfLiteTensor* (*InterpreterGetOutputTensor)(const TfLiteInterpreter* interpreter, int32_t output_index) = nullptr;

    const char* (*TensorName)(const TfLiteTensor* tensor) = nullptr;
    void* (*TensorData)(const TfLiteTensor* tensor) = nullptr;
    size_t (*TensorByteSize)(const TfLiteTensor* tensor) = nullptr;

    bool loaded() const { return handle != nullptr; }

    bool load(const std::string& bundleDir) {
        if (handle) return true;

        std::vector<std::string> candidates;
        if (!bundleDir.empty()) {
            candidates.push_back(bundleDir + "/libtensorflowlite_c.so");
            candidates.push_back(bundleDir + "/models/libtensorflowlite_c.so");
        }
        candidates.push_back("/zynthian/zynthian-my-data/files/timbra/libtensorflowlite_c.so");
        candidates.push_back("libtensorflow-lite.so.2.20.0");
        candidates.push_back("libtensorflow-lite.so.2.14.1");
        candidates.push_back("libtensorflow-lite.so");
        candidates.push_back("/usr/lib/aarch64-linux-gnu/libtensorflow-lite.so.2.20.0");
        candidates.push_back("/usr/lib/aarch64-linux-gnu/libtensorflow-lite.so.2.14.1");
        candidates.push_back("/usr/lib/aarch64-linux-gnu/libtensorflow-lite.so");
        candidates.push_back("/usr/local/lib/libtensorflowlite_c.so");
        candidates.push_back("/usr/lib/libtensorflowlite_c.so");
        candidates.push_back("libtensorflowlite_c.so");

        for (const auto& path : candidates) {
            handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (handle) break;
        }
        if (!handle) return false;

        auto sym = [this](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(handle, name));
            return fn != nullptr;
        };

        const bool ok =
            sym(ModelCreateFromFile, "TfLiteModelCreateFromFile") &&
            sym(ModelDelete, "TfLiteModelDelete") &&
            sym(InterpreterOptionsCreate, "TfLiteInterpreterOptionsCreate") &&
            sym(InterpreterOptionsDelete, "TfLiteInterpreterOptionsDelete") &&
            sym(InterpreterOptionsSetNumThreads, "TfLiteInterpreterOptionsSetNumThreads") &&
            sym(InterpreterCreate, "TfLiteInterpreterCreate") &&
            sym(InterpreterDelete, "TfLiteInterpreterDelete") &&
            sym(InterpreterAllocateTensors, "TfLiteInterpreterAllocateTensors") &&
            sym(InterpreterInvoke, "TfLiteInterpreterInvoke") &&
            sym(InterpreterGetInputTensorCount, "TfLiteInterpreterGetInputTensorCount") &&
            sym(InterpreterGetInputTensor, "TfLiteInterpreterGetInputTensor") &&
            sym(InterpreterGetOutputTensorCount, "TfLiteInterpreterGetOutputTensorCount") &&
            sym(InterpreterGetOutputTensor, "TfLiteInterpreterGetOutputTensor") &&
            sym(TensorName, "TfLiteTensorName") &&
            sym(TensorData, "TfLiteTensorData") &&
            sym(TensorByteSize, "TfLiteTensorByteSize");

        if (!ok) {
            dlclose(handle);
            handle = nullptr;
            return false;
        }
        return true;
    }

    ~TfliteApi() {
        if (handle) {
            dlclose(handle);
            handle = nullptr;
        }
    }
};

struct AudioFeatures {
    float f0Hz = 0.0f;
    float f0Norm = 0.0f;
    float loudnessDb = -80.0f;
    float loudnessNorm = 0.0f;
};

struct SynthesisControls {
    float amplitude = 0.0f;
    std::array<float, 60> harmonics{};
    std::array<float, 65> noiseAmps{};
};

// Wraps Magenta's extract_features_micro.tflite (1024-sample @ 16 kHz -> f0 & power).
class FeatureExtractor {
public:
    static constexpr size_t kFrameSize = 1024;

    FeatureExtractor() = default;
    ~FeatureExtractor() { unload(); }

    bool load(const TfliteApi& api, const std::string& modelPath, int numThreads = 2) {
        unload();
        api_ = &api;
        if (!api.loaded()) return false;

        model_ = api.ModelCreateFromFile(modelPath.c_str());
        if (!model_) return false;

        options_ = api.InterpreterOptionsCreate();
        if (options_) api.InterpreterOptionsSetNumThreads(options_, numThreads);

        interp_ = api.InterpreterCreate(model_, options_);
        if (!interp_ || api.InterpreterAllocateTensors(interp_) != kTfLiteOk) {
            unload();
            return false;
        }
        return true;
    }

    void unload() {
        if (api_) {
            if (interp_) api_->InterpreterDelete(interp_);
            if (options_) api_->InterpreterOptionsDelete(options_);
            if (model_) api_->ModelDelete(model_);
        }
        interp_ = nullptr;
        options_ = nullptr;
        model_ = nullptr;
        api_ = nullptr;
    }

    bool ready() const { return interp_ != nullptr; }

    bool call(const float* samples1024, AudioFeatures& out) {
        if (!interp_ || !api_) return false;

        TfLiteTensor* inTensor = api_->InterpreterGetInputTensor(interp_, 0);
        if (!inTensor) return false;
        const size_t bytes = api_->TensorByteSize(inTensor);
        float* inData = static_cast<float*>(api_->TensorData(inTensor));
        if (!inData || bytes < kFrameSize * sizeof(float)) return false;

        std::memcpy(inData, samples1024, kFrameSize * sizeof(float));

        if (api_->InterpreterInvoke(interp_) != kTfLiteOk) return false;

        // Output order in extract_features_micro.tflite (matching ddsp-vst FeatureExtractionModel.cpp):
        // [0] f0_scaled, [1] pw_scaled, [2] f0_hz, [3] pw_db
        const int32_t nOut = api_->InterpreterGetOutputTensorCount(interp_);
        if (nOut < 4) return false;

        auto readScalar = [this](int32_t idx) -> float {
            const TfLiteTensor* t = api_->InterpreterGetOutputTensor(interp_, idx);
            if (!t) return 0.0f;
            const float* d = static_cast<const float*>(api_->TensorData(t));
            return d ? d[0] : 0.0f;
        };

        out.f0Norm       = readScalar(0);
        out.loudnessNorm = readScalar(1);
        out.f0Hz         = readScalar(2);
        out.loudnessDb   = readScalar(3);
        return true;
    }

private:
    const TfliteApi* api_ = nullptr;
    TfLiteModel* model_ = nullptr;
    TfLiteInterpreterOptions* options_ = nullptr;
    TfLiteInterpreter* interp_ = nullptr;
};

// Wraps a Magenta DDSP-VST instrument .tflite model (stateful 512-unit GRU).
class DdspDecoder {
public:
    static constexpr size_t kGruStateSize = 512;

    DdspDecoder() { reset(); }
    ~DdspDecoder() { unload(); }

    void reset() {
        gruState_.fill(0.0f);
    }

    bool load(const TfliteApi& api, const std::string& modelPath, int numThreads = 1) {
        unload();
        api_ = &api;
        if (!api.loaded()) return false;

        model_ = api.ModelCreateFromFile(modelPath.c_str());
        if (!model_) return false;

        options_ = api.InterpreterOptionsCreate();
        if (options_) api.InterpreterOptionsSetNumThreads(options_, numThreads);

        interp_ = api.InterpreterCreate(model_, options_);
        if (!interp_ || api.InterpreterAllocateTensors(interp_) != kTfLiteOk) {
            unload();
            return false;
        }

        // Resolve input & output tensor indices by exact Magenta tensor names.
        inF0_ = inLoud_ = inState_ = -1;
        outAmp_ = outHarm_ = outNoise_ = outState_ = -1;

        const int32_t nIn = api.InterpreterGetInputTensorCount(interp_);
        for (int32_t i = 0; i < nIn; ++i) {
            const char* name = api.TensorName(api.InterpreterGetInputTensor(interp_, i));
            if (!name) continue;
            if (std::strcmp(name, "call_f0_scaled:0") == 0) inF0_ = i;
            else if (std::strcmp(name, "call_pw_scaled:0") == 0) inLoud_ = i;
            else if (std::strcmp(name, "call_state:0") == 0) inState_ = i;
        }

        const int32_t nOut = api.InterpreterGetOutputTensorCount(interp_);
        for (int32_t i = 0; i < nOut; ++i) {
            const char* name = api.TensorName(api.InterpreterGetOutputTensor(interp_, i));
            if (!name) continue;
            if (std::strcmp(name, "StatefulPartitionedCall:0") == 0) outAmp_ = i;
            else if (std::strcmp(name, "StatefulPartitionedCall:1") == 0) outHarm_ = i;
            else if (std::strcmp(name, "StatefulPartitionedCall:2") == 0) outNoise_ = i;
            else if (std::strcmp(name, "StatefulPartitionedCall:3") == 0) outState_ = i;
        }

        if (inF0_ < 0 || inLoud_ < 0 || inState_ < 0 ||
            outAmp_ < 0 || outHarm_ < 0 || outNoise_ < 0 || outState_ < 0) {
            unload();
            return false;
        }

        reset();
        return true;
    }

    void unload() {
        if (api_) {
            if (interp_) api_->InterpreterDelete(interp_);
            if (options_) api_->InterpreterOptionsDelete(options_);
            if (model_) api_->ModelDelete(model_);
        }
        interp_ = nullptr;
        options_ = nullptr;
        model_ = nullptr;
        api_ = nullptr;
    }

    bool ready() const { return interp_ != nullptr; }

    bool call(float f0Norm, float loudnessNorm, SynthesisControls& out) {
        if (!interp_ || !api_) return false;

        *static_cast<float*>(api_->TensorData(api_->InterpreterGetInputTensor(interp_, inF0_))) = f0Norm;
        *static_cast<float*>(api_->TensorData(api_->InterpreterGetInputTensor(interp_, inLoud_))) = loudnessNorm;
        std::memcpy(api_->TensorData(api_->InterpreterGetInputTensor(interp_, inState_)),
                    gruState_.data(), kGruStateSize * sizeof(float));

        if (api_->InterpreterInvoke(interp_) != kTfLiteOk) return false;

        out.amplitude = *static_cast<const float*>(api_->TensorData(api_->InterpreterGetOutputTensor(interp_, outAmp_)));
        std::memcpy(out.harmonics.data(),
                    api_->TensorData(api_->InterpreterGetOutputTensor(interp_, outHarm_)),
                    out.harmonics.size() * sizeof(float));
        std::memcpy(out.noiseAmps.data(),
                    api_->TensorData(api_->InterpreterGetOutputTensor(interp_, outNoise_)),
                    out.noiseAmps.size() * sizeof(float));
        std::memcpy(gruState_.data(),
                    api_->TensorData(api_->InterpreterGetOutputTensor(interp_, outState_)),
                    kGruStateSize * sizeof(float));

        // Guard against NaN outputs (mirrors ddsp-vst PredictControlsModel.cpp).
        if (!std::isfinite(out.amplitude)) out.amplitude = 0.0f;
        for (float& h : out.harmonics) {
            if (!std::isfinite(h)) {
                h = 0.0f;
                out.amplitude = 0.0f;
            }
        }
        for (float& n : out.noiseAmps) {
            if (!std::isfinite(n)) n = 0.0f;
        }
        return true;
    }

private:
    const TfliteApi* api_ = nullptr;
    TfLiteModel* model_ = nullptr;
    TfLiteInterpreterOptions* options_ = nullptr;
    TfLiteInterpreter* interp_ = nullptr;
    int32_t inF0_{-1}, inLoud_{-1}, inState_{-1};
    int32_t outAmp_{-1}, outHarm_{-1}, outNoise_{-1}, outState_{-1};
    std::array<float, kGruStateSize> gruState_{};
};

// Locate the directory containing the currently loaded .so (e.g. timbra.lv2/).
inline std::string getBundleDirectory() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&getBundleDirectory), &info) && info.dli_fname) {
        std::string path(info.dli_fname);
        const size_t slash = path.find_last_of('/');
        if (slash != std::string::npos) return path.substr(0, slash);
    }
    return {};
}

} // namespace timbra
