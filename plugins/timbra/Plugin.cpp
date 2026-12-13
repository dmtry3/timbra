/*
 * Timbra - DSP
 * Real-time audio-to-audio neural timbre transfer using Magenta DDSP models
 *
 * Copyright (C) 2026 dmtry3
 * License: GPL-3.0-or-later
 */

#include "DistrhoPlugin.hpp"
#include "ParamDefs.hpp"
#include "dsp/DdspEngine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

START_NAMESPACE_DISTRHO

class TimbraPlugin : public Plugin
{
public:
    TimbraPlugin()
        : Plugin(kParamCount, 0, 0)  // parameters, programs, states
    {
        for (uint32_t i = 0; i < kParamCount; ++i)
            fValues[i] = kParams[i].def;
        syncEngineParams();
        sampleRateChanged(getSampleRate());
    }

    ~TimbraPlugin() override
    {
        fEngine.stop();
    }

protected:
    // ----------------------------------------------------------------------------------------------------------------
    // Information

    const char* getLabel() const override { return "timbra"; }
    const char* getDescription() const override { return "Real-time audio-to-audio neural timbre transfer using Magenta DDSP models"; }
    const char* getMaker() const override { return "dmtry3"; }
    const char* getHomePage() const override { return "https://zynthian.org"; }
    const char* getLicense() const override { return "GPL-3.0-or-later"; }
    uint32_t getVersion() const override { return d_version(0, 2, 1); }

    // ----------------------------------------------------------------------------------------------------------------
    // Ports, parameters and groups (from ParamDefs.hpp)

    void initPortGroup(const uint32_t groupId, PortGroup& portGroup) override
    {
        if (groupId < kGroupCount)
        {
            portGroup.name = kGroups[groupId].name;
            portGroup.symbol = kGroups[groupId].symbol;
        }
    }

    void initParameter(const uint32_t index, Parameter& parameter) override
    {
        if (index >= kParamCount)
            return;
        const ParamDef& p(kParams[index]);
        if (p.designation != kParameterDesignationNull)
            parameter.initDesignation(p.designation);  // bypass: LV2 port "lv2_enabled", inverted by DPF
        parameter.hints = p.hints;
        parameter.name = p.name;
        parameter.symbol = p.symbol;
        parameter.unit = p.unit;
        parameter.ranges.min = p.min;
        parameter.ranges.max = p.max;
        parameter.ranges.def = p.def;
        parameter.groupId = p.group >= 0 ? static_cast<uint32_t>(p.group) : kPortGroupNone;
        if (p.enumCount > 0)
        {
            ParameterEnumerationValue* const values = new ParameterEnumerationValue[p.enumCount];
            for (uint32_t i = 0; i < p.enumCount; ++i)
            {
                values[i].label = p.enumLabels[i];
                values[i].value = p.min + i;
            }
            parameter.enumValues.count = p.enumCount;
            parameter.enumValues.restrictedMode = true;
            parameter.enumValues.values = values;
        }
    }

    float getParameterValue(const uint32_t index) const override
    {
        return index < kParamCount ? fValues[index] : 0.0f;
    }

    void setParameterValue(const uint32_t index, const float value) override
    {
        if (index >= kParamCount || (kParams[index].hints & kParameterIsOutput) != 0)
            return;

        fValues[index] = value;

        switch (index)
        {
        case kParamModel:
            fEngine.params.model.store(static_cast<int>(std::lround(value)), std::memory_order_relaxed);
            break;
        case kParamPitchShift:
            fEngine.params.pitchShift.store(value, std::memory_order_relaxed);
            break;
        case kParamHarmonics:
            fEngine.params.harmonicsDb.store(value, std::memory_order_relaxed);
            break;
        case kParamNoise:
            fEngine.params.noiseDb.store(value, std::memory_order_relaxed);
            break;
        case kParamBrightness:
            fEngine.params.brightness.store(value, std::memory_order_relaxed);
            break;
        case kParamInputGain:
            fEngine.params.inputGainDb.store(value, std::memory_order_relaxed);
            break;
        case kParamGate:
            fEngine.params.gateDb.store(value, std::memory_order_relaxed);
            break;
        case kParamPitchSmooth:
            fEngine.params.pitchSmooth.store(value, std::memory_order_relaxed);
            break;
        case kParamAutotune:
            fEngine.params.autotune.store(value, std::memory_order_relaxed);
            break;
        case kParamAttack:
            fEngine.params.attackMs.store(value, std::memory_order_relaxed);
            break;
        case kParamDecay:
            fEngine.params.decayMs.store(value, std::memory_order_relaxed);
            break;
        case kParamSustain:
            fEngine.params.sustainPct.store(value, std::memory_order_relaxed);
            break;
        case kParamRelease:
            fEngine.params.releaseMs.store(value, std::memory_order_relaxed);
            break;
        case kParamFormant:
            fEngine.params.formant.store(value, std::memory_order_relaxed);
            break;
        case kParamEnsemble:
            fEngine.params.ensemble.store(value, std::memory_order_relaxed);
            break;
        case kParamSpace:
            fEngine.params.space.store(value, std::memory_order_relaxed);
            break;
        case kParamWarmth:
            fEngine.params.warmth.store(value, std::memory_order_relaxed);
            break;
        case kParamCpuMode:
            fEngine.params.cpuMode.store(static_cast<int>(std::lround(value)), std::memory_order_relaxed);
            break;
        default:
            break;
        }
    }

    // ----------------------------------------------------------------------------------------------------------------
    // Processing

    void sampleRateChanged(const double sampleRate) override
    {
        fEngine.setSampleRate(sampleRate);
        const uint32_t lat = fEngine.getLatencyFrames();
        setLatency(lat);
        fDryDelayL.assign(lat, 0.0f);
        fDryDelayR.assign(lat, 0.0f);
        fDryDelayPos = 0;
        fBypassStep = 1.0f / (0.01f * static_cast<float>(sampleRate));  // 10 ms bypass crossfade
        fSmoothCoeff = 1.0f - std::exp(-1.0f / (0.005f * static_cast<float>(sampleRate))); // 5 ms gain/mix smooth
    }

    void activate() override
    {
        syncEngineParams();
        std::fill(fDryDelayL.begin(), fDryDelayL.end(), 0.0f);
        std::fill(fDryDelayR.begin(), fDryDelayR.end(), 0.0f);
        fDryDelayPos = 0;
        fBypassMix = isBypassed() ? 1.0f : 0.0f;
        fSmoothedMix = std::clamp(fValues[kParamMix] * 0.01f, 0.0f, 1.0f);
        fSmoothedOutGain = std::pow(10.0f, fValues[kParamOutputGain] * 0.05f);
        fEngine.start();
    }

    void deactivate() override
    {
        fEngine.stop();
    }

    bool isBypassed() const
    {
        return kBypassParam < kParamCount && fValues[kBypassParam < kParamCount ? kBypassParam : 0] > 0.5f;
    }

    // RT-safe only: no allocation, locks, I/O or logging here.
    void run(const float** const inputs, float** const outputs, const uint32_t frames) override
    {
        const float bypassTarget = isBypassed() ? 1.0f : 0.0f;
        const float targetMix = std::clamp(fValues[kParamMix] * 0.01f, 0.0f, 1.0f);
        const float targetOutGain = std::pow(10.0f, fValues[kParamOutputGain] * 0.05f);

        // Process in fixed-size chunks so we never allocate on the stack/heap for arbitrarily large host buffers.
        constexpr uint32_t kChunk = 256;
        float monoIn[kChunk];
        float wetL[kChunk];
        float wetR[kChunk];

        uint32_t offset = 0;
        while (offset < frames)
        {
            const uint32_t n = std::min(kChunk, frames - offset);

            // Sum stereo input to mono for DDSP analysis.
            for (uint32_t i = 0; i < n; ++i)
            {
                const float inL = inputs[0][offset + i];
                const float inR = inputs[1][offset + i];
                monoIn[i] = 0.5f * (inL + inR);
            }

            fEngine.pushInput(monoIn, n);
            fEngine.popOutput(wetL, wetR, n);

            for (uint32_t i = 0; i < n; ++i)
            {
                if (fBypassMix != bypassTarget)
                {
                    fBypassMix = (bypassTarget > fBypassMix)
                                     ? std::min(bypassTarget, fBypassMix + fBypassStep)
                                     : std::max(bypassTarget, fBypassMix - fBypassStep);
                }
                fSmoothedMix += (targetMix - fSmoothedMix) * fSmoothCoeff;
                fSmoothedOutGain += (targetOutGain - fSmoothedOutGain) * fSmoothCoeff;

                const float inL = inputs[0][offset + i];
                const float inR = inputs[1][offset + i];
                float dryL = inL;
                float dryR = inR;
                if (!fDryDelayL.empty())
                {
                    dryL = fDryDelayL[fDryDelayPos];
                    dryR = fDryDelayR[fDryDelayPos];
                    fDryDelayL[fDryDelayPos] = inL;
                    fDryDelayR[fDryDelayPos] = inR;
                    if (++fDryDelayPos >= fDryDelayL.size())
                        fDryDelayPos = 0;
                }
                const float outWetL = wetL[i] * fSmoothedOutGain;
                const float outWetR = wetR[i] * fSmoothedOutGain;

                const float mixL = dryL * (1.0f - fSmoothedMix) + outWetL * fSmoothedMix;
                const float mixR = dryR * (1.0f - fSmoothedMix) + outWetR * fSmoothedMix;

                outputs[0][offset + i] = mixL + (dryL - mixL) * fBypassMix;
                outputs[1][offset + i] = mixR + (dryR - mixR) * fBypassMix;
            }

            offset += n;
        }

        // Publish telemetry to LV2 output control ports (~30 Hz polling by Zynthian widget).
        fValues[kParamDetectedPitch] = fEngine.telemetry.detectedPitch.load(std::memory_order_relaxed);
        fValues[kParamPitchConf]     = fEngine.telemetry.pitchConf.load(std::memory_order_relaxed);
        fValues[kParamGateOpen]      = fEngine.telemetry.gateOpen.load(std::memory_order_relaxed);
        fValues[kParamNoiseRatio]    = fEngine.telemetry.noiseRatio.load(std::memory_order_relaxed);
        for (uint32_t h = 0; h < 16; ++h)
        {
            fValues[kParamHarm0 + h] = fEngine.telemetry.harm[h].load(std::memory_order_relaxed);
        }
    }

private:
    void syncEngineParams()
    {
        fEngine.params.model.store(static_cast<int>(std::lround(fValues[kParamModel])), std::memory_order_relaxed);
        fEngine.params.pitchShift.store(fValues[kParamPitchShift], std::memory_order_relaxed);
        fEngine.params.harmonicsDb.store(fValues[kParamHarmonics], std::memory_order_relaxed);
        fEngine.params.noiseDb.store(fValues[kParamNoise], std::memory_order_relaxed);
        fEngine.params.brightness.store(fValues[kParamBrightness], std::memory_order_relaxed);
        fEngine.params.inputGainDb.store(fValues[kParamInputGain], std::memory_order_relaxed);
        fEngine.params.gateDb.store(fValues[kParamGate], std::memory_order_relaxed);
        fEngine.params.pitchSmooth.store(fValues[kParamPitchSmooth], std::memory_order_relaxed);
        fEngine.params.autotune.store(fValues[kParamAutotune], std::memory_order_relaxed);
        fEngine.params.attackMs.store(fValues[kParamAttack], std::memory_order_relaxed);
        fEngine.params.decayMs.store(fValues[kParamDecay], std::memory_order_relaxed);
        fEngine.params.sustainPct.store(fValues[kParamSustain], std::memory_order_relaxed);
        fEngine.params.releaseMs.store(fValues[kParamRelease], std::memory_order_relaxed);
        fEngine.params.formant.store(fValues[kParamFormant], std::memory_order_relaxed);
        fEngine.params.ensemble.store(fValues[kParamEnsemble], std::memory_order_relaxed);
        fEngine.params.space.store(fValues[kParamSpace], std::memory_order_relaxed);
        fEngine.params.warmth.store(fValues[kParamWarmth], std::memory_order_relaxed);
        fEngine.params.cpuMode.store(static_cast<int>(std::lround(fValues[kParamCpuMode])), std::memory_order_relaxed);
    }

    float fValues[kParamCount];
    float fBypassMix = 0.0f;
    float fBypassStep = 0.0f;
    float fSmoothedMix = 1.0f;
    float fSmoothedOutGain = 1.0f;
    float fSmoothCoeff = 0.01f;

    std::vector<float> fDryDelayL;
    std::vector<float> fDryDelayR;
    size_t fDryDelayPos = 0;

    timbra::DdspEngine fEngine;

    DISTRHO_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(TimbraPlugin)
};

Plugin* createPlugin()
{
    return new TimbraPlugin();
}

END_NAMESPACE_DISTRHO
