/*
 * Timbra - parameters and port groups, shared by DSP (Plugin.cpp) and GUI (UI.cpp).
 * Symbols are stable API (presets, snapshots, MIDI learn, zynthian widget): don't rename them lightly.
 * Control pages in zynthian = port groups (4 controls per page).
 */

#pragma once

#include "DistrhoDetails.hpp"

START_NAMESPACE_DISTRHO

enum ParamId : uint32_t {
    kParamModel = 0,
    kParamPitchShift = 1,
    kParamMix = 2,
    kParamBypass = 3,
    kParamHarmonics = 4,
    kParamNoise = 5,
    kParamBrightness = 6,
    kParamOutputGain = 7,
    kParamInputGain = 8,
    kParamGate = 9,
    kParamPitchSmooth = 10,
    kParamAutotune = 11,
    kParamDetectedPitch = 12,  // output
    kParamPitchConf = 13,  // output
    kParamGateOpen = 14,  // output
    kParamNoiseRatio = 15,  // output
    kParamHarm0 = 16,  // output
    kParamHarm1 = 17,  // output
    kParamHarm2 = 18,  // output
    kParamHarm3 = 19,  // output
    kParamHarm4 = 20,  // output
    kParamHarm5 = 21,  // output
    kParamHarm6 = 22,  // output
    kParamHarm7 = 23,  // output
    kParamHarm8 = 24,  // output
    kParamHarm9 = 25,  // output
    kParamHarm10 = 26,  // output
    kParamHarm11 = 27,  // output
    kParamHarm12 = 28,  // output
    kParamHarm13 = 29,  // output
    kParamHarm14 = 30,  // output
    kParamHarm15 = 31,  // output
    kParamCount
};

enum GroupId : uint32_t {
    kGroupMain = 0,
    kGroupTone = 1,
    kGroupTracking = 2,
    kGroupCount
};

struct GroupDef {
    const char* symbol;
    const char* name;
};

struct ParamDef {
    const char* symbol;
    const char* name;
    const char* unit;
    float min, max, def;
    uint32_t hints;
    int32_t group;  // GroupId or -1
    const char* const* enumLabels;
    uint32_t enumCount;
    ParameterDesignation designation;  // kParameterDesignationBypass: 1 = bypassed (LV2 port lv2_enabled)
};

static const char* const kEnumModel[] = { "Bassoon", "Clarinet", "Flute", "Melodica", "Saxophone", "Sitar", "Trombone", "Trumpet", "Tuba", "Violin", "Vowels" };

static const GroupDef kGroups[kGroupCount > 0 ? static_cast<uint32_t>(kGroupCount) : 1u] = {
    { "main", "Main" },
    { "tone", "Tone" },
    { "tracking", "Tracking" },
};

static const ParamDef kParams[kParamCount] = {
    { "model", "Model", "", 0.0f, 10.0f, 9.0f, kParameterIsAutomatable | kParameterIsInteger, 0, kEnumModel, 11, kParameterDesignationNull },
    { "pitch_shift", "Pitch Shift", "st", -24.0f, 24.0f, 0.0f, kParameterIsAutomatable | kParameterIsInteger, 0, nullptr, 0, kParameterDesignationNull },
    { "mix", "Dry/Wet", "%", 0.0f, 100.0f, 100.0f, kParameterIsAutomatable, 0, nullptr, 0, kParameterDesignationNull },
    { "bypass", "Bypass", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsBoolean, 0, nullptr, 0, kParameterDesignationBypass },
    { "harmonics", "Harmonics", "dB", -24.0f, 12.0f, 0.0f, kParameterIsAutomatable, 1, nullptr, 0, kParameterDesignationNull },
    { "noise", "Noise", "dB", -24.0f, 12.0f, 0.0f, kParameterIsAutomatable, 1, nullptr, 0, kParameterDesignationNull },
    { "brightness", "Brightness", "%", -100.0f, 100.0f, 0.0f, kParameterIsAutomatable, 1, nullptr, 0, kParameterDesignationNull },
    { "output_gain", "Output", "dB", -24.0f, 24.0f, 0.0f, kParameterIsAutomatable, 1, nullptr, 0, kParameterDesignationNull },
    { "input_gain", "Input Gain", "dB", -24.0f, 24.0f, 0.0f, kParameterIsAutomatable, 2, nullptr, 0, kParameterDesignationNull },
    { "gate", "Gate", "dB", -80.0f, -10.0f, -50.0f, kParameterIsAutomatable, 2, nullptr, 0, kParameterDesignationNull },
    { "pitch_smooth", "Pitch Smooth", "%", 0.0f, 100.0f, 25.0f, kParameterIsAutomatable, 2, nullptr, 0, kParameterDesignationNull },
    { "autotune", "Auto-Tune", "%", 0.0f, 100.0f, 0.0f, kParameterIsAutomatable, 2, nullptr, 0, kParameterDesignationNull },
    { "detected_pitch", "Detected Pitch", "", 0.0f, 127.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "pitch_conf", "Pitch Confidence", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "gate_open", "Gate Active", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "noise_ratio", "Noise Ratio", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_0", "Harmonic 1", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_1", "Harmonic 2", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_2", "Harmonic 3", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_3", "Harmonic 4", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_4", "Harmonic 5", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_5", "Harmonic 6", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_6", "Harmonic 7", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_7", "Harmonic 8", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_8", "Harmonic 9", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_9", "Harmonic 10", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_10", "Harmonic 11", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_11", "Harmonic 12", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_12", "Harmonic 13", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_13", "Harmonic 14", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_14", "Harmonic 15", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
    { "harm_15", "Harmonic 16", "", 0.0f, 1.0f, 0.0f, kParameterIsAutomatable | kParameterIsOutput, -1, nullptr, 0, kParameterDesignationNull },
};

// Bypass parameter (kParamCount if none): Plugin.cpp crossfades to the dry input while bypassed
static const uint32_t kBypassParam = kParamBypass;

// Outputs filled by the demo meters in Plugin.cpp (peak dB of the audio outputs)
static const uint32_t kMeterCount = 0;
static const uint32_t kMeterParams[kMeterCount > 0 ? kMeterCount : 1] = { 0 };

END_NAMESPACE_DISTRHO
