# Timbra: specification

Living document: each decision made in the chat is written here before it's implemented.
Status of each section: TODO / AGREED / DONE (implemented and tested on a zynthian).

## Identity — AGREED
- Name: Timbra · symbol: `timbra` · URI: `https://zynthian.org/plugins/timbra`
- Maker: dmtry3 · license: GPL-3.0-or-later · LV2 category: `lv2:SimulatorPlugin`
- Purpose: Real-time audio-to-audio neural timbre transfer using Magenta DDSP `.tflite` models.

## I/O — AGREED
- Audio effect (`is_synth: false`), no MIDI in/out.
- Stereo in / Stereo out (2 → 2): internally summed to mono `(L + R) * 0.5` for pitch/loudness analysis and DDSP synthesis; stereo dry signal preserved for Dry/Wet mix and native bypass.

## Controls (LV2 input ports) — AGREED
Pages = port groups, 4 controls per page in zynthian. Symbols are stable API.

| Page | Symbol | Name | Range | Default | Unit | Type | Designation / notes |
|---|---|---|---|---|---|---|---|
| Main | `model` | Model | Bassoon / Clarinet / Flute / Melodica / Saxophone / Sitar / Trombone / Trumpet / Tuba / Violin / Vowels | Violin (9) | — | enum | 11 Magenta DDSP-VST `.tflite` models |
| Main | `pitch_shift` | Pitch Shift | -24..24 | 0 | st | integer | Pitch shift in semitones |
| Main | `mix` | Dry/Wet | 0..100 | 100 | % | float | Dry/wet balance |
| Main | `bypass` | Bypass | 0..1 | 0 | — | boolean | `designation: bypass` (LV2 port `lv2_enabled`, 10 ms click-free crossfade) |
| Tone | `harmonics` | Harmonics | -24..12 | 0 | dB | float | Harmonic synthesizer gain |
| Tone | `noise` | Noise | -24..12 | 0 | dB | float | Filtered noise synthesizer gain |
| Tone | `brightness` | Brightness | -100..100 | 0 | % | float | Spectral tilt across harmonics |
| Tone | `output_gain` | Output | -24..24 | 0 | dB | float | Output level |
| Tracking | `input_gain` | Input Gain | -24..24 | 0 | dB | float | Pre-analysis gain (controls model expression) |
| Tracking | `gate` | Gate | -80..-10 | -50 | dB | float | Silence threshold below which synthesis fades out |
| Tracking | `pitch_smooth` | Pitch Smooth | 0..100 | 25 | % | float | F0 smoothing / portamento |
| Tracking | `autotune` | Auto-Tune | 0..100 | 0 | % | float | Pull detected pitch toward nearest semitone |
| Envelope | `attack` | Attack | 1..2000 | 50 | ms | logarithmic | `designation: attack` (gate-triggered bow/breath attack) |
| Envelope | `decay` | Decay | 10..2000 | 250 | ms | logarithmic | `designation: decay` |
| Envelope | `sustain` | Sustain | 0..100 | 85 | % | float | `designation: sustain` |
| Envelope | `release` | Release | 10..3000 | 220 | ms | logarithmic | `designation: release` (holds last clean F0 during tail) |

## Outputs (LV2 output ports → widget monitors, ~30 Hz) — AGREED

| Symbol | Name | Range | Unit | Meaning / how it's computed |
|---|---|---|---|---|
| `detected_pitch` | Detected Pitch | `0..127` | — | Detected MIDI note (float, `0` = unvoiced / no pitch) |
| `pitch_conf` | Pitch Confidence | `0..1` | — | Pitch tracker confidence (peak-held / smoothed for ~30 Hz UI) |
| `gate_open` | Gate Active | `0..1` | — | Synthesis gate envelope (`0` = muted below threshold, `1` = active) |
| `noise_ratio` | Noise Ratio | `0..1` | — | Instantaneous ratio of filtered noise energy to total synthesized energy |
| `harm_0`..`harm_15` | Harmonics 1..16 | `0..1` | — | Normalized amplitudes of the first 16 harmonics from the DDSP decoder |

## DSP — AGREED
100% compatible with official Magenta `ddsp-vst` `.tflite` models (`DDSP-VST-Models.zip` + `extract_features_micro.tflite`).

1. **Input & downsampling (host SR → 16 kHz)**:
   - Sum stereo input to mono `(L + R) * 0.5`, apply `input_gain` (dB → linear, smoothed).
   - Resample from host sample rate (typically 48 kHz, 3:1) to 16 kHz (native DDSP rate) and accumulate 20 ms analysis frames (320 samples @ 16 kHz, 50 Hz frame rate).
2. **Feature extraction (`extract_features_micro.tflite`)**:
   - Official Magenta feature extractor giving exact F0 (pitch), pitch confidence, and loudness calibration expected by `ddsp-vst` models.
3. **Control processing (per 20 ms frame)**:
   - `gate`: smooth envelope attenuating synthesis below threshold (dB); updates `gate_open`.
   - `pitch_smooth`: one-pole portamento/smoothing on detected F0 (in semitone/log-Hz space).
   - `autotune`: blend F0 toward nearest semitone (`round(midi)`).
   - `pitch_shift`: transpose F0 by `-24..+24` semitones.
4. **DDSP decoder (TFLite)**:
   - Selected instrument `.tflite` model takes `(f0_scaled, loudness_scaled)` and outputs frame-level harmonic amplitude, 60-harmonic distribution, and 65-band noise magnitudes.
5. **RT-safety (zero Xruns)**:
   - All TFLite inference (`extract_features_micro` + DDSP decoder) and model switching (`model` param) run on a dedicated background worker thread communicating with `run()` via lock-free SPSC ring buffers.
   - `run()` has zero heap allocations, zero mutexes, zero file I/O.
6. **C++ synthesis (at 16 kHz → host SR)**:
   - **Harmonic Synth**: 60-partial additive bank with continuous phase accumulation, frame-to-frame amplitude/frequency interpolation, `brightness` spectral tilt across partials, and `harmonics` gain. Harmonics above Nyquist (8 kHz) are smoothly muted to avoid aliasing.
   - **Noise Synth**: white noise shaped by 65-band minimum-phase / overlap-add FIR filter + `noise` gain.
   - **Output stage**: upsample 16 kHz → host SR (48 kHz), apply `output_gain`, `mix` (preserving stereo dry signal), and native `bypass` (10 ms click-free crossfade).
7. **Latency & CPU budget**:
   - Reported latency via `setLatency()`: ~20–40 ms (1–2 frames of 20 ms @ 16 kHz + resampler delay).
   - Target hardware: Raspberry Pi 5 (aarch64), single-frame TFLite inference well within 20 ms frame budget.

## State & presets — AGREED
- No custom LV2 state properties required (all parameters are standard LV2 control ports).
- `.tflite` model binaries (`DDSP-VST-Models.zip` ~76 MB + `extract_features_micro.tflite` ~671 KB) are **not** committed to git; fetched via `tools/fetch_models.sh` (and during package installation).
- Model search order at runtime:
  1. `/zynthian/zynthian-my-data/files/timbra/` (user overrides / custom models)
  2. `<bundle_dir>/models/` (inside `timbra.lv2/models/`)
- Missing model files fail gracefully (worker stays idle, synthesis outputs silence, dry signal & bypass remain functional, zero RT-thread disruption).

## Zynthian widget — AGREED
Full-height, unified **Eka Touch-First** style (dark palette `#16191e` / `#1f242c` / `#111419`, semantic accents `#ff922b` / `#4dabf7` / `#51cf66` / `#ffd43b` / `#63e6be` / `#cc5de8`, greyscale `BYP_*` when bypassed; zero idle cost, item caching via coords/config caches, no own threads):
1. **Top harmonic spectrum card**: 16 vertical bars (`harm_0`..`harm_15`) colored by instrument family (strings orange, woodwinds mint, brass yellow, voice/other purple) over `#262833` grid; header overlay with large detected note (`A4 +12¢` / `---`), `GATE` pill (`#51cf66`), and `CONF` bar.
2. **Right vertical indicator strip**: compact `NOISE` (`noise_ratio`) and `CONF` (`pitch_conf`) bars.
3. **Middle interactive touch strip (32–36 px, drag + double-tap reset)**: left `BRIGHTNESS` (`-100..+100%` bipolar), right `DRY/WET` (`0..100%`).
4. **Bottom row (6 two-line touch buttons, 36–44 px, 6 px gap)**: `MODEL` (tap cycles instrument), `PITCH` (vertical drag semitones, double-tap = 0), `TUNE` (tap cycles 0/50/100% or drag), `SMOOTH` (drag, double-tap = 25%), `CPU` (tap cycles hidden `cpu_mode`: `HQ` 100 Hz neural / `ECO` 50 Hz neural + 32 harmonics / `ULTRA` fast DSP MPM pitch + 50 Hz DDSP decoder + 24 harmonics), `BYPASS` (toggles native `lv2_enabled` bypass).

## Native GUI (X11, Cairo) — AGREED
Not needed (`DISTRHO_PLUGIN_HAS_UI 0`). Zynthian widget only.

## Help page — DONE
Plain HTML fragment (`zyngui/zynthian_widget_timbra.html`): overview of Timbra (Magenta DDSP neural timbre transfer), 4 control pages (`Main`, `Tone`, `Tracking`, `Envelope`), and practical tips for setting `Input Gain`, `Gate`, and touch widget gestures.

## Roadmap (v0.2 — Sound Quality & Character) — AGREED
Focus: pure audio effect (no MIDI, no dual-model morphing, no Freeze), maximizing acoustic realism, clarity, and musical expressiveness of each single DDSP model.

### Phase 0: Offline DSP Testbench (`tools/dsp_bench`) — DONE
- Deterministic CLI tool (`WAV → DdspEngine → WAV` + metrics report) supporting both real TFLite inference (when `libtensorflowlite_c.so` / `libtensorflow-lite.so` is present) and synthetic/DSP-only fallback mode for fast local verification.
- Built-in test signals (sine, sweep, plucked decay, staccato, vibrato, noise floor) + arbitrary WAV input.
- Metrics: per-stage CPU time, F0 stability & octave-error count, max sample delta (click detector), NaN/Inf/clipping checks, RMS/peak normalization across all 11 models.

### Phase 1: Core Sound Quality (no new ports) — DONE
1. **48 kHz (host-SR) Harmonic Synthesis**: render Chebyshev 60-harmonic bank directly at host sample rate (soft Nyquist taper 14–18 kHz) instead of 16 kHz + 6.8 kHz LPF; keep 16 kHz → host SR upsampling only for `NoiseSynth` (+ subtle HF bow/breath air shelf).
2. **Dry Delay Alignment**: compensate `getLatencyFrames()` (~22.6 ms) on the stereo dry path so parallel `Dry/Wet` mixes have zero attack doubling or comb filtering.
3. **Articulation & Level Calibration**:
   - Smart ADSR retrigger on new pluck/onset (`dLoudDb`) or note change while gate is open.
   - Per-model output level calibration (from bench RMS measurements) for consistent loudness across all 11 models.
   - Click-free model switching (short crossfade + RAM cache of recently loaded decoders).

### Phase 2: `Character` Page (4 new controls, 5th port group) — DONE
Preserves all 16 existing control port symbols for 100% preset/snapshot compatibility:
- `formant` (`Formant`, `-100..+100%`, def `0`): spectral envelope shift across the 60 harmonics independent of F0 (e.g. Violin → Viola/Cello, Vowels formant shaping).
- `ensemble` (`Ensemble`, `0..100%`, def `0`): true stereo multi-voice unison in `HarmonicSynth` (subtle detune, slow phase drift, L/R harmonic spread).
- `space` (`Space`, `0..100%`, def `0`): compact stereo acoustic body/room resonator (4-channel FDN + damping).
- `warmth` (`Warmth`, `0..100%`, def `0`): gentle analog-style harmonic saturation & acoustic body warmth.

### Phase 3: Zynthian Widget & Presets — DONE
- Input level meter with Gate threshold marker on the spectrum card.
- Missing-model / missing-TFLite diagnostic status banner.
- Swipe/drag gesture on `MODEL` button for fast instrument selection.
- Expanded factory presets showcasing 48 kHz clarity, `Formant`, `Ensemble`, `Space`, and `Warmth`.

## Open questions
- None currently.
