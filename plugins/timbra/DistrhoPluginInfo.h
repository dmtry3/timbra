/*
 * Timbra - plugin description macros (DPF)
 * See the DistrhoPluginInfo.h of the examples in dpf/examples for all the available macros.
 */

#ifndef DISTRHO_PLUGIN_INFO_H_INCLUDED
#define DISTRHO_PLUGIN_INFO_H_INCLUDED

#define DISTRHO_PLUGIN_NAME  "Timbra"
#define DISTRHO_PLUGIN_URI   "https://zynthian.org/plugins/timbra"
#define DISTRHO_PLUGIN_BRAND_ID  Zynt
#define DISTRHO_PLUGIN_UNIQUE_ID zTmb

#define DISTRHO_PLUGIN_NUM_INPUTS   2
#define DISTRHO_PLUGIN_NUM_OUTPUTS  2
#define DISTRHO_PLUGIN_IS_SYNTH     0
#define DISTRHO_PLUGIN_WANT_MIDI_INPUT  0
#define DISTRHO_PLUGIN_WANT_MIDI_OUTPUT 0
#define DISTRHO_PLUGIN_IS_RT_SAFE   1
#define DISTRHO_PLUGIN_WANT_LATENCY 1

#define DISTRHO_PLUGIN_LV2_CATEGORY "lv2:SimulatorPlugin"

// Headless DSP only (Zynthian widget provides the UI)
#define DISTRHO_PLUGIN_HAS_UI       0

#endif // DISTRHO_PLUGIN_INFO_H_INCLUDED
