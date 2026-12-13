#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ******************************************************************************
# ZYNTHIAN PROJECT: Zynthian widget for "Timbra"
#
# Plugin: <https://zynthian.org/plugins/timbra>
# Unified Eka Touch-First UX Design:
#   1. Top Harmonic Spectrum Card (16 live DDSP harmonics, detected note + cents,
#      GATE pill and pitch confidence).
#   2. Right vertical indicator strip (NOISE ratio & CONF).
#   3. Middle interactive touch strip (BRIGHTNESS bipolar + DRY/WET, drag & double-tap reset).
#   4. Bottom 6 large two-line touch buttons (MODEL, PITCH, TUNE, SMOOTH, CPU, BYPASS).
#
# Copyright (C) 2026 dmtry3
# License: GPL-3.0-or-later
# ******************************************************************************

import math
import os
import time
import tkinter

from zyngui import zynthian_gui_config
from zyngui import zynthian_widget_base

MULTI_INSTANCE = True

DOUBLE_TAP_SEC = 0.35
NUM_HARMONICS = 16

# 11 Magenta DDSP-VST models (name, semantic accent by instrument family)
# Strings: orange #ff922b | Woodwinds: mint #63e6be | Brass: yellow #ffd43b | Voice/Other: purple #cc5de8
MODELS = (
    ("Bassoon",   "#63e6be"),
    ("Clarinet",  "#63e6be"),
    ("Flute",     "#63e6be"),
    ("Melodica",  "#cc5de8"),
    ("Saxophone", "#63e6be"),
    ("Sitar",     "#ff922b"),
    ("Trombone",  "#ffd43b"),
    ("Trumpet",   "#ffd43b"),
    ("Tuba",      "#ffd43b"),
    ("Violin",    "#ff922b"),
    ("Vowels",    "#cc5de8"),
)

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
CPU_MODES = (
    ("HQ",    "#4dabf7", "#1f242c"),
    ("ECO",   "#51cf66", "#16261d"),
    ("ULTRA", "#63e6be", "#152624"),
)

# Unified Eka dark palette
PANEL_BG  = "#16191e"
BUTTON_BG = "#1f242c"
TRACK_BG  = "#111419"
LINE_DIM  = "#333644"
GRID_COL  = "#262833"
ZERO_COL  = "#3a4352"
LABEL_DIM = "#8b949e"
LABEL_HI  = "#e6edf3"

COL_ORANGE = "#ff922b"
COL_BLUE   = "#4dabf7"
COL_GREEN  = "#51cf66"
COL_YELLOW = "#ffd43b"
COL_PURPLE = "#cc5de8"
COL_MINT   = "#63e6be"
COL_RED    = "#ff6b6b"

BYP_DIM   = "#49505a"
BYP_MID   = "#68707c"
BYP_HI    = "#9aa2ae"
BYP_FILL  = "#23272e"

FONT_6B  = ("TkDefaultFont", 6, "bold")
FONT_7B  = ("TkDefaultFont", 7, "bold")
FONT_8B  = ("TkDefaultFont", 8, "bold")
FONT_9B  = ("TkDefaultFont", 9, "bold")
FONT_11B = ("TkDefaultFont", 11, "bold")
FONT_14B = ("TkDefaultFont", 14, "bold")


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _fmt_midi(midi_val):
    if midi_val < 1.0:
        return "---", ""
    nearest = int(round(midi_val))
    cents = int(round((midi_val - nearest) * 100.0))
    note = NOTE_NAMES[nearest % 12]
    octave = (nearest // 12) - 1
    sign = "+" if cents >= 0 else ""
    return f"{note}{octave}", f"{sign}{cents:d}c"


class zynthian_widget_timbra(zynthian_widget_base.zynthian_widget_base):

    def __init__(self, parent):
        super().__init__(parent)
        self._items = {}
        self._coord_cache = {}
        self._config_cache = {}
        self._drawn_size = None
        self._last_state = None
        self._harm_peaks = [0.0] * NUM_HARMONICS

        # Interactive geometry boxes
        self._strip_boxes = {}   # 'brightness' / 'mix' -> (x0, y0, x1, y1)
        self._btn_boxes = {}     # 'model' / 'pitch' / 'tune' / 'smooth' / 'cpu' / 'bypass' -> (x0, y0, x1, y1)
        self._drag = None        # (target, start_x, start_y, start_val, moved)
        self._last_tap = (None, 0.0)
        self._cpu_mode_local = 0
        self._models_ok = self._check_models_installed()

        self.widget_canvas = tkinter.Canvas(
            self,
            highlightthickness=0,
            relief="flat",
            bg=PANEL_BG,
        )
        self.widget_canvas.grid(sticky="news")
        self.widget_canvas.bind("<ButtonPress-1>", self._on_press)
        self.widget_canvas.bind("<B1-Motion>", self._on_motion)
        self.widget_canvas.bind("<ButtonRelease-1>", self._on_release)

    @staticmethod
    def _check_models_installed():
        search_dirs = [
            "/zynthian/zynthian-my-data/files/timbra",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"),
        ]
        for d in search_dirs:
            if os.path.isfile(os.path.join(d, "extract_features_micro.tflite")):
                return True
        return False

    # ------------------------------------------------------------------
    # Cached canvas item helpers (zero idle cost, no per-tick recreation)

    def _coords(self, item, *coords):
        if self._coord_cache.get(item) != coords:
            self.widget_canvas.coords(item, *coords)
            self._coord_cache[item] = coords

    def _configure(self, item, **options):
        prev = self._config_cache.setdefault(item, {})
        changed = {k: v for k, v in options.items() if prev.get(k) != v}
        if changed:
            self.widget_canvas.itemconfigure(item, **changed)
            prev.update(changed)

    def _item(self, key, kind, *coords, **options):
        item = self._items.get(key)
        if item is None:
            item = getattr(self.widget_canvas, "create_" + kind)(*coords, **options)
            self._items[key] = item
            self._coord_cache[item] = coords
            self._config_cache[item] = dict(options)
        else:
            self._coords(item, *coords)
            self._configure(item, **options)
        return item

    # ------------------------------------------------------------------
    # Processor & monitor access

    def _zval(self, sym, default):
        try:
            return float(self.processor.controllers_dict[sym].value)
        except Exception:
            return default

    def _zset(self, sym, value):
        try:
            z = self.processor.controllers_dict[sym]
            if z.value != value:
                z.set_value(value, True)
            return True
        except Exception:
            return False

    def _is_bypassed(self):
        try:
            return bool(self.processor.is_bypassed())
        except Exception:
            return False

    def _get_cpu_mode(self):
        try:
            z = self.processor.controllers_dict.get("cpu_mode")
            if z is not None:
                return int(_clamp(round(float(z.value)), 0, len(CPU_MODES) - 1))
        except Exception:
            pass
        return int(_clamp(self._cpu_mode_local, 0, len(CPU_MODES) - 1))

    def _set_cpu_mode(self, mode):
        m = int(_clamp(mode, 0, len(CPU_MODES) - 1))
        self._cpu_mode_local = m
        if not self._zset("cpu_mode", float(m)):
            try:
                self.processor.engine.proc_cmd(f"cpu_mode={m:.6f}")
            except Exception:
                pass

    def set_processor(self, processor):
        super().set_processor(processor)
        # Keep cpu_mode widget-only: hide its auto-generated "Params" controller page in Zynthian
        # without using LV2 pprops:notOnGUI (which causes jalv to drop the control port).
        try:
            z = processor.controllers_dict.get("cpu_mode")
            if z is not None:
                z.not_on_gui = True
            eng = getattr(processor, "engine", None)
            screens = getattr(eng, "_ctrl_screens", None)
            if isinstance(screens, list):
                eng._ctrl_screens = [
                    s for s in screens
                    if not (len(s) >= 2 and list(s[1]) == ["cpu_mode"])
                ]
        except Exception:
            pass

    def _mon(self, key, default=0.0):
        try:
            val = (self.monitors or {}).get(key)
            return float(val) if val is not None else default
        except Exception:
            return default

    # ------------------------------------------------------------------
    # Layout & drawing

    def on_size(self, event):
        if not super().on_size(event):
            return
        self._drawn_size = None
        self._last_state = None
        self.refresh_gui()

    def _layout(self):
        w = max(200, int(self.width))
        h = max(140, int(self.height))
        pad = 6
        gap = 6

        btn_h = int(_clamp(h * 0.17, 36, 44))
        strip_h = int(_clamp(h * 0.13, 30, 36))
        meter_w = int(_clamp(w * 0.11, 38, 52))

        btn_y1 = h - pad
        btn_y0 = btn_y1 - btn_h

        strip_y1 = btn_y0 - gap
        strip_y0 = strip_y1 - strip_h

        top_y0 = pad
        top_y1 = max(top_y0 + 60, strip_y0 - gap)

        meter_x1 = w - pad
        meter_x0 = meter_x1 - meter_w

        spec_x0 = pad
        spec_x1 = meter_x0 - gap

        # 1. Background & main cards
        self._item("bg", "rectangle", 0, 0, w, h, fill=PANEL_BG, outline="", width=0)
        self._item("spec_card", "rectangle", spec_x0, top_y0, spec_x1, top_y1,
                   fill=TRACK_BG, outline=LINE_DIM, width=1)
        self._item("meter_card", "rectangle", meter_x0, top_y0, meter_x1, top_y1,
                   fill=TRACK_BG, outline=LINE_DIM, width=1)

        # Spectrum grid lines (3 horizontal guides)
        header_h = 30
        plot_y0 = top_y0 + header_h
        plot_y1 = top_y1 - 14
        for g_idx, frac in enumerate((0.25, 0.5, 0.75)):
            gy = plot_y0 + (plot_y1 - plot_y0) * frac
            self._item(f"grid_{g_idx}", "line", spec_x0 + 4, gy, spec_x1 - 4, gy,
                       fill=GRID_COL, width=1)

        # Header items inside spectrum card
        self._item("hdr_model", "text", spec_x0 + 10, top_y0 + 15,
                   anchor=tkinter.W, text="VIOLIN", fill=COL_ORANGE, font=FONT_11B)
        self._item("hdr_note", "text", (spec_x0 + spec_x1) * 0.52, top_y0 + 15,
                   anchor=tkinter.CENTER, text="---", fill=LABEL_HI, font=FONT_14B)
        self._item("hdr_cents", "text", (spec_x0 + spec_x1) * 0.52 + 34, top_y0 + 16,
                   anchor=tkinter.W, text="", fill=LABEL_DIM, font=FONT_8B)

        # GATE pill on top-right of spectrum card
        pill_w = 46
        pill_x1 = spec_x1 - 8
        pill_x0 = pill_x1 - pill_w
        self._item("gate_pill", "rectangle", pill_x0, top_y0 + 6, pill_x1, top_y0 + 24,
                   fill=BUTTON_BG, outline=LINE_DIM, width=1)
        self._item("gate_txt", "text", (pill_x0 + pill_x1) * 0.5, top_y0 + 15,
                   anchor=tkinter.CENTER, text="GATE", fill=LABEL_DIM, font=FONT_7B)

        # Optional missing-models diagnostic overlay (hidden when models are installed)
        self._item("diag_txt", "text", (spec_x0 + spec_x1) * 0.5, (plot_y0 + plot_y1) * 0.5,
                   anchor=tkinter.CENTER,
                   text="" if self._models_ok else "MODELS NOT FOUND\nRun fetch_models.sh",
                   fill=COL_YELLOW, font=FONT_8B, justify=tkinter.CENTER)

        # 16 harmonic bar placeholders + harmonic index labels
        bar_area_w = (spec_x1 - spec_x0) - 16
        slot_w = bar_area_w / float(NUM_HARMONICS)
        bar_gap = max(2.0, slot_w * 0.22)
        for i in range(NUM_HARMONICS):
            bx0 = spec_x0 + 8 + i * slot_w + bar_gap * 0.5
            bx1 = spec_x0 + 8 + (i + 1) * slot_w - bar_gap * 0.5
            self._item(f"hbg_{i}", "rectangle", bx0, plot_y0, bx1, plot_y1,
                       fill="#161b22", outline="", width=0)
            self._item(f"hbar_{i}", "rectangle", bx0, plot_y1, bx1, plot_y1,
                       fill=COL_ORANGE, outline="", width=0)
            self._item(f"hpeak_{i}", "line", bx0, plot_y1, bx1, plot_y1,
                       fill=LABEL_HI, width=2)
            lbl = str(i + 1) if (i in (0, 3, 7, 11, 15)) else ""
            self._item(f"hlbl_{i}", "text", (bx0 + bx1) * 0.5, top_y1 - 7,
                       anchor=tkinter.CENTER, text=lbl, fill=LABEL_DIM, font=FONT_6B)

        # 2. Right vertical indicators: NOISE & CONF
        m_pad = 6
        m_gap = 6
        m_inner_w = (meter_x1 - meter_x0) - 2 * m_pad - m_gap
        col_w = max(8.0, m_inner_w * 0.5)
        my0 = top_y0 + 18
        my1 = top_y1 - 14
        for idx, (tag, lbl, col) in enumerate((("noise", "NSE", COL_BLUE), ("conf", "CNF", COL_GREEN))):
            cx0 = meter_x0 + m_pad + idx * (col_w + m_gap)
            cx1 = cx0 + col_w
            self._item(f"mlbl_{tag}", "text", (cx0 + cx1) * 0.5, top_y0 + 9,
                       anchor=tkinter.CENTER, text=lbl, fill=LABEL_DIM, font=FONT_6B)
            self._item(f"mbg_{tag}", "rectangle", cx0, my0, cx1, my1,
                       fill="#161b22", outline=LINE_DIM, width=1)
            self._item(f"mbar_{tag}", "rectangle", cx0 + 1, my1, cx1 - 1, my1,
                       fill=col, outline="", width=0)
            self._item(f"mval_{tag}", "text", (cx0 + cx1) * 0.5, top_y1 - 7,
                       anchor=tkinter.CENTER, text="0", fill=LABEL_DIM, font=FONT_6B)

        # 3. Middle interactive touch strip: BRIGHTNESS | DRY/WET
        half_w = (w - 2 * pad - gap) * 0.5
        s_left = (pad, strip_y0, pad + half_w, strip_y1)
        s_right = (pad + half_w + gap, strip_y0, w - pad, strip_y1)
        self._strip_boxes = {"brightness": s_left, "mix": s_right}

        for tag, box, title in (("brightness", s_left, "BRIGHTNESS"), ("mix", s_right, "DRY / WET")):
            x0, y0, x1, y1 = box
            self._item(f"sbg_{tag}", "rectangle", x0, y0, x1, y1,
                       fill=TRACK_BG, outline=LINE_DIM, width=1)
            self._item(f"sbar_{tag}", "rectangle", x0 + 2, y0 + 2, x0 + 2, y1 - 2,
                       fill=COL_ORANGE if tag == "brightness" else COL_BLUE, outline="", width=0)
            if tag == "brightness":
                xm = (x0 + x1) * 0.5
                self._item("s_zero_bright", "line", xm, y0 + 2, xm, y1 - 2,
                           fill=ZERO_COL, width=1)
            self._item(f"slbl_{tag}", "text", x0 + 8, (y0 + y1) * 0.5,
                       anchor=tkinter.W, text=title, fill=LABEL_DIM, font=FONT_7B)
            self._item(f"sval_{tag}", "text", x1 - 8, (y0 + y1) * 0.5,
                       anchor=tkinter.E, text="0%", fill=LABEL_HI, font=FONT_9B)

        # 4. Bottom 6 large two-line touch buttons
        btn_specs = (
            ("model",  "MODEL"),
            ("pitch",  "PITCH"),
            ("tune",   "TUNE"),
            ("smooth", "SMOOTH"),
            ("cpu",    "CPU"),
            ("bypass", "BYPASS"),
        )
        n_btn = len(btn_specs)
        bw = (w - 2 * pad - (n_btn - 1) * gap) / float(n_btn)
        self._btn_boxes = {}
        for idx, (tag, title) in enumerate(btn_specs):
            bx0 = pad + idx * (bw + gap)
            bx1 = bx0 + bw
            self._btn_boxes[tag] = (bx0, btn_y0, bx1, btn_y1)
            self._item(f"bbg_{tag}", "rectangle", bx0, btn_y0, bx1, btn_y1,
                       fill=BUTTON_BG, outline=LINE_DIM, width=1)
            self._item(f"btop_{tag}", "rectangle", bx0 + 1, btn_y0 + 1, bx1 - 1, btn_y0 + 4,
                       fill=COL_ORANGE, outline="", width=0)
            self._item(f"btit_{tag}", "text", (bx0 + bx1) * 0.5, btn_y0 + 13,
                       anchor=tkinter.CENTER, text=title, fill=LABEL_DIM, font=FONT_7B)
            self._item(f"bval_{tag}", "text", (bx0 + bx1) * 0.5, btn_y1 - 12,
                       anchor=tkinter.CENTER, text="", fill=LABEL_HI, font=FONT_9B)

        self._geom = {
            "spec_x0": spec_x0, "spec_x1": spec_x1,
            "plot_y0": plot_y0, "plot_y1": plot_y1,
            "meter_x0": meter_x0, "m_pad": m_pad, "m_gap": m_gap, "col_w": col_w,
            "my0": my0, "my1": my1,
            "slot_w": slot_w, "bar_gap": bar_gap,
        }
        self._drawn_size = (w, h)

    def refresh_gui(self):
        if self.width <= 1 or self.height <= 1:
            return
        if self._drawn_size != (int(self.width), int(self.height)):
            self._layout()

        bypassed = self._is_bypassed()
        model_idx = int(_clamp(round(self._zval("model", 9.0)), 0, len(MODELS) - 1))
        pitch_st = int(round(self._zval("pitch_shift", 0.0)))
        tune_pct = int(round(self._zval("autotune", 0.0)))
        smooth_pct = int(round(self._zval("pitch_smooth", 25.0)))
        bright_pct = int(round(self._zval("brightness", 0.0)))
        mix_pct = int(round(self._zval("mix", 100.0)))
        cpu_mode = self._get_cpu_mode()

        det_midi = self._mon("detected_pitch", 0.0)
        pitch_conf = _clamp(self._mon("pitch_conf", 0.0), 0.0, 1.0)
        gate_open = _clamp(self._mon("gate_open", 0.0), 0.0, 1.0)
        noise_ratio = _clamp(self._mon("noise_ratio", 0.0), 0.0, 1.0)
        harms = tuple(_clamp(self._mon(f"harm_{i}", 0.0), 0.0, 1.0) for i in range(NUM_HARMONICS))

        # Decay peak caps smoothly
        for i in range(NUM_HARMONICS):
            v = 0.0 if bypassed else harms[i]
            self._harm_peaks[i] = max(v, self._harm_peaks[i] * 0.88)

        state = (
            bypassed, model_idx, pitch_st, tune_pct, smooth_pct, bright_pct, mix_pct, cpu_mode,
            round(det_midi, 2), round(pitch_conf, 2), round(gate_open, 2), round(noise_ratio, 2),
            tuple(round(x, 2) for x in harms),
            tuple(round(x, 2) for x in self._harm_peaks),
        )
        if state == self._last_state:
            return
        self._last_state = state

        model_name, family_col = MODELS[model_idx]
        accent = BYP_MID if bypassed else family_col
        hi_col = BYP_HI if bypassed else LABEL_HI
        dim_col = BYP_DIM if bypassed else LABEL_DIM

        # 1. Header & Gate pill
        self._configure(self._items["hdr_model"], text=model_name.upper(), fill=accent)
        note_str, cents_str = _fmt_midi(0.0 if bypassed else det_midi)
        self._configure(self._items["hdr_note"], text=note_str, fill=hi_col)
        self._configure(self._items["hdr_cents"], text=cents_str, fill=dim_col)

        gate_active = (not bypassed) and (gate_open > 0.35)
        self._configure(
            self._items["gate_pill"],
            fill=COL_GREEN if gate_active else BUTTON_BG,
            outline=COL_GREEN if gate_active else LINE_DIM,
        )
        self._configure(
            self._items["gate_txt"],
            fill="#0d1117" if gate_active else dim_col,
        )

        # 2. 16 Harmonic spectrum bars
        g = self._geom
        plot_y0, plot_y1 = g["plot_y0"], g["plot_y1"]
        plot_h = max(1.0, plot_y1 - plot_y0)
        for i in range(NUM_HARMONICS):
            bx0 = g["spec_x0"] + 8 + i * g["slot_w"] + g["bar_gap"] * 0.5
            bx1 = g["spec_x0"] + 8 + (i + 1) * g["slot_w"] - g["bar_gap"] * 0.5
            v = 0.0 if bypassed else harms[i]
            pk = self._harm_peaks[i]
            by = plot_y1 - v * plot_h
            py = plot_y1 - pk * plot_h
            self._coords(self._items[f"hbar_{i}"], bx0, by, bx1, plot_y1)
            self._configure(self._items[f"hbar_{i}"], fill=accent)
            self._coords(self._items[f"hpeak_{i}"], bx0, py, bx1, py)
            self._configure(self._items[f"hpeak_{i}"], fill=hi_col if pk > 0.02 else TRACK_BG)

        # 3. Right vertical meters (NOISE & CONF)
        my0, my1 = g["my0"], g["my1"]
        mh = max(1.0, my1 - my0)
        for idx, (tag, val, col) in enumerate((
            ("noise", 0.0 if bypassed else noise_ratio, BYP_MID if bypassed else COL_BLUE),
            ("conf",  0.0 if bypassed else pitch_conf,  BYP_MID if bypassed else COL_GREEN),
        )):
            cx0 = g["meter_x0"] + g["m_pad"] + idx * (g["col_w"] + g["m_gap"])
            cx1 = cx0 + g["col_w"]
            vy = my1 - val * mh
            self._coords(self._items[f"mbar_{tag}"], cx0 + 1, vy, cx1 - 1, my1)
            self._configure(self._items[f"mbar_{tag}"], fill=col)
            self._configure(self._items[f"mval_{tag}"], text=f"{int(round(val * 100))}", fill=dim_col)

        # 4. Middle touch strips: BRIGHTNESS & DRY/WET
        bx0, by0, bx1, by1 = self._strip_boxes["brightness"]
        xm = (bx0 + bx1) * 0.5
        half_span = (bx1 - bx0 - 4) * 0.5
        bf = _clamp(bright_pct / 100.0, -1.0, 1.0)
        if bf >= 0.0:
            self._coords(self._items["sbar_brightness"], xm, by0 + 2, xm + bf * half_span, by1 - 2)
        else:
            self._coords(self._items["sbar_brightness"], xm + bf * half_span, by0 + 2, xm, by1 - 2)
        b_col = BYP_FILL if bypassed else ("#362516" if bf >= 0.0 else "#1b2e42")
        self._configure(self._items["sbar_brightness"], fill=b_col)
        bsign = "+" if bright_pct > 0 else ""
        self._configure(self._items["sval_brightness"], text=f"{bsign}{bright_pct}%", fill=hi_col)

        mx0, my_0, mx1, my_1 = self._strip_boxes["mix"]
        mf = _clamp(mix_pct / 100.0, 0.0, 1.0)
        self._coords(self._items["sbar_mix"], mx0 + 2, my_0 + 2, mx0 + 2 + mf * (mx1 - mx0 - 4), my_1 - 2)
        self._configure(self._items["sbar_mix"], fill=BYP_FILL if bypassed else "#1b2e42")
        self._configure(self._items["sval_mix"], text=f"{mix_pct}%", fill=hi_col)

        # 5. Bottom 6 touch buttons
        psign = "+" if pitch_st > 0 else ""
        cpu_lbl, cpu_col, cpu_bg = CPU_MODES[cpu_mode]
        btn_updates = (
            ("model",  model_name[:7].upper(), accent, BUTTON_BG, hi_col),
            ("pitch",  f"{psign}{pitch_st} st", BYP_MID if bypassed else (COL_YELLOW if pitch_st != 0 else LINE_DIM), BUTTON_BG, hi_col),
            ("tune",   f"{tune_pct}%", BYP_MID if bypassed else (COL_MINT if tune_pct > 0 else LINE_DIM), BUTTON_BG, hi_col),
            ("smooth", f"{smooth_pct}%", BYP_MID if bypassed else COL_BLUE, BUTTON_BG, hi_col),
            ("cpu",    cpu_lbl, BYP_MID if bypassed else cpu_col, BUTTON_BG if bypassed else cpu_bg, hi_col if (bypassed or cpu_mode == 0) else cpu_col),
            ("bypass", "BYP" if bypassed else "ON", COL_RED if bypassed else COL_GREEN, "#2d1a1c" if bypassed else BUTTON_BG, COL_RED if bypassed else hi_col),
        )
        for tag, val_txt, top_col, bg_col, val_col in btn_updates:
            outline_col = top_col if ((tag == "bypass" and bypassed) or (tag == "cpu" and not bypassed and cpu_mode > 0)) else LINE_DIM
            self._configure(self._items[f"bbg_{tag}"], fill=bg_col, outline=outline_col)
            self._configure(self._items[f"btop_{tag}"], fill=top_col)
            self._configure(self._items[f"btit_{tag}"], fill=dim_col)
            self._configure(self._items[f"bval_{tag}"], text=val_txt, fill=val_col)

    # ------------------------------------------------------------------
    # Touch interaction (tap, drag, double-tap reset)

    @staticmethod
    def _hit(boxes, x, y):
        for tag, (x0, y0, x1, y1) in boxes.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return tag
        return None

    def _on_press(self, event):
        x, y = event.x, event.y
        now = time.monotonic()

        strip = self._hit(self._strip_boxes, x, y)
        if strip:
            if self._last_tap[0] == f"s:{strip}" and (now - self._last_tap[1]) <= DOUBLE_TAP_SEC:
                self._zset("brightness" if strip == "brightness" else "mix", 0.0 if strip == "brightness" else 100.0)
                self._last_tap = (None, 0.0)
                self._drag = None
                self.refresh_gui()
                return
            self._last_tap = (f"s:{strip}", now)
            self._drag = ("strip", strip, x, y, self._zval(strip, 0.0), False)
            self._apply_strip(strip, x)
            return

        btn = self._hit(self._btn_boxes, x, y)
        if btn:
            if btn in ("pitch", "tune", "smooth"):
                if self._last_tap[0] == f"b:{btn}" and (now - self._last_tap[1]) <= DOUBLE_TAP_SEC:
                    defaults = {"pitch": 0.0, "tune": 0.0, "smooth": 25.0}
                    syms = {"pitch": "pitch_shift", "tune": "autotune", "smooth": "pitch_smooth"}
                    self._zset(syms[btn], defaults[btn])
                    self._last_tap = (None, 0.0)
                    self._drag = None
                    self.refresh_gui()
                    return
                self._last_tap = (f"b:{btn}", now)
                syms = {"pitch": "pitch_shift", "tune": "autotune", "smooth": "pitch_smooth"}
                self._drag = ("btn", btn, x, y, self._zval(syms[btn], 0.0), False)
            else:
                self._drag = ("btn", btn, x, y, self._zval("model", 9.0) if btn == "model" else 0.0, False)

    def _apply_strip(self, tag, x):
        x0, _, x1, _ = self._strip_boxes[tag]
        frac = _clamp((x - x0) / max(1.0, x1 - x0), 0.0, 1.0)
        if tag == "brightness":
            self._zset("brightness", round((frac * 2.0 - 1.0) * 100.0))
        else:
            self._zset("mix", round(frac * 100.0))
        self.refresh_gui()

    def _on_motion(self, event):
        if not self._drag:
            return
        kind, tag, sx, sy, sval, moved = self._drag
        if kind == "strip":
            self._drag = (kind, tag, sx, sy, sval, True)
            self._apply_strip(tag, event.x)
        elif kind == "btn" and tag in ("model", "pitch", "tune", "smooth"):
            dy = sy - event.y
            dx = event.x - sx
            delta = dy if abs(dy) >= abs(dx) else dx
            if abs(delta) >= 6:
                self._drag = (kind, tag, sx, sy, sval, True)
                if tag == "model":
                    nv = _clamp(round(sval + delta / 18.0), 0.0, float(len(MODELS) - 1))
                    self._zset("model", nv)
                elif tag == "pitch":
                    nv = _clamp(round(sval + dy / 8.0), -24.0, 24.0)
                    self._zset("pitch_shift", nv)
                elif tag == "tune":
                    nv = _clamp(round(sval + dy * 0.8), 0.0, 100.0)
                    self._zset("autotune", nv)
                elif tag == "smooth":
                    nv = _clamp(round(sval + dy * 0.8), 0.0, 100.0)
                    self._zset("pitch_smooth", nv)
                self.refresh_gui()

    def _on_release(self, event):
        if not self._drag:
            return
        kind, tag, sx, sy, sval, moved = self._drag
        self._drag = None
        if kind != "btn" or moved:
            return

        if tag == "model":
            cur = int(round(self._zval("model", 9.0)))
            self._zset("model", float((cur + 1) % len(MODELS)))
        elif tag == "tune":
            cur = self._zval("autotune", 0.0)
            nxt = 50.0 if cur < 25.0 else (100.0 if cur < 75.0 else 0.0)
            self._zset("autotune", nxt)
        elif tag == "cpu":
            cur = self._get_cpu_mode()
            self._set_cpu_mode((cur + 1) % len(CPU_MODES))
        elif tag == "bypass":
            try:
                self.processor.toggle_bypass()
            except Exception:
                pass
        self.refresh_gui()
