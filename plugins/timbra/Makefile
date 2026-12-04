#!/usr/bin/make -f
# Timbra - plugin Makefile (DPF)

NAME = timbra

FILES_DSP = Plugin.cpp

include ../../dpf/Makefile.plugins.mk

BUILD_CXX_FLAGS += -std=c++17
LINK_FLAGS += -ldl -lpthread

# Headless LV2 DSP (UI is the Zynthian widget)
TARGETS = lv2_dsp

all: $(TARGETS)
