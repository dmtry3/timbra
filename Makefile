#!/usr/bin/make -f
# Timbra - DPF based LV2 plugin with native X11 GUI (Cairo) and zynthian widget

include dpf/Makefile.base.mk

PLUGIN = timbra
PREFIX ?= /usr/local
LV2_DIR ?= $(PREFIX)/lib/lv2

all: plugins gen zyngui

plugins:
	$(MAKE) all -C plugins/$(PLUGIN)

ifneq ($(CROSS_COMPILING),true)
gen: plugins dpf/utils/lv2_ttl_generator
	@$(CURDIR)/dpf/utils/generate-ttl.sh

dpf/utils/lv2_ttl_generator:
	$(MAKE) -C dpf/utils/lv2-ttl-generator
else
gen:
endif

# Add the zynthian widget (zyngui:widget), help page and port extras to the generated bundle
zyngui: gen
	python3 tools/zyngui_bundle.py bin/$(PLUGIN).lv2

install: all
	install -d $(DESTDIR)$(LV2_DIR)
	cp -r bin/$(PLUGIN).lv2 $(DESTDIR)$(LV2_DIR)/

bench: bin/dsp_bench
	./bin/dsp_bench --suite

bin/dsp_bench: tools/dsp_bench.cpp plugins/timbra/dsp/*.hpp
	@mkdir -p bin
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Iplugins/timbra/dsp tools/dsp_bench.cpp -o bin/dsp_bench -ldl -lpthread

clean:
	$(MAKE) clean -C dpf/dgl
	$(MAKE) clean -C dpf/utils/lv2-ttl-generator
	$(MAKE) clean -C plugins/$(PLUGIN)
	rm -rf bin build

.PHONY: all dgl plugins gen zyngui install bench clean
