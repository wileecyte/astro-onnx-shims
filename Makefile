# amd-gpu-astro-tools
#
# Everything is a separate target so you can run only the steps you need.
#   make help        list the targets
#
# Common variables (override on the command line, e.g. make ORT_SRC=$HOME/src ...):
ORT_SRC    ?= $(HOME)/src
LIBDIR     ?= $(HOME)/.local/lib/amd-gpu-astro
ROCM       ?= /usr/lib64/rocm/rocm-7.2
RCASTRO_DIR ?= /opt/rc-astro
JOBS       ?= $(shell nproc)

ORT126 := $(ORT_SRC)/onnxruntime-1.26.0
ORT123 := $(ORT_SRC)/onnxruntime-1.23.2
REL126 := $(ORT126)/build/Linux/Release
# the core library is named libonnxruntime.so.1.26.0 in some builds and plain libonnxruntime.so in others
CORE126 := $(firstword $(wildcard $(REL126)/libonnxruntime.so.1.26.0 $(REL126)/libonnxruntime.so))
REL123 := $(ORT123)/build/Linux/Release
ORT_INC ?= $(ORT126)/include/onnxruntime/core/session
# sudo is added only when RCASTRO_DIR is not writable by you
SUDO ?= $(shell test -w $(RCASTRO_DIR) || echo sudo)

BUILD_FLAGS = --config Release --build_shared_lib --parallel $(JOBS) \
  --use_migraphx --migraphx_home $(ROCM) --skip_tests --skip_submodule_sync \
  --compile_no_warning_as_error \
  --cmake_extra_defines migraphx_DIR=$(ROCM)/lib/cmake/migraphx CMAKE_PREFIX_PATH=$(ROCM)

help:
	@echo "Small pieces"
	@echo "  make all                  build the shim and the libcuda stub (needs ORT 1.26.0 headers)"
	@echo "  make install              install wrappers, shim and stub (~/.local/bin, $(LIBDIR))"
	@echo "ONNX Runtime 1.26.0 (StarNet2, DeepSNR)"
	@echo "  make src-1.26.0           clone rel-1.26.0 and apply the MIGraphX patch"
	@echo "  make build-1.26.0         build it (long)"
	@echo "  make install-ort-1.26.0   copy the three libraries into $(LIBDIR)/ort-1.26.0"
	@echo "ONNX Runtime 1.23.2 (RC-Astro)"
	@echo "  make src-1.23.2           clone rel-1.23.2 and apply the MIGraphX + semver patch"
	@echo "  make build-1.23.2         build it (long)"
	@echo "  make rcastro-provider     copy the provider and patchelf it (build/rcastro)"
	@echo "  make install-rcastro      install the patched provider into $(RCASTRO_DIR)"
	@echo "Everything: make full  (needs both ORT builds done; copies libraries, patches and installs the RC-Astro provider, installs wrappers)"

all: build/shim.so build/fakecuda-only/libcuda.so.1

build/shim.so: src/shim.c
	mkdir -p build
	gcc -shared -fPIC -I$(ORT_INC) $< -o $@ -ldl

build/fakecuda-only/libcuda.so.1: src/fakecuda.c
	mkdir -p build/fakecuda-only
	gcc -shared -fPIC -Wl,-soname,libcuda.so.1 $< -o $@

install: all
	install -d $(HOME)/.local/bin $(LIBDIR)/fakecuda $(LIBDIR)/ort-1.26.0
	install -m 755 bin/* $(HOME)/.local/bin/
	install -m 755 build/shim.so $(LIBDIR)/shim.so
	install -m 755 build/fakecuda-only/libcuda.so.1 $(LIBDIR)/fakecuda/

# ---- ONNX Runtime 1.26.0 ---------------------------------------------------
# The patch step is skipped when the patch is already applied.
src-1.26.0:
	test -d $(ORT126) || git clone --depth 1 --branch rel-1.26.0 https://github.com/ROCm/onnxruntime $(ORT126)
	cd $(ORT126) && { git apply --check -R $(CURDIR)/patches/ort-1.26.0-migraphx-fixes.patch 2>/dev/null \
	  && echo "1.26.0 patch already applied" \
	  || git apply $(CURDIR)/patches/ort-1.26.0-migraphx-fixes.patch; }

build-1.26.0: src-1.26.0
	cd $(ORT126) && ./build.sh $(BUILD_FLAGS)
	test -f $(REL126)/libonnxruntime_providers_migraphx.so

install-ort-1.26.0:
	test -n "$(CORE126)" || { echo "build first: make build-1.26.0"; exit 1; }
	install -d $(LIBDIR)/ort-1.26.0
	install -m 755 $(CORE126) $(LIBDIR)/ort-1.26.0/libonnxruntime.so.1
	install -m 755 $(REL126)/libonnxruntime_providers_shared.so $(LIBDIR)/ort-1.26.0/
	install -m 755 $(REL126)/libonnxruntime_providers_migraphx.so $(LIBDIR)/ort-1.26.0/

# ---- ONNX Runtime 1.23.2 (RC-Astro) ----------------------------------------
src-1.23.2:
	test -d $(ORT123) || git clone --depth 1 --branch rel-1.23.2 https://github.com/ROCm/onnxruntime $(ORT123)
	cd $(ORT123) && { git apply --check -R $(CURDIR)/patches/ort-1.23.2-migraphx-fixes.patch 2>/dev/null \
	  && echo "1.23.2 patch already applied" \
	  || git apply $(CURDIR)/patches/ort-1.23.2-migraphx-fixes.patch; }

build-1.23.2: src-1.23.2
	cd $(ORT123) && ./build.sh $(BUILD_FLAGS)
	test -f $(REL123)/libonnxruntime_providers_migraphx.so

# RC-Astro keeps its own libonnxruntime; only the MIGraphX provider is needed from this build.
# The provider is copied first, so the build tree stays untouched.
rcastro-provider:
	test -f $(REL123)/libonnxruntime_providers_migraphx.so || { echo "build first: make build-1.23.2"; exit 1; }
	command -v patchelf >/dev/null || { echo "install patchelf"; exit 1; }
	mkdir -p build/rcastro
	cp $(REL123)/libonnxruntime_providers_migraphx.so build/rcastro/
	patchelf --add-needed librca_onnxruntime_providers_shared.so build/rcastro/libonnxruntime_providers_migraphx.so
	patchelf --force-rpath --set-rpath '$$ORIGIN' build/rcastro/libonnxruntime_providers_migraphx.so
	readelf -d build/rcastro/libonnxruntime_providers_migraphx.so | grep -E 'NEEDED|RPATH|RUNPATH'

install-rcastro: rcastro-provider
	test -f $(RCASTRO_DIR)/librca_onnxruntime_providers_shared.so || { echo "RC-Astro not found in $(RCASTRO_DIR)"; exit 1; }
	$(SUDO) install -m 755 build/rcastro/libonnxruntime_providers_migraphx.so $(RCASTRO_DIR)/

# Everything. Requires both ORT builds to exist already; each step checks for its .so files and stops with a message if missing.
full: install-ort-1.26.0 install-rcastro install

clean:
	rm -rf build

.PHONY: help all install src-1.26.0 build-1.26.0 install-ort-1.26.0 src-1.23.2 build-1.23.2 \
        rcastro-provider install-rcastro full clean
