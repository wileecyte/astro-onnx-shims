# Build the shim and the libcuda stub.
#   make ORT_SRC=$HOME/src
# ORT_INC must hold the onnxruntime_c_api.h of the SAME ORT version the app bundles.
ORT_SRC ?= $(HOME)/src
ORT_INC ?= $(ORT_SRC)/onnxruntime-1.26.0/include/onnxruntime/core/session
LIBDIR  ?= $(HOME)/.local/lib/amd-gpu-astro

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

clean:
	rm -rf build

.PHONY: all install clean
