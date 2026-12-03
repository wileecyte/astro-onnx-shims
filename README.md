# AMD GPU acceleration for StarNet2, DeepSNR and RC-Astro (ONNX Runtime MIGraphX)

## Summary

StarNet2, DeepSNR and the RC-Astro CLI (nxt, bxt, sxt) all ship with CUDA-only ONNX Runtime builds and fall back to the CPU on an AMD card. They can be made to run on the GPU through ONNX Runtime's MIGraphX execution provider. On an RDNA4 card (gfx1201) with Fedora 45 and ROCm 7.2, this cut a full-frame M81 run from over a minute to between 10 and 35 seconds.

The three tools need three different approaches:

- **StarNet2 and DeepSNR** ask ONNX Runtime for the CUDA provider. A small `LD_PRELOAD` shim answers that request by attaching MIGraphX instead, and a self-built ONNX Runtime 1.26.0 with a MIGraphX provider replaces the bundled libraries. DeepSNR also needs two fixes to the provider's source.
- **RC-Astro** has an experimental MIGraphX hook of its own, switched on by an environment variable. It needs a self-built provider from exactly ONNX Runtime 1.23.2, the same two source fixes, a stub `libcuda.so.1`, and one MIGraphX pass disabled for BlurXTerminator.

Measured on one full M81 frame (`hyperfine`, 3 runs each):

| Tool | CPU (s) | GPU (s) | Speedup |
| --- | --- | --- | --- |
| StarNet2 | 79.4 | 34.0 | 2.3× |
| DeepSNR, model 1 | 99.3 | 18.0 | 5.5× |
| DeepSNR, model 2 | 102.2 | 17.5 | 5.8× |
| RC-Astro nxt (NoiseXTerminator) | 108.1 | 13.4 | 8.1× |
| RC-Astro sxt (StarXTerminator) | 89.8 | 12.7 | 7.1× |
| RC-Astro bxt (BlurXTerminator) | 151.0 | 10.3 | 14.7× |

All three RC-Astro tools run on the GPU. In every comparison made, GPU output matched CPU output to float noise (largest difference 4e-5 on images scaled 0 to 1).

## Repository contents

| Path | What it is |
| --- | --- |
| `src/shim.c` | `LD_PRELOAD` shim that redirects the CUDA provider request to MIGraphX (Part 2) |
| `src/fakecuda.c` | Four-function stub `libcuda.so.1` that lets RC-Astro's device probe reach its MIGraphX hook (Part 5) |
| `bin/starnet2-gpu`, `bin/deepsnr-gpu`, `bin/rc-astro-gpu` | Wrapper scripts to put on your `PATH` (Parts 4 and 5) |
| `patches/` | The two MIGraphX provider fixes as patch files (Part 3) |
| `Makefile` | Builds the shim and the stub, copies the built ORT libraries into place, patches and installs the RC-Astro provider, installs the wrappers (`make help` lists the targets) |

Quick start, after building the ONNX Runtime provider libraries described in Parts 1 and 5:

```bash
export ORT_SRC=...                 # the folder holding your ORT source trees (see Prerequisites)
make ORT_SRC=$ORT_SRC full
```

`make full` needs both ONNX Runtime builds to exist already. It checks for the `.so` files and stops with a message if one is missing. It then builds the shim and the stub, copies the 1.26.0 libraries into `~/.local/lib/amd-gpu-astro/ort-1.26.0`, runs `patchelf` on a copy of the 1.23.2 provider and installs it into `/opt/rc-astro` (using `sudo` only if that folder is not writable), and installs the wrappers. The steps are also available one at a time: `make install`, `make install-ort-1.26.0`, `make install-rcastro`. `make src-1.26.0 build-1.26.0 src-1.23.2 build-1.23.2` clone, patch and build the two trees with the commands from Parts 1 and 5, if you would rather not do that by hand. Override `RCASTRO_DIR`, `LIBDIR` or `ROCM` on the command line if your layout differs.

The manual steps below show what each target does.

The wrappers read `ORT_MIGX_DIR`, `SHIM` and `FAKECUDA_DIR` from the environment and default to the folder layout used in this document (`~/.local/lib/amd-gpu-astro/ort-1.26.0`, `~/.local/lib/amd-gpu-astro/shim.so`, `~/.local/lib/amd-gpu-astro/fakecuda`).

## How these tools pick a provider

All three tools run their neural networks through ONNX Runtime (ORT) and ship their own copy of it. Those builds can use an NVIDIA GPU through CUDA and nothing else. On a machine without an NVIDIA driver, the CUDA attempt fails and the tool uses the CPU. StarNet2 logs it like this:

```text
Info [provider_selection]: Automatic selection: ONNX Runtime CUDA initialization/warmup failed; trying the next provider.
Provider detail: CUDA execution provider is not enabled in this build.
Info [inference_backend]: Backend: ONNX Runtime (CPU execution provider)
```

Running `strings` on the StarNet2 binary shows the candidate list is CUDA, then DirectML (Windows only), then CPU. MIGraphX is never requested, so swapping in a MIGraphX-enabled ORT alone changes nothing. Something has to make the app ask for it.

Three facts shape everything that follows:

1. **The app talks to ORT through a function table.** The `Ort::CUDAProviderOptions` and `AppendExecutionProvider_CUDA_V2` names in the binary are C++ header wrappers that call through the `OrtApi` struct returned by `OrtGetApiBase()`. Intercepting that one exported function lets a preloaded library hand the app a modified copy of the table. That is the shim in Part 2.
2. **Provider libraries must match the core library version exactly.** The provider interface is internal to ORT. StarNet2 and DeepSNR bundle 1.26.0, so they need a 1.26.0 provider. RC-Astro bundles 1.23.2 and needs a 1.23.2 provider.
3. **Library search order matters.** StarNet2 and DeepSNR use `RUNPATH`, so `LD_LIBRARY_PATH` takes precedence and can point them at replacement libraries. RC-Astro uses `RPATH` set to `$ORIGIN`, which wins over `LD_LIBRARY_PATH`, so its provider has to be placed in its own directory.

RC-Astro is the exception to the shim approach. Its [GPU acceleration page](https://www.rc-astro.com/gpu-acceleration-for-ml-powered-tools/) documents an unsupported, experimental MIGraphX hook, so no shim is needed there. That page was found only after fake CUDA libraries had been built to coax the tool along, which turned out to be unnecessary apart from one stub.

## Prerequisites

Tested on Fedora 45 with the distribution's own ROCm 7.2 (MIGraphX 2.15) and GCC 16.2.1, on a gfx1201 (RDNA4) GPU. Fedora installs ROCm under `/usr/lib64/rocm/rocm-7.2`. The ONNX Runtime build needs the versioned development packages, not just the runtime ones:

```bash
sudo dnf install migraphx7.2-devel miopen7.2-devel rocblas7.2-devel \
                 rocm-hip-devel half-devel patchelf cmake gcc-c++ python3
```

If CMake reports that it cannot find a package configuration file for MIGraphX or MIOpen, a development package is missing. `rpm -ql migraphx7.2-devel` shows where its CMake files land, and `dnf list` will confirm the other names on your release.

You also need `hyperfine` for timing, and `astropy`, installed any way you like (a distribution package, or pip in a virtual environment), if you want to compare outputs numerically.

Pick a folder for the source trees and set it once. The commands below use `$ORT_SRC`, so it can be anywhere:

```bash
export ORT_SRC=~/src
```

### Getting the ONNX Runtime source

The plan was to build from the upstream `microsoft/onnxruntime` repository. On the author's network that repository answered 401 or 404 on clone, API and archive requests, while other GitHub repositories worked normally. AMD's fork, `ROCm/onnxruntime`, carries release branches (`rel-1.23.2`, `rel-1.26.0` and others) and was reachable. Both trees were shallow clones of the release branches:

```bash
cd "$ORT_SRC"
git clone --depth 1 --branch rel-1.26.0 https://github.com/ROCm/onnxruntime onnxruntime-1.26.0
git -C onnxruntime-1.26.0 rev-parse HEAD   # should start with 8c546c37
git clone --depth 1 --branch rel-1.23.2 https://github.com/ROCm/onnxruntime onnxruntime-1.23.2
```

Check the versions after cloning: `VERSION_NUMBER` in the tree should read `1.26.0`, and `ORT_API_VERSION` in `include/onnxruntime/core/session/onnxruntime_c_api.h` should read `26`. The 1.23.2 tree reads `1.23.2` and `23`.

Upstream ORT was not tried. The two source patches in Part 3 were written against the AMD fork's MIGraphX provider and may need adjusting for upstream.

## Part 1: build ONNX Runtime 1.26.0 with MIGraphX

StarNet2 and DeepSNR both bundle ORT 1.26.0, so the replacement libraries come from a 1.26.0 build. If you want DeepSNR to work, apply the two source patches from Part 3 before building, or rebuild only the provider afterwards (the command is at the end of this part).

```bash
cd $ORT_SRC/onnxruntime-1.26.0
./build.sh --config Release --build_shared_lib --parallel \
  --use_migraphx --migraphx_home /usr/lib64/rocm/rocm-7.2 \
  --skip_tests --skip_submodule_sync --compile_no_warning_as_error \
  --cmake_extra_defines migraphx_DIR=/usr/lib64/rocm/rocm-7.2/lib/cmake/migraphx \
                        CMAKE_PREFIX_PATH=/usr/lib64/rocm/rocm-7.2 2>&1 | tee ~/ort-build.log
```

What each non-obvious option is for:

- `--migraphx_home`, `migraphx_DIR` and `CMAKE_PREFIX_PATH` point CMake at Fedora's ROCm prefix. Without them CMake looks under `/opt/rocm` and fails to find MIGraphX and MIOpen.
- `--compile_no_warning_as_error` is needed with GCC 16. ORT builds with warnings promoted to errors, and GCC 16 raises two new ones: `maybe-uninitialized` in `matmul_nbits_fusion.cc`, and a deprecated implicit `this` capture in `migraphx_execution_provider.cc`. Neither is a real bug.
- `--skip_tests` skips building the test suite, which saves a long time.
- `tee` keeps a log. `grep -n -m5 'error:' ~/ort-build.log` finds the first real failure faster than scrolling the terminal.

Expect a long compile. Early in the log, the symbol generation step should list `['cpu', 'migraphx']` with `VERSION:1.26.0`, which confirms the MIGraphX provider is part of the build. CMake also warns that it cannot generate a safe runtime search path for the provider because `libamdhip64.so.7` exists in two ROCm directories. The provider is therefore built without an RPATH to ROCm, which only matters if `ldd` later reports a missing library, in which case add `/usr/lib64/rocm/rocm-7.2/lib` to `LD_LIBRARY_PATH`.

### Collect the libraries

The build tree holds three files you need. Depending on the build, the core library is called `libonnxruntime.so.1.26.0` or just `libonnxruntime.so`. Copy them into one folder, naming the core library the way the apps expect (`libonnxruntime.so.1`):

```bash
mkdir -p ~/.local/lib/amd-gpu-astro/ort-1.26.0
cd $ORT_SRC/onnxruntime-1.26.0/build/Linux/Release
cp libonnxruntime.so.1.26.0                  ~/.local/lib/amd-gpu-astro/ort-1.26.0/libonnxruntime.so.1
cp libonnxruntime_providers_shared.so        ~/.local/lib/amd-gpu-astro/ort-1.26.0/
cp libonnxruntime_providers_migraphx.so      ~/.local/lib/amd-gpu-astro/ort-1.26.0/
```

Pointing `LD_LIBRARY_PATH` at this folder makes StarNet2 and DeepSNR load these libraries instead of their bundled ones, because both binaries use `RUNPATH`. Nothing in `/opt` is modified.

### Rebuilding only the provider

After changing the provider source, this rebuilds just that library:

```bash
cmake --build $ORT_SRC/onnxruntime-1.26.0/build/Linux/Release \
      --target onnxruntime_providers_migraphx -j16
cp $ORT_SRC/onnxruntime-1.26.0/build/Linux/Release/libonnxruntime_providers_migraphx.so ~/.local/lib/amd-gpu-astro/ort-1.26.0/
```

## Part 2: the LD_PRELOAD shim

The shim is a small shared library that wraps `OrtGetApiBase`. It copies ORT's real function table, replaces four CUDA entries, and returns the copy. When the app asks for the CUDA provider, the shim attaches MIGraphX instead.

Four design points:

- **The CUDA options lifecycle is stubbed, not just the append call.** In a build without CUDA, `CreateCUDAProviderOptions` can itself fail with "CUDA execution provider is not enabled in this build", before the append is reached. The shim stubs create, update and release, and does real work only in the append.
- **MIGraphX is attached through its dedicated entry point**, `SessionOptionsAppendExecutionProvider_MIGraphX` with an `OrtMIGraphXProviderOptions` struct, instead of passing the string "MIGraphX" to the generic call. The header documents the former.
- **The shim patches only when the requested API version equals the header version it was compiled against.** It copies the whole `OrtApi` struct, and that struct grows between releases, so a shim built against 1.26 headers must not touch a table requested at another version. Any other request passes through unmodified.
- **`dlclose` is overridden to do nothing.** Without this, StarNet2 crashed with a segmentation fault at exit, after the output file was already written, when the app unloaded provider libraries whose handlers were still registered.

```c
// shim.c
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <onnxruntime_c_api.h>

static OrtApi patched;
static const OrtApi *real_api;
static const OrtApiBase *real_base;

static OrtStatus *ORT_API_CALL my_create(OrtCUDAProviderOptionsV2 **out) {
    *out = (OrtCUDAProviderOptionsV2 *)malloc(1);
    return NULL;
}

static OrtStatus *ORT_API_CALL my_update(OrtCUDAProviderOptionsV2 *o,
        const char *const *k, const char *const *v, size_t n) {
    return NULL;
}

static void ORT_API_CALL my_release(OrtCUDAProviderOptionsV2 *o) {
    free(o);
}

static OrtStatus *ORT_API_CALL my_append(OrtSessionOptions *so,
        const OrtCUDAProviderOptionsV2 *unused) {
    OrtMIGraphXProviderOptions opts;
    memset(&opts, 0, sizeof(opts));
    opts.device_id = 0;
    opts.migraphx_mem_limit = SIZE_MAX;   /* header: max size_t = no limit */
    opts.migraphx_arena_extend_strategy = 0;

    const char *fp16 = getenv("STARNET_MIGX_FP16");
    if (fp16 && *fp16 == '1') opts.migraphx_fp16_enable = 1;

    const char *cache = getenv("STARNET_MIGX_CACHE");
    if (cache && *cache) {
        opts.migraphx_save_compiled_model = 1;
        opts.migraphx_save_model_path = cache;
        opts.migraphx_load_compiled_model = 1;
        opts.migraphx_load_model_path = cache;
    }

    OrtStatus *st = real_api->SessionOptionsAppendExecutionProvider_MIGraphX(so, &opts);
    if (st) {
        fprintf(stderr, "[shim] MIGraphX append failed: %s\n",
                real_api->GetErrorMessage(st));
    } else {
        fprintf(stderr, "[shim] MIGraphX provider appended (fp16=%d, cache=%s)\n",
                opts.migraphx_fp16_enable, cache ? cache : "off");
    }
    return st;
}

static const OrtApi *ORT_API_CALL my_getapi(uint32_t version) {
    real_api = real_base->GetApi(version);
    if (!real_api || version != ORT_API_VERSION) return real_api;
    static int done;
    if (!done) {
        done = 1;
        fprintf(stderr, "[shim] patching OrtApi v%u\n", version);
        memcpy(&patched, real_api, sizeof(OrtApi));
        patched.CreateCUDAProviderOptions = my_create;
        patched.UpdateCUDAProviderOptions = my_update;
        patched.ReleaseCUDAProviderOptions = my_release;
        patched.SessionOptionsAppendExecutionProvider_CUDA_V2 = my_append;
    }
    return &patched;
}

const OrtApiBase *ORT_API_CALL OrtGetApiBase(void) {
    static OrtApiBase base;
    const OrtApiBase *(*real)(void) =
        (const OrtApiBase *(*)(void))dlsym(RTLD_NEXT, "OrtGetApiBase");
    real_base = real();
    base.GetApi = my_getapi;
    base.GetVersionString = real_base->GetVersionString;
    return &base;
}

/* keep every dlopen'd library mapped until process exit */
int dlclose(void *handle) {
    (void)handle;
    return 0;
}
```

Build it against the headers of the same ORT version the app bundles:

```bash
gcc -shared -fPIC \
  -I$ORT_SRC/onnxruntime-1.26.0/include/onnxruntime/core/session \
  shim.c -o shim.so -ldl
```

The shim prints one `[shim]` line per session to stderr. Callers that parse stderr may want those silenced; wrap the two `fprintf` calls that report success in an environment check if so.

The shim also reads `STARNET_MIGX_CACHE`, which sets the compiled-model save and load paths in the options struct. That did not stop the `migraphx_save` crash described in Part 4, so use `ORT_MIGRAPHX_MODEL_CACHE_PATH` instead and leave `STARNET_MIGX_CACHE` unset. FP16 is available by setting `STARNET_MIGX_FP16=1`. It was not benchmarked or compared during this work, so all results in this document are FP32.

## Part 3: two fixes to the MIGraphX provider

StarNet2 ran with the stock provider. DeepSNR did not. Both of its models crashed or failed to compile with the unpatched 1.26.0 provider, and the RC-Astro networks need the same two fixes in 1.23.2. Both problems are in `onnxruntime/core/providers/migraphx/migraphx_execution_provider.cc`.

### Fix 1: unchecked access to an implicit input

Symptom: a segmentation fault during session creation, with a backtrace through `GetSubGraph` and `NodeArg::Name`.

Cause: when a node sits inside a nested graph, an edge can point at an implicit input, meaning a value from the outer scope. Implicit inputs are numbered after the explicit ones, but the code indexes `InputDefs()` with the destination argument index and never checks the bound. For an implicit input it reads past the end of the vector and gets a garbage `NodeArg*`.

The original line (755 in the 1.26.0 AMD fork):

```cpp
const auto& output = (it->GetNode()).InputDefs()[it->GetDstArgIndex()];
```

Replace it with:

```cpp
const auto& dst_node_ref = it->GetNode();
const int dst_arg_idx = it->GetDstArgIndex();
const int dst_num_inputs = static_cast<int>(dst_node_ref.InputDefs().size());
// The edge may point at an implicit input (nested-subgraph outer-scope value),
// whose index continues after the explicit inputs.
const NodeArg* output = (dst_arg_idx < dst_num_inputs)
                            ? dst_node_ref.InputDefs()[dst_arg_idx]
                            : dst_node_ref.ImplicitInputDefs()[dst_arg_idx - dst_num_inputs];
```

The later uses of `output` in that function work unchanged with the pointer type.

### Fix 2: do not claim nodes inside nested graphs

Symptom: after Fix 1, session creation fails with `Unknown operator: MGXKernel_subgraph_...`.

Cause: `GetCapability` is also called for the bodies of `If`, `Loop` and `Scan` nodes. The provider creates a fused kernel inside the body, but the parent node is compiled by MIGraphX as a whole, so MIGraphX meets an operator name it cannot parse.

Add this at the top of `MIGraphXExecutionProvider::GetCapability(const onnxruntime::GraphViewer& graph_viewer, ...) const`, right after the opening brace:

```cpp
// Nested graphs (bodies of If/Loop/Scan) are compiled as part of the parent node, so
// creating a separate fused kernel inside the body leaves MIGraphX with an operator it
// cannot parse.
if (graph_viewer.IsSubgraph()) {
  return {};
}
```

### Applying and saving the patches

Line numbers differ between releases, so match on content. Keep a backup, then check the diff:

```bash
cd $ORT_SRC/onnxruntime-1.26.0/onnxruntime/core/providers/migraphx
cp migraphx_execution_provider.cc migraphx_execution_provider.cc.orig
grep -n 'InputDefs()\[it->GetDstArgIndex()\]' migraphx_execution_provider.cc   # find Fix 1
grep -n 'MIGraphXExecutionProvider::GetCapability' migraphx_execution_provider.cc  # find Fix 2
```

After editing, rebuild the provider (see Part 1). To keep the changes as a patch file:

```bash
git -C $ORT_SRC/onnxruntime-1.26.0 diff -- onnxruntime/core/providers/migraphx > ort-1.26.0-migraphx-fixes.patch
```

The ORT trees are git clones, so `git diff` works there. If you started from a plain source archive instead, there is no git history: run `git init` and commit the pristine tree first, or use `diff -u` against a `.orig` copy.

During DeepSNR runs MIGraphX prints `Warning: onnx model is not topologically sorted`. It appears on a working run and does not affect the result.

I did not check whether upstream ORT has since fixed either problem. If you can reach upstream, check its current provider source first, and consider filing both as bugs.

## Part 4: running StarNet2 and DeepSNR

Three environment variables make the apps use the new libraries:

- `LD_LIBRARY_PATH` points at the folder with the 1.26.0 libraries from Part 1, so the apps load those instead of their bundled copies. Use an absolute path. A relative one fails once the working directory changes.
- `LD_PRELOAD` points at `shim.so` from Part 2.
- `ORT_MIGRAPHX_MODEL_CACHE_PATH` points at a **directory** that will hold the compiled models.

The cache variable is required in practice. MIGraphX compiles the network on the first run, which takes minutes, and saves the result as an `.mxr` file. If the provider is not given a cache directory, it tries to save to `""/<hash>.mxr`, the save fails, and the process crashes inside `migraphx_save`. Setting the `OrtMIGraphXProviderOptions` fields for the cache path did not fix this in 1.26.0, while the environment variable did. The same crash showed up again with RC-Astro (Part 5).

Cache files are named `<MIGraphX version>-<graph hash>-<GPU architecture hash>-0.mxr`, so a ROCm update or a different GPU produces new files and recompiles. Sizes seen here: about 131 MB for StarNet2, and about 846 MB for each of the two DeepSNR models. A run that crashed mid-save can leave a 757-byte stub file in the cache folder, and it is safe to delete.

A first test, with StarNet2:

```bash
mkdir -p ~/.cache/starnet-migx
ORT_MIGRAPHX_MODEL_CACHE_PATH=$HOME/.cache/starnet-migx \
LD_LIBRARY_PATH=$HOME/.local/lib/amd-gpu-astro/ort-1.26.0 \
LD_PRELOAD=$HOME/.local/lib/amd-gpu-astro/shim.so \
/opt/StarNetv2CLI/starnet2 -i <image.fit> -o <starless.fit>
```

The options are `-i` and `--input`. A single-dash long form such as `-input` is a parse error. A working run prints `[shim] patching OrtApi v26` and `[shim] MIGraphX provider appended`, and a GPU monitor such as `btop` shows a load spike. The StarNet2 log still says "CUDA" in its provider messages, because that label is hardcoded in the app.

### Wrapper scripts

Other programs that call these tools usually want a path to one executable, not a command line with environment variables. Small wrapper scripts in `~/.local/bin` solve that:

```bash
mkdir -p ~/.local/bin ~/.cache/starnet-migx ~/.cache/deepsnr-migx

cat > ~/.local/bin/starnet2-gpu <<'EOF'
#!/bin/bash
export ORT_MIGRAPHX_MODEL_CACHE_PATH="$HOME/.cache/starnet-migx"
export LD_LIBRARY_PATH="$HOME/.local/lib/amd-gpu-astro/ort-1.26.0${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$HOME/.local/lib/amd-gpu-astro/shim.so${LD_PRELOAD:+:$LD_PRELOAD}"
exec /opt/StarNetv2CLI/starnet2 "$@"
EOF

cat > ~/.local/bin/deepsnr-gpu <<'EOF'
#!/bin/bash
export ORT_MIGRAPHX_MODEL_CACHE_PATH="$HOME/.cache/deepsnr-migx"
export LD_LIBRARY_PATH="$HOME/.local/lib/amd-gpu-astro/ort-1.26.0${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$HOME/.local/lib/amd-gpu-astro/shim.so${LD_PRELOAD:+:$LD_PRELOAD}"
exec /opt/deepsnr_linux_1.3.2-0146_ORT_x64_cli/deepsnr "$@"
EOF

chmod +x ~/.local/bin/{starnet2-gpu,deepsnr-gpu}
```

DeepSNR needs the patched provider from Part 3 in the library folder. Separate cache folders keep it clear which tool owns which file.

### Why the apps do not need modification

Nothing under `/opt` is changed. The wrappers only set environment variables for the child process, so removing the `-gpu` wrapper returns you to the stock behaviour.

## Part 5: the RC-Astro CLI

RC-Astro (version 2.6.11 here) bundles ORT 1.23.2 under renamed `librca_` libraries and has an opt-in MIGraphX hook, documented on its [GPU acceleration page](https://www.rc-astro.com/gpu-acceleration-for-ml-powered-tools/) as experimental and unsupported. The page lists the steps: build the MIGraphX provider from exactly the ORT version the tools ship, place it beside the tools' libraries, repoint it at the `librca_` names, and start the tool with `RCASTRO_EXPERIMENTAL_MIGRAPHX=1`. Device selection then tries CUDA first, MIGraphX second, CPU last.

Three details were missing from that page on this system, and they cost most of the time.

### Build the 1.23.2 provider

Get the `rel-1.23.2` branch as in Part 1 (`VERSION_NUMBER` reads `1.23.2`, `ORT_API_VERSION` reads `23`), then apply both fixes from Part 3. The same code is present in 1.23.2, at different line numbers. GCC 16 also needs one more change: `onnxruntime/core/common/semver.h` uses `uint32_t` without including its header, so add this line before `#include "core/common/status.h"`:

```cpp
#include <cstdint>
```

Build with the same command as Part 1, run in the 1.23.2 directory and logging to `~/ort123-build.log`. The result you need is `build/Linux/Release/libonnxruntime_providers_migraphx.so`. Do not use the core library from this build, because the tools keep their own.

### Patch and install the provider

The vendor page gives two `patchelf` commands. The first one (`--replace-needed`) did nothing here, because the 1.23.2 MIGraphX provider has no dependency on `libonnxruntime_providers_shared.so` to replace. Loading it then failed with `undefined symbol: Provider_GetHost`. That symbol is exported by `librca_onnxruntime_providers_shared.so`, so the dependency has to be added:

```bash
cd $ORT_SRC/onnxruntime-1.23.2/build/Linux/Release
cp libonnxruntime_providers_migraphx.so libonnxruntime_providers_migraphx.so.orig

# check where the symbol lives
nm -D --defined-only /opt/rc-astro/librca_onnxruntime_providers_shared.so | grep Provider_GetHost

patchelf --add-needed librca_onnxruntime_providers_shared.so libonnxruntime_providers_migraphx.so
patchelf --force-rpath --set-rpath '$ORIGIN' libonnxruntime_providers_migraphx.so
sudo cp libonnxruntime_providers_migraphx.so /opt/rc-astro/
```

The `--force-rpath` matters because the tool's own libraries use `RPATH`, which beats `LD_LIBRARY_PATH` in the search order.

### A stub libcuda.so.1

With the provider installed and the environment variable set, `rc-astro --device` still listed only `cpu`, and `LD_DEBUG` showed the provider was never loaded. The cause is the device probe. It looks for `libcuda.so.1` first, calls `cuInit`, `cuDeviceGetCount`, `cuDeviceGet` and `cuDeviceGetName`, and reports "this computer has no GPU" if the library is missing. The MIGraphX step is never reached.

A four-function stub that reports one device is enough to get past the check:

```c
// fakecuda.c
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;

CUresult cuInit(unsigned int flags) { (void)flags; return 0; }

CUresult cuDeviceGetCount(int *count) {
    if (!count) return 1;                 /* CUDA_ERROR_INVALID_VALUE */
    *count = 1;
    return 0;
}

CUresult cuDeviceGet(CUdevice *dev, int ordinal) {
    if (!dev) return 1;
    if (ordinal != 0) return 101;         /* CUDA_ERROR_INVALID_DEVICE */
    *dev = 0;
    return 0;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    (void)dev;
    if (!name || len <= 0) return 1;
    const char *n = getenv("FAKECUDA_NAME");
    strncpy(name, n && *n ? n : "AMD GPU (MIGraphX)", (size_t)len - 1);
    name[len - 1] = '\0';
    return 0;
}
```

```bash
mkdir -p ~/.local/lib/amd-gpu-astro/fakecuda
gcc -shared -fPIC -Wl,-soname,libcuda.so.1 fakecuda.c -o ~/.local/lib/amd-gpu-astro/fakecuda/libcuda.so.1
```

Provide only this one library. Stubs for libcudart, libcudnn, libcublas and libcublasLt are not needed, and building them is counterproductive. The CUDA step then fails honestly at `libcudart.so.12` (the log shows `[engine] CUDA unavailable: ... cannot load libcudart.so.12`), and the tool moves on to `[engine] using MIGraphX`. Earlier attempts with additional stub libraries for the CUDA runtime, cuDNN, cuBLAS and cuFFT made the CUDA probe pass and then fail later, and were abandoned.

`LD_LIBRARY_PATH` still works for this library, because the tool's `$ORIGIN` RPATH directory does not contain a `libcuda.so.1`.

### Cache and first run

The cache directory is mandatory here too. Without `ORT_MIGRAPHX_MODEL_CACHE_PATH`, the first GPU run compiled the network and then crashed in `save_compiled_model` with `migraphx_save`, the same failure as in Part 4.

```bash
mkdir -p ~/.cache/rcastro-migx
export ORT_MIGRAPHX_MODEL_CACHE_PATH=$HOME/.cache/rcastro-migx
export LD_LIBRARY_PATH=$HOME/.local/lib/amd-gpu-astro/fakecuda
cd /opt/rc-astro
RCASTRO_EXPERIMENTAL_MIGRAPHX=1 ./rc-astro nxt --debug --device gpu <image.fit> --overwrite
```

A working run prints `[engine] using MIGraphX` and `Using gpu: AMD GPU (MIGraphX) (MIGraphX, onnxruntime 1.23.2)`. On a 1024×1024 test crop, the first NoiseXTerminator run took 57 seconds, mostly compile time, and left a 2.1 GB cache file. Later runs of the same network took 3.8 seconds, about the same as the CPU on that small image, so the crop proves correctness and not speed. The full-frame numbers are in the benchmark section. The cache holds one file per network: 2.1 GB for nxt, 65 MB for sxt and 53 MB for bxt.

RC-Astro writes its result to `<name>-nxt.fit` beside the input, and refuses to replace an existing file without `--overwrite`.

### Wrapper and default device

```bash
cat > ~/.local/bin/rc-astro-gpu <<'EOF'
#!/bin/bash
export RCASTRO_EXPERIMENTAL_MIGRAPHX=1
export ORT_MIGRAPHX_MODEL_CACHE_PATH="$HOME/.cache/rcastro-migx"
export LD_LIBRARY_PATH="$HOME/.local/lib/amd-gpu-astro/fakecuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# MIGraphX 2.15 generates an invalid fused concat kernel for the BlurXTerminator network on gfx1201
if [ "$1" = "bxt" ]; then
  export MIGRAPHX_DISABLE_PASSES=fuse_concat
fi
exec /opt/rc-astro/rc-astro "$@"
EOF
chmod +x ~/.local/bin/rc-astro-gpu
```

The `bxt` line is explained in Part 6. With the tool's default device left on `auto`, it still chooses the CPU. `--device-default gpu` stores a default in the tool's configuration, and `auto` then reports `currently gpu`:

```bash
rc-astro-gpu --device-default gpu
rc-astro-gpu --device
```

Running the plain `/opt/rc-astro/rc-astro` afterwards, without the wrapper, simply logs `Using cpu` and carries on, so the stored default does no harm outside the wrapper.

## Part 6: the BlurXTerminator crash

NoiseXTerminator and StarXTerminator ran on the GPU as soon as the setup above was in place. BlurXTerminator (`bxt`) aborted with exit code 134 and a core dump.

The backtrace ends in `migraphx_save`, but the root cause is earlier in the log. MIGraphX's GPU kernel compiler (hiprtc) failed on a generated kernel for `gfx1201`:

```text
/tmp/comgr-.../input/main.cpp:26:53: error: redefinition of 'pointwise0'
/tmp/comgr-.../include/migraphx/kernels/concat.hpp:68:54: error: no matching function for call to object of type ...
/tmp/comgr-.../include/migraphx/kernels/index.hpp:249:21: error: no matching function for call to 'invoke_loop'
5 errors generated when compiling for gfx1201.
.../src/targets/gpu/compile_hip.cpp:177: compile: hiprtc: HIPRTC_ERROR_COMPILATION: Compilation failed.
Assertion 'this->_M_is_engaged()' failed.
```

The kernel is a fused concat plus pointwise operation, produced by MIGraphX's `fuse_concat` pass. The generated code defines `pointwise0` twice and then cannot be compiled. After the compile error, an unchecked optional in the tuning code asserts and the whole process aborts, so the tool does not fall back to the CPU.

MIGraphX can skip a named optimisation pass through the environment. Disabling `fuse_concat` avoids the bad kernel:

```bash
MIGRAPHX_DISABLE_PASSES=fuse_concat rc-astro-gpu bxt --debug --device gpu <image.fit> --overwrite
```

That run exited 0 with `[engine] using MIGraphX`, and the output matched the CPU result (largest difference 3.9e-6, mean 4.4e-10). The wrapper in Part 5 sets the variable only when `bxt` is the first argument, because `nxt` and `sxt` compile correctly with fusion enabled and keep their speed. A caller that puts options before the tool name would miss the condition.

The `bxt` cache file is smaller (53 MB) and has a different final hash in its name than the other two, which is consistent with a different compile configuration.

This is a bug in MIGraphX 2.15's code generation, not in the provider patches. The error text above is a suitable starting point for a report to the ROCm/AMDMIGraphX project. A newer MIGraphX may remove the need for the workaround. If you see `bxt` crash after a ROCm update, remove the variable from the wrapper and test again.

## Verification and benchmarks

Every GPU result was compared with a CPU result of the same tool before it was trusted. The speed table is in the summary; this section covers how the numbers were produced and how close the outputs are.

### Output comparison

Run the tool once on the GPU and once on the CPU, copy each output aside, and compare the pixel values. Any Python installation with `astropy` works:

```python
from astropy.io import fits
import numpy as np
g = fits.getdata('<gpu-output.fit>').astype('f8')
c = fits.getdata('<cpu-output.fit>').astype('f8')
d = np.abs(g - c)
print("max", d.max(), "mean", d.mean(), "range", c.min(), c.max())
```

Images were scaled 0 to 1. The differences are far below anything visible and are consistent with float rounding between two implementations of the same network.

| Tool | Largest difference | Mean difference | Image |
| --- | --- | --- | --- |
| DeepSNR model 1 | 1.5e-5 | 1.2e-7 | M81 |
| DeepSNR model 2 | 9.8e-7 | 7.0e-8 | M81 |
| RC-Astro nxt | 4.3e-5 | 7.5e-10 | 1024×1024 crop of M81 |
| RC-Astro sxt | 7.5e-9 | 2.1e-11 | 1024×1024 crop of M81 |
| RC-Astro bxt | 3.9e-6 | 4.4e-10 | 1024×1024 crop of M81 |

StarNet2's GPU output was also compared with its CPU output and matched to float noise, but the figures were not recorded. RC-Astro sxt writes a single output file, and its GPU and CPU versions were compared on the crop.

### Timing method

Timings used `hyperfine` with one warm-up run and three measured runs, so the compile step and the cache load are excluded:

```bash
F=/path/to/your/image.fit
hyperfine -w 1 -r 3 \
  "rc-astro-gpu nxt --device gpu $F --overwrite" \
  "rc-astro-gpu nxt --device cpu $F --overwrite"
```

For StarNet2 and DeepSNR the same pattern compared the `-gpu` wrapper against the stock binary. Use `$F` for any full-size FITS image of your own. The measurements here used a stacked M81 frame. Run-to-run variation was small (standard deviation under 0.2 s on the GPU runs of RC-Astro, about 1 s on its CPU runs).

Things to keep in mind when reading the results:

- **First run per network is slow.** MIGraphX compiles the model and writes the cache. On a 1024×1024 crop, the first RC-Astro nxt run took 57 seconds and the first sxt run took 47 seconds. DeepSNR's first compile took considerably longer, though its duration was not recorded.
- **Small images do not show the gain.** On the 1024×1024 crop, nxt took 3.8 s on the GPU and 3.7 s on the CPU, because the crop is only nine tiles, and the GPU run also has to load a 2.1 GB cached model. The advantage appears on full frames.
- **The CPU runs use all cores.** RC-Astro's CPU runs reported 1,350 to 2,330 seconds of user time against 14 seconds on the GPU path, so the comparison also frees the processor.
- **Results are FP32.** FP16 was available in the shim but was not tested.

## Troubleshooting

Every failure met along the way, in the order it appeared.

| Symptom | Cause | Fix |
| --- | --- | --- |
| Clone, API and archive requests for `microsoft/onnxruntime` fail with 401 or 404 | The repository was not reachable from the author's network | Clone the release branches from the ROCm/onnxruntime fork instead (Prerequisites) |
| CMake cannot find a MIGraphX or MIOpen package file | Missing development packages, or the default `/opt/rocm` prefix is wrong on Fedora | Install `migraphx7.2-devel miopen7.2-devel rocblas7.2-devel`; pass `migraphx_DIR` and `CMAKE_PREFIX_PATH` under `/usr/lib64/rocm/rocm-7.2` |
| Build stops with `-Werror=maybe-uninitialized` or an implicit `this` capture error | GCC 16 is stricter than ORT's CI compilers | Add `--compile_no_warning_as_error` |
| `semver.h`: `uint32_t` does not name a type (1.23.2) | Missing `<cstdint>` include under GCC 16 | Add `#include <cstdint>` before the `status.h` include |
| The shim never loads, or `ld.so` cannot find it | Relative or `~`-based path to `shim.so`, or the wrong folder | Use absolute paths in `LD_PRELOAD` and `LD_LIBRARY_PATH` |
| `Failed to load library .../libonnxruntime_providers_migraphx.so` from StarNet2 | The provider is looked up beside the core library that was loaded, and the bundled folder has none | Point `LD_LIBRARY_PATH` at the folder holding all three 1.26.0 libraries |
| Crash in `migraphx_save`, with `""/<hash>.mxr` in the message | No cache directory was set | Set `ORT_MIGRAPHX_MODEL_CACHE_PATH` to a directory |
| StarNet2 segfaults at exit after writing its output | Provider libraries are unloaded while handlers in them are still registered | The `dlclose` override in the shim |
| `[shim] GetApi(26), header=26` printed many times | The first shim version logged on every call and re-copied the table | Patch once, log once (the shim in Part 2) |
| DeepSNR segfaults in `GetSubGraph` or `NodeArg::Name` | Unchecked index into `InputDefs()` for an implicit input | Part 3, Fix 1 |
| `Unknown operator: MGXKernel_subgraph_...` | A fused kernel was created inside an `If`, `Loop` or `Scan` body | Part 3, Fix 2 |
| `rc-astro --device` lists only `cpu`, and the provider is never loaded | The device probe finds no `libcuda.so.1` and stops | The stub `libcuda.so.1` (Part 5) |
| `undefined symbol: Provider_GetHost` loading the RC-Astro provider | The provider does not depend on the shared provider library | `patchelf --add-needed librca_onnxruntime_providers_shared.so` |
| RC-Astro compiles the network, then crashes in `save_compiled_model` | No cache directory was set | Set `ORT_MIGRAPHX_MODEL_CACHE_PATH` |
| `bxt` aborts after `hiprtc` errors about `pointwise0` | MIGraphX 2.15 generates an invalid fused concat kernel on gfx1201 | `MIGRAPHX_DISABLE_PASSES=fuse_concat` (Part 6) |
| `output file already exists` from RC-Astro | RC-Astro does not replace files unless told to | Add `--overwrite` |
| StarNet2 reports a parse error for `-input` | The long option needs two dashes | Use `-i` or `--input` |

Useful commands when something new fails:

```bash
LD_DEBUG=libs ./tool ... 2>&1 | grep -i -E 'migraphx|providers'   # which libraries load, and from where
strace -f -e trace=openat ./tool ... 2>&1 | grep -E 'cuda|migraphx|hip|rocm'
coredumpctl info -1 | sed -n '/Stack trace/,$p' | head -40       # backtrace of the last crash
ldd ./libonnxruntime_providers_migraphx.so | grep -E 'not found|migraphx|hip'
```

## Caveats

- **None of this is supported by the tools' authors.** RC-Astro describes its MIGraphX hook as experimental with no support commitment. StarNet2 and DeepSNR have no such hook, and the shim works by intercepting calls the apps were not written to have intercepted. Read each tool's license before you modify its installation or run it this way.
- **One system was tested.** Fedora 45, ROCm 7.2, MIGraphX 2.15, GCC 16.2.1 and one gfx1201 GPU. Other cards and ROCm releases may behave differently. The `bxt` workaround in particular may not apply, or may not be needed, elsewhere.
- **Updates can undo it.** A new version of a tool may bundle a different ORT. RC-Astro's installed version is shown by `rc-astro <tool> --debug` as `onnxruntime <version>`. If the version changes, the provider (RC-Astro) or the whole library set and shim (StarNet2, DeepSNR) must be rebuilt for the new version. The shim only patches when its compiled header version equals the version the app requests, so a mismatch fails safe and the tool uses the CPU. A tool update may also overwrite `/opt/rc-astro` and remove the added provider.
- **ROCm updates invalidate the caches.** Cache filenames contain the MIGraphX version and a GPU hash, so the first run after an update recompiles every network. A major ROCm update can also require rebuilding the ORT providers against the new headers.
- **Disk use is large.** The RC-Astro caches take about 2.2 GB in total, and the DeepSNR caches about 1.7 GB.
- **Unfiled upstream issues.** The two provider bugs in Part 3 and the MIGraphX kernel bug in Part 6 have not been reported. Reports with the logs above would help the next person.
- **The code here was assembled from a debugging session.** The shim and the libcuda stub in this document are the files that were tested. The provider patches are given as the changes made, not as complete patch files, so check them against your source tree.

## Sources

- [RC-Astro: GPU acceleration for ML-powered tools](https://www.rc-astro.com/gpu-acceleration-for-ml-powered-tools/), the experimental MIGraphX hook, the provider build steps and the `patchelf` commands. Read 1 December 2026.
- [ROCm/onnxruntime](https://github.com/ROCm/onnxruntime), the `rel-1.26.0` and `rel-1.23.2` branches used for both builds.

Everything else in this document comes from running the tools on the author's system: command output, logs, core-dump backtraces and `hyperfine` results.
