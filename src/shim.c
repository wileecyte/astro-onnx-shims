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
