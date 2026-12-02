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
