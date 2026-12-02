# MIGraphX provider fixes

Two source changes to `onnxruntime/core/providers/migraphx/migraphx_execution_provider.cc`, described in the main README (Part 3). They are needed for DeepSNR (ORT 1.26.0) and for RC-Astro (ORT 1.23.2). StarNet2 runs without them.

| File | For | Contents |
| --- | --- | --- |
| `ort-1.26.0-migraphx-fixes.patch` | ORT 1.26.0 (AMD fork `rel-1.26.0`) | Fix 1 (implicit-input bounds check in `GetSubGraph`) and Fix 2 (skip nested subgraphs in `GetCapability`) |
| `ort-1.23.2-migraphx-fixes.patch` | ORT 1.23.2 (AMD fork `rel-1.23.2`) | The same two fixes at different line numbers, plus the `#include <cstdint>` in `onnxruntime/core/common/semver.h` that GCC 16 needs |

## Applying

From the root of an ORT clone (the same commands work for both patches):

```bash
git apply --check /path/to/ort-1.26.0-migraphx-fixes.patch   # test first, changes nothing
git apply /path/to/ort-1.26.0-migraphx-fixes.patch
git diff --stat
```

Use `ort-1.23.2-migraphx-fixes.patch` the same way in a 1.23.2 clone. Without git, `patch -p1 < file` works from the source root too.

## Regenerating a patch

From a git clone, diff the files you changed:

```bash
cd "$ORT_SRC/onnxruntime-1.23.2"
git diff -- onnxruntime/core/providers/migraphx onnxruntime/core/common/semver.h > ort-1.23.2-migraphx-fixes.patch
```

For the 1.26.0 patch, diff only `onnxruntime/core/providers/migraphx`.

If your tree is a plain source archive with no git history, `git diff` fails (outside a repository it compares two paths and reports `Could not access`). Keep a `.orig` copy of each file before editing and diff against it:

```bash
for f in onnxruntime/core/providers/migraphx/migraphx_execution_provider.cc \
         onnxruntime/core/common/semver.h; do
  diff -u --label a/$f --label b/$f $f.orig $f
done > ort-1.23.2-migraphx-fixes.patch
```

`diff` exits with status 1 when files differ, which is normal.
