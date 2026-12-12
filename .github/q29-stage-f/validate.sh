#!/usr/bin/env bash
set -euo pipefail
root=/work
src="$root/source"
recipe="$root/proton/make"
plan="$root/control/.github/q29-stage-f"
goldens="$root/control/.github/q29-validation/LINUX-GOLDENS.patch"
work="$root/ci-build"
out="$root/out/stage-f"
deps="$work/deps"
build="$work/native"
mkdir -p "$work" "$out"
git config --global --add safe.directory '*'
ccache --max-size=4G
git lfs version
git -C "$src" checkout --detach refs/q29/F
git -C "$src" lfs checkout ptx/lib/zluda_ptx_impl.bc ptx/lib/zluda_ptx_impl_constrained.bc llvm_zluda/src/device-libs/ockl.bc
git -C "$src" apply --index --check "$goldens"
git -C "$src" apply --index "$goldens"
python3 "$plan/verify-arm.py" F > "$out/F-SOURCE.json"
python3 "$recipe/zluda.py" fetch "$deps"
bash "$recipe/zluda-build.sh" deps "$deps"
export SOURCE_DATE_EPOCH=1793802357 ZLUDA_HIP_SDK_ROOT="$deps/sdk/opt/rocm-7.2.4" SCCACHE_PATH="$(command -v ccache)"
bash "$recipe/zluda-build.sh" native "$deps" "$src" "$build"

# Use the same release build root and build recipe settings for tests and control.
export PATH="$deps/rust/bin:$PATH"
export CARGO_TARGET_DIR="$build/target"
export ZLUDA_REAL_CMAKE="$(command -v cmake)" CMAKE="$recipe/zluda-cmake.py"
export ZLUDA_BUILD_SOURCE="$src" ZLUDA_MATHCOMPAT_OBJECT="$build/mathcompat.o"
export LIBRARY_PATH="$build/stubs:$ZLUDA_HIP_SDK_ROOT/lib"
export LD_LIBRARY_PATH="$build/numactl-2.0.18/.libs:$ZLUDA_HIP_SDK_ROOT/lib"
cd "$src"

stash_arm() {
    local name="$1"
    objcopy --strip-debug "$build/target/release/libnvcuda.so" "$out/$name-libcuda.so.1"
    readelf -dW "$out/$name-libcuda.so.1" > "$out/$name-DYNAMIC.txt"
    grep -F 'Shared library: [libamdhip64.so.7]' "$out/$name-DYNAMIC.txt"
    ldd "$out/$name-libcuda.so.1" | tee "$out/$name-LOADER.txt"
    ! grep -F 'not found' "$out/$name-LOADER.txt"
}
stash_arm F
cargo test --release --locked --offline -j3 -p ptx_parser -- --test-threads=1 2>&1 | tee "$out/parser.log"
cargo test --release --locked --offline -j3 -p ptx --features ptx/ci_build -- --skip _amdgpu --skip _cuda --test-threads=1 2>&1 | tee "$out/ptx.log"
cargo build --release --locked --offline -j3 -p compiler --bin zoc
python3 "$plan/surface-input.py" "$out/descriptor.ptx"
test "$(sha256sum "$out/descriptor.ptx" | cut -d' ' -f1)" = "$(cat "$plan/SURFACE-INPUT.sha256")"
mkdir "$out/surface-codegen"
timeout 420 "$build/target/release/zoc" --arch gfx1030 --output-dir="$out/surface-codegen" "$out/descriptor.ptx" 2>&1 | tee "$out/surface-zoc.log"
python3 - "$out" <<'PY'
import json,re,sys
from pathlib import Path
out=Path(sys.argv[1])
ptx=set(re.findall(r'\.entry\s+(surf_\w+)\(', (out/'descriptor.ptx').read_text()))
code=out/'surface-codegen'
asm=(code/'descriptor.asm').read_text()
emitted=set(re.findall(r'\.amdhsa_kernel\s+(surf_\w+)',asm))
assert emitted==ptx and len(emitted)==90
assert 'image_load' in asm and 'image_store' in asm
assert (code/'descriptor.elf').read_bytes().startswith(b'\x7fELF')
(out/'HOSTED-SURFACE-ORACLE.json').write_text(json.dumps({
    'PASS':True,'scope':'compile-only gfx1030, no device execution',
    'emitted_kernels':len(emitted),'native_oracle_pending':True
},indent=2)+'\n')
PY

# In this fresh CI checkout, roll back only the validation-only golden overlay
# before switching to the pinned Stage E comparison source.
git apply --index --reverse "$goldens"
git checkout --detach refs/q29/E
git lfs checkout ptx/lib/zluda_ptx_impl.bc ptx/lib/zluda_ptx_impl_constrained.bc llvm_zluda/src/device-libs/ockl.bc
python3 "$plan/verify-arm.py" E > "$out/E-SOURCE.json"
cargo build --release --locked --offline -j3 -p zluda
stash_arm E
cd "$out"
sha256sum F-libcuda.so.1 E-libcuda.so.1 F-SOURCE.json E-SOURCE.json descriptor.ptx HOSTED-SURFACE-ORACLE.json > BINARY-SHA256SUMS
