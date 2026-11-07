#!/usr/bin/env bash
# Build llama.cpp (llama-server) from a pinned tag using ONLY pip-installed tools: cmake, ninja and zig as the
# C/C++ compiler (the board has no gcc/cmake and we have no sudo). Output: .cache/llama.cpp/build/bin/llama-server
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/env.sh"
TAG="${LLAMA_TAG:-$(cat "$HERE/server/llama.cpp.tag")}"
SRC="$CA_CACHE/llama.cpp"; BUILD="$SRC/build"; PYBIN="$HERE/.venv/bin"
# -mcpu: both core types (A78C, A55) support Armv8.2 dot-product and FP16; no i8mm/SVE/bf16 on this SoC.
CPU_FLAGS="${LLAMA_CPU_FLAGS:--mcpu=generic+v8_2a+dotprod+fullfp16}"
log() { echo "[build] $*"; }

if [[ -x "$BUILD/bin/llama-server" && -f "$BUILD/.built-$TAG" ]]; then log "already built ($TAG)"; exit 0; fi
mkdir -p "$SRC"
if [[ ! -f "$SRC/CMakeLists.txt" ]]; then
  log "downloading llama.cpp $TAG"
  curl -fL --retry 3 -o "$CA_CACHE/llama.tar.gz" "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz"
  want="$(cat "$HERE/server/llama.cpp.sha256" 2>/dev/null || true)"
  got="$(sha256sum "$CA_CACHE/llama.tar.gz" | cut -d' ' -f1)"
  if [[ -n "$want" && "$want" != "$got" ]]; then log "ERROR: source checksum mismatch"; rm -f "$CA_CACHE/llama.tar.gz"; exit 1; fi
  [[ -n "$want" ]] || { echo "$got" > "$HERE/server/llama.cpp.sha256"; log "recorded source sha256 $got"; }
  tar -xzf "$CA_CACHE/llama.tar.gz" -C "$SRC" --strip-components=1
  rm -f "$CA_CACHE/llama.tar.gz"
fi
# zig as cc / c++ (cmake needs single executables, so use tiny wrappers)
W="$CA_CACHE/zigcc"; mkdir -p "$W"
for t in cc c++; do
  printf '#!/usr/bin/env bash\nexec "%s/python" -m ziglang %s -target aarch64-linux-gnu.2.35 %s "$@"\n' "$PYBIN" "$t" "$CPU_FLAGS" > "$W/$t"
  chmod +x "$W/$t"
done
for t in ar ranlib; do   # zig bundles an archiver too
  printf '#!/usr/bin/env bash\nexec "%s/python" -m ziglang %s "$@"\n' "$PYBIN" "$t" > "$W/$t"; chmod +x "$W/$t"
done
export PATH="$PYBIN:$PATH"
rm -rf "$BUILD"   # never reuse a half-configured tree
log "configuring (flags: $CPU_FLAGS)"
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$W/cc" -DCMAKE_CXX_COMPILER="$W/c++" -DCMAKE_AR="$W/ar" -DCMAKE_RANLIB="$W/ranlib" \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DGGML_CPU_ALL_VARIANTS=OFF -DBUILD_SHARED_LIBS=OFF
log "building (this takes a while)"
cmake --build "$BUILD" --target llama-server llama-bench -j 8
touch "$BUILD/.built-$TAG"
"$BUILD/bin/llama-server" --version 2>&1 | head -3 || true
