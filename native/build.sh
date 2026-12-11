#!/bin/sh
# native/build.sh — compile onnx_ext.cpp into native/libaura_onnx_ext.so.
#
#   AURA_INCLUDE   directory that contains aura_ext.h
#                   (lib/aura_value_abi.h is the sibling the header includes)
#   ORT_PREFIX     ONNX Runtime prefix (include/onnxruntime_c_api.h, lib/)
#                   default: /usr/local, then $HOME/opt/onnxruntime-linux-x64-*
#   CXX            C++26 compiler (default: g++-14, then g++ / c++)
set -eu
cd "$(dirname "$0")"

: "${AURA_INCLUDE:?set AURA_INCLUDE to the directory with aura_ext.h}"
AURA_LIB=${AURA_LIB:-"$AURA_INCLUDE/../lib"}

if [ -z "${ORT_PREFIX:-}" ]; then
  ORT_PREFIX=""
  for d in /usr/local /usr ${HOME:-/tmp}/opt/onnxruntime-linux-x64-*; do
    if [ -f "$d/include/onnxruntime_c_api.h" ]; then
      ORT_PREFIX=$d
      break
    fi
  done
  if [ -z "$ORT_PREFIX" ]; then
    echo "error: set ORT_PREFIX to an ONNX Runtime install (onnxruntime_c_api.h)" >&2
    exit 1
  fi
fi
if [ ! -f "$ORT_PREFIX/include/onnxruntime_c_api.h" ]; then
  echo "error: $ORT_PREFIX/include/onnxruntime_c_api.h not found" >&2
  exit 1
fi

pick_cxx() {
  if [ -n "${CXX:-}" ]; then
    printf '%s\n' "$CXX"
    return
  fi
  for c in g++-14 g++-15 g++ c++; do
    if command -v "$c" >/dev/null 2>&1; then
      if printf 'int main(){return 0;}\n' | "$c" -std=c++26 -x c++ -c -o /dev/null - >/dev/null 2>&1; then
        printf '%s\n' "$c"
        return
      fi
    fi
  done
  echo "error: need a C++26 compiler (g++-14 or newer)" >&2
  exit 1
}
CXX=$(pick_cxx)

"$CXX" -std=c++26 -O2 -Wall -Wextra -shared -fPIC -pthread \
  -I "$AURA_INCLUDE" -I "$AURA_LIB" -I "$ORT_PREFIX/include" \
  onnx_ext.cpp \
  -L "$ORT_PREFIX/lib" -lonnxruntime \
  -Wl,-rpath,"$ORT_PREFIX/lib" -Wl,-rpath,'$ORIGIN' \
  -o libaura_onnx_ext.so
echo "native/libaura_onnx_ext.so"
