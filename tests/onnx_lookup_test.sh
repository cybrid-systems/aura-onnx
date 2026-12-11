#!/usr/bin/env bash
# Issue #2: lib/onnx.aura resolves the native library from the package
# directory first, then the vendored lock artifact, then the working
# directory; AURA_ONNX_EXT pins one path and never falls back.
#
#   AURA_BIN=/path/to/aura bash tests/onnx_lookup_test.sh
#
# native/build.sh must have produced native/libaura_onnx_ext.so first.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AURA_BIN="${AURA_BIN:-$(command -v aura || true)}"
LIB="$ROOT/native/libaura_onnx_ext.so"
[ -n "$AURA_BIN" ] || { echo "FAIL: set AURA_BIN or put aura on PATH"; exit 1; }
[ -f "$LIB" ] || { echo "FAIL: $LIB missing (run native/build.sh)"; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
APP="$TMP/app"
HOME_TMP="$TMP/home"
mkdir -p "$APP/vendor/aura-onnx/lib" "$APP/vendor/aura-onnx/native" \
         "$APP/native" "$HOME_TMP/.aura/pkg"
cp "$ROOT/lib/onnx.aura" "$APP/vendor/aura-onnx/lib/onnx.aura"
cp "$ROOT/aura.toml" "$APP/vendor/aura-onnx/aura.toml"
cat > "$APP/aura.toml" <<'TOML'
[allow-native]
aura-onnx = true
TOML
cat > "$APP/main.aura" <<'AURA'
(require "aura-onnx/lib/onnx" all:)
(display (onnx:ext-path))
(newline)
AURA

case "$(uname -m)" in
  aarch64|arm64) TARGET=linux-arm64-gnu ;;
  x86_64|amd64) TARGET=linux-x86_64-gnu ;;
  *) echo "FAIL: unsupported arch $(uname -m)"; exit 1 ;;
esac

PKG_LIB="$APP/vendor/aura-onnx/native/libaura_onnx_ext.so"
ART_LIB="$APP/vendor/aura-onnx.native/$TARGET.d/libaura_onnx_ext.so"
CWD_LIB="$APP/native/libaura_onnx_ext.so"
CACHE_LIB="$HOME_TMP/.aura/pkg/aura-onnx/0.1.0-deadbeef/native/libaura_onnx_ext.so"
OVERRIDE_LIB="$TMP/override/libaura_onnx_ext.so"
mkdir -p "$(dirname "$ART_LIB")" "$(dirname "$CACHE_LIB")" "$(dirname "$OVERRIDE_LIB")"
cp "$LIB" "$OVERRIDE_LIB"

run() {
  ( cd "$APP" && env -u AURA_ONNX_EXT HOME="$HOME_TMP" AURA_PATH="$APP/vendor" \
      AURA_PKG_PROJECT="$APP" "$AURA_BIN" --quiet --grant ffi "$APP/main.aura" )
}

run_override() {
  ( cd "$APP" && env -u AURA_ONNX_EXT HOME="$HOME_TMP" AURA_PATH="$APP/vendor" \
      AURA_PKG_PROJECT="$APP" AURA_ONNX_EXT="$1" \
      "$AURA_BIN" --quiet --grant ffi "$APP/main.aura" )
}

reset_layout() {
  rm -f "$PKG_LIB" "$ART_LIB" "$CWD_LIB" "$CACHE_LIB"
}

fail=0
expect_path() {
  local name="$1" want="$2" got=""
  if got=$(run 2>"$TMP/err") && [ "$got" = "$want" ]; then
    echo "ok   $name"
  else
    echo "FAIL $name: want [$want] got [$got]"
    sed 's/^/     /' "$TMP/err"
    fail=1
  fi
}

expect_fail_with() {
  local name="$1" needle="$2"
  if run >"$TMP/out" 2>"$TMP/err"; then
    echo "FAIL $name: expected failure, got [$(cat "$TMP/out")]"
    fail=1
  elif ! grep -Fq -- "$needle" "$TMP/err"; then
    echo "FAIL $name: stderr lacks [$needle]"
    sed 's/^/     /' "$TMP/err"
    fail=1
  else
    echo "ok   $name"
  fi
}

# 1. package dir wins over a broken working-directory copy.
reset_layout
cp "$LIB" "$PKG_LIB"
printf 'not an elf\n' > "$CWD_LIB"
expect_path "package dir beats working directory" "$PKG_LIB"

# 2. working directory is the last fallback.
reset_layout
cp "$LIB" "$CWD_LIB"
expect_path "working directory fallback" "$CWD_LIB"

# 3. vendor's lock artifact is found without a source-tree copy.
reset_layout
cp "$LIB" "$ART_LIB"
expect_path "vendor .native artifact" "$ART_LIB"

# 4. cache package dir is found without vendor or cwd.
reset_layout
cp "$LIB" "$CACHE_LIB"
expect_path "cache package dir" "$CACHE_LIB"

# 5. nothing found: every tried path is listed.
reset_layout
expect_fail_with "missing lists package path" "$PKG_LIB"
expect_fail_with "missing lists cwd path" "native/libaura_onnx_ext.so"

# 6. explicit override wins; a missing override does not fall back.
reset_layout
cp "$LIB" "$PKG_LIB"
if got=$(run_override "$OVERRIDE_LIB" 2>"$TMP/err") && [ "$got" = "$OVERRIDE_LIB" ]; then
  echo "ok   AURA_ONNX_EXT override"
else
  echo "FAIL AURA_ONNX_EXT override: got [$got]"
  sed 's/^/     /' "$TMP/err"
  fail=1
fi
if run_override "$TMP/missing.so" >"$TMP/out" 2>"$TMP/err"; then
  echo "FAIL missing AURA_ONNX_EXT should fail, got [$(cat "$TMP/out")]"
  fail=1
elif grep -Fq -- "$TMP/missing.so" "$TMP/err"; then
  echo "ok   missing AURA_ONNX_EXT is named"
else
  echo "FAIL missing AURA_ONNX_EXT message lacks the path"
  sed 's/^/     /' "$TMP/err"
  fail=1
fi

exit "$fail"
