#!/usr/bin/env bash
set -euo pipefail

VERIFY_STRICT="${VERIFY_STRICT:-0}"
for arg in "$@"; do
  case "$arg" in
    --strict) VERIFY_STRICT=1 ;;
    *)
      echo "usage: $0 [--strict]" >&2
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -e ".github" ] || [ -n "$(git ls-files .github 2>/dev/null || true)" ]; then
  echo "FAIL: .github/ is forbidden by repository policy" >&2
  exit 1
fi

EXTRA_PATH=""
if [ -n "${VIRTUAL_ENV:-}" ] && [ -d "$VIRTUAL_ENV/bin" ]; then
  EXTRA_PATH="$VIRTUAL_ENV/bin:"
elif [ -d "$ROOT/.venv/bin" ]; then
  EXTRA_PATH="$ROOT/.venv/bin:"
fi
export PATH="${EXTRA_PATH}$ROOT/.toolchain/bin:$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

OFFLINE=0
if [ "${CARGO_NET_OFFLINE:-false}" = "true" ] || [ "${CARGO_NET_OFFLINE:-0}" = "1" ]; then
  OFFLINE=1
fi

missing_tool() {
  local tool="$1"
  if [ "$VERIFY_STRICT" = "1" ]; then
    echo "FAIL: required tool '$tool' not found in PATH (VERIFY_STRICT=1)" >&2
    exit 1
  else
    echo "WARN: $tool not found; skipped" >&2
  fi
}

cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked --release

if command -v python3 >/dev/null 2>&1; then
  python3 - <<'PY'
import glob
import xml.etree.ElementTree as ET

for path in sorted(glob.glob("assets/*.svg")):
    ET.parse(path)
PY
else
  missing_tool python3
fi

if command -v gitleaks >/dev/null 2>&1; then
  if [ -d ".git" ] || git rev-parse --git-dir >/dev/null 2>&1; then
    gitleaks git --redact --exit-code 1 --no-banner .
  fi
  gitleaks dir --redact --exit-code 1 --no-banner .
else
  missing_tool gitleaks
fi

if command -v cargo-deny >/dev/null 2>&1; then
  if [ "$OFFLINE" = "1" ]; then
    cargo-deny --offline check advisories bans licenses sources
  else
    cargo-deny check advisories bans licenses sources
  fi
else
  missing_tool cargo-deny
fi

if command -v cargo-audit >/dev/null 2>&1; then
  if [ "$OFFLINE" = "1" ]; then
    cargo audit --no-fetch
  else
    cargo audit
  fi
else
  missing_tool cargo-audit
fi

if [ -d "python/tests" ]; then
  PY=""
  if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python3" ]; then
    PY="$VIRTUAL_ENV/bin/python3"
  elif [ -x "$ROOT/.venv/bin/python3" ]; then
    PY="$ROOT/.venv/bin/python3"
  else
    PY="$(command -v python3 || true)"
  fi

  if [ -z "$PY" ] || ! "$PY" -m pytest --version >/dev/null 2>&1; then
    missing_tool pytest
  elif command -v maturin >/dev/null 2>&1; then
    TMP_DIST="$(mktemp -d)"
    trap 'rm -rf "$TMP_DIST"' EXIT
    MATURIN_ARGS=(build --release --locked -i "$PY" -m crates/gguf-surg-py/Cargo.toml --out "$TMP_DIST")
    if [ "$OFFLINE" = "1" ]; then
      MATURIN_ARGS+=(--offline)
    fi
    maturin "${MATURIN_ARGS[@]}"
    if "$PY" -m pip --version >/dev/null 2>&1; then
      "$PY" -m pip install --no-index --no-deps --force-reinstall "$TMP_DIST"/*.whl
    elif command -v uv >/dev/null 2>&1; then
      uv pip install --python "$PY" --offline --no-deps --reinstall "$TMP_DIST"/*.whl
    else
      echo "FAIL: neither pip nor uv available to install built wheel" >&2
      exit 1
    fi
    "$PY" -m pytest -o cache_dir="$TMP_DIST/pytest_cache" python/tests -v
  else
    TMP_DIST="$(mktemp -d)"
    trap 'rm -rf "$TMP_DIST"' EXIT
    CARGO_PY_ARGS=(build --release --locked -p gguf-surg-py --features extension-module)
    if [ "${OFFLINE:-1}" = "1" ]; then
      CARGO_PY_ARGS+=(--offline)
    fi
    cargo "${CARGO_PY_ARGS[@]}"
    TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
    if [ -f "$TARGET_DIR/release/libgguf_surg.so" ]; then
      cp "$TARGET_DIR/release/libgguf_surg.so" "$TMP_DIST/gguf_surg.abi3.so"
    elif [ -f "$TARGET_DIR/release/libgguf_surg.dylib" ]; then
      cp "$TARGET_DIR/release/libgguf_surg.dylib" "$TMP_DIST/gguf_surg.abi3.so"
    else
      echo "FAIL: built gguf-surg-py shared library not found in $TARGET_DIR/release" >&2
      exit 1
    fi
    PYTHONPATH="$TMP_DIST" "$PY" -m pytest -p no:cacheprovider python/tests -v
  fi
fi
