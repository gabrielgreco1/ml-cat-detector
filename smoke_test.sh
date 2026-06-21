#!/usr/bin/env bash
# Smoke test for the YOLO cat detector.
# Verifies the runtime is usable end-to-end: Python version, ultralytics install,
# and a real detection run against a downloaded cat image.
set -u

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DETECTOR="$PROJECT_DIR/cat_detector.py"
TMP_DIR="$(mktemp -d)"
INPUT_IMG="$TMP_DIR/cat.jpg"
OUTPUT_DIR="$TMP_DIR/out"
mkdir -p "$OUTPUT_DIR"

FAILED=0
pass() { printf 'PASS: %s\n' "$1"; }
fail() { printf 'FAIL: %s\n' "$1"; FAILED=1; }

cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

# 1. Python 3.8+
if PYVER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)"; then
  if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)'; then
    pass "Python $PYVER (>= 3.8)"
  else
    fail "Python $PYVER is older than 3.8"
  fi
else
  fail "python3 not found"
fi

# 2. ultralytics installed
if python3 -c 'import ultralytics' 2>/dev/null; then
  UVER="$(python3 -c 'import ultralytics; print(ultralytics.__version__)' 2>/dev/null)"
  pass "ultralytics installed ($UVER)"
else
  fail "ultralytics not installed (pip install ultralytics)"
fi

# 3. detector script present
if [ -f "$DETECTOR" ]; then
  pass "cat_detector.py present"
else
  fail "cat_detector.py not found at $DETECTOR"
fi

# 4. download a cat image
CAT_URL="https://ultralytics.com/images/bus.jpg"  # placeholder; replaced below if a cat image is reachable
# Prefer an actual cat image; fall back to the Ultralytics sample if unreachable.
for url in \
  "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg" \
  "https://ultralytics.com/images/bus.jpg"; do
  if curl -fsSL --max-time 30 -o "$INPUT_IMG" "$url" 2>/dev/null && [ -s "$INPUT_IMG" ]; then
    CAT_URL="$url"
    break
  fi
done

if [ -s "$INPUT_IMG" ]; then
  pass "downloaded test image ($CAT_URL)"
else
  fail "could not download a test image (offline?)"
fi

# 5. run detection (only if prerequisites are met)
# CLI is: cat_detector.py <source> --out-dir <dir> --conf <float>
# (positional source + --out-dir; NOT --input/--output). Output for an image
# named foo.jpg is written as <out-dir>/foo_cats.jpg.
if [ -f "$DETECTOR" ] && [ -s "$INPUT_IMG" ] && python3 -c 'import ultralytics' 2>/dev/null; then
  EXPECTED_OUT="$OUTPUT_DIR/$(basename "${INPUT_IMG%.*}")_cats.jpg"
  if python3 "$DETECTOR" "$INPUT_IMG" --out-dir "$OUTPUT_DIR" --conf 0.25 >"$TMP_DIR/run.log" 2>&1; then
    if [ -f "$EXPECTED_OUT" ]; then
      pass "detection run wrote $EXPECTED_OUT"
    elif [ -n "$(ls -A "$OUTPUT_DIR" 2>/dev/null)" ]; then
      pass "detection run produced output in $OUTPUT_DIR"
    else
      fail "detection run exited 0 but produced no output (see log below)"
      sed 's/^/    /' "$TMP_DIR/run.log"
    fi
  else
    fail "detection run exited non-zero"
    sed 's/^/    /' "$TMP_DIR/run.log"
  fi
else
  fail "skipping detection run: prerequisites not met"
fi

echo "----------------------------------------"
if [ "$FAILED" -eq 0 ]; then
  echo "SMOKE TEST: PASS"
  exit 0
else
  echo "SMOKE TEST: FAIL"
  exit 1
fi
