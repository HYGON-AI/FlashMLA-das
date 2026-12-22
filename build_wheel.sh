#!/usr/bin/env bash
# Build the flash_mla wheel. One wheel serves MLA / DSA / MSA 128/128: the pass
# is chosen at runtime from the tensor shapes, not at compile time.
#
#   ./build_wheel.sh            # -> dist/flash_mla-<ver>-cp310-...whl
#   FLASH_MLA_OPT=2 ./build_wheel.sh
set -euo pipefail
cd "$(dirname "$0")"

rm -rf build dist *.egg-info flash_mla.egg-info

FLASH_MLA_OPT="${FLASH_MLA_OPT:-0}" python3 setup.py bdist_wheel

ls -l dist/
