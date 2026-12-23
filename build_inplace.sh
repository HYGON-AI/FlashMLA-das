#!/usr/bin/env bash
# Incremental in-place build for the MSA pass on top of DSA / MLA.
#
# HIP keeps stale .o files when only headers change, so the MSA objects are
# removed explicitly. Set FULL=1 to wipe build/ entirely.
set -euo pipefail
cd "$(dirname "$0")"

rm -f flash_mla/cuda.cpython-3*-x86_64-linux-gnu.so

if [ "${FULL:-0}" = "1" ]; then
    rm -rf build
else
    rm -f build/temp.*/csrc/gfx93/msa/stage{1,2,3}/*.o build/temp.*/csrc/api/*.o
fi

FLASH_MLA_OPT=0 python3 setup.py build_ext --inplace
python3 -c "import flash_mla.cuda as c; print(c.__file__)"
