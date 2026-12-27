#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?scratch directory}
root=${RATTLE_DSP:-$HOME/rattle}
flags=(--override_module=rattle="$root/rattle" --override_module=rattle_dsp_proofs="$root/proofs" --jobs=2 --disk_cache="$HOME/.cache/rattle-bazel-disk-cache")
trap 'bazel shutdown' EXIT
python3 "$root/docs/dsp/tools/dup_scan.py" --min 2 --extra "$PWD" >"$d/dup.log" 2>&1
if grep -q "DUPLICATE OF dsp_core" "$d/dup.log"; then exit 1; fi
cp opt/src/lib.rt "$d/original.rt"
trap 'cp "$d/original.rt" opt/src/lib.rt; bazel shutdown' EXIT
sed -i '0,/0x7FFFu16/s//0x7FFEu16/' opt/src/lib.rt
if bazel test "${flags[@]}" --nocache_test_results //opt:tvm_opt_test >"$d/planted.log" 2>&1; then exit 2; fi
grep -q "fp16_to_ordered_key_opt.*has goals" "$d/planted.log"
cp "$d/original.rt" opt/src/lib.rt
trap 'bazel shutdown' EXIT
bazel test "${flags[@]}" --nocache_test_results //base:all //opt:all >"$d/clean.log" 2>&1
bazel build "${flags[@]}" //:tvm_bridge //:libtvm_rattle.so >"$d/bridge.log" 2>&1
objdump -d bazel-bin/libtvm_rattle.so >"$d/asm.txt"
g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Werror -Iinclude -I../3rdparty/tvm-tirx/3rdparty/compiler-rt harness/test_rattle_ffi.cc -Lbazel-bin -Wl,-rpath,"$PWD/bazel-bin" -ltvm_rattle -o "$d/ffi"
"$d/ffi"
