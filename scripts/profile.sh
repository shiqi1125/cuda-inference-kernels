#!/usr/bin/env bash
# Profile the kernels with Nsight Systems (timeline) and Nsight Compute
# (per-kernel metrics). Reports go to ./profiles.
#
#   scripts/profile.sh gemm        # bench_gemm at 4096
#   scripts/profile.sh attention   # fused attention at 4K tokens
set -euo pipefail

target=${1:-gemm}
out=profiles
mkdir -p "$out"

case "$target" in
  gemm)
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build build -j >/dev/null
    nsys profile -o "$out/gemm_timeline" --force-overwrite true \
      build/bench_gemm --sizes 4096 --iters 10
    # Full section set for our kernels only; one launch each is enough.
    ncu --set full --target-processes all \
      --kernel-name regex:'regblock_kernel|wmma_gemm_kernel' --launch-count 2 \
      --import-source yes -o "$out/gemm_kernels" -f \
      build/bench_gemm --sizes 4096 --iters 1
    ;;
  attention)
    nsys profile -o "$out/attention_timeline" --force-overwrite true \
      python bench/bench_attention.py --seq 4096
    ncu --set full --kernel-name regex:flash_fwd_kernel --launch-count 1 \
      --import-source yes -o "$out/attention_kernel" -f \
      python bench/bench_attention.py --seq 4096
    ;;
  *)
    echo "usage: $0 {gemm|attention}" >&2
    exit 1
    ;;
esac

echo "open with: ncu-ui $out/*.ncu-rep   nsys-ui $out/*.nsys-rep"
