# cuda-inference-kernels

Hand-written CUDA kernels for the two operations that dominate transformer
inference, matrix multiplication and attention, with PyTorch bindings,
benchmarks against cuBLAS and PyTorch, Nsight profiling scripts, and a
TensorRT FP16/INT8 deployment pipeline for a Vision Transformer.

## What's inside

### GEMM (`csrc/gemm/`)
A sequence of SGEMM/HGEMM kernels, each adding one optimization:

| kernel | precision | technique |
|---|---|---|
| `naive` | FP32 | one thread per output, coalesced along rows of C |
| `smem` | FP32 | 32×32 shared-memory tiles, padded to avoid bank conflicts |
| `regblock` | FP32 | 128×128×8 block tile; each thread computes an 8×8 sub-tile in registers; A stored transposed in shared memory; 128-bit vectorized loads and stores |
| `wmma` | FP16 → FP32 accumulate | Tensor Cores through the WMMA API; 128×128×32 block tile, 8 warps each owning a 64×32 slice of C; double-buffered shared memory filled with `cp.async` so loads of the next tile overlap the MMAs of the current one; padded rows for conflict-free fragment loads |

All kernels support `C = alpha·A·B + beta·C` on row-major matrices. The
register-blocked kernel falls back to the tiled kernel for shapes it cannot
tile, and `matmul_fp16` pads arbitrary shapes for the Tensor Core path.

### Fused attention (`csrc/attention/`)
A FlashAttention-style forward pass that computes `softmax(QKᵀ·scale)·V`
without writing the `N×N` score matrix to global memory:

- K/V are streamed through shared memory in tiles of 32 keys, and each warp
  owns a set of query rows;
- lane *j* scores key *j*; the row max and row sum are warp-shuffle reductions;
- **online softmax**: the running max, the normalizer and the output
  accumulator are rescaled as each new tile arrives, all in registers;
- scores are kept in the log2 domain so the exponentials map to `exp2f`;
- causal masking skips tiles above the diagonal entirely, and also works for
  `seq_q < seq_k` (decoding against a KV cache);
- FP16 inputs and outputs, FP32 accumulation; head dims 64 and 128;
  optionally returns the per-row log-sum-exp.

### PyTorch extension (`cuda_kernels/`)
```python
import torch, cuda_kernels as ck

c = ck.gemm(a, b, variant="regblock")        # float32
c = ck.matmul_fp16(a16, b16)                 # Tensor Cores, any shape
o = ck.flash_attention(q, k, v, causal=True) # [B, H, N, D] float16
o, lse = ck.flash_attention(q, k, v, return_lse=True)
```

### Benchmarks and profiling
- `bench/bench_gemm.cu`: standalone C++ benchmark. For each size it checks
  every kernel against cuBLAS (`cublasSgemm` / `cublasGemmEx` with Tensor
  Cores), then reports time, TFLOP/s and percentage of cuBLAS.
- `bench/bench_attention.py`: compares the fused kernel with unfused PyTorch
  attention (two matmuls plus softmax) and `scaled_dot_product_attention`
  across sequence lengths.
- `scripts/profile.sh`: Nsight Systems timeline plus a full Nsight Compute
  report for the custom kernels, with source correlation (`-lineinfo`).
- `scripts/ncu_summary.py`: pulls the metrics used while tuning (occupancy,
  SM/DRAM throughput, shared-memory bank conflicts, global load efficiency,
  registers per thread) out of a report.

### TensorRT deployment (`trt/`)
An end-to-end pipeline for `vit_base_patch16_224` from timm:

1. `export_onnx.py`: export to ONNX (opset 17) with a dynamic batch axis,
   with an optional ONNX Runtime check against PyTorch.
2. `build_engine.py`: build FP16 or INT8 engines with an optimization profile
   for batch sizes 1–64. INT8 uses entropy calibration (`calibrator.py`) over
   a sample of real images, with a cached calibration table. FP16 stays enabled
   so layers that quantize poorly can fall back to it.
3. `benchmark.py`: images/s for PyTorch eager vs. each engine at several
   batch sizes.
4. `eval_accuracy.py`: top-1/top-5 on an ImageNet-style validation folder for
   PyTorch and each engine, with the accuracy delta against the FP32 baseline.

## Layout

```
csrc/
  common.cuh            error checking, warp reductions, cp.async helpers
  ops.h                 kernel entry points
  gemm/gemm_fp32.cu     naive, shared-memory and register-blocked SGEMM
  gemm/gemm_wmma.cu     Tensor Core HGEMM
  attention/flash_attention.cu
  bindings.cpp          PyTorch bindings
cuda_kernels/           Python package (wrappers, padding, reference attention)
bench/                  GEMM and attention benchmarks
tests/                  pytest suites against cuBLAS / PyTorch
scripts/                Nsight Systems / Nsight Compute helpers
trt/                    ONNX export, INT8 calibration, engine build, evaluation
```

## Getting started

Requirements: an NVIDIA GPU with compute capability 8.0 or newer (the FP32
kernels run on older GPUs too), CUDA 12, PyTorch 2.x.

```sh
pip install -r requirements.txt
pip install -e . --no-build-isolation      # builds cuda_kernels._C
pytest -q                                  # correctness vs cuBLAS / PyTorch
```

Benchmarks:

```sh
cmake -S . -B build && cmake --build build -j
./build/bench_gemm --sizes 1024,2048,4096
python bench/bench_attention.py --seq 512 1024 2048 4096
python bench/bench_attention.py --seq 4096 --causal
```

Profiling:

```sh
scripts/profile.sh gemm
python scripts/ncu_summary.py profiles/gemm_kernels.ncu-rep
```

TensorRT:

```sh
python trt/export_onnx.py --out models/vit_b16.onnx --check-ort
python trt/build_engine.py models/vit_b16.onnx --fp16 -o models/vit_b16_fp16.engine
python trt/build_engine.py models/vit_b16.onnx --fp16 --int8 \
    --calib-dir data/calib -o models/vit_b16_int8.engine
python trt/benchmark.py --engines models/vit_b16_fp16.engine models/vit_b16_int8.engine
python trt/eval_accuracy.py --val-dir data/imagenet/val \
    --engines models/vit_b16_fp16.engine models/vit_b16_int8.engine
```

Set `TORCH_CUDA_ARCH_LIST` (for example `"8.0;8.6;8.9"`) to control which
architectures the extension is compiled for.

## Tests

`tests/test_gemm.py` checks every GEMM variant against cuBLAS on aligned and
odd shapes, including the padded FP16 path and the input validation.
`tests/test_attention.py` checks the fused kernel against unfused attention and
PyTorch SDPA for both head dims, causal and non-causal, short and long sequences,
cross-attention lengths, custom scales and the returned log-sum-exp. The tests
are skipped on machines without a GPU.

CI compiles all kernels and the benchmark for sm_80/86/89 in the
`nvidia/cuda` container and lints the Python code.
