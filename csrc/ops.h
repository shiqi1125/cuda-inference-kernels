#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// All matrices are row-major. GEMM computes C = alpha * A @ B + beta * C
// with A: M x K, B: K x N, C: M x N.

namespace ck {

// FP32 kernels, from simplest to fastest.
void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K,
                float alpha, float beta, cudaStream_t stream);
void gemm_smem(const float* A, const float* B, float* C, int M, int N, int K,
               float alpha, float beta, cudaStream_t stream);
// Register-blocked, vectorized. Needs M, N % 128 == 0 and K % 8 == 0.
void gemm_regblock(const float* A, const float* B, float* C, int M, int N, int K,
                   float alpha, float beta, cudaStream_t stream);
bool gemm_regblock_supported(int M, int N, int K);

// FP16 Tensor Core kernel (WMMA, FP32 accumulation).
// Needs M, N % 128 == 0 and K % 32 == 0.
void gemm_wmma(const half* A, const half* B, half* C, int M, int N, int K,
               float alpha, float beta, cudaStream_t stream);
bool gemm_wmma_supported(int M, int N, int K);

// Fused attention forward pass.
// Q, K, V, O: [batch * heads, seq, head_dim] contiguous, FP16.
// head_dim must be 64 or 128. lse (optional) receives the per-row
// log-sum-exp in FP32, [batch * heads, seq].
void flash_attention_fwd(const half* Q, const half* K, const half* V, half* O,
                         float* lse, int batch_heads, int seq_q, int seq_k,
                         int head_dim, float scale, bool causal, cudaStream_t stream);

}  // namespace ck
