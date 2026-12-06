// FP32 SGEMM kernels, from a direct translation of the definition to a
// register-blocked kernel. Row-major: C = alpha * A @ B + beta * C.

#include "../common.cuh"
#include "../ops.h"

namespace ck {
namespace {

// One thread per output element. Consecutive threads in x walk along a
// row of C so loads of B and stores of C are coalesced.
__global__ void naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                             float* __restrict__ C, int M, int N, int K, float alpha,
                             float beta) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
  C[row * N + col] = alpha * acc + beta * C[row * N + col];
}

// Shared-memory tiling: each block stages a TILE x TILE slice of A and B
// so every global element is read once per block instead of once per
// thread.
template <int TILE>
__global__ void smem_kernel(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int M, int N, int K, float alpha,
                            float beta) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE + 1];  // +1 avoids bank conflicts on column reads

  int tx = threadIdx.x, ty = threadIdx.y;
  int row = blockIdx.y * TILE + ty;
  int col = blockIdx.x * TILE + tx;
  float acc = 0.f;

  for (int k0 = 0; k0 < K; k0 += TILE) {
    As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = alpha * acc + beta * C[row * N + col];
}

// Register blocking. A block computes a BM x BN tile of C with
// (BM*BN)/(TM*TN) threads; each thread owns a TM x TN sub-tile held in
// registers. A is stored transposed in shared memory so the inner loop
// reads TM consecutive values of a column. Global loads and C stores are
// 128-bit.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
    regblock_kernel(const float* __restrict__ A, const float* __restrict__ B,
                    float* __restrict__ C, int M, int N, int K, float alpha, float beta) {
  constexpr int kThreads = (BM * BN) / (TM * TN);
  static_assert(BM * BK == 4 * kThreads, "one float4 of A per thread");
  static_assert(BK * BN == 4 * kThreads, "one float4 of B per thread");

  __shared__ float As[BK * BM];
  __shared__ float Bs[BK * BN];

  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  const int aRow = threadIdx.x / (BK / 4);
  const int aCol = threadIdx.x % (BK / 4);
  const int bRow = threadIdx.x / (BN / 4);
  const int bCol = threadIdx.x % (BN / 4);

  float acc[TM * TN] = {0.f};
  float regM[TM];
  float regN[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    float4 a = reinterpret_cast<const float4*>(&A[aRow * K + aCol * 4])[0];
    As[(aCol * 4 + 0) * BM + aRow] = a.x;
    As[(aCol * 4 + 1) * BM + aRow] = a.y;
    As[(aCol * 4 + 2) * BM + aRow] = a.z;
    As[(aCol * 4 + 3) * BM + aRow] = a.w;
    reinterpret_cast<float4*>(&Bs[bRow * BN + bCol * 4])[0] =
        reinterpret_cast<const float4*>(&B[bRow * N + bCol * 4])[0];
    __syncthreads();

    A += BK;
    B += BK * N;

#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; ++i) regM[i] = As[k * BM + threadRow * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) regN[j] = Bs[k * BN + threadCol * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += regM[i] * regN[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; j += 4) {
      float4* dst = reinterpret_cast<float4*>(&C[(threadRow * TM + i) * N + threadCol * TN + j]);
      float4 c = *dst;
      c.x = alpha * acc[i * TN + j + 0] + beta * c.x;
      c.y = alpha * acc[i * TN + j + 1] + beta * c.y;
      c.z = alpha * acc[i * TN + j + 2] + beta * c.z;
      c.w = alpha * acc[i * TN + j + 3] + beta * c.w;
      *dst = c;
    }
  }
}

constexpr int kBM = 128, kBN = 128, kBK = 8, kTM = 8, kTN = 8;

}  // namespace

void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K, float alpha,
                float beta, cudaStream_t stream) {
  dim3 block(32, 8);
  dim3 grid(ceil_div(N, block.x), ceil_div(M, block.y));
  naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

void gemm_smem(const float* A, const float* B, float* C, int M, int N, int K, float alpha,
               float beta, cudaStream_t stream) {
  constexpr int T = 32;
  dim3 block(T, T);
  dim3 grid(ceil_div(N, T), ceil_div(M, T));
  smem_kernel<T><<<grid, block, 0, stream>>>(A, B, C, M, N, K, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

bool gemm_regblock_supported(int M, int N, int K) {
  return M % kBM == 0 && N % kBN == 0 && K % kBK == 0;
}

void gemm_regblock(const float* A, const float* B, float* C, int M, int N, int K, float alpha,
                   float beta, cudaStream_t stream) {
  if (!gemm_regblock_supported(M, N, K)) {
    gemm_smem(A, B, C, M, N, K, alpha, beta, stream);
    return;
  }
  dim3 block((kBM * kBN) / (kTM * kTN));
  dim3 grid(N / kBN, M / kBM);
  regblock_kernel<kBM, kBN, kBK, kTM, kTN><<<grid, block, 0, stream>>>(A, B, C, M, N, K, alpha,
                                                                       beta);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ck
