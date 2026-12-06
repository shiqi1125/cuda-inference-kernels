// FP16 GEMM on Tensor Cores with the WMMA API.
//
// Block tile 128 x 128 x 32, 8 warps arranged 2 x 4. Each warp owns a
// 64 x 32 slice of C as 4 x 2 accumulator fragments (16 x 16, FP32).
// Tiles of A and B are double-buffered in shared memory and filled with
// cp.async, so the copy of tile k+1 overlaps the MMAs on tile k. Rows in
// shared memory are padded by 8 halves to keep fragment loads free of
// bank conflicts.

#include <mma.h>

#include "../common.cuh"
#include "../ops.h"

namespace ck {
namespace {

using namespace nvcuda;

constexpr int BM = 128, BN = 128, BK = 32;
constexpr int WARPS_M = 2, WARPS_N = 4;
constexpr int WM = BM / WARPS_M;  // 64
constexpr int WN = BN / WARPS_N;  // 32
constexpr int FM = WM / 16;       // 4 fragments down
constexpr int FN = WN / 16;       // 2 fragments across
constexpr int THREADS = WARPS_M * WARPS_N * 32;
constexpr int APAD = 8, BPAD = 8;
constexpr int STAGES = 2;

struct TileSmem {
  half A[STAGES][BM][BK + APAD];
  half B[STAGES][BK][BN + BPAD];
};
static_assert(sizeof(TileSmem) <= 48 * 1024, "fits in static shared memory");
static_assert(WARPS_M * WARPS_N * 16 * 16 * sizeof(float) <= sizeof(TileSmem),
              "epilogue staging reuses the tile buffers");

__device__ __forceinline__ void load_tiles(TileSmem& s, int stage, const half* A, const half* B,
                                           int N, int K, int blockRow, int blockCol, int k0) {
  // A: BM x BK halves = 512 chunks of 8 halves, 2 per thread.
#pragma unroll
  for (int i = 0; i < (BM * BK / 8) / THREADS; ++i) {
    int chunk = threadIdx.x + i * THREADS;
    int r = chunk / (BK / 8);
    int c = (chunk % (BK / 8)) * 8;
    cp_async_16(&s.A[stage][r][c], &A[(size_t)(blockRow + r) * K + k0 + c]);
  }
  // B: BK x BN halves = 512 chunks, 2 per thread.
#pragma unroll
  for (int i = 0; i < (BK * BN / 8) / THREADS; ++i) {
    int chunk = threadIdx.x + i * THREADS;
    int r = chunk / (BN / 8);
    int c = (chunk % (BN / 8)) * 8;
    cp_async_16(&s.B[stage][r][c], &B[(size_t)(k0 + r) * N + blockCol + c]);
  }
  cp_async_commit();
}

__global__ void __launch_bounds__(THREADS)
    wmma_gemm_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
                     int M, int N, int K, float alpha, float beta) {
  __shared__ __align__(128) unsigned char smem_raw[sizeof(TileSmem)];
  TileSmem& s = *reinterpret_cast<TileSmem*>(smem_raw);

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int warpRow = warp / WARPS_N;
  const int warpCol = warp % WARPS_N;
  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.f);

  const int numTiles = K / BK;
  load_tiles(s, 0, A, B, N, K, blockRow, blockCol, 0);

  for (int t = 0; t < numTiles; ++t) {
    const int stage = t & 1;
    if (t + 1 < numTiles) {
      // prefetch the next tile into the other buffer, then wait for this one.
      load_tiles(s, stage ^ 1, A, B, N, K, blockRow, blockCol, (t + 1) * BK);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[FM];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[FN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(a[i], &s.A[stage][warpRow * WM + i * 16][kk], BK + APAD);
#pragma unroll
      for (int j = 0; j < FN; ++j)
        wmma::load_matrix_sync(b[j], &s.B[stage][kk][warpCol * WN + j * 16], BN + BPAD);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    // everyone is done with this stage before it is refilled.
    __syncthreads();
  }

  // Epilogue: stage each fragment through shared memory to apply
  // alpha/beta and convert to FP16.
  float* buf = reinterpret_cast<float*>(smem_raw) + warp * 16 * 16;
#pragma unroll
  for (int i = 0; i < FM; ++i) {
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      wmma::store_matrix_sync(buf, acc[i][j], 16, wmma::mem_row_major);
      __syncwarp();
      const int r0 = blockRow + warpRow * WM + i * 16;
      const int c0 = blockCol + warpCol * WN + j * 16;
      for (int e = lane; e < 16 * 16; e += 32) {
        half* dst = &C[(size_t)(r0 + e / 16) * N + c0 + e % 16];
        float v = alpha * buf[e];
        if (beta != 0.f) v += beta * __half2float(*dst);
        *dst = __float2half(v);
      }
      __syncwarp();
    }
  }
}

}  // namespace

bool gemm_wmma_supported(int M, int N, int K) {
  return M % BM == 0 && N % BN == 0 && K % BK == 0;
}

void gemm_wmma(const half* A, const half* B, half* C, int M, int N, int K, float alpha,
               float beta, cudaStream_t stream) {
  if (!gemm_wmma_supported(M, N, K)) {
    std::fprintf(stderr, "gemm_wmma: %dx%dx%d is not a multiple of %dx%dx%d\n", M, N, K, BM, BN,
                 BK);
    std::abort();
  }
  dim3 grid(N / BN, M / BM);
  wmma_gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C, M, N, K, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ck
