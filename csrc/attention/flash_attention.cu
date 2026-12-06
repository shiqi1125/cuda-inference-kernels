// Fused attention forward pass in the style of FlashAttention.
//
// softmax(Q K^T * scale) V is computed one tile of keys at a time without
// ever writing the seq_q x seq_k score matrix to global memory. Each warp
// owns a few query rows. For a tile of 32 keys, lane j computes the score
// against key j; the row max and the row sum are warp reductions, and the
// running output is rescaled with the online-softmax update
//
//   m' = max(m, max_j s_j)
//   l' = l * 2^(m - m') + sum_j 2^(s_j - m')
//   o' = o * 2^(m - m') + sum_j 2^(s_j - m') v_j
//
// Scores are kept in the log2 domain so the exponentials are exp2f.
// Each lane holds head_dim / 32 output columns in registers.

#include <cfloat>

#include "../common.cuh"
#include "../ops.h"

namespace ck {
namespace {

template <int HEAD_DIM, int ROWS_PER_WARP, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32)
    flash_fwd_kernel(const half* __restrict__ Q, const half* __restrict__ K,
                     const half* __restrict__ V, half* __restrict__ O, float* __restrict__ lse,
                     int seq_q, int seq_k, float scale_log2, bool causal) {
  constexpr int BR = ROWS_PER_WARP * NWARPS;  // query rows per block
  constexpr int BC = 32;                      // keys per tile, one per lane
  constexpr int DPL = HEAD_DIM / 32;          // output columns per lane
  constexpr int KPAD = 2;                     // makes K rows 33 words apart for d=64

  __shared__ __align__(16) half Qs[BR][HEAD_DIM];
  __shared__ __align__(16) half Ks[BC][HEAD_DIM + KPAD];
  __shared__ __align__(16) half Vs[BC][HEAD_DIM];

  const int bh = blockIdx.y;
  const int q0 = blockIdx.x * BR;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  // with seq_q < seq_k (decoding with a cache), query i may see keys up to
  // i + (seq_k - seq_q).
  const int causal_offset = seq_k - seq_q;

  Q += (size_t)bh * seq_q * HEAD_DIM;
  K += (size_t)bh * seq_k * HEAD_DIM;
  V += (size_t)bh * seq_k * HEAD_DIM;
  O += (size_t)bh * seq_q * HEAD_DIM;

  for (int idx = threadIdx.x; idx < BR * HEAD_DIM / 2; idx += blockDim.x) {
    int r = idx / (HEAD_DIM / 2), c = (idx % (HEAD_DIM / 2)) * 2;
    half2 v = q0 + r < seq_q ? *reinterpret_cast<const half2*>(&Q[(size_t)(q0 + r) * HEAD_DIM + c])
                             : __float2half2_rn(0.f);
    *reinterpret_cast<half2*>(&Qs[r][c]) = v;
  }

  float m[ROWS_PER_WARP], l[ROWS_PER_WARP], o[ROWS_PER_WARP][DPL];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    m[r] = -INFINITY;
    l[r] = 0.f;
#pragma unroll
    for (int d = 0; d < DPL; ++d) o[r][d] = 0.f;
  }

  // causal: tiles entirely above the diagonal are skipped.
  int kv_end = seq_k;
  if (causal) kv_end = min(seq_k, q0 + BR + causal_offset);

  for (int k0 = 0; k0 < kv_end; k0 += BC) {
    __syncthreads();  // previous tile fully consumed (and Q staged on entry)
    for (int idx = threadIdx.x; idx < BC * HEAD_DIM / 2; idx += blockDim.x) {
      int r = idx / (HEAD_DIM / 2), c = (idx % (HEAD_DIM / 2)) * 2;
      half2 kv = __float2half2_rn(0.f), vv = kv;
      if (k0 + r < seq_k) {
        kv = *reinterpret_cast<const half2*>(&K[(size_t)(k0 + r) * HEAD_DIM + c]);
        vv = *reinterpret_cast<const half2*>(&V[(size_t)(k0 + r) * HEAD_DIM + c]);
      }
      *reinterpret_cast<half2*>(&Ks[r][c]) = kv;
      *reinterpret_cast<half2*>(&Vs[r][c]) = vv;
    }
    __syncthreads();

#pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
      const int row = warp * ROWS_PER_WARP + rr;
      const int qi = q0 + row;
      const int kj = k0 + lane;

      // score of this row against key kj; Q reads broadcast, K reads hit
      // 32 different banks thanks to the padding.
      const half2* qrow = reinterpret_cast<const half2*>(&Qs[row][0]);
      const half2* krow = reinterpret_cast<const half2*>(&Ks[lane][0]);
      float s = 0.f;
#pragma unroll
      for (int c = 0; c < HEAD_DIM / 2; ++c) {
        float2 qf = __half22float2(qrow[c]);
        float2 kf = __half22float2(krow[c]);
        s += qf.x * kf.x + qf.y * kf.y;
      }
      s *= scale_log2;
      if (kj >= seq_k || (causal && kj > qi + causal_offset)) s = -INFINITY;

      const float m_new = fmaxf(m[rr], warp_reduce_max(s));
      // a row with every key masked so far keeps m = -inf; avoid inf - inf.
      const float p = m_new == -INFINITY ? 0.f : exp2f(s - m_new);
      const float corr = m[rr] == -INFINITY ? 0.f : exp2f(m[rr] - m_new);
      l[rr] = l[rr] * corr + warp_reduce_sum(p);
#pragma unroll
      for (int d = 0; d < DPL; ++d) o[rr][d] *= corr;

#pragma unroll 8
      for (int j = 0; j < BC; ++j) {
        const float pj = __shfl_sync(kFullMask, p, j);
        const half* vrow = &Vs[j][lane * DPL];
#pragma unroll
        for (int d = 0; d < DPL; ++d) o[rr][d] += pj * __half2float(vrow[d]);
      }
      m[rr] = m_new;
    }
  }

#pragma unroll
  for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
    const int qi = q0 + warp * ROWS_PER_WARP + rr;
    if (qi >= seq_q) continue;
    const float inv = l[rr] > 0.f ? 1.f / l[rr] : 0.f;
    half* out = &O[(size_t)qi * HEAD_DIM + lane * DPL];
#pragma unroll
    for (int d = 0; d < DPL; ++d) out[d] = __float2half(o[rr][d] * inv);
    if (lse != nullptr && lane == 0) {
      // back from log2 units: lse = m * ln 2 + ln l
      lse[(size_t)bh * seq_q + qi] =
          l[rr] > 0.f ? m[rr] * 0.69314718056f + logf(l[rr]) : -INFINITY;
    }
  }
}

template <int HEAD_DIM, int ROWS_PER_WARP, int NWARPS>
void launch(const half* Q, const half* K, const half* V, half* O, float* lse, int batch_heads,
            int seq_q, int seq_k, float scale, bool causal, cudaStream_t stream) {
  constexpr int BR = ROWS_PER_WARP * NWARPS;
  dim3 grid(ceil_div(seq_q, BR), batch_heads);
  const float scale_log2 = scale * 1.44269504089f;  // log2(e)
  flash_fwd_kernel<HEAD_DIM, ROWS_PER_WARP, NWARPS>
      <<<grid, NWARPS * 32, 0, stream>>>(Q, K, V, O, lse, seq_q, seq_k, scale_log2, causal);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void flash_attention_fwd(const half* Q, const half* K, const half* V, half* O, float* lse,
                         int batch_heads, int seq_q, int seq_k, int head_dim, float scale,
                         bool causal, cudaStream_t stream) {
  switch (head_dim) {
    case 64:
      launch<64, 4, 4>(Q, K, V, O, lse, batch_heads, seq_q, seq_k, scale, causal, stream);
      break;
    case 128:
      launch<128, 2, 4>(Q, K, V, O, lse, batch_heads, seq_q, seq_k, scale, causal, stream);
      break;
    default:
      std::fprintf(stderr, "flash_attention_fwd: head_dim %d not supported\n", head_dim);
      std::abort();
  }
}

}  // namespace ck
