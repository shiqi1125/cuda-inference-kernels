// PyTorch bindings for the custom kernels.

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cmath>
#include <string>

#include "ops.h"

namespace {

void check_input(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

const half* as_half(const torch::Tensor& t) {
  return reinterpret_cast<const half*>(t.data_ptr<at::Half>());
}
half* as_half(torch::Tensor& t) { return reinterpret_cast<half*>(t.data_ptr<at::Half>()); }

// C = A @ B with one of the hand-written kernels.
//   naive, smem, regblock: FP32
//   wmma: FP16 inputs and output, FP32 accumulation, Tensor Cores
torch::Tensor gemm(torch::Tensor a, torch::Tensor b, const std::string& variant) {
  check_input(a, "a");
  check_input(b, "b");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "gemm expects 2-D tensors");
  TORCH_CHECK(a.size(1) == b.size(0), "inner dimensions differ: ", a.sizes(), " @ ", b.sizes());
  const int M = a.size(0), K = a.size(1), N = b.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();

  if (variant == "wmma") {
    TORCH_CHECK(a.scalar_type() == torch::kHalf && b.scalar_type() == torch::kHalf,
                "wmma expects float16 inputs");
    TORCH_CHECK(ck::gemm_wmma_supported(M, N, K),
                "wmma needs M, N multiples of 128 and K a multiple of 32");
    auto c = torch::empty({M, N}, a.options());
    ck::gemm_wmma(as_half(a), as_half(b), as_half(c), M, N, K, 1.f, 0.f, stream);
    return c;
  }

  TORCH_CHECK(a.scalar_type() == torch::kFloat && b.scalar_type() == torch::kFloat,
              variant, " expects float32 inputs");
  auto c = torch::zeros({M, N}, a.options());
  const float* pa = a.data_ptr<float>();
  const float* pb = b.data_ptr<float>();
  float* pc = c.data_ptr<float>();
  if (variant == "naive") {
    ck::gemm_naive(pa, pb, pc, M, N, K, 1.f, 0.f, stream);
  } else if (variant == "smem") {
    ck::gemm_smem(pa, pb, pc, M, N, K, 1.f, 0.f, stream);
  } else if (variant == "regblock") {
    ck::gemm_regblock(pa, pb, pc, M, N, K, 1.f, 0.f, stream);
  } else {
    TORCH_CHECK(false, "unknown gemm variant: ", variant);
  }
  return c;
}

// Fused attention forward. q: [B, H, Nq, D], k/v: [B, H, Nk, D], FP16.
// Returns (out [B, H, Nq, D], lse [B, H, Nq] in FP32).
std::vector<torch::Tensor> flash_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                           bool causal, double scale) {
  check_input(q, "q");
  check_input(k, "k");
  check_input(v, "v");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "expected [B, H, N, D] tensors");
  TORCH_CHECK(q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf &&
                  v.scalar_type() == torch::kHalf,
              "flash_attention expects float16 inputs");
  TORCH_CHECK(k.sizes() == v.sizes(), "k and v must have the same shape");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1) && q.size(3) == k.size(3),
              "q and k disagree on batch, heads or head_dim");
  const int B = q.size(0), H = q.size(1), Nq = q.size(2), Nk = k.size(2), D = q.size(3);
  TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
  TORCH_CHECK(!causal || Nq <= Nk, "causal attention needs seq_q <= seq_k");

  if (scale <= 0) scale = 1.0 / std::sqrt(static_cast<double>(D));
  auto out = torch::empty_like(q);
  auto lse = torch::empty({B, H, Nq}, q.options().dtype(torch::kFloat));
  ck::flash_attention_fwd(as_half(q), as_half(k), as_half(v), as_half(out), lse.data_ptr<float>(),
                          B * H, Nq, Nk, D, static_cast<float>(scale), causal,
                          at::cuda::getCurrentCUDAStream());
  return {out, lse};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &gemm, "Matrix multiply with a custom kernel", py::arg("a"), py::arg("b"),
        py::arg("variant") = "regblock");
  m.def("flash_attention", &flash_attention, "Fused attention forward", py::arg("q"),
        py::arg("k"), py::arg("v"), py::arg("causal") = false, py::arg("scale") = -1.0);
}
