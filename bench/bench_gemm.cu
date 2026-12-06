// Standalone GEMM benchmark against cuBLAS.
//
//   bench_gemm [--sizes 1024,2048,4096] [--iters 50]
//
// For every size it checks each kernel against cuBLAS, then reports time,
// TFLOP/s and throughput relative to cuBLAS for the same precision.

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"
#include "ops.h"

#define CUBLAS_CHECK(expr)                                                       \
  do {                                                                           \
    cublasStatus_t st_ = (expr);                                                 \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                          \
      std::fprintf(stderr, "%s:%d: cuBLAS error %d\n", __FILE__, __LINE__, st_); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

namespace {

struct Options {
  std::vector<int> sizes{1024, 2048, 4096};
  int iters = 50;
  int warmup = 5;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) {
      o.iters = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--sizes") && i + 1 < argc) {
      o.sizes.clear();
      std::string s = argv[++i];
      size_t pos = 0;
      while (pos < s.size()) {
        size_t next = s.find(',', pos);
        if (next == std::string::npos) next = s.size();
        o.sizes.push_back(std::stoi(s.substr(pos, next - pos)));
        pos = next + 1;
      }
    } else {
      std::fprintf(stderr, "usage: %s [--sizes a,b,c] [--iters n]\n", argv[0]);
      std::exit(1);
    }
  }
  return o;
}

// Average milliseconds per call of fn, timed with CUDA events.
float time_ms(const std::function<void()>& fn, const Options& o) {
  for (int i = 0; i < o.warmup; ++i) fn();
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < o.iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return ms / o.iters;
}

template <typename T>
std::vector<float> to_host(const T* dev, size_t n) {
  std::vector<T> tmp(n);
  CUDA_CHECK(cudaMemcpy(tmp.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost));
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    if constexpr (std::is_same_v<T, half>)
      out[i] = __half2float(tmp[i]);
    else
      out[i] = tmp[i];
  }
  return out;
}

// Max |x - ref| / (|ref| + 1) over all elements.
float max_rel_err(const std::vector<float>& x, const std::vector<float>& ref) {
  float err = 0.f;
  for (size_t i = 0; i < x.size(); ++i)
    err = std::max(err, std::fabs(x[i] - ref[i]) / (std::fabs(ref[i]) + 1.f));
  return err;
}

void report(const char* name, int n, float ms, float ref_ms, float err) {
  double tflops = 2.0 * n * n * n / (ms * 1e-3) / 1e12;
  std::printf("  %-10s %9.3f ms %8.2f TFLOP/s %7.1f%% of cuBLAS   max rel err %.2e\n", name, ms,
              tflops, 100.0 * ref_ms / ms, err);
}

}  // namespace

int main(int argc, char** argv) {
  Options opt = parse(argc, argv);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  std::mt19937 rng(0);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);

  for (int n : opt.sizes) {
    const size_t elems = static_cast<size_t>(n) * n;
    std::vector<float> hA(elems), hB(elems);
    for (auto& x : hA) x = dist(rng);
    for (auto& x : hB) x = dist(rng);
    std::vector<half> hA16(elems), hB16(elems);
    for (size_t i = 0; i < elems; ++i) {
      hA16[i] = __float2half(hA[i]);
      hB16[i] = __float2half(hB[i]);
    }

    float *A, *B, *C, *Cref;
    half *A16, *B16, *C16, *Cref16;
    CUDA_CHECK(cudaMalloc(&A, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&C, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&Cref, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&A16, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&B16, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&C16, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&Cref16, elems * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(A, hA.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B, hB.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(A16, hA16.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B16, hB16.data(), elems * sizeof(half), cudaMemcpyHostToDevice));

    const float one = 1.f, zero = 0.f;
    // cuBLAS is column-major: computing C^T = B^T A^T gives row-major C.
    auto sgemm = [&] {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero,
                               Cref, n));
    };
    auto hgemm = [&] {
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B16, CUDA_R_16F,
                                n, A16, CUDA_R_16F, n, &zero, Cref16, CUDA_R_16F, n,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };

    std::printf("\nM = N = K = %d\n", n);
    float sgemm_ms = time_ms(sgemm, opt);
    auto ref32 = to_host(Cref, elems);
    report("cublasS", n, sgemm_ms, sgemm_ms, 0.f);

    struct Fp32Kernel {
      const char* name;
      void (*fn)(const float*, const float*, float*, int, int, int, float, float, cudaStream_t);
    };
    const Fp32Kernel fp32[] = {
        {"naive", ck::gemm_naive}, {"smem", ck::gemm_smem}, {"regblock", ck::gemm_regblock}};
    for (const auto& k : fp32) {
      // the naive kernel is too slow to be worth timing at large sizes.
      if (k.fn == ck::gemm_naive && n > 2048) continue;
      CUDA_CHECK(cudaMemset(C, 0, elems * sizeof(float)));
      k.fn(A, B, C, n, n, n, 1.f, 0.f, nullptr);
      float err = max_rel_err(to_host(C, elems), ref32);
      float ms = time_ms([&] { k.fn(A, B, C, n, n, n, 1.f, 0.f, nullptr); }, opt);
      report(k.name, n, ms, sgemm_ms, err);
    }

    float hgemm_ms = time_ms(hgemm, opt);
    auto ref16 = to_host(Cref16, elems);
    report("cublasH", n, hgemm_ms, hgemm_ms, 0.f);
    if (ck::gemm_wmma_supported(n, n, n)) {
      ck::gemm_wmma(A16, B16, C16, n, n, n, 1.f, 0.f, nullptr);
      float err = max_rel_err(to_host(C16, elems), ref16);
      float ms = time_ms([&] { ck::gemm_wmma(A16, B16, C16, n, n, n, 1.f, 0.f, nullptr); }, opt);
      report("wmma", n, ms, hgemm_ms, err);
    }

    for (void* p : {(void*)A, (void*)B, (void*)C, (void*)Cref, (void*)A16, (void*)B16,
                    (void*)C16, (void*)Cref16})
      CUDA_CHECK(cudaFree(p));
  }
  CUBLAS_CHECK(cublasDestroy(handle));
  return 0;
}
