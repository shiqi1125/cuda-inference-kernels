import pytest
import torch

from conftest import requires_cuda

pytestmark = requires_cuda

ck = pytest.importorskip("cuda_kernels")

FP32_VARIANTS = ["naive", "smem", "regblock"]


def _cublas(a, b):
    # torch.matmul dispatches to cuBLAS; disable TF32 so FP32 is exact FP32.
    torch.backends.cuda.matmul.allow_tf32 = False
    return a @ b


@pytest.mark.parametrize("variant", FP32_VARIANTS)
@pytest.mark.parametrize("m,n,k", [(128, 128, 128), (256, 512, 64), (1024, 1024, 1024)])
def test_fp32_matches_cublas(variant, m, n, k):
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    torch.testing.assert_close(ck.gemm(a, b, variant), _cublas(a, b), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("variant", ["naive", "smem", "regblock"])
@pytest.mark.parametrize("m,n,k", [(1, 1, 1), (33, 65, 17), (127, 300, 129)])
def test_fp32_odd_shapes(variant, m, n, k):
    # regblock falls back to the tiled kernel for shapes it cannot tile.
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    torch.testing.assert_close(ck.gemm(a, b, variant), _cublas(a, b), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("m,n,k", [(128, 128, 32), (512, 256, 1024), (2048, 2048, 2048)])
def test_wmma_matches_cublas(m, n, k):
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    ref = (a.float() @ b.float()).half()
    # FP32 accumulation; the only error is the final rounding to FP16 plus
    # summation order.
    torch.testing.assert_close(ck.gemm(a, b, "wmma"), ref, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize("m,n,k", [(1, 7, 3), (100, 200, 50), (300, 129, 257)])
def test_matmul_fp16_pads_any_shape(m, n, k):
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    out = ck.matmul_fp16(a, b)
    assert out.shape == (m, n)
    torch.testing.assert_close(out, (a.float() @ b.float()).half(), rtol=2e-2, atol=1e-1)


def test_wmma_rejects_unaligned():
    a = torch.randn(100, 64, device="cuda", dtype=torch.float16)
    b = torch.randn(64, 128, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="multiples of 128"):
        ck.gemm(a, b, "wmma")


def test_dtype_checks():
    a = torch.randn(128, 128, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="float32"):
        ck.gemm(a, a, "regblock")
    with pytest.raises(ValueError):
        ck.gemm(a, a, "nope")
