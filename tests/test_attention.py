import pytest
import torch
import torch.nn.functional as F

from conftest import requires_cuda

pytestmark = requires_cuda

ck = pytest.importorskip("cuda_kernels")


def _qkv(b, h, nq, nk, d):
    q = torch.randn(b, h, nq, d, device="cuda", dtype=torch.float16)
    k = torch.randn(b, h, nk, d, device="cuda", dtype=torch.float16)
    v = torch.randn(b, h, nk, d, device="cuda", dtype=torch.float16)
    return q, k, v


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("n", [1, 31, 128, 1000, 4096])
def test_matches_reference(d, causal, n):
    q, k, v = _qkv(2, 4, n, n, d)
    out = ck.flash_attention(q, k, v, causal=causal)
    ref = ck.attention_reference(q, k, v, causal=causal)
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("causal", [False, True])
def test_matches_sdpa(causal):
    q, k, v = _qkv(1, 8, 512, 512, 64)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    torch.testing.assert_close(ck.flash_attention(q, k, v, causal=causal), ref,
                               rtol=2e-3, atol=2e-3)


def test_cross_attention_lengths():
    # decoder-style: few queries against a long key/value cache.
    q, k, v = _qkv(2, 4, 16, 777, 64)
    torch.testing.assert_close(ck.flash_attention(q, k, v, causal=True),
                               ck.attention_reference(q, k, v, causal=True),
                               rtol=2e-3, atol=2e-3)


def test_custom_scale():
    q, k, v = _qkv(1, 2, 64, 64, 64)
    torch.testing.assert_close(ck.flash_attention(q, k, v, scale=0.05),
                               ck.attention_reference(q, k, v, scale=0.05),
                               rtol=2e-3, atol=2e-3)


def test_logsumexp():
    q, k, v = _qkv(1, 2, 100, 100, 64)
    _, lse = ck.flash_attention(q, k, v, return_lse=True)
    s = (q.float() @ k.float().transpose(-2, -1)) / 8.0
    torch.testing.assert_close(lse, torch.logsumexp(s, dim=-1), rtol=1e-3, atol=1e-3)


def test_rejects_bad_head_dim():
    q, k, v = _qkv(1, 1, 8, 8, 32)
    with pytest.raises(RuntimeError, match="head_dim"):
        ck.flash_attention(q, k, v)
