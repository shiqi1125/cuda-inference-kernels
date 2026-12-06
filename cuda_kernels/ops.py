"""Python wrappers around the compiled extension."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import _C

GEMM_VARIANTS = ("naive", "smem", "regblock", "wmma")


def gemm(a: torch.Tensor, b: torch.Tensor, variant: str = "regblock") -> torch.Tensor:
    """C = a @ b using one of the custom kernels.

    ``naive``, ``smem`` and ``regblock`` take float32; ``wmma`` takes float16
    with sizes that are multiples of the block tile (see :func:`matmul_fp16`
    for arbitrary shapes).
    """
    if variant not in GEMM_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {GEMM_VARIANTS}")
    return _C.gemm(a.contiguous(), b.contiguous(), variant)


def _pad_to(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    pr = (-x.shape[0]) % rows
    pc = (-x.shape[1]) % cols
    if pr == 0 and pc == 0:
        return x.contiguous()
    return F.pad(x, (0, pc, 0, pr))


def matmul_fp16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """FP16 Tensor Core matmul for any shape.

    Inputs are zero-padded up to the 128 x 128 x 32 tile; zeros in the padded
    K range do not change the result, and padded rows/columns are sliced off.
    """
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} @ {tuple(b.shape)}")
    a = _pad_to(a.half(), 128, 32)
    b = _pad_to(b.half(), 32, 128)
    return _C.gemm(a, b, "wmma")[:m, :n]


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    scale: float | None = None,
    return_lse: bool = False,
):
    """softmax(q @ k^T * scale) @ v without materializing the score matrix.

    q: [B, H, Nq, D], k/v: [B, H, Nk, D], float16, D in {64, 128}.
    """
    out, lse = _C.flash_attention(
        q.contiguous(), k.contiguous(), v.contiguous(), causal, -1.0 if scale is None else scale
    )
    return (out, lse) if return_lse else out


def attention_reference(q, k, v, causal: bool = False, scale: float | None = None):
    """Unfused attention in PyTorch: two matmuls and a softmax, FP32 softmax."""
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    s = torch.matmul(q, k.transpose(-2, -1)).float() * scale
    if causal:
        nq, nk = q.shape[-2], k.shape[-2]
        mask = torch.ones(nq, nk, dtype=torch.bool, device=q.device).tril(nk - nq)
        s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, dim=-1).to(v.dtype)
    return torch.matmul(p, v)
