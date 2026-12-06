"""Fused attention vs. unfused PyTorch attention and SDPA.

    python bench/bench_attention.py --seq 512 1024 2048 4096 --heads 16 --dim 64
"""

import argparse

import torch
import torch.nn.functional as F

import cuda_kernels as ck


def time_ms(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--seq", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--causal", action="store_true")
    args = ap.parse_args()

    print(f"device: {torch.cuda.get_device_name()}")
    print(f"{'seq':>6} {'unfused ms':>11} {'sdpa ms':>9} {'fused ms':>9} "
          f"{'vs unfused':>11} {'vs sdpa':>8} {'max err':>9}")
    for n in args.seq:
        shape = (args.batch, args.heads, n, args.dim)
        q, k, v = (torch.randn(shape, device="cuda", dtype=torch.float16) for _ in range(3))

        unfused = lambda: ck.attention_reference(q, k, v, causal=args.causal)
        sdpa = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=args.causal)
        fused = lambda: ck.flash_attention(q, k, v, causal=args.causal)

        err = (fused() - unfused()).abs().max().item()
        t_unfused, t_sdpa, t_fused = time_ms(unfused), time_ms(sdpa), time_ms(fused)
        print(f"{n:>6} {t_unfused:>11.3f} {t_sdpa:>9.3f} {t_fused:>9.3f} "
              f"{t_unfused / t_fused:>10.2f}x {t_sdpa / t_fused:>7.2f}x {err:>9.2e}")


if __name__ == "__main__":
    main()
