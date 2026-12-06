"""Inference throughput: PyTorch eager vs. TensorRT engines.

    python trt/benchmark.py --engines models/vit_b16_fp16.engine models/vit_b16_int8.engine
"""

import argparse

import timm
import torch

from runtime import TrtModel


def throughput(fn, batch, iters=100, warmup=20):
    x = torch.randn(batch, 3, 224, 224, device="cuda")
    with torch.inference_mode():
        for _ in range(warmup):
            fn(x)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(iters):
            fn(x)
        end.record()
        torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    return batch / (ms / 1000), ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_base_patch16_224")
    ap.add_argument("--engines", nargs="*", default=[])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
    args = ap.parse_args()

    model = timm.create_model(args.model, pretrained=False).cuda().eval()
    runners = {"pytorch eager fp32": model}
    for path in args.engines:
        runners[f"trt {path.rsplit('/', 1)[-1]}"] = TrtModel(path)

    print(f"device: {torch.cuda.get_device_name()}")
    for batch in args.batches:
        base = None
        print(f"\nbatch {batch}")
        for name, fn in runners.items():
            ips, ms = throughput(fn, batch)
            base = base or ips
            print(f"  {name:<36} {ms:8.2f} ms  {ips:9.0f} img/s  {ips / base:5.2f}x")


if __name__ == "__main__":
    main()
