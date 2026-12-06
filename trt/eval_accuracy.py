"""Top-1 / top-5 accuracy of PyTorch and TensorRT engines on the same images.

    python trt/eval_accuracy.py --val-dir data/imagenet/val \
        --engines models/vit_b16_fp16.engine models/vit_b16_int8.engine
"""

import argparse

import timm
import torch

from data import loader
from runtime import TrtModel


@torch.inference_mode()
def evaluate(fn, val_dir, batch, limit):
    top1 = top5 = total = 0
    for images, labels in loader(val_dir, batch, limit=limit):
        logits = fn(images.cuda(non_blocking=True)).float().cpu()
        pred = logits.topk(5, dim=1).indices
        top1 += (pred[:, 0] == labels).sum().item()
        top5 += (pred == labels[:, None]).any(dim=1).sum().item()
        total += labels.numel()
    return 100.0 * top1 / total, 100.0 * top5 / total, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--model", default="vit_base_patch16_224")
    ap.add_argument("--engines", nargs="*", default=[])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="evaluate a subset")
    args = ap.parse_args()

    runners = {"pytorch fp32": timm.create_model(args.model, pretrained=True).cuda().eval()}
    for path in args.engines:
        runners[f"trt {path.rsplit('/', 1)[-1]}"] = TrtModel(path)

    ref = None
    for name, fn in runners.items():
        top1, top5, n = evaluate(fn, args.val_dir, args.batch, args.limit)
        ref = ref if ref is not None else top1
        print(f"{name:<32} top-1 {top1:6.2f}  top-5 {top5:6.2f}  "
              f"delta {top1 - ref:+.2f}  ({n} images)")


if __name__ == "__main__":
    main()
