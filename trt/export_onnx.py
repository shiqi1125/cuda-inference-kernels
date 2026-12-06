"""Export a timm Vision Transformer to ONNX with a dynamic batch dimension.

    python trt/export_onnx.py --model vit_base_patch16_224 --out models/vit_b16.onnx
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import timm
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_base_patch16_224")
    ap.add_argument("--out", default="models/vit_b16.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-ort", action="store_true",
                    help="compare ONNX Runtime output with PyTorch")
    args = ap.parse_args()

    model = timm.create_model(args.model, pretrained=True).eval()
    dummy = torch.randn(1, 3, 224, 224)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model, dummy, str(out),
        input_names=["images"], output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset, do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(out)))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if args.check_ort:
        import onnxruntime as ort

        x = torch.randn(4, 3, 224, 224)
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"images": x.numpy()})[0]
        with torch.no_grad():
            want = model(x).numpy()
        print(f"max |onnxruntime - torch| = {np.abs(got - want).max():.2e}")


if __name__ == "__main__":
    main()
