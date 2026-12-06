"""Build a TensorRT engine from the ONNX model.

    python trt/build_engine.py models/vit_b16.onnx --fp16 -o models/vit_b16_fp16.engine
    python trt/build_engine.py models/vit_b16.onnx --fp16 --int8 \
        --calib-dir data/calib -o models/vit_b16_int8.engine

INT8 builds keep FP16 enabled so layers that do not quantize well (softmax,
layer norm) can fall back to FP16 instead of FP32.
"""

import argparse
import time
from pathlib import Path

import tensorrt as trt

LOGGER = trt.Logger(trt.Logger.WARNING)


def build(args):
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)  # explicit batch is the default in TRT 10
    parser = trt.OnnxParser(network, LOGGER)
    with open(args.onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise SystemExit("failed to parse ONNX model")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb << 30)

    profile = builder.create_optimization_profile()
    name = network.get_input(0).name
    profile.set_shape(name, (1, 3, 224, 224), (args.opt_batch, 3, 224, 224),
                      (args.max_batch, 3, 224, 224))
    config.add_optimization_profile(profile)

    if args.fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if args.int8:
        from calibrator import ImageCalibrator

        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = ImageCalibrator(args.calib_dir, batch_size=args.calib_batch,
                                                 limit=args.calib_images,
                                                 cache_file=args.calib_cache)
        calib_profile = builder.create_optimization_profile()
        shape = (args.calib_batch, 3, 224, 224)
        calib_profile.set_shape(name, shape, shape, shape)
        config.set_calibration_profile(calib_profile)

    start = time.time()
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise SystemExit("engine build failed")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(engine)
    print(f"wrote {args.output} in {time.time() - start:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib-dir", help="directory of calibration images")
    ap.add_argument("--calib-images", type=int, default=1024)
    ap.add_argument("--calib-batch", type=int, default=32)
    ap.add_argument("--calib-cache", default="models/calib.cache")
    ap.add_argument("--opt-batch", type=int, default=32)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--workspace-gb", type=int, default=4)
    args = ap.parse_args()
    if args.int8 and not args.calib_dir and not Path(args.calib_cache).exists():
        ap.error("--int8 needs --calib-dir or an existing calibration cache")
    build(args)


if __name__ == "__main__":
    main()
