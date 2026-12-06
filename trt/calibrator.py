"""INT8 entropy calibrator that feeds preprocessed images to TensorRT."""

import os

import tensorrt as trt
import torch

from data import loader


class ImageCalibrator(trt.IInt8EntropyCalibrator2):
    """Streams calibration batches from an image directory.

    The calibration table is cached so later builds skip the (slow)
    calibration pass.
    """

    def __init__(self, image_dir, batch_size=32, limit=1024, cache_file="calib.cache"):
        super().__init__()
        self.batch_size = batch_size
        self.cache_file = cache_file
        self.batches = iter(loader(image_dir, batch_size, limit=limit)) if image_dir else iter(())
        self.device_input = torch.empty((batch_size, 3, 224, 224), dtype=torch.float32,
                                        device="cuda")

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        try:
            images, _ = next(self.batches)
        except StopIteration:
            return None
        n = images.shape[0]
        if n < self.batch_size:  # a short last batch would change the binding shape
            return None
        self.device_input.copy_(images, non_blocking=True)
        torch.cuda.synchronize()
        return [int(self.device_input.data_ptr())]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)
