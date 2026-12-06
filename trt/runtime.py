"""Minimal TensorRT 10 runner that uses PyTorch tensors as I/O buffers."""

import tensorrt as trt
import torch

LOGGER = trt.Logger(trt.Logger.WARNING)


class TrtModel:
    def __init__(self, engine_path):
        runtime = trt.Runtime(LOGGER)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)
        self.stream = torch.cuda.Stream()

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        images = images.contiguous().float()
        self.context.set_input_shape(self.input_name, tuple(images.shape))
        out_shape = tuple(self.context.get_tensor_shape(self.output_name))
        logits = torch.empty(out_shape, dtype=torch.float32, device=images.device)
        self.context.set_tensor_address(self.input_name, images.data_ptr())
        self.context.set_tensor_address(self.output_name, logits.data_ptr())
        # run on our own stream, ordered after the work that produced images.
        self.stream.wait_stream(torch.cuda.current_stream())
        self.context.execute_async_v3(self.stream.cuda_stream)
        torch.cuda.current_stream().wait_stream(self.stream)
        return logits
