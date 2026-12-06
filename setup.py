from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).parent
SOURCES = [
    "csrc/bindings.cpp",
    "csrc/gemm/gemm_fp32.cu",
    "csrc/gemm/gemm_wmma.cu",
    "csrc/attention/flash_attention.cu",
]

setup(
    name="cuda-inference-kernels",
    version="0.1.0",
    description="CUDA GEMM and fused attention kernels with PyTorch bindings",
    packages=["cuda_kernels"],
    ext_modules=[
        CUDAExtension(
            name="cuda_kernels._C",
            sources=SOURCES,
            include_dirs=[str(ROOT / "csrc")],
            extra_compile_args={
                "cxx": ["-O3"],
                # -lineinfo maps SASS back to source lines in Nsight Compute.
                "nvcc": ["-O3", "--use_fast_math", "-lineinfo",
                         "-Xptxas=-v"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
)
