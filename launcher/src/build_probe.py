"""Build the optional portable NVIDIA driver benchmark from a configured trainer."""

import os
import subprocess
from pathlib import Path

from kohakumoss_kernels.hardware.toolchain import ensure_toolchain

out = Path(__file__).resolve().parents[1] / "bin"
out.mkdir(exist_ok=True)
assert ensure_toolchain().ok
home = Path(os.environ["CUDA_HOME"])
os.chdir(Path(__file__).parent)
flags = [
    "-gencode=arch=compute_75,code=sm_75",
    "-gencode=arch=compute_80,code=sm_80",
    "-gencode=arch=compute_89,code=sm_89",
    "-gencode=arch=compute_90,code=sm_90",
    "-gencode=arch=compute_100,code=sm_100",
    "-gencode=arch=compute_120,code=[sm_120,compute_120]",
]
subprocess.run(
    [
        "nvcc",
        "--fatbin",
        "-std=c++17",
        "-t",
        "3",
        *flags,
        "bench.cu",
        "-o",
        str(out / "bench.fatbin"),
    ],
    check=True,
)
subprocess.run(
    [
        "cl",
        "/nologo",
        "/MT",
        "/O2",
        "/EHsc",
        "/std:c++17",
        "/I" + str(home / "include"),
        "probe.cpp",
        str(home / "lib/x64/cuda.lib"),
        "/Fo:" + str(out / "probe.obj"),
        "/Fe:" + str(out / "probe.exe"),
    ],
    check=True,
)
