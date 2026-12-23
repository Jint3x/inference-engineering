"""Build llama.cpp with CUDA and NCCL for the T4 on a free CPU machine, and save it as notebook output.

Output: /kaggle/working/llamacpp-<tag>.tar.gz with bin/ and lib/. Other notebooks use it by listing
jint3x/qwen4-llamacpp-build under kernel_sources.
"""

import os

print(os.environ.get("KAGGLE_CONTAINER_NAME", "not on Kaggle"), flush=True)

import shutil
import subprocess
import sys
import time
from pathlib import Path

TAG = "b13646"
CUDA = "12-8"
SOURCE = Path("/tmp/llama.cpp")
BUILD = SOURCE / "build"
PACKAGE = Path(f"/tmp/llamacpp-{TAG}")
TARGETS = ["llama-server", "llama-bench", "llama-batched-bench", "llama-cli"]


def run(command, check=True):
    print(f"$ {command}", flush=True)
    start = time.time()
    code = subprocess.run(command, shell=True, executable="/bin/bash").returncode
    print(f"  exit {code} after {time.time() - start:.0f} s", flush=True)
    if check and code:
        sys.exit(f"failed: {command}")


def install_cuda():
    if shutil.which("nvcc"):
        return Path(shutil.which("nvcc")).resolve().parents[1]
    codename = "ubuntu" + subprocess.check_output("lsb_release -rs", shell=True, text=True).strip().replace(".", "")
    repository = f"https://developer.download.nvidia.com/compute/cuda/repos/{codename}/x86_64"
    run(f"curl -fsSL {repository}/cuda-keyring_1.1-1_all.deb -o /tmp/keyring.deb && dpkg -i /tmp/keyring.deb "
        "&& apt-get update -qq")
    run("apt-get install -y -qq --no-install-recommends "
        f"cuda-nvcc-{CUDA} cuda-cudart-dev-{CUDA} cuda-driver-dev-{CUDA} libcublas-dev-{CUDA} cuda-nvml-dev-{CUDA} > /tmp/apt.log 2>&1 "
        "|| (tail -20 /tmp/apt.log; false)")
    return Path("/usr/local/cuda-" + CUDA.replace("-", "."))


def install_nccl():
    run("pip install -q --no-deps --target /tmp/nccl nvidia-nccl-cu12")
    return Path("/tmp/nccl/nvidia/nccl")


def show_source_facts():
    run(f"cd {SOURCE} && git log -1 --format='%H %cd'")
    run(f"cd {SOURCE} && grep -rn -i 'sm_tensor\\|split_mode_tensor' src/*.cpp src/*.h | head -40", check=False)
    run(f"cd {SOURCE} && grep -n -i -A60 'supports_sm_tensor' src/llama-arch.cpp | head -120", check=False)
    run(f"cd {SOURCE} && ls src/models | grep -i qwen; ls cmake ggml/cmake; cat ggml/cmake/FindNCCL.cmake", check=False)


def main():
    run("nproc; free -g | head -2; df -h /tmp /kaggle/working; lscpu | grep 'Model name'; lsb_release -ds; "
        "which nvcc cmake ninja ccache; cmake --version | head -1; gcc --version | head -1")
    run(f"git clone -q --depth 1 --branch {TAG} https://github.com/ggml-org/llama.cpp {SOURCE}")
    show_source_facts()

    cuda, nccl = install_cuda(), install_nccl()
    run(f"ls {nccl}/include {nccl}/lib; {cuda}/bin/nvcc --version | tail -2")
    run("pip install -q ninja")
    run(f"cmake -S {SOURCE} -B {BUILD} -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON "
        f"-DNCCL_ROOT={nccl} -DNCCL_INCLUDE_DIR={nccl}/include -DNCCL_LIBRARY={nccl}/lib/libnccl.so.2 "
        f"-DCMAKE_CUDA_COMPILER={cuda}/bin/nvcc -DCUDAToolkit_ROOT={cuda} -DCMAKE_CUDA_ARCHITECTURES=75-real "
        "-DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF")
    run(f"cmake --build {BUILD} -j {os.cpu_count()} --target {' '.join(TARGETS)} 2>&1 | grep -v '^\\[[0-9/]*\\] Building' | tail -40; "
        "exit ${PIPESTATUS[0]}")

    for folder in ("bin", "lib"):
        (PACKAGE / folder).mkdir(parents=True, exist_ok=True)
    run(f"cp {' '.join(str(BUILD / 'bin' / name) for name in TARGETS)} {PACKAGE}/bin/")
    run(f"cp -L {nccl}/lib/libnccl.so.2 {cuda}/lib64/libcudart.so.12 {cuda}/lib64/libcublas.so.12 "
        f"{cuda}/lib64/libcublasLt.so.12 {PACKAGE}/lib/")
    run(f"LD_LIBRARY_PATH={PACKAGE}/lib ldd {PACKAGE}/bin/llama-server; du -sh {PACKAGE}/*")
    run(f"LD_LIBRARY_PATH={PACKAGE}/lib {PACKAGE}/bin/llama-server --help > /kaggle/working/llama-server-help.txt 2>&1; "
        f"LD_LIBRARY_PATH={PACKAGE}/lib {PACKAGE}/bin/llama-bench --help > /kaggle/working/llama-bench-help.txt 2>&1",
        check=False)
    run(f"tar -C /tmp -czf /kaggle/working/llamacpp-{TAG}.tar.gz {PACKAGE.name} && ls -la /kaggle/working")


if __name__ == "__main__":
    main()
