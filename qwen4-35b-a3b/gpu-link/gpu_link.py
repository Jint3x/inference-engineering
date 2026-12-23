"""Measure the Kaggle T4 x2 machine: hardware, copy speed between the GPUs, all-reduce time.

Writes /kaggle/working/gpu_link.json. Run on Kaggle with the NvidiaTeslaT4 accelerator.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

OUTPUT = Path("/kaggle/working/gpu_link.json")
SMALL_TO_LARGE = [2**power for power in range(12, 29, 2)]  # 4 KiB to 256 MiB


def shell(command):
    done = subprocess.run(command, shell=True, capture_output=True, text=True)
    return (done.stdout + done.stderr).strip()


def median_seconds(action, repeats):
    """Median time of `action`, which must leave no GPU work pending."""
    for _ in range(3):
        action()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


def repeats_for(size):
    return 200 if size <= 2**20 else 20


def copy_times(source, target, pin=False):
    rows = []
    for size in SMALL_TO_LARGE:
        a = torch.empty(size, dtype=torch.uint8, device=source)
        b = torch.empty(size, dtype=torch.uint8, device=target)
        if pin:
            a, b = (t.pin_memory() if t.device.type == "cpu" else t for t in (a, b))

        def copy():
            b.copy_(a)
            for gpu in range(torch.cuda.device_count()):
                torch.cuda.synchronize(gpu)

        seconds = median_seconds(copy, repeats_for(size))
        rows.append({"bytes": size, "microseconds": seconds * 1e6, "GB_per_s": size / seconds / 1e9})
    return rows


def all_reduce_worker(rank, environment, path):
    os.environ.update(environment, MASTER_ADDR="127.0.0.1", MASTER_PORT="29531")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2)
    rows = []
    for size in SMALL_TO_LARGE:
        tensor = torch.zeros(size // 4, dtype=torch.float32, device=rank)

        def reduce():
            dist.all_reduce(tensor)
            torch.cuda.synchronize(rank)

        seconds = median_seconds(reduce, repeats_for(size))
        rows.append({"bytes": size, "microseconds": seconds * 1e6, "GB_per_s": size / seconds / 1e9})
    if rank == 0:
        Path(path).write_text(json.dumps(rows))
    dist.destroy_process_group()


def all_reduce_times(environment):
    path = "/tmp/all_reduce.json"
    mp.spawn(all_reduce_worker, args=(environment, path), nprocs=2)
    return json.loads(Path(path).read_text())


def matmul_teraflops(dtype):
    a = torch.randn(4096, 4096, device="cuda:0", dtype=dtype)

    def multiply():
        a @ a
        torch.cuda.synchronize(0)

    return 2 * 4096**3 / median_seconds(multiply, 20) / 1e12


def main():
    result = {
        "machine": {
            "gpus": shell("nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,"
                          "pcie.link.width.max,clocks.max.sm,clocks.max.mem,power.limit --format=csv"),
            "topology": shell("nvidia-smi topo -m"),
            "p2p_read": shell("nvidia-smi topo -p2p r"),
            "p2p_nvlink": shell("nvidia-smi nvlink --status"),
            "cpu": shell("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|L3|avx' | cut -c1-200"),
            "cpu_flags": " ".join(f for f in shell("grep -m1 flags /proc/cpuinfo").split() if "avx" in f or "amx" in f),
            "memory": shell("free -g"),
            "disk": shell("df -h / /kaggle/working /tmp /dev/shm"),
            "os": shell("grep PRETTY /etc/os-release; ldd --version | head -1; which nvcc cmake ninja gcc; "
                        "nvcc --version | tail -2; gcc --version | head -1"),
            "torch": f"{torch.__version__} cuda {torch.version.cuda} nccl {torch.cuda.nccl.version()}",
            "peer_access": torch.cuda.can_device_access_peer(0, 1),
        }
    }
    for name, value in result["machine"].items():
        print(f"--- {name}\n{value}", flush=True)

    result["matmul_teraflops"] = {"fp16": matmul_teraflops(torch.float16), "fp32": matmul_teraflops(torch.float32)}
    result["copy"] = {
        "gpu0_to_gpu1": copy_times("cuda:0", "cuda:1"),
        "gpu1_to_gpu0": copy_times("cuda:1", "cuda:0"),
        "gpu0_to_gpu0": copy_times("cuda:0", "cuda:0"),
        "ram_to_gpu0": copy_times("cpu", "cuda:0", pin=True),
        "gpu0_to_ram": copy_times("cuda:0", "cpu", pin=True),
    }
    result["all_reduce"] = {}
    for name, environment in {
        "nccl_default": {"NCCL_DEBUG": "INFO"},
        "nccl_no_p2p": {"NCCL_P2P_DISABLE": "1"},
        "nccl_p2p_forced": {"NCCL_P2P_LEVEL": "SYS"},
    }.items():
        try:
            result["all_reduce"][name] = all_reduce_times(environment)
        except Exception as error:  # one failing mode should not lose the other results
            result["all_reduce"][name] = f"failed: {error}"

    OUTPUT.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "machine"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
