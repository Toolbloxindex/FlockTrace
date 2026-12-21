"""Resource guard shared by local training runs."""

from pathlib import Path
import os, sys, time

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
os.environ["CUDA_CACHE_DISABLE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
HERE = Path(__file__).resolve().parent
if (HERE.parent / "Control/gpu/torch").is_dir():
    sys.path[:0] = [
        str(HERE.parent / "Control/gpu"),
        str(HERE.parent / "ColabScout/vendor/optical"),
    ]
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


import subprocess


def prepare(seed=624713):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def health():
    args = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.free",
        "--format=csv,noheader,nounits",
    ]
    row = subprocess.check_output(args, text=True, timeout=10).splitlines()[0]
    t, p, u, m = map(float, row.split(","))
    return dict(temperature=t, watts=p, busy=u, free_mib=m)


class Meter:
    def __init__(self, deadline=480, device="cuda"):
        import psutil

        self.proc = psutil.Process()
        self.device = device
        self.start = time.monotonic()
        self.deadline = deadline
        self.points = []
        if os.name == "nt":
            self.proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        if self.device == "cuda":
            assert torch.cuda.is_available()
            torch.cuda.set_per_process_memory_fraction(0.46)
        self.step("start")

    def step(self, tag):
        if self.device == "cuda":
            torch.cuda.synchronize()
            s = health()
            s.update(
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
        else:
            s = dict(allocated=0, reserved=0, temperature=0)
        s.update(wall=time.monotonic() - self.start, cpu=time.process_time(), tag=tag)
        rss = self.proc.memory_info()
        s["rss"] = max(rss.rss, getattr(rss, "peak_wset", 0))
        self.points.append(s)
        if (
            s["temperature"] >= 74
            or s["reserved"] >= 4 * 2**30
            or s["wall"] > self.deadline - 6
            or (HERE / "PAUSE").exists()
        ):
            raise RuntimeError("resource stop")
        return s
