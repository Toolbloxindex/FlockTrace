"""Run serially with one BLAS thread and no writes outside this directory."""

import os
from pathlib import Path
import subprocess
import sys

for (
    name
) in "OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS".split():
    os.environ[name] = "1"
if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for name in ("panel", "contrast", "signals", "replay", "delay"):
        subprocess.run(
            [sys.executable, "-B", "-s", name + ".py", str(root)],
            cwd=Path(__file__).resolve().parent,
            check=True,
        )
