"""Read the pinned FlockTrace checkout and write results beside these scripts."""

import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for v in [
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[v] = "1"
    for k in [
        "inputs",
        "statistics_check",
        "replay",
        "rounding",
        "ordering",
        "tree_check",
        "timing",
    ]:
        subprocess.run(
            [sys.executable, "-s", "-B", k + ".py", str(root)],
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
