"""Run the finite-field computations for On the First Kac–Weisfeiler Conjecture.

From the repository root, using Python 3.12, run

    python -m pip install "numpy==2.3.5"
    python run_checks.py

Each script prints its calculations and checks the identities by assertions.
"""

import os
from pathlib import Path
import subprocess
import sys


SCRIPTS = (
    "additional.py",
    "balanced_pbw.py",
    "check_exceptional.py",
    "check_forms.py",
    "check_wkm.py",
    "current_power.py",
    "evaluation_and_correction.py",
    "independent_forms.py",
    "partition_nilpotent.py",
    "test_area.py",
    "top_and_saturation.py",
)


def main():
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONHASHSEED="0",
    )
    for name in SCRIPTS:
        print(f"Running {name}", flush=True)
        subprocess.run(
            [sys.executable, str(root / "tests" / name)],
            cwd=root,
            env=env,
            check=True,
        )
        print(f"Passed {name}", flush=True)


if __name__ == "__main__":
    main()
