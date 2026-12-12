"""Run the hop notebooks on a local Windows/Linux machine without editing them.

Example (Anaconda Prompt, repo root, on branch exp/time-resolution):
    python tools/run_hop_local.py --root D:\\dcase_local --experiments E1 --hops 1024 --seeds 17

Each run executes a copy of the notebook with nbconvert. The executed copy (with all cell output)
is saved to <root>/runs/, so the notebooks in the repo stay clean. Results go to
<root>/result/<E>/final_trials/hop<HOP>/final/lower-lr/seed_<N>/.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

NOTEBOOKS = {
    "E1": "E1_finetune_NTU_recipe_hop.ipynb",
    "E2": "E2_three_window_input_recipe_hop.ipynb",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="local folder with data/, scratch/ and result/")
    parser.add_argument("--experiments", nargs="+", choices=list(NOTEBOOKS), default=["E1", "E2"])
    parser.add_argument("--hops", nargs="+", type=int, default=[1024, 682])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    root = Path(args.root).resolve()
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    seeds = ",".join(str(seed) for seed in args.seeds)

    for hop in args.hops:
        for experiment in args.experiments:
            notebook = repo / NOTEBOOKS[experiment]
            output = f"{experiment}_hop{hop}_seeds{seeds.replace(',', '-')}"
            env = {**os.environ, "DCASE_HOP": str(hop), "DCASE_LOCAL_ROOT": str(root), "DCASE_SEEDS": seeds}
            print(f"=== {experiment} hop {hop} seeds {seeds} -> {runs / (output + '.ipynb')}", flush=True)
            start = time.perf_counter()
            command = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                       "--ExecutePreprocessor.timeout=-1", "--output-dir", str(runs), "--output", output,
                       str(notebook)]
            result = subprocess.run(command, env=env, cwd=repo)
            minutes = (time.perf_counter() - start) / 60
            if result.returncode:
                raise SystemExit(f"{experiment} hop {hop} failed after {minutes:.1f} min. "
                                 f"Open {runs / (output + '.ipynb')} to see the cell that stopped.")
            print(f"=== {experiment} hop {hop} finished in {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
