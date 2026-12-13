"""Read the learned four-lane weights from every hierarchy model export in result/.

Each ConvTHierarchy block (Stage 1: codw2d_1R1, Stage 2: codw2d_2_1R and codw2d_2_2R) stores
gate_logits; softmax(gate_logits) gives the weights of the lanes [full, /2, /4, maxpool].
They start at [0.97, 0.01, 0.01, 0.01]. This script shows where training moved them.

Run from the repo root (CPU is enough, no data needed):
    python tools/analyze_lane_weights.py
Writes result/lane_weights.csv and prints a per-run summary (mean over seeds).
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch

LANES = ("full", "down2", "down4", "maxpool")
BLOCKS = {"codw2d_1R1": "stage1", "codw2d_2_1R": "stage2_max_path", "codw2d_2_2R": "stage2_avg_path"}


def find_state(payload):
    if isinstance(payload, dict):
        if any(isinstance(value, torch.Tensor) for value in payload.values()) and any(
                key.endswith("gate_logits") for key in payload):
            return payload
        for value in payload.values():
            state = find_state(value)
            if state is not None:
                return state
    return None


def main():
    repo = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    result = repo / "result"
    rows = []
    for export in sorted(result.rglob("model_fp16.pt")):
        payload = torch.load(export, map_location="cpu", weights_only=True)
        state = find_state(payload)
        if state is None:
            continue  # not a hierarchy model
        relative = export.parent.relative_to(result)
        run, seed = relative.parent.as_posix(), relative.name.removeprefix("seed_")
        for key, logits in state.items():
            if not key.endswith("gate_logits"):
                continue
            block = key.removesuffix(".gate_logits")
            weights = logits.float().softmax(dim=0).tolist()
            rows.append({"run": run, "seed": seed, "block": BLOCKS.get(block, block),
                         **{lane: round(weight, 4) for lane, weight in zip(LANES, weights)}})

    if not rows:
        raise SystemExit(f"No hierarchy exports with gate_logits under {result}.")
    out = result / "lane_weights.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["run"], row["block"])].append(row)
    print(f"{'run':<45}{'block':<18}" + "".join(f"{lane:>9}" for lane in LANES) + "   seeds")
    for (run, block), group in grouped.items():
        means = [statistics.mean(row[lane] for row in group) for lane in LANES]
        print(f"{run:<45}{block:<18}" + "".join(f"{value:>9.3f}" for value in means) + f"   {len(group)}")
    print(f"\nInitial weights: full 0.970, others 0.010 each. Per-seed values: {out}")


if __name__ == "__main__":
    main()
