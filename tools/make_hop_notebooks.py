"""Build the time-resolution (hop) variants of the E1 and E2 recipe notebooks.

Run from the repo root:
    python tools/make_hop_notebooks.py

Sources (unchanged):
    E1_finetune_NTU_recipe.ipynb
    backup/E2_three_window_input_recipe.ipynb      (full-network fine-tuning)
Outputs:
    E1_finetune_NTU_recipe_hop.ipynb
    E2_three_window_input_recipe_hop.ipynb

What changes:
  * HOP (STFT hop in samples) becomes a setting. N_FRAMES = 1 + 44100 // HOP
    (centered STFT): 1364 -> 33 frames, 1024 -> 44, 682 -> 65.
  * Every hard-coded hop (1364) and frame count (33) uses HOP / N_FRAMES.
  * The E1 training-feature cache key includes the hop, so caches never mix.
  * Fixed MAC assertions apply only at the original hop. MACs are measured.
  * Results go to result/<E>/final_trials/hop<HOP>/final/<recipe>/ via FINAL_TRIAL_LABEL,
    so they never touch the existing 1364-hop results.
  * Defaults: RECIPE_MODE = "final", SELECTED_RECIPES = ("lower-lr",).
  * Portability: LOCAL_ROOT for running outside NYU HPC, fcntl fallback on Windows,
    DataLoader workers 0 on Windows (no fork there).
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent if len(sys.argv) < 2 else Path(sys.argv[1]).resolve()

FCNTL_SHIM = '''try:
    import fcntl
except ImportError:  # Windows: no fcntl. A local machine runs one notebook at a time.
    class _NoLock:
        LOCK_EX = 1
        LOCK_NB = 2

        @staticmethod
        def flock(handle, flags):
            return None

    fcntl = _NoLock()'''

HOP_BLOCK = '''import os

# Time resolution. HOP is the STFT hop in samples; NTU's original is 1364 (33 frames per clip).
# Planned runs: 1024 (44 frames) and 682 (65 frames). The network averages over time,
# so no parameters change; model MACs grow roughly with the frame count.
# The DCASE_HOP environment variable overrides the default without editing the notebook.
HOP = int(os.environ.get("DCASE_HOP", "682"))  # TOD: CHOOSING 1364, 1024 or 682
if not 1 <= HOP <= 8192:
    raise ValueError("HOP must be an integer number of samples between 1 and 8192.")
N_FRAMES = 1 + 44100 // HOP  # centered STFT on one-second, 44.1 kHz clips

# Leave empty on NYU HPC. On another machine, point DCASE_LOCAL_ROOT (or this setting) at the folder
# that holds data/, result/ and scratch/, for example D:\\dcase_local.
LOCAL_ROOT = os.environ.get("DCASE_LOCAL_ROOT", "")
'''


def sub(pattern, replacement, text, name, *, count=1, flags=re.M):
    new, n = re.subn(pattern, lambda _m: replacement, text, flags=flags)
    if n != count:
        raise SystemExit(f"{name}: expected {count} match(es), found {n}.")
    return new


def patch_config(src, experiment, notebook_name, default_workers):
    src = sub(r"^from pathlib import Path\n", "from pathlib import Path\n\n" + HOP_BLOCK, src, "pathlib import")
    src = sub(r'^HOME_PROJECT = Path\(f"/home/\{NETID\}/DCASE2025_TASK1"\)$',
              'HOME_PROJECT = Path(LOCAL_ROOT) if LOCAL_ROOT else Path(f"/home/{NETID}/DCASE2025_TASK1")',
              src, "HOME_PROJECT")
    src = sub(r'^SCRATCH_PROJECT = Path\(f"/scratch/\{NETID\}/DCASE2025_TASK1"\)$',
              'SCRATCH_PROJECT = (Path(LOCAL_ROOT) / "scratch") if LOCAL_ROOT else '
              'Path(f"/scratch/{NETID}/DCASE2025_TASK1")',
              src, "SCRATCH_PROJECT")
    src = sub(r"^MAX_WORKERS = \d+$",
              f'MAX_WORKERS = 0 if os.name == "nt" else {default_workers}  # Windows cannot fork loader workers',
              src, "MAX_WORKERS")
    src = sub(r'^RECIPE_MODE = "final_paral"  # TOD: CHOOSING$',
              'RECIPE_MODE = "final"  # TOD: CHOOSING', src, "RECIPE_MODE")
    src = sub(r'^SELECTED_RECIPES = \("reference20", "lower-lr", "cosine40"\)$',
              '# lower-lr is the best full-model recipe for E1 and E2 at the original hop.\n'
              'SELECTED_RECIPES = ("lower-lr",)', src, "SELECTED_RECIPES")
    src = sub(r'^FINAL_TRIAL_LABEL = ""$',
              '# Each hop gets its own trial folder: result/<E>/final_trials/hop<HOP>/final/<recipe>/.\n'
              'FINAL_TRIAL_LABEL = f"hop{HOP}"', src, "FINAL_TRIAL_LABEL")
    src = sub(r'^PARALLEL_NOTEBOOK_PATH = HOME_PROJECT / ".*"$',
              f'PARALLEL_NOTEBOOK_PATH = HOME_PROJECT / "{notebook_name}"', src, "PARALLEL_NOTEBOOK_PATH")
    src = sub(r"^SEEDS = \(17, 29, 43\)$",
              '# DCASE_SEEDS (for example "17" or "17,29,43") overrides the seed list without editing.\n'
              'SEEDS = tuple(int(seed) for seed in os.environ.get("DCASE_SEEDS", "17,29,43").split(","))',
              src, "SEEDS")
    if not src.startswith(f'EXPERIMENT = "{experiment}"'):
        raise SystemExit("The config cell must still start with the EXPERIMENT line.")
    return src


def patch_e1(cells):
    c = cells
    c[9] = sub(r'input_size=\(1, 1, 256, 33\)', "input_size=(1, 1, 256, N_FRAMES)", c[9], "E1 input size")
    c[9] = sub(r"if total != 58171 or param_bytes != 116342 or macs != 10902300:",
               "if total != 58171 or param_bytes != 116342 or (HOP == 1364 and macs != 10902300):",
               c[9], "E1 complexity check")
    c[9] = sub(r'"profiler": "DCASE torchinfo convention, batch size 1 at \[1, 1, 256, 33\]",',
               '"profiler": f"DCASE torchinfo convention, batch size 1 at [1, 1, 256, {N_FRAMES}]",',
               c[9], "E1 profiler label")
    c[9] = sub(r'"fft_frames_per_clip": 33,', '"fft_frames_per_clip": N_FRAMES,', c[9], "E1 fft frames")
    c[9] = sub(r'"dense_mel_projection_macs_per_clip": 33 \* 4097 \* 256\}',
               '"dense_mel_projection_macs_per_clip": N_FRAMES * 4097 * 256,\n'
               '                                  "sparse_mel_projection_macs_upper_bound": N_FRAMES * 4097 * 2}',
               c[9], "E1 dense mel")
    c[9] = sub(r'"hop": 1364, "mel_bands": 256, "epsilon": 1e-5\}',
               '"hop": HOP, "frames_per_clip": N_FRAMES, "mel_bands": 256, "epsilon": 1e-5}',
               c[9], "E1 frontend config")
    # Keep the original cache key at hop 1364 so the existing E1/E3 cache is reused.
    c[13] = sub(r'"checkpoint": CHECKPOINT_SHA256, "features": "ntu-original-mel-power-float32"\}\)',
                '"checkpoint": CHECKPOINT_SHA256,\n'
                '                       "features": "ntu-original-mel-power-float32" if HOP == 1364\n'
                '                       else {"format": "ntu-original-mel-power-float32", "hop": HOP}})',
                c[13], "E1 cache key")
    c[13] = sub(r"shape = \(len\(clips\), 1, 256, 33\)", "shape = (len(clips), 1, 256, N_FRAMES)",
                c[13], "E1 cache shape")
    return c


def patch_e2(cells):
    c = cells
    c[9] = sub(r'"hop": 1364, "mel_bands": 256, "epsilon": 1e-5,',
               '"hop": HOP, "frames_per_clip": N_FRAMES, "mel_bands": 256, "epsilon": 1e-5,',
               c[9], "E2 frontend config")
    c[9] = sub(r"input_shape = \(1, INPUT_CHANNELS, 256, 33\)", "input_shape = (1, INPUT_CHANNELS, 256, N_FRAMES)",
               c[9], "E2 input shape")
    c[9] = sub(r"dense_mel_macs = INPUT_CHANNELS \* 33 \* 4097 \* 256",
               "dense_mel_macs = INPUT_CHANNELS * N_FRAMES * 4097 * 256", c[9], "E2 dense mel")
    c[9] = sub(r'"matches_plan": \(total, macs\) == planned,',
               '"matches_plan": HOP == 1364 and (total, macs) == planned,', c[9], "E2 plan flag")
    c[9] = sub(r'"fft_frames_per_window": 33, "fft_calls_per_clip": INPUT_CHANNELS \* 33,',
               '"fft_frames_per_window": N_FRAMES, "fft_calls_per_clip": INPUT_CHANNELS * N_FRAMES,',
               c[9], "E2 fft frames")
    c[9] = sub(r'"sparse_mel_projection_macs_upper_bound": INPUT_CHANNELS \* 33 \* 4097 \* 2,',
               '"sparse_mel_projection_macs_upper_bound": INPUT_CHANNELS * N_FRAMES * 4097 * 2,',
               c[9], "E2 sparse mel")
    c[9] = sub(r"if tuple\(features\.shape\[1:\]\) != \(INPUT_CHANNELS, 256, 33\):",
               "if tuple(features.shape[1:]) != (INPUT_CHANNELS, 256, N_FRAMES):", c[9], "E2 shape check")
    c[13] = sub(r"shape = \(len\(clips\), INPUT_CHANNELS, 256, 33\)",
                "shape = (len(clips), INPUT_CHANNELS, 256, N_FRAMES)", c[13], "E2 cache shape")
    return c


INTRO = {
    "E1": "# E1 · Time-resolution variant (STFT hop)\n\n"
          "Same as `E1_finetune_NTU_recipe.ipynb`, with the STFT hop as a setting. Set `HOP` in Section 1 "
          "(1364 → 33 frames, 1024 → 44, 682 → 65). Parameters are unchanged because the network averages "
          "over time; model MACs are measured for each hop. Results go to "
          "`result/E1/final_trials/hop<HOP>/final/<recipe>/`. The default recipe is `lower-lr` in sequential "
          "`final` mode. Set `LOCAL_ROOT` to run outside NYU HPC.\n\n---\n\n",
    "E2": "# E2 · Time-resolution variant (STFT hop)\n\n"
          "Same as `backup/E2_three_window_input_recipe.ipynb` (full-network fine-tuning), with the STFT hop as a "
          "setting for all three windows. Set `HOP` in Section 1 (1364 → 33 frames, 1024 → 44, 682 → 65). "
          "Full-network tuning lets BatchNorm adapt to the new frame rate. Results go to "
          "`result/E2/final_trials/hop<HOP>/final/<recipe>/`. The default recipe is `lower-lr` in sequential "
          "`final` mode. Set `LOCAL_ROOT` to run outside NYU HPC.\n\n---\n\n",
}


def build(source, target, experiment, default_workers, patch_specific):
    nb = json.loads((ROOT / source).read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in nb["cells"]]
    cells[2] = patch_config(cells[2], experiment, target, default_workers)
    # Common edits live in cells 4 (fcntl) and 9 (STFT, loader).
    cells[4] = sub(r"^import fcntl$", FCNTL_SHIM, cells[4], "import fcntl")
    cells[9] = sub(r'options\.update\(persistent_workers=persistent, multiprocessing_context="fork"\)',
                   'options.update(persistent_workers=persistent,\n'
                   '                           multiprocessing_context="fork" if os.name != "nt" else "spawn")',
                   cells[9], "fork context")
    cells[9] = sub(r"hop_length=1364", "hop_length=HOP", cells[9], "stft hop")
    cells = patch_specific(cells)
    cells[0] = INTRO[experiment] + cells[0]

    leftovers = [(i, line.strip()) for i, cell in enumerate(cells) if nb["cells"][i]["cell_type"] == "code"
                 for line in cell.splitlines() if re.search(r"\b1364\b|256, 33\b|\b33 \*|\* 33\b", line)
                 and "HOP == 1364" not in line and "HOP != 1364" not in line and "1364, 1024 or 682" not in line
                 and "original is 1364" not in line]
    if leftovers:
        raise SystemExit(f"{source}: unpatched hop or frame references: {leftovers}")

    for cell, text in zip(nb["cells"], cells):
        cell["source"] = text.splitlines(keepends=True)
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    (ROOT / target).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    build("E1_finetune_NTU_recipe.ipynb", "E1_finetune_NTU_recipe_hop.ipynb", "E1", 0, patch_e1)
    build("backup/E2_three_window_input_recipe.ipynb", "E2_three_window_input_recipe_hop.ipynb", "E2", 4, patch_e2)
