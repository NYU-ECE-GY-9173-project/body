# DCASE 2025 Task 1

Machine Listening course project on low-complexity acoustic scene classification with device information. The experiments start from SNTL-NTU’s `task1_1.ckpt` and compare three-window log-mel input, a multiresolution ConvT block, and GRU readouts.

The [experiment plan](plan.md) includes the model diagrams, checkpoint initialization, evaluation protocol, and A100 budget. The measured accuracy, hardware costs, and recipe comparisons are documented separately. [Result analysis](result_analysis.md)

## Run on NYU HPC

Upload the notebooks you want to run to `/home/hw3961/DCASE2025_TASK1/`. Open a Python notebook session on one A100, H100, H200 or L40S and select **Run All**. Sections 1 and 2 can also run in a CPU session to prepare the data.

| Notebook | Experiment |
|---|---|
| [E0](E0_reproduce_NTU.ipynb) | Score the released NTU checkpoint |
| [E1](E1_finetune_NTU_recipe.ipynb) | Fine-tune the original NTU architecture |
| [E2 opt5](E2_three_window_input_opt5.ipynb) · [E2 opt4](backup/E2_three_window_input_opt4.ipynb) · [E2 opt3](backup/E2_three_window_input_opt3.ipynb) · [E2 opt2](backup/E2_three_window_input_opt2.ipynb) · [E2 opt1](backup/E2_three_window_input_opt1.ipynb) · [E2 partFT](backup/E2_three_window_input_partFT.ipynb) · [E2 full tuning](backup/E2_three_window_input_recipe.ipynb) | Test smaller updates and lighter Freq-MixStyle on 63 tied input weights |
| [E3 opt5](E3_convt_hierarchy_opt5.ipynb) · [E3 opt4](backup/E3_convt_hierarchy_opt4.ipynb) · [E3 redesign](backup/E3_convt_hierarchy_redesign.ipynb) · [E3 partFT](backup/E3_convt_hierarchy_partFT.ipynb) · [E3 full tuning](backup/E3_convt_hierarchy_recipe.ipynb) | Train three half-resolution gates with the original input |
| [E4 opt5](E4_three_windows_and_hierarchy_opt5.ipynb) · [E4 opt4](backup/E4_three_windows_and_hierarchy_opt4.ipynb) · [E4 opt3](backup/E4_three_windows_and_hierarchy_opt3.ipynb) · [E4 opt2](backup/E4_three_windows_and_hierarchy_opt2.ipynb) · [E4 opt1](backup/E4_three_windows_and_hierarchy_opt1.ipynb) · [E4 redesign](backup/E4_three_windows_and_hierarchy_redesign.ipynb) | Tune the tied input kernels and half-resolution gates with separate rates |
| [E4 partFT](backup/E4_three_windows_and_hierarchy_partFT.ipynb) · [E4 full tuning](backup/E4_three_windows_and_hierarchy_recipe_fullFT.ipynb) | Combine the three-window stem with the ConvT hierarchy and compare training scopes |
| [E5 opt5](E5_hierarchy_mean_only_opt5.ipynb) · [Original E5](backup/E5_hierarchy_mean_only_recipe.ipynb) | Use redesigned E4 with the direct mean and no GRU or mixer |
| [E6 opt5](E6_hierarchy_gru32_opt5.ipynb) · [Original E6](backup/E6_hierarchy_gru32_recipe.ipynb) | Compare a frozen and a trainable GRU-32 with redesigned E4 |
| [E7 opt3](E7_frequency_hierarchy_opt3.ipynb) · [E7 opt2](backup/E7_frequency_hierarchy_opt2.ipynb) · [E7 opt1](backup/E7_frequency_hierarchy_opt1.ipynb) · [E7 partFT](backup/E7_frequency_hierarchy_partFT.ipynb) · [E7 full tuning](backup/E7_frequency_hierarchy_recipe.ipynb) | Test the mixer, training-device loss weights and full-resolution frequency path |
| [E8 opt5](E8_three_windows_mean_only_opt5.ipynb) · [E8 opt2](backup/E8_three_windows_mean_only_opt2.ipynb) · [E8 opt1](backup/E8_three_windows_mean_only_opt1.ipynb) · [E8 partFT](backup/E8_three_windows_mean_only_partFT.ipynb) · [E8 full tuning](backup/E8_three_windows_mean_only_recipe.ipynb) | Match E2’s three-window input with the original ConvTs and direct mean |

The standard single-run recipe uses 20 epochs on the official 25% training split for seeds 17, 29, and 43. To run the first seed, set `SEEDS = (17,)` in the notebook. Add the other seeds later to reuse the finished seed and train the rest. After an interruption, rerun from the top to continue from the last saved epoch.

**[Opt5 readout results](result_analysis.md#opt5-gru-ablation).** Removing the GRU and mixer from redesigned E4 cost 0.203 percentage points. Adapting GRU-32 retained 60.337% accuracy and saved 21,888 FP16 bytes. To reproduce the comparison, upload E5, E6 and E8 individually and use **Run All**. Each notebook starts from NTU’s original checkpoint. E5 and E8 each train three seeds. E6 runs the same three seeds twice, first with the cropped GRU-32 frozen and then with it trainable. These notebooks support `opt5` by default and `pilot` for a seed-17 holdout. Use the archived versions for earlier modes. [Matched settings and comparisons](plan.md#opt5-readout-comparisons)

**E2–E4 opt5 is complete.** [Final scores](plan.md#opt5-scores) · [Matched controls and ablations](result_analysis.md#opt5-results). The best three-seed mean was **60.398%** for E4 `contrast-soft-mix20`. The paired interval for its difference from E0 includes zero.

**To reproduce E2–E4 opt5**, upload their three `_opt5.ipynb` notebooks and choose **Run All** for each, one at a time on a single GPU. Leave `RECIPE_MODE` and `RESULT_VARIANT` at `"opt5"`. Each notebook starts independently from NTU, reuses cached inputs and runs three new recipes with seeds 17, 29 and 43. No previous output folder is required. Use `pilot` for a seed-17 training-location holdout. [Opt5 settings and comparisons](plan.md#opt5-recipes)

**Opt4 is complete.** [Scores and paired comparisons](result_analysis.md#opt4-results) · [Previous recipes](plan.md#opt4-recipes). Use the archived opt4 notebooks to resume an opt4 run at its original path. Choosing an older mode in an opt5 notebook writes under `opt5/<mode>/`.

**Earlier E3 redesign.** From `backup/`, upload `E3_convt_hierarchy_redesign.ipynb` and select **Run All**. Default `final` mode runs `all10`, `half10` and `half20` sequentially with seeds 17, 29 and 43. It scores the untrained gates, evaluates the nine FP16 exports and checks two gate configurations per export. [Matched E4 comparison](plan.md#e3-redesign-with-a-single-input-window)

**Opt3 runs.** For E2 and E4 use the archived `_opt3.ipynb` files in `backup/`. For E7 use the active `_opt3.ipynb` file and use **Run All**. The default `opt3` mode scores initial controls, then runs three recipes sequentially for seeds 17, 29 and 43. Use `pilot` at `# TOD: CHOOSING` to screen them on held-out training locations with seed 17. The notebooks can run independently and reuse the existing feature cache. [Opt3 training settings](plan.md#opt3-recipes)

**Opt2 runs.** The E2, E4, E7 and E8 opt2 notebooks are archived in `backup/`. Upload the `_opt2.ipynb` file for E2, E4, E7 or E8 and select **Run All**. The default `opt2` mode scores each distinct initialization and trains three recipes with seeds 17, 29 and 43. E4 additionally tests two gate ablations. E7 exports and benchmarks a standalone frozen direct mean and checks it against the paired bypass for every fit. [Opt2 recipes and controls](plan.md#opt2-recipes)

**Opt1 runs.** The E2, E4, E7 and E8 `_opt1.ipynb` files are in `backup/`. Each opt1 notebook defaults to the three recipes below. [Recipe settings and training scopes](plan.md#opt1-recipes)

| Model | Default recipes |
| --- | --- |
| E2 | `micro-lr`, `short10`, `light-mask` |
| E4 redesign | `gate-only`, `residual-partFT`, `differential-lr` |
| E7 | `micro-lr`, `adaptive-mixer`, `small-mixer` |
| E8 | `micro-lr`, `stem-head`, `stem-head-diff` |

E1–E8 accept batches of training recipes. Find `# TOD: CHOOSING` in Section 1 to select the mode. Notebooks with `final_paral` show live progress per recipe. The archived E4 redesign, E6 and original E7 recipe notebooks default to sequential `final` mode and fine-tune all model parameters. [Recipe settings and result paths](plan.md)

The E2–E4, E7 and E8 partFT notebooks default to sequential `final` mode with `reference20`, `lower-lr`, and `cosine40` for seeds 17, 29, and 43.

E2 and E3 also offer a three-epoch pilot on held-out training locations. Use the chosen Hann-energy scaling in E2, E4, E5, E6, and E8. The original hierarchy uses a full-resolution weight of 0.97. The redesigned E3–E6 models keep each main path at 1 and initialize its three residual gates to zero.

| Files | Path |
|---|---|
| Uploaded notebooks | `/home/hw3961/DCASE2025_TASK1/` |
| Permanent TAU ZIP archives | `/home/hw3961/DCASE2025_TASK1/data/archives/` |
| Split lists, metadata, and NTU checkpoint | `/home/hw3961/DCASE2025_TASK1/data/dcase2025_assets/` |
| Extracted official split WAVs | `/scratch/hw3961/DCASE2025_TASK1/TAU-urban-acoustic-scenes-2022-mobile-development/audio/` |
| Temporary features, packages, and resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/` |
| E2–E6 and E8 opt5 results | `/home/hw3961/DCASE2025_TASK1/result/<experiment>/opt5/` |
| Opt5 resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/checkpoints/<experiment>/opt5/` |
| E2, E3 and E4 opt4 results | `/home/hw3961/DCASE2025_TASK1/result/<experiment>/opt4/` |
| Opt4 resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/checkpoints/<experiment>/opt4/` |
| Earlier E3 redesign results | `/home/hw3961/DCASE2025_TASK1/result/E3/redesign/final/` |
| Earlier E3 redesign resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/checkpoints/E3/redesign/final/` |
| E2, E4 and E7 opt3 results | `/home/hw3961/DCASE2025_TASK1/result/<experiment>/opt3/` |
| Opt3 resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/checkpoints/<experiment>/opt3/` |
| E2, E4, E7 and E8 opt2 results | `/home/hw3961/DCASE2025_TASK1/result/<experiment>/opt2/` |
| Opt2 resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/checkpoints/<experiment>/opt2/` |
| E2 opt1 default results | `/home/hw3961/DCASE2025_TASK1/result/E2/opt1/` |
| E4 opt1 default results | `/home/hw3961/DCASE2025_TASK1/result/E4/opt1/` |
| E7 opt1 default results | `/home/hw3961/DCASE2025_TASK1/result/E7/opt1/` |
| E8 opt1 default results | `/home/hw3961/DCASE2025_TASK1/result/E8/opt1/` |
| Earlier E4 redesign results | `/home/hw3961/DCASE2025_TASK1/result/E4/redesign/final/` |
| Earlier E7 partFT results | `/home/hw3961/DCASE2025_TASK1/result/E7/partFT/final/` |
| E0 results | `/home/hw3961/DCASE2025_TASK1/result/E0/` |
| E1–E8 result roots | `/home/hw3961/DCASE2025_TASK1/result/<experiment>/`, with mode folders inside the experiment or training variant |

The first data setup can download about 27.5 GB of [TAU archives](https://zenodo.org/records/6337421). Later runs reuse the ZIPs and existing WAVs. If scratch is cleared, rerun the setup cells to extract the required clips again. Run those cells in a network-enabled HPC session if your GPU session cannot download the sources. [NYU HPC storage](https://services.rt.nyu.edu/docs/hpc/storage/intro_and_data_management/)

## Results to share for analysis

Share the analysis ZIPs for completed experiments. They include predictions, scores, complexity, timing, and settings. Include the mode folder’s `recipe_comparison.csv`. For resumed runs, include `batches/run-*/training_timing.json` from each attempt. Only fresh batches write a timing copy directly in the mode folder. FP16 exports are saved in each run's `seed_<N>/` directories.

The [E4 redesign comparison](result_analysis.md#e4-redesign-results) covers the three full-model recipes, learned residual gates, measured complexity and the resumed H200/L40S run. [Recipe scores](result/E4/redesign/final/recipe_comparison.csv)

E7 opt1 keeps the paired `direct_mean.csv` predictions in each analysis ZIP. Its comparison CSV includes the mean FP16 hierarchy coefficient and accuracy changes against the direct mean. E8 opt1 records learning rates by parameter group in `training_history.csv`.

For the opt5 readout comparisons, download `result/E5/opt5/`, `result/E6/opt5/` and `result/E8/opt5/`. Keep the per-seed FP16 weights, recipe and diagnostic ZIPs, comparison CSV and timing records. The default diagnostic comparison CSVs have 13, 25 and 4 rows respectively.

For E2–E4 opt5, download `result/E2/opt5/`, `result/E3/opt5/` and `result/E4/opt5/`. Keep the FP16 weights with the analysis ZIPs. Each complete run produces three recipe summaries, nine scored exports and one diagnostics ZIP. The default diagnostic comparison CSVs have 10, 28 and 37 data rows respectively. The last cell lists the compact transfer option.

For opt4, download `result/E2/opt4/`, `result/E3/opt4/` and `result/E4/opt4/`. Each folder contains `recipe_comparison.csv`, the timing files, three recipe analysis ZIPs and `<experiment>_opt4_diagnostics.zip`. Keep the per-seed FP16 models for weight checks. E4 adds a `stem_off` control alongside `gates_off` and `half_only`. For these variants, mode-specific runs use subfolders under `opt4/`. Earlier results remain separate.

For E3 redesign, download `result/E3/redesign/final/`. For a smaller transfer, include `E3_redesign_final_diagnostics.zip`, the three recipe analysis ZIPs, `recipe_comparison.csv` and the timing files. The diagnostics compare each gates-off prediction file with zero update and check the half-only recipes against normal inference.

For opt3, download the entire `result/<experiment>/opt3/` folder, including the FP16 exports for weight checks. For a smaller transfer, send the three recipe analysis ZIPs, `<experiment>_opt3_diagnostics.zip`, `recipe_comparison.csv` and the timing files. Pilot results use `opt3/pilots/`. Older modes selected inside an opt3 notebook write to `opt3/<mode>/`, leaving previous batches untouched.

For opt2, download the entire `result/<experiment>/opt2/` folder. A smaller transfer includes the three recipe ZIPs, `<experiment>_opt2_diagnostics.zip`, `recipe_comparison.csv` and timing files. The diagnostics archive includes `diagnostics/comparison.csv`, zero-update predictions and any additional checks. `E7_opt2_diagnostics.zip` also contains the standalone FP16 direct-mean model, profile, latency and predictions. Include the FP16 exports for weight analysis. Selecting an older mode inside an opt2 notebook saves under `opt2/<mode>/` with `pilots/` for the holdout.

For the default opt1 runs, download each experiment’s entire `opt1/` folder. Each recipe has its own subfolder directly inside it. The other batch modes use `final/`, `final_paral/`, or `pilots/`. Single runs save under `single/`. These folders sit inside `result/<experiment>/` for full-model runs and inside `result/<experiment>/<variant>/` when `RESULT_VARIANT` is set. For example, E5 final uses `result/E5/final/` and E3 partFT final uses `result/E3/partFT/final/`.

In notebooks with a legacy path option, set `USE_LEGACY_RESULT_PATHS = True` to resume an older unlabeled `single` or `final` run saved directly under its experiment or variant root. Scratch checkpoints follow the same folder structure.
