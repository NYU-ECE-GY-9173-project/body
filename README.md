# DCASE 2025 Task 1

Machine Listening course project on low-complexity acoustic scene classification with device information. The experiments start from SNTL-NTU’s `task1_1.ckpt` and compare three-window log-mel input, a multiresolution ConvT block, and GRU readouts.

The [experiment plan](plan.md) includes the model diagrams, checkpoint initialization, evaluation protocol, and A100 budget. The measured accuracy, hardware costs, and recipe comparisons are documented separately. [Result analysis](result_analysis.md)

## Run on NYU HPC

Upload the notebooks you want to run to `/home/hw3961/DCASE2025_TASK1/`. Open a Python notebook session on one A100, H100, H200 or L40S and select **Run All**. Sections 1 and 2 can also run in a CPU session to prepare the data.

| Notebook | Experiment |
|---|---|
| [E0](E0_reproduce_NTU.ipynb) | Score the released NTU checkpoint |
| [E1](E1_finetune_NTU_recipe.ipynb) | Fine-tune the original NTU architecture |
| [E2 opt2](E2_three_window_input_opt2.ipynb) · [E2 opt1](backup/E2_three_window_input_opt1.ipynb) · [E2 partFT](backup/E2_three_window_input_partFT.ipynb) · [E2 full tuning](backup/E2_three_window_input_recipe.ipynb) | Tune 126 stem weights with a smaller learning rate, fewer epochs or no MixStyle |
| [E3 partFT](E3_convt_hierarchy_partFT.ipynb) · [E3 full tuning](backup/E3_convt_hierarchy_recipe.ipynb) | Compare tuning the replacement ConvT lanes and gates with full-network fine-tuning |
| [E4 opt2](E4_three_windows_and_hierarchy_opt2.ipynb) · [E4 opt1](backup/E4_three_windows_and_hierarchy_opt1.ipynb) · [E4 redesign](backup/E4_three_windows_and_hierarchy_redesign.ipynb) | Tune stem and gate learning rates independently and test the residual paths |
| [E4 partFT](backup/E4_three_windows_and_hierarchy_partFT.ipynb) · [E4 full tuning](backup/E4_three_windows_and_hierarchy_recipe_fullFT.ipynb) | Combine the three-window stem with the ConvT hierarchy and compare training scopes |
| [E5](E5_hierarchy_mean_only_recipe.ipynb) | Use E4 with a mean-only head |
| [E6](E6_hierarchy_gru32_recipe.ipynb) | Use E4 with a 32-unit GRU |
| [E7 opt2](E7_frequency_hierarchy_opt2.ipynb) · [E7 opt1](backup/E7_frequency_hierarchy_opt1.ipynb) · [E7 partFT](backup/E7_frequency_hierarchy_partFT.ipynb) · [E7 full tuning](backup/E7_frequency_hierarchy_recipe.ipynb) | Compare two hierarchy weights and learning rates with a standalone direct mean |
| [E8 opt2](E8_three_windows_mean_only_opt2.ipynb) · [E8 opt1](backup/E8_three_windows_mean_only_opt1.ipynb) · [E8 partFT](backup/E8_three_windows_mean_only_partFT.ipynb) · [E8 full tuning](backup/E8_three_windows_mean_only_recipe.ipynb) | Match E2’s stem-only recipes with a mean-only readout |

The standard single-run recipe uses 20 epochs on the official 25% training split for seeds 17, 29, and 43. To run the first seed, set `SEEDS = (17,)` in the notebook. Add the other seeds later to reuse the finished seed and train the rest. After an interruption, rerun from the top to continue from the last saved epoch.

**Opt2 runs.** Upload the `_opt2.ipynb` file for E2, E4, E7 or E8 and select **Run All**. The default `opt2` mode scores each distinct initialization and trains three recipes with seeds 17, 29 and 43. E4 additionally tests two gate ablations. E7 exports and benchmarks a standalone frozen direct mean and checks it against the paired bypass for every fit. [Opt2 recipes and controls](plan.md#opt2-recipes)

**Opt1 runs.** The E2, E4, E7 and E8 `_opt1.ipynb` files are in `backup/`. Each opt1 notebook defaults to the three recipes below. [Recipe settings and training scopes](plan.md#opt1-recipes)

| Model | Default recipes |
| --- | --- |
| E2 | `micro-lr`, `short10`, `light-mask` |
| E4 redesign | `gate-only`, `residual-partFT`, `differential-lr` |
| E7 | `micro-lr`, `adaptive-mixer`, `small-mixer` |
| E8 | `micro-lr`, `stem-head`, `stem-head-diff` |

E1–E8 accept batches of training recipes. Find `# TOD: CHOOSING` in Section 1 to select the mode. The active recipe notebooks show live progress for each recipe in `final_paral`. The archived E4 redesign, E6 and original E7 recipe notebooks default to sequential `final` mode and fine-tune all model parameters. [Recipe settings and result paths](plan.md)

The E2–E4, E7 and E8 partFT notebooks default to sequential `final` mode with `reference20`, `lower-lr`, and `cosine40` for seeds 17, 29, and 43.

E2 and E3 also offer a three-epoch pilot on held-out training locations. Use the chosen Hann-energy scaling in E2, E4, E5, E6, and E8. Use the chosen initial gate weight in E3–E7. The original hierarchy uses a full-resolution weight of 0.97. E4 redesign keeps the main path at 1 and initializes the three residual gates to zero.

| Files | Path |
|---|---|
| Uploaded notebooks | `/home/hw3961/DCASE2025_TASK1/` |
| Permanent TAU ZIP archives | `/home/hw3961/DCASE2025_TASK1/data/archives/` |
| Split lists, metadata, and NTU checkpoint | `/home/hw3961/DCASE2025_TASK1/data/dcase2025_assets/` |
| Extracted official split WAVs | `/scratch/hw3961/DCASE2025_TASK1/TAU-urban-acoustic-scenes-2022-mobile-development/audio/` |
| Temporary features, packages, and resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/` |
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

For opt2, download the entire `result/<experiment>/opt2/` folder. A smaller transfer includes the three recipe ZIPs, `<experiment>_opt2_diagnostics.zip`, `recipe_comparison.csv` and timing files. The diagnostics archive includes `diagnostics/comparison.csv`, zero-update predictions and any additional checks. `E7_opt2_diagnostics.zip` also contains the standalone FP16 direct-mean model, profile, latency and predictions. Include the FP16 exports for weight analysis. Selecting an older mode inside an opt2 notebook saves under `opt2/<mode>/` with `pilots/` for the holdout.

For the default opt1 runs, download each experiment’s entire `opt1/` folder. Each recipe has its own subfolder directly inside it. The other batch modes use `final/`, `final_paral/`, or `pilots/`. Single runs save under `single/`. These folders sit inside `result/<experiment>/` for full-model runs and inside `result/<experiment>/<variant>/` when `RESULT_VARIANT` is set. For example, E5 final uses `result/E5/final/` and E3 partFT final uses `result/E3/partFT/final/`.

In notebooks with a legacy path option, set `USE_LEGACY_RESULT_PATHS = True` to resume an older unlabeled `single` or `final` run saved directly under its experiment or variant root. Scratch checkpoints follow the same folder structure.
