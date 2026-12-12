# DCASE 2025 Task 1

Machine Listening course project on low-complexity acoustic scene classification with device information. The experiments start from SNTL-NTU’s `task1_1.ckpt` and compare three-window log-mel input, a multiresolution ConvT block, and GRU readouts.

The [experiment plan](plan.md) includes the model diagrams, checkpoint initialization, evaluation protocol, and A100 budget. The measured accuracy, hardware costs, and recipe comparisons are documented separately. [Result analysis](result_analysis.md)

## Run on NYU HPC

Upload the notebooks you want to run to `/home/hw3961/DCASE2025_TASK1/`. Open a Python notebook session on one A100, H100, H200 or L40S and select **Run All**. Sections 1 and 2 can also run in a CPU session to prepare the data.

| Notebook | Experiment |
|---|---|
| [E0](E0_reproduce_NTU.ipynb) | Score the released NTU checkpoint |
| [E1](E1_finetune_NTU_recipe.ipynb) | Fine-tune the original NTU architecture |
| [E2 partFT](E2_three_window_input_partFT.ipynb) · [E2 full tuning](backup/E2_three_window_input_recipe.ipynb) | Stack three log-mel windows and compare stem-only with full-network fine-tuning |
| [E3 partFT](E3_convt_hierarchy_partFT.ipynb) · [E3 full tuning](backup/E3_convt_hierarchy_recipe.ipynb) | Compare tuning the replacement ConvT lanes and gates with full-network fine-tuning |
| [E4 redesign](E4_three_windows_and_hierarchy_redesign.ipynb) | Fine-tune the three-window model with intact NTU kernels and zero-initialized residual gates |
| [E4 partFT](backup/E4_three_windows_and_hierarchy_partFT.ipynb) · [E4 full tuning](backup/E4_three_windows_and_hierarchy_recipe_fullFT.ipynb) | Combine the three-window stem with the ConvT hierarchy and compare training scopes |
| [E5](E5_hierarchy_mean_only_recipe.ipynb) | Use E4 with a mean-only head |
| [E6](E6_hierarchy_gru32_recipe.ipynb) | Use E4 with a 32-unit GRU |
| [E7 partFT](E7_frequency_hierarchy_partFT.ipynb) · [E7 full tuning](backup/E7_frequency_hierarchy_recipe.ipynb) | Compare training the frequency hierarchy alone with full tuning and a direct-mean bypass |
| [E8 partFT](E8_three_windows_mean_only_partFT.ipynb) · [E8 full tuning](backup/E8_three_windows_mean_only_recipe.ipynb) | Use E2 with the mean-only head and compare stem-only with full-network fine-tuning |

The standard single-run recipe uses 20 epochs on the official 25% training split for seeds 17, 29, and 43. To run the first seed, set `SEEDS = (17,)` in the notebook. Add the other seeds later to reuse the finished seed and train the rest. After an interruption, rerun from the top to continue from the last saved epoch.

E1–E8 accept batches of training recipes. Find `# TOD: CHOOSING` in Section 1 to select the mode. The active recipe notebooks show live progress for each recipe in `final_paral`. The E4 redesign, E6 and original E7 recipe notebooks default to sequential `final` mode and fine-tune all model parameters. [Recipe settings and result paths](plan.md)

The E2–E4, E7 and E8 partFT notebooks default to sequential `final` mode with `reference20`, `lower-lr`, and `cosine40` for seeds 17, 29, and 43.

E2 and E3 also offer a three-epoch pilot on held-out training locations. Use the chosen Hann-energy scaling in E2, E4, E5, E6, and E8. Use the chosen initial gate weight in E3–E7. The original hierarchy uses a full-resolution weight of 0.97. E4 redesign keeps the main path at 1 and initializes the three residual gates to zero.

| Files | Path |
|---|---|
| Uploaded notebooks | `/home/hw3961/DCASE2025_TASK1/` |
| Permanent TAU ZIP archives | `/home/hw3961/DCASE2025_TASK1/data/archives/` |
| Split lists, metadata, and NTU checkpoint | `/home/hw3961/DCASE2025_TASK1/data/dcase2025_assets/` |
| Extracted official split WAVs | `/scratch/hw3961/DCASE2025_TASK1/TAU-urban-acoustic-scenes-2022-mobile-development/audio/` |
| Temporary features, packages, and resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/` |
| E4 redesign default results | `/home/hw3961/DCASE2025_TASK1/result/E4/redesign/final/` |
| E7 partFT default results | `/home/hw3961/DCASE2025_TASK1/result/E7/partFT/final/` |
| E0 results | `/home/hw3961/DCASE2025_TASK1/result/E0/` |
| E1–E8 result roots | `/home/hw3961/DCASE2025_TASK1/result/<experiment>/`, with mode folders inside the experiment or training variant |

The first data setup can download about 27.5 GB of [TAU archives](https://zenodo.org/records/6337421). Later runs reuse the ZIPs and existing WAVs. If scratch is cleared, rerun the setup cells to extract the required clips again. Run those cells in a network-enabled HPC session if your GPU session cannot download the sources. [NYU HPC storage](https://services.rt.nyu.edu/docs/hpc/storage/intro_and_data_management/)

## Results to share for analysis

Share the analysis ZIPs for completed experiments. They include predictions, scores, complexity, timing, and settings. Include the mode folder’s `recipe_comparison.csv`. For resumed runs, include `batches/run-*/training_timing.json` from each attempt. Only fresh batches write a timing copy directly in the mode folder. FP16 exports are saved in each run's `seed_<N>/` directories.

The [E4 redesign comparison](result_analysis.md#e4-redesign-results) covers the three full-model recipes, learned residual gates, measured complexity and the resumed H200/L40S run. [Recipe scores](result/E4/redesign/final/recipe_comparison.csv)

E7 partFT trains the 1,040 new hierarchy parameters. The default `recipe_comparison.csv` reports differences from the saved full E7 means and from the direct frequency mean on the same clips. The notebook includes the full E7 reference scores. Each analysis ZIP includes the bypass predictions in `direct_mean.csv`.

New recipe batches save under `final/`, `final_paral/`, or `pilots/`. Single runs save under `single/`. These folders sit inside `result/<experiment>/` for full-model runs and inside `result/<experiment>/<variant>/` when `RESULT_VARIANT` is set. For example, E5 final uses `result/E5/final/` and E3 partFT final uses `result/E3/partFT/final/`.

In notebooks with a legacy path option, set `USE_LEGACY_RESULT_PATHS = True` to resume an older unlabeled `single` or `final` run saved directly under its experiment or variant root. Scratch checkpoints follow the same folder structure.
