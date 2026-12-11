# DCASE 2025 Task 1

Machine Listening course project on low-complexity acoustic scene classification with device information. The experiments start from SNTL-NTU’s `task1_1.ckpt` and compare three-window log-mel input, a multiresolution ConvT block, and GRU readouts.

The [experiment plan](plan.md) includes the model diagrams, checkpoint initialization, evaluation protocol, and A100 budget. [Result analysis](result_analysis.md)

## Run on NYU HPC

Upload the notebooks you want to run to `/home/hw3961/DCASE2025_TASK1/`. Open a Python notebook session on one A100, H100, or H200 and select **Run All**. Sections 1 and 2 can also run in a CPU session to prepare the data.

| Notebook | Experiment |
|---|---|
| [E0](E0_reproduce_NTU.ipynb) | Score the released NTU checkpoint |
| [E1](E1_finetune_NTU.ipynb) | Fine-tune the original NTU architecture |
| [E2](E2_three_window_input_recipe.ipynb) | Stack three log-mel windows at the input |
| [E3 partFT](E3_convt_hierarchy_partFT.ipynb) · [E3 full tuning](backup/E3_convt_hierarchy_recipe.ipynb) | Compare tuning the replacement ConvT lanes and gates with full-network fine-tuning |
| [E4](E4_three_windows_and_hierarchy_recipe.ipynb) | Combine E2 and E3 |
| [E5](E5_hierarchy_mean_only.ipynb) | Use E4 with a mean-only head |
| [E6](E6_hierarchy_gru32.ipynb) | Use E4 with a 32-unit GRU |
| [E7](E7_frequency_hierarchy.ipynb) | Replace E1’s recurrent branch with a frequency hierarchy |
| [E8](E8_three_windows_mean_only.ipynb) | Use E2 with the mean-only head |

The single-run schedule uses 20 epochs on the official 25% training split for seeds 17, 29, and 43. To run the first seed now, set `SEEDS = (17,)` in each notebook. Add the other seeds later to reuse the finished seed and train the rest. After an interruption, rerun from the top to continue from the last saved epoch.

The E2–E4 recipe notebooks also accept a batch of training recipes. Find `# TOD: CHOOSING` in Section 1 to select the pilot or final mode. The originals are in [backup](backup/). [Recipe settings and result paths](plan.md)

E2 and E3 also offer a three-epoch pilot on held-out training locations. Use the chosen Hann-energy scaling in E2, E4, E5, E6, and E8. Use the chosen initial gate weight in E3–E7. The default final runs use Hann-energy scaling and an initial full-resolution lane weight of 0.97.

| Files | Path |
|---|---|
| Uploaded notebooks | `/home/hw3961/DCASE2025_TASK1/` |
| Permanent TAU ZIP archives | `/home/hw3961/DCASE2025_TASK1/data/archives/` |
| Split lists, metadata, and NTU checkpoint | `/home/hw3961/DCASE2025_TASK1/data/dcase2025_assets/` |
| Extracted official split WAVs | `/scratch/hw3961/DCASE2025_TASK1/TAU-urban-acoustic-scenes-2022-mobile-development/audio/` |
| Temporary features, packages, and resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/` |
| E0 results | `/home/hw3961/DCASE2025_TASK1/result/E0/` |
| E1–E8 results and FP16 models | `/home/hw3961/DCASE2025_TASK1/result/<experiment>/`, with one `seed_<N>/` folder per run |

The first data setup can download about 27.5 GB of [TAU archives](https://zenodo.org/records/6337421). Later runs reuse the ZIPs and existing WAVs. If scratch is cleared, rerun the setup cells to extract the required clips again. Run those cells in a network-enabled HPC session if your GPU session cannot download the sources. [NYU HPC storage](https://services.rt.nyu.edu/docs/hpc/storage/intro_and_data_management/)

## Results to share for analysis

Send the `result/<experiment>/<experiment>_analysis.zip` archives for the completed experiments. They include per-clip predictions, accuracy and log loss, model complexity, timing, and run settings. E1–E8 also include per-seed training histories and a summary. Trained weights are saved separately as `result/<experiment>/seed_<N>/model_fp16.pt`. E2 pilot results use `result/E2/pilots/<setting>/`. E3 partFT saves each recipe’s analysis ZIP under `result/E3/partFT/<mode>/<recipe>/`, with `pilots` for the pilot mode. Share the ZIPs and the batch’s `recipe_comparison.csv` and `training_timing.json` when available.
