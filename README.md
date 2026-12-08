# DCASE 2025 Task 1

Machine Listening course project on low-complexity acoustic scene classification with device information. The experiments start from SNTL-NTU’s `task1_1.ckpt` and compare three-window log-mel input, a multiresolution ConvT block, and GRU readouts.

The [experiment plan](plan.md) includes the model diagrams, checkpoint initialization, evaluation protocol, and A100 budget.

## Run on NYU HPC

Upload [E0 · Reproduce NTU](E0_reproduce_NTU.ipynb) and [E1 · Fine-tune NTU](E1_finetune_NTU.ipynb) to `/home/hw3961/DCASE2025_TASK1/`. Open a Python notebook session on one A100 and select **Run All**. E0 evaluates the released checkpoint. E1 fine-tunes it on the official 25% training split and scores the final FP16 exports for seeds 17, 29, and 43.

| Files | Path |
|---|---|
| Uploaded notebooks | `/home/hw3961/DCASE2025_TASK1/` |
| Permanent TAU ZIP archives | `/home/hw3961/DCASE2025_TASK1/data/archives/` |
| Split lists, metadata, and NTU checkpoint | `/home/hw3961/DCASE2025_TASK1/data/dcase2025_assets/` |
| Extracted official split WAVs | `/scratch/hw3961/DCASE2025_TASK1/TAU-urban-acoustic-scenes-2022-mobile-development/audio/` |
| Temporary features, packages, and resume checkpoints | `/scratch/hw3961/DCASE2025_TASK1/` |
| E0 results | `/home/hw3961/DCASE2025_TASK1/result/E0/` |
| E1 results and FP16 models | `/home/hw3961/DCASE2025_TASK1/result/E1/`, with one `seed_<N>/` folder per run |

The first data setup can download about 27.5 GB of [TAU archives](https://zenodo.org/records/6337421). Later runs reuse the ZIPs and existing WAVs. If scratch is cleared, rerun the setup cells to extract the required clips again. Run those cells in a network-enabled HPC session if your GPU session cannot download the sources. [NYU HPC storage](https://services.rt.nyu.edu/docs/hpc/storage/intro_and_data_management/)

## Results to share for analysis

Send `result/E0/E0_analysis.zip` and `result/E1/E1_analysis.zip` from the permanent project directory. They include per-clip predictions, accuracy and log loss, model complexity, timing, and run settings. E1 also includes per-seed training histories and a summary. The trained weights are saved separately as `result/E1/seed_<N>/model_fp16.pt`.
