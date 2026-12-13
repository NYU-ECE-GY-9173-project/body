# E4 redesign checklist

[Experiment plan](plan.md#e4-redesign-with-zero-initialized-residual-gates) · [Full redesign notebook](backup/E4_three_windows_and_hierarchy_redesign.ipynb) · [Opt1 notebook](backup/E4_three_windows_and_hierarchy_opt1.ipynb) · [Opt2 notebook](backup/E4_three_windows_and_hierarchy_opt2.ipynb) · [Opt3 notebook](backup/E4_three_windows_and_hierarchy_opt3.ipynb) · [Opt4 notebook](backup/E4_three_windows_and_hierarchy_opt4.ipynb) · [Opt5 notebook](E4_three_windows_and_hierarchy_opt5.ipynb) · [Paired results](result_analysis.md#e4-redesign-results)

## Architecture

- [x] Stack all three log-mel maps into one input. Keep the joint stem, frequency mean and GRU-64.
- [x] Preserve NTU’s 3-tap pair in ConvT 1 and 5-tap pairs in ConvTs 2a and 2b. Green marks the changed blocks.

![Vertical overview of redesigned E4. Tensor sizes appear beside each arrow from the waveform through both parallel ConvTs and the two readout paths to ten logits.](figures/experiment-e4-redesign.png)

## Inside the redesigned ConvT

- [x] Keep the main coefficient at one. Add a signed gate for each of the two average-pooled paths and the max-pool path in every block.
- [x] Initialize all nine gates and the short- and medium-window stem slices to zero. The [two-clip check](result/E4/redesign/final/lower-lr/init_checks.json) found zero maximum FP32 logit difference from NTU.

![Original softmax fusion versus a main path and three signed residuals. The tables trace pooling, both grouped convolutions and output alignment for each block.](figures/experiment-e4-redesign-details.png)

<details>
<summary>Original E4 diagrams for comparison</summary>

![Original E4 with four-lane softmax fusion and a GRU-64 readout.](figures/experiment-e4.png)

![Original E4 module details, including cropped three-tap kernels and four softmax weights per block.](figures/experiment-e4-details.png)

</details>

## Accuracy and inference cost

- [x] Verify [E4 opt4](result_analysis.md#opt4-results). The best normal mean was **60.339%**. With the low-rate three-gate recipe, disabling the gates raised the mean from 60.337% to 60.386%.
- [x] Compare the [three opt5 recipes](plan.md#opt5-recipes) with matched E2, E3 and E0 controls. E4 `contrast-soft-mix20` averaged **60.398%** overall and **57.263%** on unseen devices. Its overall interval against E0 includes zero.
- [x] Check the [opt5 ablations](result_analysis.md#opt5-input-and-gate-ablations). At MixStyle probability 0.2, disabling the gates reduced unseen-device accuracy by 0.138 pp. The full E4 export still fits both budgets.

- [x] Compare [original E4](result/E4/recipe_comparison.csv), [redesigned E4](result/E4/redesign/final/recipe_comparison.csv) and [E2](result/E2/recipe_comparison.csv) under the same full fine-tuning recipes. At `lower-lr`, E4 rose from **57.16% to 59.70%**. E2 scored **59.71%**.
- [x] Compare training scopes on the redesigned network. The completed HPC notebook reported **59.89%** for `gate-only`, **59.30%** for `residual-partFT` and **59.50%** for `differential-lr`. These are development-test means over seeds 17, 29 and 43.
- [x] Check the [export profile](result/E4/redesign/final/lower-lr/seed_17/complexity.json). All nine full redesign exports used **125,924 FP16 bytes** and **13,967,964 model MACs per clip**. That leaves 2,076 bytes and 16,032,036 MACs under the project limits.

![E4 accuracy by recipe and percentage of each hardware budget used. The upper plot compares architectures, while the lower plot compares training scopes on the redesign.](figures/e4-redesign-results.png)

The opt1 means come from the notebook output on NYU HPC. Its per-seed files are stored under `/home/hw3961/DCASE2025_TASK1/result/E4/opt1/`.
