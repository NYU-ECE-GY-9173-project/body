# DCASE 2025 Task 1 experiment plan

Start from SNTL-NTU’s `task1_1.ckpt`, the shared CNN–GRU from its highest-scoring submission. Run **seven modified models (E2–E8)**, a matched fine-tuning control (E1), and a checkpoint reproduction (E0). E2 changes the input representation and retrains the widened stem. E3 replaces and retrains the learnable ConvT pairs. These are the two modifications required by the course proposal guide. E4 combines them. E5–E8 test the value of recurrence. The input windows and four-lane block follow slides 10–12 of `Task1_proposal.pptx` in the course workspace. [NTU release][ntu] · [DCASE results][results]

## Results at a glance

**[Final opt5 results](#opt5-scores).** E4 `contrast-soft-mix20` had the highest mean development-test accuracy at **60.398%**. It led E0 by **0.037 percentage points (pp)** and the previous leader, E2 opt4, by **0.008 pp**. Both paired 95% intervals include zero. E2 opt4 remains the lower-cost choice among the modified models near 60.4%.

**[Does the redesigned ConvT make the GRU redundant?](#opt5-gru-ablation)** The matched opt5 runs still favor the GRU. Removing it and its mixer cost **0.203 pp** with the redesign. Reducing it to 32 units and adapting it cost **0.061 pp** while saving **21,888 FP16 bytes**.

**[Opt4 results](#opt4-scores).** E2 `contrast-low10` led at **60.390%**. Its gain over the released E0 checkpoint was **+0.029 percentage points** using unrounded scores. The paired 95% interval included zero.

**[Opt4 and opt5 complexity check](#opt4-and-opt5-complexity-check).** All 66 individual FP16 exports met both Task 1 model limits. The MAC count starts at the log-mel tensor. Waveform-to-logits latency includes the time to compute it.

**[E3 redesign](#e3-redesign-scores).** Training three half-resolution gates for ten epochs originally scored **60.270%**. All three single-window recipes outscored their matched E4 opt3 runs.

**[Opt3 results](#opt3-scores).** E2 `contrast10` was the highest-scoring fine-tuned model at **60.303%**, 0.057 percentage points (pp) below E0. E4 `both10` reached **60.080%** and E7 `device-balanced` reached **60.111%**. E0 remained first overall at **60.360%**. [Detailed comparisons](result_analysis.md#opt3-results)

**Previous batches.** [E2 opt2](#e2-opt2-scores) · [E4 opt2](#e4-opt2-scores) · [E7 opt2](#e7-opt2-scores) · [E8 opt2](#e8-opt2-scores)

**Opt1 results.** [E7 and its frozen direct mean](#e7-opt1-scores) · [E4 and E8 versus their previous best](#e4-and-e8-opt1-scores) · [E2, E4 and E8 accuracy and cost on L40S](result_analysis.md#opt1-accuracy-and-inference-cost)

Development-test scores for the original 20-epoch E1–E8 runs are means over seeds 17, 29, and 43. E0 is a single checkpoint evaluation. Latency is the mean of each run’s batch-one waveform-to-logits median on one H200. [Detailed result analysis](result_analysis.md)

| Experiment | Macro accuracy (%) | Unseen-device accuracy (%) | FP16 bytes | Model MACs/clip (M) | H200 latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 | 60.36 | 57.01 | 116,342 | 10.90 | 1.705 |
| E1 | 59.35 | 55.80 | 116,342 | 10.90 | 1.703 |
| E2 | 59.47 | 55.76 | 116,594 | 11.97 | 2.023 |
| E3 | 57.91 | 54.26 | 122,222 | 12.21 | 2.816 |
| E4 | 58.15 | 54.31 | 122,474 | 13.28 | 3.018 |
| E5 | 57.80 | 53.59 | 90,984 | 12.84 | 2.808 |
| E6 | 58.07 | 54.34 | 100,586 | 12.97 | 2.931 |
| E7 | 59.20 | 55.38 | 86,934 | 10.48 | 1.819 |
| E8 | 59.51 | 55.58 | 85,104 | 11.53 | 1.775 |

![Development-test macro accuracy for the matched E0–E8 experiments.](figures/development_test_accuracy.png)

### Opt5 scores

Each row shows the normal FP16 recipe with the highest mean across seeds 17, 29 and 43 for that experiment. Deltas use unrounded scores. All runs started from NTU’s checkpoint. E0 scored 60.360% overall and 57.010% on unseen devices.

| Model | Best opt5 recipe | Macro (%) | Δ vs opt4 best (pp) | Δ vs E0 (pp) | Unseen (%) | Log loss ↓ | L40S ms/clip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt5/recipe_comparison.csv) | `contrast-low5` | 60.381 | −0.009 | +0.020 | 57.077 | 1.11361 | 1.433 |
| [E3](result/E3/opt5/recipe_comparison.csv) | `half-soft10` | 60.361 | −0.002 | +0.001 | 57.044 | 1.11466 | 1.962 |
| [E4](result/E4/opt5/recipe_comparison.csv) | `contrast-soft-mix20` | **60.398** | +0.058 | +0.037 | 57.263 | 1.11279 | 2.177 |

![Opt5 changes in overall and unseen-device macro accuracy versus E0 with paired 95% recording-location intervals.](figures/opt5-paired-accuracy.svg)

The original 27 E2–E4 exports passed the size and MAC limits. The three batches took **61.54 minutes** on one L40S, including evaluation and diagnostics. [Nine recipes and paired comparisons](result_analysis.md#opt5-results) · [Training settings](#opt5-recipes)

### Opt5 GRU ablation

All six rows use the same three windows and Freq-MixStyle probability of 0.2. E2 uses `contrast-mix20` here to match E8. Each row averages seeds 17, 29 and 43. The two direct-mean models remove both the GRU and its mixer.

| Model | ConvT | Readout | Macro (%) | Unseen (%) | FP16 bytes | MMACs/clip | L40S ms/clip |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt5/contrast-mix20/summary.json) | NTU | GRU-64 | 60.358 | 57.165 | 116,594 | 11.967 | 1.447 |
| [E8](result/E8/opt5/contrast-mix20/summary.json) | NTU | Direct mean | 60.195 | 56.953 | 85,104 | 11.526 | 1.262 |
| [E4](result/E4/opt5/contrast-soft-mix20/summary.json) | Redesigned | GRU-64 | **60.398** | **57.263** | 125,924 | 13.968 | 2.177 |
| [E5](result/E5/opt5/contrast-soft-mix20/summary.json) | Redesigned | Direct mean | 60.195 | 56.993 | 94,434 | 13.527 | 2.010 |
| [E6](result/E6/opt5/contrast-soft-mix20/summary.json) | Redesigned | Frozen GRU-32 | 60.316 | 57.145 | 104,036 | 13.662 | 2.177 |
| [E6](result/E6/opt5/contrast-soft-mix20-gru32/summary.json) | Redesigned | Adapted GRU-32 | 60.337 | 57.148 | 104,036 | 13.662 | 2.168 |

![Change in macro accuracy after removing or shrinking the GRU, with paired 95% recording-location intervals.](figures/opt5-gru-ablation.png)

The removal penalty was 0.203 pp with redesigned ConvT and 0.164 pp with NTU ConvT. Their difference was **−0.039 pp** with a paired 95% interval of **[−0.102, +0.021]** for `(E5 − E4) − (E8 − E2)`. There is no clear evidence that the redesign reduces reliance on the GRU. The follow-up runs took **28.57 minutes** on one L40S. [Paired analysis and model choice](result_analysis.md#opt5-gru-ablation) · [Readout settings](#opt5-readout-comparisons)

### Opt4 scores

Best normal FP16 export by mean development-test macro accuracy across seeds 17, 29 and 43. E0 scored 60.360%. Deltas use unrounded scores. E3’s reference is the original redesign. E2 and E4 use their opt3 bests.

| Model | Best recipe | Macro (%) | Δ vs previous best (pp) | Δ vs E0 (pp) | Unseen (%) | Log loss ↓ | L40S ms/clip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt4/recipe_comparison.csv) | `contrast-low10` | **60.390** | +0.086 | +0.029 | 57.131 | 1.11298 | 1.465 |
| [E3](result/E3/opt4/recipe_comparison.csv) | `half-low10` | 60.364 | +0.094 | +0.003 | 57.061 | 1.11552 | 1.974 |
| [E4](result/E4/opt4/recipe_comparison.csv) | `contrast-all-low10` | 60.339 | +0.259 | −0.021 | 57.131 | 1.11744 | 2.163 |

![Opt4 changes from E0 and each previous best with paired 95% recording-location intervals.](figures/opt4-paired-accuracy.svg)

All 27 exports met both limits. The three batches took 60.61 minutes on one L40S, including training, scoring and diagnostics. [All nine recipes, uncertainty and ablations](result_analysis.md#opt4-results) · [Opt4 settings](#opt4-recipes)

### Opt3 scores

Best standard export recipe by mean development-test macro accuracy over seeds 17, 29 and 43. Changes use unrounded means. The last column gives batch-one waveform-to-logits latency on the same L40S.

| Experiment | Opt3 recipe | Opt2 reference | Macro (%) | Δ vs opt2 (pp) | Unseen (%) | Log loss ↓ | L40S (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt3/recipe_comparison.csv) | `contrast10` | `micro10` | **60.303** | +0.207 | 57.071 | 1.11229 | 1.442 |
| [E4](result/E4/opt3/recipe_comparison.csv) | `both10` | `micro-both` | **60.080** | +0.028 | 56.576 | 1.12421 | 2.205 |
| [E7](result/E7/opt3/recipe_comparison.csv) | `device-balanced` | `small-micro` | **60.111** | +0.019 | 56.603 | 1.12422 | 1.291 |

![Opt3 versus the previous best and E0 on overall and unseen-device accuracy, with paired 95% recording-location intervals.](figures/opt3-paired-accuracy.png)

E2 gained **0.522 pp** on unseen devices over its opt2 reference. All three overall gains have intervals that include zero. [All nine recipes, controls and inference costs](result_analysis.md#opt3-results) · [Training settings](#opt3-recipes)

### E3 redesign scores

Standard FP16 export means on development-test over seeds 17, 29 and 43. The last column compares the single-window E3 model with the matched three-window E4 opt3 model. Both ran on the same L40S.

| E3 recipe | Trainable gates | Macro (%) | Unseen (%) | Log loss ↓ | Matched E4 | E3 − E4 (pp) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `all10` | 9 | 60.221 | 56.933 | 1.12111 | `both10` | +0.140 |
| `half10` | 3 | **60.270** | **57.030** | **1.11773** | `half10` | +0.193 |
| `half20` | 3 | 60.254 | 57.027 | 1.11970 | `half20` | +0.265 |

E0 scored 60.360%. A separate check retained only the half-resolution gates at inference after `all10` training and scored **60.347%**. [Scores](result/E3/redesign/final/recipe_comparison.csv) · [Diagnostic comparisons](result/E3/redesign/final/diagnostics/comparison.csv) · [Paired analysis](result_analysis.md#e3-redesign-results)

### E1, E3 and E7 recipe scores

Mean development-test accuracy across seeds 17, 29, and 43. E1 and E3 used `final_paral` with zero DataLoader workers. Full E7 used `final` with three workers. [E1 and E3 analysis](result_analysis.md#e1-and-e3-parallel-recipe-results) · [E7 analysis](result_analysis.md#e7-final-recipe-results)

| Recipe | E1 macro (%) | E3 macro (%) | E7 macro (%) | E1 unseen (%) | E3 unseen (%) | E7 unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.36 | 57.96 | 59.20 | 55.78 | 54.17 | 55.38 |
| `lower-lr` | **59.67** | 57.06 | **59.65** | **56.09** | 53.50 | **56.25** |
| `cosine40` | 59.31 | **58.21** | 59.36 | 55.50 | **54.18** | 55.67 |

### Original E4, E5 and E6 recipe scores

Mean development-test accuracy across seeds 17, 29, and 43 in full-model `final` runs. E6 used three DataLoader workers. E4 and E5 used zero. [E4 and E5 analysis](result_analysis.md#e4-and-e5-final-recipe-results) · [E6 analysis](result_analysis.md#e6-final-recipe-results)

| Recipe | E4 macro (%) | E5 macro (%) | E6 macro (%) | E4 unseen (%) | E5 unseen (%) | E6 unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 58.13 | 57.91 | 58.07 | 54.28 | 53.92 | 54.34 |
| `lower-lr` | 57.16 | 56.87 | 57.07 | 53.75 | 53.32 | 53.62 |
| `cosine40` | **58.61** | **58.38** | **58.44** | **54.54** | **54.14** | **54.35** |

### E2 and E8 recipe scores

Mean development-test accuracy across seeds 17, 29, and 43 from full-model `final` runs with three DataLoader workers. [Paired E8 and E2 analysis](result_analysis.md#e8-final-recipe-results)

| Recipe | E2 macro (%) | E8 macro (%) | E8 − E2 macro (pp) | E2 unseen (%) | E8 unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.47 | 59.51 | +0.044 | 55.76 | 55.58 |
| `lower-lr` | **59.71** | **59.72** | +0.004 | **56.23** | **55.99** |
| `cosine40` | 59.59 | 59.41 | −0.184 | 55.76 | 55.38 |

### E4 redesign scores

Full fine-tuning on the same three windows and seeds 17, 29 and 43. Original E4 uses cropped kernels and softmax fusion. The redesign preserves NTU’s kernels and adds gated residual paths. E2 keeps NTU’s ConvTs. [Paired comparisons and learned gates](result_analysis.md#e4-redesign-results)

| Recipe | Original E4 macro (%) | Redesign macro (%) | E2 macro (%) | Δ vs original E4 (pp) | Δ vs E2 (pp) | Redesign unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 58.13 | 59.42 | 59.47 | +1.294 | −0.045 | 55.79 |
| `lower-lr` | 57.16 | **59.70** | **59.71** | +2.540 | −0.015 | **56.16** |
| `cosine40` | **58.61** | 59.58 | 59.59 | +0.971 | −0.017 | 55.81 |

The redesign beat original E4 in all nine fits. It stayed within **0.05 pp** of full E2 on every recipe mean while using **8.0% more FP16 storage** and **16.7% more model MACs**. Use `lower-lr` for the full-model comparison with E2 and [`gate-only`](#e4-and-e8-opt1-scores) for the highest E4 mean. Differences use unrounded scores.

![Full fine-tuning improved by 1.29, 2.54 and 0.97 percentage points over original E4. The separate opt1 sweep peaked at 59.89% with gate-only. The redesign uses 98.4% of the FP16 storage limit and 46.6% of the model MAC limit.](figures/e4-redesign-results.png)

[E4 visual checklist](checklist.md) · [Training settings](#opt1-recipes) · [Verified E4 opt1 results](result_analysis.md#e4-opt1-results)

### E2 partial fine-tuning scores

Mean development-test accuracy for matched full-model and stem-only `final` runs across seeds 17, 29, and 43. [Paired E2 partFT analysis](result_analysis.md#e2-partial-fine-tuning-results)

| Recipe | Full macro (%) | PartFT macro (%) | PartFT − full macro (pp) | Full unseen (%) | PartFT unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.47 | 59.85 | +0.386 | 55.76 | 56.16 |
| `lower-lr` | **59.71** | **59.95** | +0.239 | **56.23** | **56.34** |
| `cosine40` | 59.59 | 59.93 | +0.334 | 55.76 | 56.29 |

### E2 opt1 scores

Development-test means across seeds 17, 29 and 43. All four recipes train the same 126 short- and medium-window stem weights. Changes use unrounded scores against the earlier stem-only `lower-lr` control. [Paired E2 opt1 analysis](result_analysis.md#e2-opt1-results)

| Recipe | Epochs | Macro (%) | Δ macro (pp) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lower-lr` control | 20 | 59.951 | — | 56.34 | 1.1272 |
| `micro-lr` | 20 | **60.037** | +0.086 | **56.46** | **1.1220** |
| `short10` | 10 | 60.012 | +0.061 | 56.43 | 1.1247 |
| `light-mask` | 20 | 59.949 | −0.002 | 56.35 | 1.1277 |

**`micro-lr`** gave E2 its highest opt1 mean accuracy and lowest opt1 log loss. **`short10`** came within 0.026 pp in half the epochs. E0 led the best opt1 recipe by 0.323 pp overall. [Opt1 scores](result/E2/opt1/recipe_comparison.csv) · [Matched E8 comparison](result_analysis.md#opt1-accuracy-and-inference-cost)

### E2 opt2 scores

Each recipe trains the same 126 new stem weights. Deltas compare three-seed development-test means with opt1 `micro-lr` using unrounded scores. The zero-update row is a single evaluation with both new stem slices at zero.

| E2 recipe | Epochs | Macro (%) | Δ vs opt1 (pp) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero update (= E0) | 0 | 60.360 | +0.323 | 57.010 | 1.1146 |
| Opt1 `micro-lr` | 20 | 60.037 | — | 56.465 | 1.1220 |
| `tiny-lr` | 20 | 60.088 | +0.050 | 56.475 | **1.1183** |
| `micro10` | 10 | **60.097** | **+0.059** | **56.549** | 1.1193 |
| `micro-no-mixstyle` | 20 | 60.013 | −0.024 | 56.529 | 1.1258 |

**Use `micro10` for the trained E2 comparison with E8.** It improved on `micro-lr` in all three seeds and took 35.7 s of training per seed on the H200. Its 0.009 pp lead over `tiny-lr` is too small to distinguish across recording locations. All nine fits trailed E0 overall and on unseen devices. [Opt2 scores](result/E2/opt2/recipe_comparison.csv) · [Zero-update comparison](result/E2/opt2/diagnostics/comparison.csv) · [Paired analysis and timing](result_analysis.md#e2-opt2-results)

### E3 partial fine-tuning scores

Mean development-test accuracy over seeds 17, 29, and 43. E3 partFT used serial `final` and full-model E3 used `final_paral`, both with zero DataLoader workers. [Paired E3 partFT analysis](result_analysis.md#e3-partial-fine-tuning-results)

| Recipe | Full macro (%) | PartFT macro (%) | PartFT − full macro (pp) | Full unseen (%) | PartFT unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 57.96 | 55.14 | −2.819 | 54.17 | 51.73 |
| `lower-lr` | 57.06 | 52.84 | −4.225 | 53.50 | 49.57 |
| `cosine40` | **58.21** | **55.99** | −2.219 | **54.18** | **52.50** |

### E4 partial fine-tuning scores

Mean development-test accuracy over seeds 17, 29, and 43 in serial `final` mode. E4 partFT used three DataLoader workers and the full-model recipe batch used zero. [Paired E4 analysis and three-worker control](result_analysis.md#e4-partial-fine-tuning-results)

| Recipe | Full macro (%) | PartFT macro (%) | PartFT − full macro (pp) | Full unseen (%) | PartFT unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 58.13 | 55.09 | −3.035 | 54.28 | 51.89 |
| `lower-lr` | 57.16 | 53.25 | −3.901 | 53.75 | 50.35 |
| `cosine40` | **58.61** | **56.32** | **−2.285** | **54.54** | **52.94** |

At `cosine40`, E4 partFT scored **0.33 pp above E3 partFT** and **3.61 pp below E2 partFT**. Full fine-tuning gave the original E4 its highest accuracy.

### E7 partial fine-tuning scores

Mean development-test accuracy over seeds 17, 29 and 43. Both runs used serial `final` with three DataLoader workers. Full E7 ran on an H200 and hierarchy-only E7 on an L40S. [Paired E7 partFT analysis](result_analysis.md#e7-partial-fine-tuning-results)

| Recipe | Full macro (%) | PartFT macro (%) | PartFT − full macro (pp) | Full unseen (%) | PartFT unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.20 | 59.79 | +0.592 | 55.38 | 56.03 |
| `lower-lr` | **59.65** | **59.80** | +0.149 | **56.25** | **56.11** |
| `cosine40` | 59.36 | 59.59 | +0.239 | 55.67 | 55.73 |

Training only the hierarchy improved overall accuracy in all nine comparisons with full E7. **Bypassing the hierarchy scored higher in all nine partFT runs** at **60.07% overall and 56.66% unseen**. The bypass predictions were identical across these nine L40S runs. [E7 opt2](#e7-opt2-scores) measured the standalone model on H200.

### E7 opt1 scores

Each recipe ran for 20 epochs with seeds 17, 29 and 43. Changes use the previous best trained E7, partFT `lower-lr`, before rounding. The last row bypasses the mixer and frequency hierarchy on the same H200 runs. [Opt1 scores](result/E7/opt1/recipe_comparison.csv) · [Paired comparisons and mixer analysis](result_analysis.md#e7-opt1-results)

| Recipe | Hierarchy coefficient in FP16 | Macro (%) | Δ macro (pp) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous partFT `lower-lr` | 0.03857 | 59.802 | — | 56.111 | 1.12534 |
| `micro-lr` | 0.03857 | 59.997 | +0.195 | 56.438 | **1.12432** |
| `adaptive-mixer` | 0.01628 | 59.930 | +0.128 | 56.323 | 1.12528 |
| `small-mixer` | 0.00977 | **60.020** | **+0.218** | **56.492** | 1.12499 |
| Frozen direct mean | Bypassed | 60.074 | — | 56.657 | 1.12528 |

**`small-mixer` led E7 opt1** and finished just 0.018 pp behind E2 `micro-lr` with 25.4% less FP16 storage and 12.4% fewer model MACs. The frozen direct mean scored higher in all nine opt1 fits. Its 0.054 pp lead over `small-mixer` is uncertain across recording locations.

### E7 opt2 scores

Development-test means over seeds 17, 29 and 43. Each recipe trained the same 1,040 hierarchy parameters for 20 epochs. Deltas use unrounded scores against opt1 `small-mixer`. Bold marks the best trained E7 result in each metric. The standalone model uses the frozen CNN, frequency mean and classifier.

| E7 recipe | Macro (%) | Δ vs opt1 (pp) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| opt1 `small-mixer` | 60.020 | — | 56.492 | 1.12499 |
| `small-micro` | **60.092** | +0.072 | 56.599 | 1.12431 |
| `tiny-mixer` | 60.087 | +0.068 | 56.586 | **1.12428** |
| `tiny-micro` | 60.049 | +0.030 | **56.609** | 1.12480 |
| Standalone direct mean | 60.074 | — | 56.657 | 1.12528 |

**Use `small-micro` as the trained E7 reference.** It beat opt1 in all three seeds. Its 0.018 pp lead over the standalone mean is uncertain across recording locations. The standalone model had higher unseen accuracy and 22.1% lower measured H200 latency. [Scores](result/E7/opt2/recipe_comparison.csv) · [Control comparisons](result/E7/opt2/diagnostics/comparison.csv) · [Paired analysis and cost](result_analysis.md#e7-opt2-results)

### E8 partial fine-tuning scores

Mean development-test accuracy across seeds 17, 29 and 43. Both E8 batches and E2 partFT used serial `final` mode with three DataLoader workers. [Paired E8 partFT analysis](result_analysis.md#e8-partial-fine-tuning-results)

| Recipe | Full macro (%) | PartFT macro (%) | PartFT − full macro (pp) | Full unseen (%) | PartFT unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.51 | 59.79 | +0.285 | 55.58 | 55.97 |
| `lower-lr` | **59.72** | 59.84 | +0.120 | **55.99** | 56.06 |
| `cosine40` | 59.41 | **59.85** | +0.438 | 55.38 | **56.08** |

E2 led the five trained partFT variants (E2, E3, E4, E7 and E8) in macro accuracy under all three original recipes. E8 partFT stayed within **0.12 pp** of E2 partFT while using **27.0% less FP16 storage**. With `lower-lr`, E8 partFT gave up just **0.011 pp** versus its own `cosine40` score in half the training time per seed.

### E4 and E8 opt1 scores

Development-test means over seeds 17, 29 and 43. Each change uses the model’s previous highest mean macro accuracy, calculated before rounding. All six opt1 recipes ran for 20 epochs. [E4 scores](result/E4/opt1/recipe_comparison.csv) · [E8 scores](result/E8/opt1/recipe_comparison.csv)

| Model | Recipe | Trainable parameters | Macro (%) | Δ macro (pp) | Unseen (%) | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E4 redesign | Previous full `lower-lr` | 62,962 | 59.696 | — | 56.162 | **1.1252** |
| E4 redesign | `gate-only` | 135 | **59.887** | +0.191 | **56.276** | 1.1327 |
| E4 redesign | `residual-partFT` | 4,791 | 59.305 | −0.392 | 55.330 | 1.1481 |
| E4 redesign | `differential-lr` | 62,962 | 59.497 | −0.200 | 56.108 | 1.1277 |
| E8 | Previous partFT `cosine40` | 126 | 59.848 | — | 56.077 | 1.1426 |
| E8 | `micro-lr` | 126 | **59.877** | +0.029 | **56.168** | **1.1328** |
| E8 | `stem-head` | 416 | 59.629 | −0.219 | 55.838 | 1.1423 |
| E8 | `stem-head-diff` | 416 | 59.673 | −0.175 | 55.859 | 1.1381 |

Both winners improved on their previous best in two of three seeds. Both 95% recording-location intervals for the macro gains include zero. [E4 `gate-only`](result_analysis.md#e4-opt1-results) trains 126 stem weights and nine gates. [E8 `micro-lr`](result_analysis.md#e8-opt1-results) cut the previous best’s epoch count in half and reduced log loss by 0.0098.

**Opt1 model choice.** E2 `micro-lr` led the three-window opt1 models at **60.037%**. E8 `micro-lr` is the compact choice. It finished just 0.010 pp behind E4 `gate-only` with 32.4% less FP16 storage, 17.5% fewer model MACs and 42.3% lower measured L40S latency. [Paired comparisons and timings](result_analysis.md#opt1-accuracy-and-inference-cost)

### E4 opt2 scores

All four redesigned E4 recipes trained 126 new stem weights and nine residual gates for 20 epochs. Scores are development-test means over seeds 17, 29 and 43. Changes use unrounded scores against the previous best, opt1 `gate-only`.

| E4 recipe | Peak LR, stem / gates | Macro (%) | Δ vs opt1 (pp) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| opt1 `gate-only` | 1e-4 / 1e-4 | 59.887 | — | 56.276 | 1.1327 |
| `micro-stem` | 3e-5 / 1e-4 | 60.008 | +0.121 | 56.478 | 1.1281 |
| `micro-gates` | 1e-4 / 3e-5 | 59.902 | +0.015 | 56.333 | 1.1320 |
| `micro-both` | 3e-5 / 3e-5 | **60.052** | +0.165 | **56.522** | **1.1278** |

**`micro-both` improved overall and unseen accuracy in every seed.** With its trained stem fixed, switching off all residual gates gave 60.036%. Keeping only the half-resolution gates gave 60.071%. Neither change clearly improved accuracy across recording locations. These checks used the same computation graph. [Scores](result/E4/opt2/recipe_comparison.csv) · [Gate checks](result/E4/opt2/diagnostics/comparison.csv) · [Paired analysis and cost](result_analysis.md#e4-opt2-results)

### E8 opt2 scores

All four recipes trained only the 126 new stem weights. Deltas compare development-test means over seeds 17, 29 and 43 with opt1 `micro-lr` using unrounded scores. Bold marks the best trained value in each metric.

| E8 recipe | Epochs | Macro (%) | Δ vs opt1 (pp) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero update (= E7 direct mean) | 0 | 60.074 | — | 56.657 | 1.12528 |
| opt1 `micro-lr` | 20 | **59.877** | — | 56.168 | 1.13278 |
| `tiny-lr` | 20 | 59.868 | −0.009 | **56.269** | **1.12898** |
| `micro10` | 10 | 59.862 | −0.015 | 56.175 | 1.13053 |
| `micro-no-mixstyle` | 20 | 59.783 | −0.094 | 56.141 | 1.13648 |

**Opt1 `micro-lr` retained the highest trained macro accuracy.** Opt2 `tiny-lr` gave the best trained unseen accuracy and log loss. E8’s zero-update predictions matched the standalone single-window mean exactly. All nine opt2 fits trailed that control and their matched E2 runs on both accuracy measures. [Scores](result/E8/opt2/recipe_comparison.csv) · [Zero-update comparisons](result/E8/opt2/diagnostics/comparison.csv) · [Paired analysis and cost](result_analysis.md#e8-opt2-results)

## Implementation shared by the experiments

### Three windows enter one convolution together

- **Original input (1 channel).** Use NTU’s released preprocessing at 44.1 kHz mono for each one-second clip. The periodic Hann window and FFT are 8,192 samples, hop is 1,364 samples, and the centered, reflect-padded STFT uses 256 HTK mel filters on power. Apply `log(power + 1e-5)`. This yields `[B, 1, 256, 33]` in batch × channels × mel bins × frames order. [NTU loader][infer]
- **Three-window input (3 channels).** Use Hann windows of **2,048, 4,096 and 8,192 samples** (about 46, 93 and 186 ms), centered on the same 33 frame times. Set `n_fft=8192` for all three and reuse NTU’s mel filter bank and original hop. Zero-padding the shorter windows preserves that frequency grid. Start by scaling each mel-power map by `8192 / win_length` before the log to account for Hann-window energy. Test the scaling choice in the input pilot. Reuse the released Hann window for the 8,192-sample map.
- **Joint convolution.** Stack the maps in short, medium, long order into a single `[B, 3, 256, 33]` tensor. Widen `conv2d_1_0[0]` from 1 to 3 input channels. Keep seven output channels, a 3 × 3 kernel, stride 1, padding 1 and **`groups=1`**. Each of the seven kernels has weights with shape `[3, 3, 3]` and can learn relations across window lengths at the same location and across its neighbors.
- **Stem initialization.** Copy the original `[7, 1, 3, 3]` weights to the long-window slice of the new `[7, 3, 3, 3]` tensor. Set the two other slices to zero and train all three together. Reuse the stem’s BatchNorm. A synthetic-waveform check reproduced NTU’s initial logits with the widened stem and confirmed nonzero gradients in both new slices. Repeat the parity check on a small batch of development clips.

### Four-lane replacement inside ConvT

![Shared pointwise convolution followed by full-resolution depthwise convolutions, two average-pooled depthwise lanes and a max-pool lane. The four outputs feed a learned weighted sum.](figures/convt-hierarchy.png)

![Original grouped convolution pairs and their four-lane replacements, with the tensor sizes after pooling, both convolutions and alignment in the first and parallel ConvTs.](figures/convt-hierarchy-details.png)

Keep NTU’s pointwise projections and first-block channel shuffle. Replace the **two grouped depthwise convolutions** in each of the three ConvT blocks with the following lanes. Keep NTU’s SE blocks and pooling *between* ConvT blocks. Use the released grouped-channel expansion in each convolutional lane. [NTU network][net]

| Lane | Operations after the shared pointwise projection |
|---|---|
| Full resolution | Grouped `(3,1)` convolution → grouped `(1,3)` convolution |
| Half resolution | Average pool with kernel and stride 2 → its own grouped pair → nearest resize to the full lane’s output shape |
| Quarter resolution | Average pool with kernel and stride 4 → its own grouped pair → nearest resize to the full lane’s output shape |
| Max pool | 3 × 3 max pool with padding 1 and the original block stride → repeat each channel twice to match the grouped expansion |

Each grouped convolution has its own BatchNorm. The first convolution uses stride 1. The second uses the original ConvT stride, 1 in the first block and 2 in both parallel blocks. Use same padding on the convolution axis and `ceil_mode=True` on the average pools. Resize to the full lane’s **exact size**, including odd time lengths. Each block learns four softmax weights, shared across positions and channels. Start with `[0.97, 0.01, 0.01, 0.01]` and test the initial weighting in the hierarchy pilot. Apply the original SiLU after the weighted sum.

| ConvT slot in the release | After pointwise projection | Full and fused outputs | What to copy from the checkpoint |
|---|---|---|---|
| First block (`codw2d_1L1/R1`) | 12 × 256 × 33 | 24 × 256 × 33 | Copy both original 3-tap kernels and their BatchNorm state into each convolutional lane |
| Two parallel blocks (`codw2d_2_1L/R`, `codw2d_2_2L/R`) | 36 × 128 × 16 each | 72 × 64 × 8 each | Center-crop each original 5-tap kernel to three taps along its active axis. Copy the corresponding block’s cropped weights and BatchNorm state to its three convolutional lanes |

This follows the three ConvT slots marked on slide 11 and the 3-tap pairs on slide 12. The later `codw2d_3_1` is a single grouped `(5,1)` convolution in the released code. It stays in the CNN tail. E3 measures the whole replacement, including the change from five taps to three in the parallel blocks. [NTU network][net]

### Readout and checkpoint loading

The released CNN tail produces `[B, 28, 16, 4]`. Averaging the four time positions yields `z=[B, 28, 16]`. The GRU reads 28 CNN-channel positions with 16 frequency values per position. NTU averages the GRU’s hidden values and mixes the resulting 28 values with a direct mean over frequency. A final SiLU and `conv1d_5_2` produce ten logits. E5–E8 modify this readout. [NTU forward pass][net]

1. Instantiate the **released first-submission network** with `base_channels=24`, `channels_multiplier=1.5`, `expansion_rate=2`, `divisor=5` and ten classes. Load `checkpoint["state_dict"]` on CPU with `weights_only=True`. For the standalone network, strip the `model.` prefix and load those keys with `strict=True`. Build the front end from the known parameters above and start a fresh optimizer. [Checkpoint][ckpt] · [NTU loader][infer]
2. Apply the experiment’s surgery **after** loading NTU. Log any replaced tensors and test the resulting model on a batch before training. Preserve the released class order. Load a saved, modified model into its own architecture with strict key checking.
3. For reference, the checkpoint file used for the shape checks has SHA-256 `df76e3650149d510e864839a6f22a1e5cc2d389709d7493d5cef0ac391c3eb18`.

## Experiments

Each experiment starts with a vertical overview. The label beside each arrow is the tensor shape passed between the connected blocks. **B** is the batch size, and CNN shapes use **B × channels × frequency × frames**. Green highlights changed modules. The detailed diagram below compares the control and replacement and omits the leading batch axis from CNN shapes. The GRU reads 28 CNN channel positions with 16 frequency values per step. Its separate hidden state is labeled with the batch axis in the detailed diagrams. Sizes were verified by running the notebook frontends and models at batch sizes 1 and 2 with the pinned NTU code. [NTU network][net]

The estimates below assume full-model fine-tuning with the common schedule in this plan. **Accuracy targets are pre-run criteria** for judging the results.

### E0 · Released NTU reference

![Released log-mel, NTU stem and three ConvTs, direct mean and GRU-64, then the learned mixer and classifier.](figures/experiment-e0.png)

![E0 released NTU. The diagram traces exact shapes from a 44,100-sample waveform through one log-mel map, the stem and ConvTs, both readout paths and ten logits.](figures/experiment-e0-details.png)

- **Input, model and checkpoint.** Use NTU’s 8,192-window features and its released `task1_1.ckpt` inference path. Score it once before starting fine-tuning.
- **Expected performance.** Try to reproduce **60.35%** macro accuracy on development-test. NTU’s **59.94%** official evaluation score is a published reference on a separate set. [NTU release][ntu] · [DCASE results][results]
- **Time on A100.** **0 h training**. Budget **0.04–0.28 h** for a development-test inference pass, using the throughput assumption below.

### E1 · Matched fine-tuning control

![The same input and network as released NTU, trained on scene labels under the project schedule.](figures/experiment-e1.png)

![E1 matched fine-tuning control. The diagram traces the released NTU modules and shows the GRU-64 sequence output of 28 by 64 per clip.](figures/experiment-e1-details.png)

- **Input, model and checkpoint.** NTU’s 8,192-window log-mel, three original ConvTs, and the full 64-hidden-unit GRU. Load every checkpoint weight and fine-tune with scene labels. E1 measures the effect of the new training schedule on its own.
- **Expected performance.** Around the reproduced E0 score is the working assumption. Use the measured three-seed E1 mean as the control for E2, E3, E4 and E7.
- **Time on A100.** **0.6–1.6 h per seed**.

### E2 · Three-window input

![Three stacked log-mel maps enter the same dense convolution, followed by NTU’s ConvTs and GRU-64 head.](figures/experiment-e2.png)

![E2 replaces E1’s single log-mel map and one-input stem with three aligned maps and a three-input stem. Both stems output seven channels by 256 bins by 33 frames.](figures/experiment-e2-details.png)

- **Input and model.** Stack the three windows. The widened, dense stem learns how to combine scales. Keep the original ConvTs and GRU-64.
- **Checkpoint.** Copy the stem into the long-window channel using the shared initialization. Reuse the rest of NTU directly.
- **Expected performance.** This is the closest warm start among the feature changes. Short windows may improve brief events while the long window retains narrowband cues. Target **+0.5 percentage points (pp)** over E1 and inspect S4–S6 separately.
- **Time on A100.** **0.8–2.2 h per seed**.

### E3 · ConvT hierarchy

The diagrams below show the original E3. The [single-window redesign](#e3-redesign-with-a-single-input-window) retains the longer kernels in the later blocks and changes the fusion rule.

![Original log-mel and stem feed the new four-lane hierarchy in all three ConvTs. The readout keeps the GRU-64.](figures/experiment-e3.png)

![E3 replaces the grouped pairs in all three NTU ConvTs with four-lane modules. The diagram shows the exact pooled, convolved and aligned sizes in each lane.](figures/experiment-e3-details.png)

- **Input and model.** NTU’s single-window log-mel and original stem. Put the four-lane hierarchy in all three ConvTs and keep GRU-64.
- **Checkpoint.** Reuse the pointwise projections and surrounding network. Copy or crop the checkpoint’s grouped kernels and copy BatchNorm as described above. E3 partFT updates the replacement lanes and gates. The archived full-model notebook fine-tunes the entire network.
- **Expected performance.** Pooled lanes can improve recognition when a cue spans a larger region. Cropping the late kernels may reduce the value of the pretrained filters. Expect a modest change around E1 and use **+0.5 pp** as the improvement target.
- **Time on A100.** **0.9–2.4 h per seed**.

#### E3 redesign with a single input window

The [E3 redesign notebook](backup/E3_convt_hierarchy_redesign.ipynb) tests the [same residual ConvT branches as E4](figures/experiment-e4-redesign-details.png) with NTU’s original 8,192-sample log-mel map, one-channel stem and GRU-64. Copy the 3/5/5-tap convolution pairs from `task1_1.ckpt` to the full and pooled paths. Freeze every weight and BatchNorm statistic except the selected scalar gates. The gates start at zero, so initialization should reproduce E0.

| E3 recipe | Epochs | Trainable scalars | Matched E4 opt3 recipe |
| --- | ---: | --- | --- |
| `all10` | 10 | 9 gates across all three blocks | `both10` |
| `half10` | 10 | 3 half-resolution gates | `half10` |
| `half20` | 20 | 3 half-resolution gates | `half20` |

Default `final` mode uses seeds 17, 29 and 43. Match [E4 opt3](#opt3-recipes) with AdamW, batch size 128, weight decay 1e-4, one warm-up epoch, cosine decay from 3e-5 to 3e-6, frequency masking at 48, Freq-MixStyle probability 0.4 and alpha 0.3, and active training dropout.

Compare each export with zero update on development-test to measure the hierarchy’s effect. Compare the matched E4 runs to measure the effect of adding two windows and tuning the new stem weights. For the ten-epoch comparison, [E2 opt2 `micro10`](result/E2/opt2/micro10/summary.json) supplies the three-window control without a hierarchy. Check whether disabling all gates recovers zero-update predictions and whether half-only inference preserves the `half10` and `half20` predictions.

All nine [E3 redesign exports](result/E3/redesign/final/half10/seed_17/complexity.json) measured **62,836 parameters, 125,672 FP16 bytes and 12,903,516 model MACs per clip**. This adds 9,330 bytes and 2,001,216 MACs over E0. All recipes keep the same graph. The L40S latency for `half10` averaged 1.997 ms per clip. Results go to `result/E3/redesign/final/` and scratch checkpoints to `checkpoints/E3/redesign/final/`.

### E4 · Three-window input and ConvT hierarchy

![Three stacked windows enter a joint convolution. All three ConvTs use the four-lane hierarchy. The head keeps GRU-64.](figures/experiment-e4.png)

![E4 combines the three-channel input and widened stem with the four-lane ConvT replacements. The diagram traces the branch sizes through the retained GRU-64 and classifier.](figures/experiment-e4-details.png)

- **Input and model.** Three stacked log-mel maps through the dense stem, the four-lane block in all three ConvTs, and the original GRU-64.
- **Checkpoint.** Start from the same `task1_1.ckpt` as E1. Apply the E2 stem initialization and E3 ConvT initialization. Compare full fine-tuning with jointly training only the two new stem slices and the ConvT replacement lanes and gates.
- **Expected performance.** This is the main accuracy candidate. Aim for **+0.5 pp** or more over E1. Compare E4 with **both E2 and E3** to see whether combining the changes helps.
- **Time on A100.** **1.2–3.1 h per seed**.

#### E4 redesign with zero-initialized residual gates

The [E4 opt1](backup/E4_three_windows_and_hierarchy_opt1.ipynb) and [E4 opt2](backup/E4_three_windows_and_hierarchy_opt2.ipynb) notebooks use the same architecture as the full redesign. Green marks the three ConvTs that changed relative to original E4. The input, stem, outer pooling and readout stay the same.

![Redesigned E4 from waveform to ten logits, with tensor sizes on each arrow. A three-tap residual ConvT feeds two parallel five-tap residual ConvTs, followed by the CNN tail, frequency mean and GRU-64.](figures/experiment-e4-redesign.png)

![Original versus redesigned E4. The main pair keeps its NTU kernels and weight of one. Three signed gates add the half-resolution, quarter-resolution and max-pool paths. Tables show each path’s tensor sizes in the first and parallel ConvTs.](figures/experiment-e4-redesign-details.png)

The [redesigned E4 notebook](backup/E4_three_windows_and_hierarchy_redesign.ipynb) keeps the three-window stem and GRU-64. In each ConvT, the original grouped pair has coefficient 1. Two independently trained copies process the half- and quarter-resolution maps, and a third path uses max pooling. The first block retains NTU’s 3-tap kernels and the two later blocks retain both 5-tap kernels on all convolutional paths. Each output is `main + g2 × half + g4 × quarter + gMax × peak`. The nine signed gates and the new stem slices start at zero. Check the initial logits against NTU, then fine-tune all parameters. The original E4 diagrams and scores above describe the earlier softmax design.

- **Profile.** All nine exports matched the plan at **62,962 parameters**, **125,924 FP16 bytes** and **13,967,964 model MACs** per clip, including 829,440 residual MACs. This adds 3,450 bytes and 691,200 MACs over the earlier E4. Both limits are met, with **2,076 bytes** to spare. [Export profile](result/E4/redesign/final/lower-lr/seed_17/complexity.json)
- **Comparison.** Compare the redesign with full E2 to test the added hierarchy and with original full E4 to test kernel preservation and residual fusion together. Three DataLoader workers match full E2 and the original 20-epoch E4 run. The older E4 recipe batch used zero workers. Default outputs go to `result/E4/redesign/final/<recipe>/`, with the same paths under `checkpoints/` on scratch. [Redesign results](result/E4/redesign/final/recipe_comparison.csv)

### E5 · Combined model with mean-only head

![Three-window input and three hierarchical ConvT blocks lead to the frequency mean and classifier.](figures/experiment-e5.png)

![E5 replaces E4’s GRU-64 and mixer with a frequency mean from 28 by 16 to 28 values. The diagram traces the three-window input, hierarchy lanes and classifier.](figures/experiment-e5-details.png)

- **Input and model.** Use E4’s input and ConvT hierarchy. Remove `bgru2d_4_1` and its learned mixer `param3`. Compute `SiLU(z.mean(dim=2))`, add the singleton channel axis and pass the 28 values to the existing classifier.
- **Checkpoint.** Initialize from `task1_1.ckpt` with the E4 surgery, then delete the GRU and mixer. Reuse the checkpoint’s direct path and classifier.
- **Expected performance.** A small loss is plausible. **Within 0.3 pp of E4** with comparable S4–S6 accuracy would support using the simpler head in this model. It saves **31,490 FP16 parameter bytes** versus E4.
- **Time on A100.** **1.2–3.1 h per seed**. Time the step to see whether removing recurrence changes wall time.

### E6 · Combined model with GRU-32

![Three windows enter a joint stem and three hierarchical ConvT blocks. The direct mean is mixed with the 32-hidden-unit GRU branch.](figures/experiment-e6.png)

![E6 replaces E4’s GRU-64 with GRU-32, reducing the sequence output from 28 by 64 to 28 by 32. The diagram gives the hierarchy and readout shapes through the mixer and classifier.](figures/experiment-e6-details.png)

- **Input and model.** Use E4’s input and ConvT hierarchy. Set the unidirectional GRU’s hidden size to 32. Keep the 16-value input, dropout, hidden mean, direct mean, mixer and classifier.
- **Checkpoint.** Apply E4’s initialization. Shrink each of the reset, update and new-state gate tensors separately. Copy the first 32 rows per gate for the input weight and both biases, and the first 32 rows and columns per gate for the recurrent weight. Train the reduced GRU with the rest of the model.
- **Expected performance.** This can retain useful recurrent context with less weight storage. Target **within 0.3 pp of E4**, then check whether it recovers accuracy relative to E5. It saves **21,888 FP16 parameter bytes** versus E4.
- **Time on A100.** **1.2–3.1 h per seed**.

### E7 · Frequency hierarchy in place of the GRU

![Original log-mel and NTU ConvTs feed the CNN tail. The readout mixes the direct frequency mean with a new one-dimensional frequency hierarchy.](figures/experiment-e7.png)

![E7 replaces E1’s GRU branch with a frequency hierarchy. The diagram follows 28 channels through frequency lanes of length 16, 8 and 4, through alignment at length 16, and finally through the mixer.](figures/experiment-e7-details.png)

- **Input and model.** Keep the single log-mel map and all three NTU ConvTs. Replace only the recurrent branch. Treat `z` as 28 channels × 16 frequency bins. Apply a bias-free `Conv1d(28,28,1)`, then four lanes. Use bias-free depthwise 3-tap filters at 16, 8 and 4 bins, with average pooling before the two coarse filters and nearest resize back to 16 bins. Use stride-1 max pool of size 3 in the fourth lane. Fuse with four learned softmax weights, apply NTU’s branch dropout, and average over frequency. The direct mean, learned mixer and ten-class head receive the original 28-value shapes.
- **Checkpoint.** Reuse the original CNN, `param3` mixer and classifier. Start the new pointwise projection as identity, center-initialize each depthwise filter as identity, and use the same initial lane weights as the original ConvT hierarchy. Compare full tuning with training the new frequency hierarchy alone.
- **Expected performance.** This tests whether local and coarse spectral context can replace the recurrent branch with the original CNN as the control. **Within 0.3 pp of E1** with similar unseen-device accuracy would make it a useful lower-cost model.
- **Time on A100.** **0.6–1.6 h per seed**.

### E8 · Three windows with mean-only head

![Three stacked log-mel maps enter the same dense stem. NTU’s original ConvT blocks feed the frequency mean and classifier.](figures/experiment-e8.png)

![E8 replaces E2’s GRU-64 and mixer with a frequency mean from 28 by 16 to 28 values. The diagram shows the three-window stem, original ConvTs and ten-logit classifier.](figures/experiment-e8-details.png)

- **Input and model.** Use E2’s three-window input, joint stem and original ConvTs. Use E5’s mean-only readout. This removes the GRU and its mixer from E2 and preserves the same input for the two GRU-removal comparisons.
- **Checkpoint.** Load `task1_1.ckpt`, widen the stem as in E2, then remove `bgru2d_4_1` and `param3`. Reuse the direct path and classifier.
- **Expected performance.** Compare E8 with E2 to measure how much the original ConvT network relies on the GRU. Compare that change with E5 versus E4. A smaller accuracy loss in the latter pair would support removing recurrence after the four-lane replacement.
- **Time on A100.** **0.8–2.2 h per seed**.

## Parameter count and inference work

The limits are **128,000 parameter bytes** and **30 million model MACs per one-second clip**. E1 is the cost reference at **116,342 FP16 bytes and 10,902,300 model MACs**. Use FP16 for export. Estimate the changes below before training and verify them on the final exports. [Complexity rules][complexity] · [DCASE profiler][profiler]

- **Joint stem.** `7 × 2 × 3 × 3 = 126` extra weights. Multiplying by `256 × 33` output locations adds **1,064,448 MACs**.
- **Original softmax ConvT hierarchy.** The original pairs have **2,328 parameters** including BatchNorm affine terms. Three 3-tap pairs per slot plus the gates use `3 × (312 + 2 × 720) + 12 = 5,268` parameters, a net increase of **2,940**. The convolution and BatchNorm count adds **204,096 MACs** relative to NTU. Count a further **1,105,920** for the four-term weighted sums. Average-pool arithmetic and max-pool comparisons add up to about **1.62 million scalar operations** across the three blocks. Record these and resize memory traffic separately.
- **Readout.** GRU-64 uses `3 × 64 × (16 + 64 + 2) = 15,744` parameters. GRU-32 uses **4,800**. Count the GRU parameters, including its biases under the profiler convention, at each of 28 steps. E7 adds `28² + 3 × 28 × 3 + 4 = 1,040` parameters and **16,688 MACs** for its projection, filters and gated sum.

### Opt4 and opt5 complexity check

The 54 E2–E4 exports and 12 later E5, E6 and E8 exports passed both limits. The redesigned E3–E6 totals include **829,440 MACs** for residual fusion across the three ConvTs. [Detailed checks and saved profiles](result_analysis.md#opt4-and-opt5-complexity-audit)

| Model | Windows | FP16 parameter bytes | Bytes remaining | Model MACs per clip |
| --- | ---: | ---: | ---: | ---: |
| E2 | 3 | 116,594 | 11,406 | 11,966,748 |
| E3 redesign | 1 | 125,672 | 2,328 | 12,903,516 |
| E4 redesign | 3 | 125,924 | 2,076 | 13,967,964 |
| E5 redesign | 3 | 94,434 | 33,566 | 13,527,132 |
| E6 redesign | 3 | 104,036 | 23,964 | 13,661,532 |
| E8 | 3 | 85,104 | 42,896 | 11,525,916 |

**Why the MAC count starts at the spectrogram.** The [Task 1 rules][complexity] reserve capacity for conventional feature calculation such as the FFT. The [official example][feature-loader] computes log-mel features in `load_inputs`. The [complexity checker][inference-check] then profiles the network using the resulting tensor shape. E2, E4, E5, E6 and E8 stack three fixed log-mel maps into one input. The count includes the full three-channel convolution and every subsequent model layer. A learned feature extractor used at inference would also count.

**Separate preprocessing cost.** One window requires 33 FFTs and 34,611,456 dense mel projection MACs. Three windows require 99 FFTs and **103,834,368** projection MACs. Report waveform-to-logits latency alongside model MACs. A sparse implementation could exploit the two-band overlap of triangular filters to bound projection work at 270,402 MACs per window or 811,206 for three. The measured runs used dense projection. [NTU profiling example][ntu-profile] · [Mel transform][mel]

### Benchmark each trained FP16 export

1. **Parameter storage.** Reload the export, record the input shape and parameter dtypes, and compute `sum(p.numel() * p.element_size() for p in model.parameters())`. Count all weights, biases, normalization parameters and learned gates, including zeros. Record package size and peak memory separately because fixed feature buffers and runtime activations also occupy memory.
2. **Model work.** Run the [official DCASE helper][profiler] on the reloaded network at batch size 1 with `[1, 1, 256, 33]` or `[1, 3, 256, 33]`. Use the reproduced E0 value to verify the profiling configuration. Add any weighted sums the helper omits once per clip (**1,105,920 MACs** for the original softmax hierarchy, **829,440** for the redesigned residual hierarchy or **1,792** for the frequency head). Check GRU cost against the actual sequence length of 28. Record average/max-pool work separately and recalculate the deltas and both cap checks using measured counts.
3. **Latency and memory.** On the same hardware, warm up with 30 single clips and measure 200 fixed one-second clips, synchronizing the GPU around timing. Report median and 95th-percentile latency from the in-memory waveform to logits, front-end time, model-only forward time and peak allocated memory. For a sparse mel path, compare features and predictions with the dense path and report which implementation was timed. A100 timing documents the project setup. An embedded timing claim requires a measurement on the target.
4. **Results table.** Report development-test accuracy and log loss from each exported model alongside actual parameter bytes, model MACs, changes versus E1, latency and cap status. Include the E5–E4 and E8–E2 deltas. Record the measured deltas and comparisons in the result analysis.

## Training and evaluation

### Data and inference rules

- **Development splits.** The 2025 development set spans **10 cities and 9 devices**. Train only on filenames in `split25.csv` (**34,900 clips**, A–C and S1–S3) plus any explicitly approved external resources. Score the original development-test split (**29,680 clips**). It includes **9,900 clips** from S4–S6, which are unseen in training. Fit normalization, BatchNorm state and all model weights using allowed training data. Report development-test results on the provided split. [Development splits][dev-data] · [Task rules][rules]
- **Shared model.** Use the same model for every device. The recording ID is available for grouping results, and the task permits using it to select a model. Run each export in evaluation mode, disable training augmentation, and output ten softmax probabilities per clip in the released class order. Check that scoring one clip alone or in a batch gives the same prediction within numerical tolerance. The three windows of one clip are one input to one model. [Task rules][rules]
- **Course scores and official scores.** The official evaluation has **12 cities and 11 devices**. D and S7–S10 are grouped under `unknown`, and the scene labels are withheld. Use published official results as context and development-test for the project’s measured results. The released checkpoint is a disclosed initialization for the course. NTU reports using the 25% split and approved MicIRP. The 2025 challenge is closed. Its four-system limit and external pretrained model approval rules apply to official entries. The organizers can provide limited unofficial scoring on request. [Evaluation dataset][eval-data] · [NTU release][ntu] · [External resource rules][resources]

### Three-epoch frontend and ConvT pilots

Hold out about 10% of recording locations per scene from the permitted training split, keeping all clips from each location together. Use seed 17 and three epochs per setting. In E2–E4, these pilots use `RECIPE_MODE = "single"` and `PILOT = True`. The checkpoint was trained on the official training split, so treat these location scores as tuning evidence and use development-test for the final comparison. The course proposal guide asks for empirical validation of the choices behind both modifications.

| Modification | Two settings to try | Question |
|---|---|---|
| E2 · Three windows | Hann-energy scaling on (`8192 / win_length`) or off (1) | Does equalizing window energy help the new channels learn? Both settings retain all three windows and the original long-window map. |
| E3 · ConvT hierarchy | Initial full-lane weight 0.97 or 0.70, splitting the rest equally across the other lanes | Does giving the new lanes more initial weight help them learn without a large drop from the inherited ConvT features? |

Choose by held-out macro accuracy and log loss. Lock one scaling choice for E2, E4, E5, E6 and E8, and one ConvT gate initialization for E3–E6. After the pilots, use all 34,900 allowed clips for the final fixed-length runs.

### Matched fine-tuning and metrics

- **Common training schedule.** Use cross-entropy on the ten scene labels, batch size 128, **20 epochs**, AdamW with peak learning rate `3e-4`, weight decay `1e-4`, one warm-up epoch and cosine decay to `3e-5`. Use the same seeds (17, 29 and 43), clip order, schedule and augmentations for every fine-tuned run. Use AMP where supported and keep the GRU in FP32 for training if required by the kernel. Score the final FP16 exports.
- **Augmentation.** Use the same frequency masking (maximum width 48 mel bins) and Freq-MixStyle (probability 0.4, Beta parameter 0.3) across E1–E8. Apply the same frequency mask to all three maps of a given example. For Freq-MixStyle, share the pairing and mixing coefficient across windows while computing statistics within each window channel. If using approved MicIRP device impulse responses, apply them at the waveform level with the same policy in every run and disclose them in the report. [NTU training code][train] · [Approved resources][resources]
- **Metrics.** Compute the mean of the ten per-scene accuracies for overall macro accuracy. Also report multiclass log loss, class-wise accuracy and macro accuracy within the seen-device and S4–S6 groups. Average scores across independently evaluated seeds. Compare paired predictions and seeds, and use a recording-location bootstrap for confidence intervals. A control at 60.35% puts the **+0.5 pp** target at **60.85%**. [DCASE metrics][metrics]
- **GRU ablation.** Compare **E5 − E4** with the ConvT hierarchy and **E8 − E2** with NTU’s ConvTs. Both pairs use the same three-window input. A positive difference between those two accuracy changes means the GRU-removal penalty was smaller with the ConvT replacement. Check the paired uncertainty and the unseen-device results before drawing that conclusion. Use E6 and E7 to assess the two alternative readouts.

### Training recipe batches for E1–E8

For the [E2](E2_three_window_input_opt5.ipynb), [E3](E3_convt_hierarchy_opt5.ipynb) and [E4](E4_three_windows_and_hierarchy_opt5.ipynb) notebooks, use [opt5](#opt5-recipes). The [E5, E6 and E8 readout comparisons](#opt5-readout-comparisons) use the same default mode. Search for `# TOD: CHOOSING` in Section 1 to change the mode before running all cells. Each seed starts from `task1_1.ckpt` with the experiment’s preset model, frontend and initialization. The recipes share cached unaugmented mel power within a training split. [E1 recipes](E1_finetune_NTU_recipe.ipynb) · [E2 full tuning](backup/E2_three_window_input_recipe.ipynb) · [E2 partFT](backup/E2_three_window_input_partFT.ipynb) · [E3 redesign](backup/E3_convt_hierarchy_redesign.ipynb) · [E3 full tuning](backup/E3_convt_hierarchy_recipe.ipynb) · [E3 partFT](backup/E3_convt_hierarchy_partFT.ipynb) · [E4 redesign](backup/E4_three_windows_and_hierarchy_redesign.ipynb) · [E4 full tuning](backup/E4_three_windows_and_hierarchy_recipe_fullFT.ipynb) · [E4 partFT](backup/E4_three_windows_and_hierarchy_partFT.ipynb) · [E5 recipes](backup/E5_hierarchy_mean_only_recipe.ipynb) · [E6 recipes](backup/E6_hierarchy_gru32_recipe.ipynb) · [E7 full tuning](backup/E7_frequency_hierarchy_recipe.ipynb) · [E7 partFT](backup/E7_frequency_hierarchy_partFT.ipynb) · [E8 full tuning](backup/E8_three_windows_mean_only_recipe.ipynb) · [E8 partFT](backup/E8_three_windows_mean_only_partFT.ipynb)

```python
# Active opt5 notebooks. Choose "pilot" for the training-location holdout.
RECIPE_MODE = "opt5"  # TOD: CHOOSING
SELECTED_RECIPES = tuple(OPT5_RECIPES)
```

| Mode | Training and scoring | Seeds |
|---|---|---|
| `"opt5"` | Score initialization, train each recipe sequentially and evaluate every FP16 export. E2–E4 each run three recipes, E5 and E8 each run one, and E6 runs two. | 17, 29 and 43 by default |
| `"opt4"` | Default in E2, E3 and E4 opt4 notebooks. Score the zero-update control, train the three selected opt4 recipes sequentially, then benchmark FP16 exports and run the diagnostics. | 17, 29 and 43 by default |
| `"opt3"` | Default in E2, E4 and E7 opt3 notebooks. Score initial controls, run just the three opt3 recipes for each model and compare exported predictions. | 17, 29 and 43 by default |
| `"opt2"` | Default in the E2, E4, E7 and E8 opt2 notebooks. Score initializations and run three recipes sequentially. E4 checks its residual gates and E7 benchmarks the standalone direct mean. | 17, 29 and 43 by default |
| `"opt1"` | Default in the E2, E4, E7 and E8 opt1 notebooks. Run only the three opt1 recipes for that experiment sequentially on the full training split, then score development-test. | 17, 29 and 43 by default |
| `"single"` | Use the individual run settings. In E2–E5, set `PILOT = True` for a three-epoch recording-location holdout. | `SEEDS` for full training, or 17 for a three-epoch pilot |
| `"pilot"` | Use the same recording-location holdout for each selected recipe and score its final epoch on that holdout. | 17 |
| `"final"` | Train the selected recipes sequentially on all 34,900 permitted clips and score them on the 29,680 development-test clips. | `SEEDS`, which defaults to 17, 29 and 43 |
| `"final_paral"` | Start one training process per selected recipe on the allocated GPU. Each recipe trains its seeds in order. Score development-test sequentially after all workers exit. | Same as `"final"` |

| Recipe | Epochs | Peak LR → final LR | `FREQ_MASK` | Freq-MixStyle probability |
|---|---:|---|---:|---:|
| `reference20` | 20 | `3e-4` → `3e-5` | 48 | 0.4 |
| `lower-lr` | 20 | `1e-4` → `1e-5` | 48 | 0.4 |
| `cosine40` | 40 | `3e-4` → `3e-5` | 48 | 0.4 |
| `mask24` | 20 | `3e-4` → `3e-5` | 24 | 0.4 |
| `mixstyle-off` | 20 | `3e-4` → `3e-5` | 48 | 0.0 |

All five recipes use AdamW, weight decay `1e-4`, batch size 128, one warm-up epoch and MixStyle alpha 0.3. The masking parameter samples widths from zero through one less than its value. `cosine40` gives the optimizer more updates and stretches the cosine decay. Pick finalists using held-out macro accuracy and log loss. For an architecture comparison, evaluate E1 with the same selected recipe. [NTU training code][train]

**Result folders.** New runs use `single/`, `pilots/`, `final/`, or `final_paral/` under `result/<experiment>/`. Recipes get their own folder within the mode. For a suffixed variant, set `RESULT_VARIANT` to that suffix so the variant has its own parent folder. For example, E5 final writes to `result/E5/final/<recipe>/` and E4 partFT final writes to `result/E4/partFT/final/<recipe>/`. Each recipe stores its run settings, summary, seed results, FP16 exports, and analysis ZIP. Share the ZIPs with the mode folder’s `recipe_comparison.csv` and timing records. For resumed runs include `batches/run-*/training_timing.json` and each seed’s `training_history.csv`.

**Resume.** Rerun with the same variant, mode, recipe parameters, seed list, and label. The scratch `checkpoints/` tree mirrors the result folders. In notebooks that offer `USE_LEGACY_RESULT_PATHS`, set it to `True` to resume a previous unlabeled `single` or `final` run saved directly under the experiment or variant root. For a new run with an archived full-model E2 or E4 notebook, set `FINAL_TRIAL_LABEL` to use a dedicated trial folder.

#### Opt5 recipes

**Final comparison.** The [completed opt5 runs](#opt5-scores) kept each model’s architecture, input, splits, optimizer and seeds fixed. Test whether smaller updates preserve the NTU checkpoint’s performance and whether applying Freq-MixStyle less often helps. The [opt4 results](result_analysis.md#opt4-results) motivate three controlled tests per model. Every fit starts independently from `task1_1.ckpt`. Earlier scores serve as comparisons only.

| Model | Recipe | Epochs | Stem peak LR | Gate peak LR | MixStyle probability | Comparison |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| E2 | `contrast-small10` | 10 | 5e-6 | — | 0.4 | Halve the rate from opt4 `contrast-low10` |
| E2 | `contrast-low5` | 5 | 1e-5 | — | 0.4 | Halve the duration from the same reference |
| E2 | `contrast-mix20` | 10 | 1e-5 | — | 0.2 | Halve only the augmentation probability |
| E3 | `half-soft10` | 10 | — | 2.5e-6 | 0.4 | Quarter the opt4 `half-low10` gate rate |
| E3 | `half-small10` | 10 | — | 5e-6 | 0.4 | Halve the opt4 gate rate |
| E3 | `half-mix20` | 10 | — | 2.5e-6 | 0.2 | Compare with `half-soft10` |
| E4 | `contrast-soft10` | 10 | 1e-5 | 2.5e-6 | 0.4 | Reduce only the gate rate from opt4 `contrast-half-low10` |
| E4 | `contrast-small-soft10` | 10 | 5e-6 | 2.5e-6 | 0.4 | Halve only the stem rate from `contrast-soft10` |
| E4 | `contrast-soft-mix20` | 10 | 1e-5 | 2.5e-6 | 0.2 | Halve only the augmentation probability from `contrast-soft10` |

**Shared training.** E2 learns 63 independent weights for the signed short-minus-medium input. E3 learns the three half-resolution gates. E4 learns both groups, 66 scalars in total. All other weights and BatchNorm statistics stay frozen. E3 and E4 keep quarter-resolution and peak gates at zero. Use AdamW, batch size 128, weight decay 1e-4, one warm-up epoch, cosine decay to 10% of each peak, frequency mask setting 48, Freq-MixStyle alpha 0.3 and training dropout. `mix20` denotes 20% probability. The inference graphs and budgets match opt4.

| E4 normal export | Matched input control | Matched structure control |
| --- | --- | --- |
| `contrast-soft10` | E2 opt4 `contrast-low10` | E3 opt5 `half-soft10` |
| `contrast-small-soft10` | E2 opt5 `contrast-small10` | E3 opt5 `half-soft10` |
| `contrast-soft-mix20` | E2 opt5 `contrast-mix20` | E3 opt5 `half-mix20` |

**Decision rule.** Report all three seeds and use the mean normal FP16 macro accuracy as the primary score. Compare each recipe with E0 and its experiment’s opt4 best. Check unseen accuracy, log loss, latency and paired 95% recording-location intervals. Use the matched rows to estimate `E4 − E3 − E2 + E0`. Keep `gates_off`, `stem_off` and `half_only` as diagnostics. A gain of a few hundredths of a point on this repeatedly used development-test split remains exploratory.

**Run and collect.** Use `opt5` and **Run All** once per notebook. Each saves its results under `result/<experiment>/opt5/` and scratch resume files under `checkpoints/<experiment>/opt5/`. The normal recipe scores plus diagnostics give 10, 28 and 37 comparison rows for E2, E3 and E4 respectively. Measured Section 6 times were 15.68, 21.87 and 23.99 minutes respectively on an L40S with cached features. These exclude setup and queueing. [Transfer instructions](README.md#results-to-share-for-analysis)

#### Opt5 readout comparisons

These follow-up runs test the GRU with a fixed recipe. Each starts independently from `task1_1.ckpt` and scores the modified model before any updates. Match the opt5 controls above with ten epochs, three seeds (17, 29, 43), a stem peak of 1e-5 and Freq-MixStyle probability 0.2. E5 and E6 use the E4 redesign and a half-resolution gate peak of 2.5e-6. E8 retains NTU’s ConvTs. All fits freeze the classifier and BatchNorm statistics.

| Notebook | Recipe | Readout | Trainable scalars | FP16 bytes | Model MACs/clip |
| --- | --- | --- | ---: | ---: | ---: |
| [E5](E5_hierarchy_mean_only_opt5.ipynb) | `contrast-soft-mix20` | Direct mean | 66 | 94,434 | 13,527,132 |
| [E6](E6_hierarchy_gru32_opt5.ipynb) | `contrast-soft-mix20` | Frozen GRU-32 and mixer | 66 | 104,036 | 13,661,532 |
| [E6](E6_hierarchy_gru32_opt5.ipynb) | `contrast-soft-mix20-gru32` | Train GRU-32, freeze mixer | 4,866 | 104,036 | 13,661,532 |
| [E8](E8_three_windows_mean_only_opt5.ipynb) | `contrast-mix20` | Direct mean | 63 | 85,104 | 11,525,916 |

**Readout effect.** Compare E5 with E4 `contrast-soft-mix20` and E8 with E2 `contrast-mix20`. A positive `(E5 − E4) − (E8 − E2)` in macro accuracy would mean that removing the GRU and mixer was more favorable with the redesigned ConvTs. Report paired intervals and unseen-device accuracy. Compare the frozen E6 with E4 and E5 for the effect of readout size. E6 copies the first 32 units from each NTU GRU gate. Its second recipe also adapts those 4,800 parameters at a peak of 1e-5. Compare the two E6 recipes to isolate the effect of adaptation.

**Verification and outputs.** All 12 fits completed on an L40S. Each export matched its planned profile and was scored on 29,680 development-test clips. [Measured scores and latency](#opt5-gru-ablation) · [Verification details](result_analysis.md#verification-and-source-files). The default `opt5` mode writes to `result/<experiment>/opt5/` and mirrors resume paths under `checkpoints/<experiment>/opt5/` in scratch. The optional `pilot` uses held-out training locations. Earlier modes remain in the archived notebooks.

#### Opt4 recipes

[E2 input only](backup/E2_three_window_input_opt4.ipynb), [E3 hierarchy only](backup/E3_convt_hierarchy_opt4.ipynb) and [E4 combined](backup/E4_three_windows_and_hierarchy_opt4.ipynb) each run independently from `task1_1.ckpt`. These runs are [complete](#opt4-scores). E3 went directly from [redesign](#e3-redesign-scores) to opt4. E7 remains at opt3.

| Model | Recipe | Epochs | Peak → final LR | Trainable scalars | Test |
| --- | --- | ---: | --- | ---: | --- |
| E2 | `contrast5` | 5 | 3e-5 → 3e-6 | 63 | Shorter contrast training |
| E2 | `contrast-low10` | 10 | 1e-5 → 1e-6 | 63 | Lower rate at fixed duration |
| E2 | `contrast20` | 20 | 3e-5 → 3e-6 | 63 | Longer contrast training |
| E3 | `half5` | 5 | 3e-5 → 3e-6 | 3 | Shorter half-resolution training |
| E3 | `half-low10` | 10 | 1e-5 → 1e-6 | 3 | Smaller half-resolution updates |
| E3 | `all-low10` | 10 | 1e-5 → 1e-6 | 9 | All gates, with a half-only inference check |
| E4 | `contrast-half10` | 10 | 3e-5 → 3e-6 | 66 | Combine the strongest earlier input and gate recipes |
| E4 | `contrast-half-low10` | 10 | 1e-5 → 1e-6 | 66 | Lower both rates with the same active paths |
| E4 | `contrast-all-low10` | 10 | 1e-5 → 1e-6 | 72 | Test the extra six gates at the lower rate |

**Training.** Use the same seeds 17, 29 and 43, 34,900 training clips, AdamW, batch size 128, weight decay 1e-4, one warm-up epoch, cosine decay, mask setting 48 and Freq-MixStyle (probability 0.4, alpha 0.3). Keep training dropout active, inherited weights and BatchNorm statistics frozen, and the NTU GRU-64. Evaluate the final FP16 export of each fit on all 29,680 development-test clips. Use `pilot` for the training-location holdout.

**Input.** In E2 and E4, the short and medium windows share a bank `W` with opposite signs. The long-window slice remains frozen. The stem therefore adds a convolution of the difference between the two shorter log-mel maps. Check the sign constraint again in FP16. Compare E2 with [opt3 `contrast10`](result/E2/opt3/contrast10/summary.json), the existing ten-epoch reference at 3e-5. Short and long runs rescale the cosine schedule.

**Structure.** E3 and E4 use the same 3/5/5-tap hierarchy. Half-resolution training fixes the quarter-resolution and peak gates at zero. The nine-gate fits test whether learning all gates and retaining only the half-resolution contributions at inference reproduces the earlier E3 diagnostic result. Report `half_only` and `gates_off` separately from normal inference. E4 also scores `stem_off` by zeroing both new slices while keeping its jointly learned gates. It measures the effect of removing the added inputs after training.

**Matched comparisons.** Use the three rows below to estimate the effect of each change and their interaction `(E4 − E3) − (E2 − E0)`. Use the original E0 control, matched seeds, normal exports and recording-location intervals. Hold the GPU constant where possible and report any device changes. Interpret the development-test comparisons as exploratory.

| Combined E4 run | E2 input control | E3 structure control |
| --- | --- | --- |
| `contrast-half10` | opt3 `contrast10` | redesign `half10` |
| `contrast-half-low10` | opt4 `contrast-low10` | opt4 `half-low10` |
| `contrast-all-low10` | opt4 `contrast-low10` | opt4 `all-low10` |

**Inference and files.** The dense exports keep the previous graphs. Measured storage and MACs per clip were 116,594 bytes and 11,966,748 MACs for E2, 125,672 bytes and 12,903,516 MACs for E3, and 125,924 bytes and 13,967,964 MACs for E4. Profile each export and measure waveform-to-logits latency. Use `result/<experiment>/opt4/` in home and `checkpoints/<experiment>/opt4/` in scratch. Each notebook saves recipe summaries, nine exports, timing, prediction files and a diagnostics ZIP. [Transfer instructions](README.md#results-to-share-for-analysis)

#### Opt3 recipes

[E2](backup/E2_three_window_input_opt3.ipynb), [redesigned E4](backup/E4_three_windows_and_hierarchy_opt3.ipynb) and [E7](E7_frequency_hierarchy_opt3.ipynb) run independently from `task1_1.ckpt`. Each default batch trains three recipes sequentially with seeds 17, 29 and 43. E8 remains at opt2. The saved opt2 results supply the previous controls.

| Model | Recipe | Epochs | Peak → final LR | Trainable | Constraint or loss |
| --- | --- | ---: | --- | ---: | --- |
| E2 | `tiny10` | 10 | 1e-5 → 1e-6 | 126 | Independent short and medium kernels |
| E2 | `shared10` | 10 | 3e-5 → 3e-6 | 63 | Short and medium kernels `W, W` |
| E2 | `contrast10` | 10 | 3e-5 → 3e-6 | 63 | Short and medium kernels `W, −W` |
| E4 | `both10` | 10 | 3e-5 → 3e-6 | 135 | New stem and nine residual gates |
| E4 | `half20` | 20 | 3e-5 → 3e-6 | 129 | New stem and three half-resolution gates |
| E4 | `half10` | 10 | 3e-5 → 3e-6 | 129 | Same gate restriction over ten epochs |
| E7 | `mid-mixer` | 20 | 5e-5 → 5e-6 | 1,040 | Hierarchy coefficient 0.005 |
| E7 | `device-balanced` | 20 | 3e-5 → 3e-6 | 1,040 | Coefficient 0.01 and device-weighted loss |
| E7 | `full-only` | 20 | 3e-5 → 3e-6 | 868 | Coefficient 0.01 and fixed full-resolution inner gate |

Use AdamW, batch size 128, weight decay 1e-4, one warm-up epoch and cosine decay. Keep frequency mask setting 48, Freq-MixStyle probability 0.4 and alpha 0.3, active training dropout and frozen BatchNorm statistics. The constraints change the trainable degrees of freedom. All three exports keep their opt2 inference graphs and are profiled after FP16 conversion.

- **E2.** All three inputs enter the same convolution. Freeze the inherited long-window slice and train one or two new kernel banks. Compare `shared10` with `contrast10` and the independent [opt2 `micro10`](result/E2/opt2/micro10/summary.json) to test whether common or differing content helps. Check the signed relationship again in the exported convolution.
- **E4.** Compare `both10` with [opt2 `micro-both`](result/E4/opt2/micro-both/summary.json) and `half10` with `half20` for duration. Compare all versus half-only at each duration. The restricted fits keep the quarter-resolution and max-pool gates at zero during training. Their `half_only` evaluation should match normal inference. `gates_off` tests the trained stem on its own.
- **E7.** Use [opt2 `small-micro`](result/E7/opt2/small-micro/summary.json) as the four-lane, uniform-loss control. `device-balanced` uses weight $1/\sqrt{N_d}$ for each training clip from device $d$ and divides the weighted sum of cross-entropies by the sum of weights in each batch. Save the training counts and weights in `run_info.json`. `full-only` freezes the two coarse filters and fixes the inner gates at `[1, 0, 0, 0]`. Score each recipe's initialization separately and compare it with the standalone frequency mean. The FP16 outer hierarchy coefficients are 0.0048828125 for `mid-mixer` and 0.009765625 for the other two.

Use `pilot` to screen the same schedules on the training-location holdout with seed 17. The device counts then exclude held-out clips. Compare full fits on development-test using paired seeds and recording locations. Treat repeated development-test comparisons as exploratory. Download `result/<experiment>/opt3/` for analysis. Scratch resume files mirror this under `checkpoints/<experiment>/opt3/`.

#### Opt2 recipes

The [E2](backup/E2_three_window_input_opt2.ipynb), [redesigned E4](backup/E4_three_windows_and_hierarchy_opt2.ipynb), [E7](backup/E7_frequency_hierarchy_opt2.ipynb) and [E8](backup/E8_three_windows_mean_only_opt2.ipynb) notebooks default to `opt2`. Each notebook scores every distinct FP16 initialization once on development-test, then runs nine independent fits from `task1_1.ckpt`. Seeds are 17, 29 and 43. Earlier runs supply controls and do not need to be repeated.

| Model | Recipe | Epochs | Stem peak LR | Gate peak LR | Freq-MixStyle probability |
| --- | --- | ---: | ---: | ---: | ---: |
| E2 and E8 | `tiny-lr` | 20 | 1e-5 | — | 0.4 |
| E2 and E8 | `micro10` | 10 | 3e-5 | — | 0.4 |
| E2 and E8 | `micro-no-mixstyle` | 20 | 3e-5 | — | 0 |
| E4 redesign | `micro-both` | 20 | 3e-5 | 3e-5 | 0.4 |
| E4 redesign | `micro-stem` | 20 | 3e-5 | 1e-4 | 0.4 |
| E4 redesign | `micro-gates` | 20 | 1e-4 | 3e-5 | 0.4 |

All groups warm up for one epoch and follow cosine decay to 10% of their own peak. Keep batch size 128, AdamW, weight decay 1e-4, frequency mask setting 48, MixStyle alpha 0.3, training dropout and frozen BatchNorm statistics.

- **E2 and E8** train only the 126 new stem weights. Each recipe varies one setting from opt1 `micro-lr`. Compare matched seeds between E2 and E8 for the GRU and mixer ablation. Compare initialized E2 with E0 and initialized E8 with the frozen E7 direct mean.
- **E4** trains the same 126 stem weights and nine signed gates. Together with opt1 `gate-only` (both peaks 1e-4), the recipes complete a two-by-two learning-rate comparison. Compare initialized E4 with E0. For each trained export, compare ordinary inference with `gates_off` (all nine zero) and `half_only` (only the three trained half-resolution gates retained). These checks keep the trained stem fixed. They measure prediction changes, with the original inference graph and cost unchanged.

**E7 mixer experiment.** [E7 opt2](backup/E7_frequency_hierarchy_opt2.ipynb) keeps the single-window CNN, classifier, BatchNorm statistics and outer mixer frozen. All three recipes train the same 1,040 frequency hierarchy parameters for 20 epochs. The previous [opt1 `small-mixer` result](result/E7/opt1/small-mixer/summary.json) supplies the fourth comparison at no extra training cost.

| Recipe | Peak → final LR | Target hierarchy coefficient | FP16 coefficient | Change from `small-mixer` |
| --- | --- | ---: | ---: | --- |
| Opt1 `small-mixer` | 1e-4 → 1e-5 | 0.01 | 0.009765625 | Saved control, 60.020% |
| `small-micro` | 3e-5 → 3e-6 | 0.01 | 0.009765625 | Reduce the learning rate |
| `tiny-mixer` | 1e-4 → 1e-5 | 0.0025 | 0.00244140625 | Quarter the hierarchy weight |
| `tiny-micro` | 3e-5 → 3e-6 | 0.0025 | 0.00244140625 | Apply both changes |

Compare `small-micro` against `tiny-micro` to isolate the mixer setting and `tiny-mixer` against `tiny-micro` to isolate learning rate within opt2. Pair by seed and recording location. Compare each trained score with the untrained model at the same mixer setting and with its own direct mean. This checks whether training helps beyond simply reducing the hierarchy contribution.

The standalone direct mean removes the hierarchy and mixer and uses the inherited CNN, frequency mean and classifier. It needs no updates. The [export profile](result/E7/opt2/diagnostics/direct_mean/complexity.json) confirms 42,426 parameters, 84,852 FP16 bytes and 10,461,468 MACs per clip. The notebook reloads the standalone export, [measures latency separately](result/E7/opt2/diagnostics/direct_mean/timing.json) and checks its predictions against each fit’s bypass. See `diagnostics/direct_mean/` for the standalone export and `diagnostics/zero_update/` for the two initializations.

Use `result/<experiment>/opt2/` and the corresponding `checkpoints/<experiment>/opt2/` on scratch. Each recipe has a folder and analysis ZIP. `diagnostics/comparison.csv` links per-seed scores to predictions and reports percentage-point changes from the applicable controls. The diagnostics ZIP contains the additional scores and predictions. Rerunning with unchanged settings reuses completed checks. A `pilot` run uses seed 17 on held-out training locations and skips development-test diagnostics.

#### Opt1 recipes

Use [E2 opt1](backup/E2_three_window_input_opt1.ipynb), [E4 opt1](backup/E4_three_windows_and_hierarchy_opt1.ipynb), [E7 opt1](backup/E7_frequency_hierarchy_opt1.ipynb) or [E8 opt1](backup/E8_three_windows_mean_only_opt1.ipynb). Each starts nine independent fits from `task1_1.ckpt`. The default `opt1` mode accepts only that experiment’s new recipes. To screen them on held-out training locations, set `RECIPE_MODE = "pilot"` and `SELECTED_RECIPES = tuple(OPT1_RECIPES)`. The other modes retain their original recipe defaults.

| Model | Recipe | Epochs | Trainable parameters | Peak LR | Frequency mask |
| --- | --- | ---: | ---: | --- | ---: |
| E2 | `micro-lr` | 20 | 126 | 3e-5 | 48 |
| E2 | `short10` | 10 | 126 | 1e-4 | 48 |
| E2 | `light-mask` | 20 | 126 | 1e-4 | 24 |
| E4 redesign | `gate-only` | 20 | 135 | 1e-4 | 48 |
| E4 redesign | `residual-partFT` | 20 | 4,791 | 1e-4 | 48 |
| E4 redesign | `differential-lr` | 20 | 62,962 | 1e-5 to 3e-4 by group | 48 |
| E7 | `micro-lr` | 20 | 1,040 | 3e-5 | 48 |
| E7 | `adaptive-mixer` | 20 | 1,041 | 1e-4 | 48 |
| E7 | `small-mixer` | 20 | 1,040 | 1e-4 | 48 |
| E8 | `micro-lr` | 20 | 126 | 3e-5 | 48 |
| E8 | `stem-head` | 20 | 416 | 1e-4 | 48 |
| E8 | `stem-head-diff` | 20 | 416 | Stem 1e-4, classifier 1e-5 | 48 |

All use AdamW, batch 128, weight decay 1e-4, one warm-up epoch, cosine decay to 10% of each peak, and Freq-MixStyle with probability 0.4 and alpha 0.3. Each E2 recipe varies one setting from the saved [partFT lower-lr control](result/E2/partFT/lower-lr/summary.json). Only the short- and medium-window stem weights train. The inherited network and BatchNorm statistics stay frozen.

E4 keeps the redesigned 3/5/5-tap ConvTs. Compare with [full redesign lower-lr](result/E4/redesign/final/lower-lr/summary.json) and [E2 lower-lr](result/E2/lower-lr/summary.json).

- `gate-only` trains the 126 new stem weights and nine signed gates. All BatchNorm running statistics stay fixed.
- `residual-partFT` adds 4,656 parameters in the half- and quarter-resolution paths. Only their BatchNorm statistics update.
- `differential-lr` trains the full network with all BatchNorm updates. Gates peak at 3e-4, new stem slices and coarse branches at 1e-4, and inherited weights including the long-window slice and classifier at 1e-5.

**E7.** Train the frequency hierarchy with the CNN, classifier and BatchNorm statistics frozen. Compare each recipe against [E7 partFT lower-lr](result/E7/partFT/final/lower-lr/summary.json) and the direct-mean predictions on the same clips.

- `micro-lr` leaves NTU’s mixer fixed and reduces the learning rate.
- `adaptive-mixer` also updates the scalar `param3` from its NTU value. The learned hierarchy coefficient `1 − param3` can reach zero or turn negative. Record it before and after FP16 rounding.
- `small-mixer` fixes the direct coefficient at 0.99, giving the hierarchy a coefficient of 0.01 in FP32 and 0.009765625 in FP16.

**E8.** Keep the long-window stem slice, intermediate CNN and BatchNorm statistics frozen. Compare the recipes with [E8 partFT lower-lr](result/E8/partFT/final/lower-lr/summary.json). The `micro-lr` run trains only the 126 new stem weights and matches E2’s `micro-lr` recipe for the GRU ablation. The other recipes also train the classifier’s 280 weights and ten biases. `stem-head` uses the same schedule for both groups. `stem-head-diff` scales the classifier learning rate to one tenth of the stem rate throughout training.

Default outputs go to `result/<experiment>/opt1/<recipe>/seed_<N>/` with mirrored scratch checkpoints. Download the entire `opt1/` folder for each experiment. It includes the recipe comparison CSV, timing records, analysis ZIPs and FP16 exports. E4 and E8 histories record group learning rates. E4 records nine residual gates. E7 records the mixer coefficients, four gate weights and paired `direct_mean.csv` predictions. The training scopes leave each experiment’s inference architecture unchanged.

#### Partial fine-tuning variants

E2 partFT trains the **126 new weights** in the short- and medium-window slices of the widened stem. Initialize both slices to zero. Keep the pretrained long-window weights, the inherited network parameters, and BatchNorm running statistics fixed. Training dropout and the recipe augmentations remain active. At export, merge the two learned slices into the standard E2 stem, which keeps the FP16 inference model at **116,594 parameter bytes and 11,966,748 model MACs per clip**. [E2 partFT notebook](backup/E2_three_window_input_partFT.ipynb)

E3 partFT trains **5,268 parameters** in the three replacement ConvT modules. The replacement lanes update their BatchNorm statistics. The inherited parameters and BatchNorm statistics are frozen, including those in the original stem and ConvT pointwise projections. The FP16 inference cost is **122,222 parameter bytes and 12,212,316 model MACs per clip**. [E3 partFT notebook](backup/E3_convt_hierarchy_partFT.ipynb)

E4 partFT trains the **126 stem weights** from E2 partFT and the **5,268 ConvT parameters** from E3 partFT, for **5,394 trainable parameters**. Its FP16 inference cost is **122,474 parameter bytes and 13,276,764 model MACs per clip**. [E4 partFT notebook](backup/E4_three_windows_and_hierarchy_partFT.ipynb)

E7 partFT trains **1,040 parameters** in the new frequency hierarchy (784 projection weights, 252 depthwise weights and four gate logits). Keep NTU’s mixer, CNN, classifier and BatchNorm running statistics fixed. The released mixer gives the frequency branch a coefficient of **0.03834** before export. E7’s FP16 inference cost remains **86,934 bytes and 10,478,156 model MACs per clip**. [E7 partFT notebook](backup/E7_frequency_hierarchy_partFT.ipynb) · [Full E7 results](result/E7/recipe_comparison.csv)

E7 partFT compares each recipe and seed with full E7. During bulk scoring it also passes the direct frequency mean through the same frozen classifier, bypassing the mixer and hierarchy. Single-clip latency and MACs cover the normal E7 path. [Recipe comparisons](result/E7/partFT/final/recipe_comparison.csv) · [Direct-mean scores](result/E7/partFT/final/lower-lr/seed_17/metrics.json)

E8 partFT trains the **126 short- and medium-window stem weights** using E2 partFT’s initialization and freezing. It keeps E8’s mean-only readout and exports at **85,104 FP16 parameter bytes and 11,525,916 model MACs per clip**. Compare E8 partFT with E8 full tuning to measure the effect of freezing, and with E2 partFT to measure GRU removal under the same training scope. It uses up to three DataLoader workers to match the saved E8 full-model and E2 partFT runs. [E8 partFT notebook](backup/E8_three_windows_mean_only_partFT.ipynb) · [E8 full tuning settings](result/E8/reference20/run_info.json) · [E2 partFT settings](result/E2/partFT/reference20/run_info.json)

All five partFT notebooks default to sequential `final` with `reference20`, `lower-lr`, and `cosine40`. New results use `result/<experiment>/partFT/final/<recipe>/` with matching scratch checkpoint folders. The earlier E2 download uses `result/E2/partFT/<recipe>/`.

Pair runs by recipe, seed and split. E2, E4, E7 and E8 partFT used three DataLoader workers. Compare E4 with E2 for the ConvT change and E8 with E2 for removal of the GRU and mixer. E3 partFT and the full E4 recipe batch used zero workers. Use the original three-worker full E4 run as an additional `reference20` control. [E2 partFT settings](result/E2/partFT/reference20/run_info.json) · [E3 partFT settings](result/E3/partFT/final/reference20/run_info.json) · [E4 partFT settings](result/E4/partFT/final/reference20/run_info.json) · [E7 partFT settings](result/E7/partFT/final/reference20/run_info.json) · [E8 partFT settings](result/E8/partFT/final/reference20/run_info.json) · [E4 full recipe settings](result/E4/reference20/run_info.json) · [Original E4 settings](result/E4/run_info.json)

#### Parallel training in E1–E8

Upload the notebook under its saved filename or set `PARALLEL_NOTEBOOK_PATH` to the saved copy. The active recipe notebooks display a live row for each parallel recipe with the current seed, epoch and batch count. The overall bar counts completed recipes. The E6 and original E7 recipe notebooks use full-model fine-tuning. E7 partFT uses the same default `final` schedule. Use the same recipe, seeds, loader count, and training scope in each readout comparison.

**Compare E1 and full-model E3.** Use the same recipes and seeds for E1 and the archived full-model E3 notebook. Compare `lower-lr` minus `reference20` within each model for macro accuracy, unseen-device accuracy and log loss. The difference between those two changes estimates how the ConvT hierarchy changes the response to a lower learning rate. Apply the same comparison to `cosine40` for the longer schedule.

**Compare sequential and parallel training.** Run one notebook with `"final"` and then with `"final_paral"` in the same H200 allocation. Use the same new `FINAL_TRIAL_LABEL`, recipes, and seeds. Set `SELECTED_RECIPES = ("reference20", "lower-lr")` and `SEEDS = (17,)` for a two-worker timing comparison.

Sequential final batches use `final/` and parallel batches use `final_paral/` under the experiment or variant folder. A label puts both modes under `final_trials/<label>/<mode>/`. Each completed attempt saves `training_timing.json` under `batches/run-*/`, alongside the worker logs in parallel mode. Fresh batches also write a copy directly under the mode’s result folder. Use the two fresh copies to compare runtime.

Speedup is sequential wall time divided by parallel wall time. The timer runs from dispatch until all FP16 training exports are ready, before development-test scoring. It includes worker startup and excludes building the shared feature cache. The timing file also records GPU capacity and peak whole-GPU memory sampled once a second during training. More workers share the GPU, CPU cores and storage bandwidth. Use a new label for each fresh comparison.

For a serial run in the older notebook, use the elapsed time of the last code cell in Section 6 and compare it with `train_and_score_wall_seconds` in the new notebook’s `training_timing.json`. These durations cover training and scoring and include any training feature-cache build. Keep the same recipes, seeds, GPU and CPU allocation. If the older notebook built the cache and the new one reused it, report that difference separately.

## Single-A100 schedule

At batch 128, twenty epochs is **5,460 optimizer steps**. The per-seed estimates use `hours = 0.15 + 1.2 × 5,460 × seconds_per_step / 3,600`. The step-time inputs are planning assumptions. The factor allows time for checks and checkpointing, and the fixed term allows startup and staging. The ranges assume the decoded dataset is on fast local storage and span the following times with data loading, feature extraction and training included.

| Model group | Assumed seconds per batch | A100-hours per seed |
|---|---:|---:|
| E1 and E7 | 0.25–0.80 | 0.6–1.6 |
| E2 and E8 | 0.35–1.10 | 0.8–2.2 |
| E3 | 0.40–1.25 | 0.9–2.4 |
| E4, E5 and E6 | 0.55–1.60 | 1.2–3.1 |

Time a warm 200-step run on E1 and E4, then confirm with one full epoch. Substitute measured throughput before launching the final batch of runs. Time inference separately as `29,680 / clips_per_second`. The provisional **0.04–0.28 h** per pass assumes **30–200 clips/s** from waveform reads through logits.

Three seeds for E1–E8 give **24 runs**, about **22–58 A100-hours** under these assumptions. Reserve 10 h for pilots, 8 h for scoring and profiling, and 24 h for retries and schedule variance, for a working budget of **about 100 h**. Keep total GPU time within **200 h**. Prioritize E1–E5 and E8, which cover both modifications and both GRU-removal comparisons. If time is tight, run E6 and E7 with one seed as exploratory results. Set any shorter schedule before final matched runs.

| Week | Member 1 | Member 2 | Member 3 |
|---|---|---|---|
| 1 | Reproduce E0, verify splits and build the evaluator | Match NTU’s front end, build the three-window stack and check logit parity | Implement the ConvT hierarchy and verify branch shapes |
| 2 | Implement the readouts and check the GRU ablation pairs | Set up the shared trainer and run the input scaling pilot | Run the ConvT gate pilot and verify the cost profiler |
| 3 | Run seed 17 for E1–E8 | Run seed 29 for E1–E8 | Run seed 43 for E1–E8 |
| 4 | Analyze paired scores and device groups | Analyze scene changes and benchmark the waveform pipeline | Verify final FP16 exports and build the accuracy-versus-cost figure |

## References for the final report and slides

The course deliverables are the report, code, presentation and slides. Include the configuration and inference command for each final model, the checkpoint source, predictions on development-test, the accuracy ablations, and the measured hardware table. Use the published CP-Mobile and CQUPT numbers as context and locally evaluate the matched NTU runs. [DCASE results][results]

- **Slide 3.** Label the device and city counts by split. Development covers **10 cities and 9 devices** across train and test, with **6** devices in training. Official evaluation covers **12 cities and 11 devices**. [Development dataset][dev-data] · [Evaluation dataset][eval-data]
- **Slides 7 and 11.** Use the three ConvT locations marked on slide 11 when describing the replacement. The 144-channel stage labeled ConvT on slide 7 uses the single grouped frequency convolution after a pointwise residual in the released network. [NTU network][net]
- **Slides 4, 8 and 9.** DCASE lists **59.0%** on development-test for CQUPT’s top entry. CQUPT’s report gives **59.00%** for its general model and **60.37%** for device-specific inference in Table 2. Label the 60.37% with its protocol and source when comparing it with NTU’s **60.35%**. [DCASE results table][cq-results] · [CQUPT report, Table 2][cq-report] · [NTU release][ntu]
- **Slide 9.** Describe the ablations as tests of our input, hierarchy and GRU choices. NTU’s report already compares PM1 with PM2, a variant that adds channel shuffling. [NTU technical report][ntu-report]

[ntu]: https://github.com/joesephgit/DCASE2025
[ntu-report]: https://dcase.community/documents/challenge2025/technical_reports/DCASE2023_TAN_72_t1.pdf#page=2
[ckpt]: https://github.com/joesephgit/DCASE2025/blob/main/Tan_SNTLNTU_task1/ckpts/task1_1.ckpt
[infer]: https://github.com/joesephgit/DCASE2025/blob/main/Tan_SNTLNTU_task1/Tan_SNTLNTU_task1_1.py
[net]: https://github.com/joesephgit/DCASE2025/blob/4c7f3ca525a4c09bf23660719721a196a1d0bf23/Tan_SNTLNTU_task1/models/ntu_baseline_1.py
[train]: https://github.com/joesephgit/DCASE2025/blob/main/train_base_dcase_2025.py
[ntu-profile]: https://github.com/joesephgit/DCASE2025/blob/main/test_complexity.py
[profiler]: https://github.com/CPJKU/dcase2025_task1_baseline/blob/main/helpers/complexity.py
[feature-loader]: https://github.com/CPJKU/dcase2025_task1_inference/blob/master/Schmid_CPJKU_task1/Schmid_CPJKU_task1_1.py#L180-L224
[inference-check]: https://github.com/CPJKU/dcase2025_task1_inference/blob/master/test_complexity.py#L24-L36
[results]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information-results#Tan2025
[cq-results]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information-results#Luo2025
[cq-report]: https://dcase.community/documents/challenge2025/technical_reports/DCASE2023_Luo_4_t1.pdf#page=3
[complexity]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#system-complexity-limitations
[dev-data]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#development-dataset
[eval-data]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#evaluation-dataset
[rules]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#task-rules
[resources]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#external-data-resources-and-pretrained-models
[metrics]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#evaluation
[mel]: https://docs.pytorch.org/audio/stable/generated/torchaudio.transforms.MelSpectrogram.html
