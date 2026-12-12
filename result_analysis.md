# DCASE 2025 Task 1 result analysis

The E0–E8 results cover the released NTU checkpoint and the matched architecture experiments. The E1–E8 recipe batches test learning rate and schedule length. E2 compares serial and parallel execution. The E2, E3 and [E4 partFT batches](#e4-partial-fine-tuning-results) test updating only the new stem slices, the ConvT replacements, or both. [E7 partFT](#e7-partial-fine-tuning-results) trains the frequency hierarchy alone and tests the frozen direct mean with the hierarchy bypassed. [E8 partFT](#e8-partial-fine-tuning-results) repeats stem-only tuning after removing the GRU and mixer. E4 denotes the original softmax hierarchy unless explicitly labeled [E4 redesign](#e4-redesign-results). [Experiment plan](plan.md)

## Evaluation setup

- **Split and metrics.** All final scores use the 29,680 labeled development-test clips, including 19,780 from seen devices A–C and S1–S3 and 9,900 from unseen devices S4–S6. Macro accuracy averages the ten per-scene accuracies. Log loss averages negative log probability of the true class across clips. The fine-tuning runs use the 34,900-clip training split. [Official splits][splits] · [DCASE metrics][metrics]
- **Matched architecture runs.** E0 evaluates the released `task1_1.ckpt` as-is. E1–E8 start from the same checkpoint and independently fine-tune with seeds 17, 29, and 43. The standard recipe uses 20 epochs, batch size 128, AdamW with weight decay $10^{-4}$, one warm-up epoch to $3\times10^{-4}$, cosine decay to $3\times10^{-5}$, frequency masking, and Freq-MixStyle. A low learning rate and warm-up limit the size of early updates to the inherited weights. Each run uses the final FP16 export for development-test scoring. [E0 settings](result/E0/run_info.json) · [E1 settings](result/E1/run_info.json)
- **E0 and E1 comparison.** NTU reports 150 epochs with batch size 256, Adam, and MicIRP device impulse response augmentation. Its released script uses cosine decay with warm-up and selects the best accuracy against the development-test loader. E1 starts with the released weights and a fresh optimizer, uses TAU clips with frequency masking and Freq-MixStyle, and scores the fixed final epoch. The E1−E0 difference is the net effect of the local fine-tuning recipe on the original architecture. [NTU technical report][ntu-paper] · [Released training script][ntu-training]
- **Paired uncertainty.** Match predictions by clip, scene, device, and recording location. Compute the mean paired change across the fitted seeds. For a 95% interval, draw 10,000 recording-location bootstrap samples within each scene, keeping each location's clips and device IDs together and using identical draws across models and seeds. Use NumPy's default generator with seed 2026 and sorted locations in checkpoint class order. The interval describes test-location uncertainty conditional on the fitted seeds. The sample SD reports spread across seeds.

## Matched accuracy and device transfer

| Experiment | Overall macro acc. (%) | Overall log loss | Seen acc. (%) | Unseen acc. (%) |
| --- | ---: | ---: | ---: | ---: |
| E0 | **60.36** | 1.1146 | 62.04 | 57.01 |
| E1 | 59.35 ± 0.33 | 1.1416 | 61.13 | 55.80 |
| E2 | 59.47 ± 0.39 | 1.1396 | 61.32 | 55.76 |
| E3 | 57.91 ± 0.30 | 1.1721 | 59.74 | 54.26 |
| E4 | 58.15 ± 0.17 | 1.1681 | 60.08 | 54.31 |
| E5 | 57.80 ± 0.28 | 1.1822 | 59.91 | 53.59 |
| E6 | 58.07 ± 0.25 | 1.1694 | 59.94 | 54.34 |
| E7 | 59.20 ± 0.08 | 1.1430 | 61.12 | 55.38 |
| E8 | **59.51 ± 0.25** | 1.1459 | 61.48 | 55.58 |

*Table 1. Overall macro accuracy is mean ± sample SD across three fine-tuned seeds. E0 is a single evaluation. Subgroup accuracies and log loss are means.* E0's **60.36%** matches PM1's technical-report result to two decimals. E8 has the highest mean among the original 20-epoch runs at **59.51%**, with a +0.04 pp paired difference from E2. [E0 scores](result/E0/metrics.json) · [E2 summary](result/E2/summary.json) · [E7 summary](result/E7/summary.json) · [E8 summary](result/E8/summary.json)

![E0 through E8 development-test macro accuracies and paired differences with recording-location intervals.](figures/final_report_e0_e8.png)

*Figure 1. Panel A shows seed scores and the mean with sample SD. Panel B shows each mean paired change with a 95% recording-location bootstrap interval. Positive change favors the first experiment in each pair.*

| Pair | Macro acc. Δ [95% CI] (pp) | Seen Δ (pp) | Unseen Δ (pp) | Log loss Δ |
| --- | ---: | ---: | ---: | ---: |
| E1 − E0 | −1.01 [−1.64, −0.35] | −0.90 | −1.21 | +0.0270 |
| E2 − E1 | +0.11 [−0.08, +0.31] | +0.19 | −0.04 | −0.0020 |
| E3 − E1 | −1.44 [−2.15, −0.77] | −1.40 | −1.54 | +0.0305 |
| E4 − E1 | −1.20 [−1.91, −0.52] | −1.05 | −1.49 | +0.0265 |
| E4 − E2 | −1.31 [−1.98, −0.66] | −1.24 | −1.45 | +0.0285 |
| E4 − E3 | +0.24 [+0.02, +0.49] | +0.34 | +0.05 | −0.0040 |
| E5 − E4 | −0.35 [−0.58, −0.13] | −0.17 | −0.72 | +0.0141 |

*Table 2. Accuracy differences are in percentage points. Log loss is measured in nats per clip. Positive log-loss change means a worse score.*

- **E1 versus E0.** Applying the project recipe to the unchanged model lowers macro accuracy by **1.01 pp** and increases log loss by **0.0270**. The decline is larger on unseen devices (−1.21 pp) than on seen devices (−0.90 pp). This drop motivates the E2 recipe follow-up below.
- **E2 versus E1.** The mean change is **+0.11 pp**, with a paired interval of **[−0.08, +0.31] pp**. The gain is below the +0.5 pp target and two of the three seeds decline. Seen devices gain 0.19 pp and unseen devices change by −0.04 pp. Airport (+1.68 pp), tram (+1.54 pp), and pedestrian street (+1.23 pp) improve, while shopping mall (−2.42 pp) and bus (−1.49 pp) decline. Mean stem weight norms across seeds are 0.131, 0.146 and 2.195 for the short, medium and long maps, respectively. The small short- and medium-window weights motivate a scale ablation to test their contribution to predictions.
- **E3 versus E1.** The hierarchy lowers macro accuracy by **1.44 pp** and increases log loss by **0.0305**. The seen and unseen declines are 1.40 and 1.54 pp. Device S6 drops from 52.42% to 48.46%. Public square (−5.77 pp) and pedestrian street (−3.03 pp) are the largest class losses. Shopping mall improves by 1.90 pp. After training, the full-resolution gate still carries about 96.2–97.1% of the fusion weight, and the mean first-epoch training loss is about 1.47 versus 0.89 in E1. These results point to two separate follow-up tests: preserve the full lane's five-tap kernels to measure the impact of cropping, and vary the gate initialization to test whether the coarse lanes can contribute more. The current experiment changes the kernels and introduces new lanes together.
- **E4 versus E2 and E3.** Three windows recover **0.24 pp** when added to the hierarchy (E4−E3). This is mainly a seen-device gain (+0.34 pp versus +0.05 pp unseen). The combined model still trails the three-window model by **1.31 pp** and E1 by **1.20 pp**. The two-factor interaction, $(E4-E3)-(E2-E1)$, is **+0.13 pp** with a 95% interval of **[−0.11, +0.38] pp**. The observed partial recovery falls short of the planned improvement and gives limited evidence of a combined benefit.
- **E5 versus E4.** The mean-only head reaches **57.80%** macro accuracy. It drops **0.35 pp** overall, with a 95% paired interval of **[−0.58, −0.13] pp**, and log loss rises by **0.0141**. All three seeds decline. The mean drop is slightly larger than the planned 0.30 pp tolerance, and the interval spans that threshold. Unseen devices lose **0.72 pp** (95% interval **[−1.08, −0.37] pp**), including 0.98 pp on S5. Street pedestrian improves by 2.47 pp and airport declines by 2.95 pp. This comparison measures removal of both the GRU and its mixer within the combined three-window hierarchy model.

## Measured complexity and latency

| Experiment | Parameters | FP16 bytes | Δ bytes vs E1 | Model MACs/clip | Δ MACs vs E1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 | 58,171 | 116,342 | +0 | 10,902,300 | +0 |
| E1 | 58,171 | 116,342 | +0 | 10,902,300 | +0 |
| E2 | 58,297 | 116,594 | +252 | 11,966,748 | +1,064,448 |
| E3 | 61,111 | 122,222 | +5,880 | 12,212,316 | +1,310,016 |
| E4 | 61,237 | 122,474 | +6,132 | 13,276,764 | +2,374,464 |
| E5 | 45,492 | 90,984 | −25,358 | 12,835,932 | +1,933,632 |
| E6 | 50,293 | 100,586 | −15,756 | 12,970,332 | +2,068,032 |
| E7 | 43,467 | 86,934 | −29,408 | 10,478,156 | −424,144 |
| E8 | 42,552 | 85,104 | −31,238 | 11,525,916 | +623,616 |

*Table 3. Counts measured on the FP16 model exports. All nine experiments fit the Task 1 caps of 128,000 parameter bytes and 30,000,000 model MACs per one-second clip under this convention.* [DCASE complexity procedure][complexity] · [E7 measured costs](result/E7/seed_17/complexity.json) · [E8 measured costs](result/E8/seed_17/complexity.json)

- **Model scope.** Count parameter storage as tensor elements times bytes per element. Use `torchinfo==1.8.0` on one feature tensor and add the four-term fusion costs, 1,105,920 MACs in E3–E6 and 1,792 in E7. Record the pooling work and resize traffic separately. E3–E6 perform about 0.50 million average-pool scalar operations and up to 1.11 million max-pool comparisons per clip.
- **Readout savings.** Compared with E4, E5 removes 15,745 parameters, saves **31,490 FP16 bytes (25.7%)**, and saves **440,832 model MACs per clip (3.3%)**. E4, E5 and E6 have 5,526, 37,016 and 27,414 bytes of storage headroom, respectively.
- **Waveform frontend.** The dense mel projections do 34,611,456 MACs for one window and 103,834,368 for three windows, plus FFT work. This cost is tracked separately from network MACs and included in measured waveform-to-logits latency. Sparse mel projection is a possible implementation improvement. The reported cost and latency establish performance on the experimental GPU.

| Experiment | Train (s/seed) | Test pass (s) | Single median (ms) | Single p95 (ms) | Frontend median (ms) | Network median (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 0.00 | 66.21 | 1.705 | 1.746 | 0.236 | 1.423 |
| E1 | 153.10 | 46.36 | 1.703 | 1.739 | 0.232 | 1.424 |
| E2 | 156.68 | 45.36 | 2.023 | 2.058 | 0.480 | 1.492 |
| E3 | 211.67 | 47.91 | 2.816 | 2.866 | 0.273 | 2.489 |
| E4 | 213.95 | 43.85 | 3.018 | 3.052 | 0.502 | 2.466 |
| E5 | 211.71 | 42.59 | 2.808 | 2.850 | 0.501 | 2.258 |
| E6 | 214.73 | 45.80 | 2.931 | 2.970 | 0.477 | 2.402 |
| E7 | 152.26 | 47.10 | 1.819 | 1.871 | 0.255 | 1.516 |
| E8 | 154.26 | 49.46 | 1.775 | 1.811 | 0.468 | 1.261 |

*Table 4. Measured on one NVIDIA H200 using PyTorch 2.7.1 with CUDA 11.8. Training time is the sum of 20 epoch-loop times per seed. Development-test wall time includes reading WAVs, feature computation and inference with batch size 128. The batch-one benchmark uses 30 warm-up clips and 200 timed clips selected with the same seed. It starts from an in-memory waveform and includes host-to-device transfer. Medians and p95 values are averages of the per-seed statistics for E1–E8.* [E1 benchmark](backup/E1_finetune_NTU.ipynb) · [E7 timing](result/E7/seed_17/timing.json) · [E8 timing](result/E8/seed_17/timing.json)

- **Practical cost.** Compared with E1, the single-clip median latency rises about 19% for E2, 65% for E3 and 77% for E4. The three-window models spend more time in the frontend. E3–E6 spend more time in the network, which includes the extra convolution, pooling and resize kernels. Compared with E4, E5 reduces single-clip median latency from 3.018 to 2.808 ms (7.0%) and network median latency from 2.466 to 2.258 ms. The bulk evaluation times include shared-filesystem I/O and depend on cache state.
- **Training budget.** E1–E8 take roughly 2.5–3.6 minutes per seed for the epoch loops on this H200, plus cache setup, export, scoring and profiling. The epoch-loop totals across 24 fine-tunes add to 73.4 minutes. The A100 ranges in the proposal are planning estimates.

## GRU-32 trade-off for E4 (E6 versus E4 and E5)

| Pair | Macro acc. Δ [95% CI] (pp) | Parameters Δ | FP16 storage Δ | Model MACs Δ per clip | Single-clip median Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E6 − E4 (GRU-64) | −0.086 [−0.197, +0.023] | −10,944 | −21,888 B (−17.9%) | −306,432 (−2.3%) | −0.087 ms (−2.9%) |
| E6 − E5 (mean only) | +0.265 [+0.005, +0.528] | +4,801 | +9,602 B (+10.6%) | +134,400 (+1.0%) | +0.123 ms (+4.4%) |

*Table 5. Original 20-epoch runs with three DataLoader workers. Differences use unrounded three-seed means. Accuracy intervals reflect test-location uncertainty conditional on the fitted seeds.*

- **Accuracy.** E6 trails E4 in all three matched seeds, with a mean drop within the planned 0.30 pp tolerance and essentially stable unseen-device accuracy (54.34% versus 54.31%). The overall interval includes zero. E6 improves over E5 in all three seeds. Most of the gain comes from unseen devices (+0.75 pp, 95% CI [+0.37, +1.14] pp). Overall log loss is 1.1694 for E6, close to E4's 1.1681 and lower than E5's 1.1822. [E4 summary](result/E4/summary.json) · [E5 summary](result/E5/summary.json) · [E6 summary](result/E6/summary.json)
- **Parameter and MAC savings.** The GRU has $3H(16+H+2)$ parameters, including both bias vectors. Reducing $H$ from 64 to 32 cuts it from 15,744 to 4,800 parameters. Under the profiler's convention, the 28 recurrent steps account for the 306,432-MAC reduction from E4. E6 adds 4,800 recurrent parameters and one mixer parameter to E5. [Measured E6 complexity](result/E6/seed_17/complexity.json)
- **Latency.** E6's 2.931 ms waveform-to-logits median is between E4's 3.018 ms and E5's 2.808 ms. Network medians follow the same order (2.402, 2.466 and 2.258 ms, respectively). The three experiments share the frontend, and the small differences in frontend timing reflect run-to-run variation. These are H200 measurements. [E4 timing](result/E4/seed_17/timing.json) · [E5 timing](result/E5/seed_17/timing.json) · [E6 timing](result/E6/seed_17/timing.json)

## Frequency hierarchy and mean-only readout

| Pair | Macro acc. Δ [95% CI] (pp) | Parameters Δ | FP16 storage Δ | Model MACs Δ per clip | Batch-one median Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E7 − E1 | −0.15 [−0.30, 0.00] | −14,704 | −29,408 B (−25.3%) | −424,144 (−3.9%) | +0.117 ms (+6.9%) |
| E8 − E2 | +0.04 [−0.24, +0.31] | −15,745 | −31,490 B (−27.0%) | −440,832 (−3.7%) | −0.248 ms (−12.3%) |

*Table 6. Original 20-epoch runs. Differences use unrounded means. Percent changes use the control's value as the denominator. Accuracy intervals are paired by recording location conditional on the fitted seeds.*

- **E7 accuracy.** Macro accuracy is 59.20% versus 59.35% for E1. The mean change of −0.15 pp falls within the planned 0.30 pp tolerance. The paired interval reaches zero and the tolerance boundary. Seen devices are within 0.02 pp, while unseen devices decline by **0.42 pp** (95% CI [−0.64, −0.20] pp). S4, S5 and S6 all decline. Log loss rises by 0.0014. [E1 results](result/E1/summary.json) · [E7 results](result/E7/summary.json)
- **E7 complexity and latency.** The 1,040-parameter frequency branch replaces a 15,744-parameter GRU. E7 has **43,467 parameters, 86,934 FP16 bytes and 10,478,156 model MACs** per clip, with 41,066 bytes of storage headroom. Its batch-one waveform-to-logits median is **1.819 ms versus 1.703 ms** for E1, and network-only latency is 1.516 versus 1.424 ms. All three E7 medians are higher than their seed-matched E1 medians. Small pooling, resize and convolution operations are candidates for profiling the latency difference. [E1 timing](result/E1/seed_17/timing.json) · [E7 timing](result/E7/seed_17/timing.json) · [E7 complexity](result/E7/seed_17/complexity.json)
- **E7 branch use.** The FP16 exports set the direct-path mixer to 1.0000, 1.0010 and 1.0010 for seeds 17, 29 and 43. The resulting frequency-branch coefficients are 0 and about −0.001 for the other two seeds, and 97.1–97.2% of the hierarchy's gate weight goes to the full-resolution lane. The [E7 partFT bypass test](#e7-partial-fine-tuning-results) measures the effect of the branch with NTU’s original mixer frozen. [Seed 17 export](result/E7/seed_17/model_fp16.pt) · [Seed 29 export](result/E7/seed_29/model_fp16.pt) · [Seed 43 export](result/E7/seed_43/model_fp16.pt)
- **E8 versus E2.** The mean-only model reaches 59.51%, with a small +0.04 pp overall difference and an interval spanning zero. Unseen-device accuracy changes by −0.18 pp (95% CI [−0.59, +0.20] pp), and log loss rises by 0.0063. E8 has the smallest parameter storage overall and the fastest batch-one latency of the three-window models. It takes 1.775 ms versus 2.023 ms for E2. [E2 results](result/E2/summary.json) · [E8 results](result/E8/summary.json) · [E8 timing](result/E8/seed_17/timing.json)
- **Effect of ConvT on the GRU ablation.** Removing the GRU and mixer changes macro accuracy by −0.35 pp with the four-lane ConvTs (E5−E4) and +0.04 pp with the original ConvTs (E8−E2). The difference of these changes is **−0.40 pp** (95% CI [−0.67, −0.10] pp). The penalty for using the mean alone is larger with the four-lane ConvTs under this recipe. [E4 results](result/E4/summary.json) · [E5 results](result/E5/summary.json) · [E8 results](result/E8/summary.json)

## Late training behavior

Mean training cross-entropy from epochs 11–15 to 16–20 fell from 0.9593 to 0.9402 for E6, from 0.8388 to 0.8256 for E7, and from 0.8338 to 0.8217 for E8. The later E6–E8 recipe batches also scored 40-epoch exports. [E6 recipe results](#e6-final-recipe-results) · [E7 recipe results](#e7-final-recipe-results) · [E8 recipe results](#e8-final-recipe-results)

## E2 recipe and execution-mode results

The seed-17 training-location pilot favored `lower-lr` at **81.62%** macro accuracy and **0.4857** log loss. `reference20` scored 80.11% and `cosine40` scored 78.59% on the same holdout. The checkpoint inherits training on the official split, including those locations. Use the pilot as an adaptation check and development-test for the final comparison. [Pilot scores](result/E2/pilots/recipe_comparison.csv)

| E2 recipe | Epochs per seed | `final` macro accuracy | `final_paral` macro accuracy | Parallel − serial, 95% CI (pp) | Unseen accuracy, serial → parallel | Log loss, serial → parallel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 20 | 59.47% | 59.57% | +0.107 [−0.110, +0.314] | 55.76% → 55.84% | 1.1396 → 1.1443 |
| `lower-lr` | 20 | 59.71% | 59.62% | −0.088 [−0.272, +0.097] | 56.23% → 56.08% | 1.1227 → 1.1343 |
| `cosine40` | 40 | 59.59% | 59.67% | +0.074 [−0.095, +0.249] | 55.76% → 56.07% | 1.1423 → 1.1454 |

*Table 7. Means across seeds 17, 29, and 43 on development-test. The paired intervals use the recording-location bootstrap described above. The completed parallel download is stored locally under `final_paral 2/`.* [Serial recipe results](result/E2/recipe_comparison.csv) · [Parallel recipe results](result/E2/final_paral%202/recipe_comparison.csv)

- In `final`, `lower-lr` gains **0.247 pp overall** (95% CI [+0.002, +0.475]) and **0.468 pp on unseen devices** (95% CI [+0.098, +0.802]) over `reference20`. Overall log loss falls by **0.0169**. The lower rate gives the best log loss and unseen-device accuracy in both execution modes. In the parallel batch, `cosine40` leads it by **0.045 pp** in overall macro accuracy (95% CI [−0.272, +0.358]) at twice the epochs. [Serial lower-LR summary](result/E2/lower-lr/summary.json) · [Parallel lower-LR summary](result/E2/final_paral%202/lower-lr/summary.json)
- The serial and parallel batches match on H200 hardware, seeds, checkpoint, split hashes, model, and recipe settings. Serial training uses three DataLoader workers per trainer and parallel training uses zero. First-epoch losses match across all nine pairs, with differences appearing later. The loader change can affect how the augmentation draws consume the random sequence. Parallel-versus-serial score changes therefore include a training-pipeline difference. [Serial run settings](result/E2/reference20/run_info.json) · [Parallel worker log](result/E2/final_paral%202/batches/run-0t3gs5mz/reference20.log)

### E2 runtime

| Timing measure | Value |
| --- | ---: |
| Serial total epoch-loop time across nine fits | 31.73 min |
| Parallel epoch-loop time inside its longest worker, `cosine40` | 33.79 min |
| Parallel wall time through the last training export | 34.46 min |
| Parallel wall time including scoring | 43.15 min |
| Parallel sampled peak GPU memory | 8.13 GiB |

The parallel batch used one H200 and four allocated CPU cores with a warm feature cache. `cosine40` took about **26 s/epoch** with three workers active and about **7.9 s/epoch** after the other workers finished. Its epoch time alone exceeded the sum of the old serial epoch loops. The old batch records epoch loops and bulk evaluation times. A matched end-to-end speedup needs the elapsed time of its entire training-and-scoring cell. [Parallel timing and resources](result/E2/final_paral%202/training_timing.json) · [Parallel `cosine40` history after the other workers exited](result/E2/final_paral%202/cosine40/seed_43/training_history.csv)

## E1 and E3 parallel recipe results

The two parallel batches cover 18 fits across three recipes and seeds 17, 29, and 43. E1 and E3 share the 8,192-sample frontend, the GRU-64 readout, the starting checkpoint, and the training and test splits. E3 replaces the grouped convolution pairs in three ConvTs with the four-lane hierarchy. Each matched recipe uses the same learning-rate schedule, augmentation, and precision in both models. [E1 recipe results](result/E1/final_paral/recipe_comparison.csv) · [E3 recipe results](result/E3/final_paral/recipe_comparison.csv)

| Model | Recipe | Macro accuracy (%) | Seen-device accuracy (%) | Unseen-device accuracy (%) | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| E1 | `reference20` | 59.36 ± 0.24 | 61.15 | 55.78 | 1.1463 |
| E1 | `lower-lr` | **59.67 ± 0.16** | 61.47 | 56.09 | **1.1275** |
| E1 | `cosine40` | 59.31 ± 0.22 | 61.22 | 55.50 | 1.1532 |
| E3 | `reference20` | 57.96 ± 0.02 | 59.85 | 54.17 | **1.1703** |
| E3 | `lower-lr` | 57.06 ± 0.12 | 58.85 | 53.50 | 1.2026 |
| E3 | `cosine40` | **58.21 ± 0.27** | 60.23 | 54.18 | 1.1710 |

*Table 8. Development-test macro accuracy is the mean ± sample SD across three seeds. The other scores are three-seed means.*

### Effect of the schedule within each model

| Model and recipe change | Macro accuracy Δ [95% CI] (pp) | Seen Δ (pp) | Unseen Δ (pp) | Log loss Δ |
| --- | ---: | ---: | ---: | ---: |
| E1 `lower-lr` − `reference20` | +0.32 [+0.08, +0.56] | +0.33 | +0.30 | −0.0188 |
| E1 `cosine40` − `reference20` | −0.05 [−0.27, +0.18] | +0.07 | −0.29 | +0.0069 |
| E3 `lower-lr` − `reference20` | −0.89 [−1.24, −0.52] | −1.00 | −0.67 | +0.0322 |
| E3 `cosine40` − `reference20` | +0.26 [−0.01, +0.51] | +0.38 | +0.01 | +0.0007 |

*Table 9. Paired recording-location intervals conditional on the fitted seeds. Positive log-loss change means a worse score.*

- **E1 benefits from the lower rate.** All three seed gains are positive (+0.25 to +0.41 pp), and both overall and unseen-device log loss improve. Unseen-device accuracy rises by 0.30 pp, with a 95% interval of [−0.07, +0.66] pp. Tram (+2.07 pp) and airport (+2.01 pp) have the largest scene gains. Metro declines by 2.54 pp. E2's parallel batch also favored the lower rate by log loss, with a smaller +0.05 pp macro accuracy change. [E1 lower-LR scores](result/E1/final_paral/lower-lr/summary.json) · [E2 parallel recipe scores](result/E2/final_paral%202/recipe_comparison.csv)
- **The lower rate hurts E3 in every seed.** The overall losses are 0.77 to 1.01 pp across seeds. All three unseen devices decline, led by S4 (−0.77 pp) and S5 (−0.75 pp). The unseen-group change is −0.67 pp (95% CI [−1.27, −0.06] pp). Public square shows the largest scene decline (−4.75 pp). E3 also finishes with higher mean training loss under `lower-lr` (1.0027 versus 0.9428), consistent with weaker adaptation under this 20-epoch recipe. [E3 lower-LR results](result/E3/final_paral/lower-lr/summary.json) · [E3 reference results](result/E3/final_paral/reference20/summary.json)
- **E3's longer cosine schedule recovers some accuracy.** `cosine40` gives E3 its highest macro mean at **58.21%**, with almost all of its gain over `reference20` on seen devices (+0.38 pp versus +0.01 pp unseen). The overall interval includes zero, and log loss is nearly identical. The 40-epoch run extends training and stretches the cosine decay. `reference20` remains the shorter E3 comparison recipe. [E3 cosine40 results](result/E3/final_paral/cosine40/summary.json)

### ConvT hierarchy under matched recipes

| Matched recipe | E3 − E1 macro accuracy [95% CI] (pp) | E3 − E1 unseen accuracy (pp) | E3 − E1 log loss |
| --- | ---: | ---: | ---: |
| `reference20` | −1.40 [−2.03, −0.80] | −1.61 | +0.0240 |
| `lower-lr` | −2.61 [−3.38, −1.85] | −2.59 | +0.0750 |
| `cosine40` | −1.10 [−1.72, −0.50] | −1.32 | +0.0178 |

*Table 10. Each row compares the same recipe and matched seeds. E3 trails E1 in all nine seed-matched comparisons.*

The lower rate widens the E3 accuracy deficit relative to E1 by **1.21 pp** (95% CI [−1.62, −0.77] pp), calculated as the recipe change in E3 minus the same change in E1. The corresponding change for `cosine40` narrows the deficit by **0.30 pp** (95% CI [+0.02, +0.57] pp). These are responses of the tested ConvT replacement, including its cropped kernels and new lanes. Under every recipe, E3 consumes 5,880 more FP16 bytes and 1,310,016 more model MACs per clip than E1. [E1 measured costs](result/E1/final_paral/reference20/seed_17/complexity.json) · [E3 measured costs](result/E3/final_paral/reference20/seed_17/complexity.json)

### E1 and E3 runtime

| Parallel batch | Training wall time (min) | Bulk scoring passes (min) | Training and scoring wall time (min) | Sampled GPU peak (GiB) |
| --- | ---: | ---: | ---: | ---: |
| E1 | 76.32 | 35.41 | 112.26 | 18.99 |
| E3 | 82.48 | 32.54 | 115.55 | 18.99 |

*Table 11. Each batch contains nine fits. Both logs record H200 hardware on the same host, six allocated CPU cores, zero DataLoader workers per trainer, and a warm feature cache. Bulk scoring sums the nine recorded evaluation passes. Wall time also includes setup, profiling, and packaging.* [E1 runtime](result/E1/final_paral/training_timing.json) · [E3 runtime](result/E3/final_paral/training_timing.json)

The memory samples cover the entire GPU and can include other active processes. E3's `cosine40` averaged about 73 seconds per epoch over the first five epochs and 11 seconds over the final five. That change is consistent with contention easing as workers finished. These timings describe the recorded parallel batches. An isolated speed comparison requires matched serial and parallel runs with the same loader settings and one notebook active at a time. [Early E3 training history](result/E3/final_paral/cosine40/seed_17/training_history.csv) · [Late E3 training history](result/E3/final_paral/cosine40/seed_43/training_history.csv)

## E4 and E5 final recipe results

Both `final` batches fine-tuned their complete models from the same NTU checkpoint and scored seeds 17, 29, and 43 on the same development-test clips. They use the same three-window frontend and ConvT hierarchy. E4 retains the GRU-64 and learned mixer. E5 uses the direct mean path. Both used zero DataLoader workers. [E4 recipe results](result/E4/recipe_comparison.csv) · [E5 recipe results](result/E5/recipe_comparison.csv)

| Model | Recipe | Macro accuracy (%) | Seen accuracy (%) | Unseen accuracy (%) | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| E4 | `reference20` | 58.13 ± 0.21 | 60.05 | 54.28 | 1.1673 |
| E4 | `lower-lr` | 57.16 ± 0.13 | 58.86 | 53.75 | 1.2034 |
| E4 | `cosine40` | **58.61 ± 0.17** | 60.64 | 54.54 | **1.1596** |
| E5 | `reference20` | 57.91 ± 0.14 | 59.91 | 53.92 | 1.1763 |
| E5 | `lower-lr` | 56.87 ± 0.24 | 58.65 | 53.32 | 1.2126 |
| E5 | `cosine40` | **58.38 ± 0.23** | 60.51 | 54.14 | **1.1682** |

*Table 12. Macro accuracy is mean ± sample SD across three seeds. Other scores are three-seed means.*

### Schedule effects

| Model and recipe change | Macro accuracy Δ [95% CI] (pp) | Seen Δ (pp) | Unseen Δ (pp) | Log loss Δ |
| --- | ---: | ---: | ---: | ---: |
| E4 `lower-lr` − `reference20` | −0.97 [−1.40, −0.54] | −1.19 | −0.53 | +0.0361 |
| E4 `cosine40` − `reference20` | +0.48 [+0.19, +0.76] | +0.59 | +0.26 | −0.0077 |
| E5 `lower-lr` − `reference20` | −1.04 [−1.44, −0.63] | −1.26 | −0.60 | +0.0363 |
| E5 `cosine40` − `reference20` | +0.48 [+0.13, +0.82] | +0.60 | +0.23 | −0.0081 |

*Table 13. Paired recording-location intervals conditional on the fitted seeds.*

`cosine40` improved overall accuracy in all six seed pairs and gave both models their lowest log loss. Its unseen-device gains were smaller, with intervals that include zero. Lowering the rate hurt all six seed pairs. Public-square accuracy fell by **5.10 pp** in E4 and **4.78 pp** in E5 under `lower-lr`. The gain from `cosine40` differed by less than 0.01 pp between the two models (E5 minus E4 change, 95% CI [−0.27, +0.27] pp), so the observed schedule responses were similar. [E4 cosine40 summary](result/E4/cosine40/summary.json) · [E5 cosine40 summary](result/E5/cosine40/summary.json)

### Readout comparison

| Matched recipe | E5 − E4 macro accuracy [95% CI] (pp) | E5 − E4 unseen accuracy [95% CI] (pp) | E5 − E4 log loss |
| --- | ---: | ---: | ---: |
| `reference20` | −0.22 [−0.40, −0.03] | −0.36 [−0.68, −0.06] | +0.0090 |
| `lower-lr` | −0.28 [−0.47, −0.09] | −0.43 [−0.73, −0.13] | +0.0092 |
| `cosine40` | −0.22 [−0.43, −0.01] | −0.39 [−0.73, −0.06] | +0.0086 |

*Table 14. E5 uses the mean-only readout. Each row compares the same recipe and matched seeds.*

The overall mean loss from removing the GRU and mixer falls within the planned **0.30 pp** tolerance for all three recipes. The intervals allow larger losses, and unseen-device accuracy falls by **0.36–0.43 pp**. E5 saves **31,490 FP16 parameter bytes (25.7%)** and **440,832 model MACs per clip (3.3%)**. In the `cosine40` comparison, measured batch-one H200 latency falls from **2.960 ms to 2.768 ms**. E5 offers a smaller, faster readout, while E4 retains the accuracy advantage under the matched schedules. [E4 complexity](result/E4/cosine40/seed_17/complexity.json) · [E5 complexity](result/E5/cosine40/seed_17/complexity.json)

### Recorded runtime and recovery

| Final batch | Fresh training wall time (min) | Epoch loops (min) | Bulk scoring passes (min) | Scoring retry wall time (min) |
| --- | ---: | ---: | ---: | ---: |
| E4 | 94.47 | 94.09 | 22.19 | 7.37 |
| E5 | 94.22 | 93.82 | 22.45 | 7.38 |

Each notebook trained nine fits on an H200 with four allocated CPU cores and a warm feature cache. Both fresh timing records end at completed FP16 exports, and later attempts reused the exports to finish scoring. The retry timings cover only those attempts. Bulk scoring sums the nine saved evaluation passes. The sampled whole-device memory peak was **6.99 GiB** in both fresh batches. [E4 fresh timing](result/E4/training_timing.json) · [E4 retry](result/E4/batches/run-_3ebi3yu/training_timing.json) · [E5 fresh timing](result/E5/training_timing.json) · [E5 retry](result/E5/batches/run-b2vixxnw/training_timing.json)

## E6 final recipe results

E6 fine-tuned the full GRU-32 model from `task1_1.ckpt` for seeds 17, 29, and 43. E4, E5, and E6 share the three-window frontend and ConvT hierarchy. Within each recipe they use the same splits, optimizer, schedule, augmentations, and starting checkpoint. E6 used **three DataLoader workers** and the E4/E5 recipe batches used **zero**. That difference can affect augmentation draws and throughput. [E6 recipe results](result/E6/recipe_comparison.csv) · [E6 run settings](result/E6/reference20/run_info.json) · [E4 run settings](result/E4/reference20/run_info.json) · [E5 run settings](result/E5/reference20/run_info.json)

### E6 schedule effects

| Recipe | Macro accuracy (%) | Seen accuracy (%) | Unseen accuracy (%) | Log loss ↓ | Epoch loop per seed (min) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 58.07 ± 0.25 | 59.94 | 54.34 | 1.1694 | 3.65 |
| `lower-lr` | 57.07 ± 0.04 | 58.80 | 53.62 | 1.1989 | 3.65 |
| `cosine40` | **58.44 ± 0.19** | 60.48 | 54.35 | **1.1657** | 7.29 |

*Table 15. Macro accuracy is mean ± sample SD across three seeds. Other values are three-seed means.*

| Recipe change | Macro accuracy Δ [95% CI] (pp) | Seen Δ [95% CI] (pp) | Unseen Δ [95% CI] (pp) | Log loss Δ |
| --- | ---: | ---: | ---: | ---: |
| `lower-lr` − `reference20` | −0.99 [−1.42, −0.56] | −1.13 [−1.53, −0.71] | −0.72 [−1.39, −0.07] | +0.0295 |
| `cosine40` − `reference20` | +0.37 [−0.05, +0.77] | +0.55 [+0.09, +0.98] | +0.01 [−0.55, +0.57] | −0.0037 |

*Table 16. Intervals use paired recording-location draws conditional on the fitted seeds.*

`cosine40` improved macro accuracy by **0.22–0.58 pp** across the three seeds and gave E6 its lowest log loss. The mean gain was **0.37 pp**, with a **0.55 pp** gain on seen devices and a **0.01 pp** gain on unseen devices. The overall interval spans zero. Extending the schedule from 20 to 40 epochs increased the mean epoch-loop time from **3.65 to 7.29 min per seed**. `lower-lr` lost **0.99 pp** overall and **0.72 pp** on unseen devices. Public-square accuracy fell by **5.15 pp**, similar to the drop in E4 and E5. [E6 cosine40 summary](result/E6/cosine40/summary.json) · [E6 lower-LR summary](result/E6/lower-lr/summary.json)

### GRU-32 versus GRU-64 and mean-only

| Recipe | E6 compared with | Macro accuracy Δ [95% CI] (pp) | Unseen accuracy Δ [95% CI] (pp) | Log loss Δ |
| --- | --- | ---: | ---: | ---: |
| `reference20` | E4 | −0.06 [−0.30, +0.18] | +0.06 [−0.32, +0.41] | +0.0021 |
| `reference20` | E5 | +0.16 [−0.09, +0.41] | +0.42 [+0.09, +0.74] | −0.0069 |
| `lower-lr` | E4 | −0.08 [−0.28, +0.11] | −0.13 [−0.42, +0.14] | −0.0045 |
| `lower-lr` | E5 | +0.20 [+0.03, +0.37] | +0.30 [+0.04, +0.54] | −0.0137 |
| `cosine40` | E4 | −0.17 [−0.41, +0.05] | −0.19 [−0.57, +0.16] | +0.0061 |
| `cosine40` | E5 | +0.05 [−0.17, +0.24] | +0.21 [−0.12, +0.50] | −0.0025 |

*Table 17. Each row gives E6 minus the listed control at the same recipe, seeds, and evaluation clips. The batches used different DataLoader worker counts.*

E6's mean macro accuracy fell between E4 and E5 under all three recipes. At `cosine40`, E6 was **0.17 pp below E4** and **0.05 pp above E5**. Both intervals span zero, and the E6–E4 interval allows a loss greater than the planned **0.30 pp** tolerance. E6's three `reference20` prediction files exactly match its original runs. The original three-worker E4–E6 runs provide the cleanest 20-epoch comparison of the readouts. E6 was **0.09 pp below E4** overall, with similar unseen-device accuracy, and **0.27 pp above E5** overall and **0.75 pp above it** on unseen devices. [Original readout comparison](#gru-32-trade-off-for-e4-e6-versus-e4-and-e5) · [E6 reference20 archive](result/E6/reference20/E6_final_reference20_analysis.zip)

| Model and readout | FP16 parameter bytes | Model MACs/clip | Waveform-to-logits (ms) | Network only (ms) |
| --- | ---: | ---: | ---: | ---: |
| E4 · GRU-64 | 122,474 | 13,276,764 | 2.960 | 2.423 |
| E6 · GRU-32 | 100,586 | 12,970,332 | 3.005 | 2.458 |
| E5 · mean only | 90,984 | 12,835,932 | 2.768 | 2.231 |

*Table 18. Costs are constant across recipes. Latencies are means of the three per-seed batch-one medians for `cosine40` exports on H200.*

E6 saves **21,888 FP16 bytes (17.9%)** and **306,432 model MACs (2.3%)** versus E4. Relative to E5, it adds **9,602 bytes (10.6%)** and **134,400 MACs (1.0%)**. It meets both Task 1 cost limits. The small E6–E4 latency difference changes direction between the original matched runs and `cosine40`. E5 had the lowest measured latency for each of the three recipes. [E6 complexity](result/E6/cosine40/seed_17/complexity.json) · [E6 timing](result/E6/cosine40/seed_17/timing.json)

### E6 training and scoring time

On one H200 with four allocated CPU cores and a warm feature cache, the nine fits took **44.06 minutes** to FP16 exports, including **43.76 minutes** in epoch loops. Training and scoring took **50.51 minutes** end to end. The nine bulk scoring passes summed to **6.02 minutes**, and sampled whole-device memory peaked at **3.47 GiB**. The saved E4/E5 batches took about **94 minutes** to export with zero loader workers. In the original three-worker runs, all three models took **3.53–3.58 minutes** per 20-epoch seed in the epoch loop. The later wall times reflect both the model and the execution conditions. [E6 batch timing](result/E6/training_timing.json) · [Original E4 settings](result/E4/run_info.json) · [Original E5 settings](result/E5/run_info.json) · [Original E6 settings](result/E6/run_info.json)

## E7 final recipe results

E7 fine-tuned all parameters from `task1_1.ckpt` for seeds 17, 29, and 43. It uses one log-mel window and keeps E1’s convolutional trunk. Its readout mixes a direct frequency mean with a frequency hierarchy in place of the GRU branch. The E7 `final` runs used three DataLoader workers. The saved E1 `final_paral` runs used zero workers and trained recipes concurrently. The splits, seeds, checkpoint, and recipe settings match. [E7 recipe results](result/E7/recipe_comparison.csv) · [E7 run settings](result/E7/lower-lr/run_info.json) · [E1 run settings](result/E1/final_paral/lower-lr/run_info.json)

### E7 schedule effects

| Recipe | Macro accuracy (%) | Seen accuracy (%) | Unseen accuracy (%) | Log loss ↓ | Epoch loop per seed (min) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.20 ± 0.08 | 61.12 | 55.38 | 1.1430 | 2.59 |
| `lower-lr` | **59.65 ± 0.07** | 61.35 | **56.25** | **1.1254** | 2.59 |
| `cosine40` | 59.36 ± 0.19 | 61.20 | 55.67 | 1.1584 | 5.18 |

*Table 19. Macro accuracy is mean ± sample SD across seeds. Other values are three-seed means.*

| Recipe change | Macro accuracy Δ [95% CI] (pp) | Seen Δ [95% CI] (pp) | Unseen Δ [95% CI] (pp) | Log loss Δ |
| --- | ---: | ---: | ---: | ---: |
| `lower-lr` − `reference20` | +0.45 [+0.14, +0.74] | +0.24 [−0.04, +0.51] | +0.87 [+0.37, +1.35] | −0.0176 |
| `cosine40` − `reference20` | +0.15 [−0.11, +0.41] | +0.08 [−0.18, +0.34] | +0.29 [−0.13, +0.67] | +0.0154 |
| `lower-lr` − `cosine40` | +0.30 [−0.03, +0.60] | +0.15 [−0.19, +0.48] | +0.58 [+0.10, +1.04] | −0.0330 |

*Table 20. The paired intervals resample recording locations conditional on the fitted seeds.*

`lower-lr` improved macro accuracy in all three seeds by **0.44–0.46 pp** over `reference20`. Unseen-device accuracy rose by **0.87 pp**, with gains on S4 (**+1.28 pp**), S5 (**+0.86 pp**), and S6 (**+0.47 pp**). The largest scene gains were shopping mall (**+2.72 pp**) and airport (**+2.44 pp**). `cosine40` gained **0.15 pp** overall, with an interval spanning zero and higher log loss. `lower-lr` finished with higher unseen-device accuracy and lower log loss than `cosine40`, using about half the epoch-loop time. The three `reference20` runs reproduced the original E7 FP16 model tensors and predictions exactly. [E7 lower-LR summary](result/E7/lower-lr/summary.json) · [E7 cosine40 summary](result/E7/cosine40/summary.json) · [E7 reference20 archive](result/E7/reference20/E7_final_reference20_analysis.zip)

### E7 versus the E1 GRU control

| Recipe | E7 − E1 macro accuracy [95% CI] (pp) | E7 − E1 unseen accuracy [95% CI] (pp) | E7 − E1 log loss |
| --- | ---: | ---: | ---: |
| `reference20` | −0.15 [−0.37, +0.06] | −0.40 [−0.70, −0.11] | −0.0033 |
| `lower-lr` | −0.02 [−0.20, +0.14] | +0.16 [−0.15, +0.47] | −0.0021 |
| `cosine40` | +0.05 [−0.18, +0.27] | +0.17 [−0.18, +0.49] | +0.0052 |

*Table 21. Comparisons match the recipe, seeds, and clips. The execution mode and DataLoader worker count differ between E1 and E7.*

At `lower-lr`, E7’s **59.65%** macro accuracy was within **0.02 pp** of E1’s **59.67%**. Its **56.25%** unseen-device accuracy was **0.16 pp** higher, with an interval spanning zero. The original same-loader 20-epoch comparison remains the most direct structural test. There, E7 was **0.15 pp** behind E1 overall and **0.42 pp** behind on unseen devices. [Original readout comparison](#frequency-hierarchy-and-mean-only-readout) · [E1 lower-LR summary](result/E1/final_paral/lower-lr/summary.json)

E7 uses **86,934 FP16 parameter bytes** and **10,478,156 model MACs per clip**, saving **25.3% of parameter storage** and **3.9% of model MACs** versus E1. At `lower-lr`, the mean batch-one waveform-to-logits median was **1.817 ms** for E7 versus **1.757 ms** for E1. Network-only medians were **1.520 ms** and **1.437 ms**, respectively. The original matched runs also measured slightly higher latency for E7. [E7 complexity](result/E7/lower-lr/seed_17/complexity.json) · [E7 timing](result/E7/lower-lr/seed_17/timing.json) · [E1 timing](result/E1/final_paral/lower-lr/seed_17/timing.json)

### Frequency-branch mixer

| Recipe | Frequency-branch coefficient for seeds 17 / 29 / 43 | Full-resolution share within the hierarchy |
| --- | --- | ---: |
| `reference20` | 0 / −0.00098 / −0.00098 | 97.13–97.16% |
| `lower-lr` | 0 / −0.00098 / −0.00098 | 97.04% |
| `cosine40` | −0.00293 / −0.00195 / −0.00293 | 97.66–97.92% |

*Table 22. The branch coefficient is `1 - param3` from the saved FP16 mixer. The full-resolution share is the softmax of the saved gate logits, computed in FP32.*

`lower-lr` left the saved mixer at the same values as `reference20`. In seed 17, the frequency term was zero at inference in both exports and macro accuracy still improved by **0.44 pp**. The unconstrained mixer gives the other two seeds a small negative branch coefficient. The full-resolution gate share describes the branch’s internal weighting before the mixer scales its output. These full-model exports have no separate bypass scores. The [partFT comparison](#e7-partial-fine-tuning-results) uses a larger, frozen branch coefficient. [E7 lower-LR seed 17 export](result/E7/lower-lr/seed_17/model_fp16.pt) · [Seed 29 export](result/E7/lower-lr/seed_29/model_fp16.pt) · [Seed 43 export](result/E7/lower-lr/seed_43/model_fp16.pt)

### E7 training and scoring time

The nine serial fits on one H200 took **31.32 minutes** to FP16 export and **37.65 minutes** including development-test scoring. The allocation used four CPU cores, three DataLoader workers, and a warm feature cache. Epoch loops took **31.08 minutes** in total, the nine bulk scoring passes summed to **5.96 minutes**, and sampled whole-device GPU memory peaked at **2.48 GiB**. E1’s logged parallel batch used six cores and zero DataLoader workers per trainer, so its wall time reflects a different execution setup. [E7 batch timing](result/E7/training_timing.json) · [E1 batch timing](result/E1/final_paral/training_timing.json)

## E8 final recipe results

E2 and E8 both fine-tuned all parameters in serial `final` mode using three DataLoader workers, the same seeds (17, 29, and 43), and the same data splits, checkpoint, optimizer, and augmentations. They share the three-window frontend and original NTU ConvTs. E8 removes E2’s GRU-64 and learned mixer and feeds the direct frequency mean to the classifier. Training uses BF16 AMP in both models, with E2’s GRU computed in FP32. The `reference20` weights and predictions exactly reproduce the original runs for both models. [E2 serial recipe results](result/E2/recipe_comparison.csv) · [E8 serial recipe results](result/E8/recipe_comparison.csv) · [E2 run settings](result/E2/lower-lr/run_info.json) · [E8 run settings](result/E8/lower-lr/run_info.json)

### E8 versus E2 under matched recipes

| Recipe | Macro accuracy E2 → E8 (%) | E8 − E2 macro [95% CI] (pp) | Unseen accuracy E2 → E8 (%) | E8 − E2 unseen [95% CI] (pp) | E8 − E2 log loss [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.47 → 59.51 | +0.044 [−0.245, +0.310] | 55.76 → 55.58 | −0.175 [−0.590, +0.203] | +0.0063 [−0.0020, +0.0150] |
| `lower-lr` | 59.71 → 59.72 | +0.004 [−0.160, +0.159] | 56.23 → 55.99 | −0.236 [−0.481, +0.004] | +0.0103 [+0.0048, +0.0161] |
| `cosine40` | 59.59 → 59.41 | −0.184 [−0.359, −0.002] | 55.76 → 55.38 | −0.380 [−0.648, −0.118] | +0.0088 [+0.0040, +0.0138] |

*Table 23. Differences use unrounded three-seed means. The paired intervals use the same recording-location draws across models and seeds. Log loss averages over the sampled clips.*

- **`lower-lr` gives the closest comparison.** Both models achieve their highest macro and unseen-device means at this recipe. E8 gains **0.004 pp** overall, with a paired interval of **[−0.160, +0.159] pp**. It gives up **0.236 pp** on unseen devices, mainly S4 and S6. The unseen interval narrowly spans zero. Log loss rises from **1.1227 to 1.1330**. [E2 lower-LR summary](result/E2/lower-lr/summary.json) · [E8 lower-LR summary](result/E8/lower-lr/summary.json)
- **The longer schedule favors E2.** Under `cosine40`, E8 trails on macro accuracy in all three seeds. The mean gap is **−0.184 pp** overall and **−0.380 pp** on unseen devices. The overall interval ends just below zero at **−0.002 pp**. Across all three recipes, E2 has higher mean unseen-device accuracy and lower mean log loss. The log-loss intervals exclude zero for `lower-lr` and `cosine40`. [E2 cosine40 summary](result/E2/cosine40/summary.json) · [E8 cosine40 summary](result/E8/cosine40/summary.json)

For the ConvT ablation, the difference in macro-accuracy changes `(E5 − E4) − (E8 − E2)` is **−0.26 pp** at `reference20`, **−0.29 pp** at `lower-lr`, and **−0.04 pp** at `cosine40`. The negative values indicate a larger loss when the GRU is removed from the four-lane models. E4 and E5 used zero DataLoader workers in these recipe batches, while E2 and E8 used three. The original 20-epoch runs used three workers for all four models and give the cleaner comparison of the ConvT interaction. [Original ablation](#frequency-hierarchy-and-mean-only-readout) · [E4 and E5 final recipe results](#e4-and-e5-final-recipe-results)

### E8 schedule effects

| E8 recipe change | Macro accuracy Δ [95% CI] (pp) | Seen Δ [95% CI] (pp) | Unseen Δ [95% CI] (pp) | Log loss Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| `lower-lr` − `reference20` | +0.207 [−0.024, +0.425] | +0.106 [−0.137, +0.336] | +0.407 [+0.048, +0.761] | −0.0129 [−0.0184, −0.0076] |
| `cosine40` − `reference20` | −0.100 [−0.272, +0.086] | −0.048 [−0.266, +0.182] | −0.202 [−0.445, +0.069] | +0.0052 [+0.0010, +0.0095] |
| `lower-lr` − `cosine40` | +0.306 [+0.006, +0.585] | +0.154 [−0.182, +0.467] | +0.609 [+0.144, +1.031] | −0.0181 [−0.0250, −0.0115] |

*Table 24. Paired differences are conditional on the three fitted seeds.*

`lower-lr` improves E8’s mean macro accuracy by **0.21 pp** over `reference20`, with an interval spanning zero. Unseen-device accuracy improves **0.41 pp** with gains on S4, S5, and S6. Compared with `cosine40`, `lower-lr` improves macro accuracy in all three seeds, improves mean unseen-device accuracy by **0.61 pp**, and reduces mean log loss. It takes **2.62 minutes per seed** in the epoch loop versus **5.24 minutes** for `cosine40`. [E8 reference20 summary](result/E8/reference20/summary.json) · [E8 recipe results](result/E8/recipe_comparison.csv)

### Inference cost and runtime

E8 uses **85,104 FP16 parameter bytes** and **11,525,916 model MACs per clip**. It saves **31,490 bytes (27.0%)** and **440,832 MACs (3.7%)** versus E2 and meets both Task 1 caps. [E2 measured complexity](result/E2/lower-lr/seed_17/complexity.json) · [E8 measured complexity](result/E8/lower-lr/seed_17/complexity.json)

| Recipe | E2 waveform-to-logits (ms) | E8 waveform-to-logits (ms) | E8 latency change | Network-only E2 → E8 (ms) |
| --- | ---: | ---: | ---: | ---: |
| `reference20` | 1.864 | 1.732 | −7.1% | 1.381 → 1.232 |
| `lower-lr` | 1.875 | 1.770 | −5.6% | 1.387 → 1.258 |
| `cosine40` | 1.910 | 1.768 | −7.4% | 1.411 → 1.257 |

*Table 25. Latencies are means of the per-seed batch-one medians on H200. Waveform-to-logits time includes transfer and feature computation.* [E2 lower-LR latency](result/E2/lower-lr/seed_17/timing.json) · [E8 lower-LR latency](result/E8/lower-lr/seed_17/timing.json)

E8 took **31.70 minutes** to produce all nine exports and **39.04 minutes** including development-test scoring. On one H200 with four CPU cores and a warm feature cache, epoch loops took **31.45 minutes** and the bulk scoring passes summed to **6.93 minutes**. Sampled whole-device GPU memory peaked at **2.50 GiB**. The equivalent E2 serial epoch loops took **31.73 minutes**. [E8 batch timing](result/E8/training_timing.json) · [E2 serial epoch timings](result/E2/recipe_comparison.csv)

## E2 partial fine-tuning results

E2 partFT updates the **126 short- and medium-window weights** in the widened stem. The two slices start at zero, and the inherited parameters and BatchNorm running statistics are frozen. Dropout and the recipe augmentations remain active during training. Both E2 batches used serial `final` mode with three DataLoader workers on H200 and seeds 17, 29, and 43. The saved settings match on the input, checkpoint, precision, data splits, and recipes. The partial batch is stored under `result/E2/partFT/`. [Full-model settings](result/E2/lower-lr/run_info.json) · [PartFT settings](result/E2/partFT/lower-lr/run_info.json) · [PartFT recipe results](result/E2/partFT/recipe_comparison.csv)

### PartFT versus full-model fine-tuning

| Recipe | Macro accuracy full → partFT (%) | PartFT − full macro [95% CI] (pp) | Unseen accuracy full → partFT (%) | PartFT − full unseen [95% CI] (pp) | PartFT − full log loss [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.47 → 59.85 | +0.386 [−0.173, +0.931] | 55.76 → 56.16 | +0.407 [−0.427, +1.253] | −0.0090 [−0.0271, +0.0090] |
| `lower-lr` | 59.71 → 59.95 | +0.239 [−0.239, +0.713] | 56.23 → 56.34 | +0.118 [−0.612, +0.876] | +0.0045 [−0.0124, +0.0213] |
| `cosine40` | 59.59 → 59.93 | +0.334 [−0.230, +0.901] | 55.76 → 56.29 | +0.529 [−0.327, +1.394] | −0.0099 [−0.0263, +0.0066] |

*Table 26. Differences use unrounded three-seed means. Confidence intervals use paired recording-location draws and are conditional on the fitted seeds. Log loss averages over the sampled clips.*

PartFT increased macro accuracy in **all nine matched fits**, with mean gains of **0.24–0.39 pp** across recipes. Each recipe’s interval still includes zero. At `lower-lr`, partFT reached **59.95%** overall and **56.34%** on unseen devices, versus **59.71%** and **56.23%** with full fine-tuning. The mean log loss was slightly higher (**1.1272 vs. 1.1227**). Score spread across the three seeds was smaller under partFT for every recipe. [Full-model lower-LR summary](result/E2/lower-lr/summary.json) · [PartFT lower-LR summary](result/E2/partFT/lower-lr/summary.json)

The comparison measures freezing inherited weights and BatchNorm statistics together. Across all nine partFT FP16 exports, the frozen tensors and long-window stem slice have identical values, and both new slices have nonzero weights. The best partFT mean remains **0.41 pp below** the released NTU checkpoint evaluated locally as E0 (**60.36%**). [E2 partFT initialization check](result/E2/partFT/lower-lr/init_checks.json) · [E0 metrics](result/E0/metrics.json)

### PartFT schedule effects

| Recipe change | Macro accuracy Δ [95% CI] (pp) | Unseen accuracy Δ [95% CI] (pp) | Log loss Δ [95% CI] |
| --- | ---: | ---: | ---: |
| `lower-lr` − `reference20` | +0.100 [+0.007, +0.191] | +0.178 [+0.035, +0.316] | −0.0034 [−0.0054, −0.0016] |
| `cosine40` − `reference20` | +0.076 [−0.028, +0.170] | +0.125 [−0.048, +0.285] | +0.0017 [−0.0008, +0.0043] |
| `lower-lr` − `cosine40` | +0.024 [−0.119, +0.173] | +0.054 [−0.184, +0.301] | −0.0052 [−0.0094, −0.0012] |

*Table 27. Comparisons are within E2 partFT at matched seeds.*

`lower-lr` gave partFT its highest mean accuracy and lowest log loss. Over `reference20`, it gained **0.100 pp** overall and **0.178 pp** on unseen devices, with gains on S4, S5, and S6. Its macro accuracy was within **0.024 pp** of `cosine40` and its mean log loss was lower, with roughly half the epoch-loop time. [PartFT reference20 summary](result/E2/partFT/reference20/summary.json) · [PartFT cosine40 summary](result/E2/partFT/cosine40/summary.json)

### Training time and inference cost

| Recipe | Full epoch loop per seed (min) | PartFT epoch loop per seed (min) | Full ÷ partFT epoch time | Batch-one waveform-to-logits full → partFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| `reference20` | 2.68 | 1.22 | 2.19× | 1.864 → 1.997 |
| `lower-lr` | 2.63 | 1.22 | 2.16× | 1.875 → 2.005 |
| `cosine40` | 5.26 | 2.43 | 2.16× | 1.910 → 2.021 |

*Table 28. Timings are three-seed means on H200. Latencies average the per-seed batch-one medians.*

The nine epoch loops took **14.63 minutes** for partFT versus **31.73 minutes** for full fine-tuning, a **54% reduction**. PartFT took **14.85 minutes** to export all nine models and **21.28 minutes** including scoring, with a warm feature cache and four allocated CPU cores. Sampled whole-device GPU memory peaked at **2.54 GiB**. [PartFT batch timing](result/E2/partFT/training_timing.json) · [Full-model epoch timings](result/E2/recipe_comparison.csv)

PartFT updates **0.22%** of E2’s 58,297 parameters. The learned slices merge into the ordinary E2 stem at export, so both variants use **116,594 FP16 parameter bytes** and **11,966,748 model MACs per clip**. The recorded inference medians were slightly higher for partFT with this same inference graph. [Full-model complexity](result/E2/lower-lr/seed_17/complexity.json) · [PartFT complexity](result/E2/partFT/lower-lr/seed_17/complexity.json) · [PartFT latency](result/E2/partFT/lower-lr/seed_17/timing.json)

## E3 partial fine-tuning results

E3 partFT tuned **5,268 parameters** in the three replacement ConvT modules. BatchNorm statistics adapted inside the replacement lanes. The stem, pointwise projections, other inherited weights and BatchNorm statistics, GRU, and classifier were frozen. The partFT and full-model runs used the same NTU checkpoint, seeds, splits, input, precision, recipes, and zero DataLoader workers. PartFT ran in serial `final` mode and full E3 ran in `final_paral`. [PartFT run settings](result/E3/partFT/final/reference20/run_info.json) · [Full-model settings](result/E3/final_paral/reference20/run_info.json)

### PartFT versus full-model fine-tuning

| Recipe | Macro accuracy full → partFT (%) | PartFT − full macro [95% CI] (pp) | Unseen accuracy full → partFT (%) | PartFT − full unseen [95% CI] (pp) | PartFT − full log loss [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 57.96 → 55.14 | −2.819 [−3.531, −2.062] | 54.17 → 51.73 | −2.441 [−3.548, −1.294] | +0.0872 [+0.0640, +0.1093] |
| `lower-lr` | 57.06 → 52.84 | −4.225 [−5.209, −3.272] | 53.50 → 49.57 | −3.933 [−5.374, −2.507] | +0.1340 [+0.0963, +0.1729] |
| `cosine40` | 58.21 → 55.99 | −2.219 [−2.935, −1.461] | 54.18 → 52.50 | −1.677 [−2.709, −0.589] | +0.0537 [+0.0330, +0.0734] |

*Table 29. Differences use unrounded three-seed means. Intervals use paired recording-location draws and are conditional on the fitted seeds.*

PartFT lost macro accuracy in **all nine matched fits** and lowered mean accuracy on each of S4, S5, and S6 under every recipe. Its strongest recipe, `cosine40`, reached **55.99%** overall and **52.50%** on unseen devices, down **2.22 pp** and **1.68 pp** from full E3 under the same recipe. The largest macro gap was **4.23 pp** at `lower-lr`, where bus and shopping-mall accuracy fell by **19.62 pp** and **11.36 pp**, respectively. [PartFT recipe results](result/E3/partFT/final/recipe_comparison.csv) · [Full-model recipe results](result/E3/final_paral/recipe_comparison.csv)

The earlier serial full-model E3 used three DataLoader workers and reached **57.91%** with `reference20`, compared with **55.14%** for partFT (paired difference **−2.77 pp**, 95% CI **[−3.45, −2.03]**). Both comparisons favor full-model E3. E2 partFT added new input slices with an initial path equivalent to the NTU checkpoint. E3 partFT instead trains the substituted convolutions within a frozen network. The measured ConvT tuning loss is specific to the replacement-only scope tested here. [Original E3 summary](result/E3/summary.json) · [E2 partFT results](#e2-partial-fine-tuning-results)

### E3 partFT schedule effects

| Recipe change | Macro accuracy Δ [95% CI] (pp) | Unseen accuracy Δ [95% CI] (pp) | Log loss Δ [95% CI] |
| --- | ---: | ---: | ---: |
| `lower-lr` − `reference20` | −2.297 [−3.026, −1.623] | −2.165 [−3.283, −1.132] | +0.0790 [+0.0525, +0.1080] |
| `cosine40` − `reference20` | +0.857 [+0.457, +1.255] | +0.771 [+0.183, +1.373] | −0.0328 [−0.0455, −0.0197] |
| `cosine40` − `lower-lr` | +3.153 [+2.246, +4.145] | +2.936 [+1.541, +4.417] | −0.1118 [−0.1490, −0.0764] |

*Table 30. Comparisons are within E3 partFT at matched seeds.*

`cosine40` recovered **0.86 pp** overall and **0.77 pp** on unseen devices versus `reference20`, with gains in all three seeds. It increased the number of updates and stretched the cosine decay. `lower-lr` lost **2.30 pp** overall at the same 20-epoch budget and had the highest training loss at the final epoch. In the saved FP16 exports from `cosine40`, the full-resolution lane kept **89.0–94.6%** of the gate weight across the three blocks and seeds, down from the 97% initialization. [PartFT cosine40 summary](result/E3/partFT/final/cosine40/summary.json) · [PartFT lower-LR summary](result/E3/partFT/final/lower-lr/summary.json)

### E3 training time and inference cost

| E3 variant | Mode | Allocated CPU cores | Time to FP16 exports (min) | Training and scoring (min) | Sampled whole-GPU peak (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Full model | `final_paral` | 6 | 82.48 | 115.55 | 18.99 |
| PartFT | `final` | 4 | 31.27 | 50.79 | 3.32 |

*Table 31. Each batch produced nine FP16 exports on one H200 with a warm cache. The full-model batch ran three recipe processes concurrently, so the wall times and whole-GPU peaks reflect different execution setups.*

PartFT accumulated **31.04 minutes** in epoch loops and **19.10 minutes** in bulk scoring passes. It tunes **8.62%** of E3’s 61,111 parameters. Both scopes export the same inference architecture at **122,222 FP16 bytes** and **12,212,316 model MACs per clip**. Batch-one waveform-to-logits medians were close (**2.757 ms** for partFT and **2.766 ms** for full E3 at `cosine40`). [PartFT batch timing](result/E3/partFT/final/training_timing.json) · [Full-model batch timing](result/E3/final_paral/training_timing.json) · [PartFT inference cost](result/E3/partFT/final/cosine40/seed_17/complexity.json) · [Full-model inference cost](result/E3/final_paral/cosine40/seed_17/complexity.json)

## E4 partial fine-tuning results

**Full fine-tuning gave the best E4 result.** With `cosine40`, E4 reached **58.61%** macro accuracy with full tuning and **56.32%** with partFT. Among the partial variants, E2 led under every recipe. E4 scored slightly above E3 under two schedules, but the gains were small compared with the loss from replacing E2’s original ConvTs.

E4 partFT trained **5,394 of 61,237 parameters (8.81%)**. These comprise 126 short- and medium-window stem weights and 5,268 parameters in the three ConvT replacements. BatchNorm statistics updated only in the replacement lanes. The long-window slice, inherited projections, GRU-64 and classifier stayed frozen. All four batches below used serial `final` on H200, seeds 17, 29 and 43, the same NTU checkpoint, splits, recipe settings and precision. E4 and E2 partFT used three DataLoader workers. Full E4 and E3 partFT used zero. [E4 partFT settings](result/E4/partFT/final/cosine40/run_info.json) · [Full E4 settings](result/E4/cosine40/run_info.json) · [E2 partFT settings](result/E2/partFT/cosine40/run_info.json) · [E3 partFT settings](result/E3/partFT/final/cosine40/run_info.json)

### E4 partFT versus full fine-tuning

| Recipe | Full macro (%) | PartFT macro ± SD (%) | PartFT − full macro [95% CI] (pp) | Unseen full → partFT (%) | PartFT − full unseen [95% CI] (pp) | Log loss full → partFT ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 58.13 | 55.09 ± 0.15 | −3.035 [−3.788, −2.250] | 54.28 → 51.89 | −2.391 [−3.522, −1.245] | 1.1673 → 1.2640 |
| `lower-lr` | 57.16 | 53.25 ± 0.21 | −3.901 [−4.814, −3.001] | 53.75 → 50.35 | −3.407 [−4.751, −2.094] | 1.2034 → 1.3234 |
| `cosine40` | **58.61** | **56.32 ± 0.40** | −2.285 [−3.001, −1.551] | 54.54 → **52.94** | −1.599 [−2.672, −0.530] | 1.1596 → 1.2190 |

*Table 32. Scores are three-seed means. Differences use unrounded values. Paired 95% intervals resample recording locations within scenes and are conditional on the fitted seeds.* [Full E4 results](result/E4/recipe_comparison.csv) · [E4 partFT results](result/E4/partFT/final/recipe_comparison.csv)

Full E4 won **all nine seed–recipe pairs** on macro accuracy. Its mean accuracy was higher on every device under every recipe. At `cosine40`, partFT lost the most on metro stations (−6.68 pp) and shopping malls (−6.53 pp), despite gains on pedestrian streets (+3.36 pp) and street traffic (+2.28 pp). Seen-device accuracy fell by **2.63 pp**, a larger drop than on unseen devices. The loss therefore extends beyond device transfer. [Full E4 summary](result/E4/cosine40/summary.json) · [E4 partFT summary](result/E4/partFT/final/cosine40/summary.json)

**Check with the same worker count.** The original three-worker full E4 run used the `reference20` schedule and scored **58.15%**. Against this control, partFT lost **3.063 pp** overall (95% CI **[−3.783, −2.309]**) and **2.421 pp** on unseen devices. The close agreement with the zero-worker comparison supports the same conclusion at 20 epochs. The other two recipes lack a three-worker full E4 control. [Original E4 settings](result/E4/run_info.json) · [Original E4 scores](result/E4/summary.json) · [PartFT reference20 scores](result/E4/partFT/final/reference20/summary.json)

### E4 versus E2 and E3 under partial fine-tuning

| Recipe | E2 / E3 / E4 macro (%) | E4 − E2 macro [95% CI] (pp) | E4 − E3 macro [95% CI] (pp) | E4 − E2 unseen [95% CI] (pp) | E4 − E3 unseen [95% CI] (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.85 / 55.14 / 55.09 | −4.760 [−5.780, −3.739] | −0.045 [−0.266, +0.178] | −4.276 [−5.875, −2.711] | +0.158 [−0.189, +0.512] |
| `lower-lr` | 59.95 / 52.84 / 53.25 | −6.696 [−7.904, −5.525] | +0.416 [+0.170, +0.662] | −5.997 [−7.854, −4.206] | +0.781 [+0.457, +1.115] |
| `cosine40` | 59.93 / 55.99 / 56.32 | −3.606 [−4.486, −2.705] | +0.328 [+0.138, +0.514] | −3.354 [−4.747, −1.934] | +0.434 [+0.117, +0.766] |

*Table 33. Each difference compares partFT runs under the same recipe and seed. The intervals quantify test-location uncertainty. They do not account for differences in data loading.* [E2 partFT scores](result/E2/partFT/recipe_comparison.csv) · [E3 partFT scores](result/E3/partFT/final/recipe_comparison.csv) · [E4 partFT scores](result/E4/partFT/final/recipe_comparison.csv)

- **Adding the hierarchy to E2.** Both models use the same three windows and three workers. E2 retains the original ConvTs and trains only 126 weights. E4 lost to E2 in all nine fits and on every device averaged by recipe. Even at `cosine40`, E4 trailed by **3.61 pp** overall and **3.35 pp** on unseen devices. The largest scene losses were public squares (−7.18 pp), metro (−6.99 pp) and trams (−6.40 pp).
- **Adding the windows to E3.** Both models tune the ConvT replacements. E4 gained macro accuracy in all three seeds under both `lower-lr` and `cosine40`. At `cosine40`, S5 had the largest unseen-device gain (+1.10 pp). The `reference20` interval spans zero. Differences in worker count limit attribution of the small gains to the input change alone.

The effect of freezing followed the ConvT design across these runs. At `cosine40`, switching from full tuning to partFT changed macro accuracy by **+0.33 pp for E2**, **−2.22 pp for E3** and **−2.29 pp for E4**. E2’s interval includes zero. Both hierarchy models lost accuracy even with the longer schedule. This pattern is descriptive because E3’s full batch ran in parallel and E4’s worker count changed. [E2 comparison](#e2-partial-fine-tuning-results) · [E3 comparison](#e3-partial-fine-tuning-results)

### Schedule choice and learned weights

Within E4 partFT, `cosine40` improved on `reference20` by **1.230 pp** overall (95% CI **[+0.792, +1.662]**) and **1.047 pp** on unseen devices. All three seeds improved. Reducing the learning rate at 20 epochs lost **1.836 pp** overall (95% CI **[−2.574, −1.147]**). The longer schedule increased the number of updates and stretched cosine decay. Even this best partial run fell **1.81 pp** short of full E4 at `reference20`. [PartFT lower-lr summary](result/E4/partFT/final/lower-lr/summary.json) · [PartFT cosine40 summary](result/E4/partFT/final/cosine40/summary.json)

Both new stem slices learned nonzero weights in every E4 partFT export. Under `cosine40`, the full-resolution lane retained **89.3–94.7%** of the gate weight across blocks and seeds, close to E3 partFT’s **89.0–94.6%**. Both started at 97%. The results favor keeping the original ConvTs for stem-only adaptation. When using the hierarchy, full tuning lets the surrounding layers and their BatchNorm statistics adapt together. These runs cannot separate those two effects. [E4 training implementation](backup/E4_three_windows_and_hierarchy_partFT.ipynb) · [E3 partFT results](#e3-partial-fine-tuning-results)

### E4 training time and inference cost

| Variant | Loader workers | Epoch loops (min) | To FP16 exports (min) | Training and scoring (min) | FP16 bytes | Model MACs/clip | H200 latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E4 full | 0 | 94.09 | 94.47 | Separate retry | 122,474 | 13,276,764 | 2.960 |
| E4 partFT | 3 | 35.91 | 36.38 | 44.45 | 122,474 | 13,276,764 | 2.928 |
| E2 partFT | 3 | 14.63 | 14.85 | 21.28 | 116,594 | 11,966,748 | 2.021 |
| E3 partFT | 0 | 31.04 | 31.27 | 50.79 | 122,222 | 12,212,316 | 2.757 |

*Table 34. Training times cover all nine fits per batch with cached features. Latency averages the three batch-one waveform-to-logits medians for `cosine40`. Full E4 resumed scoring separately, so a continuous end-to-end time is unavailable.* [Full E4 timing](result/E4/training_timing.json) · [E4 partFT timing](result/E4/partFT/final/training_timing.json) · [E2 partFT timing](result/E2/partFT/training_timing.json) · [E3 partFT timing](result/E3/partFT/final/training_timing.json)

E4 partFT took **61.8% less epoch-loop time** than the full recipe batch. This difference includes the change in worker count. With three workers for both runs at `reference20`, the reduction was **14.1%** (3.57 to 3.06 minutes per seed). E4 partFT spent **7.62 minutes** in bulk scoring, and sampled whole-GPU memory peaked at **3.50 GiB**. [Original E4 epoch times](result/E4/summary.json) · [E4 partFT epoch times](result/E4/partFT/final/reference20/summary.json)

Freezing parameters leaves E4’s inference graph unchanged. Both exports meet the 128,000-byte and 30-million-model-MAC limits. Compared with E2 partFT, E4 partFT costs **5,880 extra FP16 bytes** and **1,310,016 extra MACs per clip** while scoring lower. Compared with E3 partFT, the extra two stem slices cost **252 bytes** and **1,064,448 MACs per clip**. [E4 partFT complexity](result/E4/partFT/final/cosine40/seed_17/complexity.json) · [Full E4 complexity](result/E4/cosine40/seed_17/complexity.json) · [E4 partFT latency](result/E4/partFT/final/cosine40/seed_17/timing.json)

## E8 partial fine-tuning results

**E8 partFT is the most accurate three-window model without a GRU.** With `lower-lr` it reached **59.84%** macro accuracy and **56.06%** on unseen devices. Against E2 partFT under the same recipe, it traded **0.11 pp** of overall accuracy and **0.29 pp** on unseen devices for **27.0% less parameter storage** and **12.7% lower batch-one H200 latency**. E2 partFT leads the trained variants in overall accuracy. E8’s highest mean, **59.85%** with `cosine40`, is **0.51 pp** below the released checkpoint’s **60.36%**. [E0 scores](result/E0/metrics.json) · [E8 partFT recipes](result/E8/partFT/final/recipe_comparison.csv)

E8 trains only the **126 short- and medium-window stem weights** (0.30% of 42,552 parameters). The long-window slice, inherited CNN, classifier and BatchNorm statistics stay fixed. E2 partFT uses the same training scope with the GRU-64 and learned mixer retained. All E2 and E8 batches here used the same checkpoint, three-window features, splits, recipes, seeds 17, 29 and 43, serial `final` mode and three DataLoader workers. Both used BF16 mixed precision on H200. E2 ran its GRU in FP32. [E8 partFT settings](result/E8/partFT/final/lower-lr/run_info.json) · [E8 full settings](result/E8/lower-lr/run_info.json) · [E2 partFT settings](result/E2/partFT/lower-lr/run_info.json)

### E8 partFT versus full fine-tuning

| Recipe | Macro full → partFT (%) | PartFT − full macro [95% CI] (pp) | Unseen full → partFT (%) | PartFT − full unseen [95% CI] (pp) | Log loss full → partFT ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.51 → 59.79 | +0.285 [−0.199, +0.780] | 55.58 → 55.97 | +0.387 [−0.389, +1.183] | 1.1459 → 1.1410 |
| `lower-lr` | **59.72** → 59.84 | +0.120 [−0.331, +0.588] | **55.99** → 56.06 | +0.067 [−0.601, +0.761] | 1.1330 → **1.1376** |
| `cosine40` | 59.41 → **59.85** | +0.438 [−0.092, +0.963] | 55.38 → **56.08** | +0.697 [−0.115, +1.502] | 1.1511 → 1.1426 |

*Table 35. Differences use unrounded three-seed means. Paired 95% intervals resample locations within each scene, conditional on the fitted seeds.* [Full E8 recipes](result/E8/recipe_comparison.csv) · [E8 partFT recipes](result/E8/partFT/final/recipe_comparison.csv)

E8 partFT improved macro accuracy in **eight of nine fits**. Only seed 43 at `lower-lr` declined (−0.134 pp). Each recipe’s mean increased overall and on unseen devices, although all six accuracy intervals include zero. The largest gain came at `cosine40`, where S4 and S6 improved by **0.95 pp** and **1.05 pp**. PartFT seed SDs were **0.002, 0.009 and 0.037 pp** in table order, compared with **0.255, 0.216 and 0.191 pp** for full tuning. Stable results across three seeds still leave uncertainty about performance at new locations. [PartFT reference20](result/E8/partFT/final/reference20/summary.json) · [PartFT lower-lr](result/E8/partFT/final/lower-lr/summary.json) · [PartFT cosine40](result/E8/partFT/final/cosine40/summary.json)

### Removing the GRU and mixer under stem-only tuning

| Recipe | Macro E2 → E8 (%) | E8 − E2 macro [95% CI] (pp) | Unseen E2 → E8 (%) | E8 − E2 unseen [95% CI] (pp) | E8 − E2 log loss [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.85 → 59.79 | −0.057 [−0.216, +0.094] | 56.16 → 55.97 | −0.195 [−0.436, +0.027] | +0.0104 [+0.0067, +0.0144] |
| `lower-lr` | 59.95 → 59.84 | −0.114 [−0.284, +0.054] | 56.34 → 56.06 | −0.286 [−0.536, −0.034] | +0.0105 [+0.0068, +0.0143] |
| `cosine40` | 59.93 → 59.85 | −0.079 [−0.224, +0.067] | 56.29 → 56.08 | −0.212 [−0.442, +0.001] | +0.0102 [+0.0066, +0.0140] |

*Table 36. Both models update only the two new stem slices. E8 uses the direct frequency mean. E2 retains both paths and the learned mixer.* [E2 partFT recipes](result/E2/partFT/recipe_comparison.csv) · [E8 partFT recipes](result/E8/partFT/final/recipe_comparison.csv)

All three overall intervals stay within the planned **±0.30 pp** tolerance. The trade-off is clearer on unseen devices. At `lower-lr`, E8 lost **0.36, 0.18 and 0.31 pp** on S4, S5 and S6 respectively, while the seen-device mean changed by just **−0.03 pp**. Log loss increased under every recipe, with all three intervals above zero. Keep E2 when unseen-device performance or probability quality takes priority.

The difference between the partial and full GRU-removal effects, `(E8 partFT − E2 partFT) − (E8 full − E2 full)`, was **−0.10, −0.12 and +0.10 pp** in recipe order. All three paired intervals span zero. The data give little evidence that stem-only training changes the overall accuracy cost of removing the GRU and mixer. [Full E8 versus E2](#e8-versus-e2-under-matched-recipes)

### E8 recipe choice and efficiency

For E8 partFT, **use `lower-lr` for the next comparison**. Doubling the schedule to `cosine40` while raising the peak learning rate changed macro accuracy by only **+0.011 pp** (95% CI **[−0.144, +0.160]**) and unseen accuracy by **+0.020 pp**. Log loss rose by **0.0049** (95% CI **[+0.0010, +0.0089]**). Epoch time per fit increased from **1.18 to 2.37 minutes**. [Lower-lr summary](result/E8/partFT/final/lower-lr/summary.json) · [Cosine40 summary](result/E8/partFT/final/cosine40/summary.json)

| Variant | Epoch loops (min) | To FP16 exports (min) | Training and scoring (min) | FP16 bytes | Model MACs/clip | H200 latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E8 full | 31.45 | 31.70 | 39.04 | 85,104 | 11,525,916 | 1.770 |
| E8 partFT | 14.19 | 14.41 | 21.27 | 85,104 | 11,525,916 | 1.751 |
| E2 partFT | 14.63 | 14.85 | 21.28 | 116,594 | 11,966,748 | 2.005 |

*Table 37. Times cover all nine fits with four CPU cores, one H200 and a warm feature cache. Latency averages the three batch-one waveform-to-logits medians at `lower-lr`.* [E8 full timing](result/E8/training_timing.json) · [E8 partFT timing](result/E8/partFT/final/training_timing.json) · [E2 partFT timing](result/E2/partFT/training_timing.json)

E8 partFT reduced epoch-loop time by **54.9%** and end-to-end time by **45.5%** versus full E8. Its nine bulk scoring passes took **6.47 minutes** and sampled whole-device memory peaked at **2.49 GiB**. Both E8 variants export the same network. Removing E2’s GRU and mixer saves **31,490 FP16 bytes** and **440,832 model MACs per clip (3.7%)**. At `lower-lr`, the frontends took 0.459 ms for E8 and 0.478 ms for E2, while network-only latency fell from 1.477 ms to 1.248 ms. [E8 partFT cost](result/E8/partFT/final/lower-lr/seed_17/complexity.json) · [E8 partFT latency](result/E8/partFT/final/lower-lr/seed_17/timing.json) · [E2 partFT latency](result/E2/partFT/lower-lr/seed_17/timing.json)

## E7 partial fine-tuning results

**Freezing the inherited weights helped E7, but the direct frequency mean alone scored highest.** Training only the frequency hierarchy improved overall accuracy over full E7 in all nine matched fits. The best recipe, `lower-lr`, reached **59.80% overall and 56.11% on unseen devices**. Passing the same frozen CNN features straight to the classifier after averaging over frequency reached **60.07% and 56.66%**. This makes a standalone single-window, mean-only model the next compact baseline to benchmark.

### E7 partFT versus full fine-tuning

PartFT trained **1,040 of 43,467 parameters (2.39%)** in the replacement for the GRU. These comprise 784 pointwise weights, 252 depthwise weights and four gate logits. The CNN, BatchNorm running statistics, mixer and classifier stayed fixed. Both E7 batches used the same NTU checkpoint, single 8,192-sample window, splits, recipes, seeds 17, 29 and 43, BF16 mixed precision, serial `final` mode and three DataLoader workers. The GPU differed between batches. [PartFT settings](result/E7/partFT/final/lower-lr/run_info.json) · [Full settings](result/E7/lower-lr/run_info.json)

| Recipe | Full macro (%) | PartFT macro ± SD (%) | Δ macro (pp) [95% CI] | Full unseen (%) | PartFT unseen (%) | Δ unseen (pp) [95% CI] | Full → partFT log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.202 | 59.794 ± 0.009 | +0.592 [+0.063, +1.105] | 55.38 | 56.03 | +0.650 [−0.196, +1.474] | 1.1430 → 1.1296 |
| `lower-lr` | **59.653** | **59.802 ± 0.005** | +0.149 [−0.283, +0.586] | **56.25** | **56.11** | −0.141 [−0.798, +0.550] | 1.1254 → 1.1253 |
| `cosine40` | 59.356 | 59.594 ± 0.031 | +0.239 [−0.297, +0.768] | 55.67 | 55.73 | +0.064 [−0.731, +0.850] | 1.1584 → 1.1353 |

*Table 38. Differences are partFT minus full E7 from unrounded scores. Intervals use 10,000 paired recording-location resamples. SD measures variation across the three fitted seeds.* [PartFT recipes](result/E7/partFT/final/recipe_comparison.csv) · [Full recipes](result/E7/recipe_comparison.csv)

Only `reference20` showed an overall gain whose interval excluded zero. At `lower-lr`, the **+0.295 pp** gain on seen devices outweighed a **−0.141 pp** change on unseen devices. For a trained E7, keep `lower-lr`. It essentially tied `reference20` in macro accuracy (+0.008 pp) with lower log loss. Switching from `lower-lr` to `cosine40` doubled the epochs and tripled the peak learning rate. Overall accuracy fell **0.208 pp** [−0.372, −0.031] and unseen accuracy fell **0.377 pp** [−0.645, −0.096]. These runs do not isolate the effect of extra epochs.

### What does the frequency hierarchy contribute?

The [E7 partFT notebook](E7_frequency_hierarchy_partFT.ipynb) scored two readouts from the same 28 × 16 CNN feature profile on each clip. Normal E7 mixes the direct frequency mean with the hierarchy output. The bypass sends the direct mean through the same SiLU and classifier. All nine `direct_mean.csv` files were byte-identical, so the bypass is **one frozen control** with **60.071% overall, 61.780% seen, 56.657% unseen and 1.12528 log loss**. It required no training. [Paired metrics](result/E7/partFT/final/lower-lr/seed_17/metrics.json) · [Bypass predictions](result/E7/partFT/final/lower-lr/seed_17/direct_mean.csv)

| Recipe | Δ macro vs direct (pp) [95% CI] | Δ unseen vs direct (pp) [95% CI] | Label changes | Errors corrected | Correct labels lost | Full-resolution gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | −0.277 [−0.620, +0.075] | −0.626 [−1.053, −0.172] | 1,454 | 450 | 532 | 97.30–97.34% |
| `lower-lr` | −0.269 [−0.581, +0.047] | −0.545 [−0.975, −0.093] | 1,335 | 408 | 487 | 97.22–97.24% |
| `cosine40` | −0.477 [−0.861, −0.075] | −0.923 [−1.418, −0.408] | 1,582 | 466 | 607 | 97.71–97.76% |

*Table 39. Changes from the frozen direct mean to the mixed E7 prediction. Counts are rounded means per seed over 29,680 clips. Label changes include switches between two incorrect classes. The gate column gives the range across FP16 exports.*

- **Unseen devices consistently lost accuracy.** All three unseen-device intervals fall below zero. At `lower-lr`, the hierarchy lost 0.47 pp on S4, 0.60 pp on S5 and 0.57 pp on S6. The overall interval includes zero for the two 20-epoch recipes. At `lower-lr`, log loss was nearly unchanged at 1.12534 versus 1.12528 for the direct mean.
- **The hierarchy helped some scenes.** At `lower-lr`, public square gained 4.44 pp and metro gained 2.87 pp against the direct mean. Shopping mall lost 4.28 pp, park lost 3.35 pp and tram lost 2.75 pp. On average the hierarchy introduced about 80 more errors than it corrected per seed.
- **The coarse lanes stayed close to initialization.** The frozen FP16 mixer gave the hierarchy a coefficient of 0.03857, compared with nearly zero after full tuning (Table 22). Inside the hierarchy, the full-resolution lane started at 97% and retained over 97% in every export. The paired test measures the combined effect of the hierarchy and mixer. It cannot assign the losses to any individual lane. [Initial weights](result/E7/partFT/final/lower-lr/init_checks.json) · [Exported weights](result/E7/partFT/final/lower-lr/seed_17/model_fp16.pt)

### Single-window mean as a compact baseline

| Model | Macro (%) | Unseen (%) | Δ macro vs direct mean (pp) [95% CI] | FP16 bytes | Model MACs/clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 released NTU, GRU-64 | **60.36** | **57.01** | +0.290 [+0.065, +0.502] | 116,342 | 10,902,300 |
| Frozen single-window direct mean | 60.07 | 56.66 | Reference | 84,852* | 10,461,468* |
| E2 partFT, three windows and GRU-64 | 59.95 | 56.34 | −0.119 [−0.412, +0.192] | 116,594 | 11,966,748 |
| E8 partFT, three windows and direct mean | 59.84 | 56.06 | −0.234 [−0.553, +0.098] | 85,104 | 11,525,916 |
| E7 partFT, single window and hierarchy | 59.80 | 56.11 | −0.269 [−0.581, +0.047] | 86,934 | 10,478,156 |

*Table 40. Trained variants use `lower-lr`. E0 and the frozen direct mean each have one prediction set. Asterisks mark estimated costs for a standalone export. All accuracy scores are measured on development-test.* [E0 cost](result/E0/complexity.json) · [E2 scores](result/E2/partFT/lower-lr/summary.json) · [E8 scores](result/E8/partFT/final/lower-lr/summary.json) · [E7 cost](result/E7/partFT/final/lower-lr/seed_17/complexity.json)

Removing the hierarchy and mixer would leave **42,426 parameters**. Subtracting 1,041 parameters and 16,688 model MACs from E7 gives the estimated costs above. Compared with E0, this would save **27.1% of FP16 storage** and **4.0% of model MACs** at a measured loss of **0.29 pp** overall. The direct mean also outscored E8 partFT on unseen devices by **0.599 pp** [0.100, 1.092]. E8 adds two windows and tunes their stem weights, so that comparison covers both changes.

**Next step.** Export the single-window direct mean with the inherited CNN and classifier unchanged. Verify that it reproduces the saved bypass predictions, then profile the standalone model and time it alongside E0 and E8 on one GPU. This would test the storage and latency trade-off without another training run. E0 remains the accuracy leader.

### E7 partFT runtime

| E7 batch | GPU | Epoch loops (min) | To FP16 exports (min) | Bulk scoring (min) | Total wall time (min) | Peak sampled GPU memory (GiB) | Batch-one latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | H200 | 31.08 | 31.32 | 5.96 | 37.65 | 2.48 | 1.817 |
| PartFT | L40S | 6.45 | 6.74 | 8.48 | 15.71 | 0.84 | 2.004 |

*Table 41. Times cover nine serial fits with cached training features. Time to export includes the epoch loops. Memory is sampled across the GPU. Latency averages the three `lower-lr` waveform-to-logits medians for normal E7.* [PartFT timing](result/E7/partFT/final/training_timing.json) · [Full timing](result/E7/training_timing.json) · [Latency measurement](result/E7/partFT/final/lower-lr/seed_17/timing.json)

Both training scopes export the same E7 architecture, below the 128,000-byte and 30-million-MAC limits. PartFT bulk scoring also evaluated the direct mean. The different GPUs, training scopes and scoring work prevent attributing the wall-time difference to either GPU or to freezing alone. The bypass has no standalone latency measurement.

## E4 redesign results

**The redesign recovered the accuracy lost in original E4. Full E2 achieved essentially the same scores at lower cost.** With `lower-lr`, redesigned E4 reached **59.70% overall and 56.16% on unseen devices**, up **2.54 pp** and **2.41 pp** from original E4. Full E2 reached **59.71% and 56.23%** with the same three-window input and GRU-64. The extra residual paths increased model MACs by **16.7%** over E2.

### What changed in the ConvT blocks?

Original E4 cropped NTU’s two later 5-tap convolution pairs to three taps and mixed the four lanes with a softmax. The redesign kept the original 3-, 5- and 5-tap pairs, copied each pair into the half- and quarter-resolution paths, and added three signed residuals to each main path. The main coefficient stayed at one. The nine gates and two new input slices started at zero. Each recipe’s two-clip initialization check reported **zero maximum FP32 logit difference** from NTU. All 62,962 parameters and all BatchNorm running statistics then adapted during training. [Notebook](E4_three_windows_and_hierarchy_redesign.ipynb) · [Initialization check](result/E4/redesign/final/lower-lr/init_checks.json)

The main comparisons use full-model `final` runs with identical checkpoint and split hashes, three input windows, AdamW schedules, augmentation settings, and seeds 17, 29 and 43. E2 and the redesign used three DataLoader workers. Original E4’s recipe batch used zero. Most redesign training ran on an L40S, while both controls used an H200. The paired intervals below measure recording-location uncertainty conditional on these fits. [Redesign settings](result/E4/redesign/final/lower-lr/run_info.json) · [Original E4 settings](result/E4/lower-lr/run_info.json) · [E2 settings](result/E2/lower-lr/run_info.json)

### Recipe choice

| Recipe | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss | Training min/seed | L40S latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 58.929 / 59.878 / 59.454 | 59.420 ± 0.476 | 61.24 | 55.79 | 1.1372 | 3.34 | 3.346 |
| `lower-lr` | 59.622 / 59.571 / 59.896 | **59.696 ± 0.175** | **61.47** | **56.16** | **1.1252** | 3.25 | 3.359 |
| `cosine40` | 59.516 / 59.687 / 59.528 | 59.577 ± 0.095 | 61.46 | 55.81 | 1.1408 | 6.50 | 3.298 |

*Table 42. E4 redesign on development-test. Training time averages the recorded epoch loops. Latency averages the three per-seed batch-one waveform-to-logits medians, each based on 200 clips after 30 warm-ups.* [Recipe results](result/E4/redesign/final/recipe_comparison.csv) · [Latency example](result/E4/redesign/final/lower-lr/seed_17/timing.json)

Use **`lower-lr`** for this architecture. At 20 epochs, reducing peak learning rate from 0.0003 to 0.0001 improved macro accuracy by **0.276 pp** [0.072, 0.471] and unseen accuracy by **0.370 pp** [0.022, 0.700]. Two of three seeds improved. Against `cosine40`, the macro difference was only **+0.120 pp** [−0.161, +0.392], but `lower-lr` halved training time and reduced log loss by **0.0156** [0.0085, 0.0232]. The 40-epoch recipe also raised the peak learning rate, so this comparison cannot isolate training duration.

### Original E4 and E2 controls

| Recipe | Control | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss |
| --- | --- | ---: | ---: | ---: |
| `reference20` | Original E4 | +1.294 [+0.667, +1.927] | +1.512 [+0.577, +2.477] | −0.0301 |
| `lower-lr` | Original E4 | **+2.540 [+1.786, +3.314]** | **+2.407 [+1.229, +3.629]** | −0.0782 |
| `cosine40` | Original E4 | +0.971 [+0.415, +1.541] | +1.279 [+0.416, +2.151] | −0.0187 |
| `reference20` | Full E2 | −0.045 [−0.175, +0.073] | +0.034 [−0.167, +0.225] | −0.0024 |
| `lower-lr` | Full E2 | −0.015 [−0.136, +0.114] | −0.064 [−0.224, +0.103] | +0.0025 |
| `cosine40` | Full E2 | −0.017 [−0.157, +0.127] | +0.054 [−0.193, +0.305] | −0.0014 |

*Table 43. Redesign minus the full-model control under the same recipe. Positive accuracy and negative log-loss differences favor the redesign. Intervals use 10,000 paired recording-location resamples.* [Original E4 recipes](result/E4/recipe_comparison.csv) · [Full E2 recipes](result/E2/recipe_comparison.csv)

- **Recovery over original E4.** Overall accuracy improved in all nine matched fits. At `lower-lr`, the mean improved on every device and scene. The largest increases were S6 (+4.42 pp) and public square (+9.87 pp). Against the separate three-worker original E4 baseline at `reference20`, the redesign still gained **1.266 pp** [0.584, 1.955]. Comparing each design’s best recipe reduced the gap to **1.090 pp** (redesign `lower-lr` versus original `cosine40`). Kernel preservation and residual fusion changed together, so the gains cannot be assigned to one of them. [Three-worker original E4](result/E4/summary.json) · [Redesign lower-lr](result/E4/redesign/final/lower-lr/summary.json)
- **Added value over E2.** The full E2 comparison tests whether adding the hierarchy to intact NTU convolutions helped. All three macro gaps were below 0.05 pp in magnitude, and all three intervals included zero. At `lower-lr`, the redesign changed an average of **822 of 29,680 predictions** per seed. It corrected about 271 errors and introduced 276. Airport improved by 0.90 pp while shopping mall fell by 1.31 pp. These changes largely canceled out. [E2 predictions](result/E2/lower-lr/seed_17/predictions.csv) · [Redesign predictions](result/E4/redesign/final/lower-lr/seed_17/predictions.csv)
- **Project target.** The redesign fell short of the planned **+0.5 pp over E1**. Its gains were +0.064, +0.022 and +0.268 pp in recipe order. E1 ran in parallel with zero loader workers. At `lower-lr`, the redesign trailed stem-only E2 by **0.255 pp** [−0.737, +0.229] and the released E0 by **0.664 pp** [−1.228, −0.086]. [E1 recipes](result/E1/final_paral/recipe_comparison.csv) · [E2 partFT](result/E2/partFT/lower-lr/summary.json) · [E0](result/E0/metrics.json)

### Learned residual gates

| Recipe | First ConvT | Parallel ConvT 1 | Parallel ConvT 2 |
| --- | ---: | ---: | ---: |
| `reference20` | +0.0022 / −0.0040 / −0.0008 | +0.0256 / +0.0116 / −0.0053 | +0.0424 / +0.0143 / −0.0074 |
| `lower-lr` | −0.0029 / −0.0043 / +0.0029 | +0.0122 / +0.0074 / −0.0042 | +0.0200 / +0.0084 / −0.0034 |
| `cosine40` | +0.0098 / −0.0084 / −0.0088 | +0.0441 / +0.0189 / −0.0041 | +0.0638 / +0.0224 / −0.0118 |

*Table 44. Each cell gives the mean FP16 coefficients for half resolution / quarter resolution / max pool across seeds. These are signed multipliers with the main path fixed at 1.* [Gate history](result/E4/redesign/final/lower-lr/seed_17/training_history.csv) · [Exported gates](result/E4/redesign/final/lower-lr/seed_17/complexity.json)

All 81 exported gates moved away from zero. The half-resolution path in the second parallel ConvT had the largest absolute coefficient in every fit. The later blocks consistently added both average-pooled outputs and subtracted the max-pooled output. Larger coefficients under `cosine40` did not yield better mean accuracy. Branch activation scales also affect the output, so gate magnitudes alone cannot show which paths are useful.

**Next test.** On the saved `lower-lr` exports, compare the normal prediction with all nine gates set to zero, then retain only the two later half-resolution paths. Keep the trained weights and BatchNorm statistics fixed. This would isolate the branches’ inference contribution without retraining. Full E2 remains the simpler choice for the current three-window, GRU-64 comparison.

### Measured cost and resumed training

| Model | Parameters | FP16 bytes | Model MACs/clip | Timing GPU | Batch-one latency (ms) |
| --- | ---: | ---: | ---: | --- | ---: |
| Full E2 | 58,297 | 116,594 | 11,966,748 | H200 | 1.875 |
| Original full E4 | 61,237 | 122,474 | 13,276,764 | H200 | 3.082 |
| Redesigned full E4 | 62,962 | 125,924 | 13,967,964 | L40S | 3.359 |

*Table 45. All nine redesign exports matched the planned parameter and MAC counts. Latencies use `lower-lr` and include the frontend. Hardware differs, so these times cannot isolate the architecture’s latency cost.* [E2 profile](result/E2/lower-lr/seed_17/complexity.json) · [Original E4 profile](result/E4/lower-lr/seed_17/complexity.json) · [Redesign profile](result/E4/redesign/final/lower-lr/seed_17/complexity.json)

The redesign leaves **2,076 FP16 bytes** and **16,032,036 model MACs** under the two limits. The profiler counted 13,138,524 MACs, with 829,440 added for the residual sums. Compared with original E4, this costs **3,450 additional bytes and 691,200 MACs**. Compared with E2, it costs **9,330 bytes (+8.0%) and 2,001,216 MACs (+16.7%)**. The model counts exclude handcrafted feature extraction.

The nine histories contain **240 completed epochs**, totaling **39.26 minutes** in epoch loops. The nine bulk scoring passes took **7.52 minutes**. Seed 17 of `reference20` ran epochs 1–6 on an H200 and continued at epoch 7 on an L40S. All remaining epochs and all latency measurements used the L40S. The saved batch timer reports **46.54 minutes for the resumed attempt** with four CPU cores and a sampled GPU memory peak of 2.46 GiB. A continuous wall time for both sessions is unavailable. [Mixed-GPU history](result/E4/redesign/final/reference20/seed_17/training_history.csv) · [Resumed batch timing](result/E4/redesign/final/batches/run-mf_q0c4y/training_timing.json)

## Detailed evidence tables

### Per-seed scores

| Seed | E1 (%) | E2 (%) | E3 (%) | E4 (%) | E5 (%) | E6 (%) | E7 (%) | E8 (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 59.13 | 59.05 | 57.61 | 58.04 | 57.55 | 57.84 | 59.18 | 59.26 |
| 29 | 59.74 | 59.52 | 58.21 | 58.35 | 58.10 | 58.34 | 59.29 | 59.77 |
| 43 | 59.20 | 59.82 | 57.91 | 58.07 | 57.76 | 58.02 | 59.14 | 59.49 |

| Seed | E2 − E1 (pp) | E3 − E1 (pp) | E4 − E3 (pp) | E5 − E4 (pp) | E7 − E1 (pp) | E8 − E2 (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | −0.08 | −1.52 | +0.43 | −0.49 | +0.05 | +0.21 |
| 29 | −0.22 | −1.52 | +0.13 | −0.25 | −0.45 | +0.25 |
| 43 | +0.63 | −1.29 | +0.17 | −0.31 | −0.06 | −0.33 |

### Per-device macro accuracy

| Device | Clips | E0 (%) | E1 (%) | E2 (%) | E3 (%) | E4 (%) | E5 (%) | E6 (%) | E7 (%) | E8 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 3,300 | 69.45 | 68.71 | 68.71 | 66.98 | 67.62 | 67.45 | 67.36 | 68.57 | 68.88 |
| B | 3,290 | 61.46 | 60.43 | 60.36 | 59.25 | 59.41 | 58.91 | 59.12 | 60.44 | 60.76 |
| C | 3,290 | 63.18 | 62.74 | 63.04 | 61.78 | 61.92 | 62.01 | 61.94 | 62.84 | 63.01 |
| S1 | 3,300 | 58.55 | 57.08 | 57.76 | 55.16 | 55.58 | 55.91 | 55.60 | 57.25 | 57.93 |
| S2 | 3,300 | 57.52 | 56.39 | 56.64 | 54.79 | 55.15 | 54.91 | 55.08 | 56.37 | 56.89 |
| S3 | 3,300 | 62.09 | 61.46 | 61.45 | 60.45 | 60.80 | 60.29 | 60.52 | 61.24 | 61.40 |
| S4 | 3,300 | 58.94 | 57.32 | 57.29 | 56.42 | 56.06 | 55.51 | 56.25 | 56.73 | 57.07 |
| S5 | 3,300 | 59.06 | 57.66 | 57.92 | 57.90 | 57.91 | 56.93 | 57.93 | 57.12 | 57.62 |
| S6 | 3,300 | 53.03 | 52.42 | 52.06 | 48.46 | 48.96 | 48.32 | 48.83 | 52.29 | 52.06 |

### Per-scene accuracy

| Scene | Clips | E0 (%) | E1 (%) | E2 (%) | E3 (%) | E4 (%) | E5 (%) | E6 (%) | E7 (%) | E8 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Airport | 2,960 | 52.57 | 49.39 | 51.07 | 48.36 | 49.71 | 46.76 | 50.26 | 48.90 | 50.44 |
| Bus | 2,970 | 78.89 | 74.97 | 73.48 | 74.31 | 74.01 | 73.12 | 73.91 | 74.12 | 74.92 |
| Metro | 2,970 | 54.68 | 54.99 | 55.74 | 53.52 | 53.42 | 53.60 | 53.92 | 54.03 | 55.02 |
| Metro station | 2,970 | 47.44 | 50.07 | 49.45 | 48.17 | 50.07 | 49.29 | 49.76 | 49.47 | 49.11 |
| Park | 2,970 | 83.87 | 81.57 | 82.04 | 79.55 | 81.13 | 80.33 | 81.04 | 82.11 | 81.19 |
| Public square | 2,970 | 45.49 | 45.76 | 45.31 | 39.99 | 39.18 | 40.29 | 39.49 | 47.10 | 48.19 |
| Shopping mall | 2,970 | 62.96 | 59.38 | 56.96 | 61.28 | 58.56 | 57.90 | 58.47 | 58.41 | 57.55 |
| Street pedestrian | 2,970 | 36.09 | 34.58 | 35.81 | 31.55 | 32.94 | 35.41 | 31.96 | 35.78 | 36.57 |
| Street traffic | 2,970 | 73.97 | 76.91 | 77.34 | 76.91 | 77.63 | 77.58 | 77.13 | 76.30 | 75.59 |
| Tram | 2,960 | 67.64 | 65.91 | 67.45 | 65.46 | 64.89 | 63.75 | 64.73 | 65.81 | 66.52 |

### Verification and source files

- For the E4 redesign, matched 270 archived files against their extracted contents across 15 recipe ZIPs from the redesign and full and partial E2/E4. Recomputed scores from the per-clip predictions and paired comparisons across 29,680 clips and 146 recording locations. Checked every redesign epoch, the zero-gate initialization, all nine FP16 exports, the 3/5/5 kernel shapes and all 81 final gate values against the histories and profiles. [Redesign archive](result/E4/redesign/final/lower-lr/E4_redesign_final_lower-lr_analysis.zip) · [FP16 example](result/E4/redesign/final/lower-lr/seed_17/model_fp16.pt)

- For E7 partFT, verified all 117 files inside the six full and partial recipe ZIPs against the extracted files. Checked all 18 training histories and FP16 layouts, including parameter counts, mixer values and hierarchy gates. All nine partFT exports shared the same 96 inherited tensors, including BatchNorm buffers. These matched the corresponding frozen E2 partFT tensors using its long-window stem slice. Recomputed E7 scores and paired intervals from 29,680 clips at 146 locations, including the direct-mean control, E0 and the E2/E8 partFT comparisons. [E7 partFT archive](result/E7/partFT/final/lower-lr/E7_partFT_final_lower-lr_analysis.zip) · [Full E7 archive](result/E7/lower-lr/E7_final_lower-lr_analysis.zip) · [Frozen E2 tensors](result/E2/partFT/lower-lr/seed_17/model_fp16.pt)

- For E8 partFT, verified all 216 files in the 12 E2/E8 full and partial recipe ZIPs. Matched 36 prediction sets and E0 on 29,680 clips from 146 recording locations. Recomputed scores and paired intervals. Strictly reloaded all 36 FP16 exports. In each E8 partFT export both new slices were nonzero, all inherited tensors matched the FP16 checkpoint values, and the GRU and mixer were absent. [E8 partFT archive](result/E8/partFT/final/lower-lr/E8_partFT_final_lower-lr_analysis.zip) · [E8 full archive](result/E8/lower-lr/E8_final_lower-lr_analysis.zip)

- For the E4 partFT comparison, verified all 216 archived files against the extracted contents of 12 recipe ZIPs from full E4 and partial E2, E3 and E4. Aligned 36 recipe prediction sets plus three original full E4 sets on the same 29,680 clips and 146 locations. Recomputed scores and paired intervals, checked the FP16 parameter counts and layouts, and verified that inherited tensors and the long-window slice were identical across all nine E4 partFT exports. [E4 partFT archive](result/E4/partFT/final/cosine40/E4_partFT_final_cosine40_analysis.zip) · [E4 full-model archive](result/E4/cosine40/E4_final_cosine40_analysis.zip)

- For E3 partFT, verified all 108 files across the six full-model and partFT recipe ZIPs. Aligned the 18 recipe prediction sets and three original serial E3 prediction sets by clip, label, device, and recording location. Recomputed the scores and paired intervals over 29,680 clips. Verified the 5,268 replacement parameters, frozen inherited tensors, and common inference layout across the FP16 exports. [E3 full-model results](result/E3/final_paral/recipe_comparison.csv) · [E3 partFT results](result/E3/partFT/final/recipe_comparison.csv)

- For E2 partFT, verified all 108 archived files across the six full-model and partFT recipe ZIPs. Matched 18 fitted prediction sets and the E0 predictions on the same 29,680 clips and 146 recording locations. Recomputed the metrics and paired intervals and checked the tensor layouts, learned stem slices, and frozen values in the FP16 exports. [Full-model lower-LR archive](result/E2/lower-lr/E2_final_lower-lr_analysis.zip) · [PartFT lower-LR archive](result/E2/partFT/lower-lr/E2_partFT_final_lower-lr_analysis.zip)

- For E8, verified 54 files in the three final recipe ZIPs. Aligned the 18 E2/E8 serial prediction sets on the same 29,680 clips and 146 locations and recomputed the scores, paired differences, and intervals. Verified the readout in all 18 FP16 exports and used the corresponding E4/E5 predictions for the ConvT comparison. [E2 lower-LR archive](result/E2/lower-lr/E2_final_lower-lr_analysis.zip) · [E8 lower-LR archive](result/E8/lower-lr/E8_final_lower-lr_analysis.zip)

- For E7, verified 54 files in the three final recipe ZIPs and 51 files in the E1 parallel recipe ZIPs. Aligned all 18 E1/E7 prediction sets on the same 29,680 clips and recomputed the accuracy, log loss, and paired comparisons. Read the branch and mixer weights from all nine E7 FP16 exports. [E7 lower-LR archive](result/E7/lower-lr/E7_final_lower-lr_analysis.zip)

- For E6, verified 54 files in the three recipe ZIPs. Matched all 27 E4–E6 prediction sets by ordered clip, label, device, and location, and recomputed macro accuracy, log loss, and paired recording-location intervals. Checked model cost and latency records across all recipe and seed combinations. [E6 cosine40 archive](result/E6/cosine40/E6_final_cosine40_analysis.zip)

- For the matched E0–E8 runs, verified all 25 prediction sets over the same 29,680 clips and 146 recording locations. Reconstructed the official test TSV from the ordered filenames and labels and reproduced its recorded SHA-256. Recomputed macro accuracy, multiclass log loss and subgroup scores from the probabilities and reproduced the saved summaries.
- Verified ZIP integrity and byte-for-byte equality for 148 archived files against the extracted results. Checked all 24 trained FP16 exports against the reported parameter counts and byte totals. The schedule, seeds, starting checkpoint and split hashes match across E1–E8. E7 exports contain the new four-lane frequency branch and inherited mixer. E8 exports have the widened stem and mean-only readout. Both experiments match their planned network costs.
- The E0–E8 analysis ZIPs contain predictions, timing, and run settings. [E7 analysis archive](result/E7/E7_analysis.zip) · [E8 analysis archive](result/E8/E8_analysis.zip)

- For the E2 recipe runs, checked all 18 serial and parallel prediction sets against the same ordered development-test clips. The six analysis archives matched their extracted contents. Recomputed the paired differences from the per-clip predictions. [Serial archive](result/E2/reference20/E2_final_reference20_analysis.zip) · [Parallel archive](result/E2/final_paral%202/reference20/E2_final_paral_reference20_analysis.zip)
- For the E1 and E3 parallel recipe batches, matched all 18 prediction sets on the same 29,680 ordered development-test clips and verified all 105 files in the six analysis archives against their extracted contents. Recomputed the paired differences and the recipe-by-model changes from those predictions. [E1 example archive](result/E1/final_paral/reference20/E1_final_paral_reference20_analysis.zip) · [E3 example archive](result/E3/final_paral/reference20/E3_final_paral_reference20_analysis.zip)
- For the E4 and E5 final recipe batches, checked all 18 prediction sets on the same ordered development-test clips and verified all 108 archived files. Recomputed the paired schedule and readout differences. [E4 example archive](result/E4/cosine40/E4_final_cosine40_analysis.zip) · [E5 example archive](result/E5/cosine40/E5_final_cosine40_analysis.zip)

## References

1. Schmid et al., *Low-Complexity Acoustic Scene Classification with Device Information in the DCASE 2025 Challenge*. [Task paper][task-paper] · [Official benchmark][task]
2. Heittola, Mesaros and Virtanen, *TAU Urban Acoustic Scenes 2022 Mobile, Development dataset*. [Zenodo release][tau]
3. Tan et al., *Acoustic Scene Classification Using CNN-GRU Model Without Knowledge Distillation*. [Technical report][ntu-paper] · [Pinned source revision][ntu-revision]
4. Schindler, Lidy and Rauber, *Multi-Temporal Resolution Convolutional Neural Networks for the DCASE Acoustic Scene Classification Task* (2017). [Technical report][multires]
5. Jiang, Liu and Li, *Multi-scale pyramid pooling with low complexity for acoustic scene classification*, Scientific Reports 16, 19818 (2026). [Article][pyramid]

[task]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information
[baseline]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#baseline-results
[splits]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#development-dataset
[metrics]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#evaluation
[complexity]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#calculating-parameter-memory-and-macs
[task-paper]: https://arxiv.org/abs/2505.01747
[leaderboard]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information-results
[tau]: https://zenodo.org/records/6337421
[ntu-paper]: https://dcase.community/documents/challenge2025/technical_reports/DCASE2023_TAN_72_t1.pdf
[ntu]: https://github.com/joesephgit/DCASE2025
[ntu-training]: https://github.com/joesephgit/DCASE2025/blob/4c7f3ca525a4c09bf23660719721a196a1d0bf23/train_base_dcase_2025.py
[ntu-revision]: https://github.com/joesephgit/DCASE2025/tree/4c7f3ca525a4c09bf23660719721a196a1d0bf23
[multires]: https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Schindler_153.pdf
[pyramid]: https://doi.org/10.1038/s41598-026-50487-1
