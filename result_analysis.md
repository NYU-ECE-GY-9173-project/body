# DCASE 2025 Task 1 result analysis

**Best observed mean.** [E4 opt5 `contrast-soft-mix20`](#opt5-results) scored **60.398%** on development-test, including **57.263%** on unseen devices. E0 scored **60.360%** overall. E4’s gain was **+0.037 percentage points** with a paired 95% interval of **[−0.133, +0.219]**. These local results do not establish a reliable improvement over NTU’s checkpoint.

**Model choice.** E4 combines both proposed changes and has the highest observed mean. [E2 opt4 `contrast-low10`](#opt4-results) scored **60.390%** with 9,330 fewer FP16 bytes, 2,001,216 fewer MACs and roughly one-third lower measured latency than E4. The strongest single-window hierarchy remained [E3 opt4 `half-low10`](#opt4-results) at **60.364%**. [Final recipe design](plan.md#opt5-recipes) · [Gate and input tests](#opt5-input-and-gate-ablations) · [Inference cost](#opt5-cost-and-runtime)

**[Does the redesigned ConvT make the GRU redundant?](#opt5-gru-ablation)** The evidence favors keeping recurrence. Removing the GRU and mixer reduced accuracy in all three matched E4–E5 pairs. E5 lost **0.203 pp** overall and **0.269 pp** on unseen devices. With the same redesign, E6’s adapted GRU-32 saved **17.4%** of E4’s parameter storage with a smaller **0.061 pp** overall loss.

**[Opt4 and opt5 complexity audit](#opt4-and-opt5-complexity-audit).** All 66 FP16 exports fit both Task 1 model limits. E4 used 98.38% of the parameter allowance and 46.56% of the model MAC allowance. The [preprocessing measurements](#why-the-model-mac-count-starts-at-the-spectrogram) show the additional cost of using three windows.

The E0–E8 results cover the released NTU checkpoint and the matched architecture experiments. The E1–E8 recipe batches test learning rate and schedule length. E2 compares serial and parallel execution. The E2, E3 and [E4 partFT batches](#e4-partial-fine-tuning-results) test updating only the new stem slices, the ConvT replacements, or both. [E7 partFT](#e7-partial-fine-tuning-results) trains the frequency hierarchy alone and tests the frozen direct mean with the hierarchy bypassed. [E8 partFT](#e8-partial-fine-tuning-results) repeats stem-only tuning after removing the GRU and mixer. E4 denotes the original softmax hierarchy unless labeled [E4 redesign](#e4-redesign-results) or E4 opt1 through opt5. E5 and E6 use the original hierarchy in the earlier runs and the redesigned one in opt5.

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
- **Waveform frontend.** The dense mel projections do 34,611,456 MACs for one window and 103,834,368 for three windows, plus FFT work. We report this cost separately from network MACs and include preprocessing in measured waveform-to-logits latency. See [how the official checker handles log-mel features](#why-the-model-mac-count-starts-at-the-spectrogram).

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
- **E3's longer cosine schedule recovers some accuracy.** `cosine40` gave the original E3 its highest macro mean at **58.21%**, with almost all of its gain over `reference20` on seen devices (+0.38 pp versus +0.01 pp unseen). The overall interval includes zero, and log loss is nearly identical. The 40-epoch run extends training and stretches the cosine decay. `reference20` remains the shorter E3 comparison recipe. [E3 cosine40 results](result/E3/final_paral/cosine40/summary.json)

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

The comparison measures freezing inherited weights and BatchNorm statistics together. Across all nine partFT FP16 exports, the frozen tensors and long-window stem slice have identical values, and both new slices have nonzero weights. The best mean in this initial partFT batch was **0.41 pp below** the released NTU checkpoint evaluated locally as E0 (**60.36%**). [E2 partFT initialization check](result/E2/partFT/lower-lr/init_checks.json) · [E0 metrics](result/E0/metrics.json)

### PartFT schedule effects

| Recipe change | Macro accuracy Δ [95% CI] (pp) | Unseen accuracy Δ [95% CI] (pp) | Log loss Δ [95% CI] |
| --- | ---: | ---: | ---: |
| `lower-lr` − `reference20` | +0.100 [+0.007, +0.191] | +0.178 [+0.035, +0.316] | −0.0034 [−0.0054, −0.0016] |
| `cosine40` − `reference20` | +0.076 [−0.028, +0.170] | +0.125 [−0.048, +0.285] | +0.0017 [−0.0008, +0.0043] |
| `lower-lr` − `cosine40` | +0.024 [−0.119, +0.173] | +0.054 [−0.184, +0.301] | −0.0052 [−0.0094, −0.0012] |

*Table 27. Comparisons are within E2 partFT at matched seeds.*

Among the three original partFT recipes, `lower-lr` gave the highest mean accuracy and lowest log loss. The [E2 opt1 follow-up](#e2-opt1-results) uses it as the control. Over `reference20`, it gained **0.100 pp** overall and **0.178 pp** on unseen devices, with gains on S4, S5, and S6. Its macro accuracy was within **0.024 pp** of `cosine40` and its mean log loss was lower, with roughly half the epoch-loop time. [PartFT reference20 summary](result/E2/partFT/reference20/summary.json) · [PartFT cosine40 summary](result/E2/partFT/cosine40/summary.json)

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

**Full fine-tuning gave the best result for the original softmax E4.** With `cosine40`, E4 reached **58.61%** macro accuracy with full tuning and **56.32%** with partFT. Among the partial variants, E2 led under every recipe. E4 scored slightly above E3 under two schedules, but the gains were small compared with the loss from replacing E2’s original ConvTs.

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

**Stem-only tuning improved on full E8 under all three original recipes.** With `lower-lr` it reached **59.84%** macro accuracy and **56.06%** on unseen devices. Against E2 partFT under the same recipe, it traded **0.11 pp** of overall accuracy and **0.29 pp** on unseen devices for **27.0% less parameter storage** and **12.7% lower batch-one H200 latency**. E2 partFT led the original partFT comparisons. E8’s highest mean in this batch, **59.85%** with `cosine40`, is **0.51 pp** below the released checkpoint’s **60.36%**. The [E8 opt1 follow-up](#e8-opt1-results) tests a smaller learning rate and two classifier updates. [E0 scores](result/E0/metrics.json) · [E8 partFT recipes](result/E8/partFT/final/recipe_comparison.csv)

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

For E8 partFT, **`lower-lr` is the 20-epoch control** for the [opt1 comparison](#e8-opt1-results). Doubling the schedule to `cosine40` while raising the peak learning rate changed macro accuracy by only **+0.011 pp** (95% CI **[−0.144, +0.160]**) and unseen accuracy by **+0.020 pp**. Log loss rose by **0.0049** (95% CI **[+0.0010, +0.0089]**). Epoch time per fit increased from **1.18 to 2.37 minutes**. [Lower-lr summary](result/E8/partFT/final/lower-lr/summary.json) · [Cosine40 summary](result/E8/partFT/final/cosine40/summary.json)

| Variant | Epoch loops (min) | To FP16 exports (min) | Training and scoring (min) | FP16 bytes | Model MACs/clip | H200 latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E8 full | 31.45 | 31.70 | 39.04 | 85,104 | 11,525,916 | 1.770 |
| E8 partFT | 14.19 | 14.41 | 21.27 | 85,104 | 11,525,916 | 1.751 |
| E2 partFT | 14.63 | 14.85 | 21.28 | 116,594 | 11,966,748 | 2.005 |

*Table 37. Times cover all nine fits with four CPU cores, one H200 and a warm feature cache. Latency averages the three batch-one waveform-to-logits medians at `lower-lr`.* [E8 full timing](result/E8/training_timing.json) · [E8 partFT timing](result/E8/partFT/final/training_timing.json) · [E2 partFT timing](result/E2/partFT/training_timing.json)

E8 partFT reduced epoch-loop time by **54.9%** and end-to-end time by **45.5%** versus full E8. Its nine bulk scoring passes took **6.47 minutes** and sampled whole-device memory peaked at **2.49 GiB**. Both E8 variants export the same network. Removing E2’s GRU and mixer saves **31,490 FP16 bytes** and **440,832 model MACs per clip (3.7%)**. At `lower-lr`, the frontends took 0.459 ms for E8 and 0.478 ms for E2, while network-only latency fell from 1.477 ms to 1.248 ms. [E8 partFT cost](result/E8/partFT/final/lower-lr/seed_17/complexity.json) · [E8 partFT latency](result/E8/partFT/final/lower-lr/seed_17/timing.json) · [E2 partFT latency](result/E2/partFT/lower-lr/seed_17/timing.json)

## E7 partial fine-tuning results

**Freezing the inherited weights helped E7, but the direct frequency mean alone scored highest.** Training only the frequency hierarchy improved overall accuracy over full E7 in all nine matched fits. The best original partFT recipe, `lower-lr`, reached **59.80% overall and 56.11% on unseen devices**. Passing the same frozen CNN features straight to the classifier after averaging over frequency reached **60.07% and 56.66%**. The [opt1 follow-up](#e7-opt1-results) tests a smaller learning rate and two mixer settings.

### E7 partFT versus full fine-tuning

PartFT trained **1,040 of 43,467 parameters (2.39%)** in the replacement for the GRU. These comprise 784 pointwise weights, 252 depthwise weights and four gate logits. The CNN, BatchNorm running statistics, mixer and classifier stayed fixed. Both E7 batches used the same NTU checkpoint, single 8,192-sample window, splits, recipes, seeds 17, 29 and 43, BF16 mixed precision, serial `final` mode and three DataLoader workers. The GPU differed between batches. [PartFT settings](result/E7/partFT/final/lower-lr/run_info.json) · [Full settings](result/E7/lower-lr/run_info.json)

| Recipe | Full macro (%) | PartFT macro ± SD (%) | Δ macro (pp) [95% CI] | Full unseen (%) | PartFT unseen (%) | Δ unseen (pp) [95% CI] | Full → partFT log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.202 | 59.794 ± 0.009 | +0.592 [+0.063, +1.105] | 55.38 | 56.03 | +0.650 [−0.196, +1.474] | 1.1430 → 1.1296 |
| `lower-lr` | **59.653** | **59.802 ± 0.005** | +0.149 [−0.283, +0.586] | **56.25** | **56.11** | −0.141 [−0.798, +0.550] | 1.1254 → 1.1253 |
| `cosine40` | 59.356 | 59.594 ± 0.031 | +0.239 [−0.297, +0.768] | 55.67 | 55.73 | +0.064 [−0.731, +0.850] | 1.1584 → 1.1353 |

*Table 38. Differences are partFT minus full E7 from unrounded scores. Intervals use 10,000 paired recording-location resamples. SD measures variation across the three fitted seeds.* [PartFT recipes](result/E7/partFT/final/recipe_comparison.csv) · [Full recipes](result/E7/recipe_comparison.csv)

Only `reference20` showed an overall gain whose interval excluded zero. At `lower-lr`, the **+0.295 pp** gain on seen devices outweighed a **−0.141 pp** change on unseen devices. The opt1 comparison uses `lower-lr` as the previous trained E7 control. It essentially tied `reference20` in macro accuracy (+0.008 pp) with lower log loss. Switching from `lower-lr` to `cosine40` doubled the epochs and tripled the peak learning rate. Overall accuracy fell **0.208 pp** [−0.372, −0.031] and unseen accuracy fell **0.377 pp** [−0.645, −0.096]. These runs do not isolate the effect of extra epochs.

### What does the frequency hierarchy contribute?

The [E7 partFT notebook](backup/E7_frequency_hierarchy_partFT.ipynb) scored two readouts from the same 28 × 16 CNN feature profile on each clip. Normal E7 mixes the direct frequency mean with the hierarchy output. The bypass sends the direct mean through the same SiLU and classifier. All nine `direct_mean.csv` files were byte-identical, so the bypass is **one frozen control** with **60.071% overall, 61.780% seen, 56.657% unseen and 1.12528 log loss**. It required no training. [Paired metrics](result/E7/partFT/final/lower-lr/seed_17/metrics.json) · [Bypass predictions](result/E7/partFT/final/lower-lr/seed_17/direct_mean.csv)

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

**Follow-up measurement.** [E7 opt2](#e7-opt2-results) confirmed the estimated storage and MACs with a standalone FP16 export. It reproduced the H200 bypass labels and true-class probabilities exactly. The earlier L40S bypass in Table 40 differs from the H200 version on [two labels](#does-the-hierarchy-beat-the-direct-mean).

### E7 partFT runtime

| E7 batch | GPU | Epoch loops (min) | To FP16 exports (min) | Bulk scoring (min) | Total wall time (min) | Peak sampled GPU memory (GiB) | Batch-one latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | H200 | 31.08 | 31.32 | 5.96 | 37.65 | 2.48 | 1.817 |
| PartFT | L40S | 6.45 | 6.74 | 8.48 | 15.71 | 0.84 | 2.004 |

*Table 41. Times cover nine serial fits with cached training features. Time to export includes the epoch loops. Memory is sampled across the GPU. Latency averages the three `lower-lr` waveform-to-logits medians for normal E7.* [PartFT timing](result/E7/partFT/final/training_timing.json) · [Full timing](result/E7/training_timing.json) · [Latency measurement](result/E7/partFT/final/lower-lr/seed_17/timing.json)

Both training scopes export the same E7 architecture, below the 128,000-byte and 30-million-MAC limits. PartFT bulk scoring also evaluated the direct mean. The different GPUs, training scopes and scoring work prevent attributing the wall-time difference to either GPU or to freezing alone. [Table 70](#e7-opt2-efficiency-and-model-choice) gives the later standalone latency measurement.

## E4 redesign results

**The redesign recovered the accuracy lost in original E4. Full E2 achieved essentially the same scores at lower cost.** With `lower-lr`, redesigned E4 reached **59.70% overall and 56.16% on unseen devices**, up **2.54 pp** and **2.41 pp** from original E4. Full E2 reached **59.71% and 56.23%** with the same three-window input and GRU-64. The extra residual paths increased model MACs by **16.7%** over E2.

### What changed in the ConvT blocks?

Original E4 cropped NTU’s two later 5-tap convolution pairs to three taps and mixed the four lanes with a softmax. The redesign kept the original 3-, 5- and 5-tap pairs, copied each pair into the half- and quarter-resolution paths, and added three signed residuals to each main path. The main coefficient stayed at one. The nine gates and two new input slices started at zero. Each recipe’s two-clip initialization check reported **zero maximum FP32 logit difference** from NTU. All 62,962 parameters and all BatchNorm running statistics then adapted during training. [Notebook](backup/E4_three_windows_and_hierarchy_redesign.ipynb) · [Initialization check](result/E4/redesign/final/lower-lr/init_checks.json)

The main comparisons use full-model `final` runs with identical checkpoint and split hashes, three input windows, AdamW schedules, augmentation settings, and seeds 17, 29 and 43. E2 and the redesign used three DataLoader workers. Original E4’s recipe batch used zero. Most redesign training ran on an L40S, while both controls used an H200. The paired intervals below measure recording-location uncertainty conditional on these fits. [Redesign settings](result/E4/redesign/final/lower-lr/run_info.json) · [Original E4 settings](result/E4/lower-lr/run_info.json) · [E2 settings](result/E2/lower-lr/run_info.json)

### Recipe choice

| Recipe | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss | Training min/seed | L40S latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 58.929 / 59.878 / 59.454 | 59.420 ± 0.476 | 61.24 | 55.79 | 1.1372 | 3.34 | 3.346 |
| `lower-lr` | 59.622 / 59.571 / 59.896 | **59.696 ± 0.175** | **61.47** | **56.16** | **1.1252** | 3.25 | 3.359 |
| `cosine40` | 59.516 / 59.687 / 59.528 | 59.577 ± 0.095 | 61.46 | 55.81 | 1.1408 | 6.50 | 3.298 |

*Table 42. E4 redesign on development-test. Training time averages the recorded epoch loops. Latency averages the three per-seed batch-one waveform-to-logits medians, each based on 200 clips after 30 warm-ups.* [Recipe results](result/E4/redesign/final/recipe_comparison.csv) · [Latency example](result/E4/redesign/final/lower-lr/seed_17/timing.json)

Use **`lower-lr`** as the full-model control for [E4 opt1](#e4-opt1-results). At 20 epochs, reducing peak learning rate from 0.0003 to 0.0001 improved macro accuracy by **0.276 pp** [0.072, 0.471] and unseen accuracy by **0.370 pp** [0.022, 0.700]. Two of three seeds improved. Against `cosine40`, the macro difference was only **+0.120 pp** [−0.161, +0.392], but `lower-lr` halved training time and reduced log loss by **0.0156** [0.0085, 0.0232]. The 40-epoch recipe also raised the peak learning rate, so this comparison cannot isolate training duration.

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

## E2 opt1 results

**`micro-lr` led E2 opt1.** The smaller learning rate gave the highest opt1 development-test macro accuracy (**60.04%**), highest unseen-device accuracy (**56.46%**) and lowest log loss (**1.1220**). The 10-epoch alternative `short10` came within **0.026 pp** overall. Both improved on the earlier stem-only control in all three seeds. [E2 opt2](#e2-opt2-results) tested the lower learning rate and shorter schedule together.

### E2 recipe comparison

All three opt1 recipes started from `task1_1.ckpt` and trained only the 126 new stem weights. The long-window weights, inherited CNN, GRU, mixer, classifier and BatchNorm statistics stayed fixed. The nine opt1 fits used an L40S and the two earlier `lower-lr` controls used an H200. All used three loader workers, batch size 128, BF16 mixed precision with an FP32 GRU, and the same training and development-test splits. [Opt1 notebook](backup/E2_three_window_input_opt1.ipynb) · [Opt1 settings](result/E2/opt1/micro-lr/run_info.json) · [Stem-only control](result/E2/partFT/lower-lr/run_info.json)

| Recipe | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Full E2 `lower-lr` | 59.825 / 59.584 / 59.727 | 59.712 ± 0.121 | 61.46 | 56.23 | 1.1227 |
| Stem-only `lower-lr` | 59.957 / 59.930 / 59.967 | 59.951 ± 0.019 | 61.76 | 56.34 | 1.1272 |
| `micro-lr` | 60.061 / 60.014 / 60.037 | **60.037 ± 0.024** | **61.83** | **56.46** | **1.1220** |
| `short10` | 60.048 / 60.001 / 59.987 | 60.012 ± 0.032 | 61.80 | 56.43 | 1.1247 |
| `light-mask` | 59.967 / 59.933 / 59.947 | 59.949 ± 0.017 | 61.75 | 56.35 | 1.1277 |

*Table 46. Development-test scores across three independent fits per recipe. The first row updates the entire network. The other four rows train only the short- and medium-window stem slices.* [Opt1 scores](result/E2/opt1/recipe_comparison.csv) · [Stem-only results](result/E2/partFT/lower-lr/summary.json) · [Full-model results](result/E2/lower-lr/summary.json)

| Comparison | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `micro-lr` − stem-only `lower-lr` | +0.086 [−0.013, +0.190] | +0.121 [−0.077, +0.335] | −0.0052 [−0.0081, −0.0025] |
| `short10` − stem-only `lower-lr` | +0.061 [−0.024, +0.147] | +0.091 [−0.082, +0.272] | −0.0024 [−0.0046, −0.0004] |
| `light-mask` − stem-only `lower-lr` | −0.002 [−0.126, +0.121] | +0.007 [−0.196, +0.203] | +0.0005 [−0.0021, +0.0030] |
| `micro-lr` − `short10` | +0.026 [−0.046, +0.103] | +0.030 [−0.097, +0.169] | −0.0028 [−0.0042, −0.0013] |
| `micro-lr` − full E2 `lower-lr` | +0.326 [−0.154, +0.813] | +0.239 [−0.490, +0.998] | −0.0007 [−0.0171, +0.0157] |
| `micro-lr` − E0 | −0.323 [−0.690, +0.061] | −0.545 [−0.989, −0.084] | +0.0074 [−0.0013, +0.0160] |

*Table 47. Differences use unrounded scores and 10,000 paired bootstrap samples of recording locations. Higher accuracy and lower log loss favor the first model. E0 is a single checkpoint evaluation. These exploratory intervals describe test-location uncertainty given the fitted seeds. They do not account for repeated recipe selection on development-test.*

- **Learning rate.** Reducing the 20-epoch schedule from 1e-4 → 1e-5 to 3e-5 → 3e-6 raised macro accuracy by 0.104, 0.084 and 0.071 pp across the three seeds. On average, about 434 predictions changed per seed, correcting 161 errors and introducing 135. S4, S5 and S6 gained 0.11, 0.19 and 0.06 pp respectively. [Micro-lr summary](result/E2/opt1/micro-lr/summary.json)
- **Training duration.** Keeping the same peak and final rates as the stem-only control and compressing the cosine schedule into ten epochs retained nearly all of the best recipe’s accuracy. The shorter run still had higher log loss than `micro-lr`. [Short10 summary](result/E2/opt1/short10/summary.json)
- **Frequency masking.** Halving the mask setting from 48 to 24 produced almost no net change in overall accuracy, unseen accuracy or log loss. Keep 48 for comparisons with the other models. [Light-mask summary](result/E2/opt1/light-mask/summary.json)

### How much did the new windows help?

The initial widened stem matched NTU’s FP32 logits on both preflight clips because the two new slices started at zero. Across seeds, the mean L2 norm of the 126 learned weights was **0.0380** for `micro-lr`, **0.0484** for `short10`, **0.0708** for `light-mask` and **0.0673** for the earlier stem-only `lower-lr`. The strongest E2 recipe moved the new weights **43.5% less** from zero than the control. The norms describe parameter changes. The contribution to predictions also depends on the input features. [Initialization](result/E2/opt1/micro-lr/init_checks.json) · [Micro-lr FP16 export](result/E2/opt1/micro-lr/seed_17/model_fp16.pt) · [Control FP16 export](result/E2/partFT/lower-lr/seed_17/model_fp16.pt)

E0 led the E2 opt1 comparison at **60.36% overall and 57.01% unseen**. Against E0, `micro-lr` gained **4.93 pp** on public square but lost **5.88 pp** on shopping mall. Its unseen-device gap was concentrated on S4 (−0.73 pp) and S5 (−0.88 pp), with S6 nearly unchanged (−0.03 pp). The results support conservative tuning within E2. They have yet to demonstrate that adding the two windows beats the original single-window checkpoint. [E0 predictions](result/E0/predictions.csv) · [Micro-lr predictions](result/E2/opt1/micro-lr/seed_17/predictions.csv)

The [E7 frozen direct mean](#single-window-mean-as-a-compact-baseline) scored **60.071%** without additional training. The E2 `micro-lr` difference was **−0.033 pp** [−0.314, +0.266]. These models differ in both frontend and readout. The [matched GRU and mixer ablation](#opt1-accuracy-and-inference-cost) pairs E2 and E8 under `micro-lr` with the same seeds. Both update the same 126 stem weights. E8’s two head recipes also train its classifier, which changes the interpretation of that comparison.

### E2 opt1 runtime and inference cost

| Recipe | Epochs per seed | Mean training time per seed (s) | Bulk scoring, three seeds (min) | L40S latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| `micro-lr` | 20 | 50.90 | 3.97 | 1.435 |
| `short10` | 10 | 22.76 | 3.03 | 1.432 |
| `light-mask` | 20 | 45.56 | 3.01 | 1.426 |

*Table 48. Training times sum recorded epochs. Latency averages three batch-one waveform-to-logits medians, each measured over 200 clips after 30 warm-ups. The first `micro-lr` epoch took 19.41 s against a batch median of 2.27 s. Its first scoring pass also took 115 s against about 60 s for most others.* [Epoch history](result/E2/opt1/micro-lr/seed_17/training_history.csv) · [First scoring pass](result/E2/opt1/micro-lr/seed_17/metrics.json) · [Latency](result/E2/opt1/micro-lr/seed_17/timing.json)

All nine fits completed in **16.56 minutes** on one L40S with four CPU cores and cached features. The 150 epoch loops took **5.96 minutes**, FP16 exports were ready after **6.16 minutes**, and bulk scoring took **10.01 minutes** (60% of total wall time). Sampled whole-GPU memory peaked at **1.56 GiB**. The earlier H200 batch used 240 epochs and different recipes, so the two wall times cannot establish a hardware speedup. [Batch timing](result/E2/opt1/training_timing.json)

All exports retained **58,297 parameters, 116,594 FP16 bytes and 11,966,748 model MACs per clip**. This leaves **11,406 bytes** and **18,033,252 MACs** below the two limits. Relative to E0 the extra input channels cost 252 bytes and 1,064,448 model MACs, excluding handcrafted feature extraction. [Export profile](result/E2/opt1/micro-lr/seed_17/complexity.json)

## E4 opt1 results

**`gate-only` led redesigned E4 opt1 at 59.887%.** It gained **0.191 percentage points (pp)** over the previous best, full `lower-lr`, while updating just 135 of 62,962 parameters. The earlier model still had lower log loss. Within opt1, training the coarse paths and updating their BatchNorm statistics together hurt accuracy. [E4 opt2](#e4-opt2-results) kept the same 135 trainable parameters and varied their learning rates.

### E4 training scope and scores

Each fit started from `task1_1.ckpt` with the same three windows, intact 3/5/5-tap convolutions, nine zero-initialized gates and GRU-64. All four recipes used 20 epochs, batch size 128, the same augmentation and three loader workers. The earlier `lower-lr` run trained the entire network at a peak rate of 1e-4. [Full redesign settings](result/E4/redesign/final/lower-lr/run_info.json) · [Opt1 notebook](backup/E4_three_windows_and_hierarchy_opt1.ipynb)

| Recipe | Trainable | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ | Train s/seed |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Full `lower-lr` | 62,962 | 59.622 / 59.571 / 59.896 | 59.696 ± 0.175 | 61.466 | 56.162 | **1.1252** | 195.12 |
| `gate-only` | 135 | 59.923 / 59.872 / 59.866 | **59.887 ± 0.031** | **61.695** | **56.276** | 1.1327 | **119.74** |
| `residual-partFT` | 4,791 | 59.320 / 59.276 / 59.319 | 59.305 ± 0.025 | 61.295 | 55.330 | 1.1481 | 134.38 |
| `differential-lr` | 62,962 | 59.551 / 59.507 / 59.433 | 59.497 ± 0.060 | 61.194 | 56.108 | 1.1277 | 193.56 |

*Table 49. Development-test means and sample SD over three fits. Times cover epoch loops on L40S. The earlier full run used a different host.* [Earlier scores](result/E4/redesign/final/recipe_comparison.csv) · [Opt1 scores](result/E4/opt1/recipe_comparison.csv)

- **`gate-only`** updates the 126 short- and medium-window stem weights plus nine signed gates at a peak of 1e-4. It freezes all BatchNorm statistics. The largest mean gate was +0.0328 on the half-resolution path of ConvT 2b. Its quarter-resolution and max-pool gates averaged −0.0054 and −0.0027. Gate values alone cannot quantify the contribution of each path. [Exported gates](result/E4/opt1/gate-only/seed_17/complexity.json)
- **`residual-partFT`** adds the 4,656 coarse-path parameters and updates only those paths’ BatchNorm statistics. Compared with `gate-only`, macro accuracy fell in every seed and on all three unseen devices. This comparison changes both the weights and running statistics, so it cannot separate their effects. [Training scope](result/E4/opt1/residual-partFT/run_info.json)
- **`differential-lr`** trains the entire model with peak rates of 3e-4 for the gates, 1e-4 for the new stem slices and coarse paths, and 1e-5 for inherited parameters. It had the lowest log loss among the new recipes, but trailed the earlier full run in macro accuracy in all three seeds. [Learning rates](result/E4/opt1/differential-lr/seed_17/training_history.csv)

### E4 versus the previous best

| First recipe minus control | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `gate-only` − full redesign `lower-lr` | +0.191 [−0.285, +0.660] | +0.114 [−0.623, +0.857] | +0.0075 [−0.0093, +0.0246] |
| `residual-partFT` − full redesign `lower-lr` | −0.392 [−0.896, +0.105] | −0.832 [−1.589, −0.054] | +0.0229 [+0.0051, +0.0409] |
| `differential-lr` − full redesign `lower-lr` | −0.200 [−0.606, +0.190] | −0.054 [−0.587, +0.483] | +0.0025 [−0.0079, +0.0129] |
| `gate-only` − `residual-partFT` | +0.582 [+0.239, +0.925] | +0.946 [+0.456, +1.435] | −0.0153 [−0.0223, −0.0082] |
| `gate-only` − original E4 full `cosine40` | +1.281 [+0.552, +2.027] | +1.741 [+0.509, +2.988] | −0.0269 [−0.0518, −0.0026] |

*Table 50. Differences use unrounded values. Here and below, 95% intervals use 10,000 paired recording-location resamples within scenes. They condition on the fitted seeds and omit uncertainty from selecting recipes on development-test.* [Earlier redesign](result/E4/redesign/final/lower-lr/summary.json) · [Original E4](result/E4/cosine40/summary.json) · [Gate-only](result/E4/opt1/gate-only/summary.json)

Against full redesign `lower-lr`, `gate-only` gained **0.301, 0.301 and −0.030 pp** by seed. It changed 2,824 predictions per seed on average, correcting about 961 errors and introducing 905. Public square gained 5.14 pp while shopping mall lost 3.42 pp. On unseen devices, S6 gained 0.45 pp and S5 lost 0.14 pp. The macro interval spans zero, so the higher mean is tentative. [Full predictions](result/E4/redesign/final/lower-lr/seed_17/predictions.csv) · [Gate-only predictions](result/E4/opt1/gate-only/seed_17/predictions.csv)

The **1.281 pp** gain over the best original softmax E4 (58.606%) combines architecture and training changes. To assess the hierarchy more directly, compare `gate-only` with [E2 partFT `lower-lr`](result/E2/partFT/lower-lr/summary.json). Both train the stem slices on the same schedule with BatchNorm frozen. E4 also learns nine gates. It trailed E2 in every seed, averaging **−0.064 pp** [−0.203, +0.074] and **+0.0055 log loss** [+0.0021, +0.0091]. This leaves little evidence that adding the hierarchy improves the three-window GRU model. The controls used different GPUs.

## E8 opt1 results

**Use `micro-lr` for the compact three-window model.** Its **59.877%** mean was just **0.029 pp** above the previous best, partFT `cosine40`. The more convincing gain was a **0.0098 reduction in log loss** in half the epochs. Updating the classifier lowered mean accuracy under both tested schedules.

### E8 training scope and scores

All E8 runs use the same three-window input, mean-only readout and inference architecture. The stem-only recipes train 126 weights. `micro-lr` decays from 3e-5 to 3e-6 over 20 epochs. The two classifier recipes use the earlier 20-epoch `lower-lr` stem schedule, 1e-4 to 1e-5, and train another 290 weights and biases. All five partial recipes freeze the long-window slice and BatchNorm statistics. [Opt1 notebook](backup/E8_three_windows_mean_only_opt1.ipynb) · [Micro-lr settings](result/E8/opt1/micro-lr/run_info.json)

| Recipe | Epochs | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ | Train s/seed |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Full `lower-lr` | 20 | 59.562 / 59.624 / 59.963 | 59.716 ± 0.216 | 61.582 | 55.990 | 1.1330 | 157.23 |
| PartFT `cosine40` | 40 | 59.832 / 59.822 / 59.890 | 59.848 ± 0.037 | **61.736** | 56.077 | 1.1426 | 141.90 |
| PartFT `lower-lr` | 20 | 59.836 / 59.846 / 59.829 | 59.837 ± 0.009 | 61.729 | 56.057 | 1.1376 | 70.92 |
| `micro-lr` | 20 | 59.927 / 59.866 / 59.839 | **59.877 ± 0.045** | 61.734 | **56.168** | **1.1328** | 44.34 |
| `stem-head` | 20 | 59.686 / 59.636 / 59.565 | 59.629 ± 0.061 | 61.527 | 55.838 | 1.1423 | 44.70 |
| `stem-head-diff` | 20 | 59.693 / 59.683 / 59.642 | 59.673 ± 0.027 | 61.583 | 55.859 | 1.1381 | 45.10 |

*Table 51. The first three controls used H200. The last three ran on L40S. Epoch-loop times include hardware effects. The 40-to-20 epoch reduction is directly comparable.* [Full E8](result/E8/recipe_comparison.csv) · [E8 partFT](result/E8/partFT/final/recipe_comparison.csv) · [E8 opt1](result/E8/opt1/recipe_comparison.csv)

### E8 versus the previous best

| First recipe minus control | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `micro-lr` − partFT `cosine40` | +0.029 [−0.195, +0.254] | +0.091 [−0.253, +0.460] | −0.0098 [−0.0164, −0.0033] |
| `micro-lr` − partFT `lower-lr` | +0.040 [−0.075, +0.156] | +0.111 [−0.084, +0.318] | −0.0049 [−0.0077, −0.0021] |
| `micro-lr` − full `lower-lr` | +0.161 [−0.293, +0.639] | +0.178 [−0.481, +0.870] | −0.0002 [−0.0155, +0.0147] |
| `stem-head` − partFT `lower-lr` | −0.208 [−0.504, +0.078] | −0.219 [−0.595, +0.150] | +0.0046 [−0.0018, +0.0109] |
| `stem-head-diff` − partFT `lower-lr` | −0.164 [−0.366, +0.033] | −0.199 [−0.494, +0.084] | +0.0005 [−0.0044, +0.0053] |
| `stem-head-diff` − `stem-head` | +0.044 [−0.098, +0.192] | +0.020 [−0.162, +0.208] | −0.0042 [−0.0070, −0.0013] |

*Table 52. The earlier partFT `cosine40` is the previous accuracy leader. PartFT `lower-lr` controls for the 20-epoch schedule and matches the stem learning rate in the two classifier runs.* [Cosine40](result/E8/partFT/final/cosine40/summary.json) · [Lower-lr](result/E8/partFT/final/lower-lr/summary.json) · [Micro-lr](result/E8/opt1/micro-lr/summary.json)

- **Previous best.** Against `cosine40`, the three macro changes were +0.094, +0.044 and −0.051 pp. About 955 predictions changed per seed, with 324 errors corrected and 315 introduced. Park improved 1.47 pp while metro fell 1.62 pp. The overall gain is small relative to location uncertainty. [Predictions](result/E8/opt1/micro-lr/seed_17/predictions.csv)
- **Lower stem learning rate.** Against 20-epoch partFT `lower-lr`, `micro-lr` improved all three seeds and the mean on each unseen device. The mean L2 norm of the two new FP16 stem slices fell from 0.0648 to 0.0356. The smaller updates preserved accuracy and reduced log loss against both stem-only controls. [Earlier weights](result/E8/partFT/final/lower-lr/seed_17/model_fp16.pt) · [Micro-lr weights](result/E8/opt1/micro-lr/seed_17/model_fp16.pt)
- **Classifier updates.** Both head recipes trailed the matched stem-only `lower-lr` in every seed. Reducing the classifier peak from 1e-4 to 1e-5 helped recover 0.044 pp and lowered log loss. Neither head recipe justified updating the classifier at these rates. [Stem-head settings](result/E8/opt1/stem-head/run_info.json) · [Differential settings](result/E8/opt1/stem-head-diff/run_info.json)

## Opt1 accuracy and inference cost

**E2 `micro-lr` led opt1 on three-window accuracy and E8 `micro-lr` had the smallest, fastest of these three exports.** E4 `gate-only` demonstrates how much of the original E4 accuracy loss can be recovered by preserving the pretrained paths. Its small lead over E8 cost an extra 40,820 FP16 bytes and 2,442,048 model MACs per clip.

| Best opt1 recipe | Macro (%) | Unseen (%) | Log loss ↓ | Parameters | FP16 bytes | Model MACs/clip | L40S latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 `micro-lr` | **60.037** | **56.465** | **1.1220** | 58,297 | 116,594 | 11,966,748 | 1.435 |
| E4 `gate-only` | 59.887 | 56.276 | 1.1327 | 62,962 | 125,924 | 13,967,964 | 2.223 |
| E8 `micro-lr` | 59.877 | 56.168 | 1.1328 | **42,552** | **85,104** | **11,525,916** | **1.282** |

*Table 53. Both new batches and E2 opt1 used the same L40S host. Latency averages three per-seed batch-one waveform-to-logits medians, each from 200 clips after 30 warm-ups. Model MACs exclude feature extraction. All three meet the 128,000-byte and 30-million model MAC limits.* [E2 profile](result/E2/opt1/micro-lr/seed_17/complexity.json) · [E4 profile](result/E4/opt1/gate-only/seed_17/complexity.json) · [E8 profile](result/E8/opt1/micro-lr/seed_17/complexity.json)

| First model minus control | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| E8 `micro-lr` − E2 `micro-lr` | −0.160 [−0.329, +0.005] | −0.296 [−0.565, −0.024] | +0.0108 [+0.0071, +0.0146] |
| E4 `gate-only` − E2 `micro-lr` | −0.150 [−0.323, +0.017] | −0.189 [−0.489, +0.086] | +0.0107 [+0.0055, +0.0164] |
| E4 `gate-only` − E8 `micro-lr` | +0.010 [−0.204, +0.219] | +0.108 [−0.227, +0.423] | −0.0001 [−0.0050, +0.0048] |

*Table 54. E8 versus E2 uses the same `micro-lr` schedule and 126 trainable weights. The E4 comparisons change architecture and training scope together.* [E2 predictions](result/E2/opt1/micro-lr/seed_17/predictions.csv) · [E4 predictions](result/E4/opt1/gate-only/seed_17/predictions.csv) · [E8 predictions](result/E8/opt1/micro-lr/seed_17/predictions.csv)

- **GRU and mixer ablation.** Removing both in E8 saved 27.0% of E2’s FP16 storage, 3.7% of its model MACs and 10.7% of measured latency. Macro accuracy fell in all three seeds. The overall interval narrowly includes zero. Unseen accuracy fell on S4, S5 and S6 by 0.37, 0.17 and 0.34 pp. The unseen and log-loss intervals both favor E2.
- **E4 versus E8.** Predictions differed on exactly 1,000 clips per seed on average. E4 corrected about 337 E8 errors while introducing 334. The 0.010 pp difference gives little basis for preferring E4 on accuracy. E8 used 32.4% less FP16 storage, 17.5% fewer model MACs and 42.3% lower measured latency.
- **Reference point.** E0’s released checkpoint still leads at 60.360%. E4 and E8 trailed it by 0.473 and 0.483 pp. The [frozen E7 direct mean](#single-window-mean-as-a-compact-baseline) reached 60.071% as a diagnostic bypass on L40S. [E7 opt2](#e7-opt2-results) later benchmarked that path as a standalone model on H200.

### Opt1 training and evaluation time

| Batch | Epoch loops (min) | To FP16 exports (min) | Bulk scoring (min) | Total (min) | Sampled GPU peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| E4 opt1 | 22.38 | 22.60 | 8.37 | 31.39 | 3.74 |
| E8 opt1 | 6.71 | 6.89 | 9.17 | 16.44 | 1.53 |

*Table 55. Each fresh serial batch ran 180 epochs across nine fits on one L40S with four CPU cores, three loader workers and cached features. Time to exports includes the epoch loops. Total time also includes scoring, benchmarking and packaging. Memory is whole-device use, starting at 1.73 GiB for E4 and 0.45 GiB for E8.* [E4 timing](result/E4/opt1/training_timing.json) · [E8 timing](result/E8/opt1/training_timing.json)

E4 `gate-only` cut epoch-loop time by **38.1%** versus `differential-lr` in the same batch. Freezing weights kept inference work unchanged. E4 opt1 latencies ranged from 2.223 to 2.233 ms across recipe means. The earlier full redesign `lower-lr` measured 3.359 ms on another L40S host, so the timing change cannot be attributed to freezing. In E8, bulk scoring alone took **55.8%** of the total. [E4 latency](result/E4/opt1/gate-only/seed_17/timing.json) · [Prior E4 latency](result/E4/redesign/final/lower-lr/seed_17/timing.json) · [E8 latency](result/E8/opt1/micro-lr/seed_17/timing.json)

## E7 opt1 results

**`small-mixer` reached 60.020% macro accuracy and 56.492% on unseen devices**, the highest trained E7 means in opt1. It improved on the previous partFT `lower-lr` by **0.218 percentage points (pp) overall and 0.380 pp unseen**. The frozen direct mean still scored higher in all nine opt1 fits. These results motivated a closer test of the mixer and learning rate in [opt2](#e7-opt2-results).

### E7 recipe comparison

Each fit started from `task1_1.ckpt` and used the same single-window input, 34,900 training clips, 20 epochs and frozen CNN, BatchNorm statistics and classifier. All recipes trained the 1,040 frequency hierarchy parameters. Only `adaptive-mixer` also trained the scalar `param3`. The previous partFT control ran on an L40S and opt1 ran on an H200. [Notebook](backup/E7_frequency_hierarchy_opt1.ipynb) · [Previous control](result/E7/partFT/final/lower-lr/run_info.json) · [New settings](result/E7/opt1/small-mixer/run_info.json)

| Recipe | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| PartFT `lower-lr` | 59.808 / 59.797 / 59.801 | 59.802 ± 0.005 | 61.650 | 56.111 | 1.12534 |
| `micro-lr` | 59.986 / 60.010 / 59.996 | 59.997 ± 0.012 | 61.780 | 56.438 | **1.12432** |
| `adaptive-mixer` | 59.905 / 59.946 / 59.939 | 59.930 ± 0.022 | 61.736 | 56.323 | 1.12528 |
| `small-mixer` | 60.020 / 60.023 / 60.016 | **60.020 ± 0.003** | **61.787** | **56.492** | 1.12499 |
| Frozen direct mean | One shared prediction set | 60.074 | 61.785 | 56.657 | 1.12528 |

*Table 56. Development-test results on 29,680 clips. Bold marks the best trained E7 mean for each metric. The final row bypasses the hierarchy and mixer while reusing the frozen CNN and classifier.* [Opt1 scores](result/E7/opt1/recipe_comparison.csv) · [PartFT scores](result/E7/partFT/final/recipe_comparison.csv) · [Direct predictions](result/E7/opt1/small-mixer/seed_17/direct_mean.csv)

| First recipe minus control | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `micro-lr` − partFT `lower-lr` | +0.195 [+0.073, +0.317] | +0.327 [+0.160, +0.498] | −0.0010 [−0.0028, +0.0008] |
| `adaptive-mixer` − partFT `lower-lr` | +0.128 [+0.041, +0.216] | +0.212 [+0.102, +0.320] | −0.0001 [−0.0015, +0.0014] |
| `small-mixer` − partFT `lower-lr` | **+0.218 [+0.094, +0.342]** | **+0.380 [+0.206, +0.557]** | −0.0004 [−0.0024, +0.0018] |
| `small-mixer` − full E7 `lower-lr` | +0.367 [−0.053, +0.788] | +0.239 [−0.416, +0.919] | −0.0004 [−0.0139, +0.0132] |
| `small-mixer` − `adaptive-mixer` | +0.090 [+0.022, +0.159] | +0.168 [+0.052, +0.282] | −0.0003 [−0.0010, +0.0004] |
| `small-mixer` − `micro-lr` | +0.023 [−0.013, +0.057] | +0.054 [−0.022, +0.132] | +0.0007 [+0.0002, +0.0011] |

*Table 57. Differences use unrounded scores and 10,000 paired recording-location resamples within scenes. Intervals describe variation across test locations given these fitted seeds. Repeated recipe selection on development-test adds uncertainty. The comparison against full E7 uses its best saved run. The new recipe names have no matching full-training rows in the notebook CSV.* [Full E7](result/E7/lower-lr/summary.json) · [PartFT control](result/E7/partFT/final/lower-lr/summary.json)

- **Previous best.** All three recipes improved both macro and unseen accuracy in every matched seed against partFT `lower-lr`. With `small-mixer`, macro gains were +0.212, +0.226 and +0.216 pp. Accuracy rose on S4, S5 and S6 by 0.28, 0.56 and 0.30 pp. About 299 labels changed per seed, with 138 corrections and 73 previously correct clips lost.
- **Learning rate.** `micro-lr` kept the NTU mixer frozen and lowered the peak from 1e-4 to 3e-5. It gave the lowest log loss. Its accuracy difference from `small-mixer` is too small to establish a clear advantage across locations. The two recipes change both learning rate and mixer setting.
- **Mixer.** The two mixer recipes retained the 1e-4 peak. The adaptive hierarchy coefficient fell from 0.03834 to 0.01484–0.01610 by epoch 5 and averaged 0.01628 after FP16 export. Fixing it at 0.01 before export (0.009765625 after rounding) gave higher accuracy in all three seeds. [Adaptive history](result/E7/opt1/adaptive-mixer/seed_17/training_history.csv) · [Fixed mixer](result/E7/opt1/small-mixer/init_checks.json)

### Does the hierarchy beat the direct mean?

All nine opt1 bypass files were byte-identical. Compared with the earlier L40S bypass, the current H200 bypass changed two predicted labels. One additional tram clip became correct, moving the overall score from **60.071% to 60.074%**. Unseen accuracy stayed at 56.657%. The comparison below uses the bypass from the same opt1 forward passes. [Earlier bypass](result/E7/partFT/final/lower-lr/seed_17/direct_mean.csv) · [Current paired metrics](result/E7/opt1/small-mixer/seed_17/metrics.json)

| Recipe | Hierarchy coefficient | Full-resolution gate | Δ macro vs direct (pp) [95% CI] | Δ unseen vs direct (pp) [95% CI] | Labels changed | Corrected / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `micro-lr` | 0.03857 | 97.14% | −0.077 [−0.303, +0.157] | −0.219 [−0.590, +0.167] | 1,100 | 351 / 374 |
| `adaptive-mixer` | 0.01628 | 97.26% | −0.144 [−0.410, +0.129] | −0.333 [−0.743, +0.096] | 1,209 | 380 / 423 |
| `small-mixer` | 0.00977 | 97.32% | −0.054 [−0.281, +0.176] | −0.165 [−0.541, +0.222] | 1,086 | 351 / 367 |

*Table 58. The outer coefficient multiplies the hierarchy output before classification. The inner gate weights the full-resolution lane within the hierarchy. Values are means over the three FP16 exports. Counts are rounded per-seed averages. Label changes include switches between incorrect classes.*

For `small-mixer`, the seen-device difference was only **+0.001 pp**. Losses on S4, S5 and S6 were 0.19, 0.04 and 0.26 pp. The hierarchy helped public square (+3.98 pp) and metro (+2.33 pp) but hurt shopping mall (−3.46 pp) and park (−2.48 pp). It introduced 16 more errors than it corrected per seed. All six accuracy intervals in Table 58 include zero. The results favor testing a standalone direct mean for its simplicity, with no clear evidence that the hierarchy improves accuracy.

### E7 efficiency and model choice

| Opt1 recipe | Epoch loops (s/seed) | Bulk scoring for three seeds (min) | H200 latency (ms) |
| --- | ---: | ---: | ---: |
| `micro-lr` | 35.62 | 3.32 | 1.777 |
| `adaptive-mixer` | 34.06 | 2.65 | 1.778 |
| `small-mixer` | 33.92 | 2.38 | 1.782 |

*Table 59. Bulk scoring included both readouts. The first pass took 99.88 s. Latency averages the normal model’s three batch-one waveform-to-logits medians over 200 clips each after 30 warm-ups.* [Timing example](result/E7/opt1/small-mixer/seed_17/timing.json) · [Batch timing](result/E7/opt1/training_timing.json)

The nine fits used one H200, four CPU cores, three loader workers and cached features. The 180 epoch loops took **5.18 minutes**, exports were ready after **5.40 minutes**, and scoring took **8.35 minutes** of the **14.19-minute** total. Sampled whole-GPU memory peaked at **1.35 GiB**. All nine normal exports used **43,467 parameters, 86,934 FP16 bytes and 10,478,156 model MACs per clip**. Even the smallest mixer executes the complete hierarchy. [Export profile](result/E7/opt1/small-mixer/seed_17/complexity.json)

**E7 is competitive with E2 at lower inference cost.** Compared with [E2 `micro-lr`](#e2-opt1-results), E7 `small-mixer` finished **0.018 pp behind** overall [−0.273, +0.224] and **0.027 pp ahead** on unseen devices [−0.391, +0.442]. E7 used 25.4% less FP16 storage, 12.4% fewer model MACs and one analysis window instead of three. Its 60.020% also exceeded E4 `gate-only` and E8 `micro-lr` by 0.133 and 0.143 pp. E0 still led E7 by 0.341 pp. E2, E4 and E8 opt1 ran on an L40S. [E2 opt2](#e2-opt2-results) adds a separate H200 timing comparison.

**Follow-up.** The [E7 opt2 notebook](backup/E7_frequency_hierarchy_opt2.ipynb) exported the frozen direct mean separately and benchmarked it at **60.074%** and **1.367 ms/clip** on H200. [Opt2 design](plan.md#opt2-recipes) · [Standalone comparison](#e7-opt2-efficiency-and-model-choice)

## E2 opt2 results

**`micro10` led E2 opt2 and provides a matched E8 control.** It reached **60.097%** overall and **56.549%** on unseen devices in ten epochs. It improved on the previous E2 best in all three seeds. The strongest evidence for improvement over opt1 is lower log loss. The accuracy gain remains uncertain across recording locations.

### Did learning the extra windows help?

The [zero-update prediction file](result/E2/opt2/diagnostics/zero_update/predictions.csv) matched [E0](result/E0/predictions.csv) byte for byte across all 29,680 clips. E2 stacks the 2,048-, 4,096- and 8,192-sample log-mel inputs. With the first two stem slices at zero, only the original 8,192-sample input contributes. Each fit learned just those 126 new weights. The original slice, CNN, GRU-64, mixer, classifier and BatchNorm statistics stayed fixed. [Initialization checks](result/E2/opt2/micro10/init_checks.json) · [Settings](result/E2/opt2/micro10/run_info.json)

| E2 condition | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero update (= E0) | Single evaluation | 60.360 | 62.038 | 57.010 | 1.1146 |
| Opt1 `micro-lr` | 60.061 / 60.014 / 60.037 | 60.037 ± 0.024 | 61.827 | 56.465 | 1.1220 |
| `tiny-lr` | 60.095 / 60.098 / 60.071 | 60.088 ± 0.015 | **61.897** | 56.475 | **1.1183** |
| `micro10` | 60.098 / 60.078 / 60.115 | **60.097 ± 0.019** | 61.874 | **56.549** | 1.1193 |
| `micro-no-mixstyle` | 59.993 / 60.000 / 60.047 | 60.013 ± 0.029 | 61.758 | 56.529 | 1.1258 |

*Table 60. Development-test means and sample SD across seeds. Bold marks the best trained value in each column. Zero update is one FP16 evaluation.* [Opt2 scores](result/E2/opt2/recipe_comparison.csv) · [Per-run deltas](result/E2/opt2/diagnostics/comparison.csv) · [Opt1 control](result/E2/opt1/micro-lr/summary.json)

**All nine fits scored below zero update** on overall and unseen accuracy and had higher log loss. Even `micro10` lost **0.263 pp overall** and **0.461 pp unseen**. The overall interval includes zero, while the unseen interval lies below zero. The two extra windows have yet to show a net benefit over the pretrained single-window model under these recipes.

- **Scenes.** Compared with E0, `micro10` gained 4.75 pp on public square and lost 5.53 pp on shopping mall. It predicted public square about 448 more times per seed, including 141 more correct predictions and 140 additional pedestrian-street clips labeled public square. It predicted shopping mall about 432 fewer times. The changes reflect a shift in which labels the model favors.
- **Devices.** The S4, S5 and S6 changes were −0.54, −0.94 and +0.09 pp. Across all devices, `micro10` changed 1,296 labels per seed on average, correcting 393 errors and losing about 471 previously correct predictions. [Example predictions](result/E2/opt2/micro10/seed_17/predictions.csv)

### Which recipe changes helped?

Each opt2 recipe changed one setting from opt1 `micro-lr` (20 epochs, 3e-5 → 3e-6, Freq-MixStyle probability 0.4). All used one warm-up epoch, cosine decay, AdamW, batch size 128, weight decay 1e-4 and frequency mask setting 48. [Recipe definitions](plan.md#opt2-recipes)

| Paired comparison | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `micro10` − opt1 `micro-lr` | +0.059 [−0.014, +0.135] | +0.084 [−0.046, +0.228] | −0.0026 [−0.0044, −0.0009] |
| `tiny-lr` − opt1 `micro-lr` | +0.050 [−0.038, +0.143] | +0.010 [−0.149, +0.178] | −0.0036 [−0.0058, −0.0016] |
| `micro-no-mixstyle` − opt1 `micro-lr` | −0.024 [−0.200, +0.160] | +0.064 [−0.177, +0.332] | +0.0039 [+0.0002, +0.0074] |
| `micro10` − `tiny-lr` | +0.009 [−0.048, +0.067] | +0.074 [−0.037, +0.187] | +0.0010 [+0.0001, +0.0019] |
| `micro10` − opt1 `short10` | +0.085 [−0.016, +0.193] | +0.114 [−0.055, +0.301] | −0.0054 [−0.0082, −0.0027] |
| `micro10` − partFT `lower-lr` | +0.146 [+0.007, +0.288] | +0.205 [−0.063, +0.502] | −0.0078 [−0.0125, −0.0035] |
| `micro10` − full E2 `lower-lr` | +0.385 [−0.092, +0.875] | +0.323 [−0.387, +1.069] | −0.0034 [−0.0197, +0.0126] |
| `micro10` − zero update | −0.263 [−0.621, +0.109] | −0.461 [−0.890, −0.016] | +0.0048 [−0.0033, +0.0127] |
| `micro10` − E7 `small-mixer` | +0.077 [−0.167, +0.339] | +0.057 [−0.373, +0.487] | −0.0057 [−0.0122, +0.0008] |
| `micro10` − E7 direct mean | +0.023 [−0.249, +0.307] | −0.108 [−0.530, +0.333] | −0.0059 [−0.0140, +0.0018] |

*Table 61. Left minus right, using unrounded predictions and 10,000 paired resamples of recording locations within scenes. Negative log-loss changes favor the left model. Intervals condition on the fitted seeds and do not account for repeated selection on development-test. Opt1 E2 ran on L40S and opt2 on H200. Small differences can also reflect numerical variation across GPUs.* [PartFT control](result/E2/partFT/lower-lr/summary.json) · [Full control](result/E2/lower-lr/summary.json) · [E7 readouts](#does-the-hierarchy-beat-the-direct-mean)

- **Shorter schedule.** With the same learning-rate endpoints, `micro10` gained +0.037, +0.064 and +0.077 pp over `micro-lr`. About 262 labels changed per seed, with 98 corrections and 81 losses. Against the previous ten-epoch `short10` at a 1e-4 peak, the lower peak gained 0.085 pp. [Micro10 summary](result/E2/opt2/micro10/summary.json) · [Short10 summary](result/E2/opt1/short10/summary.json)
- **Smaller learning rate.** `tiny-lr` reduced the schedule to 1e-5 → 1e-6 over 20 epochs. It had the lowest trained log loss. The 0.009 pp macro difference from `micro10` amounts to about three net correct clips per seed. The shorter run is preferable for accuracy per training minute. [Tiny-lr summary](result/E2/opt2/tiny-lr/summary.json)
- **Removing Freq-MixStyle.** Unseen accuracy rose by 0.064 pp relative to `micro-lr`, but overall accuracy fell in two seeds and mean log loss rose by 0.0039. Keep probability 0.4 for the next comparison. [No-MixStyle summary](result/E2/opt2/micro-no-mixstyle/summary.json)

### E2 opt2 training and inference cost

| Recipe | New weights, L2 norm | Training (s/seed) | Bulk scoring (s/seed) | H200 latency (ms/clip) |
| --- | ---: | ---: | ---: | ---: |
| `tiny-lr` | 0.02008 | 74.53 | 44.96 | 1.837 |
| `micro10` | 0.02577 | 35.74 | 45.77 | 1.843 |
| `micro-no-mixstyle` | 0.04592 | 71.46 | 47.91 | 1.842 |

*Table 62. Means over three seeds. Training sums epoch durations. Latency averages batch-one waveform-to-logits medians over 200 clips after 30 warm-ups per seed.* [Training history](result/E2/opt2/micro10/seed_17/training_history.csv) · [Latency](result/E2/opt2/micro10/seed_17/timing.json)

The two strongest recipes kept the new weights closer to zero than opt1 `micro-lr` (mean norm 0.03802). The smallest norm produced the lowest trained loss. The zero-update control still had the lowest loss overall. These results favor modest updates and give little reason to extend the schedule.

With cached features, one H200, four CPU cores and three loader workers, the nine sequential fits took **9.25 minutes** through export. Scoring the nine trained models took **6.93 minutes**, and the initial zero-update pass took **48.68 seconds**. The complete batch took **17.42 minutes**. Sampled whole-GPU memory peaked at **2.53 GiB**. [Batch timing](result/E2/opt2/training_timing.json)

All nine exports used **58,297 parameters, 116,594 FP16 bytes and 11,966,748 model MACs per clip**, within the 128,000-byte and 30-million-MAC limits. Relative to E0, the extra windows added **252 bytes and 1,064,448 model MACs**. The MAC count excludes handcrafted features. End-to-end latency includes them. Separate H200 runs measured 1.843 ms for `micro10`, 1.705 ms for E0 and 1.782 ms for E7 `small-mixer`. [E2 profile](result/E2/opt2/micro10/seed_17/complexity.json) · [E0 timing](result/E0/timing.json) · [E7 timing](result/E7/opt1/small-mixer/seed_17/timing.json)

**Matched comparison.** E2 `micro10` led E7’s frozen direct mean by only 0.023 pp overall and trailed by 0.108 pp on unseen devices. These models differ in both input and readout. With the same three windows and training schedule, [E2 led E8](#e8-versus-e2-with-matched-recipes) by 0.234 pp overall and 0.374 pp on unseen devices for `micro10`.

## E4 opt2 results

**`micro-both` led the standard E4 opt2 exports.** It reached **60.052%** overall and **56.522%** on unseen devices. Both scores improved in every seed over opt1 `gate-only`. Most of the improvement came from reducing the stem learning rate. With that trained stem held fixed, the nine residual gates added just **0.017 pp** overall and increased log loss.

### Which learning rate mattered?

All four recipes used the [redesigned E4](plan.md#e4-redesign-with-zero-initialized-residual-gates) with three input windows, the original 3/5/5-tap paths and GRU-64. Each fit updated only the 126 short- and medium-window stem weights and nine signed gates. The copied coarse convolutions, inherited weights and BatchNorm statistics stayed fixed. Training used 20 epochs, AdamW, batch size 128, one warm-up epoch and cosine decay to 10% of each peak rate. [Opt2 settings](result/E4/opt2/micro-both/run_info.json) · [Opt1 control](result/E4/opt1/gate-only/run_info.json)

| E4 recipe | Peak LR, stem / gates | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| opt1 `gate-only` | 1e-4 / 1e-4 | 59.923 / 59.872 / 59.866 | 59.887 ± 0.031 | 61.695 | 56.276 | 1.1327 |
| `micro-stem` | 3e-5 / 1e-4 | 60.017 / 59.970 / 60.038 | 60.008 ± 0.035 | 61.776 | 56.478 | 1.1281 |
| `micro-gates` | 1e-4 / 3e-5 | 59.916 / 59.876 / 59.913 | 59.902 ± 0.022 | 61.688 | 56.333 | 1.1320 |
| `micro-both` | 3e-5 / 3e-5 | 60.051 / 60.048 / 60.058 | **60.052 ± 0.005** | **61.820** | **56.522** | **1.1278** |

*Table 63. Development-test means and sample SD across three seeds for standard inference with all trained gates.* [Opt2 scores](result/E4/opt2/recipe_comparison.csv) · [Opt1 scores](result/E4/opt1/recipe_comparison.csv)

| Paired comparison | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `micro-both` − opt1 `gate-only` | +0.165 [+0.049, +0.288] | +0.246 [+0.043, +0.469] | −0.0049 [−0.0073, −0.0025] |
| `micro-stem` − opt1 `gate-only` | +0.121 [+0.014, +0.230] | +0.202 [+0.019, +0.401] | −0.0046 [−0.0070, −0.0023] |
| `micro-gates` − opt1 `gate-only` | +0.015 [−0.049, +0.081] | +0.057 [−0.041, +0.162] | −0.0007 [−0.0017, +0.0003] |
| `micro-both` − `micro-gates` | +0.150 [+0.045, +0.256] | +0.189 [+0.009, +0.379] | −0.0042 [−0.0065, −0.0020] |
| `micro-both` − `micro-stem` | +0.044 [−0.025, +0.118] | +0.044 [−0.078, +0.178] | −0.0003 [−0.0015, +0.0009] |
| `micro-both` − full redesign `lower-lr` | +0.356 [−0.117, +0.842] | +0.360 [−0.327, +1.084] | +0.0026 [−0.0140, +0.0194] |
| `micro-both` − E2 `micro-lr` | +0.015 [−0.110, +0.140] | +0.057 [−0.130, +0.240] | +0.0058 [+0.0022, +0.0098] |
| `micro-both` − E2 `micro10` | −0.045 [−0.181, +0.095] | −0.027 [−0.261, +0.194] | +0.0084 [+0.0037, +0.0137] |
| `micro-both` − zero update (= E0) | −0.308 [−0.727, +0.122] | −0.488 [−0.995, +0.028] | +0.0132 [+0.0027, +0.0234] |

*Table 64. Left minus right from unrounded scores. Intervals use 10,000 paired recording-location resamples within scenes, conditional on these seeds. They omit the effect of repeated recipe selection on development-test. E4 opt2 and E2 `micro10` ran on H200. The older controls ran on L40S, so cross-batch comparisons can also reflect numerical differences.* [Full redesign](result/E4/redesign/final/lower-lr/summary.json) · [E2 matched schedule](result/E2/opt1/micro-lr/summary.json) · [E2 best](result/E2/opt2/micro10/summary.json)

- **Previous best.** `micro-both` gained 0.128, 0.175 and 0.192 pp over `gate-only` in seeds 17, 29 and 43. It changed 463 labels per seed on average, correcting about 172 errors and losing 123 previously correct predictions. S4, S5 and S6 gained 0.29, 0.17 and 0.27 pp. Bus and park improved most (+1.08 and +0.88 pp), while metro and street traffic declined (−0.61 and −0.53 pp).
- **Stem learning rate.** Reducing the stem peak from 1e-4 to 3e-5 gained **0.121 pp** with the higher gate rate and **0.150 pp** with the lower one. The latter comparison, `micro-both` versus `micro-gates`, held the GPU and training batch constant. Both accuracy intervals exclude zero.
- **Gate learning rate.** Reducing the gate peak gained **0.015 pp** with the higher stem rate and **0.044 pp** with the lower one. Both intervals include zero. Averaging equally across the two settings of the other rate, the stem reduction gained **0.136 pp** [0.037, 0.236] and the gate reduction gained **0.029 pp** [−0.026, +0.088].

### What did the residual paths contribute?

**Before training**, both new stem slices and all nine gates were zero. The [zero-update prediction file](result/E4/opt2/diagnostics/zero_update/predictions.csv) matched [E0](result/E0/predictions.csv) byte for byte across 29,680 clips. All nine standard fits fell below E0’s 60.360% overall and 57.010% unseen accuracy. Compared with E0, `micro-both` gained 5.61 pp on public square but lost 6.51 pp on shopping mall, repeating the trend in E2.

**After training**, each gate check reused the same checkpoint and learned stem. `gates_off` sets all nine residual gates to zero. `half_only` keeps the three learned half-resolution gates and zeros the quarter-resolution and max-pool gates. The original full-resolution paths stay active throughout. These checks isolate the contribution of the residual paths at inference. The stem still reflects joint training with those paths.

| Recipe | Gates | Macro (%) | Unseen (%) | Log loss ↓ | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ loss [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `micro-both` | All off | 60.036 | 56.418 | 1.1195 | — | — | — |
| `micro-both` | Half only | 60.071 | 56.582 | 1.1237 | +0.036 [−0.120, +0.190] | +0.165 [−0.071, +0.388] | +0.0043 [−0.0002, +0.0088] |
| `micro-both` | All trained | 60.052 | 56.522 | 1.1278 | +0.017 [−0.164, +0.201] | +0.104 [−0.117, +0.324] | +0.0083 [+0.0012, +0.0161] |
| `micro-stem` | All off | 60.001 | 56.323 | 1.1199 | — | — | — |
| `micro-stem` | Half only | 59.877 | 56.481 | 1.1294 | −0.124 [−0.412, +0.157] | +0.158 [−0.274, +0.570] | +0.0095 [+0.0003, +0.0188] |
| `micro-stem` | All trained | 60.008 | 56.478 | 1.1281 | +0.007 [−0.176, +0.193] | +0.155 [−0.081, +0.375] | +0.0082 [+0.0002, +0.0171] |
| `micro-gates` | All off | 60.005 | 56.424 | 1.1251 | — | — | — |
| `micro-gates` | Half only | 59.960 | 56.492 | 1.1297 | −0.044 [−0.165, +0.071] | +0.067 [−0.112, +0.238] | +0.0046 [+0.0009, +0.0084] |
| `micro-gates` | All trained | 59.902 | 56.333 | 1.1320 | −0.103 [−0.266, +0.059] | −0.091 [−0.304, +0.110] | +0.0069 [+0.0009, +0.0134] |

*Table 65. Deltas compare each row with all gates off for the same recipe and seed. Larger accuracy and smaller log loss are better. All rows retain the complete E4 computation graph.* [All 28 evaluations](result/E4/opt2/diagnostics/comparison.csv) · [All off](result/E4/opt2/diagnostics/micro-both/seed_17/gates_off/metrics.json) · [Half only](result/E4/opt2/diagnostics/micro-both/seed_17/half_only/metrics.json)

- **All gates.** For `micro-both`, enabling all gates changed 653 predictions per seed on average. About 218 errors were corrected and 213 new errors appeared, a net gain of five clips. Accuracy rose on street traffic (+1.43 pp) but fell on pedestrian streets (−1.49 pp). The macro intervals for all three recipes include zero. Turning the gates off reduced log loss in **all nine fits**.
- **Half-resolution paths.** The highest E4 diagnostic mean was **60.071%** overall and **56.582%** unseen for `micro-both` with only the half-resolution gates. It beat the normal export in two of three seeds. The three-seed mean gain was **0.019 pp** [−0.122, +0.156]. Against all gates off, the half-resolution paths improved macro accuracy in all three `micro-both` seeds but reduced it in all six fits of the other two recipes. The results give little evidence of a consistent benefit across recipes.

### E4 opt2 training and inference cost

| Recipe | New stem L2 norm | Gate L2 norm | Training (s/seed) | H200 latency (ms/clip) |
| --- | ---: | ---: | ---: | ---: |
| `micro-stem` | 0.03600 | 0.03962 | 114.60 | 2.773 |
| `micro-gates` | 0.06503 | 0.01997 | 114.44 | 2.728 |
| `micro-both` | 0.03618 | 0.02146 | 114.69 | 2.718 |

*Table 66. Means over three seeds. Norms measure how far the 126 weights and nine gates moved from zero in the FP16 exports. Training sums epoch durations. Latency averages three batch-one waveform-to-logits medians over 200 clips each after 30 warm-ups.* [Training history](result/E4/opt2/micro-both/seed_17/training_history.csv) · [H200 timing](result/E4/opt2/micro-both/seed_17/timing.json)

The nine fits used cached features on one H200 with four CPU cores and three loader workers. Training through export took **17.40 minutes**, normal scoring took **7.93 minutes**, and the initial and post-training checks took **0.94 and 3.17 minutes**. Total wall time was **29.91 minutes**. Sampled whole-GPU memory peaked at **3.43 GiB**. Each post-training scoring pass evaluated six variants together. [Batch timing](result/E4/opt2/training_timing.json)

All nine standard exports used **62,962 parameters, 125,924 FP16 bytes and 13,967,964 model MACs per clip**. This leaves **2,076 bytes** and **16,032,036 MACs** below the task limits. Compared with E2, E4 adds 4,665 parameters, 9,330 FP16 bytes (+8.0%) and 2,001,216 model MACs (+16.7%). On the same H200 host in separate batches, `micro-both` took **2.718 ms** versus **1.843 ms** for E2 `micro10` (+47.5%). The MAC count excludes handcrafted features, while latency includes them. [E4 profile](result/E4/opt2/micro-both/seed_17/complexity.json) · [E2 profile](result/E2/opt2/micro10/seed_17/complexity.json) · [E2 timing](result/E2/opt2/micro10/seed_17/timing.json)

**Opt2 model choice.** Keep `micro-both` as the E4 reference and prefer **E2 `micro10`** for deployment among these two trained models. Against the 20-epoch E2 `micro-lr` with the same stem schedule, E4 gained only 0.015 pp. Against the ten-epoch E2 `micro10`, E4 trailed by 0.045 pp. Both accuracy intervals span zero, and E2 had lower log loss and inference cost. If testing a smaller E4, remove the quarter-resolution and max-pool branches, retrain the half-resolution version and profile it directly. Zeroing gates alone saves no computation in this implementation.

## E7 opt2 results

**`small-micro` led E7 opt2 by mean accuracy.** It reached **60.092%** overall and **56.599%** on unseen devices. It improved on opt1 `small-mixer` in every seed, but its advantage over the frozen direct mean was just **0.018 pp** overall. The standalone mean scored higher on unseen devices and had 22.1% lower batch-one latency.

### How did the learning rate and mixer interact?

Each recipe used the same single 8,192-sample window, frozen NTU CNN and classifier, and 1,040 trainable hierarchy parameters. The outer mixer assigns a fixed fraction of the readout to the hierarchy and the rest to the direct frequency mean. Its small and tiny targets were 1% and 0.25%, respectively. FP16 rounding gave coefficients of 0.009765625 and 0.00244140625. All four recipes used AdamW, batch size 128, one warm-up epoch and cosine decay to 10% of the peak over 20 epochs. [Recipe settings](plan.md#opt2-recipes) · [Training configuration](result/E7/opt2/small-micro/run_info.json)

| E7 model | Peak LR | Hierarchy weight | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| opt1 `small-mixer` | 1e-4 | 0.00977 | 60.020 / 60.023 / 60.016 | 60.020 ± 0.003 | 61.787 | 56.492 | 1.12499 |
| `small-micro` | 3e-5 | 0.00977 | 60.091 / 60.094 / 60.091 | **60.092 ± 0.002** | 61.841 | 56.599 | 1.12431 |
| `tiny-mixer` | 1e-4 | 0.00244 | 60.098 / 60.084 / 60.081 | 60.087 ± 0.009 | 61.841 | 56.586 | **1.12428** |
| `tiny-micro` | 3e-5 | 0.00244 | 60.047 / 60.050 / 60.050 | 60.049 ± 0.002 | 61.772 | **56.609** | 1.12480 |
| Standalone direct mean | — | — | One evaluation | 60.074 | 61.785 | 56.657 | 1.12528 |

*Table 67. Development-test means and sample SD across seeds. Bold marks the best trained result per metric. The standalone mean is one frozen model. The displayed mixer weights are rounded.* [Opt1 scores](result/E7/opt1/recipe_comparison.csv) · [Opt2 scores](result/E7/opt2/recipe_comparison.csv) · [Standalone metrics](result/E7/opt2/diagnostics/direct_mean/metrics.json)

| Paired comparison | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `small-micro` − opt1 `small-mixer` | +0.072 [−0.071, +0.217] | +0.108 [−0.124, +0.340] | −0.00069 [−0.00382, +0.00247] |
| `tiny-mixer` − opt1 `small-mixer` | +0.068 [−0.076, +0.215] | +0.094 [−0.138, +0.328] | −0.00071 [−0.00383, +0.00245] |
| `tiny-micro` − opt1 `small-mixer` | +0.030 [−0.164, +0.224] | +0.118 [−0.214, +0.441] | −0.00019 [−0.00531, +0.00500] |
| `small-micro` − `tiny-mixer` | +0.004 [−0.014, +0.023] | +0.013 [−0.014, +0.043] | +0.00002 [−0.00008, +0.00012] |
| `small-micro` − `tiny-micro` | +0.043 [−0.061, +0.149] | −0.010 [−0.209, +0.184] | −0.00049 [−0.00256, +0.00154] |
| `tiny-mixer` − `tiny-micro` | +0.038 [−0.062, +0.141] | −0.024 [−0.217, +0.165] | −0.00051 [−0.00258, +0.00151] |
| `small-micro` − E2 `micro10` | −0.005 [−0.250, +0.221] | +0.051 [−0.333, +0.404] | +0.00496 [−0.00143, +0.01158] |
| `small-micro` − E4 `micro-both` | +0.040 [−0.255, +0.326] | +0.077 [−0.357, +0.512] | −0.00348 [−0.01155, +0.00453] |
| `small-micro` − E0 | −0.268 [−0.536, +0.009] | −0.411 [−0.780, −0.048] | +0.00974 [+0.00487, +0.01475] |
| Standalone direct mean − E0 | −0.286 [−0.498, −0.063] | −0.354 [−0.660, −0.064] | +0.01071 [+0.00686, +0.01475] |

*Table 68. Left minus right using unrounded scores. Intervals resample 146 recording locations within scenes 10,000 times, conditional on the fitted seeds. They omit the effect of repeated recipe selection on development-test. All models here ran on the same H200 host in separate batches.* [Opt1 control](result/E7/opt1/small-mixer/summary.json) · [E2](result/E2/opt2/micro10/summary.json) · [E4](result/E4/opt2/micro-both/summary.json) · [E0](result/E0/metrics.json)

- **Previous best.** All nine opt2 fits improved overall and unseen accuracy over `small-mixer` at the same seed. For `small-micro`, overall gains were +0.071, +0.071 and +0.074 pp. Its unseen improvement came mainly from S6 (+0.34 pp), with S4 at −0.03 and S5 at +0.01 pp. The accuracy intervals against opt1 still include zero.
- **Changing one setting worked best.** At the small mixer weight, lowering the peak learning rate gained 0.072 pp. At the higher learning rate, reducing the mixer weight gained 0.068 pp. Those two recipes disagreed on only 23, 25 and 24 labels across the three seeds. `tiny-mixer` had the lowest log loss by just 0.00002.
- **Changing both settings did less for overall accuracy.** With the tiny mixer weight, lowering the rate reduced macro accuracy by 0.038 pp relative to `tiny-mixer`. This combination gave the best trained unseen mean, 56.609%. The observed differences are small relative to variation across locations.

### Did the trained frequency hierarchy help?

The **zero-update controls** keep the initialized hierarchy in the model with the same fixed mixer as the corresponding fit. Both scored **60.077%** overall. The small and tiny settings changed only five labels and one label respectively versus the standalone mean. The **standalone direct mean** removes the hierarchy and mixer entirely. It retains the frozen CNN and classifier. Every opt2 bypass matched the standalone model on all 29,680 predicted labels and true-class probabilities. [Small initialization](result/E7/opt2/diagnostics/zero_update/fixed_small/metrics.json) · [Tiny initialization](result/E7/opt2/diagnostics/zero_update/fixed_tiny/metrics.json) · [Standalone predictions](result/E7/opt2/diagnostics/direct_mean/predictions.csv)

| Trained recipe | Control | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] | Labels changed |
| --- | --- | ---: | ---: | ---: | ---: |
| `small-micro` | Same mixer, zero updates | +0.014 [−0.126, +0.156] | −0.047 [−0.309, +0.212] | −0.00098 [−0.00398, +0.00194] | 534 |
| `small-micro` | Standalone mean | +0.018 [−0.123, +0.160] | −0.057 [−0.316, +0.200] | −0.00097 [−0.00396, +0.00196] | 539 |
| `tiny-mixer` | Same mixer, zero updates | +0.010 [−0.126, +0.148] | −0.071 [−0.324, +0.178] | −0.00099 [−0.00397, +0.00193] | 533 |
| `tiny-mixer` | Standalone mean | +0.013 [−0.123, +0.152] | −0.071 [−0.324, +0.178] | −0.00099 [−0.00397, +0.00193] | 534 |
| `tiny-micro` | Same mixer, zero updates | −0.028 [−0.095, +0.040] | −0.047 [−0.167, +0.070] | −0.00048 [−0.00139, +0.00043] | 168 |
| `tiny-micro` | Standalone mean | −0.025 [−0.091, +0.043] | −0.047 [−0.167, +0.070] | −0.00048 [−0.00140, +0.00042] | 169 |

*Table 69. Trained model minus control. Label counts are means per seed rounded to the nearest clip. The first row for each recipe measures the effect of fitting the hierarchy. The second includes the effect of adding that branch and its mixer.* [All control comparisons](result/E7/opt2/diagnostics/comparison.csv)

**`small-micro` gained on seen devices and lost on unseen devices.** Against the standalone mean, it changed 539 labels per seed on average, correcting about 188 errors and introducing 183. Across seeds 17, 29 and 43, the net gains were 11, 10 and 12 correct clips on seen devices, with losses of 6, 4 and 7 on unseen devices. Public square gained 2.10 pp and metro gained 0.98 pp, while shopping mall lost 1.80 pp and park lost 1.25 pp. All nine trained fits scored below both their own initialization and the standalone mean on unseen devices. The intervals in Table 69 include zero.

The hierarchy’s internal full-resolution weight averaged 97.10% for `small-micro`, 97.53% for `tiny-mixer` and 97.05% for `tiny-micro`, close to the 97% initialization. The outer mixer then gives the entire hierarchy less than 1% weight. The model still computes every path. These controls measure the complete branch’s contribution and cannot separate the individual pooling paths. [Initialization](result/E7/opt2/small-micro/init_checks.json) · [Exported gates](result/E7/opt2/small-micro/seed_17/metrics.json)

### E7 opt2 efficiency and model choice

| Model | Macro (%) | Unseen (%) | Parameters | FP16 bytes | Model MACs/clip | Train s/seed | H200 ms/clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 60.360 | 57.010 | 58,171 | 116,342 | 10,902,300 | — | 1.705 |
| E2 `micro10` | 60.097 | 56.549 | 58,297 | 116,594 | 11,966,748 | 35.74 | 1.843 |
| E4 `micro-both` | 60.052 | 56.522 | 62,962 | 125,924 | 13,967,964 | 114.69 | 2.718 |
| E7 `small-micro` | 60.092 | 56.599 | 43,467 | 86,934 | 10,478,156 | 33.55 | 1.755 |
| E7 `tiny-mixer` | 60.087 | 56.586 | 43,467 | 86,934 | 10,478,156 | 33.46 | 1.794 |
| E7 `tiny-micro` | 60.049 | 56.609 | 43,467 | 86,934 | 10,478,156 | 33.45 | 1.801 |
| E7 Standalone direct mean | 60.074 | 56.657 | 42,426 | 84,852 | 10,461,468 | — | 1.367 |

*Table 70. Training times sum epoch durations per seed. E2 ran for ten epochs and E4 and E7 for twenty. Each batch-one latency is a waveform-to-logits median over 200 clips after 30 warm-ups, averaged over seeds for trained models. The standalone export was timed separately. The MAC count excludes handcrafted features.* [E7 profile](result/E7/opt2/small-micro/seed_17/complexity.json) · [E7 timing](result/E7/opt2/small-micro/seed_17/timing.json) · [Standalone profile](result/E7/opt2/diagnostics/direct_mean/complexity.json) · [Standalone timing](result/E7/opt2/diagnostics/direct_mean/timing.json)

The nine sequential fits used cached features on one H200 with four CPU cores and three loader workers. Training through export took **5.20 minutes** and scoring both readouts took **6.75 minutes**. The three initial controls shared a scoring pass. Total wall time including controls and diagnostics was **13.23 minutes**. Sampled whole-GPU memory peaked at **1.36 GiB**. Both E7 architectures meet the 128,000-byte and 30-million-MAC limits. [Batch timing](result/E7/opt2/training_timing.json)

- **Best trained E7.** Keep `small-micro` as the E7 reference. It trailed E2 `micro10` by just **0.005 pp** overall and led by **0.051 pp** on unseen devices while using **25.4% less FP16 storage** and **12.4% fewer model MACs**. The accuracy difference is unresolved. E2 had lower log loss. The two models differ in both input and readout.
- **Compact choice.** The [standalone FP16 export](result/E7/opt2/diagnostics/direct_mean/model_fp16.pt) removes 1,041 parameters and 16,688 model MACs from E7. It measured **1.367 ms** versus **1.755 ms** for `small-micro`. This latency difference exceeds the 0.16% MAC reduction, so use the measured timings for this platform. Compared with E0, the direct mean saved 27.1% in storage and 19.8% in measured latency while giving up 0.286 pp overall and 0.354 pp unseen.
- **Three-window comparison.** [E8 opt2](#e8-opt2-results) reproduced the standalone mean exactly before training. Learning the two new stem slices reduced overall and unseen accuracy in all nine fits.

## E8 opt2 results

**Opt1 `micro-lr` remains the highest-scoring trained E8 at 59.877%.** Opt2 `tiny-lr` came within **0.009 pp** and gave the best trained unseen-device accuracy (**56.269%**) and log loss (**1.12898**). The strongest result for the mean-only readout remains the frozen single-window control at **60.074%** overall and **56.657%** unseen.

### What improved over opt1?

Each fit kept the CNN, original 8,192-sample stem slice, BatchNorm statistics and classifier frozen. Only the 126 initially zero weights for the 2,048- and 4,096-sample windows were trainable. E8 averages over frequency and omits E2’s GRU-64 and mixer. The recipes used AdamW, batch size 128, weight decay 1e-4, one warm-up epoch, cosine decay and frequency masking. [E8 settings](result/E8/opt2/tiny-lr/run_info.json) · [Opt2 recipes](plan.md#opt2-recipes)

| E8 condition | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ | New weights, L2 norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero update (= E7 direct mean) | One evaluation | 60.074 | 61.785 | 56.657 | 1.12528 | 0 |
| opt1 `micro-lr` | 59.927 / 59.866 / 59.839 | **59.877 ± 0.045** | 61.734 | 56.168 | 1.13278 | 0.03559 |
| `tiny-lr` | 59.920 / 59.862 / 59.822 | 59.868 ± 0.049 | 61.670 | **56.269** | **1.12898** | 0.01872 |
| `micro10` | 59.856 / 59.829 / 59.903 | 59.862 ± 0.038 | 61.709 | 56.175 | 1.13053 | 0.02360 |
| `micro-no-mixstyle` | 59.784 / 59.784 / 59.781 | 59.783 ± 0.002 | 61.607 | 56.141 | 1.13648 | 0.04441 |

*Table 71. Development-test means and sample SD across seeds. Bold marks the best trained macro accuracy, unseen accuracy and log loss. The final column averages the FP16 stem slices’ distance from zero across seeds.* [Opt1 control](result/E8/opt1/micro-lr/summary.json) · [Opt2 scores](result/E8/opt2/recipe_comparison.csv) · [Predictions against initialization](result/E8/opt2/diagnostics/comparison.csv)

| Paired comparison | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `tiny-lr` − opt1 `micro-lr` | −0.009 [−0.093, +0.072] | +0.101 [−0.068, +0.272] | −0.00381 [−0.00599, −0.00166] |
| `micro10` − opt1 `micro-lr` | −0.015 [−0.095, +0.066] | +0.007 [−0.157, +0.173] | −0.00225 [−0.00378, −0.00068] |
| `micro-no-mixstyle` − opt1 `micro-lr` | −0.094 [−0.265, +0.088] | −0.027 [−0.281, +0.229] | +0.00370 [+0.00002, +0.00727] |
| `tiny-lr` − `micro10` | +0.006 [−0.058, +0.069] | +0.094 [−0.003, +0.187] | −0.00155 [−0.00253, −0.00060] |
| `tiny-lr` − zero update | −0.206 [−0.482, +0.076] | −0.387 [−0.781, +0.014] | +0.00370 [−0.00413, +0.01123] |
| `micro10` − zero update | −0.212 [−0.494, +0.079] | −0.481 [−0.889, −0.062] | +0.00525 [−0.00296, +0.01328] |
| `micro-no-mixstyle` − zero update | −0.291 [−0.690, +0.126] | −0.515 [−1.081, +0.053] | +0.01121 [+0.00027, +0.02183] |
| `tiny-lr` − E7 `small-micro` | −0.224 [−0.440, +0.005] | −0.330 [−0.642, +0.005] | +0.00467 [−0.00170, +0.01095] |

*Table 72. Left minus right using unrounded scores. Negative log-loss differences favor the first model. The 95% intervals use 10,000 paired recording-location resamples within scenes. They condition on the fitted seeds and omit repeated selection on development-test. Opt1 used an L40S and opt2 used an H200. Small differences can also reflect numerical variation across GPUs.*

- **Smaller learning rate.** Reducing the peak from 3e-5 to 1e-5 for 20 epochs cost `tiny-lr` just 2, 1 and 5 net correct clips versus opt1 across seeds 17, 29 and 43. On unseen devices it gained 4, 15 and 11 correct clips. The accuracy intervals span zero. Log loss fell in every seed and its paired interval lies below zero.
- **Shorter schedule.** `micro10` kept the opt1 learning-rate endpoints and halved the epochs. It finished 0.015 pp below opt1 and 0.006 pp below `tiny-lr` overall. It took 35.84 seconds per seed versus 71.69 seconds for `tiny-lr` on the same H200.
- **Removing Freq-MixStyle.** `micro-no-mixstyle` had the largest change in stem weights. It lost accuracy and increased log loss against opt1 in all three seeds. Retain probability 0.4 for the E8 reference.

### Did the two extra windows help E8?

The [zero-update prediction file](result/E8/opt2/diagnostics/zero_update/predictions.csv) matched [E7’s standalone direct mean](result/E7/opt2/diagnostics/direct_mean/predictions.csv) byte for byte on all 29,680 clips. At initialization, E8 computes all three inputs but only the long-window slice contributes. This makes the single-window mean a direct control for learning the new stem slices.

**All nine fits fell below that control in overall and unseen accuracy and had higher log loss.** Even `tiny-lr` lost **0.206 pp overall** and **0.387 pp unseen**. Per seed it changed 1,179 predicted labels on average, correcting about 359 errors and losing 420 previously correct predictions. Public square improved 4.12 pp, while shopping mall and metro station lost 4.47 and 1.73 pp. S4, S5 and S6 changed by −0.80, −0.53 and +0.16 pp. The overall intervals include zero, so the observed pattern gives little support for adding these windows under the tested recipes. [Example predictions](result/E8/opt2/tiny-lr/seed_17/predictions.csv)

### E8 versus E2 with matched recipes

E2 and E8 used the same inputs, checkpoint, training split, seeds, augmentation and learning-rate schedules. Both trained only the two new stem slices. The zero-update comparison holds the stem fixed and measures the combined contribution of NTU’s GRU and mixer. After training, each readout also influenced the gradients that shaped its own stem. The fitted models therefore compare two complete training configurations. [E2 settings](result/E2/opt2/micro10/run_info.json) · [E8 settings](result/E8/opt2/micro10/run_info.json)

| Condition | E2 macro (%) | E8 macro (%) | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero updates | 60.360 | 60.074 | −0.286 [−0.498, −0.063] | −0.354 [−0.660, −0.064] | +0.01071 [+0.00686, +0.01475] |
| opt1 `micro-lr` | 60.037 | 59.877 | −0.160 [−0.329, +0.005] | −0.296 [−0.565, −0.024] | +0.01080 [+0.00713, +0.01465] |
| `tiny-lr` | 60.088 | 59.868 | −0.220 [−0.391, −0.055] | −0.205 [−0.467, +0.041] | +0.01063 [+0.00703, +0.01444] |
| `micro10` | 60.097 | 59.862 | −0.234 [−0.410, −0.065] | −0.374 [−0.634, −0.133] | +0.01119 [+0.00739, +0.01519] |
| `micro-no-mixstyle` | 60.013 | 59.783 | −0.230 [−0.416, −0.044] | −0.387 [−0.676, −0.109] | +0.01063 [+0.00684, +0.01461] |

*Table 73. E8 minus E2 within each condition. The initial predictions reproduce E7’s direct mean and E0 respectively. The opt1 pair ran on the same L40S host. All three opt2 pairs ran on the same H200 host.* [E2 scores](result/E2/opt2/recipe_comparison.csv) · [E2 zero update](result/E2/opt2/diagnostics/zero_update/metrics.json) · [E8 zero update](result/E8/opt2/diagnostics/zero_update/metrics.json)

**E2 led all nine matched opt2 runs on both accuracy measures.** All three macro intervals favor E2, as do the unseen intervals for `micro10` and `micro-no-mixstyle`. With `micro10`, E8 changed 692 predictions per seed, fixing about 192 errors and introducing 262. Its largest scene losses were shopping mall (−0.97 pp) and metro station (−0.68 pp).

The **0.286 pp gap before training** was larger than any fitted opt2 gap. E8 lost slightly less accuracy from its own starting point than E2 did. The difference in those changes was only 0.052–0.066 pp across recipes, and each paired interval includes zero. The main advantage of the GRU and mixer was already present in the released checkpoint.

### E8 opt2 training and inference cost

| Model | Parameters | FP16 bytes | Model MACs/clip | Train s/seed | Front end (ms) | Network (ms) | H200 total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E7 direct mean | 42,426 | 84,852 | 10,461,468 | — | 0.211 | 1.114 | 1.367 |
| E8 `tiny-lr` | 42,552 | 85,104 | 11,525,916 | 71.69 | 0.460 | 1.243 | 1.749 |
| E8 `micro10` | 42,552 | 85,104 | 11,525,916 | 35.84 | 0.465 | 1.250 | 1.760 |
| E8 `micro-no-mixstyle` | 42,552 | 85,104 | 11,525,916 | 71.33 | 0.460 | 1.244 | 1.749 |
| E2 `tiny-lr` | 58,297 | 116,594 | 11,966,748 | 74.53 | 0.437 | 1.354 | 1.837 |
| E2 `micro10` | 58,297 | 116,594 | 11,966,748 | 35.74 | 0.437 | 1.359 | 1.843 |
| E2 `micro-no-mixstyle` | 58,297 | 116,594 | 11,966,748 | 71.46 | 0.437 | 1.360 | 1.842 |

*Table 74. Training sums epoch times. Latency averages batch-one medians measured over 200 clips after 30 warm-ups per export. Waveform-to-logits time includes transfer. The components are timed separately. Model MACs exclude handcrafted feature extraction.* [E8 profile](result/E8/opt2/tiny-lr/seed_17/complexity.json) · [E8 timing](result/E8/opt2/tiny-lr/seed_17/timing.json) · [E2 timing](result/E2/opt2/tiny-lr/seed_17/timing.json) · [Direct mean timing](result/E7/opt2/diagnostics/direct_mean/timing.json)

Removing E2’s GRU and mixer saved **15,745 parameters, 31,490 FP16 bytes (27.0%) and 440,832 MACs (3.7%)**. E8’s measured latency fell by **4.5–5.0%** across matched recipes. All nine exports stayed below both task limits, leaving 42,896 bytes and 18,474,084 MACs of headroom.

The nine fits used cached features, four CPU cores and three loader workers on one H200. Training through export took **9.10 minutes**, bulk scoring took **6.63 minutes** and the initial control took **48.90 seconds**. Total wall time was **16.96 minutes**. Sampled whole-GPU memory peaked at **2.49 GiB**. [Batch timing](result/E8/opt2/training_timing.json)

**Model choice.** Keep E8 as the matched ablation for the GRU and mixer. For a compact system, prefer the [standalone single-window mean](#e7-opt2-efficiency-and-model-choice). It saves another 252 FP16 bytes and 1,064,448 model MACs, scored higher than every trained E8 recipe and measured 1.367 ms versus 1.749 ms for `tiny-lr`. For a trained modification, E7 `small-micro` reached 60.092% at similar latency to E8. E2 `micro10` had the highest trained mean through opt2, 60.097%.

## Opt3 results

**E2 `contrast10` closed most of the gap to E0.** Its 60.303% mean was 0.207 percentage points (pp) above its opt2 best and 0.057 pp below E0. All three E2 seeds improved over the corresponding `micro10` seed. Compared with other E2 recipes, the clearest gains were higher unseen-device accuracy and lower log loss. E4 and E7 also improved their overall means slightly. The paired intervals for all three overall gains over opt2 included zero.

![Estimated accuracy differences for the best E2, E4 and E7 opt3 recipes versus their opt2 references and E0.](figures/opt3-paired-accuracy.png)

**How to read the comparison.** Each recipe started independently from `task1_1.ckpt`. All nine recipes used the same 34,900 training clips, then scored FP16 exports on the 29,680 development-test clips. These are local results. The three opt3 batches ran on one L40S, while the opt2 references ran on H200. The paired 95% intervals use [10,000 recording-location resamples](#evaluation-setup) and the fitted seeds. They omit uncertainty from choosing recipes on this split and changing hardware. [Training settings](plan.md#opt3-recipes)

| Experiment and recipe | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ | Train s/seed | L40S ms/clip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 `tiny10` | 60.148 / 60.132 / 60.152 | 60.144 ± 0.011 | 61.895 | 56.646 | 1.11700 | 29.14 | 1.436 |
| E2 `shared10` | 60.095 / 60.074 / 60.098 | 60.089 ± 0.013 | 61.877 | 56.519 | 1.11942 | 23.36 | 1.442 |
| **E2 `contrast10`** | 60.314 / 60.297 / 60.300 | 60.303 ± 0.009 | 61.922 | 57.071 | 1.11229 | 22.89 | 1.442 |
| **E4 `both10`** | 60.058 / 60.085 / 60.098 | 60.080 ± 0.021 | 61.835 | 56.576 | 1.12421 | 59.98 | 2.205 |
| E4 `half10` | 60.105 / 60.061 / 60.064 | 60.077 ± 0.024 | 61.788 | 56.660 | 1.12144 | 60.21 | 2.218 |
| E4 `half20` | 59.990 / 59.980 / 59.997 | 59.989 ± 0.008 | 61.729 | 56.515 | 1.12604 | 119.69 | 2.205 |
| E7 `mid-mixer` | 60.108 / 60.084 / 60.098 | 60.096 ± 0.012 | 61.846 | 56.603 | 1.12438 | 21.05 | 1.287 |
| **E7 `device-balanced`** | 60.108 / 60.114 / 60.111 | 60.111 ± 0.003 | 61.868 | 56.603 | 1.12422 | 20.38 | 1.291 |
| E7 `full-only` | 60.091 / 60.098 / 60.091 | 60.093 ± 0.004 | 61.839 | 56.606 | 1.12430 | 18.14 | 1.286 |

*Table 75. Bold identifies the highest mean macro accuracy within each experiment. Training time sums the epoch loops. Latency averages the three batch-one medians for waveform to logits, including transfer, with 30 warm-ups and 200 measured clips per export.* [E2 scores](result/E2/opt3/recipe_comparison.csv) · [E4 scores](result/E4/opt3/recipe_comparison.csv) · [E7 scores](result/E7/opt3/recipe_comparison.csv)

| Opt3 recipe minus reference | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| E2 `contrast10` − opt2 `micro10` | +0.207 [−0.018, +0.430] | +0.522 [+0.185, +0.843] | −0.00705 [−0.01167, −0.00238] |
| E2 `contrast10` − E0 | −0.057 [−0.279, +0.186] | +0.061 [−0.280, +0.403] | −0.00228 [−0.00762, +0.00288] |
| E4 `both10` − opt2 `micro-both` | +0.028 [−0.067, +0.122] | +0.054 [−0.119, +0.235] | −0.00358 [−0.00564, −0.00157] |
| E4 `both10` − E0 | −0.280 [−0.667, +0.121] | −0.434 [−0.901, +0.043] | +0.00965 [+0.00038, +0.01867] |
| E7 `device-balanced` − opt2 `small-micro` | +0.019 [−0.022, +0.064] | +0.003 [−0.081, +0.096] | −0.00009 [−0.00066, +0.00050] |
| E7 `device-balanced` − E0 | −0.249 [−0.514, +0.032] | −0.407 [−0.771, −0.046] | +0.00965 [+0.00498, +0.01447] |

*Table 76. Positive accuracy changes and negative log-loss changes favor opt3. Each previous best is the standard recipe with the highest opt2 mean. All changes use unrounded scores.* [E0](result/E0/metrics.json) · [E2 reference](result/E2/opt2/micro10/summary.json) · [E4 reference](result/E4/opt2/micro-both/summary.json) · [E7 reference](result/E7/opt2/small-micro/summary.json)

## E2 opt3 results

**Learning the difference between the short and medium windows worked best.** `contrast10` ties their convolution kernels to `W` and `−W`. Before the stem nonlinearity, their combined contribution is the convolution of `W` with the difference between the 2,048- and 4,096-sample log-mel maps. Shared content cancels in that term. The original 8,192-sample channel remains frozen. `shared10` uses `W` twice, giving a matched sum control. Both train 63 weights over 10 epochs at the same peak rate of 3e-5. `tiny10` trains 126 independent weights at 1e-5. [Training configuration](result/E2/opt3/contrast10/run_info.json) · [Initialization and predictions](result/E2/opt3/diagnostics/comparison.csv)

| E2 comparison | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `contrast10` − `shared10` | +0.214 [−0.015, +0.442] | +0.552 [+0.198, +0.882] | −0.00713 [−0.01177, −0.00244] |
| `contrast10` − `tiny10` | +0.159 [−0.028, +0.345] | +0.424 [+0.115, +0.709] | −0.00471 [−0.00827, −0.00115] |
| `shared10` − opt2 `micro10` | −0.008 [−0.030, +0.014] | −0.030 [−0.080, +0.017] | +0.00008 [−0.00007, +0.00022] |

*Table 77. The first row changes only the sign of the medium-window kernel constraint. The second also changes the number of trainable weights and learning rate. The third compares tied and independent kernels across batches.*

- **Against the previous best**, `contrast10` gained 0.216, 0.219 and 0.185 pp overall in seeds 17, 29 and 43. It gained 0.818, 0.667 and 0.081 pp on S4, S5 and S6. This pattern also appears against `shared10` on the same L40S. The overall intervals still include zero.
- **Against E0**, `contrast10` changed 910 predicted labels per seed on average. It corrected 297 mistakes and introduced 314. Public square gained 3.26 pp and airport gained 1.97 pp, while shopping mall lost 3.72 pp. Seen accuracy fell 0.116 pp. The small unseen gain of 0.061 pp masks a decline on S5 of 0.273 pp.
- **Interpretation.** The signed kernels are the strongest input modification tested so far. Their benefit is clearest against alternative ways of learning the two extra windows. E0 had the highest overall accuracy through opt3. Keep `micro10` as the independent-kernel control for E4, since `contrast10` changes the stem constraint as well.

## E4 opt3 results

**The residual paths changed which clips were correct, with little net change in overall accuracy.** `both10` and `half10` each rounded to 60.08%. The difference was **0.004 pp** [−0.080, +0.088]. `half10` scored 0.084 pp higher on unseen devices and reduced log loss by 0.00277 [0.00037, 0.00545] relative to `both10`. Extending half-resolution training to 20 epochs cost 0.088 pp overall [0.004, 0.175] and roughly doubled training time.

All three recipes updated the two new stem slices. `both10` also trained all nine gates. `half10` and `half20` trained the three half-resolution gates and kept the six others at zero. Each ablation below uses the same trained stem and checkpoint as its normal export. [Gate diagnostics](result/E4/opt3/diagnostics/comparison.csv) · [All-gate settings](result/E4/opt3/both10/run_info.json) · [Half-resolution settings](result/E4/opt3/half10/run_info.json)

| Recipe | Inference gates | Macro (%) | Unseen (%) | Log loss ↓ |
| --- | --- | ---: | ---: | ---: |
| `both10` | All off | 60.089 | 56.508 | 1.11706 |
| `both10` | Half only | 60.054 | 56.599 | 1.11937 |
| `both10` | All trained | 60.080 | 56.576 | 1.12421 |
| `half10` | All off | 60.061 | 56.424 | 1.11837 |
| `half10` | Half only, as trained | 60.077 | 56.660 | 1.12144 |
| `half20` | All off | 60.037 | 56.394 | 1.12049 |
| `half20` | Half only, as trained | 59.989 | 56.515 | 1.12604 |

*Table 78. Each row averages three seeds. For both half-resolution recipes the half-only evaluation exactly reproduced all six normal prediction files. The full inference graph remains present with gates disabled.*

| Normal minus all gates off | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `both10` | −0.009 [−0.170, +0.145] | +0.067 [−0.136, +0.262] | +0.00716 [+0.00121, +0.01380] |
| `half10` | +0.016 [−0.109, +0.141] | +0.236 [+0.050, +0.420] | +0.00307 [+0.00003, +0.00615] |
| `half20` | −0.048 [−0.191, +0.095] | +0.121 [−0.099, +0.337] | +0.00555 [+0.00139, +0.01002] |

*Table 79. These comparisons measure the inference contribution of each recipe’s learned gates. The stem also received gradients during training.*

- **Where E4 lost accuracy.** E4 started at 60.360%. For `both10`, the trained stem with all gates disabled scored 60.089%, already 0.271 pp below E0. The nine gates moved the mean a further −0.009 pp. They changed 544 predictions per seed, correcting about 179 and losing 182. Compared with E2 `micro10` under the matched stem schedule, `both10` changed overall accuracy by −0.017 pp [−0.121, +0.087] and raised log loss by 0.00487.
- **Where the gates helped.** `half10` gained 0.236 pp on unseen devices with its gates enabled. S4, S5 and S6 gained 0.404, 0.212 and 0.091 pp. Its overall gain was just 0.016 pp. All nine E4 fits gained some unseen accuracy and had higher log loss with gates enabled. `half10` still trailed E0 on unseen devices by 0.350 pp.
- **Matched comparison.** [E3 redesign](#e3-redesign-results) held the original single-window stem fixed and outscored E4 in all nine matched fits. The [opt4 comparison](#opt4-results) tested whether opposite-sign kernels could close that gap.

## E7 opt3 results

**Device weighting gave E7 its highest mean accuracy, with little evidence of better transfer.** `device-balanced` weighted the training loss by the inverse square root of device frequency. Device A provided 25,520 of 34,900 clips. A clip from each of the five other training devices got about 3.6–3.7 times the weight of an A clip. Relative to opt2 `small-micro`, the three overall gains were 0.017, 0.020 and 0.020 pp. Unseen accuracy changed by just 0.003 pp. S4 and S5 gained 0.030 and 0.020 pp, while S6 lost 0.040 pp. [Counts and weights](result/E7/opt3/device-balanced/run_info.json) · [Control scores](result/E7/opt3/diagnostics/comparison.csv)

| E7 comparison | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `mid-mixer` − direct mean | +0.026 [−0.105, +0.159] | −0.054 [−0.295, +0.190] | −0.00090 [−0.00358, +0.00174] |
| `device-balanced` − direct mean | +0.040 [−0.096, +0.184] | −0.054 [−0.306, +0.201] | −0.00106 [−0.00367, +0.00150] |
| `full-only` − direct mean | +0.022 [−0.118, +0.163] | −0.051 [−0.306, +0.206] | −0.00098 [−0.00397, +0.00195] |
| `full-only` − opt2 `small-micro` | +0.001 [−0.011, +0.013] | +0.007 [−0.010, +0.029] | −0.00001 [−0.00002, +0.00000] |

*Table 80. The standalone direct mean scored 60.071% overall and 56.657% on unseen devices on the L40S. Each trained model’s bypass matched its labels and true-class probabilities. The earlier H200 direct mean scored 60.074% with two different labels. All opt3 bypass comparisons use the same-batch L40S control.* [Direct mean](result/E7/opt3/diagnostics/direct_mean/metrics.json) · [Previous direct mean](result/E7/opt2/diagnostics/direct_mean/metrics.json)

- **Training versus initialization.** `mid-mixer` gave the hierarchy a 0.004883 share after FP16 rounding. The other two recipes used 0.009766. Relative to their own initializations, the three recipes in Table 75 order gained 0.026, 0.040 and 0.019 pp overall. Each lost unseen accuracy, by 0.034, 0.044 and 0.051 pp respectively.
- **Value of extra lanes.** `full-only` fixed the inner weights at [1, 0, 0, 0] and trained 868 parameters instead of 1,040. It changed only about 13 labels per seed versus the four-lane opt2 `small-micro` control. The small weight on the hierarchy may explain why this change affected so few decisions. Disabling lanes retained the full model cost.
- **Model choice.** `device-balanced` corrected about 175 errors and introduced 163 per seed versus the direct mean. Its 0.040 pp overall gain came with a 0.054 pp decline on unseen devices and 19.2% higher measured latency. For compact inference, the standalone mean remains the stronger trade-off. For a trained model under 90,000 FP16 bytes, `device-balanced` has the highest observed overall accuracy.

## Opt3 cost and runtime

| Export | Parameters | FP16 bytes | Model MACs/clip | Δ bytes vs E0 | Δ MACs vs E0 | L40S ms/clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [E2 `contrast10`](result/E2/opt3/contrast10/seed_17/complexity.json) | 58,297 | 116,594 | 11,966,748 | +252 | +1,064,448 | 1.442 |
| [E4 `both10`](result/E4/opt3/both10/seed_17/complexity.json) | 62,962 | 125,924 | 13,967,964 | +9,582 | +3,065,664 | 2.205 |
| [E7 `device-balanced`](result/E7/opt3/device-balanced/seed_17/complexity.json) | 43,467 | 86,934 | 10,478,156 | −29,408 | −424,144 | 1.291 |
| [E7 standalone mean](result/E7/opt3/diagnostics/direct_mean/complexity.json) | 42,426 | 84,852 | 10,461,468 | −31,490 | −440,832 | 1.083 |

*Table 81. All 27 trained exports met the 128,000-byte and 30,000,000-MAC limits. Within each experiment, the three recipes had identical parameter counts and MACs. E2 exports its tied kernels as a dense three-channel FP16 convolution. E4 retains 2,076 bytes of storage headroom. Model MACs exclude the handcrafted frontend. Latency includes it.* [E0 costs](result/E0/complexity.json) · [Direct mean latency](result/E7/opt3/diagnostics/direct_mean/timing.json)

| Batch | Initial checks (min) | Training through export (min) | Normal scoring (min) | Post-scoring checks (min) | Total (min) | Sampled peak GPU (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt3/training_timing.json) | 1.85 | 3.89 | 9.30 | <0.01 | 15.47 | 1.56 |
| [E4](result/E4/opt3/training_timing.json) | 0.99 | 12.15 | 8.31 | 3.35 | 25.23 | 2.47 |
| [E7](result/E7/opt3/training_timing.json) | 1.05 | 3.15 | 9.20 | 0.03 | 13.87 | 0.84 |

*Table 82. All three fresh sequential batches ran on the same L40S with four CPU cores, three loader workers and cached training features. Normal scoring sums reported bulk evaluation times for nine exports. The total includes benchmarking, file operations and packaging. Memory is sampled device-wide during training.*

The three batches took **54.57 minutes** in Section 6, including **19.20 minutes** through training and export. E4 had the longest training time. Its 18 additional gate evaluations also took 3.35 minutes including diagnostics packaging. Use the same-host timings above for deployment comparisons. Earlier opt2 results used a different GPU.

## E3 redesign results

**The best standard E3 export was `half10` at 60.270%.** It improved by **2.058 percentage points (pp)** over the original E3’s best full fine-tuning recipe, `cosine40` at 58.212%. The paired 95% interval was [+1.374, +2.755] pp. This comparison changes kernel lengths, fusion, trainable parameters, schedule and hardware. The zero-update control isolates what the learned gates contributed within the redesigned network. [Original scores](result/E3/final_paral/recipe_comparison.csv) · [Redesign scores](result/E3/redesign/final/recipe_comparison.csv)

The new model used NTU’s single 8,192-sample window, unchanged stem, 3/5/5-tap ConvT pairs and GRU-64. The half- and quarter-resolution branches copied the corresponding pretrained filters. Only the selected scalar gates were trainable. All kernels, BatchNorm statistics and the readout stayed fixed. The default run used the same L40S host as E4 opt3, matching seeds, splits, learning rates, augmentation and gate restrictions. [Notebook](backup/E3_convt_hierarchy_redesign.ipynb) · [Settings](result/E3/redesign/final/half10/run_info.json)

| Condition | Trainable | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Zero update | 0 | One evaluation | 60.360 | 62.038 | 57.010 | 1.11457 |
| `all10` | 9 | 60.223 / 60.206 / 60.233 | 60.221 ± 0.014 | 61.867 | 56.933 | 1.12111 |
| **`half10`** | 3 | 60.286 / 60.263 / 60.259 | **60.270 ± 0.015** | 61.891 | 57.030 | 1.11773 |
| `half20` | 3 | 60.256 / 60.239 / 60.266 | 60.254 ± 0.014 | 61.870 | 57.027 | 1.11970 |
| `all10` with half-only inference | 9 during training | 60.340 / 60.354 / 60.347 | 60.347 ± 0.007 | 61.991 | 57.064 | 1.11670 |

*Table 83. The last row reuses the three `all10` models and sets the quarter-resolution and max-pool gates to zero after training. It is a diagnostic on development-test. Only the three unmodified recipe exports enter the primary ranking.* [All 28 scores](result/E3/redesign/final/diagnostics/comparison.csv)

### Did the residual gates help?

| Paired comparison | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `half10` − E0 | −0.091 [−0.280, +0.098] | +0.020 [−0.254, +0.273] | +0.00316 [−0.00087, +0.00721] |
| `half10` − `all10` | +0.049 [−0.097, +0.183] | +0.098 [−0.142, +0.323] | −0.00338 [−0.00676, −0.00021] |
| `half10` − `half20` | +0.016 [−0.060, +0.090] | +0.003 [−0.122, +0.124] | −0.00197 [−0.00338, −0.00062] |
| `all10` half-only − normal `all10` | +0.126 [−0.060, +0.306] | +0.131 [−0.115, +0.381] | −0.00440 [−0.00890, −0.00001] |
| `all10` half-only − E0 | −0.013 [−0.122, +0.100] | +0.054 [−0.131, +0.236] | +0.00214 [−0.00017, +0.00447] |

*Table 84. Changes use unrounded predictions and 10,000 paired recording-location resamples. The intervals condition on these fitted seeds. The exploratory inference comparisons reuse the same development-test split.* [Zero update](result/E3/redesign/final/diagnostics/zero_update/metrics.json) · [One half-only check](result/E3/redesign/final/diagnostics/all10/seed_17/half_only/metrics.json)

- **Checkpoint preservation worked.** Disabling every gate restored the zero-update prediction CSV byte for byte in all nine fits. Zero update matched E0’s predicted labels on all 29,680 clips. Each ordinary export lost some overall accuracy relative to E0.
- **Ten epochs were sufficient in this comparison.** Relative to E0, `half10` changed about 588 labels per seed, correcting 175 and losing 202. Public square gained 1.53 pp and pedestrian street lost 2.28 pp. Its unseen-device change was mixed across S4 (+0.202 pp), S5 (−0.222 pp) and S6 (+0.081 pp). Doubling the schedule increased log loss in all three seeds.
- **Training and inference restrictions behaved differently.** Keeping only the half-resolution gates after `all10` improved all three seeds over normal `all10` and beat training only those three gates by 0.077 pp [−0.030, +0.190]. The two later half-resolution coefficients averaged 0.01053 and 0.00536 after `all10`, compared with 0.01713 and 0.00763 after `half10`. Smaller updates are one plausible explanation. The next batch tests this at a lower learning rate. [Nine-gate export](result/E3/redesign/final/all10/seed_17/complexity.json) · [Three-gate export](result/E3/redesign/final/half10/seed_17/complexity.json)

### What did the two extra windows contribute?

| E4 minus matched E3 | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| `both10` − `all10` | −0.140 [−0.375, +0.110] | −0.357 [−0.695, −0.008] | +0.00310 [−0.00383, +0.00970] |
| `half10` − `half10` | −0.193 [−0.468, +0.105] | −0.370 [−0.795, +0.080] | +0.00371 [−0.00428, +0.01135] |
| `half20` − `half20` | −0.265 [−0.535, +0.024] | −0.512 [−0.931, −0.076] | +0.00634 [−0.00220, +0.01440] |

*Table 85. E4 opt3 jointly learns 126 independent input weights and the matched gates. E3 trains the gates alone. The input changes the gradients received by those gates. E4 scored lower overall in all nine seed pairs.* [E4 scores](result/E4/opt3/recipe_comparison.csv) · [E4 settings](result/E4/opt3/half10/run_info.json)

For the ten-epoch half-resolution comparison, the four means were E0 **60.360%**, E2 `micro10` **60.097%**, E3 `half10` **60.270%** and E4 `half10` **60.077%**. The interaction `(E4 − E3) − (E2 − E0)` was +0.071 pp [−0.106, +0.255]. The data do not establish a complementary effect. E2 `micro10` used the matched independent input kernels on H200. E2 opt3 `contrast10` scored 60.303% with opposite-sign kernels on L40S, so it belongs with the new [opt4 combined models](plan.md#opt4-recipes).

### E3 redesign cost and runtime

Every FP16 export had **62,836 parameters, 125,672 bytes and 12,903,516 model MACs per clip**, within both task limits. Compared with E0 this adds 9,330 bytes and 2,001,216 MACs. Compared with E4, E3 saves 252 bytes and 1,064,448 model MACs plus two frontend windows. The three-gate fits retain all inference branches. [Profile](result/E3/redesign/final/half10/seed_17/complexity.json)

| Recipe | Training s/seed | L40S ms/clip | Matched E4 ms/clip |
| --- | ---: | ---: | ---: |
| `all10` | 46.64 | 1.982 | 2.205 |
| `half10` | 46.37 | 1.997 | 2.218 |
| `half20` | 93.38 | 2.015 | 2.205 |

*Table 86. Batch-one waveform-to-logits medians averaged over seeds. The fresh batch took **23.27 min** with cached features on one L40S, four CPU cores and three loader workers. Training through export took 9.47 min, bulk scoring 9.16 min, zero update 1.07 min and the subsequent diagnostics 3.17 min. The total also includes benchmarks and packaging. Sampled whole-GPU memory peaked at 2.04 GiB.* [Timing](result/E3/redesign/final/training_timing.json) · [Latency](result/E3/redesign/final/half10/seed_17/timing.json)

## Opt4 results

**The input-only model has the best observed trade-off among the three opt4 models.** E2 `contrast-low10` trained only 63 independent weights. It had the highest mean accuracy and the lowest inference cost of the three experiment winners. E3 drew level with E0. E4 recorded the largest improvement over its own previous best, but none of its normal exports outscored the matched E2 control.

All nine recipes started from the same NTU checkpoint and used seeds 17, 29 and 43. The [opt4 settings](plan.md#opt4-recipes) kept inherited weights and BatchNorm statistics frozen. The zero-update predictions matched E0’s labels on all 29,680 clips. The unrounded log loss differed slightly, so the paired comparisons below use the original E0 predictions.

| Experiment and recipe | Macro by seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ | Train s/seed | L40S ms/clip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 `contrast5` | 60.364 / 60.347 / 60.391 | 60.367 ± 0.022 | 61.971 | 57.165 | 1.11257 | 17.95 | 1.462 |
| **E2 `contrast-low10`** | 60.374 / 60.398 / 60.398 | **60.390 ± 0.014** | 62.021 | 57.131 | 1.11298 | 22.68 | 1.465 |
| E2 `contrast20` | 60.290 / 60.273 / 60.280 | 60.281 ± 0.008 | 61.890 | 57.067 | 1.11251 | 45.35 | 1.456 |
| E3 `half5` | 60.347 / 60.354 / 60.344 | 60.348 ± 0.005 | 61.984 | 57.081 | 1.11614 | 24.23 | 1.979 |
| **E3 `half-low10`** | 60.360 / 60.367 / 60.364 | **60.364 ± 0.003** | 62.018 | 57.061 | 1.11552 | 46.33 | 1.974 |
| E3 `all-low10` | 60.243 / 60.253 / 60.253 | 60.250 ± 0.006 | 61.892 | 56.970 | 1.11830 | 46.21 | 1.962 |
| E4 `contrast-half10` | 60.280 / 60.307 / 60.310 | 60.299 ± 0.017 | 61.880 | 57.141 | 1.11627 | 59.89 | 2.155 |
| E4 `contrast-half-low10` | 60.320 / 60.347 / 60.344 | 60.337 ± 0.015 | 61.922 | **57.172** | 1.11442 | 59.86 | 2.187 |
| **E4 `contrast-all-low10`** | 60.341 / 60.327 / 60.351 | **60.339 ± 0.012** | 61.946 | 57.131 | 1.11744 | 59.72 | 2.163 |

*Table 87. Bold recipes lead within each experiment on the normal FP16 export. Training time sums epoch loops. Latency averages batch-one waveform-to-logits medians including transfer.* [E2](result/E2/opt4/recipe_comparison.csv) · [E3](result/E3/opt4/recipe_comparison.csv) · [E4](result/E4/opt4/recipe_comparison.csv)

### Opt4 versus previous bests and E0

| Opt4 winner minus reference | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| E2 − opt3 `contrast10` | +0.086 [−0.054, +0.221] | +0.061 [−0.169, +0.287] | +0.00069 [−0.00204, +0.00353] |
| E2 − E0 | +0.029 [−0.100, +0.172] | +0.121 [−0.088, +0.331] | −0.00159 [−0.00414, +0.00084] |
| E3 − redesign `half10` | +0.094 [−0.012, +0.211] | +0.030 [−0.104, +0.179] | −0.00221 [−0.00415, −0.00029] |
| E3 − E0 | +0.003 [−0.114, +0.124] | +0.051 [−0.154, +0.247] | +0.00096 [−0.00127, +0.00319] |
| E4 − opt3 `both10` | +0.259 [+0.009, +0.509] | +0.556 [+0.180, +0.923] | −0.00678 [−0.01245, −0.00104] |
| E4 − E0 | −0.021 [−0.232, +0.206] | +0.121 [−0.184, +0.428] | +0.00287 [−0.00186, +0.00765] |

*Table 88. Paired differences use unrounded predictions across the same clips. The [10,000 recording-location resamples](#evaluation-setup) condition on the three fitted seeds. These intervals exclude the effects of selecting the best recipe across multiple rounds on development-test. No overall interval against E0 excludes zero.*

- **E2 input.** The three seeds corrected 147, 153 and 152 E0 mistakes while losing 143, 142 and 141 previously correct clips. This gives only 4, 11 and 11 additional correct clips. Mean accuracy rose on public squares (+1.437 pp) and airports (+1.081 pp), but fell on shopping malls (−1.560 pp). The average L2 norm of the 63 learned weights was 0.03165 for `contrast-low10`, 0.04429 for `contrast5` and 0.11068 for `contrast20`. The longest run had the lowest E2 accuracy and the lowest E2 log loss in this round.
- **E3 hierarchy.** At a 1e-5 peak, the three-gate fit led the nine-gate fit by 0.114 pp. Switching off the six quarter-resolution and peak gates after `all-low10` training recovered 0.088 pp, reaching 60.338%. Training the half-resolution gates alone still led. E3’s 0.003 pp advantage over E0 is too small to justify the extra cost on accuracy alone.
- **E4 combination.** The all-gate model led the low-rate three-gate model by just 0.002 pp [−0.097, +0.105]. It lost 0.040 pp on unseen devices and increased log loss by 0.00302 [+0.00085, +0.00539]. The three-gate model is the more informative starting point for the final comparison.

### Do the input and hierarchy help each other?

| E4 recipe | Normal (%) | Gates off (%) | Stem off (%) | Half only (%) | Δ vs E2 (pp) | Δ vs E3 (pp) | Interaction (pp) [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `contrast-half10` | 60.299 | 60.263 | 60.266 | 60.299 | −0.004 | +0.029 | −0.095 [−0.390, +0.177] |
| `contrast-half-low10` | 60.337 | 60.386 | 60.369 | 60.337 | −0.053 | −0.027 | −0.049 [−0.232, +0.141] |
| `contrast-all-low10` | 60.339 | 60.360 | 60.264 | 60.357 | −0.050 | +0.090 | −0.161 [−0.484, +0.169] |

*Table 89. Disabling the gates keeps the jointly learned stem. Disabling the stem zeroes both new input slices while keeping the jointly learned gates. The last three columns use independently trained [matched controls](plan.md#opt4-recipes) and normal exports. Interaction is `E4 − E3 − E2 + E0`.* [E2 checks](result/E2/opt4/diagnostics/comparison.csv) · [E3 checks](result/E3/opt4/diagnostics/comparison.csv) · [E4 checks](result/E4/opt4/diagnostics/comparison.csv)

At the original peak rate of 3e-5, tying the input kernels improved E4 `contrast-half10` over opt3 `half10` by **0.222 pp** [+0.010, +0.437] overall and **0.481 pp** [+0.110, +0.855] on unseen devices. This comparison holds the gate scope and schedule fixed. The larger gain against `both10` in Table 88 also includes a rate change.

At 1e-5, switching off the three learned gates gained **0.049 pp** [−0.062, +0.154] on the jointly trained E4 model. Switching off its new stem also raised the mean. None of the interaction intervals excludes zero. The [final opt5 comparison](plan.md#opt5-recipes) keeps the strongest E2 stem rate in its primary E4 run and reduces only the gate rate to 2.5e-6. The Freq-MixStyle comparison tests a probability of 0.2 because fully removing it in [E2 opt2](#e2-opt2-results) raised log loss.

### Opt4 cost and runtime

| Model | Parameters | FP16 bytes (Δ vs E0) | MACs/clip (Δ vs E0) | Training and export (min) | Nine scores (min) | Diagnostics after scoring (min) | Total (min) | Peak GPU (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt4/training_timing.json) | 58,297 | 116,594 (+252) | 11,966,748 (+1,064,448) | 4.45 | 9.69 | <0.01 | 16.66 | 1.56 |
| [E3](result/E3/opt4/training_timing.json) | 62,836 | 125,672 (+9,330) | 12,903,516 (+2,001,216) | 5.95 | 9.51 | 3.71 | 20.63 | 2.04 |
| [E4](result/E4/opt4/training_timing.json) | 62,962 | 125,924 (+9,582) | 13,967,964 (+3,065,664) | 9.11 | 9.28 | 3.50 | 23.32 | 2.46 |

*Table 90. All 27 standard exports passed 128,000 bytes and 30 million model MACs per clip. The full inference graph stays in each export, even with inactive gates. MACs exclude handcrafted features. Timings include initial evaluation, benchmarking and file handling in the total. Peak GPU memory was sampled device-wide during training.*

The three fresh batches used one L40S, four CPU cores and cached features. Section 6 took **60.61 minutes** in total, including **19.51 minutes** for training through export. E4’s best normal recipe used 9,330 more bytes, 2,001,216 more MACs and 0.698 ms more per clip than E2’s best. E2 was the practical choice among the opt4 models. The smaller E0 remains a reasonable deployment choice given the uncertainty.

## Opt5 results

**Among E2–E4, only E4 improved its own best mean.** E4 led with `contrast-soft-mix20`, up **0.058 pp** over its best opt4 recipe. E2 and E3 were 0.009 and 0.002 pp below their opt4 bests. All three E4 recipes exceeded E0 on average. The highest single-seed result, 60.408% from `contrast-small-soft10`, came from a different recipe than the highest three-seed mean. The [subsequent readout comparison](#opt5-gru-ablation) adds E5, E6 and E8.

**Initialization.** Each of the 27 fits started independently from NTU’s `task1_1.ckpt`. The three opt5 batch records say `fresh: true` and carry the same checkpoint hash as [E0](result/E0/run_info.json). Opt4 supplied the reference scores and informed the [recipe choices](plan.md#opt5-recipes). E2 trained 63 weights that act with opposite signs on the two extra windows. E3 trained three half-resolution gates. E4 trained both groups, 66 scalars altogether. All three initial models reproduced E0’s predicted labels on all 29,680 clips.

| Model and recipe | Seed 17 / 29 / 43 (%) | Macro ± SD (%) | Δ E0 (pp) | Δ opt4 (pp) | Seen (%) | Unseen (%) | Loss ↓ | Train s/seed | ms/clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 `contrast-small10` | 60.374 / 60.357 / 60.374 | 60.368 ± 0.010 | +0.008 | −0.021 | 62.025 | 57.061 | 1.11362 | 29.88 | 1.443 |
| **E2 `contrast-low5`** | 60.384 / 60.377 / 60.381 | 60.381 ± 0.003 | +0.020 | −0.009 | 62.035 | 57.077 | 1.11361 | 11.62 | 1.433 |
| E2 `contrast-mix20` | 60.371 / 60.364 / 60.340 | 60.358 ± 0.016 | −0.002 | −0.031 | 61.957 | 57.165 | 1.11229 | 22.53 | 1.447 |
| **E3 `half-soft10`** | 60.354 / 60.364 / 60.367 | 60.361 ± 0.007 | +0.001 | −0.002 | 62.023 | 57.044 | 1.11466 | 47.06 | 1.962 |
| E3 `half-small10` | 60.340 / 60.330 / 60.323 | 60.331 ± 0.008 | −0.029 | −0.033 | 62.001 | 56.997 | 1.11493 | 46.71 | 1.970 |
| E3 `half-mix20` | 60.347 / 60.350 / 60.344 | 60.347 ± 0.003 | −0.013 | −0.017 | 62.028 | 56.990 | 1.11467 | 46.59 | 1.973 |
| E4 `contrast-soft10` | 60.377 / 60.394 / 60.381 | 60.384 ± 0.009 | +0.024 | +0.045 | 61.996 | 57.165 | 1.11327 | 59.94 | 2.160 |
| E4 `contrast-small-soft10` | 60.408 / 60.377 / 60.381 | 60.389 ± 0.017 | +0.028 | +0.049 | 62.023 | 57.125 | 1.11385 | 59.91 | 2.180 |
| **E4 `contrast-soft-mix20`** | 60.398 / 60.391 / 60.404 | 60.398 ± 0.007 | +0.037 | +0.058 | 61.967 | 57.263 | 1.11279 | 59.98 | 2.177 |

*Table 91. Development-test results for the standard FP16 exports. Bold identifies the highest mean per experiment. Differences use unrounded means against E0 and the best opt4 recipe for the same experiment. SD is the sample standard deviation across seeds. Training time sums the epoch loops. Latency averages three batch-one waveform-to-logits medians on an L40S.* [E2 scores](result/E2/opt5/recipe_comparison.csv) · [E3 scores](result/E3/opt5/recipe_comparison.csv) · [E4 scores](result/E4/opt5/recipe_comparison.csv)

### Opt5 versus opt4 and E0

![Opt5 changes in overall and unseen-device macro accuracy versus E0 with paired 95% recording-location intervals.](figures/opt5-paired-accuracy.svg)

| Opt5 winner minus reference | Δ macro (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| E2 − opt4 `contrast-low10` | −0.009 [−0.095, +0.075] | −0.054 [−0.203, +0.097] | +0.00064 [−0.00049, +0.00181] |
| E2 − E0 | +0.020 [−0.066, +0.114] | +0.067 [−0.068, +0.208] | −0.00095 [−0.00234, +0.00037] |
| E3 − opt4 `half-low10` | −0.002 [−0.099, +0.091] | −0.017 [−0.173, +0.129] | −0.00086 [−0.00238, +0.00067] |
| E3 − E0 | +0.001 [−0.070, +0.068] | +0.034 [−0.090, +0.146] | +0.00010 [−0.00063, +0.00083] |
| E4 − opt4 `contrast-all-low10` | +0.058 [−0.068, +0.181] | +0.131 [−0.039, +0.299] | −0.00465 [−0.00743, −0.00211] |
| E4 − E0 | +0.037 [−0.133, +0.219] | +0.253 [−0.022, +0.528] | −0.00178 [−0.00539, +0.00169] |
| E4 − E2 opt4 `contrast-low10` | +0.008 [−0.093, +0.109] | +0.131 [−0.040, +0.300] | −0.00019 [−0.00226, +0.00183] |

*Table 92. The E2, E3 and E4 winners are `contrast-low5`, `half-soft10` and `contrast-soft-mix20`. Paired intervals use the [same 10,000 recording-location resamples](#evaluation-setup) and hold the fitted seeds fixed. The intervals do not account for recipe selection across repeated use of development-test. These comparisons are exploratory.*

- **E2.** Five epochs at a peak of 1e-5 retained nearly all the accuracy of opt4 `contrast-low10` while cutting mean epoch-loop time from 22.68 to 11.62 seconds per seed. The five-epoch fit and the ten-epoch fit at 5e-6 reached similar mean kernel norms (0.01694 and 0.01698). Neither improved the previous best. Reducing Freq-MixStyle probability from 0.4 to 0.2 at the opt4 schedule yielded the best opt5 E2 loss and unseen accuracy, but cost 0.031 pp overall versus opt4.
- **E3.** At a gate peak of 2.5e-6, `half-soft10` finished 0.001 pp above E0. Raising the rate to 5e-6 or halving the MixStyle probability did not raise the mean. The three gates alone showed little benefit for this single-window input.
- **E4.** Starting from the opt4 `contrast-half-low10` recipe, lowering only the gate peak from 1e-5 to 2.5e-6 raised macro accuracy by 0.047 pp [−0.026, +0.121]. Keeping this lower gate rate and halving the MixStyle probability added 0.013 pp [−0.066, +0.094] overall and 0.098 pp [−0.042, +0.238] on unseen devices. Compared with the previous all-gate opt4 winner, the improvement in log loss was clearer than the change in accuracy.

**Where the change came from.** Across seeds, E4 `contrast-soft-mix20` averaged 25 additional correct classifications on the 9,900 unseen-device clips and 14 fewer on the 19,780 seen-device clips relative to E0. The net gain was 11 clips per seed. Macro accuracy weights scenes equally, so this count is illustrative. The largest scene gains were public square (+2.144 pp) and airport (+1.768 pp). Shopping mall (−2.581 pp) and tram (−1.002 pp) fell. All three unseen devices improved on average, with gains of 0.444 pp on S4, 0.051 pp on S5 and 0.263 pp on S6.

### Opt5 input and gate ablations

| E4 recipe | Normal (%) | Gates off (%) | Stem off (%) | Δ vs E2 (pp) | Δ vs E3 (pp) | Interaction (pp) [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `contrast-soft10` | 60.384 | 60.392 | 60.358 | −0.006 | +0.023 | −0.004 [−0.092, +0.081] |
| `contrast-small-soft10` | 60.389 | 60.394 | 60.359 | +0.020 | +0.027 | +0.021 [−0.078, +0.115] |
| `contrast-soft-mix20` | 60.398 | 60.350 | 60.347 | +0.039 | +0.051 | +0.026 [−0.079, +0.125] |

*Table 93. Gates off retains the jointly learned contrast filters. Stem off removes their input contribution while retaining the jointly learned gates. The last three columns use the independently trained [matched E2 and E3 controls](plan.md#opt5-recipes). The interaction is `E4 − E3 − E2 + E0`. All intervals for the overall interaction include zero.* [E2 checks](result/E2/opt5/diagnostics/comparison.csv) · [E3 checks](result/E3/opt5/diagnostics/comparison.csv) · [E4 checks](result/E4/opt5/diagnostics/comparison.csv)

| E4 `contrast-soft-mix20` minus | Δ overall (pp) [95% CI] | Δ unseen (pp) [95% CI] |
| --- | ---: | ---: |
| Matched E2 `contrast-mix20` | +0.039 [−0.012, +0.092] | +0.098 [+0.011, +0.190] |
| Matched E3 `half-mix20` | +0.051 [−0.101, +0.212] | +0.273 [+0.024, +0.535] |
| E4 with gates off | +0.047 [−0.010, +0.106] | +0.138 [+0.041, +0.237] |
| E4 with new stem slices off | +0.051 [−0.105, +0.215] | +0.256 [+0.001, +0.520] |

*Table 94. Paired differences for the best combined recipe. Both matched controls use 0.2 MixStyle probability. The last two rows disable one component at inference on the same E4 weights.*

**The strongest evidence for the gates came from unseen devices.** For the two runs with MixStyle probability 0.4, switching the gates off slightly increased overall accuracy. With probability 0.2, removing the gates instead reduced overall accuracy by 0.047 pp and unseen accuracy by 0.138 pp. The latter interval excludes zero, as does the unseen comparison against the matched E2 recipe. The interval against E0 still includes zero. These comparisons support a possible transfer benefit under this recipe, with no clear evidence of an overall interaction.

All nine E3 gates-off checks reproduced their zero-update predictions. Half-only inference reproduced normal predictions for all 18 E3 and E4 fits, as expected with the quarter-resolution and peak gates fixed at zero. These checks are controls and do not add candidates to the ranking.

### Opt5 cost and runtime

| Model | Parameters | FP16 bytes (Δ E0) | MACs/clip (Δ E0) | Train and export (min) | Nine scores (min) | Diagnostics (min) | Total (min) | Peak GPU (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt5/training_timing.json) | 58,297 | 116,594 (+252) | 11,966,748 (+1,064,448) | 3.32 | 9.87 | 0.01 | 15.68 | 1.56 |
| [E3](result/E3/opt5/training_timing.json) | 62,836 | 125,672 (+9,330) | 12,903,516 (+2,001,216) | 7.14 | 9.79 | 3.42 | 21.87 | 2.04 |
| [E4](result/E4/opt5/training_timing.json) | 62,962 | 125,924 (+9,582) | 13,967,964 (+3,065,664) | 9.13 | 9.76 | 3.59 | 23.99 | 2.47 |

*Table 95. One L40S, four allocated CPU cores and cached training features. The totals include zero-update evaluation, latency measurements, file operations and packaging. Peak GPU usage was sampled device-wide during training. Model MACs exclude the handcrafted frontend. Measured latency includes the frontend and transfer.*

The E2–E4 opt5 batches took **61.54 minutes**, including **19.59 minutes** through training and export. All 27 exports passed the 128,000-byte and 30-million-MAC limits. E4 keeps the full graph even with six inactive gates and has only 2,076 bytes of headroom. Its best recipe took 2.177 ms per clip versus 1.465 ms for E2 opt4. Both measurements used L40S GPUs. E0’s earlier H200 timing is a separate hardware reference.

**Final report recommendation.** Present E4 opt5 as the highest observed combined result and E2 opt4 as the lower-cost alternative. E4’s 0.008 pp advantage over E2 opt4 is small relative to the paired interval. Use the matched 0.2 MixStyle controls for the architectural comparison. Use E0 to describe the net change from the released NTU checkpoint. Avoid claiming a confirmed improvement on the official evaluation set.

## Opt4 and opt5 complexity audit

**All 66 individual FP16 exports passed both checks.** The audit covers 27 opt4 and 39 opt5 exports, including the 12 readout follow-ups. The parameter counts and layer MACs reconstructed from the saved tensors and network shapes agreed with every `complexity.json`. The [Task 1 limits][limits] are **128,000 parameter bytes** and **30,000,000 model MACs per one-second clip**. Each reported three-seed mean averages independent scores. Inference uses one model per clip.

| Model | Parameters | FP16 bytes | Bytes left | Profiler MACs | Residual MACs | Total model MACs | MACs left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 | 58,297 | 116,594 | 11,406 | 11,966,748 | 0 | 11,966,748 | 18,033,252 |
| E3 redesign | 62,836 | 125,672 | 2,328 | 12,074,076 | 829,440 | 12,903,516 | 17,096,484 |
| E4 redesign | 62,962 | 125,924 | 2,076 | 13,138,524 | 829,440 | 13,967,964 | 16,032,036 |
| [E5 redesign](result/E5/opt5/contrast-soft-mix20/seed_17/complexity.json) | 47,217 | 94,434 | 33,566 | 12,697,692 | 829,440 | 13,527,132 | 16,472,868 |
| [E6 redesign](result/E6/opt5/contrast-soft-mix20-gru32/seed_17/complexity.json) | 52,018 | 104,036 | 23,964 | 12,832,092 | 829,440 | 13,661,532 | 16,338,468 |
| [E8](result/E8/opt5/contrast-mix20/seed_17/complexity.json) | 42,552 | 85,104 | 42,896 | 11,525,916 | 0 | 11,525,916 | 18,474,084 |

*Table 96. E2, E3 and E4 each have 18 exports. E5 and E8 have three each. Both E6 recipes share one inference graph across six exports. Representative seed 17 profiles for opt4 and opt5 are linked for [E2 opt4](result/E2/opt4/contrast-low10/seed_17/complexity.json), [E2 opt5](result/E2/opt5/contrast-low5/seed_17/complexity.json), [E3 opt4](result/E3/opt4/half-low10/seed_17/complexity.json), [E3 opt5](result/E3/opt5/half-soft10/seed_17/complexity.json), [E4 opt4](result/E4/opt4/contrast-all-low10/seed_17/complexity.json) and [E4 opt5](result/E4/opt5/contrast-soft-mix20/seed_17/complexity.json).*

**Parameter storage.** The [official helper][model-size] sums the bytes of every model parameter, including frozen weights and zero-valued gates. At two bytes per FP16 parameter, E4 uses `62,962 × 2 = 125,924` bytes. Its [saved checkpoint](result/E4/opt5/contrast-soft-mix20/seed_17/model_fp16.pt) occupies 193,073 bytes because it also stores buffers such as BatchNorm running statistics and file metadata. Those bytes fall outside the parameter limit. Every model in Table 96 would exceed the limit in FP32.

**Residual fusion.** The redesigned ConvTs retain the main path with coefficient one. Each output element adds three weighted residuals, including paths with zero gates. Across the three blocks this adds `3 × (24 × 256 × 33 + 2 × 72 × 64 × 8) = 829,440` MACs to the profiler count. The profiles record pooling arithmetic, comparisons and resizing separately.

### Why the model MAC count starts at the spectrogram

The [Task 1 rules][limits] leave room for conventional feature calculations such as the FFT. The [organizers’ inference example][feature-loader] computes log-mel features in `load_inputs`. The [complexity checker][inference-check] takes the prepared tensor’s shape and profiles the network returned by `get_model_for_device`. A pretrained network used to extract features at inference would count toward both limits.

Our [three-window frontend](E4_three_windows_and_hierarchy_opt5.ipynb) uses fixed Hann windows, an STFT, a fixed mel filter bank and a logarithm. E2, E4, E5, E6 and E8 stack the maps into **one** `[1, 3, 256, 33]` tensor. E3 uses `[1, 1, 256, 33]`. The first learned convolution mixes all input channels in one forward pass. Its two extra channels add **126 weights and 1,064,448 model MACs** in every three-window model. Both costs are included in Table 96.

**Preprocessing still costs time.** Each dense projection uses `33 frames × 4,097 FFT bins × 256 mel bands = 34,611,456` MACs. Three windows require **103,834,368 projection MACs** plus 99 FFTs and other signal processing. The projection alone exceeds 30 million MACs even for one window. The model limit therefore cannot be used as an estimate of total waveform-to-logits work.

| Model | Windows | FFTs per clip | Dense mel MACs per clip | Frontend (ms) | Waveform to logits (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt4/contrast-low10/seed_17/timing.json) | 3 | 99 | 103,834,368 | 0.331 | 1.451 |
| [E3 redesign](result/E3/opt4/half-low10/seed_17/timing.json) | 1 | 33 | 34,611,456 | 0.167 | 1.970 |
| [E4 redesign](result/E4/opt5/contrast-soft-mix20/seed_17/timing.json) | 3 | 99 | 103,834,368 | 0.336 | 2.170 |

*Table 97. Each L40S time averages the 18 per-export medians across opt4 and opt5. Each export used 30 warm-up clips and 200 timed clips at batch size one. The links show example timing records. Waveform-to-logits time includes transfer and feature calculation.*

With the same residual hierarchy, E4 spent **0.169 ms more per clip** on preprocessing than E3. These offline checks establish the model counts under the published profiling procedure. We did not run a packaged submission through the official evaluator or benchmark the full pipeline on an embedded device.

## Opt5 GRU ablation

**The redesigned ConvT did not make the GRU redundant in these runs.** Swapping the GRU-64 and its learned mixer for the direct mean reduced accuracy in every seed. With redesigned ConvT, E5 lost **0.203 percentage points (pp)** overall and **0.269 pp** on unseen devices relative to E4. The corresponding losses with NTU’s ConvTs were 0.164 and 0.212 pp. The paired intervals below show a cost to removal in the redesigned model, with no clear evidence that the size of that cost depends on the ConvT design.

### Matched models and scores

For this comparison, all six configurations used three windows, tied short and medium kernels, ten epochs and Freq-MixStyle probability 0.2. E2 and E8 used `contrast-mix20`. E4, E5 and frozen E6 used `contrast-soft-mix20`. Adapted E6 used `contrast-soft-mix20-gru32`. Every fit started independently from NTU’s checkpoint. All froze the classifier and BatchNorm statistics. The redesigned models trained the same three half-resolution gates. [Training details](plan.md#opt5-readout-comparisons)

| Model and readout | Seed 17 / 29 / 43 (%) | Macro ± SD (%) | Seen (%) | Unseen (%) | Log loss ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| [E2 · NTU, GRU-64](result/E2/opt5/contrast-mix20/summary.json) | 60.371 / 60.364 / 60.340 | 60.358 ± 0.016 | 61.957 | 57.165 | **1.11229** |
| [E8 · NTU, direct mean](result/E8/opt5/contrast-mix20/summary.json) | 60.192 / 60.192 / 60.199 | 60.195 ± 0.004 | 61.818 | 56.953 | 1.12296 |
| [E4 · Redesigned, GRU-64](result/E4/opt5/contrast-soft-mix20/summary.json) | 60.398 / 60.391 / 60.404 | **60.398 ± 0.007** | **61.967** | **57.263** | 1.11279 |
| [E5 · Redesigned, direct mean](result/E5/opt5/contrast-soft-mix20/summary.json) | 60.229 / 60.192 / 60.162 | 60.195 ± 0.034 | 61.798 | 56.993 | 1.12353 |
| [E6 · Redesigned, frozen GRU-32](result/E6/opt5/contrast-soft-mix20/summary.json) | 60.330 / 60.324 / 60.293 | 60.316 ± 0.020 | 61.903 | 57.145 | 1.11339 |
| [E6 · Redesigned, adapted GRU-32](result/E6/opt5/contrast-soft-mix20-gru32/summary.json) | 60.337 / 60.350 / 60.324 | 60.337 ± 0.013 | 61.934 | 57.148 | 1.11336 |

*Table 98. Development-test macro accuracy on 29,680 clips. E2’s matched control uses the same augmentation probability as E8. The higher-scoring E2 opt4 recipe used a different probability. Differences below use unrounded scores.*

![Mean accuracy changes from GRU-64 for the direct mean and the two GRU-32 variants, overall and on unseen devices.](figures/opt5-gru-ablation.png)

### Does the hierarchy compensate for removing the GRU?

| First model minus second | Δ overall (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| E5 − E4 · Remove GRU and mixer with redesign | **−0.203 [−0.356, −0.041]** | **−0.269 [−0.539, −0.007]** | +0.01075 [+0.00689, +0.01477] |
| E8 − E2 · Remove GRU and mixer with NTU ConvT | −0.164 [−0.327, +0.005] | −0.212 [−0.489, +0.055] | +0.01067 [+0.00678, +0.01474] |
| **(E5 − E4) − (E8 − E2)** · Change in removal effect | **−0.039 [−0.102, +0.021]** | **−0.057 [−0.156, +0.040]** | +0.00007 [−0.00006, +0.00021] |
| E5 − E8 · Redesign with direct mean | +0.000 [−0.040, +0.039] | +0.040 [−0.029, +0.112] | +0.00057 [−0.00009, +0.00124] |
| E4 − E2 · Redesign with GRU-64 | +0.039 [−0.012, +0.092] | +0.098 [+0.011, +0.190] | +0.00050 [−0.00028, +0.00128] |

*Table 99. Each interval uses the same 10,000 [paired recording-location resamples](#evaluation-setup). The interaction was calculated within each draw. A positive accuracy interaction would favor removing the GRU with the redesign. These exploratory intervals condition on the fitted seeds and do not account for earlier recipe selection on this split.*

**The direct test is the interaction.** Its interval includes zero. The different intervals for E5 − E4 and E8 − E2 alone cannot establish that the redesign changes the value of recurrence. The comparison also removes the mixer and allows the stem and gates to adapt to each readout. It measures the effect of the complete readout choice under matched fine-tuning. It cannot separate the GRU’s contribution from the mixer’s.

**Where E5 lost accuracy.** Relative to E4, E5 fell by 0.168, 0.199 and 0.242 pp across the three seeds. On average it corrected 187 previously wrong predictions and lost about 247 previously correct ones per seed. Accuracy fell on S4 (−0.192 pp), S5 (−0.394 pp) and S6 (−0.222 pp). Shopping mall (−1.122 pp), metro station (−0.909 pp) and bus (−0.718 pp) had the largest scene losses. Tram improved by 0.507 pp.

**Why E5 and E8 both display 60.195%.** Their unrounded means differ by only **0.000042 pp**. They disagreed on 82, 89 and 77 labels across the three seeds. Across all three passes, E5 corrected 85 E8 errors and lost 85 correct E8 predictions. The tiny macro difference comes from unequal scene counts. E5’s 0.040 pp unseen-device advantage is uncertain.

### How much recurrence is worth keeping?

| Comparison | Δ overall (pp) [95% CI] | Δ unseen (pp) [95% CI] | Δ log loss [95% CI] |
| --- | ---: | ---: | ---: |
| Frozen E6 − E4 | −0.082 [−0.185, +0.021] | −0.118 [−0.292, +0.048] | +0.00061 [−0.00113, +0.00238] |
| Adapted E6 − E4 | −0.061 [−0.159, +0.039] | −0.114 [−0.286, +0.044] | +0.00057 [−0.00110, +0.00228] |
| Adapted E6 − frozen E6 | +0.021 [−0.008, +0.050] | +0.003 [−0.067, +0.072] | −0.00003 [−0.00020, +0.00013] |
| Frozen E6 − E5 | +0.121 [−0.030, +0.265] | +0.152 [−0.108, +0.406] | −0.01014 [−0.01387, −0.00649] |
| Adapted E6 − E5 | +0.142 [−0.018, +0.293] | +0.155 [−0.123, +0.427] | −0.01017 [−0.01397, −0.00646] |

*Table 100. Both E6 runs copied 32 units from each NTU GRU gate. The frozen recipe updated 66 scalars. The adapted recipe additionally trained all 4,800 GRU weights and biases at a peak rate of 1e-5. The mixer stayed frozen in both.* [Frozen settings](result/E6/opt5/contrast-soft-mix20/run_info.json) · [Adapted settings](result/E6/opt5/contrast-soft-mix20-gru32/run_info.json)

**The project’s 0.30 pp tolerance.** E5’s mean loss was within the [planned tolerance](plan.md#opt5-readout-comparisons), but its interval allows a loss of 0.356 pp. For both E6 recipes the entire overall interval lies within ±0.30 pp. Adapting the smaller GRU improved the observed mean in all three seeds, although the interval for adaptation includes zero. Both GRU-32 recipes improved log loss over E5. These results support reducing the GRU before removing it when storage is limited.

### Initialization and inference checks

| Configuration | Before training (%) | Normal (%) | Gates off (%) | Extra stem slices off (%) | Δ unseen vs initialization (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [E5](result/E5/opt5/diagnostics/comparison.csv) | 60.071 | 60.195 | 60.183 | 60.100 | +0.337 |
| [E6 frozen](result/E6/opt5/diagnostics/comparison.csv) | 60.293 | 60.316 | 60.330 | 60.297 | +0.165 |
| [E6 adapted](result/E6/opt5/diagnostics/comparison.csv) | 60.293 | 60.337 | 60.341 | 60.297 | +0.168 |
| [E8](result/E8/opt5/diagnostics/comparison.csv) | 60.071 | 60.195 | — | — | +0.296 |

*Table 101. Each zero-update score uses the initialized architecture. Other columns average three seeds. Disabling the three learned gates or two extra input slices reuses each fit’s remaining weights. E8 used NTU’s original ConvTs and recorded only the zero-update and normal conditions.*

Before training, E5 and E8 produced byte-identical prediction files. Their shared direct mean started **0.290 pp below** the E4 zero-update control (60.360%). Each regained 0.124 pp on average. E6 already retained 60.293% before tuning. The benefit of keeping some recurrence was visible at initialization.

For E5, enabling the learned residual gates changed overall accuracy by **+0.011 pp** [−0.040, +0.065] and unseen accuracy by **+0.074 pp** [−0.013, +0.166]. The overall gate effects were −0.015 pp for frozen E6 and −0.004 pp for adapted E6. All three intervals include zero. In E5 the extra stem slices contributed a larger observed +0.095 pp overall, also uncertain. These tests diagnose the fitted models and do not count as independently trained alternatives.

### Storage, inference time and model choice

| Model | FP16 bytes | MMACs/clip | Train s/seed | Frontend ms | Network ms | Total ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [E2](result/E2/opt5/contrast-mix20/seed_17/timing.json) | 116,594 | 11.967 | 22.53 | 0.331 | 1.084 | 1.447 | 1.471 |
| [E8](result/E8/opt5/contrast-mix20/seed_17/timing.json) | 85,104 | 11.526 | 22.46 | 0.315 | 0.919 | 1.262 | 1.288 |
| [E4](result/E4/opt5/contrast-soft-mix20/seed_17/timing.json) | 125,924 | 13.968 | 59.98 | 0.335 | 1.807 | 2.177 | 2.202 |
| [E5](result/E5/opt5/contrast-soft-mix20/seed_17/timing.json) | 94,434 | 13.527 | 63.97 | 0.329 | 1.646 | 2.010 | 2.033 |
| [E6 frozen](result/E6/opt5/contrast-soft-mix20/seed_17/timing.json) | 104,036 | 13.662 | 59.77 | 0.338 | 1.803 | 2.177 | 2.202 |
| [E6 adapted](result/E6/opt5/contrast-soft-mix20-gru32/seed_17/timing.json) | 104,036 | 13.662 | 60.30 | 0.337 | 1.796 | 2.168 | 2.193 |

*Table 102. Training time sums epoch durations per seed. L40S timings average three batch-one medians or p95s, with 30 warm-ups and 200 timed clips per export. Total time includes transfer and preprocessing. E2 and E4 ran on host gl052, the follow-ups on gl018. Small differences can reflect host or run variation. Links show representative timing records.*

- **Highest mean accuracy.** E4 retained the best observed score. Removing recurrence in E5 saved 31,490 bytes (25.0%), 440,832 model MACs (3.2%) and 0.167 ms per clip (7.7%) at the accuracy cost in Table 99.
- **Smaller redesigned model.** Adapted E6 saved 21,888 bytes (17.4%) and 306,432 MACs (2.2%) relative to E4. The 0.009 ms timing difference gives little evidence of a useful speedup. If the redesign is optional, matched E2 offered similar accuracy at 1.447 ms while using 12,558 more bytes than E6.
- **Smallest and fastest of these six configurations.** E8 used 9,330 fewer bytes and 2,001,216 fewer MACs than E5. Its latency was 0.747 ms lower (37.2%) with essentially the same mean accuracy.

The three follow-up batches took **28.57 minutes** in total, including 10.52 minutes for training and export. [E5](result/E5/opt5/training_timing.json) took 9.30 minutes, [E6](result/E6/opt5/training_timing.json) 14.42 minutes for both recipes and [E8](result/E8/opt5/training_timing.json) 4.85 minutes. All reused the training feature cache. The six opt5 batches together took approximately **90.11 minutes** of training, scoring and diagnostics, excluding setup, queue time and idle gaps.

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

- **Opt5 readout comparisons.** Matched 135 entries in seven ZIPs to the extracted files. Verified the same checkpoint, split and ordered filename hashes as the matched controls, 120 epoch records, group learning-rate endpoints, all 12 FP16 profiles and single-versus-batch predictions. Recomputed all 42 prediction sets against the same 29,680 clips and 146 recording locations, including per-device and per-scene accuracy and log loss. All nine half-only prediction files matched their normal exports byte for byte. Frozen tensors matched the corresponding E2 or E4 control. The E6 frozen GRU matched the gate-wise crop of GRU-64 exactly. Adaptation changed 4,690, 4,694 and 4,690 of its 4,800 FP16 values. [E5 diagnostics](result/E5/opt5/E5_opt5_diagnostics.zip) · [E6 diagnostics](result/E6/opt5/E6_opt5_diagnostics.zip) · [E8 diagnostics](result/E8/opt5/E8_opt5_diagnostics.zip)

- **Opt5.** Verified all 261 entries from 12 ZIPs against their extracted files, 255 epoch records, learning-rate endpoints, 27 FP16 profiles and the stored stem and gate weights. Recomputed overall, scene and device accuracy and log loss for all 75 prediction sets (10 E2, 28 E3, 37 E4). Matched clip identities, devices and recording locations to E0. The nine recipe records share the NTU checkpoint, class order and test split with E0, and the training split with opt4. All 27 expected identical prediction pairs matched byte for byte. [E2 diagnostics](result/E2/opt5/E2_opt5_diagnostics.zip) · [E3 diagnostics](result/E3/opt5/E3_opt5_diagnostics.zip) · [E4 diagnostics](result/E4/opt5/E4_opt5_diagnostics.zip)

- For opt4, all 261 entries in 12 ZIPs matched their extracted files. Verified 270 epoch records, learning-rate endpoints and 27 FP16 profiles. Checked the opposite-sign stem slices, frozen long-window weights and gates in the exported tensors. Recomputed accuracy and log loss for the 10 E2, 28 E3 and 37 E4 prediction sets. All 21 expected identical prediction-file pairs matched byte for byte. [E2 diagnostics](result/E2/opt4/E2_opt4_diagnostics.zip) · [E3 diagnostics](result/E3/opt4/E3_opt4_diagnostics.zip) · [E4 diagnostics](result/E4/opt4/E4_opt4_diagnostics.zip)

- For E3 redesign, verified all 93 entries in four ZIPs against their extracted files. Checked 120 training epochs, the nine frozen FP16 exports outside their allowed gates, the 3/5/5-tap initialization, profiles and timing. Recomputed scene, device, overall and unseen scores and log loss for all 28 prediction files. All nine gates-off checks matched zero update and all six half-only checks on the restricted fits matched normal inference. The zero-update file matched the E4 opt3 initialization exactly. [Diagnostics](result/E3/redesign/final/E3_redesign_final_diagnostics.zip) · [All gates](result/E3/redesign/final/all10/E3_redesign_final_all10_analysis.zip) · [Half, ten epochs](result/E3/redesign/final/half10/E3_redesign_final_half10_analysis.zip) · [Half, twenty epochs](result/E3/redesign/final/half20/E3_redesign_final_half20_analysis.zip)

- For opt3, matched all 225 ZIP entries across 12 archives to their extracted files (E2 57, E4 93, E7 75). Recomputed macro accuracy, scene and device scores and log loss for 51 prediction files on the same ordered clips. Checked the 27 FP16 exports, frozen model entries against opt2, 390 epoch records, LR endpoints, timing and complexity. Verified E2’s tied stem signs, E4’s disabled gates, E7’s rounded mixer coefficients and all nine direct-mean bypasses. E2 and E4 zero-update files matched one another byte for byte. Their predicted labels matched E0 on all 29,680 clips, with a small log-loss difference in unrounded probabilities. [E2 diagnostics](result/E2/opt3/E2_opt3_diagnostics.zip) · [E4 diagnostics](result/E4/opt3/E4_opt3_diagnostics.zip) · [E7 diagnostics](result/E7/opt3/E7_opt3_diagnostics.zip)

- For E8 opt2, matched all 57 files in four ZIPs to their extracted copies. Verified 150 epochs, learning-rate schedules, complexity and timing. All nine exports preserved the long-window slice and the other 94 state entries from E7’s standalone model. Checked the three E2–E8 recipe pairs for matching settings and recomputed overall, scene and device metrics for the 29,680 clips at 146 recording locations. The E8 zero-update and E7 direct-mean prediction files were identical. [Diagnostics](result/E8/opt2/E8_opt2_diagnostics.zip) · [Tiny-lr](result/E8/opt2/tiny-lr/E8_opt2_tiny-lr_analysis.zip) · [Micro10](result/E8/opt2/micro10/E8_opt2_micro10_analysis.zip) · [No MixStyle](result/E8/opt2/micro-no-mixstyle/E8_opt2_micro-no-mixstyle_analysis.zip)

- For E7 opt2, matched all 73 files in four ZIPs to the extracted results. Checked 180 epochs, learning-rate schedules, FP16 gates, mixer coefficients, complexity and timing. The 95 standalone state entries matched all nine trained exports. Recomputed scene, device and overall metrics on 29,680 clips at 146 locations for the nine fits and three controls. All nine bypass files were identical and matched the standalone labels and true-class probabilities. [Diagnostics](result/E7/opt2/E7_opt2_diagnostics.zip) · [Small-micro](result/E7/opt2/small-micro/E7_opt2_small-micro_analysis.zip) · [Tiny-mixer](result/E7/opt2/tiny-mixer/E7_opt2_tiny-mixer_analysis.zip) · [Tiny-micro](result/E7/opt2/tiny-micro/E7_opt2_tiny-micro_analysis.zip)

- For E4 opt2, matched all 93 files in four ZIPs against the extracted results. Verified all 180 epochs, both learning-rate schedules, FP16 parameter counts and gate values. The long-window slice and 171 other state entries matched the frozen opt1 control. Verified the source checkpoint hashes and gate settings for all 18 post-training checks. Recomputed overall, per-scene and per-device metrics for the nine normal exports, 18 gate checks and the E0-equivalent initialization on 29,680 clips at 146 locations. [Diagnostics](result/E4/opt2/E4_opt2_diagnostics.zip) · [Micro-both](result/E4/opt2/micro-both/E4_opt2_micro-both_analysis.zip) · [Micro-stem](result/E4/opt2/micro-stem/E4_opt2_micro-stem_analysis.zip) · [Micro-gates](result/E4/opt2/micro-gates/E4_opt2_micro-gates_analysis.zip)

- For E2 opt2, matched all 57 entries in four ZIPs to their extracted files. Verified the nine fits, 150 epochs, learning-rate endpoints and inference profiles. Both new stem slices contained learned weights in every FP16 export. The long-window slice and all 99 other state entries matched the frozen E2 opt1 control. Recomputed scene, device and overall metrics on 29,680 clips across 146 recording locations. The zero-update and E0 prediction files were identical. [Diagnostics](result/E2/opt2/E2_opt2_diagnostics.zip) · [Tiny-lr](result/E2/opt2/tiny-lr/E2_opt2_tiny-lr_analysis.zip) · [Micro10](result/E2/opt2/micro10/E2_opt2_micro10_analysis.zip) · [No MixStyle](result/E2/opt2/micro-no-mixstyle/E2_opt2_micro-no-mixstyle_analysis.zip)

- For E7 opt1, matched all 63 files in the three analysis ZIPs against the extracted results. Checked all 180 epochs, FP16 parameter counts, gate values and mixer coefficients. Across all nine exports, the 95 inherited tensors outside the hierarchy and mixer matched the previous frozen E7 control. Recomputed per-scene, per-device and overall scores and paired all nine prediction sets with their direct means on 29,680 clips at 146 locations. [Micro-lr archive](result/E7/opt1/micro-lr/E7_opt1_micro-lr_analysis.zip) · [Adaptive archive](result/E7/opt1/adaptive-mixer/E7_opt1_adaptive-mixer_analysis.zip) · [Small-mixer archive](result/E7/opt1/small-mixer/E7_opt1_small-mixer_analysis.zip)

- For E4 and E8 opt1, matched all 108 archived files in six analysis ZIPs against the extracted files. Verified all 360 epochs, learning-rate groups, model profiles and FP16 tensor layouts. Recomputed predictions from the saved class probabilities and checked overall, seen, unseen and per-device metrics against the exported scores. Aligned 18 new prediction sets, 21 earlier fitted controls and E0 across 29,680 clips from 146 locations. The frozen tensors matched their E2 stem-only counterparts, including the copied coarse paths in E4 `gate-only`. All 81 learned E4 gates matched the final histories after FP16 rounding. [E4 archive](result/E4/opt1/gate-only/E4_opt1_gate-only_analysis.zip) · [E8 archive](result/E8/opt1/micro-lr/E8_opt1_micro-lr_analysis.zip)

- For E2 opt1, verified all 90 files inside five analysis ZIPs from the three new recipes and the stem-only and full E2 `lower-lr` controls. Matched 15 fitted prediction sets plus E0 on all 29,680 clips at 146 locations. Recomputed the scores, per-device and per-scene changes, and paired intervals. Checked all 150 new epochs, the learning-rate schedules, and the FP16 exports. Both new slices were nonzero in every fit. The inherited tensors, including the long-window stem slice and BatchNorm buffers, matched the frozen control in all nine exports. [Micro-lr archive](result/E2/opt1/micro-lr/E2_opt1_micro-lr_analysis.zip) · [Short10 archive](result/E2/opt1/short10/E2_opt1_short10_analysis.zip) · [Light-mask archive](result/E2/opt1/light-mask/E2_opt1_light-mask_analysis.zip)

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
[limits]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information#system-complexity-limitations
[model-size]: https://github.com/CPJKU/dcase2025_task1_inference/blob/master/complexity.py#L8-L52
[feature-loader]: https://github.com/CPJKU/dcase2025_task1_inference/blob/master/Schmid_CPJKU_task1/Schmid_CPJKU_task1_1.py#L180-L224
[inference-check]: https://github.com/CPJKU/dcase2025_task1_inference/blob/master/test_complexity.py#L24-L36
[task-paper]: https://arxiv.org/abs/2505.01747
[leaderboard]: https://dcase.community/challenge2025/task-low-complexity-acoustic-scene-classification-with-device-information-results
[tau]: https://zenodo.org/records/6337421
[ntu-paper]: https://dcase.community/documents/challenge2025/technical_reports/DCASE2023_TAN_72_t1.pdf
[ntu]: https://github.com/joesephgit/DCASE2025
[ntu-training]: https://github.com/joesephgit/DCASE2025/blob/4c7f3ca525a4c09bf23660719721a196a1d0bf23/train_base_dcase_2025.py
[ntu-revision]: https://github.com/joesephgit/DCASE2025/tree/4c7f3ca525a4c09bf23660719721a196a1d0bf23
[multires]: https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Schindler_153.pdf
[pyramid]: https://doi.org/10.1038/s41598-026-50487-1
