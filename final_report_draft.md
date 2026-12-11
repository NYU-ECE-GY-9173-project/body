# Multi-resolution inputs, ConvT blocks, and readouts for low-complexity acoustic scene classification

**CS-GY 6933 Machine Listening** · **Final report evidence draft**

**Team members** · [Member 1] · [Member 2] · [Member 3]  
**Implementation** · [Project GitHub repository](https://github.com/NYU-ECE-GY-9173-project/body)

> Working material for the team's own write-up. The analysis covers E0–E8 from the supplied result folders. The submitted PDF must use the team's own words, list all members and link to the repository, and fit within eight pages including references. Use 12-point type and single or 1.15 line spacing, with numbered, bold section titles and double spacing at the titles. [Final Project Guide](Final%20Project%20Guide.pdf)

## 1. Introduction

- **Task.** Predict one of ten acoustic scene labels from a one-second recording. Different recording devices change the sound distribution, and the development-test split includes simulated devices absent during training. Each experiment uses one model across devices. We use device IDs to group the evaluation results. The limits are 128,000 parameter bytes and 30 million model MACs per clip. [DCASE Task 1 description and rules][task]
- **Official baseline.** The organizers' simplified CP-Mobile CNN reports 50.72% development-test macro accuracy for the general model and 51.89% for device-specific adaptation. Its FP16 model uses 122,296 parameter bytes and 29.42 million MACs. These are published context. [DCASE baseline][baseline]
- **Architecture under study.** SNTL-NTU's second-ranked submission uses an 8,192-sample log-mel frontend, factorized ConvT layers with grouped convolution and squeeze-and-excitation, and a readout that mixes a direct mean with a GRU-64 branch. NTU reports 60.35% on development-test in the release README and 60.36% for PM1 in its technical report. The submission's 59.94% and the winning system's 61.47% are on the separate official evaluation set. The NTU report describes its 25% training split, MicIRP device impulse response augmentation, and training without knowledge distillation. [NTU technical report][ntu-paper] · [NTU release][ntu] · [Official leaderboard][leaderboard]
- **Research questions.** Can three aligned window lengths or a four-lane ConvT replacement improve the model after matched fine-tuning? Can a smaller GRU, a frequency hierarchy or the direct mean retain accuracy at lower inference cost? E1 measures the effect of the fine-tuning recipe on the original architecture.

## 2. Approach

### 2.1 Three aligned log-mel windows (E2, E4–E6 and E8)

- **Motivation.** Short windows preserve the timing of brief cues, and longer windows improve frequency resolution for sustained sounds. Schindler et al. used separate CNNs for temporal resolutions. Our change stacks three aligned maps before the first shared convolution, which makes the channel interaction learnable in a compact warm-started network. [Multi-temporal resolution prior work][multires] · [E2 implementation](backup/E2_three_window_input.ipynb)
- **Feature construction.** Use periodic Hann windows with lengths $L \in \{2048,4096,8192\}$ (46, 93 and 186 ms at 44.1 kHz). Center each window in the 8,192-sample FFT, reflect-pad clips at their boundaries and use the same 1,364-sample hop. These settings give 33 aligned frames and the same frequency grid for each map. Use the released 256-band mel filter bank $M$ and the released long-window coefficients.
- **Equation.** For frame $t$, mel band $m$, and STFT $S_L$ using window length $L$,

  $$
  Z_L(m,t) = \ln\!\left(\frac{8192}{L}\sum_{k=0}^{4096} M(k,m)\left|S_L(k,t)\right|^2 + 10^{-5}\right).
  $$

  The factor $8192/L$ compensates for window energy before the log. Its value for the longest window is one.
- **Joint stem and initialization.** Form $[B,3,256,33]$ with input channels ordered short, medium and long. Change the first dense $3 \times 3$ convolution from one to three input channels and keep its seven outputs. Copy the NTU weights to the long-window slice, initialize the short and medium slices to zero, and retain the stem BatchNorm. E2's saved initialization check reports a maximum logit difference of 0.0 on two clips versus the release fed its original long-window map. The change adds 126 weights and 1,064,448 model MACs at the input stem. [E2 initialization check](result/E2/init_checks.json)

![E2 input stack, joint convolution and the released NTU backbone and readout.](figures/experiment-e2.png)

### 2.2 Four-lane ConvT hierarchy (E3–E6)

- **Motivation.** Average pooling gives the coarse lanes wider context, and max pooling preserves local peaks across small time-frequency shifts. Pyramid pooling has prior applications in acoustic scene CNNs. Our design replaces three specific factorized ConvT pairs in the released NTU checkpoint and fuses aligned feature maps within each block. [Jiang et al.][pyramid] · [E3 implementation](backup/E3_convt_hierarchy.ipynb)
- **Four lanes after the existing pointwise projection.** The depthwise-grouped pair uses a $(3,1)$ convolution followed by a $(1,3)$ convolution, each with BatchNorm. The first convolution has stride 1. The second keeps the original block stride s, which is 1 in the first block and 2 in each parallel block.

| Lane | Operations |
|---|---|
| Full resolution | Grouped pair at the original resolution |
| Half resolution | Average pool with kernel and stride 2, grouped pair, nearest resize to the full lane's exact output size |
| Quarter resolution | Average pool with kernel and stride 4, grouped pair, nearest resize to the full lane's exact output size |
| Max pool | $3 \times 3$ max pool with padding 1 and stride s, then repeat each output channel twice |

- **Channel alignment.** The grouped pairs expand C to 2C while max pooling preserves C. Repeating each pooled channel makes the elementwise sum possible without trainable weights in the max-pool lane. The first projection sends 12 channels to a 24-channel fused output. The two parallel projections each send 36 channels to a 72-channel output. Average pooling uses ceiling mode, and resizing matches the odd time dimension exactly.
- **Fusion and initialization.** For the four aligned lane outputs $Y_i$ and four learned gate logits $g_i$, use $Y=\sum_{i=0}^{3} \operatorname{softmax}(g)_i Y_i$ and then the original SiLU. Initialize the four weights at $[0.97, 0.01, 0.01, 0.01]$. Copy the first ConvT's three-tap kernels and BatchNorm state into each convolutional lane. For the two parallel blocks, center-crop the five-tap kernels to three taps and copy BatchNorm state. Keep the existing pointwise projections, first-block shuffle, SE, pooling between blocks and deeper CNN tail.

![Three grouped-convolution lanes and one max-pool lane feeding a learned weighted sum.](figures/convt-hierarchy.png)

### 2.3 Readout ablations (E5–E8)

E5 uses E4's three-window input, widened stem and three ConvT hierarchies. The CNN tail averages over time to produce a $[B,28,16]$ profile $z$. E5 removes the 64-unit GRU and learned mixer, averages $z$ over its 16 frequency positions, and passes the resulting 28 values through the inherited SiLU and classifier. Compare E5 with E4 to measure the accuracy and cost of replacing the recurrent readout within the combined model. [E5 notebook](E5_hierarchy_mean_only.ipynb) · [Original experiment plan](plan.md)

E6 keeps the same frontend and ConvTs and reduces E4's GRU hidden size from 64 to 32. The GRU still reads 28 channel positions with 16 frequency values per position. In each of the reset, update and candidate gates, copy the first 32 checkpoint rows and, for the recurrent weights, the first 32 columns. Keep the direct mean, learned mixer, dropout and classifier. E6 versus E4 tests this width reduction. E6 versus E5 tests adding the smaller recurrent branch and mixer to the mean-only readout. [E6 notebook](E6_hierarchy_gru32.ipynb)

**E7 frequency hierarchy.** E1's GRU reads the 28 channel positions sequentially, with 16 frequency values at each step. E7 reads the same profile $z$ as 28 channels with 16 frequency positions. Use a $1 \times 1$ channel projection, depthwise three-tap filters at 16, 8 and 4 frequency positions, and a fourth width-three max-pool lane. The coarse lanes use average pooling before filtering and nearest-neighbor resizing before the four-way weighted sum. Initialize the projection and filters as identities and assign 0.97 to the full lane. After branch dropout and frequency averaging, the inherited scalar $\alpha$ (`param3`) mixes the direct mean $d$ with the new branch $h$ as $\alpha d + (1-\alpha)h$. E7 and E1 use the same single-window frontend and original ConvTs. [E7 notebook](E7_frequency_hierarchy.ipynb)

![The original NTU backbone passes a channel–frequency profile to a direct mean and a four-lane frequency hierarchy.](figures/experiment-e7.png)

**E8 direct mean.** Use E2's three-window frontend, widened stem and original ConvTs with E5's mean-only readout. Remove the GRU and mixer, and pass the frequency mean to the inherited classifier. Comparing E8 with E2 and E5 with E4 tests the readout change under the original and four-lane ConvTs with the same three-window input. [E8 notebook](E8_three_windows_mean_only.ipynb)

## 3. Methods

### 3.1 Dataset and metrics

The 2025 task reuses the 25% train split and test split of DCASE 2024 Task 1 from TAU Urban Acoustic Scenes 2022 Mobile. The 64,580 selected clips are one-second mono PCM at 44.1 kHz and 24 bits, from ten cities and nine devices. Scene labels are airport, bus, metro, metro station, park, public square, shopping mall, pedestrian street, street traffic and tram. [TAU development dataset][tau] · [Official splits][splits]

| Split | Clips | Duration | Device coverage |
|---|---:|---:|---|
| Development-train | 34,900 | 9 h 41 min 40 s | A–C and S1–S3. Device A supplies 25,520 clips (73.1%). |
| Development-test | 29,680 | 8 h 14 min 40 s | 19,780 from seen devices A–C and S1–S3. 9,900 from unseen simulated devices S4–S6. |
| Total used | 64,580 | 17 h 56 min 20 s | 10 scene classes, 10 cities, 9 devices |

- **Macro accuracy** averages the ten class-wise accuracies, so every acoustic scene has equal weight. For each device subgroup, average the scene accuracies over the clips in that subgroup. The same ten scenes are represented in each subgroup.
- **Multiclass log loss** averages $-\ln p(y)$ over clips and penalizes low probability assigned to the true scene. Report overall value and seen/unseen accuracy alongside it. The project scores are from the labeled development-test split. [DCASE evaluation definition][metrics]

### 3.2 Experimental controls and success criteria

| Experiment | Input | ConvT | Purpose and fair comparison |
|---|---|---|---|
| E0 | NTU single window | Original | Evaluate the released checkpoint once and check reproduction against the published 60.35%. |
| E1 | NTU single window | Original | Fine-tune for the matched duration to measure the effect of the schedule against E0. |
| E2 | Three windows | Original | Isolate the new representation and stem against E1. |
| E3 | NTU single window | Four lanes | Isolate the ConvT replacement against E1. |
| E4 | Three windows | Four lanes | Compare the combined model with E1, followed by E2 and E3 to measure the incremental changes. |
| E5 | Three windows | Four lanes | Replace E4's GRU and mixer with the direct mean. Compare accuracy and inference cost against E4. |
| E6 | Three windows | Four lanes | Replace E4's GRU-64 with GRU-32. Compare with E4 for the width change and E5 for the mean-only reference. |
| E7 | NTU single window | Original | Replace E1's recurrent branch with a frequency hierarchy. Compare it with E1's GRU-64 branch. |
| E8 | Three windows | Original | Use the direct mean in E2. Compare E8−E2 with E5−E4 to test how the ConvTs affect the GRU-removal outcome. |

- **Warm start and fixed budget.** Start each E1–E8 run independently from `task1_1.ckpt`, apply the experiment's model changes, then create a fresh optimizer. Fine-tune all trainable weights with scene-label cross-entropy on the 34,900 official training clips. Twenty epochs at batch size 128 give 273 steps per epoch and 5,460 per seed. Full-model fine-tuning lets the inherited weights adapt to the new features under the same policy across conditions. [E1 notebook](E1_finetune_NTU.ipynb) · [E4 notebook](backup/E4_three_windows_and_hierarchy.ipynb)
- **Update size and precision.** Use AdamW with small decoupled weight decay ($10^{-4}$), one epoch of linear warm-up to $3\times10^{-4}$, and cosine decay to $3\times10^{-5}$. The lower peak rate and gradual warm-up are intended to limit abrupt changes to inherited weights while the new layers begin adapting. Use BF16 autocast for training, with FP32 GRU operations in E1–E4 and E6. Scoring and latency benchmarks use the FP16 exports. [Saved E1 settings](result/E1/run_info.json) · [Saved E7 settings](result/E7/run_info.json) · [Saved E8 settings](result/E8/run_info.json)
- **Augmentation.** Retain NTU's 48-bin frequency-mask setting and Freq-MixStyle defaults (probability 0.4 and Beta parameter 0.3) to expose the models to spectral variation. Apply frequency masking on mel power with width sampled from 0 to 47 bins, then take the log and apply Freq-MixStyle. For E2, E4–E6 and E8, share the mask, pairing and coefficient across windows of the same clip, and compute normalization statistics per window. The fine-tuning recipe uses TAU clips directly. MicIRP contributes through the inherited checkpoint only. [NTU training script][ntu-training]
- **Paired runs and pre-run criteria.** Repeat for seeds 17, 29 and 43 with matched seed-specific clip order. Score the final FP16 export from each seed to keep development-test out of our checkpoint selection. The accuracy targets were +0.5 pp over E1 for E2–E4, within 0.30 pp of E4 for E5 and E6, and within 0.30 pp of E1 for E7. The readout targets also called for comparable unseen-device accuracy. E2, E4–E6 and E8 use Hann-energy scaling. All new hierarchies start with a 0.97 full-resolution weight. [Original experiment plan](plan.md)
- **Paired uncertainty.** Align the CSVs by clip, true class, device and recording location. Average paired score differences over the matched seeds, using the single E0 prediction set as the reference in E1 versus E0. Use NumPy's default random generator with seed 2026 to draw 10,000 bootstrap replicates. Visit scenes in checkpoint class order and draw from sorted recording-location IDs with replacement within each scene. Retain clips and their device identities together and use the same draw across models and seeds. Recompute class macro accuracy and take the 2.5th and 97.5th percentiles. This estimates test-location uncertainty conditional on the fitted seeds. Report the three-seed spread separately.

### 3.3 How our fine-tuning differs from NTU's original training

| Setting | NTU's published training or released script | Our E1–E8 fine-tuning |
| --- | --- | --- |
| Starting point | Original training produced the released checkpoint | Start each run from that checkpoint with a fresh optimizer |
| Duration and batch size | 150 epochs, batch size 256 | 20 epochs, batch size 128 |
| Optimizer | Adam | AdamW with weight decay $10^{-4}$ |
| Learning rate | Cosine with warm-up. Script defaults are a $2\times10^{-3}$ learning rate and 20 warm-up steps. | One warm-up epoch to $3\times10^{-4}$, then cosine decay to $3\times10^{-5}$ |
| Data and augmentation | Official 25% split, frequency masking, Freq-MixStyle and MicIRP device impulse responses | Same official split, frequency masking and Freq-MixStyle in fine-tuning |
| Checkpoint selection | Released script selects the best validation accuracy using the development-test loader for validation. | Evaluate the fixed final epoch on development-test. |

NTU's report gives the epoch count, batch size and optimizer. The learning rate and warm-up listed for NTU are defaults in its public training script. [NTU technical report][ntu-paper] · [Released training script][ntu-training]

**What E0 controls.** E0 evaluates the released model on the same development-test clips with zero local training steps. E1 applies our entire post-training recipe to those weights on the released architecture. E1−E0 measures the recipe's net effect on this checkpoint. The original and local schedules, augmentation and checkpoint selection differ, so the contribution of each choice remains unresolved. Comparisons among E1–E8 use the common fine-tuning schedule. E7−E1, E8−E2, E5−E4 and E6−E4 each match the frontend and the ConvT architecture to study readout changes. [E0 run information](result/E0/run_info.json) · [E1 run information](result/E1/run_info.json)

## 4. Results and discussion

### 4.1 Accuracy, log loss and device transfer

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

*Table 1. Overall macro accuracy is mean ± sample SD across three fine-tuned seeds. E0 is a single evaluation. Subgroup accuracies and log loss are means.* E0's **60.36%** matches PM1's technical-report result to two decimals. E8 has the highest fine-tuned mean at **59.51%**, with a small and uncertain advantage over E2. [E0 scores](result/E0/metrics.json) · [E2 summary](result/E2/summary.json) · [E7 summary](result/E7/summary.json) · [E8 summary](result/E8/summary.json)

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

- **E1 versus E0.** Applying the project recipe to the unchanged model lowers macro accuracy by **1.01 pp** and increases log loss by **0.0270**. The decline is larger on unseen devices (−1.21 pp) than on seen devices (−0.90 pp). This is the net result of the full recipe in Section 3.3. A training-location holdout can compare shorter schedules, smaller learning rates or changes to the augmentation policy one at a time.
- **E2 versus E1.** The mean change is **+0.11 pp**, with a paired interval of **[−0.08, +0.31] pp**. The gain is below the +0.5 pp target and two of the three seeds decline. Seen devices gain 0.19 pp and unseen devices change by −0.04 pp. Airport (+1.68 pp), tram (+1.54 pp), and pedestrian street (+1.23 pp) improve, while shopping mall (−2.42 pp) and bus (−1.49 pp) decline. Mean stem weight norms across seeds are 0.131, 0.146 and 2.195 for the short, medium and long maps, respectively. The small short- and medium-window weights motivate a scale ablation to test their contribution to predictions.
- **E3 versus E1.** The hierarchy lowers macro accuracy by **1.44 pp** and increases log loss by **0.0305**. The seen and unseen declines are 1.40 and 1.54 pp. Device S6 drops from 52.42% to 48.46%. Public square (−5.77 pp) and pedestrian street (−3.03 pp) are the largest class losses. Shopping mall improves by 1.90 pp. After training, the full-resolution gate still carries about 96.2–97.1% of the fusion weight, and the mean first-epoch training loss is about 1.47 versus 0.89 in E1. These results point to two separate follow-up tests: preserve the full lane's five-tap kernels to measure the impact of cropping, and vary the gate initialization to test whether the coarse lanes can contribute more. The current experiment changes the kernels and introduces new lanes together.
- **E4 versus E2 and E3.** Three windows recover **0.24 pp** when added to the hierarchy (E4−E3). This is mainly a seen-device gain (+0.34 pp versus +0.05 pp unseen). The combined model still trails the three-window model by **1.31 pp** and E1 by **1.20 pp**. The two-factor interaction, $(E4-E3)-(E2-E1)$, is **+0.13 pp** with a 95% interval of **[−0.11, +0.38] pp**. The observed partial recovery falls short of the planned improvement and gives limited evidence of a combined benefit.
- **E5 versus E4.** The mean-only head reaches **57.80%** macro accuracy. It drops **0.35 pp** overall, with a 95% paired interval of **[−0.58, −0.13] pp**, and log loss rises by **0.0141**. All three seeds decline. The mean drop is slightly larger than the planned 0.30 pp tolerance, and the interval spans that threshold. Unseen devices lose **0.72 pp** (95% interval **[−1.08, −0.37] pp**), including 0.98 pp on S5. Street pedestrian improves by 2.47 pp and airport declines by 2.95 pp. This comparison measures removal of both the GRU and its mixer within the combined three-window hierarchy model.

### 4.2 Measured complexity and latency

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

*Table 4. Measured on one NVIDIA H200 using PyTorch 2.7.1 with CUDA 11.8. Training time is the sum of 20 epoch-loop times per seed. Development-test wall time includes reading WAVs, feature computation and inference with batch size 128. The batch-one benchmark uses 30 warm-up clips and 200 timed clips selected with the same seed. It starts from an in-memory waveform and includes host-to-device transfer. Medians and p95 values are averages of the per-seed statistics for E1–E8.* [E1 benchmark](E1_finetune_NTU.ipynb) · [E7 timing](result/E7/seed_17/timing.json) · [E8 timing](result/E8/seed_17/timing.json)

- **Practical cost.** Compared with E1, the single-clip median latency rises about 19% for E2, 65% for E3 and 77% for E4. The three-window models spend more time in the frontend. E3–E6 spend more time in the network, which includes the extra convolution, pooling and resize kernels. Compared with E4, E5 reduces single-clip median latency from 3.018 to 2.808 ms (7.0%) and network median latency from 2.466 to 2.258 ms. The bulk evaluation times include shared-filesystem I/O and depend on cache state.
- **Training budget.** E1–E8 take roughly 2.5–3.6 minutes per seed for the epoch loops on this H200, plus cache setup, export, scoring and profiling. The epoch-loop totals across 24 fine-tunes add to 73.4 minutes. The A100 ranges in the proposal are planning estimates.

### 4.3 GRU-32 trade-off (E6 versus E4 and E5)

| Pair | Macro acc. Δ [95% CI] (pp) | Parameters Δ | FP16 storage Δ | Model MACs Δ per clip | Single-clip median Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E6 − E4 (GRU-64) | −0.086 [−0.197, +0.023] | −10,944 | −21,888 B (−17.9%) | −306,432 (−2.3%) | −0.087 ms (−2.9%) |
| E6 − E5 (mean only) | +0.265 [+0.005, +0.528] | +4,801 | +9,602 B (+10.6%) | +134,400 (+1.0%) | +0.123 ms (+4.4%) |

*Table 5. Differences use unrounded three-seed means. Percent changes use E4 or E5 as the reference. Accuracy intervals reflect test-location uncertainty conditional on the fitted seeds.*

- **Accuracy.** E6 trails E4 in all three matched seeds, with a mean drop within the planned 0.30 pp tolerance and essentially stable unseen-device accuracy (54.34% versus 54.31%). The overall interval includes zero. E6 improves over E5 in all three seeds. Most of the gain comes from unseen devices (+0.75 pp, 95% CI [+0.37, +1.14] pp). Overall log loss is 1.1694 for E6, close to E4's 1.1681 and lower than E5's 1.1822. [E4 summary](result/E4/summary.json) · [E5 summary](result/E5/summary.json) · [E6 summary](result/E6/summary.json)
- **Parameter and MAC savings.** The GRU has $3H(16+H+2)$ parameters, including both bias vectors. Reducing $H$ from 64 to 32 cuts it from 15,744 to 4,800 parameters. Under the profiler's convention, the 28 recurrent steps account for the 306,432-MAC reduction from E4. E6 adds 4,800 recurrent parameters and one mixer parameter to E5. [Measured E6 complexity](result/E6/seed_17/complexity.json)
- **Latency.** E6's 2.931 ms waveform-to-logits median is between E4's 3.018 ms and E5's 2.808 ms. Network medians follow the same order (2.402, 2.466 and 2.258 ms, respectively). The three experiments share the frontend, and the small differences in frontend timing reflect run-to-run variation. These are H200 measurements. [E4 timing](result/E4/seed_17/timing.json) · [E5 timing](result/E5/seed_17/timing.json) · [E6 timing](result/E6/seed_17/timing.json)

### 4.4 Frequency hierarchy and mean-only readout (E7 and E8)

| Pair | Macro acc. Δ [95% CI] (pp) | Parameters Δ | FP16 storage Δ | Model MACs Δ per clip | Batch-one median Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E7 − E1 | −0.15 [−0.30, 0.00] | −14,704 | −29,408 B (−25.3%) | −424,144 (−3.9%) | +0.117 ms (+6.9%) |
| E8 − E2 | +0.04 [−0.24, +0.31] | −15,745 | −31,490 B (−27.0%) | −440,832 (−3.7%) | −0.248 ms (−12.3%) |

*Table 6. Differences use unrounded means. Percent changes use the control's value as the denominator. Accuracy intervals are paired by recording location conditional on the fitted seeds.*

- **E7 accuracy.** Macro accuracy is 59.20% versus 59.35% for E1. The mean change of −0.15 pp falls within the planned 0.30 pp tolerance. The paired interval reaches zero and the tolerance boundary. Seen devices are within 0.02 pp, while unseen devices decline by **0.42 pp** (95% CI [−0.64, −0.20] pp). S4, S5 and S6 all decline. Log loss rises by 0.0014. [E1 results](result/E1/summary.json) · [E7 results](result/E7/summary.json)
- **E7 complexity and latency.** The 1,040-parameter frequency branch replaces a 15,744-parameter GRU. E7 has **43,467 parameters, 86,934 FP16 bytes and 10,478,156 model MACs** per clip, with 41,066 bytes of storage headroom. Its batch-one waveform-to-logits median is **1.819 ms versus 1.703 ms** for E1, and network-only latency is 1.516 versus 1.424 ms. All three E7 medians are higher than their seed-matched E1 medians. Small pooling, resize and convolution operations are candidates for profiling the latency difference. [E1 timing](result/E1/seed_17/timing.json) · [E7 timing](result/E7/seed_17/timing.json) · [E7 complexity](result/E7/seed_17/complexity.json)
- **E7 branch use.** The FP16 exports set the direct-path mixer to 1.0000, 1.0010 and 1.0010 for seeds 17, 29 and 43. The resulting frequency-branch coefficients are 0 and about −0.001 for the other two seeds, and 97.1–97.2% of the hierarchy's gate weight goes to the full-resolution lane. These weights make a branch-bypass test the first priority for determining how much the hierarchy contributes. [Seed 17 export](result/E7/seed_17/model_fp16.pt) · [Seed 29 export](result/E7/seed_29/model_fp16.pt) · [Seed 43 export](result/E7/seed_43/model_fp16.pt)
- **E8 versus E2.** The mean-only model reaches 59.51%, with a small +0.04 pp overall difference and an interval spanning zero. Unseen-device accuracy changes by −0.18 pp (95% CI [−0.59, +0.20] pp), and log loss rises by 0.0063. E8 has the smallest parameter storage overall and the fastest batch-one latency of the three-window models. It takes 1.775 ms versus 2.023 ms for E2. [E2 results](result/E2/summary.json) · [E8 results](result/E8/summary.json) · [E8 timing](result/E8/seed_17/timing.json)
- **Effect of ConvT on the GRU ablation.** Removing the GRU and mixer changes macro accuracy by −0.35 pp with the four-lane ConvTs (E5−E4) and +0.04 pp with the original ConvTs (E8−E2). The difference of these changes is **−0.40 pp** (95% CI [−0.67, −0.10] pp). The penalty for using the mean alone is larger with the four-lane ConvTs under this recipe. [E4 results](result/E4/summary.json) · [E5 results](result/E5/summary.json) · [E8 results](result/E8/summary.json)

### 4.5 Late training behavior

The saved test scores use the epoch-20 exports. Mean training cross-entropy from epochs 11–15 to 16–20 falls from 0.9593 to 0.9402 for E6, from 0.8388 to 0.8256 for E7, and from 0.8338 to 0.8217 for E8. These training losses show continued fitting. The runs provide one final accuracy measurement per seed, so any accuracy gain from extending training remains unmeasured. [E6 analysis archive](result/E6/E6_analysis.zip) · [E7 analysis archive](result/E7/E7_analysis.zip) · [E8 analysis archive](result/E8/E8_analysis.zip)

## 5. Conclusion

- **Accuracy reference.** E0 leads on development-test with 60.36% macro accuracy at 116,342 parameter bytes and 10.90 M model MACs.
- **Best compact three-window candidate.** E8 reaches the highest fine-tuned mean and reduces E2's parameter storage and latency. E2 retains a small edge in unseen-device accuracy and log loss.
- **Structure trade-offs.** The four-lane ConvTs increase cost and reduce accuracy under the tested initialization. GRU-32 gives the combined model a smaller readout with a 0.09 pp average loss. The frequency hierarchy gives the lowest model MAC count, with higher H200 latency and lower unseen-device accuracy than E1.

### 5.1 Next experiments

1. **Check whether E7 needs its branch.** On the same waveform subset, score the saved E7 models with their existing readout and with the frequency branch bypassed. Compare logits, macro accuracy and log loss. Time E1, full E7 and bypassed E7 in one GPU session with alternating run order. If the bypass tracks E7, train one single-window mean-only control from NTU's checkpoint. Its projected cost is 84,852 FP16 bytes and 10.461 M model MACs.
2. **Tune the schedule on E1 and E8.** Start each pilot from NTU's checkpoint with the same seed. Hold out about 10% of the permitted training clips by recording location. NTU's original training included these clips, so the holdout measures adaptation during local fine-tuning. Compare the current peak $3\times10^{-4}$ against $10^{-4}$ at 20 epochs, with the same warm-up and end-to-peak ratio. To isolate duration, use the current schedule for the first 20 pilot epochs and continue at $3\times10^{-5}$ through epoch 40. Check holdout macro accuracy and log loss every five epochs. At the observed H200 rate, the extension costs about 2.6 training minutes per E8 seed plus evaluation. Choose a shared schedule before the full training-split runs and use development-test for final scoring.
3. **Try two windows in the mean-only model.** Keep 8,192 samples and compare adding either 2,048 or 4,096, with the single-window mean-only model and E8 as controls. E8's short, medium and long stem norms average 0.131, 0.149 and 2.195. A matched ablation can test which added window earns its cost. Two windows need 66 FFTs per clip versus 99 in E8. The projected model cost is 84,978 FP16 bytes and 10.994 M MACs. Measure the frontend and waveform-to-logits latency again.
4. **Change one structural choice at a time.** For the frequency readout, compare the single-window mean with a four-band residual. Average the 16 frequency positions in groups of four and add a learned weighted sum of those four means to each channel's global mean. The 112 new weights can start at zero, preserving the mean-only logits at initialization. If the ConvT hierarchy remains the focus, restore the original five taps in E4's two full-resolution parallel lanes and keep their coarse lanes and fusion settings. That control isolates the cropping choice.

## Evidence tables for PDF assembly

Use the detailed tables to select class, device and seed examples that support the main results within the eight-page limit.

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

- Verified all 25 prediction sets over the same 29,680 clips and 146 recording locations. Reconstructed the official test TSV from the ordered filenames and labels and reproduced its recorded SHA-256. Recomputed macro accuracy, multiclass log loss and subgroup scores from the probabilities and reproduced the saved summaries.
- Verified ZIP integrity and byte-for-byte equality for 148 archived files against the extracted results. Checked all 24 trained FP16 exports against the reported parameter counts and byte totals. The schedule, seeds, starting checkpoint and split hashes match across E1–E8. E7 exports contain the new four-lane frequency branch and inherited mixer. E8 exports have the widened stem and mean-only readout. Both experiments match their planned network costs.
- Use `result/E0/E0_analysis.zip` and the corresponding E1–E8 analysis ZIPs for predictions, timing and run settings. [E7 analysis archive](result/E7/E7_analysis.zip) · [E8 analysis archive](result/E8/E8_analysis.zip)

## References for the report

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
