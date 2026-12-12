# DCASE 2025 Task 1 experiment plan

Start from SNTL-NTU’s `task1_1.ckpt`, the shared CNN–GRU from its highest-scoring submission. Run **seven modified models (E2–E8)**, a matched fine-tuning control (E1), and a checkpoint reproduction (E0). E2 changes the input representation and retrains the widened stem. E3 replaces and retrains the learnable ConvT pairs. These are the two modifications required by the course proposal guide. E4 combines them. E5–E8 test the value of recurrence. The input windows and four-lane block follow slides 10–12 of `Task1_proposal.pptx` in the course workspace. [NTU release][ntu] · [DCASE results][results]

## Results at a glance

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

The redesign beat original E4 in all nine fits. It stayed within **0.05 pp** of full E2 on every recipe mean while using **8.0% more FP16 storage** and **16.7% more model MACs**. Use `lower-lr` to present the redesign and E2 as its simpler control. Differences use unrounded scores.

### E2 partial fine-tuning scores

Mean development-test accuracy for matched full-model and stem-only `final` runs across seeds 17, 29, and 43. [Paired E2 partFT analysis](result_analysis.md#e2-partial-fine-tuning-results)

| Recipe | Full macro (%) | PartFT macro (%) | PartFT − full macro (pp) | Full unseen (%) | PartFT unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.47 | 59.85 | +0.386 | 55.76 | 56.16 |
| `lower-lr` | **59.71** | **59.95** | +0.239 | **56.23** | **56.34** |
| `cosine40` | 59.59 | 59.93 | +0.334 | 55.76 | 56.29 |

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

Training only the hierarchy improved overall accuracy in all nine comparisons with full E7. **Bypassing the hierarchy scored higher in all nine runs** at **60.07% overall and 56.66% unseen**. The frozen CNN, direct frequency mean and classifier produced one identical set of predictions across all recipes and seeds. Standalone latency remains unmeasured.

### E8 partial fine-tuning scores

Mean development-test accuracy across seeds 17, 29 and 43. Both E8 batches and E2 partFT used serial `final` mode with three DataLoader workers. [Paired E8 partFT analysis](result_analysis.md#e8-partial-fine-tuning-results)

| Recipe | Full macro (%) | PartFT macro (%) | PartFT − full macro (pp) | Full unseen (%) | PartFT unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 59.51 | 59.79 | +0.285 | 55.58 | 55.97 |
| `lower-lr` | **59.72** | 59.84 | +0.120 | **55.99** | 56.06 |
| `cosine40` | 59.41 | **59.85** | +0.438 | 55.38 | **56.08** |

E2 led the five trained partFT variants (E2, E3, E4, E7 and E8) in macro accuracy under every recipe. E8 partFT stayed within **0.12 pp** of E2 partFT while using **27.0% less FP16 storage**. With `lower-lr`, E8 partFT gave up just **0.011 pp** versus its own `cosine40` score in half the training time per seed.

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

![Original log-mel and stem feed the new four-lane hierarchy in all three ConvTs. The readout keeps the GRU-64.](figures/experiment-e3.png)

![E3 replaces the grouped pairs in all three NTU ConvTs with four-lane modules. The diagram shows the exact pooled, convolved and aligned sizes in each lane.](figures/experiment-e3-details.png)

- **Input and model.** NTU’s single-window log-mel and original stem. Put the four-lane hierarchy in all three ConvTs and keep GRU-64.
- **Checkpoint.** Reuse the pointwise projections and surrounding network. Copy or crop the checkpoint’s grouped kernels and copy BatchNorm as described above. E3 partFT updates the replacement lanes and gates. The archived full-model notebook fine-tunes the entire network.
- **Expected performance.** Pooled lanes can improve recognition when a cue spans a larger region. Cropping the late kernels may reduce the value of the pretrained filters. Expect a modest change around E1 and use **+0.5 pp** as the improvement target.
- **Time on A100.** **0.9–2.4 h per seed**.

### E4 · Three-window input and ConvT hierarchy

![Three stacked windows enter a joint convolution. All three ConvTs use the four-lane hierarchy. The head keeps GRU-64.](figures/experiment-e4.png)

![E4 combines the three-channel input and widened stem with the four-lane ConvT replacements. The diagram traces the branch sizes through the retained GRU-64 and classifier.](figures/experiment-e4-details.png)

- **Input and model.** Three stacked log-mel maps through the dense stem, the four-lane block in all three ConvTs, and the original GRU-64.
- **Checkpoint.** Start from the same `task1_1.ckpt` as E1. Apply the E2 stem initialization and E3 ConvT initialization. Compare full fine-tuning with jointly training only the two new stem slices and the ConvT replacement lanes and gates.
- **Expected performance.** This is the main accuracy candidate. Aim for **+0.5 pp** or more over E1. Compare E4 with **both E2 and E3** to see whether combining the changes helps.
- **Time on A100.** **1.2–3.1 h per seed**.

#### E4 redesign with zero-initialized residual gates

The [redesigned E4 notebook](E4_three_windows_and_hierarchy_redesign.ipynb) keeps the three-window stem and GRU-64. In each ConvT, the original grouped pair has coefficient 1. Two independently trained copies process the half- and quarter-resolution maps, and a third path uses max pooling. The first block retains NTU’s 3-tap kernels and the two later blocks retain both 5-tap kernels on all convolutional paths. Each output is `main + g2 × half + g4 × quarter + gMax × peak`. The nine signed gates and the new stem slices start at zero. Check the initial logits against NTU, then fine-tune all parameters. The original E4 diagrams and scores above describe the earlier softmax design.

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
- **ConvT hierarchy.** The original pairs have **2,328 parameters** including BatchNorm affine terms. Three 3-tap pairs per slot plus the gates use `3 × (312 + 2 × 720) + 12 = 5,268` parameters, a net increase of **2,940**. The convolution and BatchNorm count adds **204,096 MACs** relative to NTU. Count a further **1,105,920** for the four-term weighted sums. Average-pool arithmetic and max-pool comparisons add up to about **1.62 million scalar operations** across the three blocks. Record these and resize memory traffic separately.
- **Readout.** GRU-64 uses `3 × 64 × (16 + 64 + 2) = 15,744` parameters. GRU-32 uses **4,800**. Count the GRU parameters, including its biases under the profiler convention, at each of 28 steps. E7 adds `28² + 3 × 28 × 3 + 4 = 1,040` parameters and **16,688 MACs** for its projection, filters and gated sum.
- **Audio front end.** E1 computes 33 FFTs and its dense mel projection takes **34,611,456 MACs**. E2 adds 66 FFTs and **69,222,912 dense mel MACs**. The three dense projections alone exceed 30M if counted end to end. Each FFT bin contributes to at most two triangular mel bands. An equivalent sparse projection bounds the work by **270,402 MACs per window**, or **811,206 for all three**, plus windowing, FFT, power and log operations. Keep the model counts comparable with NTU’s feature-tensor profiling and benchmark the full pipeline before making an embedded feasibility claim. [Complexity rules][complexity] · [NTU profiling example][ntu-profile] · [Mel transform][mel]

### Benchmark each trained FP16 export

1. **Parameter storage.** Reload the export, record the input shape and parameter dtypes, and compute `sum(p.numel() * p.element_size() for p in model.parameters())`. Count all weights, biases, normalization parameters and learned gates, including zeros. Record package size and peak memory separately because fixed feature buffers and runtime activations also occupy memory.
2. **Model work.** Run the [official DCASE helper][profiler] on the reloaded network at batch size 1 with `[1, 1, 256, 33]` or `[1, 3, 256, 33]`. Use the reproduced E0 value to verify the profiling configuration. Add the weighted-sum MACs if the helper omits them (**1,105,920** for three hierarchical ConvTs and **1,792** for the frequency head). Check GRU cost against the actual sequence length of 28. Record average/max-pool work separately and recalculate the deltas and both cap checks using measured counts.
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

Search for `# TOD: CHOOSING` in Section 1 of the notebook and set the mode and recipe list before running all cells. Each seed starts from `task1_1.ckpt` with the experiment’s preset model, frontend and initialization. The recipes share cached unaugmented mel power within a training split. [E1 recipes](E1_finetune_NTU_recipe.ipynb) · [E2 full tuning](backup/E2_three_window_input_recipe.ipynb) · [E2 partFT](E2_three_window_input_partFT.ipynb) · [E3 full tuning](backup/E3_convt_hierarchy_recipe.ipynb) · [E3 partFT](E3_convt_hierarchy_partFT.ipynb) · [E4 redesign](E4_three_windows_and_hierarchy_redesign.ipynb) · [E4 full tuning](backup/E4_three_windows_and_hierarchy_recipe_fullFT.ipynb) · [E4 partFT](backup/E4_three_windows_and_hierarchy_partFT.ipynb) · [E5 recipes](E5_hierarchy_mean_only_recipe.ipynb) · [E6 recipes](E6_hierarchy_gru32_recipe.ipynb) · [E7 full tuning](backup/E7_frequency_hierarchy_recipe.ipynb) · [E7 partFT](E7_frequency_hierarchy_partFT.ipynb) · [E8 full tuning](backup/E8_three_windows_mean_only_recipe.ipynb) · [E8 partFT](E8_three_windows_mean_only_partFT.ipynb)

```python
RECIPE_MODE = "pilot"  # TOD: CHOOSING
SELECTED_RECIPES = ("reference20", "lower-lr", "cosine40")
```

| Mode | Training and scoring | Seeds |
|---|---|---|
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

**Resume.** Rerun with the same variant, mode, recipe parameters, seed list, and label. The scratch `checkpoints/` tree mirrors the result folders. Set `USE_LEGACY_RESULT_PATHS = True` to resume a previous unlabeled `single` or `final` run saved directly under the experiment or variant root. For a new run with an archived full-model E2 or E4 notebook, set `FINAL_TRIAL_LABEL` to use a dedicated trial folder.

#### Partial fine-tuning variants

E2 partFT trains the **126 new weights** in the short- and medium-window slices of the widened stem. Initialize both slices to zero. Keep the pretrained long-window weights, the inherited network parameters, and BatchNorm running statistics fixed. Training dropout and the recipe augmentations remain active. At export, merge the two learned slices into the standard E2 stem, which keeps the FP16 inference model at **116,594 parameter bytes and 11,966,748 model MACs per clip**. [E2 partFT notebook](E2_three_window_input_partFT.ipynb)

E3 partFT trains **5,268 parameters** in the three replacement ConvT modules. The replacement lanes update their BatchNorm statistics. The inherited parameters and BatchNorm statistics are frozen, including those in the original stem and ConvT pointwise projections. The FP16 inference cost is **122,222 parameter bytes and 12,212,316 model MACs per clip**. [E3 partFT notebook](E3_convt_hierarchy_partFT.ipynb)

E4 partFT trains the **126 stem weights** from E2 partFT and the **5,268 ConvT parameters** from E3 partFT, for **5,394 trainable parameters**. Its FP16 inference cost is **122,474 parameter bytes and 13,276,764 model MACs per clip**. [E4 partFT notebook](backup/E4_three_windows_and_hierarchy_partFT.ipynb)

E7 partFT trains **1,040 parameters** in the new frequency hierarchy (784 projection weights, 252 depthwise weights and four gate logits). Keep NTU’s mixer, CNN, classifier and BatchNorm running statistics fixed. The released mixer gives the frequency branch a coefficient of **0.03834** before export. E7’s FP16 inference cost remains **86,934 bytes and 10,478,156 model MACs per clip**. [E7 partFT notebook](E7_frequency_hierarchy_partFT.ipynb) · [Full E7 results](result/E7/recipe_comparison.csv)

E7 partFT compares each recipe and seed with full E7. During bulk scoring it also passes the direct frequency mean through the same frozen classifier, bypassing the mixer and hierarchy. Single-clip latency and MACs cover the normal E7 path. [Recipe comparisons](result/E7/partFT/final/recipe_comparison.csv) · [Direct-mean scores](result/E7/partFT/final/lower-lr/seed_17/metrics.json)

E8 partFT trains the **126 short- and medium-window stem weights** using E2 partFT’s initialization and freezing. It keeps E8’s mean-only readout and exports at **85,104 FP16 parameter bytes and 11,525,916 model MACs per clip**. Compare E8 partFT with E8 full tuning to measure the effect of freezing, and with E2 partFT to measure GRU removal under the same training scope. It uses up to three DataLoader workers to match the saved E8 full-model and E2 partFT runs. [E8 partFT notebook](E8_three_windows_mean_only_partFT.ipynb) · [E8 full tuning settings](result/E8/reference20/run_info.json) · [E2 partFT settings](result/E2/partFT/reference20/run_info.json)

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
