# DCASE 2025 Task 1 experiment plan

Start from SNTL-NTU’s `task1_1.ckpt`, the shared CNN–GRU from its highest-scoring submission. Run **seven modified models (E2–E8)**, a matched fine-tuning control (E1), and a checkpoint reproduction (E0). E2 changes the input representation and retrains the widened stem. E3 replaces and retrains the learnable ConvT pairs. These are the two modifications required by the course proposal guide. E4 combines them. E5–E8 test the value of recurrence. The input windows and four-lane block follow slides 10–12 of `Task1_proposal.pptx` in the course workspace. [NTU release][ntu] · [DCASE results][results]

## Results at a glance

### E3 partial fine-tuning scores

Mean development-test accuracy over seeds 17, 29, and 43. E3 partFT used serial `final` and full-model E3 used `final_paral`, both with zero DataLoader workers. [Paired E3 partFT analysis](result_analysis.md#e3-partial-fine-tuning-results)

| Recipe | Full macro (%) | PartFT macro (%) | PartFT − full macro (pp) | Full unseen (%) | PartFT unseen (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference20` | 57.96 | 55.14 | −2.819 | 54.17 | 51.73 |
| `lower-lr` | 57.06 | 52.84 | −4.225 | 53.50 | 49.57 |
| `cosine40` | **58.21** | **55.99** | −2.219 | **54.18** | **52.50** |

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
- **Checkpoint.** Start from the same `task1_1.ckpt` as E1. Apply the E2 stem initialization and E3 ConvT initialization before joint fine-tuning.
- **Expected performance.** This is the main accuracy candidate. Aim for **+0.5 pp** or more over E1. Compare E4 with **both E2 and E3** to see whether combining the changes helps.
- **Time on A100.** **1.2–3.1 h per seed**.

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
- **Checkpoint.** Reuse the original CNN, `param3` mixer and classifier. Start the new pointwise projection as identity, center-initialize each depthwise filter as identity, and use the same initial lane weights as the ConvT hierarchy. Fine-tune all weights.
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

The limits are **128,000 parameter bytes** (64,000 FP16 parameters) and **30 million MACs per one-second clip**. E1 is the cost reference. The audit reproduced its **116,342 bytes and 10,902,300 MACs** using the official helper with `torchinfo==1.8.0`. The table uses FP16 prototype parameter counts and the helper’s model MACs, plus the explicitly counted new weighted sums. The prototype checks used synthetic inputs. Measure costs again on the final exports. [Complexity rules][complexity] · [DCASE profiler][profiler] · [DCASE results][results]

| Run | Parameters | FP16 bytes | Δ bytes vs E1 | Model MACs/clip | Δ MACs vs E1 | Model limits at FP16 |
|---|---:|---:|---:|---:|---:|---|
| E0 · Released NTU | 58,171 | 116,342 | 0 | 10,902,300 | 0 | Under both |
| E1 · Fine-tuned NTU | 58,171 | 116,342 | 0 | 10,902,300 | 0 | Under both |
| E2 · Three windows | 58,297 | 116,594 | +252 | 11,966,748 | +1,064,448 | Under both |
| E3 · ConvT hierarchy | 61,111 | 122,222 | +5,880 | 12,212,316 | +1,310,016 | Under both |
| E4 · Three windows + hierarchy | 61,237 | 122,474 | +6,132 | 13,276,764 | +2,374,464 | Under both |
| E5 · E4 with mean-only head | 45,492 | 90,984 | −25,358 | 12,835,932 | +1,933,632 | Under both |
| E6 · E4 with GRU-32 | 50,293 | 100,586 | −15,756 | 12,970,332 | +2,068,032 | Under both |
| E7 · GRU replaced by frequency hierarchy | 43,467 | 86,934 | −29,408 | 10,478,156 | −424,144 | Under both |
| E8 · E2 with mean-only head | 42,552 | 85,104 | −31,238 | 11,525,916 | +623,616 | Under both |

E4 has **5,526 bytes** and **16,723,236 model MACs** of headroom before front-end work. Removing the GRU and mixer saves **31,490 bytes and 440,832 model MACs** for either E5 versus E4 or E8 versus E2. The smaller GRU in E6 saves **21,888 bytes and 306,432 model MACs** versus E4. Use FP16 for export because a dense FP32 export would exceed the storage cap for every variant.

- **Joint stem.** `7 × 2 × 3 × 3 = 126` extra weights. Multiplying by `256 × 33` output locations adds **1,064,448 MACs**.
- **ConvT hierarchy.** The original pairs have **2,328 parameters** including BatchNorm affine terms. Three 3-tap pairs per slot plus the gates use `3 × (312 + 2 × 720) + 12 = 5,268` parameters, a net increase of **2,940**. The convolution and BatchNorm count adds **204,096 MACs** relative to NTU. Count a further **1,105,920** for the four-term weighted sums. Average-pool arithmetic and max-pool comparisons add up to about **1.62 million scalar operations** across the three blocks. Record these and resize memory traffic separately.
- **Readout.** GRU-64 uses `3 × 64 × (16 + 64 + 2) = 15,744` parameters. GRU-32 uses **4,800**. Count the GRU parameters, including its biases under the profiler convention, at each of 28 steps. E7 adds `28² + 3 × 28 × 3 + 4 = 1,040` parameters and **16,688 MACs** for its projection, filters and gated sum.
- **Audio front end.** E1 computes 33 FFTs and its dense mel projection takes **34,611,456 MACs**. E2 adds 66 FFTs and **69,222,912 dense mel MACs**. The three dense projections alone exceed 30M if counted end to end. Each FFT bin contributes to at most two triangular mel bands. An equivalent sparse projection bounds the work by **270,402 MACs per window**, or **811,206 for all three**, plus windowing, FFT, power and log operations. Keep the model counts comparable with NTU’s feature-tensor profiling and benchmark the full pipeline before making an embedded feasibility claim. [Complexity rules][complexity] · [NTU profiling example][ntu-profile] · [Mel transform][mel]

### Benchmark each trained FP16 export

1. **Parameter storage.** Reload the export, record the input shape and parameter dtypes, and compute `sum(p.numel() * p.element_size() for p in model.parameters())`. Count all weights, biases, normalization parameters and learned gates, including zeros. Record package size and peak memory separately because fixed feature buffers and runtime activations also occupy memory.
2. **Model work.** Run the [official DCASE helper][profiler] on the reloaded network at batch size 1 with `[1, 1, 256, 33]` or `[1, 3, 256, 33]`. Use the reproduced E0 value to verify the profiling configuration. Add the weighted-sum MACs if the helper omits them (**1,105,920** for three hierarchical ConvTs and **1,792** for the frequency head). Check GRU cost against the actual sequence length of 28. Record average/max-pool work separately and recalculate the deltas and both cap checks using measured counts.
3. **Latency and memory.** On the same hardware, warm up with 30 single clips and measure 200 fixed one-second clips, synchronizing the GPU around timing. Report median and 95th-percentile latency from the in-memory waveform to logits, front-end time, model-only forward time and peak allocated memory. For a sparse mel path, compare features and predictions with the dense path and report which implementation was timed. A100 timing documents the project setup. An embedded timing claim requires a measurement on the target.
4. **Results table.** Report development-test accuracy and log loss from each exported model alongside actual parameter bytes, model MACs, changes versus E1, latency and cap status. Include the E5–E4 and E8–E2 deltas. Preserve the expected counts above to explain any differences after export.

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

### Training recipe batches for E2–E4

Search for `# TOD: CHOOSING` in Section 1 of the notebook and set the mode and recipe list before running all cells. The notebook trains the selected recipes in order on one GPU. Each seed starts from `task1_1.ckpt` with the experiment’s preset model, frontend and initialization. The recipes share cached unaugmented mel power within a training split. [E2 recipes](E2_three_window_input_recipe.ipynb) · [E3 partFT](E3_convt_hierarchy_partFT.ipynb) · [E3 full tuning](backup/E3_convt_hierarchy_recipe.ipynb) · [E4 recipes](E4_three_windows_and_hierarchy_recipe.ipynb)

```python
RECIPE_MODE = "pilot"  # TOD: CHOOSING
SELECTED_RECIPES = ("reference20", "lower-lr", "cosine40")
```

| Mode | Training and scoring | Seeds |
|---|---|---|
| `"single"` | Use the individual run settings. Set `PILOT = True` for the three-epoch frontend or ConvT pilot. | `SEEDS` for full training, or 17 for a three-epoch pilot |
| `"pilot"` | Use the same recording-location holdout for each selected recipe and score its final epoch on that holdout. | 17 |
| `"final"` | Train the selected recipes on all 34,900 permitted clips and score them on the 29,680 development-test clips. | `SEEDS`, which defaults to 17, 29 and 43 |

| Recipe | Epochs | Peak LR → final LR | `FREQ_MASK` | Freq-MixStyle probability |
|---|---:|---|---:|---:|
| `reference20` | 20 | `3e-4` → `3e-5` | 48 | 0.4 |
| `lower-lr` | 20 | `1e-4` → `1e-5` | 48 | 0.4 |
| `cosine40` | 40 | `3e-4` → `3e-5` | 48 | 0.4 |
| `mask24` | 20 | `3e-4` → `3e-5` | 24 | 0.4 |
| `mixstyle-off` | 20 | `3e-4` → `3e-5` | 48 | 0.0 |

All five recipes use AdamW, weight decay `1e-4`, batch size 128, one warm-up epoch and MixStyle alpha 0.3. The masking parameter samples widths from zero through one less than its value. `cosine40` gives the optimizer more updates and stretches the cosine decay. Pick finalists using held-out macro accuracy and log loss. For an architecture comparison, evaluate E1 with the same selected recipe. [NTU training code][train]

**Result naming.** Under `/home/hw3961/DCASE2025_TASK1/`, pilot recipes write to `result/E2/pilots/<recipe>/` and final recipes to `result/E2/<recipe>/`. Substitute E4 when running the E4 notebook. E3 partFT uses the dedicated path below. A run stores `run_info.json`, `summary.json`, and a `seed_<N>/` folder for each FP16 export, prediction file, timing and training history. The ZIP names include the mode and recipe, for example `E2_pilot_lower-lr_analysis.zip` and `E2_final_lower-lr_analysis.zip`. Share the selected ZIPs and `recipe_comparison.csv` from `result/E2/pilots/` or `result/E2/`.

**Resume.** Rerun the notebook with the same recipe parameters and seed list after an interruption. It reuses completed seed results and reads the last saved epoch from `/scratch/hw3961/DCASE2025_TASK1/checkpoints/E2/pilots/<recipe>/seed_<N>/resume.pt` for a pilot, or from the corresponding path without `pilots/` for a final run. Use a new recipe name when changing its settings.

#### E3 partial fine-tuning

E3 partFT trains **5,268 parameters** in the three replacement ConvT modules. The replacement lanes update their BatchNorm statistics. The inherited parameters and BatchNorm statistics are frozen, including those in the original stem and ConvT pointwise projections. The FP16 inference cost is **122,222 parameter bytes and 12,212,316 model MACs per clip**. [E3 partFT notebook](E3_convt_hierarchy_partFT.ipynb)

E3 partFT defaults to sequential `final` mode with `reference20`, `lower-lr`, and `cosine40` for seeds 17, 29, and 43. It uses zero DataLoader workers to match the saved full-model recipe runs. Select `final_paral` to run the recipes together on one GPU. Sequential results use `result/E3/partFT/final/<recipe>/`, with matching `checkpoints/E3/partFT/final/<recipe>/` folders in scratch. Compare the two E3 training scopes using matched recipes, seeds, and data loader settings.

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
