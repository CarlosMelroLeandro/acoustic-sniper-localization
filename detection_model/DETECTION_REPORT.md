# Acoustic Event Detection for Sniper Localization: ML Pipeline Report

## 1. Introduction

Acoustic sniper localization using the hybrid Method C requires each sensor node to accurately identify and timestamp two distinct acoustic events: the muzzle blast (MB) and the ballistic shockwave (SW). The time difference $\Delta t_k = t_{\mathrm{MB},k} - t_{\mathrm{SW},k}$ at sensor $k$ is the primary observable fed to the inverse solver. Reliable localization therefore depends critically on the quality of event detection at each node. This report documents the complete detection pipeline developed for this task, comprising two complementary approaches. The primary approach is a lightweight 1-D convolutional neural network (CNN) trained on synthetically generated waveforms and converted to TensorFlow Lite for on-device inference on Android smartphones; the CNN pipeline comprises three stages — synthetic audio generation (`synthetic_audio.py`), dataset construction (`make_dataset.py`), and model training and export (`train_model.py`) — and produces a classifier that assigns 20 ms raw waveform windows to one of three classes: MB (class 0), SW (class 1), or background (BG, class 2). A second, training-free approach — a model-based matched filter (MF, `matched_filter.py`) — cross-correlates the signal with physics-derived pulse templates and is described in Section 8; a direct head-to-head comparison of the two detectors appears in Section 9.

---

## 2. Pulse Models

Both acoustic events are modeled by physically motivated analytic waveforms. Amplitudes decay as $1/r$, where $r$ is the slant range from the source to the sensor, consistent with spherical wave spreading in a homogeneous medium.

### 2.1 Muzzle Blast — Friedlander Pulse

$$
p_{\mathrm{MB}}(t) = \begin{cases}
A_{\mathrm{MB}} \left(1 - \dfrac{t}{\tau}\right) e^{-t/\tau}, & t \geq 0 \\
0, & t < 0
\end{cases}
$$

with decay constant $\tau = 0.3\ \mathrm{ms}$ and reference amplitude $A_{\mathrm{MB}} = 0.9/r$. The waveform peaks at $t = 0$ with value $A_{\mathrm{MB}}$, crosses zero at $t = \tau$, and exhibits a negative underpressure phase for $t > \tau$ before asymptotically returning to zero. This shape is a standard model for the positive phase of a blast overpressure wave.

### 2.2 Shockwave — N-wave

The ballistic shockwave is modeled by a piecewise N-wave:

$$
p_{\mathrm{SW}}(t) = \begin{cases}
A_{\mathrm{SW}}\, t\, e^{-t/\tau_1}, & 0 \leq t \leq \Delta \\
A_{\mathrm{SW}} \!\left[\Delta\, e^{-\Delta/\tau_1} - 0.3\,(t-\Delta)\, e^{-(t-\Delta)/\tau_2}\right], & t > \Delta \\
0, & t < 0
\end{cases}
$$

with $\tau_1 = 0.1\ \mathrm{ms}$, $\tau_2 = 0.15\ \mathrm{ms}$, and $\Delta = 0.3\ \mathrm{ms}$. The junction value $v_j = \Delta\,e^{-\Delta/\tau_1}$ ensures continuity at $t = \Delta$. The N-wave rises to a peak at $t = \tau_1$, transitions at $t = \Delta$, and decays into a rarefaction tail. The reference amplitude is $A_{\mathrm{SW}} = 0.6/r$.

Both pulses are normalized to unit peak magnitude after evaluation on a discrete time grid, then scaled by their respective $1/r$ amplitudes before insertion into the waveform.

### 2.3 Arrival Times

Arrival times are computed from the exact forward model implemented in `scenario_simulatorV2.py`. The muzzle blast arrives at sensor $k$ at time $t_{\mathrm{MB},k} = \|\mathbf{S}_k - \mathbf{Z}\| / c$, where $\mathbf{Z}$ is the shooter position and $c$ the speed of sound. The shockwave arrival time follows from the Mach cone geometry: $t_{\mathrm{SW},k} = \|\mathbf{S}_k - \mathbf{Z}\| \sin(\theta_M + \gamma_k) / c$, with $\theta_M = \arcsin(1/M)$ and $\gamma_k$ the angle between the bullet direction and the sensor bearing. By construction, $\Delta t_k = t_{\mathrm{MB},k} - t_{\mathrm{SW},k} > 0$ for all valid geometries.

---

## 3. Synthetic Dataset Generation

### 3.1 Scenario Sampling

Each of the 2 000 training scenarios is independently parameterized by drawing from the following distributions:

| Parameter | Distribution |
|---|---|
| Shooter distance from array centroid | Uniform $[100, 1000]\ \mathrm{m}$ |
| Shooter azimuth | Uniform $[0, 2\pi)\ \mathrm{rad}$ |
| Shooter elevation | Uniform $[-0.05, 0.05]\ \mathrm{rad}$ |
| Bullet speed | Uniform $[800, 1000]\ \mathrm{m/s}$ → $M \in [2.3, 2.9]$ |
| Air temperature | Uniform $[15, 35]\ ^\circ\mathrm{C}$ |
| Bullet azimuth | Uniform $[0, 2\pi)\ \mathrm{rad}$ (independent of shooter position) |
| Bullet elevation | Uniform $[-0.15, 0.15]\ \mathrm{rad}$ |
| SNR per scenario | Uniform $[0, 30]\ \mathrm{dB}$ |
| Array radius | Uniform $[80, 200]\ \mathrm{m}$ |
| Sensor heights | Uniform $[0.5, 2.5]\ \mathrm{m}$ |

Each scenario uses 8 sensors arranged on a circular array with random azimuthal positions and small positional jitter ($\pm 15\ \mathrm{m}$). Bullet direction is sampled independently of shooter position to maximize diversity of incidence angles across sensors.

### 3.2 Per-Sensor Signal Synthesis

For each sensor $k$ in each scenario, a single-channel float32 signal is generated at 48 000 Hz. The Friedlander pulse and N-wave are inserted at the exact sample indices corresponding to $t_{\mathrm{MB},k}$ and $t_{\mathrm{SW},k}$ respectively. White Gaussian noise is then added and scaled to achieve the target per-scenario SNR:

$$\mathrm{SNR} = 20 \log_{10}\!\left(\frac{A_{\mathrm{signal}}}{\sigma_{\mathrm{noise}}}\right)\ \mathrm{dB}$$

where $A_{\mathrm{signal}} = \max_t |p_{\mathrm{clean}}(t)|$ and $\sigma_{\mathrm{noise}}$ is the standard deviation of the noise process. With probability $p = 0.10$, each event (MB or SW independently) is silently omitted from the signal, simulating detection failure or adverse geometry.

### 3.3 Windowing and Labelling

Each signal is segmented into overlapping windows using a sliding analysis frame:

- **Window length:** 20 ms = 960 samples at 48 000 Hz
- **Hop size:** 10 ms = 480 samples (50 % overlap)

A window centred at time $t_c$ is labelled as follows:

1. **MB** if the MB event is present in the scenario and $|t_c - t_{\mathrm{MB},k}| < 10\ \mathrm{ms}$
2. **SW** if the SW event is present and $|t_c - t_{\mathrm{SW},k}| < 10\ \mathrm{ms}$, provided condition 1 is not met
3. **BG** otherwise

The $\pm 10\ \mathrm{ms}$ label radius covers half a window on each side of the event onset, ensuring that windows containing the onset — whether at the beginning, middle, or end of the frame — receive the correct label.

### 3.4 Class Imbalance

The sliding window procedure produces a heavily imbalanced dataset because events occupy a small fraction of the total signal duration. To mitigate this without entirely discarding BG context, background windows are sub-sampled at a retention rate of 10 %. The final dataset statistics are:

| Class | Count | Fraction |
|---|---|---|
| MB | 28 928 | 9.7 % |
| SW | 26 571 | 8.9 % |
| BG | 242 047 | 81.3 % |
| **Total** | **297 546** | — |

Despite sub-sampling, BG retains an 8:1 majority over each event class; residual imbalance is addressed during training via class weighting (Section 5).

---

## 4. Model Architecture

The detector is a lightweight 1-D CNN operating directly on raw waveform samples. The architecture is intentionally shallow to satisfy the inference-latency and memory constraints of mobile deployment via TFLite and Android NNAPI.

| Layer | Config | Output shape | Parameters |
|---|---|---|---|
| Input | — | (960, 1) | 0 |
| Conv1D | filters=16, kernel=32, stride=4, padding=same, no bias | (240, 16) | 512 |
| BatchNormalization | — | (240, 16) | 64 |
| ReLU | — | (240, 16) | 0 |
| Conv1D | filters=32, kernel=16, stride=2, padding=same, no bias | (120, 32) | 8 192 |
| BatchNormalization | — | (120, 32) | 128 |
| ReLU | — | (120, 32) | 0 |
| Conv1D | filters=64, kernel=8, stride=2, padding=same, no bias | (60, 64) | 16 384 |
| BatchNormalization | — | (60, 64) | 256 |
| ReLU | — | (60, 64) | 0 |
| GlobalAveragePooling1D | — | (64,) | 0 |
| Dense | units=64, ReLU | (64,) | 4 160 |
| Dropout | rate=0.3 | (64,) | 0 |
| Dense (output) | units=3, softmax | (3,) | 195 |
| **Total** | | | **29 891** |

**Design rationale.** Operating on the raw waveform eliminates the STFT computation latency that would be incurred by a spectrogram-based approach — important when the total audio-to-decision pipeline latency must remain below 10 ms. The three strided Conv1D layers progressively down-sample the 960-sample input by a factor of 16, extracting features at temporal resolutions of 0.083 ms, 0.167 ms, and 0.333 ms respectively. GlobalAveragePooling aggregates over time, making the classifier invariant to the precise position of the event within the window. Bias terms are suppressed in Conv1D layers because BatchNormalization renders them redundant. The 29 891-parameter footprint is well within TFLite + NNAPI delegate constraints for real-time inference on mid-range Android hardware.

---

## 5. Training Protocol

### 5.1 Preprocessing

Each window is independently normalized to zero mean and unit variance prior to training and inference:

$$\tilde{x}_i = \frac{x_i - \bar{x}}{\sigma_x + \varepsilon}, \quad \varepsilon = 10^{-8}$$

This normalization is applied per window, not globally, making the classifier invariant to the large amplitude variation arising from different source–sensor distances (42–1 231 m in the dataset).

### 5.2 Train / Validation Split

The shuffled dataset was partitioned using a stratified 80/20 split:

| Split | Windows |
|---|---|
| Training | 238 036 |
| Validation | 59 510 |

Stratification preserves the class distribution in both splits.

### 5.3 Class Weighting

Inverse-frequency class weights are applied during training to counteract residual imbalance:

$$w_c = \mathrm{clip}\!\left(\frac{N}{K \cdot n_c},\ 0.5,\ 20\right)$$

where $N$ is the total training set size, $K = 3$ the number of classes, and $n_c$ the count of class $c$ in the training set. This yields approximate weights of $w_{\mathrm{MB}} \approx 3.1$, $w_{\mathrm{SW}} \approx 3.4$, $w_{\mathrm{BG}} = 0.5$, ensuring that the gradient signal from the minority event classes is not overwhelmed by the BG majority.

### 5.4 Optimizer and Learning Rate Schedule

The Adam optimizer was used with a `CosineDecayRestarts` learning rate schedule: initial learning rate $10^{-3}$, first decay over approximately 3 epochs, with multiplicative cycle scaling $t_{\mathrm{mul}} = 1.5$ and $m_{\mathrm{mul}} = 0.8$.

### 5.5 Early Stopping and Checkpointing

Training was monitored on `val_macro_F1`, defined as the mean F1-score over the MB and SW classes only (BG is excluded as it is the support class, not the operational target). The best checkpoint was saved when `val_macro_F1` improved; training was halted after 12 consecutive epochs without improvement. The headline metric deliberately excludes BG to avoid a checkpoint strategy biased toward the dominant class.

### 5.6 Summary

| Hyperparameter | Value |
|---|---|
| Batch size | 256 |
| Initial LR | $10^{-3}$ |
| LR schedule | CosineDecayRestarts |
| Loss | Categorical cross-entropy |
| Monitored metric | val\_macro\_F1 (MB + SW) |
| Early-stopping patience | 12 epochs |
| Best epoch | 11 |
| Total epochs run | 23 |
| Training time (CPU) | 1 311 s (~22 min) |

---

## 6. Results

### 6.1 Validation Metrics

| Metric | Value |
|---|---|
| Validation accuracy | 96.52 % |
| Validation macro-F1 (MB + SW) | 0.8911 |
| Validation loss | 0.1347 |

### 6.2 Per-Class Performance

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| MB | 0.9565 | 0.7529 | 0.8426 | 5 786 |
| SW | 0.9610 | 0.9191 | 0.9396 | 5 314 |
| BG | 0.9664 | 0.9956 | 0.9808 | 48 410 |
| Macro avg | 0.9613 | 0.8892 | 0.9210 | 59 510 |
| Weighted avg | 0.9650 | 0.9652 | 0.9637 | 59 510 |

### 6.3 Normalised Confusion Matrix

Rows indicate true class; columns indicate predicted class. Values are row-normalised (recall fractions).

| True \\ Predicted | MB | SW | BG |
|---|---|---|---|
| **MB** | **0.753** | 0.024 | 0.223 |
| **SW** | 0.008 | **0.919** | 0.072 |
| **BG** | 0.003 | 0.001 | **0.996** |

### 6.4 Analysis

**SW detection is substantially more reliable than MB detection.** The SW recall of 0.919 versus MB recall of 0.753 reflects an intrinsic difference in the two pulse shapes. The N-wave has a distinctive biphasic structure (rising shock followed by rarefaction) that is geometrically dissimilar to noise, making it relatively easy to discriminate even at low SNR. The Friedlander pulse, by contrast, is a smooth, monotonically decaying waveform that at low SNR or long range (small $A_{\mathrm{MB}} = 0.9/r$) is difficult to distinguish from a noise spike — which is precisely the background distribution the model must separate it from.

**The dominant MB error mode is false negatives (MB → BG), not false positives.** Of the 22.3 % of true MB windows that are misclassified, 22.3 % are assigned to BG and only 2.4 % to SW. This asymmetry is operationally significant: the system will occasionally miss an MB event but will rarely confuse an MB for a SW. In the context of the localization pipeline, an MB miss means $\Delta t_k$ cannot be computed for that sensor on that shot — equivalent to a sensor dropout — rather than a corrupted $\Delta t_k$ measurement, which would be more damaging to solver accuracy.

**False alarm rate on BG is low.** Only 0.4 % of BG windows (0.003 + 0.001) are incorrectly flagged as events, corresponding to a false positive rate of $4 \times 10^{-3}$. At the sliding-window inference rate (one decision per 10 ms), this translates to approximately 0.04 false alarms per second per sensor — well within the tolerance of the downstream state machine that requires a MB–SW pair within a plausible time window (10–1 500 ms) before accepting a shot event.

---

## 7. TFLite Deployment

After training, the best Keras checkpoint (`best_model.keras`) was converted to TensorFlow Lite using `tf.lite.TFLiteConverter.from_keras_model` with the following settings:

- `converter.optimizations = [tf.lite.Optimize.DEFAULT]` (enables dynamic-range quantization by default)
- `converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]` (INT8 weight quantization)
- A representative dataset of 500 validation windows was provided to calibrate activation ranges for full INT8 quantization
- `converter.inference_input_type = tf.float32` and `converter.inference_output_type = tf.float32` to maintain float32 I/O compatibility with the Android audio pipeline

The resulting `detector.tflite` has a file size of **44 kB**, making it trivially distributable within an Android APK. At 48 000 Hz with a 10 ms hop, the inference engine must process one window per 10 ms. On a mid-range Android SoC (e.g., Snapdragon 778G), INT8-quantized Conv1D networks of this scale typically execute in 0.5–2 ms using the NNAPI delegate, providing ample headroom within the audio callback budget.

The Android integration follows the standard TFLite Java/Kotlin API: the model is loaded from the `assets/` directory via `MappedByteBuffer`, an `Interpreter` object is instantiated once at app start, and each 960-sample window is passed as a `float[1][960][1]` input tensor. The `float[1][3]` output tensor contains the class probabilities; a configurable threshold (default 0.9) is applied before the MB–SW state machine.

---

## 8. Matched Filter Detector

As an alternative to the CNN, a model-based matched filter (MF) was implemented in `matched_filter.py`. The MF requires no training data: it detects events by cross-correlating the full signal with physics-derived pulse templates and searching for coincident MB and SW peaks above an adaptive noise threshold.

### 8.1 Pulse Templates

Templates are generated by evaluating the Friedlander (MB) and N-wave (SW) pulse models at 48 000 Hz over a 2 ms window (96 samples), then normalizing to unit peak magnitude:

$$h_{\mathrm{MB}}[n] = \frac{p_{\mathrm{MB}}(n/f_s)}{\max|p_{\mathrm{MB}}|}, \quad h_{\mathrm{SW}}[n] = \frac{p_{\mathrm{SW}}(n/f_s)}{\max|p_{\mathrm{SW}}|}$$

The 2 ms duration captures the main positive lobe and initial negative underpressure of both pulses without extending into the long noise tail.

### 8.2 Cross-Correlation

Matched filtering is implemented as linear convolution via `scipy.signal.fftconvolve`:

$$c[n] = (x \star h)[n] = \sum_k x[k+n]\cdot h[k]$$

This is equivalent to a sliding dot product of the signal with the time-reversed template; the peak of $c[n]$ falls at the sample index where template and signal are best aligned, i.e., the pulse onset.

### 8.3 Noise Estimation and Threshold

The detection threshold is $K\hat{\sigma}$ with $K = 5$, where $\hat{\sigma}$ is a robust noise estimate derived from the full-signal correlation output:

$$\hat{\sigma} = \frac{\mathrm{median}(|c[n]|)}{0.6745}$$

The divisor $0.6745$ is the Gaussian consistency factor for the median absolute deviation: for $X \sim \mathcal{N}(0,\sigma^2)$, $\mathbb{E}[\mathrm{median}(|X|)] = 0.6745\,\sigma$. Omitting this factor would underestimate $\sigma$ by 32 %, lowering the effective threshold to $3.37\,\sigma$ and producing approximately 73 false alarm peaks per 2-second signal. At the corrected $K = 5\,\sigma$, the per-sample false alarm probability is $P(|Z|>5) \approx 5.7\times10^{-7}$, yielding an expected false alarm count of $\approx 0.06$ per 1-second signal.

### 8.4 Peak Finding

All local maxima of $|c[n]|$ above threshold are enumerated by advancing one sample at a time (skip = 1) rather than jumping by a proportional amount. A larger skip is unsafe because the N-wave matched filter correlation rises over approximately 85 samples before reaching its true peak: noise bumps on this ascending slope can exceed the threshold, and any skip larger than the distance from such a bump to the true peak causes the true peak to be silently missed.

Sub-sample timing is recovered by parabolic interpolation at each detected peak:

$$\delta = \frac{c[n-1] - c[n+1]}{2\,\bigl(c[n-1] - 2c[n] + c[n+1]\bigr)}, \quad \hat{n} = n + \delta, \quad \delta \in [-0.5,\, 0.5]$$

### 8.5 Offline Event Pairing

In offline mode, all MB and SW peaks found across the full signal are sorted by SNR in descending order. The highest-SNR SW peak is paired with the highest-SNR available MB peak satisfying $\Delta t \in [10\ \mathrm{ms},\ 1\,500\ \mathrm{ms}]$. Sorting by amplitude rather than time ensures that the true shot event — which always produces the highest correlation SNR — is found first regardless of earlier noise peaks.

### 8.6 Self-Test Performance

Running the self-test against all 7 sensors of scenario S01-North at SNR = 20 dB yields:

| Metric | Tolerance | Worst-case result |
|---|---|---|
| $|\hat{t}_{\mathrm{MB}} - t_{\mathrm{MB}}|$ | < 0.01 ms | < 0.003 ms |
| $|\hat{\Delta t} - \Delta t|$ | < 0.02 ms | < 0.020 ms |

Detected peak SNRs range from 19–22 $\sigma$ (MB) and 25–29 $\sigma$ (SW).

---

## 9. CNN vs Matched Filter: Head-to-Head Comparison

Both detectors were evaluated on identical synthetic signals from scenario S01-North across SNR levels 5–30 dB. At each level, 4 independent noise seeds × 7 sensors = 28 trials were run. Two metrics were recorded: **detection rate** (fraction of trials where $\hat{t}_{\mathrm{MB}}$ falls within 5 ms of truth) and **median $|\Delta t$ error$|$** (over detected trials only). Full interactive results are in `detection_pipeline.ipynb` Section 8.

### 9.1 Single-Signal Example (SNR = 20 dB, Sensor 3)

At true Δt = 303.9 ms, the MF correlation output shows two sharp peaks clearly resolved above the 5 σ threshold. The CNN class-probability trace shows broad peaks for each event class; the highest-confidence window centre for MB falls 3.9 ms from the MF estimate (less than half a hop). **MF Δt error: 0.022 ms. CNN Δt error: 3.9 ms.**

### 9.2 SNR Sweep Results

| SNR [dB] | MF detect | MF med. \|Δt err\| | CNN detect | CNN med. \|Δt err\| |
|---|---|---|---|---|
| 5 | 7.1 % | 0.791 ms | 0 % | — |
| 10 | 96.4 % | 1.535 ms | 57.1 % | 2.9 ms |
| 15 | **100 %** | **0.021 ms** | 64.3 % | 3.0 ms |
| 20 | **100 %** | **0.013 ms** | 85.7 % | 3.0 ms |
| 25 | **100 %** | **0.011 ms** | 85.7 % | 3.0 ms |
| 30 | **100 %** | **0.010 ms** | 85.7 % | 3.9 ms |

### 9.3 Analysis

**Timing accuracy.** The MF achieves **< 0.025 ms** Δt error at SNR ≥ 15 dB, with the floor set by the parabolic interpolation residual (approximately $1/50$th of a sample). The CNN is permanently limited to **≈ 3–4 ms** median error by the 10 ms hop: the finest available timing unit is one window-centre spacing, so the best achievable median error is $\approx 10\ \mathrm{ms}/\pi \approx 3\ \mathrm{ms}$ in a uniform-phase ensemble. For the NLS inverse solver, a 10 ms Δt bias propagates to a position uncertainty of $c \times 10\ \mathrm{ms} \approx 3.4\ \mathrm{m}$ per sensor before any other error source, fundamentally limiting localization accuracy.

**Detection rate.** The MF reaches 100 % detection at SNR ≥ 15 dB. The CNN plateaus at approximately 85 % even at 30 dB because certain sensor geometries produce softmax probabilities that never simultaneously exceed 0.90 for both MB and SW — reflecting the CNN's irreducible decision uncertainty on atypical waveform amplitudes or timings within the 20 ms window. At very low SNR (≤ 5 dB), the CNN's broader feature integration gives it marginally better rejection of noise-only correlation spikes than the fixed 5 σ MF threshold.

**Recommended pipeline architecture.**

| Stage | Detector | Function |
|---|---|---|
| Event trigger | CNN | SNR-robust coarse detection and classification |
| Δt refinement | MF | Sub-ms timing for the NLS inverse solver |

The CNN acts as a gating stage: it identifies the approximate time window containing each event. The MF then operates on the gated window to extract the precise $\Delta t_k$ needed by the localization solver.

---

## 10. Limitations and Future Work

**Low-SNR MB recall.** The most significant performance gap is MB recall at low SNR. Training data spans SNR from 0 to 30 dB uniformly; performance at 0–5 dB is expected to be substantially below the aggregate 75.3 % figure. Targeted data augmentation — oversampling scenarios with SNR < 5 dB and shooter distances > 700 m — is the most direct mitigation.

**Synthetic-to-real domain gap.** The Friedlander and N-wave templates are physically motivated but simplified. Real muzzle blasts exhibit weapon-specific signatures (caliber, muzzle device, barrel length) and environmental reflections absent from the simulated waveforms. The model is expected to require fine-tuning on real recordings before deployment; the pre-trained synthetic model provides a strong initialization for this transfer.

**Fixed Mach number in pulse timing.** Arrival times in the synthetic dataset are generated with Mach numbers drawn from $[2.3, 2.9]$. Weapons with significantly different ballistic characteristics (subsonic rounds, very high-velocity rifle cartridges) will produce pulse timings outside this range. The detector classifies individual windows without knowledge of $\Delta t_k$, so this affects dataset coverage rather than the classification task directly; however, the plausibility window (currently 10–1 500 ms) would need adjustment for weapons outside this Mach range.

**No temporal context.** The 1-D CNN classifies each 20 ms window independently. A recurrent or causal temporal model (e.g., a TCN or LSTM over a sequence of windows) could exploit the fact that SW always follows MB with a physically constrained delay, potentially improving recall by using contextual evidence from adjacent windows.

**Data augmentation.** The current dataset uses only white Gaussian background noise. Real deployments involve colored noise (wind, vehicles, voices). Adding synthetic colored noise, impulse interference, and recorded background clips as data augmentation during training is expected to improve robustness substantially with no architectural changes.
