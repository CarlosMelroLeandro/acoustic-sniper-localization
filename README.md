# Acoustic Sniper Localization

End-to-end system for **acoustic sniper localization via asynchronous sensors** —
from raw microphone audio on an Android smartphone through CNN/matched-filter
event detection, REST aggregation, and multi-start nonlinear least-squares
inverse-problem solving.

The core observable: each sensor measures the local time difference
Δtₖ = T\_k − t\_k between the muzzle blast (T\_k) and the shockwave (t\_k).
Because both events are timestamped by the *same* clock, the absolute offset
cancels, enabling synchronization-free localization.

---

## System architecture

```
┌────────────────────────────────────────────────────────────────┐
│  Android sensor node  (android-sensor/)                        │
│  ─────────────────────────────────────────────────────────     │
│  AudioRecord 48 kHz  →  CNN 20 ms windows  →  MF refinement   │
│  SW→MB state machine  →  OkHttp POST  →  /api/events/          │
└───────────────────────┬────────────────────────────────────────┘
                        │ JSON  {sensor_id, t_mb_utc, dt, confidence}
                        ▼
┌────────────────────────────────────────────────────────────────┐
│  Fusion node  (fusion_node/)                                   │
│  ─────────────────────────────────────────────────────────     │
│  Django REST  →  Shot grouping (2 s window)                    │
│  ≥ 6 sensors  →  Algorithm C (TRF, 60 random starts)           │
│  Results stored in SQLite / PostgreSQL                         │
└────────────────────────────────────────────────────────────────┘
```

The theoretical foundation and algorithm analysis are documented in
`paper/main.tex` (compiled PDF: `paper/main.pdf`, 46 pages).

---

## Repository layout

```
invAcust/
│
├── paper/                        # Research paper (LaTeX)
│   ├── main.tex                  # Full paper source (14 sections)
│   └── main.pdf                  # Compiled PDF
│
├── detection_model/              # Acoustic event detection pipeline
│   ├── synthetic_audio.py        # Friedlander + N-wave pulse generators
│   ├── make_dataset.py           # Synthetic dataset builder (2 000 scenarios × 8 sensors)
│   ├── train_model.py            # 1-D CNN training + TFLite export
│   ├── matched_filter.py         # MAD-threshold matched filter, streaming + offline
│   ├── detection_pipeline.ipynb  # End-to-end notebook (data → train → compare)
│   ├── data/                     # Generated dataset (X.npy, y.npy, meta.npz)
│   └── model/                    # Trained artefacts
│       ├── best_model.keras      # Best Keras checkpoint (val macro-F1)
│       ├── detector.tflite       # INT8-quantized TFLite binary (44 kB)
│       ├── eval_report.txt       # Per-class classification report
│       └── train_summary.json    # Training history + metrics
│
├── android-sensor/               # Android sensor node (minSdk 26, targetSdk 34)
│   └── app/src/main/java/com/example/sensornode/
│       ├── MainActivity.java     # UI: server URL, sensor ID, ENU position
│       ├── SensorService.java    # Foreground service: loads TFLite, drives audio loop
│       ├── AudioProcessor.java   # CNN sliding window + MF timing + SW→MB state machine
│       ├── EventSender.java      # OkHttp async POST → /api/events/
│       └── SensorRegistrar.java  # OkHttp async POST → /api/sensors/
│
├── fusion_node/                  # Django REST backend
│   ├── api/
│   │   ├── models.py             # SensorRegistry, Shot, SensorEvent
│   │   ├── views.py              # 5 REST views
│   │   ├── serializers.py        # DRF serializers
│   │   ├── localize.py           # Algorithm C wrapper (run_algorithm_c)
│   │   └── urls.py               # /api/ route table
│   ├── fusion/
│   │   └── settings.py           # SHOT_GROUP_WINDOW_S, MIN_SENSORS_TO_LOCALIZE, …
│   └── test_integration.py       # Integration test (HTTP round-trip)
│
├── python/                       # Localization algorithms and analysis
│   ├── sniper_localizationV2.py  # Algorithms A / B / C + CRLB
│   ├── scenario_simulatorV2.py   # 14-scenario benchmark + wind / 3-D array
│   ├── sensitivity_analyzer.py   # Full-factorial MC (11 340 conditions)
│   ├── extended_calibrator.py    # Co-estimation: M, wind, GPS offsets
│   ├── geometry_generator.py     # Circular / rectangular / random arrays
│   ├── noise_injector.py         # Clock, TDOA, position, dropout noise models
│   ├── estimators.py             # Methods A, B, C + CRLB
│   ├── run_factorial.py          # Launch 226 800-trial factorial study
│   ├── run_extended_mc.py        # Launch 3 000-trial extended calibration
│   ├── make_plots.py             # Factorial study figures
│   ├── make_extended_plots.py    # Extended calibration figures
│   ├── make_sec9_figures.py      # Smartphone grid figures (sec9_fig*)
│   └── acoustic_analysis.ipynb  # Interactive Jupyter notebook
│
├── results/                      # Pre-computed outputs (Parquet)
│   ├── factorial_results.parquet
│   ├── extended_mc_results.parquet
│   └── extended_mc_trials.parquet
│
├── figures/                      # All generated figures (PDF + PNG)
│
├── feasibility_study/
│   └── FS001_smartphone_grid_localization.md
│
└── References/                   # Literature notes
    ├── State_of_the_Art.md
    ├── SniperRifleModel.md
    └── PrecisionTimeSynchronization.md
```

---

## Theoretical framework

The forward model relates shooter position **Z**, bullet direction **U**, Mach
number M, and sensor positions **S**ₖ to the measurable time differences Δtₖ:

```
Δtₖ = ‖Sₖ − Z‖/c · [1 − sin(θ_M + γₖ)]

  θ_M = arcsin(c / v)                              # Mach cone half-angle
  γₖ  = arccos((Sₖ − Z)ᵀ û / ‖Sₖ − Z‖)           # sensor–trajectory angle
  c   = 331.3 √(1 + τ/273.15)  m/s               # temperature-corrected sound speed
```

Wind correction: `c_eff,k = c + w · n̂ₖ` (first-order approximation).

Three inverse solvers are implemented and compared in `python/`:

| Method | Description | Sync required |
|--------|-------------|---------------|
| A | TDOA Taylor linearization (baseline) | Yes |
| B | Δtₖ single-pass linearized LS | No |
| C | Multi-start Trust Region Reflective NLS, warm-started from array centroid + 60 random restarts, Tikhonov regularization on Zz | No |

The full analysis, gap study, and three Monte Carlo experiments are documented in
**`paper/main.pdf`** (14 sections, 46 pages).

---

## Acoustic event detection

Events are detected in two stages before the Δtₖ observable is formed.

### Pulse models

| Event | Model | Parameters |
|-------|-------|-----------|
| Muzzle blast (MB) | Friedlander: `p(t) = (1 − t/τ) exp(−t/τ)` | τ = 0.3 ms |
| Shockwave (SW) | N-wave (biphasic piecewise) | τ₁=0.1 ms, τ₂=0.15 ms, Δ=0.3 ms |

### CNN detector

- **Input**: 960-sample (20 ms) raw waveform window at 48 kHz
- **Architecture**: 3× Conv1D (strides 4–2–2) + GlobalAvgPool + Dense(64) + softmax(3)
- **Parameters**: 29 891 · **TFLite binary**: 44 kB (INT8 quantized)
- **Output**: P(MB), P(SW), P(BG) — threshold 0.90 on both event classes

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| MB | 0.957 | 0.753 | 0.843 |
| SW | 0.961 | 0.919 | 0.940 |
| BG | 0.966 | 0.996 | 0.981 |
| **Macro (MB+SW)** | — | — | **0.891** |

Overall validation accuracy: **96.5 %** (59 510 held-out windows).

### Matched filter

Training-free detector based on cross-correlation with the Friedlander and
N-wave templates. Adaptive threshold:

```
σ̂ = median(|c[n]|) / 0.6745      # MAD with Gaussian consistency factor
threshold = 5 σ̂
```

Sub-sample timing via parabolic interpolation: **|Δt| error < 0.025 ms at SNR ≥ 15 dB**.

### Two-stage pipeline (recommended)

```
CNN (10 ms hop)  →  coarse event trigger  →  MF on gated window  →  Δtₖ [< 0.025 ms]
```

| SNR [dB] | MF detect rate | MF |Δt| err | CNN detect rate | CNN |Δt| err |
|----------|---------------|------------|-----------------|------------|
| 5        | 7.1 %         | 0.79 ms    | 0 %             | —          |
| 10       | 96.4 %        | 1.54 ms    | 57.1 %          | 2.9 ms     |
| 15       | **100 %**     | **0.02 ms**| 64.3 %          | 3.0 ms     |
| 20       | **100 %**     | **0.01 ms**| 85.7 %          | 3.0 ms     |
| 30       | **100 %**     | **0.01 ms**| 85.7 %          | 3.9 ms     |

### Training the model

```bash
cd detection_model

# 1. Generate the synthetic dataset (~5 min, 2 000 scenarios × 8 sensors)
python make_dataset.py --n_scenarios 2000 --snr_min 0 --snr_max 30 --out_dir data

# 2. Train (60 epochs max, early-stop on val macro-F1; ~22 min CPU)
/mnt/hypatia/venv/bin/python train_model.py --data_dir data --out_dir model --epochs 60

# 3. Outputs
#   model/best_model.keras   — Keras checkpoint
#   model/detector.tflite    — 44 kB INT8 TFLite binary
#   model/eval_report.txt    — per-class classification report
```

---

## Fusion node (backend)

Django REST Framework service that receives sensor events, groups them into
shots, and triggers the inverse solver.

### REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/sensors/` | Register a sensor (id, ENU position) |
| POST | `/api/events/` | Submit a detection event (t\_mb\_utc, Δt, confidence) |
| POST | `/api/localize/` | Trigger localization manually for a shot |
| GET  | `/api/result/<shot_id>/` | Retrieve shot result (Z, U, RMSE) |
| GET  | `/api/shots/` | List all shots |

### Shot grouping and auto-localize

Events arriving within `SHOT_GROUP_WINDOW_S = 2.0 s` of each other (by
`t_mb_utc`) are assigned to the same `Shot`. When a shot accumulates
`MIN_SENSORS_TO_LOCALIZE = 6` events it triggers Algorithm C automatically.

### Key settings (`fusion/settings.py`)

```python
SHOT_GROUP_WINDOW_S     = 2.0   # grouping window [s]
MIN_SENSORS_TO_LOCALIZE = 6     # minimum events to trigger solver
DEFAULT_MACH            = 2.67  # prior Mach number
DEFAULT_TAU_C           = 25.0  # air temperature [°C]
DEFAULT_N_RANDOM        = 60    # Algorithm C random restarts
```

### Run (development)

```bash
cd fusion_node
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver 0.0.0.0:8000

# Run integration tests
python test_integration.py
```

For production, replace `db.sqlite3` with PostgreSQL and set
`DEBUG = False` / `ALLOWED_HOSTS` in `settings.py`.

---

## Android sensor node (frontend)

Android application (minSdk 26, targetSdk 34, AGP 8.3.0) that runs as a
foreground service capturing microphone audio and streaming detection events to
the fusion node.

### Component overview

| Class | Role |
|-------|------|
| `MainActivity` | Configuration UI (server URL, sensor ID, ENU position x/y/z); starts/stops service |
| `SensorService` | Foreground service; loads `detector.tflite` via `MappedByteBuffer`; creates `AudioProcessor` |
| `AudioProcessor` | 960-sample sliding window; CNN inference (TFLite Interpreter); MF refinement; SW→MB state machine; UTC timestamp derivation |
| `EventSender` | OkHttp async POST of `{sensor_id, t_mb_utc, dt, confidence}` to `/api/events/` |
| `SensorRegistrar` | OkHttp async POST of `{sensor_id, pos_x, pos_y, pos_z}` to `/api/sensors/` |

### UTC timestamp derivation

```java
// Anchored at service start; avoids drift from repeated currentTimeMillis calls
double utc = (epochMs + (nanos - nanoRef) / 1_000_000.0) / 1000.0;
// epochMs  = System.currentTimeMillis()  at anchor
// nanos    = SystemClock.elapsedRealtimeNanos()  at event
// nanoRef  = SystemClock.elapsedRealtimeNanos()  at anchor
```

### State machine (SW → MB ordering)

The shockwave always arrives **before** the muzzle blast (Δtₖ > 0).
The detector enforces:

```
IDLE  ──SW detected──►  WAITING_MB  ──MB in [10 ms, 1 500 ms]──►  emit event  ──►  IDLE
                              │
                              └──timeout / new SW──►  IDLE / restart
```

### Build

Requires Android SDK at `/mnt/hypatia/android-sdk` and Java from Android
Studio's bundled JBR.

```bash
export JAVA_HOME=/mnt/hypatia/tools/android-studio/jbr
cd android-sensor
./gradlew assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

Copy `detection_model/model/detector.tflite` to
`android-sensor/app/src/main/assets/detector.tflite` before building.

---

## Key localization results

### Full-factorial Monte Carlo study (226 800 trials, 11 340 conditions)

| Geometry | Method | Sync level | Mean RMS 2-D | Acceptance (< 100 m) |
|----------|--------|-----------|-------------|----------------------|
| Rect 500 × 500 m | A (TDOA) | Any (≤ NTP) | 7.5–15 m | **100 %** |
| Circ R = 200 m | C (NLS) | BLE (≤ 3 ms) | 3–6 m | > 95 % |
| Random 500 m | C | BLE | 3–6 m | > 95 % |
| Any | B (Δtₖ-only) | Any | 60–200 m | ~1 % |

**Key finding**: geometry × method interaction.
Large rectangular footprint + Method A = reliable at any sync level.
Compact array + Method C = best accuracy but requires BLE-quality sync.

### Extended calibration (3 000 trials)

| Parameter | Identifiable | RMS (σ\_t = 200 µs) |
|-----------|-------------|---------------------|
| Mach number M | **Yes** | ~10⁻⁴ (3 orders below prior) |
| Horizontal wind | **No** | ≈ \|w\_true\| — azimuth collinearity |
| GPS offsets ΔS | Marginally | Useful only when σ\_GPS > 2 m |
| Sensor z-offsets | **No** | Near-planar array → zero Jacobian column |

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt       # numpy, scipy, pandas, matplotlib, jupyter
pip install tensorflow                 # only needed for model training
```

## Running the analysis

```bash
cd python

# Full-factorial sensitivity study (~55 min, n_jobs=4)
python run_factorial.py

# Extended calibration study (~15 min, n_jobs=4)
python run_extended_mc.py

# Generate all figures
python make_plots.py
python make_extended_plots.py
python make_sec9_figures.py

# Interactive notebook
jupyter notebook acoustic_analysis.ipynb
```

---

## License

Code: MIT.
Pre-computed result files (`results/`) are provided for reproducibility.
Paper (`paper/`) © Carlos Leandro 2026.
