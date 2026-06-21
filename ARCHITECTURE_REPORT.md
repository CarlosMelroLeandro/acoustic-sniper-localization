# Acoustic Sniper Localization System — Architecture Report

**Date:** 2026-06-21  
**Scope:** Full-stack system description sufficient for maintenance, extension, and porting.

---

## 1. System Overview

The system estimates a shooter's 3-D position and bullet direction from the acoustic signature of a single gunshot, captured by a distributed network of asynchronous microphone nodes (smartphones or dedicated sensors). Each node detects the time difference Δt between the **shockwave (SW)** — the supersonic Mach-cone pressure wave — and the **muzzle blast (MB)** — the spherical explosion wave. A central Fusion Node collects these local Δt measurements, groups them per shot, and solves a nonlinear inverse problem to recover the shooter's location.

### Component Map

```
┌─────────────────────────────────────────────────────────────┐
│  N × Sensor Node (Android phone)                            │
│  ┌──────────────┐  ┌────────────────┐  ┌─────────────────┐  │
│  │ AudioRecord  │→ │ TFLite CNN     │→ │  State machine  │  │
│  │ 48 kHz mono  │  │ detector       │  │  SW → MB → Δt   │  │
│  └──────────────┘  └────────────────┘  └────────┬────────┘  │
│                                                  │ HTTP POST  │
└──────────────────────────────────────────────────┼───────────┘
                                                   ▼
┌──────────────────────────────────────────────────────────────┐
│  Fusion Node  (Django / Python, any Linux machine or VM)    │
│  ┌────────────┐  ┌────────────┐  ┌───────────────────────┐  │
│  │ REST API   │→ │  Shot      │→ │  Algorithm C          │  │
│  │ /api/*     │  │  grouping  │  │  multi-start NLS      │  │
│  └────────────┘  └────────────┘  └───────────────────────┘  │
│  SQLite (dev) / PostgreSQL (production)                      │
└──────────────────────────────────────────────────────────────┘
```

---

## 2. Physics Model

### 2.1 Signal Ordering

A supersonic bullet first emits a conical Mach shock (SW) that expands outward at the sound speed, followed by the muzzle blast (MB) — a near-spherical wave that propagates in all directions at sound speed from the gun barrel. Because the SW cone travels at the bullet velocity while the MB propagates only at the sound speed, **SW always arrives before MB** at every sensor:

```
Δt_k = t_MB,k − t_SW,k  > 0  for all k
```

### 2.2 Forward Model

Given shooter position **Z** [m], bullet direction unit vector **U**, sensor position **S_k**, sound speed *c*, and bullet Mach number *M*:

```
Δt̂_k = (‖S_k − Z‖ / c) · [1 − sin(θ_M + γ_k)]

where:
  θ_M = arcsin(1/M)                            — Mach cone half-angle
  γ_k = arccos( (S_k−Z)ᵀ U / ‖S_k−Z‖ )       — angle between bullet direction
                                                  and sensor-to-shooter ray
  c   = 331.3 √(1 + τ/273.15)                  — sound speed at τ°C
```

The factor `1 − sin(θ_M + γ_k)` encodes the geometry of the Mach cone: it equals zero at the Mach-cone tangent and grows as the sensor moves away from the cone surface. The term is clamped to `max(..., 0)` during optimisation to prevent non-physical negative time differences.

### 2.3 Physical Parameters (defaults)

| Symbol | Value | Meaning |
|--------|-------|---------|
| M | 2.67 | Bullet Mach number (supersonic rifle, 5.56 mm) |
| τ | 25 °C | Air temperature |
| c | ≈ 346 m/s | Sound speed at 25 °C |
| θ_M | ≈ 22° | Mach half-angle |

### 2.4 Inverse Problem

The solver estimates **x** = [Z_x, Z_y, Z_z, az, el] (5 unknowns) from N ≥ 4 measurements Δt_k by minimising the nonlinear least-squares cost:

```
min_x  Σ_k  [Δt̂_k(x) − Δt_k]²
```

Five unknowns require N ≥ 5 equations with one redundant measurement for stability; six sensors (N = 6) is the configured minimum (`MIN_SENSORS_TO_LOCALIZE`).

---

## 3. Backend — Fusion Node

### 3.1 Stack

| Layer | Technology |
|-------|-----------|
| Framework | Django 4.x + Django REST Framework |
| Database | SQLite (development) / PostgreSQL (production) |
| Solver | NumPy + SciPy `least_squares` (TRF method) |
| Physics helpers | `python/scenario_simulatorV2.py` |
| Runtime | Python 3.11+ (virtual environment) |

### 3.2 Data Models (`fusion_node/api/models.py`)

**`SensorRegistry`** — one row per physical microphone. Fields: `sensor_id` (unique string), `pos_x`, `pos_y`, `pos_z` (ENU frame, metres), `registered_at`.

**`Shot`** — groups all sensor events for a single gunshot. Fields: `shot_id` (auto-generated or client-supplied), `status` (`open` | `solved` | `failed`), solver outputs (`Z_x/y/z`, `U_x/y/z`, `rmse`, `cond_j`), physical parameters (`mach`, `tau_c`), and `error_msg`.

**`SensorEvent`** — one acoustic measurement from one sensor. Fields: `dt_local` (Δt in seconds, must be > 0), `t_mb_utc` (optional GPS-quality UTC timestamp of MB), `clock_offset_s` (NTP/PTP correction, default 0), `confidence` (detector score in [0,1]). The pair `(shot, sensor)` is unique — a late retransmission replaces the earlier value.

### 3.3 REST API Endpoints (`fusion_node/api/views.py`)

| Method | URL | Purpose |
|--------|-----|---------|
| POST | `/api/sensors/` | Register or update a sensor position (idempotent upsert) |
| GET | `/api/sensors/` | List all registered sensors |
| POST | `/api/events/` | Submit one detection event |
| POST | `/api/localize/` | Force (re-)localization for a shot_id with optional parameter override |
| GET | `/api/result/<shot_id>/` | Retrieve localization result |
| GET | `/api/shots/` | List the 50 most recent shots (debug/dashboard) |

**POST `/api/events/`** is the primary hot path. Its logic:
1. Validate the `SensorEventSerializer` (checks field types and ranges).
2. Look up the sensor; reject with 404 if not registered.
3. Find or create a `Shot` via `_get_or_create_shot()` — uses the supplied `shot_id` hint, or auto-groups by `t_mb_utc` proximity within `SHOT_GROUP_WINDOW_S = 2.0 s`.
4. Upsert the `SensorEvent` (duplicate submissions are tolerated).
5. If `shot.events.count() >= MIN_SENSORS_TO_LOCALIZE` (default 6), call `_solve_and_store()` immediately (synchronous; no task queue).
6. Return the shot status and result (if solved) in the response.

### 3.4 Shot Grouping (`_get_or_create_shot`)

When sensors submit events without a `shot_id` the Fusion Node groups them by time proximity. An incoming event with `t_mb_utc = T` is assigned to an existing open Shot if all events already in that Shot have `|t − T| < 2.0 s`. Otherwise a new Shot is created with an auto-generated id (`shot_YYYYMMDD_HHMMSS_microseconds`). If a client provides an explicit `shot_id`, that string is used directly (useful in field-test scenarios where all nodes are NTP-synchronised and share a pre-agreed identifier).

### 3.5 Localization Solver (`fusion_node/api/localize.py`)

Wraps Algorithm C from `python/scenario_simulatorV2.py` for use inside Django. The public function is `run_algorithm_c()`.

**Algorithm A (baseline)** — single-pass linearised least squares. Treats the nonlinear forward model as linear by fixing the angles γ_k to an initial estimate. Fast but poor in the vertical direction due to near-planar sensor geometry.

**Algorithm B (iterative)** — alternating minimisation: iterates between solving for **Z** (linear, given γ) and updating γ (given **Z**). May diverge if the problem is ill-conditioned; a `div_thresh` guard detects this.

**Algorithm C (production)** — multi-start bounded Trust Region Reflective (TRF) NLS. Used by the Fusion Node:
1. Warm start: centroid of sensor array, zero elevation, east-pointing direction.
2. `n_random = 60` uniformly random restarts within bounds (Z_z ∈ [−5, 30] m, elevation ∈ [−60°, +60°]).
3. Bounds: Z_x, Z_y unbounded; Z_z ∈ [−5, 30] m; azimuth ∈ [−π, π]; elevation ∈ [−π/3, π/3].
4. Convergence tolerances: xtol = ftol = 10⁻¹².
5. Returns the run with lowest `cost = ½ Σr²`.

**Uncertainty Quantification** — at the final solution, a numerical Jacobian **J** (5×N, finite differences, ε = 10⁻⁶) is computed. The covariance matrix (J^T J)⁻¹ gives per-parameter standard deviations. The condition number κ(J) flags geometrically degenerate configurations; high κ (> 10⁵) indicates the localisation is unreliable.

---

## 4. Acoustic Event Detection

Two complementary detectors are implemented. They share the same Δt sign convention (Δt = t_MB − t_SW > 0).

### 4.1 CNN Detector (on-device, production)

**Model architecture** — 1-D convolutional network. Input: 960-sample (20 ms) window at 48 kHz. Output: 3-class softmax [P(MB), P(SW), P(BG)]. Trained on synthetic audio generated by `detection_model/make_dataset.py` and `train_model.py`. Model size: 44 kB (TFLite FlatBuffer, quantised). File: `detection_model/model/detector.tflite`.

**Sliding window** — hop size 480 samples = 10 ms. Each hop produces one inference call. The 10 ms hop sets the **timing floor**: Δt precision is ≥ 10 ms. This is acceptable for the localization problem (where Δt spans 10 ms – 1500 ms) but insufficient for sub-millisecond work.

**Per-window normalisation** — before inference, each 960-sample window is independently zero-meaned and unit-variance normalised: `x̃ = (x − μ) / (σ + 10⁻⁸)`. This makes the model invariant to microphone gain and ambient level.

**Training procedure** (outline):
- `synthetic_audio.py` synthesises Friedlander (MB) and N-wave (SW) pulses mixed with additive Gaussian noise at varying SNR (5–30 dB).
- `make_dataset.py` generates ~10 000 windows per class including background.
- `train_model.py` trains a Keras model and exports to TFLite via `TFLiteConverter`.

### 4.2 Matched Filter Detector (offline / high-accuracy)

Implemented in `detection_model/matched_filter.py`. Two templates:
- **Friedlander pulse** (MB template): `p(t) = (1 − t/τ_MB) exp(−t/τ_MB)`, τ_MB = 0.3 ms.
- **N-wave** (SW template): bipolar pulse with positive phase (τ1 = 0.1 ms), negative phase (τ2 = 0.15 ms), total duration δ = 0.3 ms.

**Correlation** — FFT cross-correlation via `fftconvolve(signal, template[::-1], 'valid')`. Output length = `len(signal) − len(template) + 1`.

**Adaptive threshold** — Median Absolute Deviation (MAD) noise estimator:

```
σ̂ = median(|corr|) / 0.6745
threshold = K · σ̂        (default K = 5)
```

The factor 0.6745 = Φ⁻¹(0.75) is the Gaussian consistency constant (median(|X|)/σ for X ~ N(0, σ²)). The threshold is robust to impulsive noise because the median is unaffected by the few large peaks that events produce.

**Sub-sample timing** — parabolic interpolation around each peak provides sub-sample (≈ 0.02 ms) timing accuracy. At SNR ≥ 15 dB, Δt RMSE < 0.025 ms.

**Streaming operation** — `MatchedFilterDetector.process_buffer()` maintains a history overlap of `max(len(tmb), len(tsw)) − 1` samples to detect events straddling buffer boundaries. The state machine (`idle` → `waiting_mb`) is identical in logic to the Android CNN detector but uses sample indices for timing.

**Detection performance** (from SNR sweep, Section 8 of the Detection Report):

| SNR (dB) | MF detection rate | MF Δt RMSE | CNN detection rate | CNN Δt RMSE |
|----------|------------------|------------|-------------------|-------------|
| 5 | 21.4% | — | 57.1% | 3.0 ms |
| 10 | 71.4% | 0.056 ms | 64.3% | 3.0 ms |
| 15 | 100% | 0.021 ms | 64.3% | 3.0 ms |
| 20 | 100% | 0.013 ms | 85.7% | 3.0 ms |
| 25 | 100% | 0.011 ms | 92.9% | 3.0 ms |
| 30 | 100% | 0.009 ms | 100% | 3.0 ms |

The 3.0 ms floor on CNN Δt error is a consequence of the 10 ms hop (quantisation to the nearest window centre). The recommended production architecture is a two-stage pipeline: CNN as a low-latency trigger to flag candidate windows, followed by a narrow-window matched filter for precise Δt measurement.

---

## 5. Android Sensor Node

### 5.1 Stack

| Component | Technology |
|-----------|-----------|
| Language | Java 17 (source/target) |
| Min SDK | 26 (Android 8.0) |
| Target SDK | 34 (Android 14) |
| Build system | Gradle 8.10 + AGP 8.3.0 |
| ML inference | TensorFlow Lite 2.13.0 |
| HTTP client | OkHttp 4.12.0 |
| JSON | Gson 2.10.1 |
| Location | Google Play Services Location 21.0.1 |

### 5.2 Package Structure

```
com.example.sensornode
├── MainActivity.java          — configuration UI + service lifecycle
├── SensorService.java         — foreground service (owns all resources)
├── AudioProcessor.java        — 48 kHz capture + CNN inference + state machine
├── EventSender.java           — async HTTP POST of detection events
├── SensorRegistrar.java       — async HTTP POST of sensor position at startup
└── model/
    └── DetectionEvent.java    — POJO matching the Fusion Node serializer
```

Assets: `assets/detector.tflite` (44 kB; not compressed by aapt, loaded via `MappedByteBuffer`).

### 5.3 Service Lifecycle

`MainActivity` starts/stops `SensorService` via `startForegroundService()` / `stopService()`. The service must be a **foreground service** with `android:foregroundServiceType="microphone"` (required from Android 9+; permission `FOREGROUND_SERVICE_MICROPHONE` required from Android 14+). The foreground notification uses `android.R.drawable.ic_btn_speak_now` and is `ongoing = true` to prevent dismissal.

The service returns `START_STICKY` from `onStartCommand`, so Android will restart it if killed by the system. On restart, `SharedPreferences` provides the last-saved configuration.

### 5.4 TFLite Model Loading

```java
android.content.res.AssetFileDescriptor fd = getAssets().openFd("detector.tflite");
FileInputStream fis = new FileInputStream(fd.getFileDescriptor());
FileChannel channel = fis.getChannel();
MappedByteBuffer buf = channel.map(FileChannel.MapMode.READ_ONLY,
                                    fd.getStartOffset(), fd.getDeclaredLength());
Interpreter tflite = new Interpreter(buf);
```

The `aaptOptions { noCompress "tflite" }` directive in `app/build.gradle` is mandatory; without it aapt compresses the asset, and the `MappedByteBuffer` path fails with a malformed FlatBuffer error.

### 5.5 Audio Capture and CNN Inference (`AudioProcessor.java`)

`AudioRecord` is configured as:
- Source: `MIC`
- Rate: 48 000 Hz
- Channel: `CHANNEL_IN_MONO`
- Encoding: `ENCODING_PCM_16BIT`
- Buffer: `max(minBufferSize, 4 × HOP_SAMP × 2 bytes)`

The capture thread runs at `Thread.MAX_PRIORITY` to reduce scheduling jitter. Each 10 ms hop (480 samples) is read, appended to a 960-sample sliding window, normalised, and fed to the TFLite interpreter. TFLite buffers `float[1][960][1]` (input) and `float[1][3]` (output) are allocated once at construction to avoid per-hop GC pressure.

**Timing** — `SystemClock.elapsedRealtimeNanos()` is sampled immediately after each `AudioRecord.read()` returns. The window centre timestamp is:

```java
long centreNs = readEndNs - NS_PER_HOP / 2;
```

This is a first-order approximation; actual read latency varies by ~1 ms depending on HAL implementation.

**UTC conversion** — at construction, a reference pair `(epochMs, nanoRef)` is captured where `epochMs = System.currentTimeMillis()` (wall clock) and `nanoRef = SystemClock.elapsedRealtimeNanos()` (monotonic). All subsequent timestamps use:

```java
double tUtcSecs = (epochMs + (centreNs - nanoRef) / 1_000_000.0) / 1000.0;
```

This avoids system-clock jumps during NTP corrections. The `clock_offset_s` field in the event POJO is always 0.0 in the current version; PTP/NTP correction would populate this field.

### 5.6 SW→MB State Machine

The state machine enforces the physical ordering (SW arrives before MB):

```
IDLE
  │  P(SW) ≥ 0.90
  ▼
WAITING_MB  (stores t_SW, P(SW))
  │  P(MB) ≥ 0.90  AND  10ms ≤ Δt ≤ 1500ms
  ▼
emit DetectionEvent, IDLE

WAITING_MB  (Δt > 1500ms)  →  IDLE (timeout; optional re-entry if current window has SW)
```

A 2-second post-event cooldown (`COOLDOWN_NS = 2 × 10⁹ ns`) prevents duplicate events from the same shot.

### 5.7 Event Transmission (`EventSender.java`)

`DetectionEvent` fields:
- `sensor_id` — string; matches the registered sensor
- `shot_id` — always `null` in the current version (auto-grouping by the Fusion Node)
- `dt_local` — float, seconds (Δt = t_MB − t_SW)
- `t_mb_utc` — double, UTC epoch seconds of the MB window centre
- `clock_offset_s` — float, always 0.0 (NTP correction not yet implemented)
- `confidence` — float, `min(P(SW), P(MB))`

`EventSender.send()` calls `OkHttpClient.newCall(request).enqueue(callback)` — fully asynchronous, fire-and-forget. Network failures are logged but not retried. For production use, a retry queue (e.g., using `WorkManager`) should be added.

### 5.8 Sensor Registration (`SensorRegistrar.java`)

At service start, a one-time async POST to `/api/sensors/` registers the sensor position:

```json
{ "sensor_id": "phone_01", "pos_x": 0.0, "pos_y": 0.0, "pos_z": 1.5 }
```

The Fusion Node upserts the position (existing records are overwritten), so the phone can be moved and re-registered without database cleanup.

### 5.9 Configuration (SharedPreferences)

All configuration is saved to the `"sensor_prefs"` preference file. Keys defined as constants in `SensorService`:

| Key | Default | Meaning |
|-----|---------|---------|
| `server_url` | `http://192.168.1.50:8000` | Fusion Node base URL |
| `sensor_id` | `phone_01` | Node identifier |
| `pos_x` | `0.0` | ENU X position [m] |
| `pos_y` | `0.0` | ENU Y position [m] |
| `pos_z` | `1.5` | ENU Z position [m] |

---

## 6. Coordinate System Convention

All positions — sensor, shooter, and bullet direction — are expressed in an **ENU (East-North-Up)** local frame, with origin set by the operator before each deployment. Units are metres.

- **Z** = [Z_x, Z_y, Z_z]: shooter position
- **U** = [U_x, U_y, U_z]: bullet direction (unit vector, pointing away from the muzzle)
- **S_k** = [x, y, z]: sensor k position

The solver bounds `Z_z ∈ [−5, 30]` m assume the shooter is on the ground or in a building at most 10 storeys high. Extend this range for elevated sniper positions or urban canyons.

---

## 7. Build and Deployment

### 7.1 Fusion Node

```bash
cd fusion_node
pip install django djangorestframework scipy numpy
python manage.py migrate
python manage.py runserver 0.0.0.0:8000
```

For production: replace SQLite with PostgreSQL (set `DATABASES`), set `DEBUG = False`, set `SECRET_KEY` from environment, and run behind Gunicorn + nginx.

Key settings in `fusion/settings.py`:
- `SHOT_GROUP_WINDOW_S`: time window for auto-grouping events into a shot (2.0 s)
- `MIN_SENSORS_TO_LOCALIZE`: minimum events before auto-solve triggers (6)
- `DEFAULT_MACH`: bullet Mach number (2.67)
- `DEFAULT_TAU_C`: air temperature in °C (25.0)
- `DEFAULT_N_RANDOM`: multi-start restarts for Algorithm C (60)

### 7.2 Android App

Prerequisites:
- Android Studio Meerkat 2024.3.1+ (or command-line tools)
- Android SDK 34, build-tools, Gradle 8.10
- JDK 17 (Android Studio's bundled JBR works; system JRE is insufficient)

Build from command line (set `JAVA_HOME` to Android Studio's JBR):
```bash
cd android-sensor
JAVA_HOME=/path/to/android-studio/jbr \
ANDROID_SDK_ROOT=/path/to/android-sdk \
./gradlew assembleDebug
```

The APK is at `app/build/outputs/apk/debug/app-debug.apk`.

To replace the TFLite model:
1. Retrain and export a new `detector.tflite`.
2. Copy to `app/src/main/assets/detector.tflite`.
3. Verify the input shape is still `[1, 960, 1]` and output is `[1, 3]`; if changed, update `WINDOW_SAMP` and the output index assignments in `AudioProcessor.java`.

---

## 8. Extension Points

### 8.1 Matched Filter on Device
Replace the CNN inference in `AudioProcessor.run()` with a call to a native matched-filter library (NDK, C/C++) or port `matched_filter.py` to Java. This would reduce the Δt floor from 10 ms to < 0.1 ms. The recommended architecture is CNN as a trigger (cheap, robust) + narrow-window matched filter for precision timing (see Section 9 of the Detection Report).

### 8.2 GPS-Quality Timestamps
Populate `clock_offset_s` by comparing `System.currentTimeMillis()` to an NTP server or GPS PPS signal. The Fusion Node already stores this field and the solver can use it to correct each sensor's time base.

### 8.3 TDOA Mode
When sensors share a sufficiently accurate time base (< 1 ms sync error), the absolute `t_mb_utc` values can be used for Time-Difference-of-Arrival (TDOA) localization, which does not require the forward model and is independent of the Mach number assumption. The `SensorEvent.t_mb_utc` field is already stored for this purpose.

### 8.4 Event Retry Queue
Replace the fire-and-forget OkHttp callback in `EventSender` with `WorkManager`-backed jobs so that events are not lost when the network is temporarily unavailable during field operations.

### 8.5 Multiple Concurrent Shots
The current Fusion Node groups shots by `t_mb_utc` proximity. In scenarios with multiple simultaneous shots (< 2 s apart), each sensor's detection must carry an unambiguous `shot_id`. The cleanest solution is to embed a pre-agreed shot identifier in an out-of-band coordination channel (e.g., a shared clock trigger) and pass it in the `shot_id` field of each event.

### 8.6 Solver Parameter Tuning
`DEFAULT_N_RANDOM = 60` was chosen for a balance of speed and robustness on the benchmark 7-sensor dataset. For fewer sensors or adversarial geometries, increase to 200–300 (the offline solver uses 300). The warm start from Algorithm A substantially reduces the needed restarts in practice.

### 8.7 Elevation Constraint
When the terrain is known to be flat, adding a Tikhonov regularisation penalty on Z_z (already implemented as `lambda_z` in the offline `algorithm_C()`) reduces height estimation error significantly. Set `lambda_z > 0` and `z_prior = 0.0` to pin Z_z near ground level.

---

## 9. Key Invariants

| Invariant | Where enforced |
|-----------|---------------|
| SW arrives before MB: Δt > 0 | `AudioProcessor` state machine; `SensorEvent.dt_local` is stored as-is but the sign is physically guaranteed |
| Δt in [10 ms, 1500 ms] | `AudioProcessor` constants `MIN_DT_NS`, `MAX_DT_NS`; also checked by `MatchedFilterDetector` |
| At least 6 sensors before solve | `settings.MIN_SENSORS_TO_LOCALIZE` |
| TFLite input normalised per window | `AudioProcessor.run()` lines computing `mean`/`std` before `tfliteInput` fill |
| `detector.tflite` not compressed | `app/build.gradle` `aaptOptions.noCompress "tflite"` |
| Foreground service declared with `microphone` type | `AndroidManifest.xml` |
