"""
Synthetic audio generator for acoustic sniper localization training data.

Generates physically-motivated single-channel PCM waveforms (48 kHz, float32)
containing muzzle blast (Friedlander pulse) and shockwave (N-wave) events at
precise, known arrival times derived from the scenario simulator.

Usage example
-------------
>>> import sys; sys.path.insert(0, '../python')
>>> from scenario_simulatorV2 import build_scenarios, sound_speed
>>> from synthetic_audio import generate_all_signals
>>>
>>> scenarios = build_scenarios()
>>> for sc in scenarios:
...     sc.simulate()
>>>
>>> signals = generate_all_signals(scenarios[0], snr_db=20)
>>> # signals is dict keyed by sensor index:  {0: np.ndarray, 1: np.ndarray, ...}
>>> t_mb_sensor0 = scenarios[0].t_mb[0]  # absolute arrival time at sensor 0
>>> peak_idx = np.argmax(np.abs(signals[0]))
>>> assert abs(peak_idx / 48000 - t_mb_sensor0) < 1e-3  # within 1 ms
"""

from __future__ import annotations

import numpy as np
from typing import Optional
import wave
import os


# ---------------------------------------------------------------------------
# Pulse templates (vectorised over a time array centred on the event)
# ---------------------------------------------------------------------------

def friedlander(t: np.ndarray, tau: float = 3e-4) -> np.ndarray:
    """
    Friedlander pressure pulse — model for the muzzle blast.

        p(t) = (1 - t/tau) * exp(-t/tau)   for t >= 0, else 0

    Parameters
    ----------
    t   : time array relative to pulse onset [seconds]
    tau : decay time constant (default 0.3 ms)

    Returns
    -------
    Pressure waveform, normalised so peak = 1.
    """
    out = np.where(t >= 0, (1.0 - t / tau) * np.exp(-t / tau), 0.0)
    peak = np.max(np.abs(out))
    if peak > 0:
        out /= peak
    return out


def n_wave(t: np.ndarray,
           tau1: float = 1e-4,
           tau2: float = 1.5e-4,
           delta: float = 3e-4) -> np.ndarray:
    """
    N-wave pressure pulse — model for the ballistic shockwave.

    Piece-wise definition:
        0 <= t <= delta :  A * t * exp(-t / tau1)
        t  >  delta     :  A * [delta*exp(-delta/tau1)
                                - 0.3*(t-delta)*exp(-(t-delta)/tau2)]
        t  <  0         :  0

    The two pieces are joined continuously at t = delta.

    Parameters
    ----------
    t     : time array relative to pulse onset [seconds]
    tau1  : rise time constant (default 0.1 ms)
    tau2  : tail time constant (default 0.15 ms)
    delta : transition time   (default 0.3 ms)

    Returns
    -------
    Pressure waveform, normalised so |peak| = 1.
    """
    out = np.zeros_like(t, dtype=float)

    # Leading shock (0 <= t <= delta)
    mask1 = (t >= 0) & (t <= delta)
    out[mask1] = t[mask1] * np.exp(-t[mask1] / tau1)

    # Junction value (ensures continuity)
    v_junction = delta * np.exp(-delta / tau1)

    # Rarefaction tail (t > delta)
    mask2 = t > delta
    dt = t[mask2] - delta
    out[mask2] = v_junction - 0.3 * dt * np.exp(-dt / tau2)

    peak = np.max(np.abs(out))
    if peak > 0:
        out /= peak
    return out


# ---------------------------------------------------------------------------
# Absolute arrival times for a scenario
# ---------------------------------------------------------------------------

def _compute_arrivals(scenario) -> tuple[np.ndarray, np.ndarray]:
    """
    Return absolute MB and SW arrival times (seconds) for every sensor.

    The simulator stores Δt_k = t_MB_k - t_SW_k.  We pin t_MB at sensor 0
    to a fixed reference offset (100 ms), then propagate across sensors using
    the travel-time differences implied by the forward model.

    Returns
    -------
    t_mb : (N,) absolute muzzle-blast arrival times [s]
    t_sw : (N,) absolute shockwave arrival times    [s]
    """
    from scenario_simulatorV2 import sound_speed, mach_angle

    sc = scenario
    c     = sound_speed(sc.tau)
    theta = mach_angle(sc.M)

    diffs = sc.S - sc.Z_true                          # (N, 3)
    r     = np.linalg.norm(diffs, axis=1)             # (N,)

    # Muzzle blast: spherical wave travel time
    t_mb = r / c

    # Shockwave travel time (same physics as forward())
    from scenario_simulatorV2 import normalise
    U = normalise(sc.U_true)
    cos_g = np.clip((diffs @ U) / r, -1.0, 1.0)
    gamma = np.arccos(cos_g)
    t_sw_raw = r * np.sin(theta + gamma) / c          # time from shot to SW arrival

    # Δt_k = t_mb - t_sw_raw  (same sign convention as forward())
    # Absolute times: add a common offset so first MB arrives at T_OFFSET
    T_OFFSET = 0.10  # 100 ms padding before earliest event
    t_zero = np.min(t_mb) - T_OFFSET
    t_mb_abs = t_mb - t_zero
    t_sw_abs = t_sw_raw - t_zero  # SW arrives BEFORE MB (t_sw < t_mb) → negative if t_zero set by t_mb

    # Guard: if any SW would be at negative time, shift everything
    if np.any(t_sw_abs < 0.01):
        extra = -np.min(t_sw_abs) + 0.05
        t_mb_abs += extra
        t_sw_abs += extra

    return t_mb_abs, t_sw_abs


# ---------------------------------------------------------------------------
# Core signal generator
# ---------------------------------------------------------------------------

def generate_sensor_signal(
    t_mb: float,
    t_sw: float,
    duration: float,
    fs: int = 48_000,
    bg_noise: Optional[np.ndarray] = None,
    snr_db: float = 20.0,
    r: float = 1.0,
    amplitude_mb: float = 0.9,
    amplitude_sw: float = 0.6,
) -> np.ndarray:
    """
    Generate a single-channel float32 signal containing muzzle blast and
    shockwave at the specified absolute arrival times.

    Parameters
    ----------
    t_mb        : absolute MB arrival time [seconds]
    t_sw        : absolute SW arrival time [seconds]
    duration    : total signal length [seconds]
    fs          : sample rate (default 48 000 Hz)
    bg_noise    : optional background noise array (same length as output);
                  if None, white Gaussian noise is generated internally
    snr_db      : signal-to-noise ratio in dB  (20·log10(A_signal/A_noise))
                  ignored when bg_noise is None and snr_db is None
    r           : slant range from shooter to sensor [metres];
                  amplitudes scale as 1/r
    amplitude_mb: reference amplitude of MB at r=1 m (default 0.9)
    amplitude_sw: reference amplitude of SW at r=1 m (default 0.6)

    Returns
    -------
    signal : 1-D float32 numpy array of length round(duration * fs)
    """
    n_samples = int(round(duration * fs))
    clean = np.zeros(n_samples, dtype=np.float64)

    r = max(r, 0.01)  # avoid division by zero
    A_mb = amplitude_mb / r
    A_sw = amplitude_sw / r

    # Pulse templates are evaluated on a window long enough to capture the decay
    # (10 × tau, but at least 5 ms)
    pulse_win = max(int(0.005 * fs), 256)  # 5 ms window

    def _insert(pulse_fn, t_onset, amplitude, **kw):
        """Insert a pulse centred at t_onset into `clean`."""
        idx_onset = int(round(t_onset * fs))
        if idx_onset < 0 or idx_onset >= n_samples:
            return  # event outside signal window — silently skip
        t_rel = np.arange(pulse_win) / fs  # 0 … pulse_win/fs
        pulse = amplitude * pulse_fn(t_rel, **kw)
        end   = min(idx_onset + pulse_win, n_samples)
        clean[idx_onset:end] += pulse[: end - idx_onset]

    _insert(friedlander, t_mb, A_mb)
    _insert(n_wave,      t_sw, A_sw)

    # ------------------------------------------------------------------
    # Noise
    # ------------------------------------------------------------------
    A_signal = float(np.max(np.abs(clean))) if np.any(clean != 0) else 1.0

    if bg_noise is None:
        rng = np.random.default_rng()
        noise = rng.standard_normal(n_samples)
    else:
        noise = np.asarray(bg_noise, dtype=np.float64)
        if len(noise) < n_samples:
            # tile if too short
            reps = int(np.ceil(n_samples / len(noise)))
            noise = np.tile(noise, reps)
        noise = noise[:n_samples].copy()

    # Normalise noise to achieve target SNR
    A_noise_current = float(np.std(noise))
    if A_noise_current < 1e-12:
        A_noise_current = 1.0
    A_noise_target = A_signal / (10.0 ** (snr_db / 20.0))
    noise *= A_noise_target / A_noise_current

    signal = (clean + noise).astype(np.float32)
    return signal


# ---------------------------------------------------------------------------
# Batch generator for a full Scenario
# ---------------------------------------------------------------------------

def generate_all_signals(
    scenario,
    fs: int = 48_000,
    snr_db: float = 20.0,
    margin: float = 0.10,
    seed: Optional[int] = None,
) -> dict[int, np.ndarray]:
    """
    Generate waveforms for every sensor in `scenario`.

    `scenario.simulate()` must have been called before this function.

    Parameters
    ----------
    scenario : Scenario instance (from scenario_simulatorV2)
    fs       : sample rate [Hz]
    snr_db   : target SNR [dB]
    margin   : extra silence added at the start and end [seconds]
    seed     : optional RNG seed for reproducible noise

    Returns
    -------
    dict mapping sensor_index -> 1-D float32 numpy array
    Also sets  scenario.signals  and  scenario.t_mb / scenario.t_sw
    attributes for downstream use.
    """
    if scenario.delta_t_true is None:
        raise RuntimeError("Call scenario.simulate() before generate_all_signals().")

    rng = np.random.default_rng(seed)
    t_mb_abs, t_sw_abs = _compute_arrivals(scenario)

    # Signal duration: from first SW to last MB + margin on both ends
    t_start = min(t_sw_abs.min(), t_mb_abs.min()) - margin
    t_end   = max(t_sw_abs.max(), t_mb_abs.max()) + margin
    duration = t_end - t_start
    n_samples = int(round(duration * fs))

    # Shift arrival times so signal starts at t=0
    t_mb_rel = t_mb_abs - t_start
    t_sw_rel = t_sw_abs - t_start

    diffs = scenario.S - scenario.Z_true
    ranges = np.linalg.norm(diffs, axis=1)

    signals: dict[int, np.ndarray] = {}
    for k in range(len(scenario.S)):
        bg_noise = rng.standard_normal(n_samples).astype(np.float64)
        signals[k] = generate_sensor_signal(
            t_mb=t_mb_rel[k],
            t_sw=t_sw_rel[k],
            duration=duration,
            fs=fs,
            bg_noise=bg_noise,
            snr_db=snr_db,
            r=ranges[k],
        )

    # Attach to scenario for downstream inspection
    scenario.signals  = signals
    scenario.t_mb_rel = t_mb_rel   # relative to signal start
    scenario.t_sw_rel = t_sw_rel
    scenario.t_mb     = t_mb_abs   # absolute (with shot at ~T_OFFSET)
    scenario.t_sw     = t_sw_abs
    scenario.sig_duration = duration
    scenario.sig_fs       = fs

    return signals


# ---------------------------------------------------------------------------
# WAV export helpers
# ---------------------------------------------------------------------------

def save_wav(signal: np.ndarray, path: str, fs: int = 48_000) -> None:
    """
    Write a float32 signal to a 16-bit PCM WAV file.

    Clips to [-1, 1] and scales to int16 range.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = np.clip(signal, -1.0, 1.0)
    pcm_int16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(fs)
        wf.writeframes(pcm_int16.tobytes())


def save_all_wavs(scenario, out_dir: str) -> None:
    """
    Save every sensor's waveform from scenario.signals to WAV files.

    Files are named:  sc{id:02d}_sensor{k:02d}.wav
    """
    if not hasattr(scenario, 'signals'):
        raise RuntimeError("Call generate_all_signals() first.")
    os.makedirs(out_dir, exist_ok=True)
    for k, sig in scenario.signals.items():
        fname = os.path.join(out_dir, f"sc{scenario.id:02d}_sensor{k:02d}.wav")
        save_wav(sig, fname, fs=scenario.sig_fs)


# ---------------------------------------------------------------------------
# Self-test / smoke test
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """
    Basic acceptance test — run with  python synthetic_audio.py

    Checks:
    1. Global peak is within 1 ms of the NEAREST event (MB or SW).
    2. The local peak near the MB onset is within 1 ms of t_mb.
    3. Measured SNR at the MB window is within ±3 dB of the target.
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
    from scenario_simulatorV2 import build_scenarios

    print("Building scenarios ...")
    scenarios = build_scenarios()
    sc = scenarios[0]   # S01-North
    sc.simulate()

    print(f"  Scenario: {sc.name}  ({len(sc.S)} sensors)")
    signals = generate_all_signals(sc, snr_db=20, seed=42)

    fs       = sc.sig_fs
    pulse_ms = 5   # window (ms) to look for local peak around each event

    print(f"  Signal duration: {sc.sig_duration*1000:.1f} ms  "
          f"({len(signals[0])} samples @ {fs} Hz)")

    all_ok = True
    for k in range(len(sc.S)):
        sig  = signals[k]
        t_mb = sc.t_mb_rel[k]
        t_sw = sc.t_sw_rel[k]

        # --- global peak: must be within 1 ms of the NEAREST event ---
        global_peak_idx = int(np.argmax(np.abs(sig)))
        global_peak_t   = global_peak_idx / fs
        err_from_mb = abs(global_peak_t - t_mb) * 1000.0
        err_from_sw = abs(global_peak_t - t_sw) * 1000.0
        global_ok = min(err_from_mb, err_from_sw) < 1.0

        # --- local MB peak: look in ±pulse_ms window around t_mb ---
        hw = int(pulse_ms * 1e-3 * fs)
        i0 = max(0, int(t_mb * fs) - hw)
        i1 = min(len(sig), int(t_mb * fs) + hw)
        local_mb_idx = i0 + int(np.argmax(np.abs(sig[i0:i1])))
        local_mb_err_ms = abs(local_mb_idx / fs - t_mb) * 1000.0
        local_ok = local_mb_err_ms < 1.0

        # --- SNR: max|sig| in [t_mb-2ms, t_mb+2ms] vs std before SW ---
        t_earliest = min(t_mb, t_sw)
        bg_end = max(0, int(t_earliest * fs) - int(0.005 * fs))
        win2 = int(0.004 * fs)
        im0 = max(0, int(t_mb * fs) - win2 // 2)
        im1 = min(len(sig), im0 + win2)
        A_sig = float(np.max(np.abs(sig[im0:im1])))
        if bg_end > 100:
            A_noise  = float(np.std(sig[:bg_end])) + 1e-12
            meas_snr = 20.0 * np.log10(A_sig / A_noise)
        else:
            meas_snr = float('nan')
        snr_ok = np.isnan(meas_snr) or abs(meas_snr - 20.0) < 3.0

        ok = global_ok and local_ok and snr_ok
        if not ok:
            all_ok = False
        tag = "OK" if ok else "FAIL"
        print(f"  Sensor {k}: "
              f"global_err=min({err_from_mb:.2f},{err_from_sw:.2f}) ms  "
              f"local_MB_err={local_mb_err_ms:.3f} ms  "
              f"SNR~{meas_snr:.1f} dB  [{tag}]")

    if all_ok:
        print("\n  All checks passed.")
    else:
        print("\n  Some checks FAILED — review pulse insertion logic.")
        sys.exit(1)


if __name__ == '__main__':
    _self_test()
