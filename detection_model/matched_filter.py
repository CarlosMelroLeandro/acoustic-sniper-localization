"""
Matched-filter acoustic event detector for muzzle blast (MB) and shockwave (SW).

Two independent matched filters (one per pulse template) run on a sliding
window over the audio stream.  Adaptive thresholds are derived from the
median absolute value of the correlation output (robust to impulsive noise).
Parabolic interpolation gives sub-sample arrival-time precision.

Classes
-------
MatchedFilterDetector   — streaming detector, processes one buffer at a time
detect_signal           — convenience wrapper for offline (non-streaming) use
make_templates          — build MB and SW templates from the physics models

Usage example
-------------
>>> fs = 48_000
>>> tmb, tsw = make_templates(duration_ms=2.0, fs=fs)
>>> det = MatchedFilterDetector(tmb, tsw, sample_rate=fs, threshold_factor=6.0)
>>>
>>> # stream 10-ms buffers
>>> for buf in audio_stream:
...     events = det.process_buffer(buf)
...     for e in events:
...         print(e)   # {'t_mb', 'dt', 'snr_mb', 'snr_sw'}
"""

from __future__ import annotations

import numpy as np
from collections import deque
from scipy.signal import fftconvolve
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Template factory
# ─────────────────────────────────────────────────────────────────────────────

def make_templates(duration_ms: float = 2.0,
                   fs: int = 48_000,
                   tau_mb: float = 3e-4,
                   tau1_sw: float = 1e-4,
                   tau2_sw: float = 1.5e-4,
                   delta_sw: float = 3e-4) -> tuple[np.ndarray, np.ndarray]:
    """
    Build normalised Friedlander (MB) and N-wave (SW) templates.

    Returns two float32 arrays of length round(duration_ms * fs / 1000).
    """
    import os, sys
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    from synthetic_audio import friedlander, n_wave

    n = int(round(duration_ms * 1e-3 * fs))
    t = np.arange(n) / fs
    tmb = friedlander(t, tau=tau_mb).astype(np.float32)
    tsw = n_wave(t, tau1=tau1_sw, tau2=tau2_sw, delta=delta_sw).astype(np.float32)
    return tmb, tsw


# ─────────────────────────────────────────────────────────────────────────────
# Core helpers
# ─────────────────────────────────────────────────────────────────────────────

def _correlate(signal: np.ndarray, template: np.ndarray) -> np.ndarray:
    """
    Matched-filter output: cross-correlation via FFT.

    Equivalent to sliding dot product of signal with template (not reversed),
    implemented as fftconvolve(signal, template[::-1], 'valid').
    Output length = len(signal) - len(template) + 1.
    """
    return fftconvolve(signal, template[::-1], mode='valid').astype(np.float32)


_GAUSS_CONSISTENCY = 0.6745  # median(|X|) / σ for X ~ N(0,σ²)


def _noise_estimate(corr: np.ndarray) -> float:
    """
    Robust σ estimate of the matched-filter noise floor.

    Uses the MAD consistency factor: σ̂ = median(|corr|) / 0.6745.
    This gives an unbiased σ estimate for Gaussian noise while being
    insensitive to the isolated large peaks produced by real events.
    The threshold is then K·σ̂, so threshold_factor has a direct
    statistical meaning (K standard deviations).
    """
    if len(corr) < 10:
        return float(np.std(corr)) + 1e-9
    return float(np.median(np.abs(corr)) / _GAUSS_CONSISTENCY) + 1e-9


def _find_peaks(corr: np.ndarray,
                threshold: float) -> list[tuple[float, float]]:
    """
    Detect local maxima > threshold and refine with parabolic interpolation.

    Starts at i=0 so that events landing exactly at the buffer boundary are
    not silently missed (the buffer-overlap history guarantees i>0 for events
    that started in the previous buffer).

    Returns list of (sub-sample index, peak value) tuples, sorted by index.
    """
    peaks: list[tuple[float, float]] = []
    n = len(corr)
    i = 0
    while i < n:
        v = corr[i]
        left  = float(corr[i - 1]) if i > 0     else -np.inf
        right = float(corr[i + 1]) if i < n - 1 else -np.inf
        if v > threshold and v >= left and v >= right:
            # Parabolic interpolation (only meaningful when both neighbours exist)
            if 0 < i < n - 1:
                a, b, c = float(corr[i - 1]), float(v), float(corr[i + 1])
                denom = a - 2.0 * b + c
                delta = (a - c) / (2.0 * denom) if abs(denom) > 1e-12 else 0.0
                delta = float(np.clip(delta, -0.5, 0.5))
            else:
                delta = 0.0
            peaks.append((i + delta, v))
            i += 1
        else:
            i += 1
    return peaks


# ─────────────────────────────────────────────────────────────────────────────
# Streaming detector
# ─────────────────────────────────────────────────────────────────────────────

class MatchedFilterDetector:
    """
    Streaming matched-filter detector.  Call process_buffer() with successive
    audio buffers.  State is preserved across calls.

    Parameters
    ----------
    template_mb      : 1-D float array — Friedlander pulse template
    template_sw      : 1-D float array — N-wave template
    sample_rate      : audio sample rate [Hz]
    threshold_factor : K in T = K * σ̂_noise  (default 5, i.e. 5-σ threshold)
    min_sw_delay     : minimum MB-to-SW interval [s]  (default 10 ms)
    max_sw_delay     : maximum MB-to-SW interval [s]  (default 1.5 s)
    noise_window_s   : rolling window for noise estimation [s]  (default 0.5)
    """

    def __init__(self,
                 template_mb,
                 template_sw,
                 sample_rate:       int   = 48_000,
                 threshold_factor:  float = 5.0,
                 min_sw_delay:      float = 0.010,
                 max_sw_delay:      float = 1.500,
                 noise_window_s:    float = 0.5):

        self.tmb = np.asarray(template_mb, dtype=np.float32)
        self.tsw = np.asarray(template_sw, dtype=np.float32)
        self.fs  = int(sample_rate)
        self.K   = float(threshold_factor)
        self.min_sw = int(min_sw_delay * sample_rate)
        self.max_sw = int(max_sw_delay * sample_rate)

        # History length = max(template) - 1 so each buffer overlap is large
        # enough to catch events straddling the boundary.
        self._hist_len = max(len(self.tmb), len(self.tsw)) - 1
        self._history  = np.zeros(self._hist_len, dtype=np.float32)

        # Rolling noise buffers — only filled while in idle state
        _nbuf = int(noise_window_s * sample_rate)
        self._noise_buf_mb: deque[float] = deque(maxlen=_nbuf)
        self._noise_buf_sw: deque[float] = deque(maxlen=_nbuf)
        self._noise_est_mb: float = 1e-6
        self._noise_est_sw: float = 1e-6

        # State machine
        self._state       = 'idle'   # 'idle' | 'waiting_sw'
        self._t_mb_abs    = 0        # absolute sample index of pending MB
        self._snr_mb_held = 0.0

        # Absolute sample counter: index of the first sample in the next buffer
        self._sample_cnt  = 0

    # ── noise ─────────────────────────────────────────────────────────────────

    def _update_noise(self, corr_mb: np.ndarray, corr_sw: np.ndarray) -> None:
        self._noise_buf_mb.extend(corr_mb.tolist())
        self._noise_buf_sw.extend(corr_sw.tolist())
        if len(self._noise_buf_mb) >= 50:
            self._noise_est_mb = _noise_estimate(
                np.fromiter(self._noise_buf_mb, dtype=np.float32))
            self._noise_est_sw = _noise_estimate(
                np.fromiter(self._noise_buf_sw, dtype=np.float32))

    # ── state machine ─────────────────────────────────────────────────────────

    def _run_state_machine(self,
                           peaks_mb: list[tuple[float, float]],
                           peaks_sw: list[tuple[float, float]],
                           buf_offset: int) -> list[dict]:
        """
        Process detected peaks through the physically-correct SW→MB state
        machine.  The shockwave (supersonic Mach cone) always arrives before
        the muzzle blast (spherical wave) so Δt = t_MB − t_SW > 0.

        States
        ------
        idle        : waiting for a SW peak (first event)
        waiting_mb  : SW detected, waiting for MB within [min_sw, max_sw]
        """
        abs_mb = [(buf_offset + p, v) for p, v in peaks_mb]
        abs_sw = [(buf_offset + p, v) for p, v in peaks_sw]

        all_peaks = [('MB', t, v) for t, v in abs_mb] + \
                    [('SW', t, v) for t, v in abs_sw]
        all_peaks.sort(key=lambda x: x[1])

        events: list[dict] = []

        for kind, t_abs, v in all_peaks:

            if self._state == 'idle':
                if kind == 'SW':                    # SW is the first event
                    self._state       = 'waiting_mb'
                    self._t_mb_abs    = t_abs       # reuse field to store t_sw
                    self._snr_mb_held = v / self._noise_est_sw

            elif self._state == 'waiting_mb':
                t_sw_abs = self._t_mb_abs           # stored t_sw
                dt = t_abs - t_sw_abs               # positive: MB after SW

                # Hard timeout — discard SW and restart
                if dt > self.max_sw:
                    self._state = 'idle'
                    if kind == 'SW':
                        self._state       = 'waiting_mb'
                        self._t_mb_abs    = t_abs
                        self._snr_mb_held = v / self._noise_est_sw
                    continue

                if kind == 'MB' and self.min_sw <= dt <= self.max_sw:
                    events.append({
                        't_mb':   float(t_abs / self.fs),       # absolute MB time
                        'dt':     float(dt / self.fs),          # Δt = t_MB − t_SW
                        'snr_mb': float(v / self._noise_est_mb),
                        'snr_sw': float(self._snr_mb_held),
                    })
                    self._state = 'idle'

        return events

    # ── public API ────────────────────────────────────────────────────────────

    def process_buffer(self, audio_buffer: np.ndarray) -> list[dict]:
        """
        Process one audio buffer and return any completed shot events.

        Parameters
        ----------
        audio_buffer : 1-D float32 array, samples in [-1, 1]

        Returns
        -------
        list of dicts, each with keys:
            t_mb   : float  — absolute MB arrival time [s]
            dt     : float  — Δt = t_SW − t_MB [s]  (> 0 means SW after MB)
            snr_mb : float  — peak correlation / noise estimate for MB
            snr_sw : float  — peak correlation / noise estimate for SW
        """
        buf = np.asarray(audio_buffer, dtype=np.float32)
        n   = len(buf)

        # Extend with overlap history
        extended = np.concatenate([self._history, buf])

        # Matched-filter outputs
        corr_mb = _correlate(extended, self.tmb)
        corr_sw = _correlate(extended, self.tsw)

        # Noise estimation (idle state only to avoid contamination from events)
        if self._state == 'idle':
            self._update_noise(corr_mb[self._hist_len:],
                               corr_sw[self._hist_len:])

        # Adaptive thresholds
        thr_mb = self.K * self._noise_est_mb
        thr_sw = self.K * self._noise_est_sw

        # Detect peaks — only for onsets within the current buffer
        # (correlation index >= hist_len means template window starts in buf)
        peaks_mb_rel = _find_peaks(corr_mb[self._hist_len:], thr_mb)
        peaks_sw_rel = _find_peaks(corr_sw[self._hist_len:], thr_sw)

        # State machine (state persists; absolute positions used for timing)
        events = self._run_state_machine(peaks_mb_rel, peaks_sw_rel,
                                         self._sample_cnt)

        # Timeout check across buffer boundary
        if self._state == 'waiting_mb':
            if self._sample_cnt + n - self._t_mb_abs > self.max_sw:
                self._state = 'idle'


        # Update history and counter
        self._history    = extended[-self._hist_len:].copy()
        self._sample_cnt += n

        return events

    def reset(self) -> None:
        """Reset all state (call between unrelated recordings)."""
        self._history      = np.zeros(self._hist_len, dtype=np.float32)
        self._state        = 'idle'
        self._t_mb_abs     = 0
        self._snr_mb_held  = 0.0
        self._sample_cnt   = 0
        self._noise_buf_mb.clear()
        self._noise_buf_sw.clear()
        self._noise_est_mb = 1e-6
        self._noise_est_sw = 1e-6

    @property
    def noise_estimates(self) -> tuple[float, float]:
        """Current (noise_mb, noise_sw) estimates."""
        return self._noise_est_mb, self._noise_est_sw


# ─────────────────────────────────────────────────────────────────────────────
# Offline convenience wrapper
# ─────────────────────────────────────────────────────────────────────────────

def detect_signal(signal: np.ndarray,
                  template_mb: np.ndarray,
                  template_sw: np.ndarray,
                  fs: int = 48_000,
                  threshold_factor: float = 5.0,
                  min_sw_delay: float = 0.010,
                  max_sw_delay: float = 1.500,
                  buf_size: int = 4_800) -> tuple[list[dict],
                                                   np.ndarray,
                                                   np.ndarray]:
    """
    Run the matched-filter detector on a complete signal (offline mode).

    Returns
    -------
    events   : list of shot event dicts (same format as process_buffer)
    corr_mb  : full MB matched-filter output (aligned to signal length)
    corr_sw  : full SW matched-filter output (aligned to signal length)
    """
    sig = np.asarray(signal, dtype=np.float32)

    # Full correlations
    corr_mb_full = _correlate(sig, template_mb)
    corr_sw_full = _correlate(sig, template_sw)

    # Pad to original signal length for aligned plotting
    def _pad_center(arr: np.ndarray, target: int) -> np.ndarray:
        p = target - len(arr)
        return np.concatenate([np.zeros(p // 2, np.float32),
                                arr,
                                np.zeros(p - p // 2, np.float32)])

    corr_mb_plot = _pad_center(corr_mb_full, len(sig))
    corr_sw_plot = _pad_center(corr_sw_full, len(sig))

    noise_mb = _noise_estimate(corr_mb_full)
    noise_sw = _noise_estimate(corr_sw_full)

    # Offline strategy: sort all peaks by VALUE descending so that the highest-
    # SNR peak is tried first.  The true event always dominates noise peaks, so
    # the best (SW, MB) pair is found without false-alarm interference.
    peaks_mb = sorted(_find_peaks(corr_mb_full, threshold_factor * noise_mb),
                      key=lambda x: -x[1])
    peaks_sw = sorted(_find_peaks(corr_sw_full, threshold_factor * noise_sw),
                      key=lambda x: -x[1])

    min_samp = int(min_sw_delay * fs)
    max_samp = int(max_sw_delay * fs)

    all_events: list[dict] = []
    used_mb: set = set()
    for sw_pos, sw_val in peaks_sw:
        for mb_idx, (mb_pos, mb_val) in enumerate(peaks_mb):
            if mb_idx in used_mb:
                continue
            dt_samp = mb_pos - sw_pos
            if min_samp <= dt_samp <= max_samp:
                all_events.append({
                    't_mb':   float(mb_pos / fs),
                    'dt':     float(dt_samp / fs),
                    'snr_mb': float(mb_val / noise_mb),
                    'snr_sw': float(sw_val / noise_sw),
                })
                used_mb.add(mb_idx)
                break

    # Return events in chronological order
    all_events.sort(key=lambda e: e['t_mb'])
    return all_events, corr_mb_plot, corr_sw_plot


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────

def _self_test() -> None:
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
    from scenario_simulatorV2 import build_scenarios
    from synthetic_audio import generate_all_signals

    print("Building scenario and signals …")
    sc = build_scenarios()[0]
    sc.simulate()
    signals = generate_all_signals(sc, snr_db=20, seed=0)

    tmb, tsw = make_templates(duration_ms=2.0, fs=48_000)
    print(f"Templates: MB={len(tmb)} SW={len(tsw)} samples")

    all_ok = True
    for k in range(len(sc.S)):
        sig    = signals[k].astype(np.float32)
        t_mb_t = sc.t_mb_rel[k]
        t_sw_t = sc.t_sw_rel[k]
        dt_t   = t_mb_t - t_sw_t   # true Δt (MB always > SW in this setup)

        events, _, _ = detect_signal(sig, tmb, tsw, fs=48_000,
                                      threshold_factor=5.0)  # 5-σ threshold

        if not events:
            print(f"  Sensor {k}: NO DETECTION  [FAIL]")
            all_ok = False
            continue

        e = events[0]
        err_mb = abs(e['t_mb'] - t_mb_t) * 1e3
        err_dt = abs(e['dt']   - dt_t)   * 1e3
        ok = err_mb < 1.0 and err_dt < 1.0
        if not ok:
            all_ok = False
        tag = "OK" if ok else "FAIL"
        print(f"  Sensor {k}: t_mb_err={err_mb:.3f} ms  "
              f"dt_err={err_dt:.3f} ms  "
              f"snr_mb={e['snr_mb']:.1f}  snr_sw={e['snr_sw']:.1f}  [{tag}]")

    print("\n  All checks passed." if all_ok else "\n  Some checks FAILED.")
    if not all_ok:
        sys.exit(1)


if __name__ == '__main__':
    _self_test()
