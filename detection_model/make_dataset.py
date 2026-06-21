"""
Synthetic dataset generator for the MB/SW acoustic event detector.

Produces a labelled window dataset (raw waveform segments) suitable for
training the 1-D CNN classifier described in the system architecture.

Output layout (--out_dir)
-------------------------
    X.npy        float32  (N, win_samples)   raw waveform windows
    y.npy        uint8    (N,)               0=MB  1=SW  2=BG
    meta.npz               per-window metadata (see MetaFields below)
    dataset_info.json      generation parameters + class counts

MetaFields (all arrays of length N)
------------------------------------
    scenario_id  int32    which random scenario
    sensor_k     int8     sensor index within the scenario
    snr_db       float32  per-scenario SNR target
    range_m      float32  slant range shooter→this sensor
    t_center_s   float32  window centre time in the signal [s]
    has_mb       bool     MB was present in this scenario (not omitted)
    has_sw       bool     SW was present in this scenario (not omitted)

Usage
-----
    python make_dataset.py                         # 2 000 scenarios, defaults
    python make_dataset.py --n_scenarios 5000 --snr_min 5 --snr_max 25 --seed 7
    python make_dataset.py --n_scenarios 500 --n_sensors 12 --bg_keep_ratio 0.05
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ── path setup ────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'python'))

from scenario_simulatorV2 import sound_speed, mach_angle, normalise
from synthetic_audio import generate_sensor_signal, _compute_arrivals

# ── constants ────────────────────────────────────────────────────────────────
CLASS_MB  = 0
CLASS_SW  = 1
CLASS_BG  = 2
CLASS_NAMES = ['MB', 'SW', 'BG']


# ─────────────────────────────────────────────────────────────────────────────
# Minimal Scenario-compatible dataclass (avoids importing the full Scenario
# which calls np.random.seed(0) at module level)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _MiniScenario:
    """Holds only what _compute_arrivals() and generate_sensor_signal() need."""
    Z_true: np.ndarray          # (3,) shooter position
    U_true: np.ndarray          # (3,) bullet direction unit vector
    S:      np.ndarray          # (N, 3) sensor positions
    M:      float               # Mach number
    tau:    float = 25.0        # air temperature [°C]
    wind:   Optional[np.ndarray] = None

    # filled by _do_simulate
    delta_t_true: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self):
        self.U_true = normalise(self.U_true)

    def simulate(self) -> None:
        from scenario_simulatorV2 import forward
        self.delta_t_true = forward(self.Z_true, self.U_true, self.S, self.M, self.tau)


# ─────────────────────────────────────────────────────────────────────────────
# Random scenario factory
# ─────────────────────────────────────────────────────────────────────────────

def _unit_vec(az_rad: float, el_rad: float) -> np.ndarray:
    return np.array([
        np.cos(el_rad) * np.cos(az_rad),
        np.cos(el_rad) * np.sin(az_rad),
        np.sin(el_rad),
    ])


def random_scenario(
    rng: np.random.Generator,
    n_sensors: int = 8,
    dist_range: tuple[float, float] = (100.0, 1000.0),
    temp_range: tuple[float, float] = (15.0, 35.0),
    bullet_speed_range: tuple[float, float] = (800.0, 1000.0),
) -> _MiniScenario:
    """
    Sample one random scenario.

    Sensor array: circular layout (radius 80–200 m) with random height
    and small positional jitter.  The shooter is placed at a random
    horizontal distance from the array centroid with a near-horizontal
    bullet direction.
    """
    tau = float(rng.uniform(*temp_range))
    c   = sound_speed(tau)

    # --- sensor array ---------------------------------------------------------
    R_array = float(rng.uniform(80.0, 200.0))
    az_s    = 2 * np.pi * rng.random(n_sensors)
    heights = rng.uniform(0.5, 2.5, n_sensors)
    jitter  = rng.uniform(-15.0, 15.0, (n_sensors, 3))
    S = np.column_stack([
        R_array * np.cos(az_s) + jitter[:, 0],
        R_array * np.sin(az_s) + jitter[:, 1],
        np.abs(heights + jitter[:, 2] * 0.1),
    ])

    centroid = S.mean(axis=0)

    # --- shooter position -----------------------------------------------------
    d_shooter = float(rng.uniform(*dist_range))
    az_z      = float(rng.uniform(0.0, 2 * np.pi))
    el_z      = float(rng.uniform(-0.05, 0.05))   # near-flat terrain
    Z = centroid + d_shooter * _unit_vec(az_z, el_z)
    Z[2] = max(Z[2], 0.5)

    # --- bullet direction (independent of shooter position) -------------------
    az_u = float(rng.uniform(0.0, 2 * np.pi))
    el_u = float(rng.uniform(-0.15, 0.15))        # ≤ ~8° elevation
    U    = _unit_vec(az_u, el_u)

    # --- Mach number ----------------------------------------------------------
    v_bullet = float(rng.uniform(*bullet_speed_range))
    M = v_bullet / c
    M = max(M, 1.05)   # must be supersonic

    return _MiniScenario(Z_true=Z, U_true=U, S=S, M=M, tau=tau)


# ─────────────────────────────────────────────────────────────────────────────
# Windowing + labelling
# ─────────────────────────────────────────────────────────────────────────────

def _slide_and_label(
    sig: np.ndarray,
    t_mb_rel: float,
    t_sw_rel: float,
    has_mb: bool,
    has_sw: bool,
    fs: int,
    win_samples: int,
    hop_samples: int,
    label_radius_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Slide a window over `sig` and assign a class label to each position.

    A window is labelled MB (0) if:
        has_mb AND |t_center − t_mb| < label_radius_s
    SW (1) if:
        has_sw AND |t_center − t_sw| < label_radius_s
    Otherwise BG (2).  If both MB and SW are within radius, MB wins.

    Returns
    -------
    windows   : float32 (n_win, win_samples)
    labels    : uint8   (n_win,)
    t_centers : float32 (n_win,)  window centre times [s]
    """
    n = len(sig)
    starts  = np.arange(0, n - win_samples + 1, hop_samples)
    n_win   = len(starts)

    windows   = np.empty((n_win, win_samples), dtype=np.float32)
    labels    = np.full(n_win, CLASS_BG, dtype=np.uint8)
    t_centers = np.empty(n_win, dtype=np.float32)

    half = win_samples / 2
    for i, s in enumerate(starts):
        windows[i] = sig[s : s + win_samples]
        tc = (s + half) / fs
        t_centers[i] = tc
        if has_sw and abs(tc - t_sw_rel) < label_radius_s:
            labels[i] = CLASS_SW
        if has_mb and abs(tc - t_mb_rel) < label_radius_s:  # MB overrides SW
            labels[i] = CLASS_MB

    return windows, labels, t_centers


# ─────────────────────────────────────────────────────────────────────────────
# Main dataset builder
# ─────────────────────────────────────────────────────────────────────────────

def make_dataset(
    n_scenarios:     int   = 2_000,
    n_sensors:       int   = 8,
    fs:              int   = 48_000,
    win_ms:          float = 20.0,
    hop_ms:          float = 10.0,
    label_radius_ms: float = 10.0,
    snr_min:         float = 0.0,
    snr_max:         float = 30.0,
    p_miss:          float = 0.10,    # per-event probability of forced omission
    bg_keep_ratio:   float = 0.10,    # fraction of BG windows kept (sub-sampling)
    dist_range:      tuple = (100.0, 1000.0),
    out_dir:         str   = 'data',
    seed:            int   = 0,
    verbose:         bool  = True,
) -> None:
    """
    Generate `n_scenarios` random scenarios and save the windowed dataset.

    Parameters
    ----------
    n_scenarios     : number of random shooting events to simulate
    n_sensors       : microphones per scenario
    fs              : audio sample rate [Hz]
    win_ms          : analysis window length [ms]
    hop_ms          : window hop size [ms]  (50 % overlap by default)
    label_radius_ms : half-width of the event label zone [ms]
    snr_min/max     : SNR range [dB]
    p_miss          : probability that an event is silently omitted (dropout)
    bg_keep_ratio   : background windows retained (1.0 keeps all)
    dist_range      : (min, max) shooter distance from array centroid [m]
    out_dir         : directory to write output files
    seed            : master RNG seed
    verbose         : print progress
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    win_samples   = int(round(win_ms   * 1e-3 * fs))
    hop_samples   = int(round(hop_ms   * 1e-3 * fs))
    label_radius  = label_radius_ms * 1e-3

    # Accumulators
    all_X:    list[np.ndarray] = []
    all_y:    list[np.ndarray] = []
    meta_scenario_id: list[np.ndarray] = []
    meta_sensor_k:    list[np.ndarray] = []
    meta_snr_db:      list[np.ndarray] = []
    meta_range_m:     list[np.ndarray] = []
    meta_t_center:    list[np.ndarray] = []
    meta_has_mb:      list[np.ndarray] = []
    meta_has_sw:      list[np.ndarray] = []

    n_ok = 0
    n_fail = 0
    t0 = time.time()

    for sc_id in range(n_scenarios):
        if verbose and sc_id % max(1, n_scenarios // 20) == 0:
            elapsed = time.time() - t0
            rate = sc_id / elapsed if elapsed > 0 else 0
            print(f"  [{sc_id:>5}/{n_scenarios}]  ok={n_ok}  fail={n_fail}  "
                  f"{rate:.1f} sc/s", flush=True)

        try:
            sc = random_scenario(rng, n_sensors=n_sensors, dist_range=dist_range)
            sc.simulate()

            # Validate: all Δt > 0
            if not np.all(sc.delta_t_true > 0):
                n_fail += 1
                continue

            snr_db = float(rng.uniform(snr_min, snr_max))

            # Per-event omission (dropout — simulates detection failure)
            has_mb = rng.random() > p_miss
            has_sw = rng.random() > p_miss

            # Compute absolute arrival times
            t_mb_abs, t_sw_abs = _compute_arrivals(sc)

            # Signal duration (same logic as generate_all_signals)
            margin  = 0.10
            t_start = min(t_sw_abs.min(), t_mb_abs.min()) - margin
            t_end   = max(t_sw_abs.max(), t_mb_abs.max()) + margin
            duration = t_end - t_start
            t_mb_rel = t_mb_abs - t_start
            t_sw_rel = t_sw_abs - t_start

            diffs  = sc.S - sc.Z_true
            ranges = np.linalg.norm(diffs, axis=1)

            for k in range(n_sensors):
                bg_noise = rng.standard_normal(int(round(duration * fs)))

                sig = generate_sensor_signal(
                    t_mb      = t_mb_rel[k] if has_mb else -1.0,
                    t_sw      = t_sw_rel[k] if has_sw else -1.0,
                    duration  = duration,
                    fs        = fs,
                    bg_noise  = bg_noise.astype(np.float64),
                    snr_db    = snr_db,
                    r         = ranges[k],
                )

                windows, labels, t_centers = _slide_and_label(
                    sig        = sig,
                    t_mb_rel   = t_mb_rel[k],
                    t_sw_rel   = t_sw_rel[k],
                    has_mb     = has_mb,
                    has_sw     = has_sw,
                    fs         = fs,
                    win_samples = win_samples,
                    hop_samples = hop_samples,
                    label_radius_s = label_radius,
                )

                n_win = len(labels)

                # Sub-sample background to reduce imbalance
                bg_mask  = labels == CLASS_BG
                evt_mask = ~bg_mask
                bg_idx   = np.where(bg_mask)[0]
                n_bg_keep = max(1, int(round(bg_keep_ratio * bg_idx.size)))
                if bg_idx.size > n_bg_keep:
                    keep_bg = rng.choice(bg_idx, size=n_bg_keep, replace=False)
                else:
                    keep_bg = bg_idx
                keep = np.sort(np.concatenate([np.where(evt_mask)[0], keep_bg]))

                if keep.size == 0:
                    continue

                all_X.append(windows[keep])
                all_y.append(labels[keep])

                n_k = keep.size
                meta_scenario_id.append(np.full(n_k, sc_id,         dtype=np.int32))
                meta_sensor_k.append(   np.full(n_k, k,             dtype=np.int8))
                meta_snr_db.append(     np.full(n_k, snr_db,        dtype=np.float32))
                meta_range_m.append(    np.full(n_k, ranges[k],     dtype=np.float32))
                meta_t_center.append(   t_centers[keep].astype(np.float32))
                meta_has_mb.append(     np.full(n_k, has_mb,        dtype=bool))
                meta_has_sw.append(     np.full(n_k, has_sw,        dtype=bool))

            n_ok += 1

        except Exception as exc:
            n_fail += 1
            if verbose:
                print(f"  [WARN] scenario {sc_id} failed: {exc}")
            continue

    if verbose:
        elapsed = time.time() - t0
        print(f"\n  Done: {n_ok} ok / {n_fail} failed in {elapsed:.1f} s")

    # ── concatenate ───────────────────────────────────────────────────────────
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)

    counts = {CLASS_NAMES[c]: int(np.sum(y == c)) for c in range(3)}
    N = len(y)

    if verbose:
        print(f"\n  Dataset shape: X={X.shape}  y={y.shape}")
        for cls, cnt in counts.items():
            print(f"    {cls}: {cnt:>7}  ({100*cnt/N:.1f} %)")

    # ── shuffle ───────────────────────────────────────────────────────────────
    perm = rng.permutation(N)
    X = X[perm]
    y = y[perm]
    perm_int32 = perm.astype(np.int64)   # for meta reindexing

    meta_scenario_id = np.concatenate(meta_scenario_id)[perm]
    meta_sensor_k    = np.concatenate(meta_sensor_k)[perm]
    meta_snr_db      = np.concatenate(meta_snr_db)[perm]
    meta_range_m     = np.concatenate(meta_range_m)[perm]
    meta_t_center    = np.concatenate(meta_t_center)[perm]
    meta_has_mb      = np.concatenate(meta_has_mb)[perm]
    meta_has_sw      = np.concatenate(meta_has_sw)[perm]

    # ── save ──────────────────────────────────────────────────────────────────
    np.save(os.path.join(out_dir, 'X.npy'), X)
    np.save(os.path.join(out_dir, 'y.npy'), y)
    np.savez_compressed(
        os.path.join(out_dir, 'meta.npz'),
        scenario_id = meta_scenario_id,
        sensor_k    = meta_sensor_k,
        snr_db      = meta_snr_db,
        range_m     = meta_range_m,
        t_center_s  = meta_t_center,
        has_mb      = meta_has_mb,
        has_sw      = meta_has_sw,
    )

    info = {
        'n_scenarios_requested': n_scenarios,
        'n_scenarios_ok':        n_ok,
        'n_scenarios_failed':    n_fail,
        'n_sensors':             n_sensors,
        'fs':                    fs,
        'win_ms':                win_ms,
        'hop_ms':                hop_ms,
        'win_samples':           win_samples,
        'hop_samples':           hop_samples,
        'label_radius_ms':       label_radius_ms,
        'snr_min':               snr_min,
        'snr_max':               snr_max,
        'p_miss':                p_miss,
        'bg_keep_ratio':         bg_keep_ratio,
        'dist_range':            list(dist_range),
        'seed':                  seed,
        'total_windows':         N,
        'class_counts':          counts,
        'class_fractions':       {k: round(v / N, 4) for k, v in counts.items()},
    }
    with open(os.path.join(out_dir, 'dataset_info.json'), 'w') as fh:
        json.dump(info, fh, indent=2)

    if verbose:
        print(f"\n  Saved to {os.path.abspath(out_dir)}/")
        x_mb = X.nbytes / 1e6
        print(f"    X.npy   {x_mb:.1f} MB")
        print(f"    y.npy   {y.nbytes/1e6:.1f} MB")
        print(f"    meta.npz")
        print(f"    dataset_info.json")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Generate synthetic MB/SW training dataset',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--n_scenarios',     type=int,   default=2_000)
    p.add_argument('--n_sensors',       type=int,   default=8,
                   help='microphones per scenario')
    p.add_argument('--fs',              type=int,   default=48_000)
    p.add_argument('--win_ms',          type=float, default=20.0,
                   help='window length [ms]')
    p.add_argument('--hop_ms',          type=float, default=10.0,
                   help='window hop [ms] (50 %% overlap)')
    p.add_argument('--label_radius_ms', type=float, default=10.0,
                   help='half-width of event label zone [ms]')
    p.add_argument('--snr_min',         type=float, default=0.0)
    p.add_argument('--snr_max',         type=float, default=30.0)
    p.add_argument('--p_miss',          type=float, default=0.10,
                   help='per-event omission probability (0–1)')
    p.add_argument('--bg_keep_ratio',   type=float, default=0.10,
                   help='fraction of background windows retained')
    p.add_argument('--dist_min',        type=float, default=100.0,
                   help='min shooter–array distance [m]')
    p.add_argument('--dist_max',        type=float, default=1000.0,
                   help='max shooter–array distance [m]')
    p.add_argument('--seed',            type=int,   default=0)
    p.add_argument('--out_dir',         type=str,
                   default=os.path.join(_HERE, 'data'))
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    print(f"Generating {args.n_scenarios} scenarios × {args.n_sensors} sensors …")
    print(f"  SNR [{args.snr_min}, {args.snr_max}] dB  |  "
          f"distance [{args.dist_min}, {args.dist_max}] m  |  "
          f"bg_keep={args.bg_keep_ratio}  |  p_miss={args.p_miss}")
    print()
    make_dataset(
        n_scenarios     = args.n_scenarios,
        n_sensors       = args.n_sensors,
        fs              = args.fs,
        win_ms          = args.win_ms,
        hop_ms          = args.hop_ms,
        label_radius_ms = args.label_radius_ms,
        snr_min         = args.snr_min,
        snr_max         = args.snr_max,
        p_miss          = args.p_miss,
        bg_keep_ratio   = args.bg_keep_ratio,
        dist_range      = (args.dist_min, args.dist_max),
        out_dir         = args.out_dir,
        seed            = args.seed,
    )
