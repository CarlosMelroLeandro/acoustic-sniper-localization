"""
noise_injector.py
=================
Noise injection pipeline for the smartphone acoustic grid feasibility study.

Noise model (per feasibility report FS-001 §3.2):
  1. Synchronisation offset   bias_i ~ N(0, σ_sync²)  — per sensor, one per device.
                               Applied to t_MB only (same device clock for MB and SW,
                               so the per-sensor bias cancels in Δt_i = t_MB_i − t_SW_i).
  2. Timestamping jitter      ε_MB_i, ε_SW_i ~ N(0, σ_TDOA²)  — independent per event.
  3. GPS position error       N(0, σ_pos²) per coordinate.
  4. Sensor dropout           each sensor independently active with probability P_det.

Resulting observables
---------------------
  delta_t_obs[i] = (t_MB_true[i] + ε_MB_i) − (t_SW_true[i] + ε_SW_i)
                   ^— sync bias cancels within the same device (Method B, sync-immune)

  tdoa_obs[i]    = t_MB_obs[i] − t_MB_obs[0]
                 = (d_i − d_0)/c + (bias_i − bias_0) + (ε_MB_i − ε_MB_0)
                   ^— differential sync bias remains (Method A, sync-sensitive)
"""

import numpy as np

__all__ = ["inject_all"]

# Minimum active sensors to attempt localization
_MIN_ACTIVE = 4


def inject_all(
    t_MB_true: np.ndarray,
    t_SW_true: np.ndarray,
    R_true: np.ndarray,
    sigma_sync: float,
    sigma_TDOA: float,
    sigma_pos: float,
    P_det: float,
    rng: np.random.Generator,
) -> dict:
    """
    Inject all noise sources for one Monte Carlo trial.

    Parameters
    ----------
    t_MB_true : (N,)    Noiseless muzzle-blast arrival times [s].
    t_SW_true : (N,)    Noiseless shockwave arrival times [s].
    R_true    : (N, 3)  True sensor positions [m].
    sigma_sync : float  Std-dev of per-sensor clock offset [s].
    sigma_TDOA : float  Std-dev of per-event timestamping jitter [s].
    sigma_pos  : float  Std-dev of GPS position error per coordinate [m].
    P_det      : float  Probability that a sensor detects both events ∈ (0, 1].
    rng        : numpy Generator  — caller supplies for reproducibility.

    Returns
    -------
    dict with keys
      'valid'       : bool   — False if too few sensors survived dropout.
      'N_active'    : int    — number of active sensors after dropout.
      'active_idx'  : (N_active,) int  — original indices of active sensors.
      'delta_t_obs' : (N_active,) float  — Δt observations (sync-immune) [s].
      'tdoa_obs'    : (N_active-1,) float — TDOA vs. first active sensor [s].
      't_MB_obs'    : (N_active,) float  — sync-corrupted MB times [s].
      'R_obs'       : (N_active, 3) float — GPS-noisy sensor positions [m].

    On failure (N_active < _MIN_ACTIVE) returns {'valid': False, 'N_active': count}.
    """
    N = len(t_MB_true)

    # ------------------------------------------------------------------
    # 1. Per-sensor synchronisation offsets (applied to MB times only)
    # ------------------------------------------------------------------
    if sigma_sync > 0.0:
        bias = rng.normal(0.0, sigma_sync, N)
    else:
        bias = np.zeros(N)

    # ------------------------------------------------------------------
    # 2. Independent per-event timestamping jitter
    # ------------------------------------------------------------------
    if sigma_TDOA > 0.0:
        eps_MB = rng.normal(0.0, sigma_TDOA, N)
        eps_SW = rng.normal(0.0, sigma_TDOA, N)
    else:
        eps_MB = np.zeros(N)
        eps_SW = np.zeros(N)

    # ------------------------------------------------------------------
    # 3. Compute observables (all sensors, before dropout)
    # ------------------------------------------------------------------
    # Method B: sync bias cancels within the same device
    delta_t_all = (t_MB_true + eps_MB) - (t_SW_true + eps_SW)

    # Method A: absolute MB times including sync bias
    t_MB_all = t_MB_true + bias + eps_MB

    # ------------------------------------------------------------------
    # 4. GPS position noise
    # ------------------------------------------------------------------
    if sigma_pos > 0.0:
        R_noisy = R_true + rng.normal(0.0, sigma_pos, R_true.shape)
    else:
        R_noisy = R_true.copy()

    # ------------------------------------------------------------------
    # 5. Sensor dropout
    # ------------------------------------------------------------------
    if P_det >= 1.0:
        active_mask = np.ones(N, dtype=bool)
    else:
        active_mask = rng.random(N) < P_det

    active_idx = np.where(active_mask)[0]
    N_active = len(active_idx)

    if N_active < _MIN_ACTIVE:
        return {"valid": False, "N_active": N_active}

    # ------------------------------------------------------------------
    # 6. Select active-sensor observations
    # ------------------------------------------------------------------
    sel = active_idx
    delta_t_obs = delta_t_all[sel]
    t_MB_obs    = t_MB_all[sel]
    R_obs       = R_noisy[sel]

    # Clip Δt to ≥ ε to prevent non-physical negatives from large jitter
    delta_t_obs = np.maximum(delta_t_obs, 1e-7)

    # TDOA relative to the first active sensor (reference = index 0 in sel)
    tdoa_obs = t_MB_obs[1:] - t_MB_obs[0]

    return {
        "valid":       True,
        "N_active":    N_active,
        "active_idx":  sel,
        "delta_t_obs": delta_t_obs,
        "tdoa_obs":    tdoa_obs,
        "t_MB_obs":    t_MB_obs,
        "R_obs":       R_obs,
    }


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N = 8
    t_MB = np.array([0.05 + 0.01 * i for i in range(N)])
    t_SW = t_MB - np.array([0.02 + 0.005 * i for i in range(N)])
    R    = np.column_stack([np.arange(N) * 20.0,
                             np.zeros(N),
                             np.ones(N)])

    obs = inject_all(t_MB, t_SW, R,
                     sigma_sync=1e-3, sigma_TDOA=200e-6,
                     sigma_pos=2.0, P_det=0.8, rng=rng)
    print("noise_injector: inject_all output keys:", list(obs.keys()))
    print(f"  N_active = {obs['N_active']}")
    print(f"  delta_t_obs = {obs['delta_t_obs']}")
    print(f"  tdoa_obs    = {obs['tdoa_obs']}")

    # Verify sync immunity of delta_t
    obs_nosync = inject_all(t_MB, t_SW, R,
                            sigma_sync=50e-3,  # huge sync error
                            sigma_TDOA=0.0, sigma_pos=0.0, P_det=1.0,
                            rng=np.random.default_rng(1))
    obs_ideal  = inject_all(t_MB, t_SW, R,
                            sigma_sync=0.0, sigma_TDOA=0.0,
                            sigma_pos=0.0, P_det=1.0,
                            rng=np.random.default_rng(1))
    # With zero jitter, delta_t should equal true regardless of sync
    true_dt = t_MB - t_SW
    assert np.allclose(obs_nosync["delta_t_obs"], true_dt,
                       atol=1e-9), "Sync should cancel in delta_t!"
    assert np.allclose(obs_ideal["delta_t_obs"],  true_dt,
                       atol=1e-9), "Ideal delta_t mismatch!"
    print("  Sync-immunity check: PASSED")
    print("noise_injector: self-test OK")
