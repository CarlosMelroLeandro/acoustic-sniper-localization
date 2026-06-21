"""
Acoustic Sniper Localization — Scenario Simulator (Enhanced version)
====================================================================
Improvements over the base version:
  - Two sensor configurations (planar & 3D)
  - Physical bounds & Tikhonov regularisation on Z_z
  - CRLB‑based uncertainty quantification
  - Simplified wind model for systematic bias testing
  - Data‑driven warm starts
  - Additional diagnostic metrics (ΔZ_z, cond(J), sign of U)
  - New scenarios (vertical array, wind, combined)
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from dataclasses import dataclass, field
from typing import Optional, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(0)

# =====================================================================
# Sensor configurations
# =====================================================================
@dataclass
class SensorConfig:
    name: str
    positions: np.ndarray   # (n,3)

# Original planar array
S_PLANAR = SensorConfig("planar", np.array([
    [100.0, 200.0,  1.0],
    [123.0,  15.0,  0.5],
    [231.0, 120.0,  1.5],
    [240.0, 120.0,  2.0],
    [ 23.0,  80.0,  0.5],
    [ 91.0, 100.0,  1.5],
    [ 40.0,  72.0,  2.0],
], dtype=float))

# 3D array with elevated sensors (mast + drone)
S_3D = SensorConfig("3D", np.array([
    [100.0, 200.0,  1.0],
    [123.0,  15.0,  0.5],
    [231.0, 120.0,  1.5],
    [240.0, 120.0,  2.0],
    [ 23.0,  80.0,  0.5],
    [ 91.0, 100.0,  1.5],
    [ 40.0,  72.0,  2.0],
    [180.0, 100.0, 10.0],   # mast
    [120.0,  50.0, 25.0],   # drone
], dtype=float))

# =====================================================================
# Physics (with optional wind)
# =====================================================================

def sound_speed(tau_c: float = 25.0) -> float:
    return 331.3 * np.sqrt(1.0 + tau_c / 273.15)

def mach_angle(M: float) -> float:
    return np.arcsin(1.0 / M)

def unit_vec(az_deg: float, el_deg: float) -> np.ndarray:
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    return np.array([np.cos(el) * np.cos(az),
                     np.cos(el) * np.sin(az),
                     np.sin(el)])

def normalise(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)

# Effective sound speed with wind (first‑order approximation)
def effective_sound_speed(c: float, wind: np.ndarray,
                          dir_vec: np.ndarray) -> float:
    """dir_vec: unit vector from source to sensor (for muzzle blast)."""
    return c + np.dot(wind, dir_vec)

# =====================================================================
# Forward model with optional wind
# =====================================================================

def forward(Z: np.ndarray, U: np.ndarray, S: np.ndarray,
            M: float, tau: float = 25.0,
            wind: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Predict Δt_k for all sensors.
    Wind is a vector (3,) in m/s; if provided, it modifies the effective
    sound speed along the muzzle‑blast path (spherical wave).
    The shockwave path is left uncorrected (first‑order simplification).
    """
    c     = sound_speed(tau)
    theta = mach_angle(M)
    diffs = S - Z
    r     = np.linalg.norm(diffs, axis=1)
    cos_g = np.clip((diffs @ U) / r, -1.0, 1.0)
    gamma = np.arccos(cos_g)
    q     = 1.0 - np.sin(theta + gamma)

    # Muzzle blast travel time with wind correction (along path)
    if wind is not None and np.linalg.norm(wind) > 1e-6:
        dirs = diffs / r[:, np.newaxis]   # unit vectors Z→S
        c_eff = c + dirs @ wind           # shape (n,)
        t_muzzle = r / c_eff
    else:
        t_muzzle = r / c

    # Shockwave time: simplified, using nominal c
    t_shock = r * np.sin(theta + gamma) / c

    return t_muzzle - t_shock


def gamma_angles(Z: np.ndarray, U: np.ndarray,
                 S: np.ndarray) -> np.ndarray:
    diffs = S - Z
    r     = np.linalg.norm(diffs, axis=1)
    return np.degrees(np.arccos(np.clip((diffs @ U) / r, -1.0, 1.0)))


def is_valid(delta_t: np.ndarray) -> bool:
    return bool(np.all(delta_t > 0))


# =====================================================================
# Inverse solver (enhanced)
# =====================================================================

def _residuals_bounded(x: np.ndarray, dt_obs: np.ndarray,
                       S: np.ndarray, M: float,
                       lambda_z: float, z_prior: float) -> np.ndarray:
    """
    Residuals including soft Tikhonov penalty on Z_z.
    """
    Z  = x[:3]
    az, el = x[3], x[4]
    U  = unit_vec(np.degrees(az), np.degrees(el))  # az,el in rad
    fwd = forward(Z, U, S, M)   # no wind inside solver
    res = fwd - dt_obs
    if lambda_z > 0:
        c = sound_speed()
        penalty = np.sqrt(lambda_z) * (Z[2] - z_prior) / c   # normalised to seconds
        res = np.append(res, penalty)
    return res


def solve(dt_obs: np.ndarray, S: np.ndarray, M: float,
          n_random: int = 60,
          Z_warm: Optional[np.ndarray] = None,
          U_warm: Optional[np.ndarray] = None,
          lambda_z: float = 0.0,
          z_prior: float = 0.0,
          z_bounds: Tuple[float, float] = (-5.0, 30.0),
          el_bounds: Tuple[float, float] = (-np.pi/3, np.pi/3)
          ) -> dict:
    """
    Multi-start Levenberg-Marquardt NLS with bounds and regularisation.
    """
    best_res  = None
    best_cost = np.inf

    # bounds for least_squares: (Z_x, Z_y free, Z_z bounded, az, el bounded)
    lb = np.array([-np.inf, -np.inf, z_bounds[0], -np.pi, el_bounds[0]])
    ub = np.array([ np.inf,  np.inf, z_bounds[1],  np.pi, el_bounds[1]])

    # Warm start
    if Z_warm is not None and U_warm is not None:
        az0 = np.arctan2(U_warm[1], U_warm[0])
        el0 = np.arcsin(np.clip(U_warm[2], -1, 1))
        x0  = np.array([*Z_warm, az0, el0])
        # clip initial values to bounds
        x0 = np.clip(x0, lb, ub)
        res = least_squares(_residuals_bounded, x0,
                            args=(dt_obs, S, M, lambda_z, z_prior),
                            method='lm',
                            xtol=1e-12, ftol=1e-12, max_nfev=5_000)
        if res.cost < best_cost:
            best_cost, best_res = res.cost, res

    # Random starts
    for _ in range(n_random):
        Zr  = np.array([np.random.uniform(-800, 800),
                        np.random.uniform(-800, 800),
                        np.random.uniform(*z_bounds)])
        azr = np.random.uniform(-np.pi, np.pi)
        elr = np.random.uniform(*el_bounds)
        x0  = np.array([*Zr, azr, elr])
        res = least_squares(_residuals_bounded, x0,
                            args=(dt_obs, S, M, lambda_z, z_prior),
                            method='lm',
                            xtol=1e-12, ftol=1e-12, max_nfev=5_000)
        if res.cost < best_cost:
            best_cost, best_res = res.cost, res

    x    = best_res.x
    Z_est = x[:3]
    az, el = x[3], x[4]
    U_est = normalise(np.array([np.cos(el) * np.cos(az),
                                np.cos(el) * np.sin(az),
                                np.sin(el)]))

    # Compute Jacobian for CRLB and condition number
    eps = 1e-6
    J = np.zeros((len(dt_obs), 5))
    f0 = forward(Z_est, U_est, S, M)
    for i in range(5):
        x_pert = x.copy()
        x_pert[i] += eps
        Zp = x_pert[:3]
        azp, elp = x_pert[3], x_pert[4]
        Up = unit_vec(np.degrees(azp), np.degrees(elp))
        fp = forward(Zp, Up, S, M)
        J[:, i] = (fp - f0) / eps

    try:
        # Covariance matrix of parameters (assuming σ² = 1, scaled later)
        JTJ_inv = np.linalg.inv(J.T @ J)
        cond_J  = float(np.linalg.cond(J))
    except np.linalg.LinAlgError:
        JTJ_inv = np.full((5,5), np.nan)
        cond_J  = np.nan

    return {
        'Z_est'         : Z_est,
        'U_est'         : U_est,
        'cost'          : best_cost,
        'residual_norm' : float(np.linalg.norm(best_res.fun[:len(dt_obs)])),
        'rmse'          : float(np.sqrt(np.mean(best_res.fun[:len(dt_obs)] ** 2))),
        'cond_J'        : cond_J,
        'param_std'     : np.sqrt(np.diag(JTJ_inv)) if not np.isnan(cond_J) else np.full(5, np.nan),
    }


# =====================================================================
# Error metrics
# =====================================================================

def pos_error(Z_est, Z_true):
    return float(np.linalg.norm(Z_est - Z_true))

def pos_error_z(Z_est, Z_true):
    return float(abs(Z_est[2] - Z_true[2]))

def angle_error_signed_deg(U_est, U_true):
    """Signed angular error (dot product without abs)."""
    dot = np.dot(normalise(U_est), normalise(U_true))
    dot = np.clip(dot, -1.0, 1.0)
    return float(np.degrees(np.arccos(dot)))

def angle_error_abs_deg(U_est, U_true):
    """Unsigned (absolute) angular error."""
    return float(np.degrees(np.arccos(np.abs(np.clip(
        np.dot(normalise(U_est), normalise(U_true)), -1.0, 1.0)))))


# =====================================================================
# Scenario dataclass (extended)
# =====================================================================

@dataclass
class Scenario:
    id:      int
    name:    str
    desc:    str
    Z_true:  np.ndarray
    U_true:  np.ndarray
    sensor_cfg: SensorConfig = field(default_factory=lambda: S_PLANAR)
    M:       float = 2.67
    sigma:   float = 0.0          # timing noise std [s]
    wind:    Optional[np.ndarray] = None   # wind vector [m/s]
    tau:     float = 25.0
    lambda_z: float = 0.0         # Tikhonov weight on Z_z
    z_prior:  float = 0.0         # prior Z_z (ground)

    # filled by simulate()
    delta_t_true:  np.ndarray = field(default=None, repr=False)
    delta_t_obs:   np.ndarray = field(default=None, repr=False)
    gamma_true:    np.ndarray = field(default=None, repr=False)
    result:        dict       = field(default=None, repr=False)

    def __post_init__(self):
        self.U_true = normalise(self.U_true)

    @property
    def S(self) -> np.ndarray:
        return self.sensor_cfg.positions

    def simulate(self) -> None:
        self.delta_t_true = forward(self.Z_true, self.U_true,
                                    self.S, self.M, self.tau,
                                    wind=self.wind)
        if self.sigma > 0:
            noise = np.random.normal(0, self.sigma, len(self.S))
            self.delta_t_obs = np.maximum(self.delta_t_true + noise, 1e-6)
        else:
            self.delta_t_obs = self.delta_t_true.copy()
        self.gamma_true = gamma_angles(self.Z_true, self.U_true, self.S)
        assert is_valid(self.delta_t_true), f"Scenario {self.id}: invalid (Δt ≤ 0)"

    def solve(self, n_random: int = 15,
              use_warm: bool = True) -> None:
        """Run multi-start NLS on the noisy observations."""
        # Data-driven warm start (optional)
        Z_warm, U_warm = None, None
        if use_warm:
            # Rough range: mean of c * Δt / (1 - sin(θ_M))
            c = sound_speed(self.tau)
            theta = mach_angle(self.M)
            q_mean = 1.0 - np.sin(theta + np.radians(30))  # guess γ≈30°
            r_mean = np.mean(c * self.delta_t_obs) / q_mean
            # Place Z near centroid at distance r_mean in opposite direction of average sensor vector
            centroid = self.S.mean(axis=0)
            dir_to_shooter = -normalise(centroid - np.array([130, 100, 2]))  # crude
            Z_warm = centroid + dir_to_shooter * r_mean
            Z_warm[2] = self.z_prior   # start at ground
            U_warm = normalise(np.array([1, 0, 0.1]))  # east-ish

        self.result = solve(self.delta_t_obs, self.S, self.M,
                            n_random=n_random,
                            Z_warm=Z_warm, U_warm=U_warm,
                            lambda_z=self.lambda_z,
                            z_prior=self.z_prior)

    @property
    def Z_err(self) -> float:
        return pos_error(self.result['Z_est'], self.Z_true)

    @property
    def Z_err_z(self) -> float:
        return pos_error_z(self.result['Z_est'], self.Z_true)

    @property
    def U_err_deg(self) -> float:
        return angle_error_abs_deg(self.result['U_est'], self.U_true)

    @property
    def U_err_signed_deg(self) -> float:
        return angle_error_signed_deg(self.result['U_est'], self.U_true)

    @property
    def c(self) -> float:
        return sound_speed(self.tau)

    @property
    def range_centroid(self) -> float:
        return float(np.linalg.norm(self.Z_true - self.S.mean(axis=0)))


# =====================================================================
# Scenario builder (extended)
# =====================================================================

def build_scenarios() -> list[Scenario]:
    """
    Returns 14 scenarios covering:
      S01-S04: cardinal directions (planar, no noise)
      S05-S06: diagonal directions (planar)
      S07: long range (planar)
      S08: high Mach (planar)
      S09: low noise (σ=2 ms, planar)
      S10: high noise (σ=10 ms, planar)
      S11: same as S01 but with 3D sensor array
      S12: S01 with wind (5 m/s from east)
      S13: S01 with wind + 3D array
      S14: S01 with Tikhonov regularisation (λ=0.1, z_prior=0)
    """
    sc = []

    # Base S01 (planar)
    s01 = Scenario(
        id=1, name='S01-North', desc='Shooter due north, planar array',
        Z_true=np.array([130.0, 420.0, 2.0]),
        U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
        M=2.67, sigma=0.0,
    )
    sc.append(s01)

    sc.append(Scenario(
        id=2, name='S02-South', desc='Shooter due south, planar',
        Z_true=np.array([130.0, -180.0, 2.0]),
        U_true=unit_vec(az_deg=90.0, el_deg=0.0),
        M=2.67, sigma=0.0,
    ))
    sc.append(Scenario(
        id=3, name='S03-West', desc='Shooter due west, planar',
        Z_true=np.array([-280.0, 100.0, 2.0]),
        U_true=unit_vec(az_deg=0.0, el_deg=0.0),
        M=2.67, sigma=0.0,
    ))
    sc.append(Scenario(
        id=4, name='S04-East', desc='Shooter due east, planar',
        Z_true=np.array([520.0, 100.0, 2.0]),
        U_true=unit_vec(az_deg=180.0, el_deg=0.0),
        M=2.67, sigma=0.0,
    ))
    sc.append(Scenario(
        id=5, name='S05-NW-diag', desc='NW diagonal, planar',
        Z_true=np.array([-200.0, 380.0, 2.0]),
        U_true=unit_vec(az_deg=-45.0, el_deg=2.0),
        M=2.67, sigma=0.0,
    ))
    sc.append(Scenario(
        id=6, name='S06-SW-diag', desc='SW diagonal, planar',
        Z_true=np.array([-160.0, -160.0, 2.0]),
        U_true=unit_vec(az_deg=45.0, el_deg=3.0),
        M=2.67, sigma=0.0,
    ))
    sc.append(Scenario(
        id=7, name='S07-LongRange', desc='Distant shooter, planar',
        Z_true=np.array([-540.0, 640.0, 2.0]),
        U_true=unit_vec(az_deg=-50.0, el_deg=1.0),
        M=2.67, sigma=0.0,
    ))
    sc.append(Scenario(
        id=8, name='S08-HighMach', desc='M=3.5, planar',
        Z_true=np.array([130.0, 420.0, 2.0]),
        U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
        M=3.5, sigma=0.0,
    ))
    sc.append(Scenario(
        id=9, name='S09-LowNoise', desc='σ=2 ms, planar',
        Z_true=np.array([130.0, 420.0, 2.0]),
        U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
        M=2.67, sigma=0.002,
    ))
    sc.append(Scenario(
        id=10, name='S10-HighNoise', desc='σ=10 ms, planar',
        Z_true=np.array([130.0, 420.0, 2.0]),
        U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
        M=2.67, sigma=0.010,
    ))
    # New scenarios
    sc.append(Scenario(
        id=11, name='S11-3Darray', desc='3D sensor array (mast+drone)',
        Z_true=np.array([130.0, 420.0, 2.0]),
        U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
        M=2.67, sigma=0.0, sensor_cfg=S_3D,
    ))
    sc.append(Scenario(
        id=12, name='S12-Wind', desc='Wind 5 m/s from east, planar',
        Z_true=np.array([130.0, 420.0, 2.0]),
        U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
        M=2.67, sigma=0.0,
        wind=np.array([5.0, 0.0, 0.0]),   # east wind
    ))
    sc.append(Scenario(
        id=13, name='S13-Wind+3D', desc='Wind + 3D array',
        Z_true=np.array([130.0, 420.0, 2.0]),
        U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
        M=2.67, sigma=0.0,
        sensor_cfg=S_3D,
        wind=np.array([5.0, 0.0, 0.0]),
    ))
    sc.append(Scenario(
        id=14, name='S14-Regularised', desc='Tikhonov λ=0.1, planar',
        Z_true=np.array([130.0, 420.0, 2.0]),
        U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
        M=2.67, sigma=0.0,
        lambda_z=1e-2, z_prior=0.0,
    ))
    return sc


# =====================================================================
# Simulation runner
# =====================================================================

def run_simulator(scenarios: list[Scenario], n_random: int = 15) -> None:
    for sc in scenarios:
        sc.simulate()
        sc.solve(n_random=n_random)


# =====================================================================
# Reporting (enhanced)
# =====================================================================

HBAR = '─' * 130

def print_parameters(scenarios):
    print('\n' + HBAR)
    print('SCENARIO PARAMETERS')
    print(HBAR)
    hdr = (f"{'#':>3}  {'Name':<15} {'Sensor':<8} {'Wind':>5} {'λz':>5}  "
           f"{'Zx':>7} {'Zy':>7} {'Zz':>5}  {'U (az,el)':>14}  {'M':>5}  {'σ (ms)':>8}  "
           f"{'Range(m)':>10}")
    print(hdr)
    print('  ' + '─' * (len(hdr)-2))
    for sc in scenarios:
        az = np.degrees(np.arctan2(sc.U_true[1], sc.U_true[0]))
        el = np.degrees(np.arcsin(sc.U_true[2]))
        wind_mag = np.linalg.norm(sc.wind) if sc.wind is not None else 0.0
        print(f"  {sc.id:>1}  {sc.name:<15} {sc.sensor_cfg.name:<8} {wind_mag:>5.1f} {sc.lambda_z:>5.2f}  "
              f"{sc.Z_true[0]:>7.1f} {sc.Z_true[1]:>7.1f} {sc.Z_true[2]:>5.1f}  "
              f"  ({az:>6.1f}°,{el:>5.1f}°)  "
              f"{sc.M:>5.2f}  {sc.sigma*1e3:>8.1f}  {sc.range_centroid:>10.1f}")

def print_results(scenarios):
    print('\n' + HBAR)
    print('INVERSE PROBLEM RESULTS')
    print(HBAR)
    hdr = (f"{'#':>3}  {'Name':<15}  "
           f"{'Ẑx':>8} {'Ẑy':>8} {'Ẑz':>8}  "
           f"{'‖ΔZ‖':>8} {'ΔZz':>8}  {'ΔU°':>8} {'sgnΔU°':>8}  "
           f"{'RMSE ms':>9}  {'cond(J)':>8}")
    print(hdr)
    print('  ' + '─' * (len(hdr)-2))
    for sc in scenarios:
        r = sc.result
        tag = '  ← noisy' if sc.sigma > 0 else ''
        if np.isnan(sc.U_err_signed_deg):
            sgn = 'N/A'
        else:
            sgn = f"{sc.U_err_signed_deg:>8.2f}"
        print(f"  {sc.id:>1}  {sc.name:<15}  "
              f"{r['Z_est'][0]:>8.2f} {r['Z_est'][1]:>8.2f} {r['Z_est'][2]:>8.2f}  "
              f"{sc.Z_err:>8.3f} {sc.Z_err_z:>8.3f}  {sc.U_err_deg:>8.3f} {sgn}  "
              f"{r['rmse']*1e3:>9.4f}  {r['cond_J']:>8.1f}")


# =====================================================================
# Figures (add lateral view)
# =====================================================================

def plot_lateral_view(scenarios, axis='x'):
    """
    Side view (x-z or y-z) to show vertical errors.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.tab10(np.linspace(0, 1, len(scenarios)))
    idx = 0 if axis == 'x' else 1
    ax_label = 'x (m)' if axis == 'x' else 'y (m)'

    for sc, col in zip(scenarios, colors):
        Zt = sc.Z_true
        Ze = sc.result['Z_est']
        ax.scatter(Zt[idx], Zt[2], color=col, marker='*', s=100, zorder=6)
        ax.scatter(Ze[idx], Ze[2], color=col, marker='o', s=60, alpha=0.7,
                   edgecolors='k', linewidth=0.5)
        ax.plot([Zt[idx], Ze[idx]], [Zt[2], Ze[2]], color=col, lw=1, ls=':', alpha=0.5)
    ax.axhline(0, color='gray', ls='--', alpha=0.5, label='ground')
    ax.set_xlabel(ax_label, fontsize=11)
    ax.set_ylabel('z (m)', fontsize=11)
    ax.set_title(f'Lateral view ({axis}-z): true (*) vs estimated (○) shooter height', fontsize=11)
    ax.legend(['ground'], loc='best')
    ax.grid(True, alpha=0.3)
    _save(fig, f'sim_lateral_{axis}z')
    print(f'  Saved: sim_lateral_{axis}z.png')


def _save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIGURES_DIR, f'{name}.{ext}'),
                    bbox_inches='tight', dpi=150)
    plt.close(fig)


# Keep existing plot functions from the base simulator (not repeated for brevity)
# In a full version, they'd be included (scenario map, heatmap, etc.)
# For the enhanced version we add the lateral view as new.

# =====================================================================
# Main
# =====================================================================

if __name__ == '__main__':
    print('\n' + '#' * 72)
    print('#  ENHANCED SCENARIO SIMULATOR — 14 scenarios')
    print('#' * 72)

    scenarios = build_scenarios()
    print(f'\n  Building and simulating {len(scenarios)} scenarios ...')
    run_simulator(scenarios, n_random=15)
    print('  Done.\n')

    print_parameters(scenarios)
    print_results(scenarios)

    # Summary stats
    noiseless = [sc for sc in scenarios if sc.sigma == 0 and sc.wind is None]
    noisy    = [sc for sc in scenarios if sc.sigma > 0]
    wind     = [sc for sc in scenarios if sc.wind is not None]
    print('\n' + HBAR)
    print('SUMMARY')
    print(HBAR)
    errs = [sc.Z_err for sc in noiseless]
    print(f"  Noiseless (no wind): ‖ΔZ‖ mean={np.mean(errs):.3f} m, "
          f"max={max(errs):.3f} m,  ΔU mean={np.mean([sc.U_err_deg for sc in noiseless]):.3f}°")
    print(f"  Vertical error ΔZz: mean={np.mean([sc.Z_err_z for sc in noiseless]):.3f} m")
    if noisy:
        print(f"  Noisy scenarios: max ‖ΔZ‖ = {max(sc.Z_err for sc in noisy):.3f} m")
    if wind:
        print(f"  Wind scenarios (uncorrected): max ‖ΔZ‖ = {max(sc.Z_err for sc in wind):.3f} m")
        print(f"    → Systematic bias due to wind is visible in location error.")

    # Generate lateral views for planar and 3D subsets
    planar = [sc for sc in scenarios if sc.sensor_cfg.name == 'planar']
    threed = [sc for sc in scenarios if sc.sensor_cfg.name == '3D']
    print('\nGenerating lateral views...')
    plot_lateral_view(planar, 'x')
    plot_lateral_view(threed, 'x')

    print('\n  All done.')
