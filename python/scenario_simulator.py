"""
Acoustic Sniper Localization — Scenario Simulator
==================================================
Uses the forward model  Δt_k = (‖S_k-Z‖/c) [1 - sin(θ_M + γ_k)]
to generate synthetic observations for 10 configurable scenarios and
then solves the inverse problem with Algorithm C (multi-start NLS).

Each scenario specifies:
  Z_true  — true shooter position  [m]
  U_true  — true bullet direction  (unit vector)
  M       — Mach number
  sigma   — timing-noise std deviation  [s]   (0 = noiseless)

Output
------
  - Console report: scenario parameters + localization errors
  - figures/sim_*.pdf/png: scenario maps and error analysis
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from dataclasses import dataclass, field
from typing import Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(0)   # reproducible noise

# =====================================================================
# Reference sensor array (benchmark, Table 1)
# =====================================================================

S_REF = np.array([
    [100.0, 200.0,  1.0],   # s1
    [123.0,  15.0,  0.5],   # s2
    [231.0, 120.0,  1.5],   # s3
    [240.0, 120.0,  2.0],   # s4
    [ 23.0,  80.0,  0.5],   # s5
    [ 91.0, 100.0,  1.5],   # s6
    [ 40.0,  72.0,  2.0],   # s7
], dtype=float)

# =====================================================================
# Physics
# =====================================================================

def sound_speed(tau_c: float = 25.0) -> float:
    return 331.3 * np.sqrt(1.0 + tau_c / 273.15)

def mach_angle(M: float) -> float:
    return np.arcsin(1.0 / M)

def unit_vec(az_deg: float, el_deg: float) -> np.ndarray:
    """Direction vector from azimuth and elevation (degrees)."""
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    return np.array([np.cos(el) * np.cos(az),
                     np.cos(el) * np.sin(az),
                     np.sin(el)])

def normalise(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)

# =====================================================================
# Forward model  (fully parameterised — no global state)
# =====================================================================

def forward(Z: np.ndarray, U: np.ndarray, S: np.ndarray,
            M: float, tau: float = 25.0) -> np.ndarray:
    """
    Predict Δt_k for all sensors.

    Parameters
    ----------
    Z : (3,)  shooter position [m]
    U : (3,)  bullet direction (unit vector)
    S : (n,3) sensor positions [m]
    M : float Mach number
    tau : float atmospheric temperature [°C]

    Returns
    -------
    delta_t : (n,) predicted time differences [s]
    """
    c     = sound_speed(tau)
    theta = mach_angle(M)
    diffs = S - Z
    r     = np.linalg.norm(diffs, axis=1)
    cos_g = np.clip((diffs @ U) / r, -1.0, 1.0)
    gamma = np.arccos(cos_g)
    q     = 1.0 - np.sin(theta + gamma)
    return r * q / c


def gamma_angles(Z: np.ndarray, U: np.ndarray,
                 S: np.ndarray) -> np.ndarray:
    """γ_k for each sensor."""
    diffs = S - Z
    r     = np.linalg.norm(diffs, axis=1)
    return np.degrees(np.arccos(np.clip((diffs @ U) / r, -1.0, 1.0)))


def is_valid(delta_t: np.ndarray) -> bool:
    """All observations must be strictly positive."""
    return bool(np.all(delta_t > 0))

# =====================================================================
# Inverse solver  (Algorithm C — multi-start LM)
# =====================================================================

def _residuals(x: np.ndarray, dt_obs: np.ndarray,
               S: np.ndarray, M: float) -> np.ndarray:
    Z  = x[:3]
    az, el = x[3], x[4]
    U  = np.array([np.cos(el) * np.cos(az),
                   np.cos(el) * np.sin(az),
                   np.sin(el)])
    return forward(Z, U, S, M) - dt_obs


def solve(dt_obs: np.ndarray, S: np.ndarray, M: float,
          n_random: int = 60,
          Z_warm: Optional[np.ndarray] = None,
          U_warm: Optional[np.ndarray] = None) -> dict:
    """
    Multi-start Levenberg-Marquardt NLS.

    Returns dict with keys: Z_est, U_est, cost, residual_norm
    """
    best_res  = None
    best_cost = np.inf

    # Warm start from provided initial guess
    if Z_warm is not None and U_warm is not None:
        az0 = float(np.arctan2(U_warm[1], U_warm[0]))
        el0 = float(np.arcsin(np.clip(U_warm[2], -1, 1)))
        x0  = np.array([*Z_warm, az0, el0])
        res = least_squares(_residuals, x0, args=(dt_obs, S, M),
                            method='lm', xtol=1e-12, ftol=1e-12, max_nfev=5_000)
        if res.cost < best_cost:
            best_cost, best_res = res.cost, res

    # Random starts
    for _ in range(n_random):
        Zr  = np.array([np.random.uniform(-800, 800),
                        np.random.uniform(-800, 800),
                        np.random.uniform(-20, 20)])
        azr = np.random.uniform(-np.pi, np.pi)
        elr = np.random.uniform(-np.pi / 2, np.pi / 2)
        x0  = np.array([*Zr, azr, elr])
        res = least_squares(_residuals, x0, args=(dt_obs, S, M),
                            method='lm', xtol=1e-12, ftol=1e-12, max_nfev=5_000)
        if res.cost < best_cost:
            best_cost, best_res = res.cost, res

    x    = best_res.x
    Z_est = x[:3]
    az, el = x[3], x[4]
    U_est = normalise(np.array([np.cos(el) * np.cos(az),
                                 np.cos(el) * np.sin(az),
                                 np.sin(el)]))
    return {
        'Z_est'         : Z_est,
        'U_est'         : U_est,
        'cost'          : best_cost,
        'residual_norm' : float(np.linalg.norm(best_res.fun)),
        'rmse'          : float(np.sqrt(np.mean(best_res.fun ** 2))),
    }

# =====================================================================
# Error metrics
# =====================================================================

def pos_error(Z_est, Z_true):
    return float(np.linalg.norm(Z_est - Z_true))

def angle_error_deg(U_est, U_true):
    """Angular error between two direction vectors (degrees)."""
    dot = np.clip(np.dot(U_est, normalise(U_true)), -1.0, 1.0)
    return float(np.degrees(np.arccos(np.abs(dot))))   # unsigned angle

# =====================================================================
# Scenario dataclass
# =====================================================================

@dataclass
class Scenario:
    id:      int
    name:    str
    desc:    str
    Z_true:  np.ndarray          # (3,) true shooter position
    U_true:  np.ndarray          # (3,) true bullet direction (unit)
    M:       float = 2.67        # Mach number
    sigma:   float = 0.0         # timing-noise std dev [s]
    S:       np.ndarray = field(default_factory=lambda: S_REF.copy())
    tau:     float = 25.0        # temperature [°C]

    # filled in by simulate()
    delta_t_true:  np.ndarray = field(default=None, repr=False)
    delta_t_obs:   np.ndarray = field(default=None, repr=False)
    gamma_true:    np.ndarray = field(default=None, repr=False)
    result:        dict       = field(default=None, repr=False)

    def __post_init__(self):
        self.U_true = normalise(self.U_true)

    def simulate(self) -> None:
        """Compute forward model and add noise."""
        self.delta_t_true = forward(self.Z_true, self.U_true, self.S, self.M, self.tau)
        if self.sigma > 0:
            noise = np.random.normal(0, self.sigma, len(self.S))
            self.delta_t_obs = np.maximum(self.delta_t_true + noise, 1e-6)
        else:
            self.delta_t_obs = self.delta_t_true.copy()
        self.gamma_true = gamma_angles(self.Z_true, self.U_true, self.S)
        assert is_valid(self.delta_t_true), f"Scenario {self.id}: invalid (Δt ≤ 0)"

    def solve(self, n_random: int = 200) -> None:
        """Run multi-start NLS on the noisy observations."""
        self.result = solve(self.delta_t_obs, self.S, self.M,
                            n_random=n_random)

    @property
    def Z_err(self) -> float:
        return pos_error(self.result['Z_est'], self.Z_true)

    @property
    def U_err_deg(self) -> float:
        return angle_error_deg(self.result['U_est'], self.U_true)

    @property
    def c(self) -> float:
        return sound_speed(self.tau)

    @property
    def range_centroid(self) -> float:
        """Distance from shooter to sensor-array centroid."""
        return float(np.linalg.norm(self.Z_true - self.S.mean(axis=0)))


# =====================================================================
# 10 Scenarios
# =====================================================================

def build_scenarios() -> list[Scenario]:
    """
    Return 10 pre-defined scenarios covering:
      - Four cardinal directions (S01-S04)
      - Two diagonal shooters  (S05-S06)
      - Long-range shooter     (S07)
      - Mach-number variation  (S08)
      - Low noise              (S09, σ = 2 ms)
      - High noise             (S10, σ = 10 ms)
    """
    # Array centroid: ≈ (121, 101, 1.2)
    scenarios = [

        Scenario(
            id=1, name='S01-North',
            desc='Shooter due north of array, bullet going south',
            Z_true=np.array([130.0, 420.0, 2.0]),
            U_true=unit_vec(az_deg=-90.0, el_deg=0.0),   # south
            M=2.67, sigma=0.0,
        ),

        Scenario(
            id=2, name='S02-South',
            desc='Shooter due south of array, bullet going north',
            Z_true=np.array([130.0, -180.0, 2.0]),
            U_true=unit_vec(az_deg=90.0, el_deg=0.0),    # north
            M=2.67, sigma=0.0,
        ),

        Scenario(
            id=3, name='S03-West',
            desc='Shooter due west of array, bullet going east',
            Z_true=np.array([-280.0, 100.0, 2.0]),
            U_true=unit_vec(az_deg=0.0, el_deg=0.0),     # east
            M=2.67, sigma=0.0,
        ),

        Scenario(
            id=4, name='S04-East',
            desc='Shooter due east of array, bullet going west',
            Z_true=np.array([520.0, 100.0, 2.0]),
            U_true=unit_vec(az_deg=180.0, el_deg=0.0),   # west
            M=2.67, sigma=0.0,
        ),

        Scenario(
            id=5, name='S05-NW-diagonal',
            desc='Shooter NW of array, bullet going SE',
            Z_true=np.array([-200.0, 380.0, 2.0]),
            U_true=unit_vec(az_deg=-45.0, el_deg=2.0),   # SE + slight climb
            M=2.67, sigma=0.0,
        ),

        Scenario(
            id=6, name='S06-SW-diagonal',
            desc='Shooter SW of array, bullet going NE',
            Z_true=np.array([-160.0, -160.0, 2.0]),
            U_true=unit_vec(az_deg=45.0, el_deg=3.0),    # NE + slight climb
            M=2.67, sigma=0.0,
        ),

        Scenario(
            id=7, name='S07-LongRange',
            desc='Distant shooter (≈ 800 m), bullet going SE',
            Z_true=np.array([-540.0, 640.0, 2.0]),
            U_true=unit_vec(az_deg=-50.0, el_deg=1.0),
            M=2.67, sigma=0.0,
        ),

        Scenario(
            id=8, name='S08-HighMach',
            desc='High Mach number (M=3.5), same geometry as S01',
            Z_true=np.array([130.0, 420.0, 2.0]),
            U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
            M=3.5, sigma=0.0,
        ),

        Scenario(
            id=9, name='S09-LowNoise',
            desc='Low timing noise (σ=2 ms), same geometry as S01',
            Z_true=np.array([130.0, 420.0, 2.0]),
            U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
            M=2.67, sigma=0.002,
        ),

        Scenario(
            id=10, name='S10-HighNoise',
            desc='High timing noise (σ=10 ms), same geometry as S01',
            Z_true=np.array([130.0, 420.0, 2.0]),
            U_true=unit_vec(az_deg=-90.0, el_deg=0.0),
            M=2.67, sigma=0.010,
        ),
    ]
    return scenarios


# =====================================================================
# Simulation runner
# =====================================================================

def run_simulator(scenarios: list[Scenario], n_random: int = 200) -> None:
    """Simulate and solve every scenario in-place."""
    for sc in scenarios:
        sc.simulate()
        sc.solve(n_random=n_random)


# =====================================================================
# Console report
# =====================================================================

HBAR = '─' * 120

def print_parameters(scenarios):
    print('\n' + HBAR)
    print('SCENARIO PARAMETERS (forward model)')
    print(HBAR)
    hdr = (f"{'#':>3}  {'Name':<20}  {'Zx':>7} {'Zy':>7} {'Zz':>5}  "
           f"{'U (az°,el°)':>15}  {'M':>5}  {'σ (ms)':>8}  "
           f"{'Range(m)':>10}  {'Δt range (ms)':>18}")
    print(hdr)
    print('  ' + '─' * (len(hdr) - 2))
    for sc in scenarios:
        az = np.degrees(np.arctan2(sc.U_true[1], sc.U_true[0]))
        el = np.degrees(np.arcsin(sc.U_true[2]))
        dt_min = sc.delta_t_true.min() * 1e3
        dt_max = sc.delta_t_true.max() * 1e3
        print(f"  {sc.id:>1}  {sc.name:<20}  "
              f"{sc.Z_true[0]:>7.1f} {sc.Z_true[1]:>7.1f} {sc.Z_true[2]:>5.1f}  "
              f"  ({az:>6.1f}°,{el:>5.1f}°)  "
              f"{sc.M:>5.2f}  {sc.sigma*1e3:>8.1f}  "
              f"{sc.range_centroid:>10.1f}  "
              f"  [{dt_min:>7.1f}, {dt_max:>7.1f}]")


def print_gamma_table(scenarios):
    print('\n' + HBAR)
    print('γ_k VALUES (degrees) — angle between sensor and bullet direction')
    print(HBAR)
    n_sensors = len(S_REF)
    header = f"{'#':>3}  {'Name':<20}  " + \
             ''.join(f"{'s'+str(k+1):>8}" for k in range(n_sensors))
    print(header)
    print('  ' + '─' * len(header))
    for sc in scenarios:
        vals = ''.join(f"{sc.gamma_true[k]:>8.2f}" for k in range(n_sensors))
        print(f"  {sc.id:>1}  {sc.name:<20}  {vals}")


def print_results(scenarios):
    print('\n' + HBAR)
    print('INVERSE PROBLEM RESULTS  (Algorithm C — multi-start NLS)')
    print(HBAR)
    hdr = (f"{'#':>3}  {'Name':<20}  "
           f"{'Ẑx':>8} {'Ẑy':>8} {'Ẑz':>8}  "
           f"{'‖ΔZ‖ m':>10}  {'ΔU °':>8}  "
           f"{'RMSE ms':>10}  {'‖res‖':>10}")
    print(hdr)
    print('  ' + '─' * (len(hdr) - 2))
    for sc in scenarios:
        r = sc.result
        tag = '  ← noisy' if sc.sigma > 0 else ''
        print(f"  {sc.id:>1}  {sc.name:<20}  "
              f"{r['Z_est'][0]:>8.2f} {r['Z_est'][1]:>8.2f} {r['Z_est'][2]:>8.2f}  "
              f"{sc.Z_err:>10.3f}  {sc.U_err_deg:>8.3f}  "
              f"{r['rmse']*1e3:>10.4f}  {r['residual_norm']:>10.4e}"
              f"{tag}")


# =====================================================================
# Figures
# =====================================================================

def _save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIGURES_DIR, f'{name}.{ext}'),
                    bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_scenario_map(scenarios):
    """
    Top-down (x-y) view of all scenarios:
    sensors (shared), true shooter positions, estimated positions,
    and bullet trajectory rays.
    """
    fig, ax = plt.subplots(figsize=(11, 9))

    # Sensor array
    ax.scatter(S_REF[:, 0], S_REF[:, 1],
               c='royalblue', s=90, marker='^', zorder=5, label='Sensors')
    for k in range(len(S_REF)):
        ax.annotate(f'$s_{k+1}$', S_REF[k, :2] + np.array([4, 4]),
                    fontsize=8, color='royalblue')

    colors = plt.cm.tab10(np.linspace(0, 1, len(scenarios)))

    for sc, col in zip(scenarios, colors):
        zt = sc.Z_true[:2]
        ze = sc.result['Z_est'][:2]
        u2 = sc.U_true[:2] / np.linalg.norm(sc.U_true[:2])  # project to xy

        # True position
        ax.scatter(*zt, color=col, s=120, marker='*', zorder=6)
        # Estimated position
        ax.scatter(*ze, color=col, s=70, marker='o', zorder=6, alpha=0.7,
                   edgecolors='k', linewidth=0.5)
        # Error line (true → estimated)
        ax.plot([zt[0], ze[0]], [zt[1], ze[1]],
                color=col, lw=1, ls=':', alpha=0.5)
        # Bullet ray from true Z
        ray_len = 300
        ax.annotate('', xy=zt + u2 * ray_len, xytext=zt,
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.2),
                    zorder=4)
        ax.text(zt[0] + 4, zt[1] + 4, sc.name[:3], fontsize=7, color=col)

    # Legend patches
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='*', color='gray', markersize=10,
               linestyle='None', label='True position Z'),
        Line2D([0], [0], marker='o', color='gray', markersize=7,
               linestyle='None', label='Estimated position Ẑ'),
        Line2D([0], [0], color='gray', lw=1, ls=':',
               label='Localization error'),
        Line2D([0], [0], marker='^', color='royalblue', markersize=9,
               linestyle='None', label='Sensors'),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc='lower right')
    ax.set_xlabel('x (m)', fontsize=11)
    ax.set_ylabel('y (m)', fontsize=11)
    ax.set_title('Scenario Map — Top View\n'
                 '(* = true shooter, ○ = NLS estimate, arrow = bullet direction)',
                 fontsize=11)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.25)
    _save(fig, 'sim_scenario_map')
    print('  Saved: sim_scenario_map.png')


def plot_delta_t_heatmap(scenarios):
    """
    Heatmap of Δt_k_true [ms] for each scenario × sensor.
    """
    n_sc  = len(scenarios)
    n_sen = len(S_REF)
    data  = np.array([sc.delta_t_true * 1e3 for sc in scenarios])  # (10, 7)

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(data, aspect='auto', cmap='viridis')
    ax.set_xticks(range(n_sen))
    ax.set_xticklabels([f'$s_{k+1}$' for k in range(n_sen)], fontsize=10)
    ax.set_yticks(range(n_sc))
    ax.set_yticklabels([sc.name for sc in scenarios], fontsize=9)
    ax.set_title(r'True $\Delta t_k$ (ms) — scenario × sensor heatmap', fontsize=11)
    plt.colorbar(im, ax=ax, label='ms')
    for i in range(n_sc):
        for j in range(n_sen):
            ax.text(j, i, f'{data[i, j]:.1f}', ha='center', va='center',
                    fontsize=7, color='white' if data[i, j] > data.mean() else 'black')
    plt.tight_layout()
    _save(fig, 'sim_delta_t_heatmap')
    print('  Saved: sim_delta_t_heatmap.png')


def plot_error_bars(scenarios):
    """
    Position error ‖ΔZ‖ and direction error ΔU° per scenario.
    """
    names   = [sc.name for sc in scenarios]
    z_errs  = [sc.Z_err for sc in scenarios]
    u_errs  = [sc.U_err_deg for sc in scenarios]
    colors  = ['tomato' if sc.sigma > 0 else 'steelblue' for sc in scenarios]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    bars1 = ax1.bar(names, z_errs, color=colors, edgecolor='k', alpha=0.85)
    ax1.set_ylabel('Position error  ‖ΔZ‖  (m)', fontsize=10)
    ax1.set_title('Localization errors by scenario  '
                  '(blue = noiseless, red = noisy)', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    for bar, v in zip(bars1, z_errs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.3,
                 f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    bars2 = ax2.bar(names, u_errs, color=colors, edgecolor='k', alpha=0.85)
    ax2.set_ylabel('Direction error  ΔU  (degrees)', fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.tick_params(axis='x', rotation=35)
    for bar, v in zip(bars2, u_errs):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                 f'{v:.2f}°', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    _save(fig, 'sim_errors')
    print('  Saved: sim_errors.png')


def plot_noise_effect(scenarios):
    """
    Compare noiseless (S01) vs. noisy (S09, S10) for sensor s01..s7.
    """
    s01 = next(sc for sc in scenarios if sc.id == 1)
    s09 = next(sc for sc in scenarios if sc.id == 9)
    s10 = next(sc for sc in scenarios if sc.id == 10)

    sensors = np.arange(1, len(S_REF) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sensors, s01.delta_t_true * 1e3, 'ko-', ms=8, lw=2,
            label=r'S01 true $\Delta t_k$ (noiseless)')
    ax.plot(sensors, s09.delta_t_obs  * 1e3, 'bs--', ms=7,
            label=r'S09 observed (σ=2 ms)')
    ax.plot(sensors, s10.delta_t_obs  * 1e3, 'r^--', ms=7,
            label=r'S10 observed (σ=10 ms)')
    ax.set_xlabel('Sensor $k$', fontsize=11)
    ax.set_ylabel(r'$\Delta t_k$  (ms)', fontsize=11)
    ax.set_title('Effect of timing noise on observations  (S01 geometry)', fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    _save(fig, 'sim_noise_effect')
    print('  Saved: sim_noise_effect.png')


def plot_mach_effect(scenarios):
    """
    Compare S01 (M=2.67) vs S08 (M=3.5) predictions.
    """
    s01 = next(sc for sc in scenarios if sc.id == 1)
    s08 = next(sc for sc in scenarios if sc.id == 8)

    sensors = np.arange(1, len(S_REF) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sensors, s01.delta_t_true * 1e3, 'bo-', ms=8, lw=2,
            label=f'S01 M={s01.M}  θ_M={np.degrees(mach_angle(s01.M)):.1f}°')
    ax.plot(sensors, s08.delta_t_true * 1e3, 'rs--', ms=8, lw=2,
            label=f'S08 M={s08.M}  θ_M={np.degrees(mach_angle(s08.M)):.1f}°')
    ax.set_xlabel('Sensor $k$', fontsize=11)
    ax.set_ylabel(r'$\Delta t_k$  (ms)', fontsize=11)
    ax.set_title('Effect of Mach number on observations  (same geometry)',
                 fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    _save(fig, 'sim_mach_effect')
    print('  Saved: sim_mach_effect.png')


def plot_gamma_map(scenarios):
    """
    Polar scatter: for each scenario, plot (γ_k, Δt_k) coloured by sensor.
    Shows the relationship between the look angle and the observed time difference.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    colors_sc = plt.cm.tab10(np.linspace(0, 1, len(scenarios)))

    for sc, col in zip(scenarios, colors_sc):
        ax.scatter(sc.gamma_true, sc.delta_t_true * 1e3,
                   c=[col] * len(S_REF), s=50, alpha=0.7, zorder=4)
        # draw a smooth model curve for reference
    # Reference curves for different ranges
    gamma_grid = np.linspace(0, 160, 500)
    for r_ref, ls in [(200, '-'), (400, '--'), (800, ':')]:
        theta = mach_angle(2.67)
        q_ref = 1.0 - np.sin(theta + np.radians(gamma_grid))
        dt_ref = r_ref * np.maximum(q_ref, 0) / sound_speed(25.0) * 1e3
        ax.plot(gamma_grid, dt_ref, 'k', ls=ls, lw=1.2, alpha=0.5,
                label=f'r = {r_ref} m')

    ax.set_xlabel(r'$\gamma_k$ (degrees)', fontsize=11)
    ax.set_ylabel(r'$\Delta t_k$ (ms)', fontsize=11)
    ax.set_title(r'Observation $\Delta t_k$ vs. look angle $\gamma_k$'
                 '\n(points: all scenarios; curves: model at reference ranges)',
                 fontsize=11)
    ax.legend(fontsize=9, title='Model curves')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 165)
    _save(fig, 'sim_gamma_vs_dt')
    print('  Saved: sim_gamma_vs_dt.png')


# =====================================================================
# Main
# =====================================================================

if __name__ == '__main__':

    print('\n' + '#' * 72)
    print('#  SCENARIO SIMULATOR — Acoustic Inverse Problem')
    print('#  10 scenarios generated with the forward model')
    print('#' * 72)

    scenarios = build_scenarios()

    print(f'\n  Building and simulating {len(scenarios)} scenarios ...')
    run_simulator(scenarios, n_random=60)
    print('  Done.\n')

    print_parameters(scenarios)
    print_gamma_table(scenarios)
    print_results(scenarios)

    # ---- summary statistics ----
    print('\n' + HBAR)
    print('SUMMARY STATISTICS (noiseless scenarios, ids 1-8)')
    print(HBAR)
    noiseless = [sc for sc in scenarios if sc.sigma == 0]
    errs = [sc.Z_err for sc in noiseless]
    print(f"  Position error ‖ΔZ‖ :  "
          f"min={min(errs):.3f} m,  max={max(errs):.3f} m,  "
          f"mean={np.mean(errs):.3f} m")
    u_errs = [sc.U_err_deg for sc in noiseless]
    print(f"  Direction error ΔU   :  "
          f"min={min(u_errs):.3f}°,  max={max(u_errs):.3f}°,  "
          f"mean={np.mean(u_errs):.3f}°")
    noisy = [sc for sc in scenarios if sc.sigma > 0]
    if noisy:
        print(f"\n  Noisy scenarios ({len(noisy)}):")
        for sc in noisy:
            print(f"    {sc.name}:  ‖ΔZ‖ = {sc.Z_err:.3f} m,  "
                  f"ΔU = {sc.U_err_deg:.3f}°,  RMSE = {sc.result['rmse']*1e3:.2f} ms")

    print('\n' + HBAR)
    print('GENERATING FIGURES')
    print(HBAR)
    plot_scenario_map(scenarios)
    plot_delta_t_heatmap(scenarios)
    plot_error_bars(scenarios)
    plot_noise_effect(scenarios)
    plot_mach_effect(scenarios)
    plot_gamma_map(scenarios)

    print('\n  All done.')
