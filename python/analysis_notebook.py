# %% [markdown]
# # Acoustic Sniper Localisation — Statistical & Sensitivity Analysis
#
# This notebook runs the localisation algorithms on the seven‑sensor benchmark
# and on synthetic scenarios to quantify:
#
# - Position and direction errors
# - Sensitivity to timing noise
# - Sensitivity to Mach number uncertainty
# - Effect of sensor geometry (planar vs. 3D array)
# - Influence of Tikhonov regularisation on $Z_z$
#
# The code imports the localisation module (`sniper_localization`) and the
# scenario simulator (`simulator`).  Make sure both files are in the same
# directory as this notebook.

# %% [markdown]
# ## 1.  Setup – imports and paths

# %%
import numpy as np
import matplotlib
%matplotlib inline
import matplotlib.pyplot as plt
import os, sys

# Ensure the scripts can be imported (adjust path if needed)
sys.path.insert(0, os.path.dirname(os.path.abspath('__file__')))

# Import the main localisation script (the one we just updated)
import sniper_localization as loc

# Import the scenario simulator (the enhanced version)
from simulator import (
    build_scenarios, run_simulator, pos_error, pos_error_z,
    angle_error_abs_deg, angle_error_signed_deg,
    S_PLANAR, S_3D, Scenario
)

# For reproducibility
np.random.seed(42)

print("Setup complete.  Available functions from sniper_localization and simulator.")

# %% [markdown]
# ## 2.  Run the baseline algorithms on the benchmark dataset

# %%
# Reproduce the main analysis from sniper_localization.py
gamma0 = np.full(loc.n, 0.01)

# Algorithm A
Z_A, U_A, gh_A, gc_A, cond_A = loc.algorithm_A(gamma0, verbose=True)

# Algorithm B
Z_B, U_B, g_B, hist_B, conv_B, div_B = loc.algorithm_B(gamma0, verbose=True)

# Algorithm C  (bounded NLS with multi‑start)
Z_warm = Z_A.copy()
Z_warm[2] = 0.0   # ground level
U_warm = U_A.copy()

Z_C, U_C, nls_best, param_std, cond_J = loc.algorithm_C(
    Z_warm, U_warm, n_random=300,
    z_bounds=(-5.0, 30.0),
    el_bounds=(-np.pi/3, np.pi/3),
    lambda_z=0.0,
    z_prior=0.0,
    verbose=True
)

# %% [markdown]
# ## 3.  Quick error summary for the benchmark

# %%
def print_summary_line(name, Z, U, dt_obs=loc.delta_t_obs):
    rmse = loc.rmse_fwd(Z, U)
    print(f"{name:20s} | Z = ({Z[0]:8.2f}, {Z[1]:8.2f}, {Z[2]:8.2f}) m  | RMSE = {rmse:.4e} s")

print("\n--- Benchmark summary ---")
print_summary_line("Algorithm A", Z_A, U_A)
print_summary_line("Algorithm B", Z_B, U_B)
print_summary_line("Algorithm C", Z_C, U_C)
print(f"\nUncertainty (C, unscaled σ=1): σZx={param_std[0]:.2e}, σZy={param_std[1]:.2e}, σZz={param_std[2]:.2e}")
print(f"Condition number of Jacobian: {cond_J:.1f}")

# %% [markdown]
# ## 4.  Systematic study with the scenario simulator
#
# We will build all 14 scenarios (planar, 3D, noisy, windy) and solve each one with Algorithm C.

# %%
scenarios = build_scenarios()
print(f"Simulating {len(scenarios)} scenarios ...")
run_simulator(scenarios, n_random=60)

# %% [markdown]
# ## 5.  Tabulate position and direction errors

# %%
import pandas as pd

records = []
for sc in scenarios:
    records.append({
        'name': sc.name,
        'sensor': sc.sensor_cfg.name,
        'sigma_ms': sc.sigma * 1000,
        'M': sc.M,
        'wind': np.linalg.norm(sc.wind) if sc.wind is not None else 0,
        'lambda_z': sc.lambda_z,
        'Z_true': sc.Z_true,
        'U_true': sc.U_true,
        'Z_est': sc.result['Z_est'],
        'U_est': sc.result['U_est'],
        'pos_err': sc.Z_err,
        'z_err': sc.Z_err_z,
        'dir_err_deg': sc.U_err_deg,
        'rmse_ms': sc.result['rmse'] * 1e3,
        'cond_J': sc.result.get('cond_J', np.nan)
    })

df = pd.DataFrame(records)
df[['name', 'sensor', 'sigma_ms', 'M', 'wind', 'pos_err', 'z_err', 'dir_err_deg', 'rmse_ms']].round(3)

# %% [markdown]
# ## 6.  Effect of timing noise (scenarios S01, S09, S10)
#
# All share the same geometry (planar, shooter north) but have different $\sigma$.

# %%
noise_sc = df[df['name'].isin(['S01-North', 'S09-LowNoise', 'S10-HighNoise'])]
print(noise_sc[['name', 'sigma_ms', 'pos_err', 'z_err', 'dir_err_deg', 'rmse_ms']])

# Plot
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, metric, ylabel in zip(axes,
                              ['pos_err', 'z_err', 'dir_err_deg'],
                              ['‖ΔZ‖ (m)', 'ΔZz (m)', 'ΔU (°)']):
    ax.bar(noise_sc['sigma_ms'].astype(str), noise_sc[metric], color='steelblue', edgecolor='k')
    ax.set_xlabel('σ (ms)')
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
fig.suptitle('Influence of timing noise on localization errors', fontsize=13)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7.  Sensitivity to Mach number (comparison S01 vs S08)

# %%
mach_sc = df[df['name'].isin(['S01-North', 'S08-HighMach'])]
print(mach_sc[['name', 'M', 'pos_err', 'z_err', 'dir_err_deg', 'rmse_ms']])

fig, ax = plt.subplots()
ax.bar(mach_sc['M'].astype(str), mach_sc['pos_err'], color=['steelblue', 'darkorange'], edgecolor='k')
ax.set_xlabel('Mach number')
ax.set_ylabel('‖ΔZ‖ (m)')
ax.grid(True, alpha=0.3)
ax.set_title('Position error vs. Mach number')
plt.show()

# %% [markdown]
# ## 8.  Planar vs. 3D sensor array (S01 vs S11)

# %%
geom_sc = df[df['name'].isin(['S01-North', 'S11-3Darray'])]
print(geom_sc[['name', 'sensor', 'pos_err', 'z_err', 'dir_err_deg']])

fig, ax = plt.subplots()
width = 0.35
x = np.arange(2)
ax.bar(x - width/2, geom_sc['pos_err'], width, label='Position error (m)', color='steelblue')
ax.bar(x + width/2, geom_sc['z_err'], width, label='Vertical error (m)', color='tomato')
ax.set_xticks(x)
ax.set_xticklabels(geom_sc['sensor'])
ax.set_ylabel('Error')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_title('Planar vs 3D array')
plt.show()

# %% [markdown]
# ## 9.  Effect of Tikhonov regularisation (S14 vs S01)

# %%
reg_sc = df[df['name'].isin(['S01-North', 'S14-Regularised'])]
print(reg_sc[['name', 'lambda_z', 'pos_err', 'z_err', 'z_prior']])

# %% [markdown]
# ## 10. Box‑plots of position error grouped by noise level / geometry

# %%
# Add a category column
df['category'] = df['sensor'] + ' | σ=' + df['sigma_ms'].astype(str)

fig, ax = plt.subplots(figsize=(10, 5))
df.boxplot(column='pos_err', by='category', ax=ax, rot=45)
ax.set_ylabel('Position error (m)')
ax.set_title('Position error across all scenarios')
plt.suptitle('')
plt.tight_layout()
plt.show()
