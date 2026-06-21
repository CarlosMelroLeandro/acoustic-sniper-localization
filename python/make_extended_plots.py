"""
make_extended_plots.py — Figures for the extended calibration study.
Reads extended_mc_results.parquet and extended_mc_trials.parquet.
Saves figures to ../figures/ with prefix ext_.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

BASE = Path(__file__).parent.parent
RES  = BASE / "results"
OUT  = BASE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

df_cond   = pd.read_parquet(RES / "extended_mc_results.parquet")
df_trials = pd.read_parquet(RES / "extended_mc_trials.parquet")

CONFIGS  = ["Base", "C1", "C2", "C3", "C4"]
SIGMA_US = sorted(df_cond["sigma_t_us"].unique())
PDET_VALS = sorted(df_cond["P_det"].unique())

CONFIG_LABELS = {
    "Base": "Base\n(Z,U only)",
    "C1":   "C1\n+Mach M",
    "C2":   "C2\n+Wind w",
    "C3":   "C3\n+GPS ΔS",
    "C4":   "C4\n(all)",
}
CONFIG_COLORS = {
    "Base": "#4e79a7",
    "C1":   "#f28e2b",
    "C2":   "#e15759",
    "C3":   "#59a14f",
    "C4":   "#b07aa1",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

# ── Fig ext1: RMS 2D vs σ_t, one line per config (P_det=1) ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
fig.suptitle("RMS 2-D position error vs timestamp jitter\n(N=7 sensors, circ R=200 m)")

for ax, pdet in zip(axes, sorted(PDET_VALS, reverse=True)):
    sub = df_cond[df_cond["P_det"] == pdet]
    for cfg in CONFIGS:
        g = sub[sub["config"] == cfg].sort_values("sigma_t_us")
        ax.plot(g["sigma_t_us"], g["rms_2d"], marker="o", lw=2,
                color=CONFIG_COLORS[cfg], label=cfg)
    ax.axhline(100, color="black", lw=1.2, ls="--", label="100 m target")
    ax.set_xlabel("σ_t [µs]")
    ax.set_ylabel("RMS 2-D error [m]")
    ax.set_title(f"P_det = {pdet}")
    ax.set_xticks(SIGMA_US)
    ax.set_yscale("log")
    ax.legend()

plt.tight_layout()
plt.savefig(OUT / "ext1_rms_vs_sigma.png", bbox_inches="tight")
plt.close()
print("ext1 saved")

# ── Fig ext2: RMS degradation ratio vs Base (bar chart) ────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("RMS 2-D error relative to Base config\n(ratio > 1 means degradation)")

for ax, pdet in zip(axes, sorted(PDET_VALS, reverse=True)):
    sub = df_cond[df_cond["P_det"] == pdet]
    x_locs = np.arange(len(SIGMA_US))
    width = 0.15
    for i, cfg in enumerate(CONFIGS):
        g  = sub[sub["config"] == cfg].sort_values("sigma_t_us")
        g0 = sub[sub["config"] == "Base"].sort_values("sigma_t_us")
        ratio = g["rms_2d"].values / g0["rms_2d"].values
        ax.bar(x_locs + i * width, ratio, width,
               color=CONFIG_COLORS[cfg], label=cfg)
    ax.axhline(1.0, color="black", lw=1.2, ls="-")
    ax.axhline(2.0, color="red",   lw=1.2, ls="--", label="2× limit")
    ax.set_xticks(x_locs + width * 2)
    ax.set_xticklabels([f"{int(s)} µs" for s in SIGMA_US])
    ax.set_xlabel("σ_t")
    ax.set_ylabel("RMS ratio (config / Base)")
    ax.set_title(f"P_det = {pdet}")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT / "ext2_rms_ratio.png", bbox_inches="tight")
plt.close()
print("ext2 saved")

# ── Fig ext3: Condition number κ(J) per config ──────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
sub = df_cond[df_cond["P_det"] == 1.0]

for cfg in ["C1", "C2", "C3", "C4"]:
    g = sub[sub["config"] == cfg].sort_values("sigma_t_us")
    ax.plot(g["sigma_t_us"], g["med_kappa"], marker="o", lw=2,
            color=CONFIG_COLORS[cfg], label=cfg)

ax.axhline(1e4, color="gray", lw=1, ls=":", label="κ=10⁴ (caution)")
ax.axhline(1e6, color="red",  lw=1, ls="--", label="κ=10⁶ (ill-posed)")
ax.set_xlabel("σ_t [µs]")
ax.set_ylabel("Median condition number κ(J)")
ax.set_yscale("log")
ax.set_title("Identifiability: Jacobian condition number at solution\n(P_det=1.0)")
ax.set_xticks(SIGMA_US)
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "ext3_condition_number.png", bbox_inches="tight")
plt.close()
print("ext3 saved")

# ── Fig ext4: Extra-parameter RMS — M, wind, ΔS ────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Extended parameter estimation accuracy (P_det=1.0)")

sub = df_cond[df_cond["P_det"] == 1.0]

# Mach number
ax = axes[0]
for cfg in ["C1", "C4"]:
    g = sub[sub["config"] == cfg].sort_values("sigma_t_us")
    ax.plot(g["sigma_t_us"], g["rms_M"], marker="o", lw=2,
            color=CONFIG_COLORS[cfg], label=cfg)
ax.axhline(0.3, color="gray", ls="--", lw=1, label="σ_prior(M)=0.3")
ax.set_xlabel("σ_t [µs]"); ax.set_ylabel("RMS error in M"); ax.set_title("Mach number M")
ax.set_xticks(SIGMA_US); ax.legend()

# Wind (wx, wy combined)
ax = axes[1]
for cfg in ["C2", "C4"]:
    g = sub[sub["config"] == cfg].sort_values("sigma_t_us")
    # Combined horizontal wind RMS
    rms_w = np.sqrt((g["rms_wx"]**2 + g["rms_wy"]**2) / 2)
    ax.plot(g["sigma_t_us"], rms_w, marker="o", lw=2,
            color=CONFIG_COLORS[cfg], label=f"{cfg} (wx,wy)")
ax.axhline(5.0, color="gray", ls="--", lw=1, label="σ_prior(w)=5 m/s")
ax.set_xlabel("σ_t [µs]"); ax.set_ylabel("RMS error [m/s]"); ax.set_title("Wind speed (wx, wy)")
ax.set_xticks(SIGMA_US); ax.legend()

# GPS offsets
ax = axes[2]
for cfg in ["C3", "C4"]:
    g = sub[sub["config"] == cfg].sort_values("sigma_t_us")
    ax.plot(g["sigma_t_us"], g["rms_dS0"], marker="o", lw=2,
            color=CONFIG_COLORS[cfg], label=f"{cfg} ΔS₀")
    ax.plot(g["sigma_t_us"], g["rms_dS1"], marker="s", lw=2,
            color=CONFIG_COLORS[cfg], ls="--", label=f"{cfg} ΔS₁")
ax.axhline(2.0, color="gray", ls="--", lw=1, label="σ_GPS=2 m (truth)")
ax.set_xlabel("σ_t [µs]"); ax.set_ylabel("RMS ‖ΔS_k‖ [m]"); ax.set_title("Sensor GPS offsets")
ax.set_xticks(SIGMA_US); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT / "ext4_extra_params.png", bbox_inches="tight")
plt.close()
print("ext4 saved")

# ── Fig ext5: Success rate (frac_le_100m) heatmap — config × σ_t ───────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Fraction of trials with 2-D error ≤ 100 m")

for ax, pdet in zip(axes, sorted(PDET_VALS, reverse=True)):
    sub = df_cond[df_cond["P_det"] == pdet]
    pivot = sub.pivot(index="config", columns="sigma_t_us", values="frac_le_100m")
    pivot = pivot.reindex(CONFIGS)
    im = ax.imshow(pivot.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(SIGMA_US)))
    ax.set_xticklabels([f"{int(s)} µs" for s in SIGMA_US])
    ax.set_yticks(range(len(CONFIGS)))
    ax.set_yticklabels(CONFIGS)
    ax.set_xlabel("σ_t"); ax.set_title(f"P_det = {pdet}")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if v < 0.4 or v > 0.85 else "black")

plt.colorbar(im, ax=axes[-1], label="Fraction ≤ 100 m")
plt.tight_layout()
plt.savefig(OUT / "ext5_success_heatmap.png", bbox_inches="tight")
plt.close()
print("ext5 saved")

# ── Fig ext6: Trial-level scatter — err_2d distribution per config ──────────
fig, ax = plt.subplots(figsize=(10, 5))
valid = df_trials[df_trials["ok"] & ~df_trials["dropout"] &
                  (df_trials["sigma_t_us"] == 200.0) &
                  (df_trials["P_det"] == 1.0)]

parts = ax.violinplot(
    [valid[valid["config"] == cfg]["err_2d"].clip(upper=500).values
     for cfg in CONFIGS],
    positions=range(len(CONFIGS)), widths=0.6, showmedians=True,
)
for pc, cfg in zip(parts["bodies"], CONFIGS):
    pc.set_facecolor(CONFIG_COLORS[cfg])
    pc.set_alpha(0.7)
ax.set_xticks(range(len(CONFIGS)))
ax.set_xticklabels(CONFIGS)
ax.axhline(100, color="black", lw=1.2, ls="--", label="100 m target")
ax.set_ylabel("2-D error [m]")
ax.set_title("Error distribution per config (σ_t=200 µs, P_det=1.0, clipped at 500 m)")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "ext6_violin.png", bbox_inches="tight")
plt.close()
print("ext6 saved")

# ── Fig ext7: Tornado — mean absolute residual per parameter (C4 only) ──────
# Use mean absolute estimation error as proxy for tornado contribution
c4_200 = df_cond[(df_cond["config"] == "C4") &
                 (df_cond["sigma_t_us"] == 200.0) &
                 (df_cond["P_det"] == 1.0)].iloc[0]

params  = ["Z (2D pos)", "M", "wx", "wy", "wz", "ΔS₀", "ΔS₁"]
values  = [
    c4_200["rms_2d"],
    c4_200["rms_M"] * 100,    # ×100 for Mach → metres-equivalent scale
    c4_200["rms_wx"],
    c4_200["rms_wy"],
    c4_200["rms_wz"],
    c4_200["rms_dS0"],
    c4_200["rms_dS1"],
]
units  = ["m", "(×100)", "m/s", "m/s", "m/s", "m", "m"]

sort_idx = np.argsort(values)[::-1]
params_s = [params[i] for i in sort_idx]
values_s = [values[i] for i in sort_idx]
units_s  = [units[i] for i in sort_idx]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(params_s[::-1], values_s[::-1], color="#b07aa1", edgecolor="white")
for bar, val, u in zip(bars, values_s[::-1], units_s[::-1]):
    ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} {u}", va="center", fontsize=9)
ax.set_xlabel("RMS estimation error (mixed units; see labels)")
ax.set_title("Tornado chart — C4 parameter estimation errors\n(σ_t=200 µs, P_det=1.0)")
plt.tight_layout()
plt.savefig(OUT / "ext7_tornado.png", bbox_inches="tight")
plt.close()
print("ext7 saved")

print(f"\nAll extended figures saved to {OUT}/")
