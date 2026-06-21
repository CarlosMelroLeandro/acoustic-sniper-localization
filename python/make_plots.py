"""
make_plots.py — Factorial study visualisations
Saves all figures to ../figures/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

# ── Load ──────────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent
df = pd.read_parquet(_ROOT / "results" / "factorial_results.parquet")
OUT = _ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Convenience
METHODS  = ["A", "B", "C"]
GEOMS    = ["circ_50", "circ_100", "circ_200", "rect_100", "rect_200", "rect_500", "random_500"]
METHOD_COLORS = {"A": "#e15759", "B": "#4e79a7", "C": "#59a14f"}
GEOM_LABELS = {
    "circ_50":    "Circ R=50",
    "circ_100":   "Circ R=100",
    "circ_200":   "Circ R=200",
    "rect_100":   "Rect 100×100",
    "rect_200":   "Rect 200×200",
    "rect_500":   "Rect 500×500",
    "random_500": "Random 500",
}
SIGMA_VALS = sorted(df["sigma_sync_ms"].unique())
N_VALS     = sorted(df["N"].unique())
V_VALS     = sorted(df["v"].unique())
PDET_VALS  = sorted(df["P_det"].unique())

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})

# ── Fig 1: RMS heatmap — geometry × method ───────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
fig.suptitle("Mean RMS 2-D error [m] — geometry × method\n"
             "(averaged over N, σ_sync, v, P_det)", y=1.01)

for ax, method in zip(axes, METHODS):
    sub = df[df["method"] == method]
    pivot = sub.groupby("geometry")["rms_2d"].mean().reindex(GEOMS)
    bars = ax.barh(
        [GEOM_LABELS[g] for g in GEOMS],
        pivot.values,
        color=METHOD_COLORS[method],
        edgecolor="white",
    )
    ax.axvline(100, color="black", lw=1.2, ls="--", label="100 m target")
    ax.set_xlabel("Mean RMS [m]")
    ax.set_title(f"Method {method}")
    ax.set_xlim(0, 900)
    for bar, val in zip(bars, pivot.values):
        if not np.isnan(val):
            ax.text(val + 8, bar.get_y() + bar.get_height() / 2,
                    f"{val:.0f}", va="center", fontsize=9)

axes[0].set_ylabel("Sensor geometry")
plt.tight_layout()
plt.savefig(OUT / "fig1_rms_geometry_method.png", bbox_inches="tight")
plt.close()
print("fig1 saved")

# ── Fig 2: RMS vs N, one line per method ──────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
fig.suptitle("Mean RMS vs N — by geometry group\n"
             "(Method C, averaged over σ_sync, v, P_det)")

geom_groups = {
    "Circular":   ["circ_50", "circ_100", "circ_200"],
    "Rectangular":["rect_100", "rect_200", "rect_500"],
    "Random":     ["random_500"],
}
group_colors = {
    "circ_50": "#aec6e8", "circ_100": "#4e79a7", "circ_200": "#1a3d6b",
    "rect_100": "#f7c6a3", "rect_200": "#e15759", "rect_500": "#8b1a1a",
    "random_500": "#59a14f",
}

for ax, method in zip(axes, METHODS):
    sub = df[df["method"] == method]
    for geom in GEOMS:
        g = sub[sub["geometry"] == geom].groupby("N")["rms_2d"].mean()
        ax.plot(g.index, g.values,
                marker="o", lw=1.8,
                color=group_colors[geom],
                label=GEOM_LABELS[geom])
    ax.axhline(100, color="black", lw=1.2, ls="--")
    ax.set_xlabel("N sensors")
    ax.set_title(f"Method {method}")
    ax.set_xticks(N_VALS)
    ax.set_ylim(0, 1200)
    ax.set_ylabel("Mean RMS [m]")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=7,
           bbox_to_anchor=(0.5, -0.08), frameon=False)
plt.tight_layout()
plt.savefig(OUT / "fig2_rms_vs_N.png", bbox_inches="tight")
plt.close()
print("fig2 saved")

# ── Fig 3: RMS vs σ_sync, one line per method ────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
for method in METHODS:
    sub = df[df["method"] == method]
    g = sub.groupby("sigma_sync_ms")["rms_2d"].mean()
    ax.plot(g.index, g.values, marker="o", lw=2,
            color=METHOD_COLORS[method], label=f"Method {method}")

ax.axhline(100, color="black", lw=1.2, ls="--", label="100 m target")
ax.set_xlabel("σ_sync [ms]")
ax.set_ylabel("Mean RMS [m]")
ax.set_title("RMS vs clock sync error — averaged over all other factors")
ax.legend()
ax.set_xticks(SIGMA_VALS)
ax.set_ylim(0, 700)
plt.tight_layout()
plt.savefig(OUT / "fig3_rms_vs_sigma_sync.png", bbox_inches="tight")
plt.close()
print("fig3 saved")

# ── Fig 4: fraction ≤ 100 m — heatmap N × σ_sync for Method C ───────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Fraction of trials ≤ 100 m  (averaged over geometry, v, P_det)")

for ax, method in zip(axes, METHODS):
    sub = df[df["method"] == method]
    pivot = sub.groupby(["N", "sigma_sync_ms"])["frac_le_100m"].mean().unstack()
    im = ax.imshow(pivot.values, aspect="auto", vmin=0, vmax=1,
                   cmap="RdYlGn", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{v:.0f}" for v in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.astype(int))
    ax.set_xlabel("σ_sync [ms]")
    ax.set_ylabel("N sensors")
    ax.set_title(f"Method {method}")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7.5,
                        color="white" if v < 0.4 or v > 0.85 else "black")

plt.colorbar(im, ax=axes[-1], label="Fraction ≤ 100 m")
plt.tight_layout()
plt.savefig(OUT / "fig4_frac100m_heatmap.png", bbox_inches="tight")
plt.close()
print("fig4 saved")

# ── Fig 5: RMS vs v, Method C, by geometry ───────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
for geom in GEOMS:
    sub = df[(df["method"] == "C") & (df["geometry"] == geom)]
    g = sub.groupby("v")["rms_2d"].mean()
    ax.plot(g.index, g.values, marker="o", lw=1.8,
            color=group_colors[geom], label=GEOM_LABELS[geom])

ax.axhline(100, color="black", lw=1.2, ls="--", label="100 m target")
ax.set_xlabel("Projectile speed v [m/s]")
ax.set_ylabel("Mean RMS [m]")
ax.set_title("RMS vs projectile speed — Method C\n(averaged over N, σ_sync, P_det)")
ax.legend(fontsize=9)
ax.set_xticks(V_VALS)
ax.set_ylim(0, 600)
plt.tight_layout()
plt.savefig(OUT / "fig5_rms_vs_v.png", bbox_inches="tight")
plt.close()
print("fig5 saved")

# ── Fig 6: RMS vs P_det, Method C, by N ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
n_colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(N_VALS)))
for n, col in zip(N_VALS, n_colors):
    sub = df[(df["method"] == "C") & (df["N"] == n)]
    g = sub.groupby("P_det")["rms_2d"].mean()
    ax.plot(g.index, g.values, marker="o", lw=2,
            color=col, label=f"N={n}")

ax.axhline(100, color="black", lw=1.2, ls="--", label="100 m target")
ax.set_xlabel("P_det")
ax.set_ylabel("Mean RMS [m]")
ax.set_title("RMS vs detection probability — Method C\n(averaged over geometry, σ_sync, v)")
ax.legend(ncol=2, fontsize=9)
ax.set_xticks(PDET_VALS)
ax.set_ylim(0, 600)
plt.tight_layout()
plt.savefig(OUT / "fig6_rms_vs_pdet.png", bbox_inches="tight")
plt.close()
print("fig6 saved")

# ── Fig 7: Pareto scatter — frac≤100m vs RMS (Method C only) ─────────────────
fig, ax = plt.subplots(figsize=(9, 6))
sub = df[df["method"] == "C"].copy()
sub = sub[sub["n_valid"] >= 50]

sc = ax.scatter(
    sub["rms_2d"], sub["frac_le_100m"],
    c=sub["N"], cmap="plasma",
    s=6, alpha=0.35, linewidths=0,
)
ax.axvline(100, color="black", lw=1.2, ls="--")
ax.axhline(0.9,  color="black", lw=1.2, ls=":")
ax.set_xlabel("RMS 2-D error [m]")
ax.set_ylabel("Fraction of trials ≤ 100 m")
ax.set_title("Pareto scatter — Method C\n(dot colour = N sensors)")
ax.set_xlim(0, 600)
ax.set_ylim(0, 1.05)
plt.colorbar(sc, ax=ax, label="N sensors")

# Annotate the acceptance quadrant
ax.fill_betweenx([0.9, 1.05], 0, 100, alpha=0.08, color="green")
ax.text(5, 0.92, "TARGET\nZONE", fontsize=9, color="green")
plt.tight_layout()
plt.savefig(OUT / "fig7_pareto_scatter.png", bbox_inches="tight")
plt.close()
print("fig7 saved")

# ── Fig 8: Failure rates — n_fail_noise + n_fail_solver by N and P_det ───────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Trial failure rates — Method C")

# Panel A: noise failures (dropout) by N and P_det
for pdet, ls in zip(PDET_VALS, ["-", "--", ":"]):
    sub = df[(df["method"] == "C") & (df["P_det"] == pdet)]
    g = sub.groupby("N").apply(
        lambda x: (x["n_fail_noise"] / 200).mean()
    )
    axes[0].plot(g.index, g.values, marker="o", lw=2,
                 ls=ls, label=f"P_det={pdet}")
axes[0].set_xlabel("N sensors")
axes[0].set_ylabel("Mean dropout failure rate")
axes[0].set_title("Dropout failures (N_active < 4)")
axes[0].legend()
axes[0].set_xticks(N_VALS)
axes[0].set_ylim(0, 0.5)

# Panel B: solver failures by geometry
for geom in GEOMS:
    sub = df[(df["method"] == "C") & (df["geometry"] == geom)]
    g = sub.groupby("N").apply(
        lambda x: (x["n_fail_solver"] / 200).mean()
    )
    axes[1].plot(g.index, g.values, marker="o", lw=1.8,
                 color=group_colors[geom], label=GEOM_LABELS[geom])
axes[1].set_xlabel("N sensors")
axes[1].set_ylabel("Mean solver failure rate")
axes[1].set_title("Solver failures (diverged) — Method C")
axes[1].legend(fontsize=8)
axes[1].set_xticks(N_VALS)
axes[1].set_ylim(0, 0.3)

plt.tight_layout()
plt.savefig(OUT / "fig8_failure_rates.png", bbox_inches="tight")
plt.close()
print("fig8 saved")

# ── Fig 9: Best configs strip — top-20 by frac_le_100m then rms_2d ───────────
top = (
    df[df["n_valid"] >= 100]
    .sort_values(["frac_le_100m", "rms_2d"], ascending=[False, True])
    .head(20)
    .reset_index(drop=True)
)
top["label"] = (
    "N=" + top["N"].astype(str)
    + "  σ=" + top["sigma_sync_ms"].astype(str) + "ms"
    + "  " + top["geometry"]
    + "  M" + top["method"]
    + "  p=" + top["P_det"].astype(str)
)

fig, ax = plt.subplots(figsize=(10, 7))
colors = [METHOD_COLORS[m] for m in top["method"]]
bars = ax.barh(top["label"][::-1], top["rms_2d"][::-1],
               color=colors[::-1], edgecolor="white")
ax.axvline(100, color="black", lw=1.2, ls="--", label="100 m target")
for bar, val, frac in zip(bars, top["rms_2d"][::-1], top["frac_le_100m"][::-1]):
    ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} m  ({frac:.0%})", va="center", fontsize=8.5)
ax.set_xlabel("RMS 2-D error [m]")
ax.set_title("Top-20 configurations (ranked by frac≤100m, then RMS)")
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=METHOD_COLORS[m], label=f"Method {m}") for m in METHODS]
ax.legend(handles=legend_elements, loc="lower right")
ax.set_xlim(0, 30)
plt.tight_layout()
plt.savefig(OUT / "fig9_top20_configs.png", bbox_inches="tight")
plt.close()
print("fig9 saved")

print(f"\nAll figures saved to {OUT}/")
