"""
make_sec9_figures.py
====================
Generates all figures for §9 (Full-Factorial MC Study) of the IEEE TAES paper.

Figures produced (all in /mnt/hypatia/invAcust/figures/):
  sec9_fig1_rms_geometry_method.pdf/png   — RMS vs geometry × method (bar chart)
  sec9_fig2_rms_vs_sigma.pdf/png          — RMS vs σ_sync for each method
  sec9_fig3_heatmap_frac100m.pdf/png      — Success fraction heatmap (N × σ_sync)
  sec9_fig4_rms_vs_N.pdf/png             — RMS vs N, one line per method
  sec9_fig5_pareto_scatter.pdf/png        — Pareto-optimal configs scatter

Style: IEEE TAES single-column width (3.5 in), publication-ready, colorblind-safe.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RESULTS = Path("/mnt/hypatia/invAcust/results/factorial_results.parquet")
FIG_DIR = Path("/mnt/hypatia/invAcust/figures")
FIG_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         8,
    "axes.labelsize":    8,
    "axes.titlesize":    8,
    "legend.fontsize":   7,
    "xtick.labelsize":   7,
    "ytick.labelsize":   7,
    "lines.linewidth":   1.2,
    "lines.markersize":  4,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.02,
})

# Colorblind-safe palette (Wong 2011)
COLORS = {
    "A": "#E69F00",   # orange
    "B": "#56B4E9",   # sky blue
    "C": "#009E73",   # green
}
METHOD_LABEL = {"A": "Method A (TDOA)", "B": "Method B (Δt)", "C": "Method C (hybrid)"}

GEO_ORDER = ["circ_50", "circ_100", "circ_200", "rect_100", "rect_200", "rect_500", "random_500"]
GEO_SHORT  = {
    "circ_50":    "Circ 50m",
    "circ_100":   "Circ 100m",
    "circ_200":   "Circ 200m",
    "rect_100":   "Rect 100m",
    "rect_200":   "Rect 200m",
    "rect_500":   "Rect 500m",
    "random_500": "Rand 500m",
}


def _save(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  saved {stem}.{{pdf,png}}")


def load() -> pd.DataFrame:
    df = pd.read_parquet(RESULTS)
    # Cap outliers for display (>1 km → NaN for plotting)
    df.loc[df["rms_2d"] > 1_000, "rms_2d"] = np.nan
    return df


# ---------------------------------------------------------------------------
# Fig 1 — RMS vs geometry × method (grouped bar chart)
# ---------------------------------------------------------------------------
def fig1_rms_geometry_method(df: pd.DataFrame) -> None:
    agg = (
        df.groupby(["geometry", "method"])["rms_2d"]
        .median()
        .unstack("method")
        .reindex(GEO_ORDER)
    )

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = np.arange(len(GEO_ORDER))
    w = 0.25
    for i, meth in enumerate(["A", "B", "C"]):
        ax.bar(x + (i - 1) * w, agg[meth].fillna(0),
               width=w, label=METHOD_LABEL[meth],
               color=COLORS[meth], edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([GEO_SHORT[g] for g in GEO_ORDER],
                       rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("Median 2-D RMS error (m)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylim(bottom=0.5)
    ax.legend(loc="upper left", framealpha=0.8)
    ax.set_title("(a) RMS error by geometry and method")
    ax.grid(axis="y", which="major", linewidth=0.4, alpha=0.5)

    _save(fig, "sec9_fig1_rms_geometry_method")


# ---------------------------------------------------------------------------
# Fig 2 — RMS vs σ_sync (one line per method, log-log)
# ---------------------------------------------------------------------------
def fig2_rms_vs_sigma(df: pd.DataFrame) -> None:
    agg = (
        df.groupby(["sigma_sync_ms", "method"])["rms_2d"]
        .median()
        .unstack("method")
    )

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for meth in ["A", "B", "C"]:
        ax.plot(agg.index, agg[meth], "o-",
                color=COLORS[meth], label=METHOD_LABEL[meth])

    # Sync level markers
    for ms, label in [(1, "Audio/Wi-Fi\n1 ms"), (3, "BLE\n3 ms"), (10, "NTP\n10 ms")]:
        if ms in agg.index:
            ax.axvline(ms, color="grey", linestyle=":", linewidth=0.8, alpha=0.7)
            ax.text(ms, ax.get_ylim()[1] if ax.get_ylim()[1] > 1 else 1,
                    label, ha="center", va="bottom", fontsize=5.5, color="grey")

    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\sigma_{\rm sync}$ (ms)")
    ax.set_ylabel("Median 2-D RMS error (m)")
    ax.set_title("(b) RMS vs. synchronisation error")
    ax.legend(loc="upper left", framealpha=0.8)
    ax.grid(which="major", linewidth=0.4, alpha=0.5)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())

    _save(fig, "sec9_fig2_rms_vs_sigma")


# ---------------------------------------------------------------------------
# Fig 3 — Heatmap: success fraction (N × σ_sync) for Method C, P_det=1
# ---------------------------------------------------------------------------
def fig3_heatmap(df: pd.DataFrame) -> None:
    sub = df[(df["method"] == "C") & (df["P_det"] == 1.0)]
    pivot = (
        sub.groupby(["N", "sigma_sync_ms"])["frac_le_100m"]
        .mean()
        .unstack("sigma_sync_ms")
    )

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                   vmin=0, vmax=1, origin="lower")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{v:.0f}" for v in pivot.columns], fontsize=6.5)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.astype(int), fontsize=6.5)
    ax.set_xlabel(r"$\sigma_{\rm sync}$ (ms)")
    ax.set_ylabel("Number of sensors $N$")
    ax.set_title("(c) Fraction of trials $\leq 100$ m\n(Method C, $P_{\\rm det}=1$)")

    # Annotate cells
    for r in range(pivot.shape[0]):
        for c in range(pivot.shape[1]):
            val = pivot.values[r, c]
            ax.text(c, r, f"{val:.2f}", ha="center", va="center",
                    fontsize=5, color="black" if 0.2 < val < 0.85 else "white")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction $\leq 100$ m", fontsize=7)

    _save(fig, "sec9_fig3_heatmap_frac100m")


# ---------------------------------------------------------------------------
# Fig 4 — RMS vs N (one line per method, median over geometry/sigma/v/Pdet)
# ---------------------------------------------------------------------------
def fig4_rms_vs_N(df: pd.DataFrame) -> None:
    agg = (
        df.groupby(["N", "method"])["rms_2d"]
        .median()
        .unstack("method")
    )

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for meth in ["A", "B", "C"]:
        ax.plot(agg.index, agg[meth], "o-",
                color=COLORS[meth], label=METHOD_LABEL[meth])

    ax.set_yscale("log")
    ax.set_xlabel("Number of sensors $N$")
    ax.set_ylabel("Median 2-D RMS error (m)")
    ax.set_title("(d) RMS vs. sensor count")
    ax.legend(framealpha=0.8)
    ax.grid(which="major", linewidth=0.4, alpha=0.5)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))

    _save(fig, "sec9_fig4_rms_vs_N")


# ---------------------------------------------------------------------------
# Fig 5 — Pareto scatter: rms_2d vs bias_2d, top conditions only
# ---------------------------------------------------------------------------
def fig5_pareto(df: pd.DataFrame) -> None:
    if "bias_2d" not in df.columns:
        print("  fig5 skipped: bias_2d column not present in this Parquet")
        return

    sub = df[(df["frac_le_100m"] >= 0.8) & (df["n_valid"] >= 10)].copy()
    if sub.empty:
        print("  fig5 skipped: no conditions with frac_le_100m >= 0.8")
        return

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for meth in ["A", "B", "C"]:
        m = sub[sub["method"] == meth]
        ax.scatter(m["rms_2d"], m["bias_2d"],
                   s=15, alpha=0.5, color=COLORS[meth], label=METHOD_LABEL[meth])

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("RMS 2-D error (m)")
    ax.set_ylabel("Bias 2-D (m)")
    ax.set_title("(e) RMS vs. bias — accepted conditions")
    ax.legend(markerscale=2, framealpha=0.8)
    ax.grid(which="major", linewidth=0.4, alpha=0.5)

    _save(fig, "sec9_fig5_pareto_scatter")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loading {RESULTS}")
    df = load()
    print(f"  {len(df)} rows, columns: {list(df.columns)}")
    print()

    print("Generating figures...")
    fig1_rms_geometry_method(df)
    fig2_rms_vs_sigma(df)
    fig3_heatmap(df)
    fig4_rms_vs_N(df)
    fig5_pareto(df)

    print("\nAll figures saved to", FIG_DIR)
