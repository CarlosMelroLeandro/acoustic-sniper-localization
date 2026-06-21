"""
geometry_generator.py
=====================
Sensor array layouts for the smartphone acoustic grid feasibility study.

All arrays return an (N, 3) float64 array of sensor positions in metres.
Heights default to z=1.0 m (smartphone held at waist level).
"""

import numpy as np

__all__ = [
    "circular_array",
    "rectangular_grid",
    "random_uniform",
    "GEOMETRIES",
]


def circular_array(
    N: int,
    R: float,
    center: tuple = (0.0, 0.0),
    z: float = 1.0,
) -> np.ndarray:
    """
    N sensors placed uniformly on a circle of radius R.

    Parameters
    ----------
    N : int     Number of sensors (≥ 4 for 3-D localization).
    R : float   Circle radius [m].
    center :    (x, y) of the circle centre [m].
    z : float   Common sensor height [m].

    Returns
    -------
    (N, 3) array  — columns: x, y, z.
    """
    if N < 1:
        raise ValueError(f"N must be ≥ 1, got {N}")
    angles = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    xs = center[0] + R * np.cos(angles)
    ys = center[1] + R * np.sin(angles)
    return np.column_stack([xs, ys, np.full(N, float(z))])


def rectangular_grid(
    N: int,
    Lx: float,
    Ly: float,
    center: tuple = (0.0, 0.0),
    z: float = 1.0,
) -> np.ndarray:
    """
    N sensors arranged on an Lx × Ly rectangular grid.

    The grid dimensions nx × ny are chosen so that nx/ny ≈ Lx/Ly and
    nx × ny ≥ N.  The first N grid points (row-major order) are returned,
    so the spacing is always uniform but the last row may be partially
    filled for non-square N values.

    Parameters
    ----------
    N : int     Target number of sensors.
    Lx, Ly :    Grid extent in x and y [m].
    center :    (x, y) of the grid centre [m].
    z : float   Common sensor height [m].
    """
    if N < 1:
        raise ValueError(f"N must be ≥ 1, got {N}")
    ratio = Lx / Ly
    ny = max(2, int(round(np.sqrt(N / ratio))))
    nx = int(np.ceil(N / ny))
    # Re-check: if nx*ny < N, add one more column
    while nx * ny < N:
        nx += 1

    xs_1d = np.linspace(-Lx / 2.0, Lx / 2.0, nx) + center[0]
    ys_1d = np.linspace(-Ly / 2.0, Ly / 2.0, ny) + center[1]
    xx, yy = np.meshgrid(xs_1d, ys_1d)
    pts = np.column_stack([xx.ravel(), yy.ravel(), np.full(nx * ny, float(z))])
    return pts[:N].copy()


def random_uniform(
    N: int,
    Lx: float,
    Ly: float,
    center: tuple = (0.0, 0.0),
    z: float = 1.0,
    seed=None,
) -> np.ndarray:
    """
    N sensors drawn uniformly at random inside an Lx × Ly area.

    Parameters
    ----------
    N : int     Number of sensors.
    Lx, Ly :    Area extent [m].
    center :    (x, y) of the area centre [m].
    z : float   Common sensor height [m].
    seed :      Seed for numpy.random.default_rng.
    """
    if N < 1:
        raise ValueError(f"N must be ≥ 1, got {N}")
    rng = np.random.default_rng(seed)
    xs = center[0] + rng.uniform(-Lx / 2.0, Lx / 2.0, N)
    ys = center[1] + rng.uniform(-Ly / 2.0, Ly / 2.0, N)
    return np.column_stack([xs, ys, np.full(N, float(z))])


# ---------------------------------------------------------------------------
# Dispatch dictionary used by sensitivity_analyzer.py
# ---------------------------------------------------------------------------
# Each entry is a callable (N, seed=None) -> (N, 3) array.
# 'seed' is accepted (but ignored) by all non-random generators so the
# caller can use a uniform interface.

GEOMETRIES: dict = {
    "circ_50":    lambda N, seed=None: circular_array(N, R=50.0),
    "circ_100":   lambda N, seed=None: circular_array(N, R=100.0),
    "circ_200":   lambda N, seed=None: circular_array(N, R=200.0),
    "rect_100":   lambda N, seed=None: rectangular_grid(N, Lx=100.0, Ly=100.0),
    "rect_200":   lambda N, seed=None: rectangular_grid(N, Lx=200.0, Ly=200.0),
    "rect_500":   lambda N, seed=None: rectangular_grid(N, Lx=500.0, Ly=500.0),
    "random_500": lambda N, seed=None: random_uniform(N, Lx=500.0, Ly=500.0, seed=seed),
}


# ---------------------------------------------------------------------------
# GDOP helper (for CRLB analysis, not used by the MC loop)
# ---------------------------------------------------------------------------

def tdoa_gdop_2d(sensors: np.ndarray, target: np.ndarray, c: float = 343.0) -> float:
    """
    Approximate 2-D GDOP for TDOA localization.

    Uses sensor 0 as TDOA reference.  Only the x-y components are considered.

    GDOP = c * sqrt( trace( (G^T G)^{-1} ) )
    where G_i = u_ref - u_i  (dimensionless unit-vector difference, x-y only).

    Returns inf if the matrix is singular.
    """
    Z = np.asarray(target, dtype=float)
    S = np.asarray(sensors, dtype=float)
    diffs = Z[:2] - S[:, :2]
    r = np.linalg.norm(diffs, axis=1)
    u = diffs / r[:, np.newaxis]          # (N, 2) unit vectors from sensor→Z
    # G rows for sensors 1..N-1 relative to sensor 0
    G = u[1:] - u[0]                      # (N-1, 2)
    GtG = G.T @ G
    try:
        GtG_inv = np.linalg.inv(GtG)
        return float(c * np.sqrt(np.trace(GtG_inv)))
    except np.linalg.LinAlgError:
        return np.inf


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    for name, fn in GEOMETRIES.items():
        for N in (4, 8, 12):
            arr = fn(N, seed=42)
            assert arr.shape == (N, 3), f"{name} N={N}: shape mismatch"
    print("geometry_generator: all shapes OK")

    # Print GDOP table for circular arrays
    import sys
    print("\n2-D GDOP for circular arrays (target at centre, c=343 m/s):")
    print(f"  {'Geometry':<12}  {'N':>4}  {'GDOP':>8}")
    for R in (50, 100, 200):
        for N in (4, 6, 8, 12, 16):
            s = circular_array(N, R)
            g = tdoa_gdop_2d(s, np.array([0., 0., 0.]))
            print(f"  circ_R={R:<4}  {N:>4}  {g:>8.3f}")
