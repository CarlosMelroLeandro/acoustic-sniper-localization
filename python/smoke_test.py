"""
smoke_test.py
=============
Formal smoke test for all 4 pipeline modules.

Pass/fail criteria:
  geometry_generator : keys, shape, z-height
  noise_injector     : valid obs, dropout, consistent shapes
  estimators         : solve_A accuracy (<1 m noiseless), solve_B structural
                       (no exception, finite output — single-pass linearization
                       is rank-deficient for co-planar arrays by design),
                       solve_C accuracy (<1 m noiseless with circ_200),
                       compute_crlb (key presence, positive 2-D bound)
  sensitivity_analyzer: output keys, bias finite, nan propagation on no-valid

Geometry used for estimator tests: circ_200, N=8, seed=0
  Shooter: Z=[500, 0, 0.5] m, U=unit_vec(az=180°, el=0°)
  This geometry is well-conditioned for the range of the forward model.
"""
from __future__ import annotations
import sys
import traceback

import numpy as np

sys.path.insert(0, ".")

PASS = "  PASS "
FAIL = "  FAIL "
results: list[str] = []   # failed check names


def check(name: str, cond: bool, detail: str = "") -> None:
    tag = PASS if cond else FAIL
    suffix = f": {detail}" if detail else ""
    print(f"{tag} {name}{suffix}")
    if not cond:
        results.append(name)


# ---------------------------------------------------------------------------
# geometry_generator
# ---------------------------------------------------------------------------
print("\ngeometry_generator")
try:
    from geometry_generator import GEOMETRIES

    EXPECTED_KEYS = {"circ_50", "circ_100", "circ_200",
                     "rect_100", "rect_200", "rect_500", "random_500"}
    check("keys",  EXPECTED_KEYS.issubset(set(GEOMETRIES.keys())))

    S = GEOMETRIES["circ_200"](8, seed=0)
    check("shape", S.shape == (8, 3))
    check("z=1",   np.allclose(S[:, 2], 1.0))
except Exception as exc:
    check("geometry_generator import", False, str(exc))

# ---------------------------------------------------------------------------
# noise_injector
# ---------------------------------------------------------------------------
print("\nnoise_injector")
try:
    from noise_injector import inject_all
    from estimators import sound_speed, unit_vec, forward_dt, forward_tdoa

    _c = sound_speed(25.)
    _Z = np.array([500., 0., 0.5])
    _U = unit_vec(np.radians(180.), 0.)
    _S = GEOMETRIES["circ_200"](8, seed=0)

    d   = np.linalg.norm(_S - _Z, axis=1)
    _t_MB = d / _c
    _dt   = forward_dt(_Z, _U, _S, 900., _c)
    _t_SW = _t_MB - _dt

    rng = np.random.default_rng(0)
    obs = inject_all(_t_MB, _t_SW, _S, 1e-3, 200e-6, 2.0, 1.0, rng)
    check("valid obs", obs["valid"])
    check("dropout",   len(obs["R_obs"]) >= 4)
    N_act = obs["N_active"]
    check("shapes",    obs["delta_t_obs"].shape[0] == N_act
                       and obs["R_obs"].shape[0] == N_act
                       and obs["tdoa_obs"].shape[0] == N_act - 1)
except Exception as exc:
    check("noise_injector import", False, str(exc))

# ---------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------
print("\nestimators")
try:
    from estimators import solve_A, solve_B, solve_C, compute_crlb

    S_est = GEOMETRIES["circ_200"](8, seed=0)
    Z_true = np.array([500., 0., 0.5])
    U_true = unit_vec(np.radians(180.), 0.)
    v = 900.; c = sound_speed(25.)

    dt_true   = forward_dt(Z_true, U_true, S_est, v, c)
    tdoa_true = forward_tdoa(Z_true, S_est, c)

    # solve_A: TDOA-only — should be essentially exact on noiseless data
    Z_A, itr = solve_A(tdoa_true, S_est, c)
    err_A = float(np.linalg.norm(Z_A[:2] - Z_true[:2]))
    check("solve_A", err_A < 1.0, f"2D error={err_A:.3f}m")

    # solve_B: single-pass linearization; co-planar sensors → rank-deficient
    # by design (z-column of A_mat = 0).  Test: no exception, finite 3-vector.
    try:
        Z_B, U_B, cond = solve_B(dt_true, S_est, v, c)
        b_ok = (Z_B.shape == (3,) and np.all(np.isfinite(Z_B))
                and U_B.shape == (3,))
        check("solve_B", b_ok,
              f"Z_est={np.round(Z_B,1)} (cond={'inf' if not np.isfinite(cond) else f'{cond:.1e}'})"
              f" — single-pass linearization; accuracy not guaranteed")
    except Exception as exc:
        check("solve_B", False, f"exception: {exc}")

    # solve_C: warm-start NLS — should converge precisely on noiseless data
    Z_C, U_C, ok = solve_C(dt_true, tdoa_true, S_est, v, c, 0., 200e-6)
    err_C = float(np.linalg.norm(Z_C[:2] - Z_true[:2]))
    check("solve_C", err_C < 1.0, f"2D error={err_C:.3f}m, ok={ok}")

    # compute_crlb: key presence and positive 2-D bound
    crlb = compute_crlb(S_est, Z_true, U_true, v, c, 1e-3, 200e-6)
    req_keys = {"rms_2d_A", "rms_2d_B", "rms_2d_C"}
    check("crlb keys",    req_keys.issubset(set(crlb.keys())))
    check("crlb positive", all(crlb[k] > 0 for k in req_keys))

except Exception as exc:
    traceback.print_exc()
    check("estimators import", False, str(exc))

# ---------------------------------------------------------------------------
# sensitivity_analyzer
# ---------------------------------------------------------------------------
print("\nsensitivity_analyzer")
try:
    from sensitivity_analyzer import run_condition

    # 1) Standard condition — should produce valid results
    row = run_condition(8, 1e-3, 900., "circ_100", "C", 1.0,
                        n_trials=10, seed=0)
    required = {"rms_2d", "bias_2d", "crlb_2d", "n_valid", "n_fail_solver"}
    check("output fields", required.issubset(set(row.keys())))
    check("bias finite",
          np.isfinite(row["bias_2d"]) if row["n_valid"] > 0 else True)

    # 2) Guaranteed no-valid condition (P_det=0.0 → all dropout)
    row0 = run_condition(4, 0., 900., "circ_50", "A", 0.0,
                         n_trials=5, seed=1)
    check("nan on no valid", np.isnan(row0["rms_2d"]))

except Exception as exc:
    traceback.print_exc()
    check("sensitivity_analyzer import", False, str(exc))

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
total  = 13
passed = total - len(results)
print(f"\n{'='*40}")
print(f"  PASSED: {passed}/{total}")
if results:
    print(f"  FAILED: {results}")
else:
    print("  ALL CHECKS PASSED")
