"""
Integration smoke-test for the Fusion Node.

Runs the Django test client entirely in-process — no network required.
Simulates a full shot cycle: register sensors → send events → verify result.

Usage:
    PYTHONPATH=/mnt/hypatia/pyenv python3 test_integration.py
"""

import os
import sys
import json

# ── Django setup (must happen before any model imports) ───────────────────────
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fusion.settings')
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, '/mnt/hypatia/pyenv')          # TF/sklearn not needed here

import django
django.setup()

from django.test import TestCase, Client
from django.test.utils import setup_test_environment
setup_test_environment()

# ── solver / scenario imports ─────────────────────────────────────────────────
_PYTHON_DIR = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, _PYTHON_DIR)
from scenario_simulatorV2 import build_scenarios

# ── run migrations on an in-memory DB ────────────────────────────────────────
from django.test.runner import DiscoverRunner
runner = DiscoverRunner(verbosity=0)
old_config = runner.setup_databases()

# ─────────────────────────────────────────────────────────────────────────────

def _post(client, url, payload):
    return client.post(url, data=json.dumps(payload),
                       content_type='application/json')

def _get(client, url):
    return client.get(url, content_type='application/json')


def run_tests():
    client = Client()

    # ── 1. Build scenario S01 (known ground truth) ────────────────────────────
    sc = build_scenarios()[0]
    sc.simulate()
    Z_true = sc.Z_true
    print(f"Ground truth:  Z={Z_true}  M={sc.M}")

    # ── 2. Register sensors ───────────────────────────────────────────────────
    print("\n[1] Registering sensors …")
    for k, pos in enumerate(sc.S):
        r = _post(client, '/api/sensors/', {
            'sensor_id': f'sensor_{k:02d}',
            'pos_x': float(pos[0]),
            'pos_y': float(pos[1]),
            'pos_z': float(pos[2]),
        })
        assert r.status_code in (200, 201), f"Sensor reg failed: {r.content}"
    print(f"   {len(sc.S)} sensors registered.")

    # ── 3. Send events (all with same shot_id) ────────────────────────────────
    print("\n[2] Sending events …")
    SHOT_ID = 'shot_test_001'
    last_response = None
    for k in range(len(sc.S)):
        payload = {
            'sensor_id': f'sensor_{k:02d}',
            'shot_id':   SHOT_ID,
            'dt_local':  float(sc.delta_t_obs[k]),
            'confidence': 1.0,
        }
        r = _post(client, '/api/events/', payload)
        assert r.status_code == 201, f"Event {k} failed ({r.status_code}): {r.content}"
        last_response = r.json()
        print(f"   sensor_{k:02d}  Δt={sc.delta_t_obs[k]:.4f}s  → "
              f"status={last_response['status']}  n_events={last_response['n_events']}")

    # ── 4. Get result ─────────────────────────────────────────────────────────
    print("\n[3] Fetching result …")
    r = _get(client, f'/api/result/{SHOT_ID}/')
    assert r.status_code == 200, f"Result fetch failed: {r.content}"
    result = r.json()

    assert result['status'] == 'solved', f"Expected 'solved', got: {result['status']}"

    Z_est = result['Z_x'], result['Z_y'], result['Z_z']
    U_est = result['U_x'], result['U_y'], result['U_z']
    import numpy as np
    err_m = float(np.linalg.norm(np.array(Z_est) - Z_true))

    print(f"\n   Z_true = [{Z_true[0]:.1f}, {Z_true[1]:.1f}, {Z_true[2]:.1f}]")
    print(f"   Z_est  = [{Z_est[0]:.1f}, {Z_est[1]:.1f}, {Z_est[2]:.1f}]")
    print(f"   Error  = {err_m:.2f} m")
    print(f"   RMSE   = {result['rmse']:.4e} s")
    print(f"   Events = {len(result['events'])}")

    assert err_m < 10.0, f"Position error too large: {err_m:.1f} m"
    assert result['rmse'] < 1e-2, f"RMSE too large: {result['rmse']}"

    # ── 5. Force re-localize with a different Mach ────────────────────────────
    print("\n[4] Re-localizing with M=3.0 …")
    r = _post(client, '/api/localize/', {'shot_id': SHOT_ID, 'mach': 3.0})
    assert r.status_code == 200
    print(f"   status={r.json()['status']}  rmse={r.json()['rmse']:.4e}")

    # ── 6. List shots ─────────────────────────────────────────────────────────
    r = _get(client, '/api/shots/')
    assert r.status_code == 200
    shots = r.json()
    print(f"\n[5] Shots in DB: {len(shots)}")

    print("\n  All checks passed.")


if __name__ == '__main__':
    try:
        run_tests()
    finally:
        runner.teardown_databases(old_config)
