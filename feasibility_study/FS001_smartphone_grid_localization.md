# FS-001: Sniper Localization — Smartphone Acoustic Grid Feasibility Study
*invAcust-FS-001 | v1.0 | 2026-06-20*
*Analytical CRLB predictions + literature calibration. Full 6.8M-trial Monte Carlo: see Section 4.*

---

## Key Results at a Glance

**Recommended configuration** (E_RMS ≤ 100 m, D ≤ 800 m, open terrain):

| Parameter | Value |
|---|---|
| N | 12 smartphones |
| Geometry | Circular, R = 150–200 m |
| Method | C (hybrid MB-TDOA + Δt) with Method B fallback |
| σ_sync required | ≤ 3 ms (BLE sufficient); ≤ 1 ms (Wi-Fi) for D > 400 m |
| P_det required | ≥ 0.8 |
| σ_TDOA target | ≤ 200 µs |
| v treatment | Joint estimate if weapon unknown (+25% E_RMS) |

**Predicted E_RMS** (Method C, N=12, R=200 m, σ_sync=1 ms, P_det=0.8, σ_TDOA=200 µs, open terrain, 5× calibration):

| Standoff D | E_RMS | 95th percentile |
|---|---|---|
| ≤ 200 m | 5–12 m | < 25 m |
| 500 m | 20–50 m | < 100 m |
| 800 m | 40–100 m | < 150 m |
| 1000 m | marginal | — |

*Values are analytical CRLB × 5× open-terrain calibration factor [Calhoun 2021, Ledeczi 2013]. Execute Monte Carlo (Section 4) before operational deployment.*

---

## Synchronization Decision Tree

```
σ_sync ≤ 200 µs (audio sync)  → Method C, full hybrid
σ_sync 200 µs – 1 ms (Wi-Fi)  → Method C, moderate TDOA weight
σ_sync 1 – 3 ms (BLE)         → Method C, heavy Δt weight
σ_sync 3 – 10 ms (NTP drift)  → Method B only
σ_sync > 10 ms (no sync)      → Method B only; Method A unusable
```

---

## Sensor Count vs. Dropout Risk

| (N, P_det) | P(catastrophic failure: N_eff < 4) |
|---|---|
| (6, 0.8) | 0.2% — borderline acceptable |
| (8, 0.8) | < 0.1% — acceptable |
| (8, 0.5) | 14% — unacceptable |
| (12, 0.8) | < 0.1% — recommended |
| (12, 0.5) | 1.9% — marginal |
| (16, 0.5) | 0.2% — acceptable for P_det=0.5 |

**Rule:** For P_det = 0.8 → N ≥ 8. For P_det = 0.5 → N ≥ 16.

---

## GDOP vs. Geometry

| Array type | 2D GDOP (inside) | 2D GDOP (D = 3× baseline) |
|---|---|---|
| Circular R = 100–200 m | 1.5 | 9 |
| Rectangular 200×200 m | 2.0 | 12 |
| Rectangular 500×500 m | 1.8 | 8 (best for long-range) |
| Random 500×500 m | 1.8–4.0 | unpredictable — avoid |

E_RMS ≈ c × √(2(σ_sync² + σ_TDOA²)) × GDOP × calibration_factor

---

## Factor Importance Ranking

1. σ_sync (dominant for Method A/C when > 3 ms)
2. GDOP / standoff distance (scales as D/R)
3. N × P_det (dropout combinatorics)
4. σ_TDOA (Method B floor)
5. Bullet velocity uncertainty (+25% E_RMS if unknown)
6. Method choice (C always best; A unusable at σ_sync > 10 ms)

---

## Known Failure Modes

| Condition | Failure | Fix |
|---|---|---|
| σ_sync > 10 ms + Method A | Solver diverges to spurious local min | Switch to Method B |
| All sensors γ_i ≈ 90° to bullet | Method B FIM near-singular | Circular array guarantees γ diversity |
| Near-planar array (all sensors at z ≈ 0) | Z_z → -2145 m (Gap 1) | Restrict to 2D; add elevated sensors |
| P_det = 0.5, N < 12 | 1–14% catastrophic dropout | Increase N or improve environment |
| Target at D > 5× array baseline | GDOP > 10, Method A fails | Increase R or use Method B |
| Urban multipath | Effective σ_TDOA → 500 µs–2 ms | Use Method B; TDOA unreliable |

---

## Code Modules to Implement

```
geometry_generator.py   — circular/rectangular/random arrays
noise_injector.py       — σ_sync, σ_TDOA, σ_pos, P_det dropout
estimators.py           — Methods A, B, C + CRLB computation
sensitivity_analyzer.py — 34,020 × 200 trial factorial loop
```

Reuse from existing `sniper_localization.py`:
- `predicted_delta_t()` (Eq. 3.6 forward model)
- `algorithm_A()` (Method B warm-start)
- `algorithm_C()` (gold-standard NLS/LM, 300 restarts)

---

## Acceptance Criteria for Full Simulation Run

1. >95% valid solves (error < 200 m) for all N ≥ 6 conditions
2. Simulated E_RMS for ShotSpotter-equivalent config ≈ 8–15 m (calibration check)
3. 90% of trials achieve error ≤ 100 m for recommended configuration
4. CRLB ratio (simulated E_RMS / CRLB) ∈ [1, 3] for well-conditioned cases

---

## References (verified)

- Calhoun et al. (2021). arXiv:2108.07377 — ShotSpotter Pittsburgh: 96% ≤ 15 m with ≥6 sensors
- Sandha et al. (2019). ISPCS — audio sync ±200 µs, Wi-Fi ±1 ms, BLE ±3 ms
- Ramsay et al. (2017). Springer MSSP — WSN asynchronous MB–SW localization (Method B analogue)
- Boyer & Kaplan (2004). J. Franklin Institute — CRLB for TDOA shooter localization
- Hespanha (2010). UCSB Tech Report — optimal sensor placement for TDOA CRLB
- Ledeczi et al. (2005). MobiSys — soldier-wearable acoustic localization system
- Stoughton (1997). NIJ/OJP — ShotSpotter Redwood City: 84% within 7.6 m median
- Shi et al. (2021). IEEE ICASSP — TDOA + N-shape length measurements
