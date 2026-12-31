# Active-Control-Simulator

Python 1D/2D rocket flight simulator, Launch 1 system identification pipeline, and standalone active airbrakes flight controller for the TARC model rocket (`Guided Rocket.ork`, AeroTech F32-8).

## Baseline Vehicle & Hardware (`Guided Rocket.ork`)

Extracted directly from `Guided Rocket.ork` via `python -m src.extract_ork` (`data/vehicle_baseline.json`):

| Parameter | Value |
| --- | --- |
| Loaded mass (with F32-8) | `0.6430 kg` |
| Burnout mass (rocket + spent casing) | `0.6170 kg` (`0.5790 kg` dry + `0.0380 kg` casing) |
| Length / Max diameter | `0.705 m` / `0.100 m` (`A_ref = 0.00800 m²`) |
| Motor | AeroTech F32T (F32-8), burnout `t = 2.064 s` |
| Nominal closed-airbrake apogee (1D/2D sim) | `253.90 m` (`833.0 ft`) |
| Full-open airbrake apogee (`u = 1` @ burnout) | `205.65 m` (`674.7 ft`) — **`~158 ft` control authority** |
| OpenRocket reference (`proxy chute @ 4.1 s`) | `248.46 m` (`815.2 ft`), `max v = 68.86 m/s`, `max a = 81.16 m/s²` |
| Drag params (sea-level $k_0 = \frac{1}{2}\rho_0 C_d A$) | `k_closed_0 = 0.000887 kg/m`, `delta_k_max_0 = 0.001942 kg/m` |
| Default target apogee | `243.84 m` (`800.0 ft`, inside `[675, 833] ft` baseline envelope) |
| Flight computer / sensors | Raspberry Pi Zero, BMP581 barometer, BMI088 IMU (50–100 Hz) |
| Actuator | KST X10 Mini V8.0 (`~0.10 s / 60°` slew, `10.0 /s` normalized rate) |

> **Note on `Guided Rocket.ork`:** The `.ork` file represents airbrakes using a `58 mm` red proxy `<parachute>` (`Cd = 1.2`, deploying at `t = 4.1 s`) and two `overridecd=0` housing transitions (`0.100 m` OD). Our physics simulator models closed + deployed airbrakes in parallel: $k(u) = k_{\text{closed},0} + \Delta k_{\max,0} \cdot u^{\gamma}$.

## Repository Structure

- `src/controller.py` — Standalone `AirbrakeController` (**strict SIL separation**: pure Python stdlib + `estimator`). Implements flight state machine (`PAD_IDLE` → `BOOST` → `COAST` → `APOGEE` → `DESCENT` → `LANDED`), Rodrigues gyro `TiltTracker`, analytical $v^2$-weighted density apogee predictor, bisection inverse-drag control law, optional online drag adaptation, and safety locks.
- `src/estimator.py` — Pure-Python `KalmanFilter3State` (`[h, v, b_a]`) and `KalmanFilter2State` (`[h, v]`) fusing BMP581 altitude and BMI088 vertical acceleration with innovation gating.
- `src/sim.py` — Fixed-step (`dt = 0.01 s`, RK4 sub-stepped) 1D/2D pitch-plane simulator, BMP581/BMI088 noise/bias/saturation models, KST X10 servo latency + rate-limit model, Launch 1 CSV generator, and Monte Carlo runner.
- `src/sysid.py` — Parses Launch 1 passive CSV logs, measures pad sensor noise std devs and bias, slices the coast phase, estimates $k_0 = \frac{1}{2}\rho_0 C_d A$ via RK4 trajectory least-squares (plus independent accelerometer drag cross-check), and exports JSON calibration parameters.
- `src/extract_ork.py` — Extracts `data/f32t_thrust_curve.csv`, `data/openrocket_ref_flight.csv`, and `data/vehicle_baseline.json` from `Guided Rocket.ork`.
- `data/` — Extracted OpenRocket baselines, synthetic Launch 1 CSV (`data/synthetic_launch1.csv`), and calibrated JSON output (`data/calibrated_params.json`).
- `plots/` — Generated diagnostic plots (`nominal_flight.png`, `monte_carlo.png`, `sysid_fit.png`).
- `tests/` — Pytest suite verifying SIL import isolation, Kalman filter convergence/bias/gating, predictor accuracy, all controller safety rules, simulator fidelity, Monte Carlo performance, and `sysid.py` recovery.

## Quick Start

Install desktop simulation/analysis dependencies:

```bash
pip install -r requirements.txt
```

Run tests:

```bash
python -m pytest -v
```

Extract baseline data from `Guided Rocket.ork`:

```bash
python -m src.extract_ork
```

Run nominal 2D closed-loop flight & save plot:

```bash
python -m src.sim --mode nominal --target-ft 800 --plot
```

Run 300-trial 2D Monte Carlo robustness test (with optional online drag adaptation `--adapt`):

```bash
python -m src.sim --mode mc --trials 300 --dim 2 --plot
python -m src.sim --mode mc --trials 300 --dim 2 --adapt
```

Calibrate from a passive Launch 1 flight CSV (`timestamp_ms, pressure_pa, temp_c, baro_alt_m, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z`):

```bash
python -m src.sysid data/launch1.csv --mass-kg 0.617 --out data/calibrated_params.json --plot
```

## Verified Results

- **Unit & Integration Tests:** `20 passed` (`python -m pytest -v`), including strict AST import isolation check on `controller.py` and `estimator.py`.
- **OpenRocket Physics Validation (1D, matching proxy @ 4.1 s):** `248.10 m` vs OpenRocket `248.46 m` (`0.14%` diff); `max v = 68.82 m/s` vs `68.86 m/s`.
- **Nominal Closed-Loop 2D Flight (target `800.0 ft`):** Passive `833.01 ft` → Active **`799.57 ft`** (`-0.43 ft` error, `max u = 0.17`).
- **300-Trial 2D Monte Carlo (target `800.0 ft`, `adapt=False`)** (±3% thrust, ±10 g mass, ±10% closed/brake drag, ±3% air density, 0–6° rod tilt, 2 m/s wind std, randomized sensor noise/bias & servo latency/rate):
  - Passive (no brakes): mean err `+20.65 ft`, std `54.33 ft`, MAE `45.32 ft` (`94/300` flights naturally undershot `800 ft` even with brakes closed).
  - Active (`adapt=False`): mean err `-12.43 ft`, MAE **`13.09 ft`**, P90 `|err| = 47.46 ft`, **`66.7%` within ±5 ft**, **`71.7%` within ±10 ft** (nearly every flight with sufficient energy to clear `800 ft` lands within ±5 ft; removing ballast to push nominal passive apogee up to ~`880–900 ft` will dramatically reduce undershoots).
  - Note: Most tilt-cutoff events (`229/300`) occur harmlessly right at apogee tip-over (`vz ≈ 1 m/s`) when the rocket naturally pitches past `35°`.
- **Synthetic Launch 1 SysID Recovery:** Recovered `k_0 = 0.001046 ± 0.000005 kg/m` (true `0.001050 kg/m`, `0.38%` error), accel cross-check `0.001040 kg/m`, trajectory RMSE `0.213 m` (true baro std `0.220 m`), pad noise `baro_alt_std = 0.214 m`, `accel_z_std = 0.173 m/s²`, `gyro_std = 0.0049 rad/s`.

## Deploying to Raspberry Pi Zero

Copy only `src/controller.py` and `src/estimator.py` onto the Pi Zero (both support flat imports without package structure and depend only on the Python standard library):

```python
from controller import AirbrakeController, ControllerConfig

ctrl = AirbrakeController(ControllerConfig(
    target_apogee_m=243.84,       # Set competition target (800.0 ft)
    k_closed_0=0.001046,          # Paste calibrated k_0 from sysid.py
    delta_k_max_0=0.001942,       # Update after brake flight/wind-tunnel cal
))

# Inside your 50-100 Hz flight loop:
u = ctrl.update(dt, accel_z_mps2, (gx_rps, gy_rps, gz_rps), baro_alt_m)
# Map u in [0.0, 1.0] to KST X10 Mini V8.0 PWM on GPIO 18 via gpiozero
```

### Field-Tuning Tip

If you observe brief servo chatter near apogee (`vz < 12 m/s`, where aerodynamic drag is tiny), raise `ControllerConfig.min_active_vel_mps` from `5.0` to `10.0–12.0 m/s` to retract smoothly with zero loss in apogee accuracy.
