# Active-Control-Simulator

Python 1D/2D rocket flight simulator, Launch 1 system identification pipeline, and pluggable active airbrakes flight controller for the TARC model rocket (`Guided Rocket.ork`, AeroTech F32-8).

The exact same `compute_airbrake_cmd` entry point in `src/algorithm.py` (backed by `src/controller.py`, `src/estimator.py`, and `src/config.py` — **zero NumPy/SciPy/Matplotlib dependencies**) runs both in simulation and directly on the onboard **Raspberry Pi Zero**.

## Baseline Vehicle & Hardware (`Guided Rocket.ork`)

Extracted directly from `Guided Rocket.ork` via `python -m src.extract_ork` (`data/vehicle_baseline.json`):

| Parameter | Value |
| --- | --- |
| Loaded mass (with F32-8) | `0.6430 kg` |
| Burnout mass (rocket + spent casing) | `0.6170 kg` (`0.5790 kg` dry + `0.0380 kg` casing) |
| Length / Max diameter | `0.705 m` / `0.100 m` (`A_ref = 0.00800 m²`) |
| Motor | AeroTech F32T (F32-8), burnout `t = 2.064 s` |
| Closed-rocket drag (from `.ork`) | `k_closed_0 = 0.000887 kg/m` (`Cd_med = 0.1810` on `A_ref = 0.00800 m²`) |
| Airbrake parameters (in `src/config.py`) | `brake_cd = 1.20`, `brake_area_m2 = 0.002642 m²` (`58 mm` eq.), `deploy_speed = 600 deg/s` (`10.0 /s`), `exponent = 1.0` |
| Nominal closed-airbrake apogee (sim) | `253.90 m` (`833.0 ft`) |
| Full-open airbrake apogee (`u = 1` @ burnout) | `205.65 m` (`674.7 ft`) — **`~158 ft` control authority** |
| Default target apogee | `243.84 m` (`800.0 ft`) |
| Barometer math | Temperature-independent ISA: `h = 44330 * (1 - (P / P0) ** 0.190295)` |

## Repository Structure

- `src/config.py` — **Centralized pure-Python config** with three editable blocks:
  - `AirbrakeConfig`: `brake_cd`, `brake_area_m2`, `deploy_curve_exponent`, `deploy_speed_deg_per_s`, `full_stroke_deg` (or direct `deploy_speed_per_s` override), `servo_latency_s`, `servo_deadband`.
  - `FlightConfig`: `target_apogee_ft`, `wind_speed_mps`, `wind_direction_deg`, `launch_rod_tilt_deg`, `mass_scale`, `thrust_scale`, `air_density_ratio`, `launch_alt_msl_m`, `sea_level_pressure_pa`.
  - `SensorNoiseConfig`: `baro_pressure_std_pa`, `baro_alt_std_m`, `baro_bias_m`, `accel_std_mps2`, `accel_bias_mps2`, `gyro_std_rps`, `gyro_bias_rps`.
  - Shared `pressure_to_alt_isa()` and `alt_isa_to_pressure()` temperature-independent helpers.
- `src/algorithm.py` — **Pluggable algorithm file** exporting a single public function:
  `compute_airbrake_cmd(dt, accel_z, gyro, baro_alt_m, config) -> float` (`[0.0, 1.0]`). Swap or edit this file without touching `sim.py`.
- `src/controller.py` — Standalone `AirbrakeController` class (state machine, Rodrigues gyro tilt tracker, analytical apogee predictor, bisection inverse-drag control law, safety locks).
- `src/estimator.py` — Pure-Python `KalmanFilter3State` (`[h, v, b_a]`) and `KalmanFilter2State` (`[h, v]`) fusing BMP581 altitude and BMI088 vertical acceleration.
- `src/sim.py` — Fixed-step (`dt = 0.01 s`, RK4 sub-stepped) 1D/2D simulator importing `compute_airbrake_cmd` from `src/algorithm.py`, using temperature-independent ISA barometer math, with CLI overrides for flight, airbrake, and sensor noise params.
- `src/sysid.py` — Parses passive Launch 1 CSV logs, computes altitude strictly from `pressure_pa` via `h = 44330 * (1 - (P / P0) ** 0.190295)`, measures pad noise std devs, slices coast, estimates `k_0`, and exports calibrated JSON.
- `src/extract_ork.py` — Pulls mass, motor thrust curve, diameter, and closed-rocket drag from `Guided Rocket.ork`.
- `tests/` — Pytest suite verifying SIL import isolation (`algorithm.py`, `config.py`, `controller.py`, `estimator.py`), plugin contract, ISA barometer math, Kalman filter, safety rules, simulator fidelity, and `sysid.py`.

## Quick Start

```bash
pip install -r requirements.txt
python -m pytest -v
python -m src.extract_ork
```

### Run Simulation (Editing `src/config.py` or Passing CLI Flags)

```bash
# Default values from src/config.py
python -m src.sim --mode nominal --plot

# Override flight, airbrake, and sensor noise parameters from the CLI
python -m src.sim --mode nominal \
  --target-ft 800 \
  --wind-mps 2.5 --wind-dir-deg 180 \
  --rod-tilt-deg 3.0 \
  --mass-scale 1.0 --thrust-scale 1.0 --rho-ratio 1.0 \
  --brake-cd 1.25 --brake-area-m2 0.00264 --brake-exp 1.0 \
  --deploy-speed-deg-s 600 \
  --baro-p-std-pa 2.0 --baro-alt-std-m 0.0 \
  --accel-std 0.15 --accel-bias 0.1 --gyro-std 0.005 \
  --plot

# 300-trial 2D Monte Carlo robustness test
python -m src.sim --mode mc --trials 300 --dim 2 --plot
```

### Calibrate from Launch 1 Passive Flight CSV

```bash
python -m src.sysid data/launch1.csv --mass-kg 0.617 --out data/calibrated_params.json --plot
```

## Deploying to Raspberry Pi Zero

Copy `src/algorithm.py`, `src/config.py`, `src/controller.py`, and `src/estimator.py` onto the Pi Zero (all four are pure Python stdlib with flat-import fallback):

```python
from algorithm import compute_airbrake_cmd
from config import AIRBRAKE_CONFIG, FLIGHT_CONFIG
from controller import ControllerConfig

ctrl_cfg = ControllerConfig(
    target_apogee_m=FLIGHT_CONFIG.target_apogee_m,
    k_closed_0=0.001046,                        # From sysid.py Launch 1 calibration
    delta_k_max_0=AIRBRAKE_CONFIG.delta_k_max_0,
    area_curve_exponent=AIRBRAKE_CONFIG.deploy_curve_exponent,
    max_slew_rate_per_s=AIRBRAKE_CONFIG.max_rate_per_s,
)

# Inside your 50-100 Hz flight loop (using temperature-independent baro altitude):
u = compute_airbrake_cmd(dt, accel_z_mps2, (gx_rps, gy_rps, gz_rps), baro_alt_m, ctrl_cfg)
# Map u in [0.0, 1.0] to KST X10 Mini V8.0 PWM on GPIO 18 via gpiozero
```
