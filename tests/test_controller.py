"""Unit tests for AirbrakeController SIL isolation, predictor, and safety rules."""

import ast
import math
from pathlib import Path

from src.controller import (
    AirbrakeController,
    ControllerConfig,
    FlightState,
    G0,
    TiltTracker,
    predict_apogee,
    predict_apogee_analytical,
    predict_apogee_rk4,
)


SRC_DIR = Path(__file__).resolve().parent.parent / "src"
FORBIDDEN_SIL_IMPORTS = {
    "matplotlib", "numpy", "scipy", "pandas", "sim", "sysid", "extract_ork", "pytest",
}


def _imported_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def test_strict_sil_import_separation():
    """Flight modules must have zero simulator/plotting/NumPy imports."""
    for fname in ("algorithm.py", "config.py", "controller.py", "estimator.py"):
        mods = _imported_modules(SRC_DIR / fname)
        assert mods.isdisjoint(FORBIDDEN_SIL_IMPORTS), f"{fname} imports forbidden modules: {mods & FORBIDDEN_SIL_IMPORTS}"


def test_algorithm_exports_single_public_function():
    from src import algorithm
    from src.algorithm import compute_airbrake_cmd

    assert algorithm.__all__ == ["compute_airbrake_cmd"]
    algorithm._reset(ControllerConfig())
    cmd = compute_airbrake_cmd(0.01, G0, (0.0, 0.0, 0.0), 0.0, algorithm._active_config)
    assert isinstance(cmd, float)
    assert 0.0 <= cmd <= 1.0


def test_airbrake_config_derived_parameters():
    from src.config import AirbrakeConfig, RHO_SEA_LEVEL_KG_M3

    ab = AirbrakeConfig(brake_cd=1.3, brake_area_m2=0.003, deploy_speed_deg_per_s=450.0, full_stroke_deg=90.0)
    assert math.isclose(ab.max_rate_per_s, 5.0, rel_tol=1e-9)
    assert math.isclose(ab.delta_k_max_0, 0.5 * RHO_SEA_LEVEL_KG_M3 * 1.3 * 0.003, rel_tol=1e-9)

    ab_ov = AirbrakeConfig(deploy_speed_per_s=7.5)
    assert math.isclose(ab_ov.max_rate_per_s, 7.5, rel_tol=1e-9)


def test_stdlib_yaml_loader_matches_pyyaml():
    """Pure-Python YAML loader in config.py must match standard yaml.safe_load."""
    import yaml
    from src.config import DEFAULT_CONFIG_PATH, load_yaml_config

    parsed_stdlib = load_yaml_config(DEFAULT_CONFIG_PATH)
    parsed_pyyaml = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert parsed_stdlib == parsed_pyyaml


def test_apogee_predictor_matches_rk4():
    """Analytical midpoint-density predictor should closely match RK4 integration."""
    for alt, vel, k0 in [
        (86.0, 65.0, 0.000887),
        (86.0, 65.0, 0.002829),
        (150.0, 40.0, 0.001500),
        (210.0, 15.0, 0.002000),
    ]:
        h_an = predict_apogee(alt, vel, 0.617, k0)
        h_rk = predict_apogee_rk4(alt, vel, 0.617, k0, dt=0.01)
        assert abs(h_an - h_rk) < 0.25, f"alt={alt} vel={vel} k0={k0}: an={h_an:.3f} rk={h_rk:.3f}"


def test_apogee_predictor_zero_drag_limit():
    h_an = predict_apogee_analytical(50.0, 30.0, 0.617, 0.0)
    expected = 50.0 + 30.0 ** 2 / (2.0 * G0)
    assert math.isclose(h_an, expected, rel_tol=1e-9)
    assert predict_apogee_analytical(50.0, -5.0, 0.617, 0.001) == 50.0


def test_apogee_predictor_monotone_in_drag():
    h_closed = predict_apogee(90.0, 60.0, 0.617, 0.000887)
    h_mid = predict_apogee(90.0, 60.0, 0.617, 0.001800)
    h_open = predict_apogee(90.0, 60.0, 0.617, 0.002829)
    assert h_closed > h_mid > h_open


def test_tilt_tracker_rodrigues_accuracy():
    tt = TiltTracker()
    # Pitch 30 deg at 0.5 rad/s over 1.0472 s
    dt = 0.01
    target_rad = math.radians(30.0)
    steps = int(round(target_rad / (0.5 * dt)))
    for _ in range(steps):
        tt.update(dt, (0.0, 0.5, 0.0))
    assert abs(tt.tilt_deg - 30.0) < 0.2

    # Pure roll around body Z should not change zenith tilt
    tilt_before = tt.tilt_deg
    for _ in range(100):
        tt.update(dt, (0.0, 0.0, 3.0))
    assert abs(tt.tilt_deg - tilt_before) < 0.05


def _drive_to_coast(ctrl: AirbrakeController, alt_m: float = 95.0, vel_mps: float = 60.0) -> None:
    """Helper to transition controller cleanly through BOOST into COAST."""
    dt = 0.01
    # Pad baseline
    for _ in range(20):
        u = ctrl.update(dt, G0, (0.0, 0.0, 0.0), 0.0)
        assert u == 0.0
    # Boost for 1.6 s (specific force = +45 m/s^2)
    h, v = 0.0, 0.0
    for _ in range(160):
        u = ctrl.update(dt, 45.0, (0.0, 0.0, 0.0), h)
        assert u == 0.0
        a_net = 45.0 - G0
        h += v * dt + 0.5 * a_net * dt * dt
        v += a_net * dt
    assert ctrl.state == FlightState.BOOST
    # Burnout confirmation (0.12 s at drag-only negative accel)
    for _ in range(12):
        u = ctrl.update(dt, -4.0, (0.0, 0.0, 0.0), h)
        assert u == 0.0
    assert ctrl.state == FlightState.COAST
    # Seed state to desired coast altitude/velocity for deterministic safety tests
    ctrl.kf.reset(alt_m, vel_mps, 0.0)
    ctrl.peak_alt_m = alt_m
    ctrl.est_alt_m = alt_m
    ctrl.est_vel_mps = vel_mps


def test_boost_and_burnout_delay_locks():
    cfg = ControllerConfig(deploy_delay_s=0.15, target_apogee_m=200.0)
    ctrl = AirbrakeController(cfg)
    _drive_to_coast(ctrl, alt_m=100.0, vel_mps=65.0)
    # Immediately after burnout (inside 0.15 s settle delay) -> MUST be 0.0
    for _ in range(10):
        u = ctrl.update(0.01, -5.0, (0.0, 0.0, 0.0), 100.0)
        assert u == 0.0
        assert ctrl.status_reason == "burnout_settle_delay"
    # After settle delay passes -> should deploy > 0 since 100m, 65m/s overshoots 200m
    for _ in range(10):
        u = ctrl.update(0.01, -5.0, (0.0, 0.0, 0.0), 104.0)
    assert u > 0.0


def test_min_altitude_and_near_apogee_retract():
    cfg = ControllerConfig(min_deploy_alt_m=30.0, min_active_vel_mps=6.0, deploy_delay_s=0.0, target_apogee_m=200.0)
    ctrl = AirbrakeController(cfg)
    _drive_to_coast(ctrl, alt_m=20.0, vel_mps=65.0)
    u = ctrl.update(0.01, -5.0, (0.0, 0.0, 0.0), 20.0)
    assert u == 0.0
    assert ctrl.status_reason == "below_min_altitude"

    # Near apogee (low velocity) -> MUST retract to 0.0
    ctrl.kf.reset(199.0, 4.0, 0.0)
    u = ctrl.update(0.01, -1.0, (0.0, 0.0, 0.0), 199.0)
    assert u == 0.0
    assert ctrl.status_reason == "near_apogee_retract"


def test_tilt_cutoff_and_latch():
    cfg = ControllerConfig(max_tilt_deg=30.0, tilt_cutoff_latch=True, deploy_delay_s=0.0, target_apogee_m=200.0)
    ctrl = AirbrakeController(cfg)
    _drive_to_coast(ctrl, alt_m=100.0, vel_mps=65.0)
    # Tilt rocket to ~40 deg via gyro
    for _ in range(40):
        ctrl.update(0.01, -5.0, (0.0, math.radians(100.0), 0.0), 100.0)
    assert ctrl.tilt_deg > 30.0
    assert ctrl.status_reason in ("tilt_exceeded", "tilt_cutoff_latched")
    assert ctrl.raw_command == 0.0

    # Even if tilted back upright, latch keeps brakes retracted
    for _ in range(45):
        ctrl.update(0.01, -5.0, (0.0, -math.radians(100.0), 0.0), 105.0)
    assert ctrl.last_command == 0.0
    assert ctrl.status_reason == "tilt_cutoff_latched"


def test_output_bounds_and_slew_rate_limit():
    cfg = ControllerConfig(deploy_delay_s=0.0, max_slew_rate_per_s=5.0, target_apogee_m=180.0)
    ctrl = AirbrakeController(cfg)
    _drive_to_coast(ctrl, alt_m=100.0, vel_mps=65.0)
    prev = 0.0
    for i in range(40):
        u = ctrl.update(0.01, -5.0, (0.0, 0.0, 0.0), 100.0 + i * 0.5)
        assert 0.0 <= u <= 1.0
        assert (u - prev) <= 5.0 * 0.01 + 1e-9
        prev = u
    assert prev > 0.5


def test_nan_fault_retracts_safely():
    cfg = ControllerConfig(deploy_delay_s=0.0, max_consecutive_faults=5, target_apogee_m=180.0)
    ctrl = AirbrakeController(cfg)
    _drive_to_coast(ctrl, alt_m=100.0, vel_mps=65.0)
    for _ in range(10):
        ctrl.update(0.01, -5.0, (0.0, 0.0, 0.0), 100.0)
    assert ctrl.last_command > 0.0
    # Feed consecutive NaNs
    for _ in range(30):
        u = ctrl.update(0.01, float("nan"), (0.0, 0.0, 0.0), float("nan"))
    assert u == 0.0
    assert ctrl.status_reason == "sensor_fault"


def test_apogee_and_descent_stay_closed():
    cfg = ControllerConfig(deploy_delay_s=0.0, target_apogee_m=180.0)
    ctrl = AirbrakeController(cfg)
    _drive_to_coast(ctrl, alt_m=220.0, vel_mps=-3.0)
    for _ in range(20):
        u = ctrl.update(0.01, -0.5, (0.0, 0.0, 0.0), 219.0)
    assert ctrl.state == FlightState.DESCENT
    assert u == 0.0
    ctrl.reset()
    assert ctrl.state == FlightState.PAD_IDLE
