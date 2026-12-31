"""Integration tests for physics simulator fidelity, Monte Carlo, and Launch 1 sysid."""

from dataclasses import replace

from src.controller import ControllerConfig
from src.sim import (
    MonteCarloConfig,
    SensorNoiseConfig,
    SimConfig,
    VehicleParams,
    export_flight_csv,
    run_monte_carlo,
    run_simulation,
)
from src.sysid import identify_flight


def test_passive_1d_matches_openrocket_closed_baseline():
    """Verify 1D simulator matches Guided Rocket.ork F32-8 physics (zero noise)."""
    sn_clean = SensorNoiseConfig(baro_alt_std_m=0.0, accel_std_mps2=0.0, gyro_std_rps=0.0)
    s_cfg = SimConfig(dim=1, enable_controller=False, sensors=sn_clean, pad_wait_s=0.0)
    res = run_simulation(s_cfg)
    # OpenRocket max velocity = 68.86 m/s; closed-brakes apogee ≈ 253.9 m (833 ft)
    assert abs(res.max_vel_mps - 68.86) < 0.6
    assert 252.0 <= res.apogee_m <= 256.0


def test_nominal_closed_loop_hits_target():
    target_m = 243.84  # 800.0 ft
    c_cfg = ControllerConfig(target_apogee_m=target_m)
    s_cfg = SimConfig(dim=2, enable_controller=True, seed=42)
    res = run_simulation(s_cfg, c_cfg)
    assert abs(res.error_m) < 0.75  # Within ~2.5 ft on nominal 2D flight
    assert 0.05 < res.max_u_actual <= 1.0
    assert not res.tilt_cutoff_triggered


def test_monte_carlo_active_beats_passive():
    c_cfg = ControllerConfig(target_apogee_m=243.84)
    s_cfg = SimConfig(dim=2)
    mc = MonteCarloConfig(n_trials=40, seed=99)
    stats_act = run_monte_carlo(mc, s_cfg, c_cfg, enable_controller=True)
    stats_pas = run_monte_carlo(mc, s_cfg, c_cfg, enable_controller=False)
    assert stats_act["mae_m"] < 0.50 * stats_pas["mae_m"]
    assert stats_act["pct_within_10ft"] >= 60.0


def test_sysid_recovers_drag_and_noise_from_synthetic_csv(tmp_path):
    true_k = 0.00112
    true_baro_std = 0.22
    true_accel_std = 0.18
    vp = VehicleParams(k_closed_0=true_k, wind_mps=0.5, launch_rod_angle_deg=1.5)
    sn = SensorNoiseConfig(baro_alt_std_m=true_baro_std, accel_std_mps2=true_accel_std, accel_bias_mps2=0.12)
    s_cfg = SimConfig(dim=2, pad_wait_s=2.0, stop_after_apogee_s=2.0, enable_controller=False, vehicle=vp, sensors=sn, seed=11)
    res = run_simulation(s_cfg)
    csv_path = tmp_path / "launch1.csv"
    export_flight_csv(res, csv_path)

    sysid_res, _ = identify_flight(csv_path, burnout_mass_kg=vp.dry_mass_burnout_kg)
    assert abs(sysid_res.k_0_kg_m - true_k) / true_k < 0.06
    assert abs(sysid_res.k_0_accel_check_kg_m - true_k) / true_k < 0.12
    assert 0.15 < sysid_res.pad_stats.baro_alt_std_m < 0.30
    assert 0.12 < sysid_res.pad_stats.accel_z_std_mps2 < 0.25
    assert sysid_res.traj_rmse_alt_m < 0.40
