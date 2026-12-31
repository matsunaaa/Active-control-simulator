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


def test_temperature_independent_barometer_formula(tmp_path):
    """Verify BMP581 sim and sysid use h = 44330 * (1 - (P / P0) ** 0.190295)."""
    from src.config import ISA_SEA_LEVEL_PRESSURE_PA, alt_isa_to_pressure, pressure_to_alt_isa
    import numpy as np

    for h_true in (0.0, 85.0, 243.84, 500.0):
        p = alt_isa_to_pressure(h_true, ISA_SEA_LEVEL_PRESSURE_PA)
        h_rec = pressure_to_alt_isa(p, ISA_SEA_LEVEL_PRESSURE_PA)
        assert abs(h_rec - h_true) < 1e-9

    # Sim pressure noise -> exact ISA conversion independent of temp_base_c
    sn_cold = SensorNoiseConfig(baro_pressure_std_pa=2.0, baro_alt_std_m=0.0, temp_base_c=-10.0)
    sn_hot = SensorNoiseConfig(baro_pressure_std_pa=2.0, baro_alt_std_m=0.0, temp_base_c=40.0)
    r_cold = run_simulation(SimConfig(dim=1, enable_controller=False, sensors=sn_cold, seed=5))
    r_hot = run_simulation(SimConfig(dim=1, enable_controller=False, sensors=sn_hot, seed=5))
    assert np.allclose(r_cold.pressure_pa, r_hot.pressure_pa, atol=1e-12)
    assert np.allclose(r_cold.baro_alt_m, r_hot.baro_alt_m, atol=1e-12)
    # Every row must obey the exact ISA formula
    expected_h = 44330.0 * (1.0 - (r_cold.pressure_pa / ISA_SEA_LEVEL_PRESSURE_PA) ** 0.190295)
    assert np.allclose(r_cold.baro_alt_m, expected_h, atol=1e-6)

    # sysid pad baro altitude mean/std must ignore temp_c completely
    csv_cold = tmp_path / "cold.csv"
    csv_hot = tmp_path / "hot.csv"
    r_p_cold = run_simulation(SimConfig(dim=1, pad_wait_s=2.0, stop_after_apogee_s=2.0, enable_controller=False, sensors=sn_cold, seed=9))
    r_p_hot = run_simulation(SimConfig(dim=1, pad_wait_s=2.0, stop_after_apogee_s=2.0, enable_controller=False, sensors=sn_hot, seed=9))
    export_flight_csv(r_p_cold, csv_cold)
    export_flight_csv(r_p_hot, csv_hot)
    sid_cold, _ = identify_flight(csv_cold)
    sid_hot, _ = identify_flight(csv_hot)
    assert abs(sid_cold.pad_stats.baro_alt_mean_m - sid_hot.pad_stats.baro_alt_mean_m) < 1e-6
    assert abs(sid_cold.pad_stats.baro_alt_std_m - sid_hot.pad_stats.baro_alt_std_m) < 1e-6
