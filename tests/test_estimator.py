"""Unit tests for the pure-Python Linear Kalman Filters."""

import math
import numpy as np

from src.estimator import EstimatorConfig, KalmanFilter2State, KalmanFilter3State


def test_kf3_tracks_ballistic_trajectory_with_noise():
    rng = np.random.default_rng(0)
    cfg = EstimatorConfig(baro_noise_std_m=0.25, accel_process_std_mps2=0.35)
    kf = KalmanFilter3State(cfg)

    dt = 0.01
    h, v = 0.0, 50.0
    kf.reset(h=0.0, v=48.0, b=0.0)
    a_true = -9.80665
    alt_errs = []
    vel_errs = []

    for i in range(400):
        a_meas = a_true + float(rng.normal(0.0, 0.15))
        z_meas = h + float(rng.normal(0.0, 0.25))
        eh, ev, _ = kf.step(dt, a_meas, z_meas)
        if i >= 50:
            alt_errs.append(eh - h)
            vel_errs.append(ev - v)
        h += v * dt + 0.5 * a_true * dt * dt
        v += a_true * dt

    assert np.sqrt(np.mean(np.square(alt_errs))) < 0.20
    assert np.sqrt(np.mean(np.square(vel_errs))) < 0.50


def test_kf3_estimates_constant_accel_bias():
    rng = np.random.default_rng(42)
    cfg = EstimatorConfig(
        baro_noise_std_m=0.20,
        accel_process_std_mps2=0.25,
        bias_rw_std_mps2_sqrt_s=0.05,
        init_bias_std_mps2=1.0,
    )
    kf = KalmanFilter3State(cfg)

    dt = 0.01
    true_bias = 1.2
    h, v = 50.0, 60.0
    kf.reset(h=h, v=v, b=0.0)
    for _ in range(500):
        a_true = -12.0
        a_meas = a_true + true_bias + float(rng.normal(0.0, 0.10))
        z_meas = h + float(rng.normal(0.0, 0.20))
        kf.step(dt, a_meas, z_meas)
        h += v * dt + 0.5 * a_true * dt * dt
        v += a_true * dt

    assert abs(kf.b - true_bias) < 0.35
    assert abs(kf.v - v) < 0.6


def test_kf3_rejects_nan_and_baro_spike():
    kf = KalmanFilter3State(EstimatorConfig(baro_noise_std_m=0.25, innovation_gate_sigma=6.0))
    kf.reset(h=100.0, v=20.0, b=0.0)
    assert not kf.update(float("nan"))
    assert not kf.update(float("inf"))
    # Huge sudden glitch should be rejected by innovation gate
    assert not kf.update(250.0)
    assert kf.rejected_updates == 3
    assert math.isfinite(kf.h) and abs(kf.h - 100.0) < 1e-6


def test_kf3_covariance_remains_symmetric_and_positive():
    kf = KalmanFilter3State()
    for _ in range(300):
        kf.step(0.01, -11.0, 50.0)
    p = kf.covariance
    for i in range(3):
        assert p[i][i] > 0.0
        for j in range(3):
            assert math.isclose(p[i][j], p[j][i], rel_tol=1e-12, abs_tol=1e-12)


def test_kf2_basic_convergence():
    rng = np.random.default_rng(1)
    kf = KalmanFilter2State()
    dt = 0.01
    h, v = 0.0, 40.0
    kf.reset(0.0, 38.0)
    for _ in range(300):
        a = -9.80665
        eh, ev = kf.step(dt, a + float(rng.normal(0.0, 0.15)), h + float(rng.normal(0.0, 0.2)))
        h += v * dt + 0.5 * a * dt * dt
        v += a * dt
    assert abs(eh - h) < 0.5
    assert abs(ev - v) < 0.8
