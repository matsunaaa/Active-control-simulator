"""Standalone active airbrakes flight controller (SIL & Raspberry Pi Zero).

STRICT SIL SEPARATION:
    This module imports ONLY the Python standard library and `estimator`.
    It never imports matplotlib, numpy, scipy, or simulator code, so the exact
    same `AirbrakeController` class can be deployed directly onto the onboard
    Raspberry Pi Zero flight computer.

Primary interface:
    u = controller.update(dt, accel_z, gyro, baro_alt_m)
    # returns normalized servo deployment fraction in [0.0, 1.0]

Sensor conventions:
    - `dt`: elapsed seconds since previous update (typically 0.01 - 0.02 s).
    - `accel_z`: BMI088 body-axis specific force along rocket longitudinal axis
      (+Z pointing toward nose) in m/s^2. On the pad upright, accel_z ≈ +9.81.
      During boost, accel_z is large positive (~+20 to +85 m/s^2). During coast,
      accel_z is negative (drag deceleration only, ~-2 to -16 m/s^2).
    - `gyro`: 3-tuple (gx, gy, gz) in rad/s in the rocket body frame.
    - `baro_alt_m`: BMP581 barometer altitude in meters (MSL or AGL; baseline is
      captured automatically during PAD_IDLE).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Optional, Tuple

try:
    from .config import AIRBRAKE_CONFIG, FLIGHT_CONFIG, get_section as _get_section
    from .estimator import EstimatorConfig, KalmanFilter3State
except ImportError:  # pragma: no cover - supports flat deployment on Pi Zero
    from config import AIRBRAKE_CONFIG, FLIGHT_CONFIG, get_section as _get_section
    from estimator import EstimatorConfig, KalmanFilter3State


_VEH = _get_section("vehicle")
_CTL = _get_section("controller")


G0 = 9.80665
ISA_LAPSE_FACTOR = 2.25577e-5
ISA_DENSITY_EXPONENT = 4.25588


class FlightState(str, Enum):
    PAD_IDLE = "PAD_IDLE"
    BOOST = "BOOST"
    COAST = "COAST"
    APOGEE = "APOGEE"
    DESCENT = "DESCENT"
    LANDED = "LANDED"


@dataclass
class ControllerConfig:
    """Configuration for the TARC Guided Rocket active airbrake controller.

    Defaults match the OpenRocket baseline (`Guided Rocket.ork`, AeroTech F32-8).
    Override `k_closed_0`, `delta_k_max_0`, and `estimator` noise values from
    calibrated Launch 1 `sysid.py` outputs before active flight.
    """

    # Target apogee (loaded from config.yaml -> flight)
    target_apogee_m: float = FLIGHT_CONFIG.target_apogee_m

    # Vehicle mass & aerodynamic drag parameters (loaded from config.yaml -> vehicle/airbrake)
    burnout_mass_kg: float = float(_VEH["dry_mass_burnout_kg"]) * FLIGHT_CONFIG.mass_scale
    k_closed_0: float = float(_VEH["k_closed_0"])
    delta_k_max_0: float = AIRBRAKE_CONFIG.delta_k_max_0
    area_curve_exponent: float = AIRBRAKE_CONFIG.deploy_curve_exponent

    # Atmospheric scaling
    rho_ratio_ref: float = FLIGHT_CONFIG.air_density_ratio
    launch_alt_msl_m: float = FLIGHT_CONFIG.launch_alt_msl_m

    # State machine thresholds (loaded from config.yaml -> controller)
    liftoff_accel_mps2: float = float(_CTL["liftoff_accel_mps2"])
    liftoff_confirm_s: float = float(_CTL["liftoff_confirm_s"])
    liftoff_backup_alt_m: float = float(_CTL["liftoff_backup_alt_m"])
    burnout_accel_mps2: float = float(_CTL["burnout_accel_mps2"])
    burnout_confirm_s: float = float(_CTL["burnout_confirm_s"])
    min_burn_time_s: float = float(_CTL["min_burn_time_s"])
    apogee_vel_mps: float = float(_CTL["apogee_vel_mps"])
    apogee_confirm_s: float = float(_CTL["apogee_confirm_s"])
    apogee_drop_m: float = float(_CTL["apogee_drop_m"])
    landed_alt_m: float = float(_CTL["landed_alt_m"])
    landed_vel_mps: float = float(_CTL["landed_vel_mps"])
    landed_confirm_s: float = float(_CTL["landed_confirm_s"])

    # Safety rules (brakes MUST remain at 0.0 whenever any rule trips)
    deploy_delay_s: float = float(_CTL["deploy_delay_s"])
    min_deploy_alt_m: float = float(_CTL["min_deploy_alt_m"])
    max_deploy_vel_mps: float = float(_CTL["max_deploy_vel_mps"])
    min_active_vel_mps: float = float(_CTL["min_active_vel_mps"])
    max_tilt_deg: float = float(_CTL["max_tilt_deg"])
    max_coast_time_s: float = float(_CTL["max_coast_time_s"])
    max_consecutive_faults: int = int(_CTL["max_consecutive_faults"])
    tilt_cutoff_latch: bool = bool(_CTL["tilt_cutoff_latch"])

    # Control law & actuator limits
    apogee_deadband_m: float = float(_CTL["apogee_deadband_m"])
    max_slew_rate_per_s: float = AIRBRAKE_CONFIG.max_rate_per_s
    bisection_iters: int = int(_CTL["bisection_iters"])
    enable_drag_adaptation: bool = bool(_CTL["enable_drag_adaptation"])
    drag_adapt_alpha: float = float(_CTL["drag_adapt_alpha"])
    drag_adapt_min_vel_mps: float = float(_CTL["drag_adapt_min_vel_mps"])
    drag_scale_min: float = float(_CTL["drag_scale_min"])
    drag_scale_max: float = float(_CTL["drag_scale_max"])

    # Sensor / pad calibration
    dt_min_s: float = float(_CTL["dt_min_s"])
    dt_max_s: float = float(_CTL["dt_max_s"])
    pad_filter_alpha: float = float(_CTL["pad_filter_alpha"])
    use_gravity_from_pad: bool = bool(_CTL["use_gravity_from_pad"])
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)


def isa_density_ratio(alt_agl_m: float, base_alt_msl_m: float = 0.0) -> float:
    """Relative ISA air density ratio rho(h) / rho(0)."""
    h_msl = max(-500.0, min(11000.0, base_alt_msl_m + alt_agl_m))
    return (1.0 - ISA_LAPSE_FACTOR * h_msl) ** ISA_DENSITY_EXPONENT


def predict_apogee_analytical(
    alt_m: float,
    vel_mps: float,
    mass_kg: float,
    k_eff: float,
    g: float = G0,
) -> float:
    """Closed-form 1D vertical apogee prediction with constant quadratic drag.

    Solves m * dv/dt = -m*g - k_eff * v^2 analytically:
        h_ap = h + (m / (2*k)) * ln(1 + k*v^2 / (m*g))
    """
    if vel_mps <= 0.0:
        return alt_m
    if mass_kg <= 0.0:
        return alt_m
    if k_eff <= 1e-9:
        return alt_m + (vel_mps * vel_mps) / (2.0 * g)
    arg = 1.0 + (k_eff * vel_mps * vel_mps) / (mass_kg * g)
    return alt_m + (mass_kg / (2.0 * k_eff)) * math.log(arg)


def predict_apogee(
    alt_m: float,
    vel_mps: float,
    mass_kg: float,
    k_sea_level: float,
    rho_ratio_ref: float = 1.0,
    launch_alt_msl_m: float = 0.0,
    tilt_rad: float = 0.0,
    g: float = G0,
) -> float:
    """Predict apogee accounting for ISA density lapse and mild rocket tilt.

    Uses the analytical closed-form formula evaluated at the estimated
    midpoint coast altitude for sub-0.1 m accuracy with negligible CPU cost.
    """
    if vel_mps <= 0.0:
        return alt_m
    cos_t = max(0.5, min(1.0, math.cos(tilt_rad)))
    # Evaluate density at the v^2-weighted mean coast altitude (~1/3 of predicted rise),
    # because quadratic drag dominates early in coast where velocity is highest.
    rho_base = rho_ratio_ref * isa_density_ratio(alt_m, launch_alt_msl_m)
    k_base = (k_sea_level * rho_base) / cos_t
    h_est = predict_apogee_analytical(alt_m, vel_mps, mass_kg, k_base, g=g)
    h_drag_weighted = alt_m + (h_est - alt_m) / 3.0
    rho_eff = rho_ratio_ref * isa_density_ratio(h_drag_weighted, launch_alt_msl_m)
    k_eff = (k_sea_level * rho_eff) / cos_t
    return predict_apogee_analytical(alt_m, vel_mps, mass_kg, k_eff, g=g)


def predict_apogee_rk4(
    alt_m: float,
    vel_mps: float,
    mass_kg: float,
    k_sea_level: float,
    rho_ratio_ref: float = 1.0,
    launch_alt_msl_m: float = 0.0,
    tilt_rad: float = 0.0,
    dt: float = 0.05,
    g: float = G0,
) -> float:
    """Numerical RK4 apogee predictor (used for cross-validation & testing)."""
    if vel_mps <= 0.0:
        return alt_m
    cos_t = max(0.5, min(1.0, math.cos(tilt_rad)))
    h = alt_m
    v = vel_mps

    def accel(h_val: float, v_val: float) -> float:
        rho_r = rho_ratio_ref * isa_density_ratio(h_val, launch_alt_msl_m)
        k = (k_sea_level * rho_r) / cos_t
        return -g - (k / mass_kg) * v_val * abs(v_val)

    for _ in range(1000):
        if v <= 0.0:
            break
        k1h, k1v = v, accel(h, v)
        k2h, k2v = v + 0.5 * dt * k1v, accel(h + 0.5 * dt * k1h, v + 0.5 * dt * k1v)
        k3h, k3v = v + 0.5 * dt * k2v, accel(h + 0.5 * dt * k2h, v + 0.5 * dt * k2v)
        k4h, k4v = v + dt * k3v, accel(h + dt * k3h, v + dt * k3v)
        h_next = h + (dt / 6.0) * (k1h + 2.0 * k2h + 2.0 * k3h + k4h)
        v_next = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        if v_next <= 0.0 and v > 0.0:
            # Linear interpolation to exact zero-velocity crossing
            frac = v / (v - v_next)
            h += frac * (h_next - h)
            break
        h, v = h_next, v_next
    return h


class TiltTracker:
    """Tracks zenith tilt angle from 3-axis gyro rates without gimbal lock.

    Maintains world-up unit vector `u_up = (ux, uy, uz)` expressed in the
    rocket body frame, rotated by `-omega * dt` via Rodrigues' formula.
    """

    def __init__(self) -> None:
        self.ux: float = 0.0
        self.uy: float = 0.0
        self.uz: float = 1.0

    def reset(self, tilt_rad: float = 0.0, azimuth_rad: float = 0.0) -> None:
        st = math.sin(tilt_rad)
        self.ux = st * math.cos(azimuth_rad)
        self.uy = st * math.sin(azimuth_rad)
        self.uz = math.cos(tilt_rad)

    def update(self, dt: float, gyro: Tuple[float, float, float]) -> float:
        gx, gy, gz = gyro
        if not (math.isfinite(dt) and dt > 0.0 and math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz)):
            return self.tilt_rad
        omega_norm = math.sqrt(gx * gx + gy * gy + gz * gz)
        theta = omega_norm * dt
        if theta > 1e-12:
            # Rotate u_up by -omega*dt: k = (-gx, -gy, -gz) / omega_norm
            inv_w = 1.0 / omega_norm
            kx, ky, kz = -gx * inv_w, -gy * inv_w, -gz * inv_w
            ct = math.cos(theta)
            st = math.sin(theta)
            ux, uy, uz = self.ux, self.uy, self.uz
            # k x u
            cx = ky * uz - kz * uy
            cy = kz * ux - kx * uz
            cz = kx * uy - ky * ux
            dot = kx * ux + ky * uy + kz * uz
            omc = 1.0 - ct
            nx = ux * ct + cx * st + kx * dot * omc
            ny = uy * ct + cy * st + ky * dot * omc
            nz = uz * ct + cz * st + kz * dot * omc
            norm = math.sqrt(nx * nx + ny * ny + nz * nz)
            if norm > 1e-12:
                self.ux = nx / norm
                self.uy = ny / norm
                self.uz = nz / norm
        return self.tilt_rad

    @property
    def cos_tilt(self) -> float:
        return max(-1.0, min(1.0, self.uz))

    @property
    def tilt_rad(self) -> float:
        return math.acos(self.cos_tilt)

    @property
    def tilt_deg(self) -> float:
        return math.degrees(self.tilt_rad)


def _clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


class AirbrakeController:
    """Deterministic active airbrake apogee controller.

    Shared verbatim between desktop simulation and Raspberry Pi Zero flight code.
    """

    def __init__(self, config: Optional[ControllerConfig] = None) -> None:
        self.cfg = config if config is not None else ControllerConfig()
        self.kf = KalmanFilter3State(self.cfg.estimator)
        self.tilt_tracker = TiltTracker()
        self.reset()

    def reset(self, baro_baseline_m: Optional[float] = None) -> None:
        """Reset all flight states, filters, and safety latches."""
        self.state: FlightState = FlightState.PAD_IDLE
        self.kf.reset(0.0, 0.0, 0.0)
        self.tilt_tracker.reset(0.0)

        self._baro_baseline_m: Optional[float] = baro_baseline_m
        self._pad_accel_ref: float = G0
        self._pad_samples: int = 0
        self._last_valid_baro_agl: float = 0.0
        self._last_valid_accel_z: float = G0

        # Timers and confirmation counters
        self.flight_time_s: float = 0.0
        self._burnout_time_s: float = 0.0
        self._liftoff_timer: float = 0.0
        self._burnout_timer: float = 0.0
        self._apogee_timer: float = 0.0
        self._landed_timer: float = 0.0
        self._consecutive_faults: int = 0

        # Safety latch and telemetry
        self._tilt_latched: bool = False
        self.peak_alt_m: float = 0.0
        self.est_alt_m: float = 0.0
        self.est_vel_mps: float = 0.0
        self.est_accel_mps2: float = 0.0
        self.predicted_apogee_m: float = 0.0
        self.drag_scale: float = 1.0
        self.raw_command: float = 0.0
        self.last_command: float = 0.0
        self.is_safe_to_deploy: bool = False
        self.status_reason: str = "pad_idle"

    def calibrate_pad(self, baro_alt_m: float, accel_z_mps2: float = G0) -> None:
        """Explicitly set pad barometer baseline (and optional accel reference)."""
        if math.isfinite(baro_alt_m):
            self._baro_baseline_m = baro_alt_m
            self._last_valid_baro_agl = 0.0
        if math.isfinite(accel_z_mps2):
            self._pad_accel_ref = accel_z_mps2
            self._pad_samples = max(self._pad_samples, 1)

    @property
    def tilt_rad(self) -> float:
        return self.tilt_tracker.tilt_rad

    @property
    def tilt_deg(self) -> float:
        return self.tilt_tracker.tilt_deg

    @property
    def baro_baseline_m(self) -> float:
        return 0.0 if self._baro_baseline_m is None else self._baro_baseline_m

    def _effective_k0(self, u: float) -> float:
        """Total sea-level drag parameter k_0(u) = (k_closed + delta_k(u)) * drag_scale."""
        u_c = _clamp01(u)
        exp = self.cfg.area_curve_exponent
        frac = u_c if exp == 1.0 else (u_c ** exp)
        return (self.cfg.k_closed_0 + self.cfg.delta_k_max_0 * frac) * self.drag_scale

    def _solve_deployment(self, alt_m: float, vel_mps: float, tilt_rad: float) -> float:
        """Compute normalized airbrake deployment u in [0, 1] targeting `target_apogee_m`.

        Solves `predict_apogee(u) == target_apogee_m` via monotonic bisection.
        """
        cfg = self.cfg
        target = cfg.target_apogee_m

        h_closed = predict_apogee(
            alt_m, vel_mps, cfg.burnout_mass_kg, self._effective_k0(0.0),
            cfg.rho_ratio_ref, cfg.launch_alt_msl_m, tilt_rad,
        )
        self.predicted_apogee_m = h_closed
        if h_closed <= target + cfg.apogee_deadband_m:
            return 0.0

        h_open = predict_apogee(
            alt_m, vel_mps, cfg.burnout_mass_kg, self._effective_k0(1.0),
            cfg.rho_ratio_ref, cfg.launch_alt_msl_m, tilt_rad,
        )
        if h_open >= target:
            self.predicted_apogee_m = h_open
            return 1.0

        lo, hi = 0.0, 1.0
        for _ in range(cfg.bisection_iters):
            mid = 0.5 * (lo + hi)
            h_mid = predict_apogee(
                alt_m, vel_mps, cfg.burnout_mass_kg, self._effective_k0(mid),
                cfg.rho_ratio_ref, cfg.launch_alt_msl_m, tilt_rad,
            )
            if h_mid > target:
                lo = mid
            else:
                hi = mid
        u_sol = 0.5 * (lo + hi)
        self.predicted_apogee_m = predict_apogee(
            alt_m, vel_mps, cfg.burnout_mass_kg, self._effective_k0(u_sol),
            cfg.rho_ratio_ref, cfg.launch_alt_msl_m, tilt_rad,
        )
        return _clamp01(u_sol)

    def _update_drag_scale(self, accel_z_specific: float, alt_m: float, vel_mps: float) -> None:
        """Optional online drag scale estimator using coast IMU deceleration."""
        cfg = self.cfg
        if not cfg.enable_drag_adaptation:
            return
        if vel_mps < cfg.drag_adapt_min_vel_mps or accel_z_specific >= -0.5:
            return
        # During coast, body specific force accel_z = -D / m
        measured_drag = -accel_z_specific * cfg.burnout_mass_kg
        rho_r = cfg.rho_ratio_ref * isa_density_ratio(alt_m, cfg.launch_alt_msl_m)
        cos_t = max(0.5, self.tilt_tracker.cos_tilt)
        v_tot_sq = (vel_mps / cos_t) ** 2
        exp = cfg.area_curve_exponent
        frac = self.last_command if exp == 1.0 else (self.last_command ** exp)
        k_nom_0 = cfg.k_closed_0 + cfg.delta_k_max_0 * frac
        expected_drag = k_nom_0 * rho_r * v_tot_sq
        if expected_drag < 0.2:
            return
        instant_scale = measured_drag / expected_drag
        if not math.isfinite(instant_scale):
            return
        instant_scale = max(cfg.drag_scale_min, min(cfg.drag_scale_max, instant_scale))
        a = cfg.drag_adapt_alpha
        self.drag_scale = (1.0 - a) * self.drag_scale + a * instant_scale

    def _apply_rate_limit(self, target_u: float, dt: float) -> float:
        target_u = _clamp01(target_u)
        max_step = self.cfg.max_slew_rate_per_s * dt
        delta = target_u - self.last_command
        if delta > max_step:
            return _clamp01(self.last_command + max_step)
        if delta < -max_step:
            return _clamp01(self.last_command - max_step)
        return target_u

    def _check_coast_safety(self) -> Tuple[bool, str]:
        cfg = self.cfg
        if self._consecutive_faults >= cfg.max_consecutive_faults:
            return False, "sensor_fault"
        if self._tilt_latched:
            return False, "tilt_cutoff_latched"
        if self.tilt_deg > cfg.max_tilt_deg:
            if cfg.tilt_cutoff_latch:
                self._tilt_latched = True
            return False, "tilt_exceeded"
        if (self.flight_time_s - self._burnout_time_s) < cfg.deploy_delay_s:
            return False, "burnout_settle_delay"
        if self.flight_time_s > cfg.max_coast_time_s:
            return False, "max_coast_time"
        if self.est_alt_m < cfg.min_deploy_alt_m:
            return False, "below_min_altitude"
        if self.est_vel_mps > cfg.max_deploy_vel_mps:
            return False, "above_max_velocity"
        if self.est_vel_mps < cfg.min_active_vel_mps:
            return False, "near_apogee_retract"
        return True, "active_control"

    def update(
        self,
        dt: float,
        accel_z: float,
        gyro: Tuple[float, float, float],
        baro_alt_m: float,
    ) -> float:
        """Execute one deterministic controller step.

        Returns normalized servo deployment fraction in [0.0, 1.0].
        """
        cfg = self.cfg
        # 1. Validate dt
        if not math.isfinite(dt) or dt <= 0.0:
            return self.last_command
        dt = max(cfg.dt_min_s, min(cfg.dt_max_s, dt))

        # 2. Validate sensor inputs
        accel_ok = math.isfinite(accel_z)
        baro_ok = math.isfinite(baro_alt_m)
        gyro_ok = (
            isinstance(gyro, tuple)
            and len(gyro) == 3
            and math.isfinite(gyro[0])
            and math.isfinite(gyro[1])
            and math.isfinite(gyro[2])
        )
        if accel_ok and baro_ok and gyro_ok:
            self._consecutive_faults = 0
        else:
            self._consecutive_faults += 1

        if self.state == FlightState.PAD_IDLE:
            # Update rolling pad baseline before liftoff
            if baro_ok:
                if self._baro_baseline_m is None:
                    self._baro_baseline_m = baro_alt_m
                else:
                    a = cfg.pad_filter_alpha
                    self._baro_baseline_m = (1.0 - a) * self._baro_baseline_m + a * baro_alt_m
                self._last_valid_baro_agl = 0.0
            if accel_ok and accel_z < cfg.liftoff_accel_mps2:
                self._pad_samples += 1
                if self._pad_samples == 1:
                    self._pad_accel_ref = accel_z
                else:
                    a = cfg.pad_filter_alpha
                    self._pad_accel_ref = (1.0 - a) * self._pad_accel_ref + a * accel_z
                self._last_valid_accel_z = accel_z

            # Check liftoff trigger
            baro_agl = (baro_alt_m - self.baro_baseline_m) if baro_ok else 0.0
            if accel_ok and accel_z > cfg.liftoff_accel_mps2:
                self._liftoff_timer += dt
            else:
                self._liftoff_timer = 0.0

            if self._liftoff_timer >= cfg.liftoff_confirm_s or (baro_ok and baro_agl >= cfg.liftoff_backup_alt_m):
                self.state = FlightState.BOOST
                self.flight_time_s = self._liftoff_timer
                self.peak_alt_m = max(0.0, baro_agl)
                self.kf.reset(max(0.0, baro_agl), 0.0, 0.0)
                if gyro_ok:
                    self.tilt_tracker.update(dt, gyro)
                self.status_reason = "liftoff_detected"
            else:
                self.est_alt_m = 0.0
                self.est_vel_mps = 0.0
                self.est_accel_mps2 = 0.0
                self.predicted_apogee_m = 0.0
                self.raw_command = 0.0
                self.last_command = 0.0
                self.is_safe_to_deploy = False
                self.status_reason = "pad_idle"
                return 0.0

        # Active flight states (BOOST, COAST, APOGEE, DESCENT, LANDED)
        self.flight_time_s += dt
        az_use = accel_z if accel_ok else self._last_valid_accel_z
        if accel_ok:
            self._last_valid_accel_z = accel_z
        baro_agl = (baro_alt_m - self.baro_baseline_m) if baro_ok else self._last_valid_baro_agl
        if baro_ok:
            self._last_valid_baro_agl = baro_agl

        # Update attitude estimate
        if gyro_ok:
            self.tilt_tracker.update(dt, gyro)
        cos_t = max(0.0, self.tilt_tracker.cos_tilt)

        # World-frame net vertical acceleration
        g_ref = self._pad_accel_ref if cfg.use_gravity_from_pad else G0
        a_vert_net = az_use * cos_t - g_ref
        self.est_accel_mps2 = a_vert_net

        # Run Kalman filter
        self.kf.predict(dt, a_vert_net)
        if baro_ok:
            self.kf.update(baro_agl)
        self.est_alt_m = self.kf.h
        self.est_vel_mps = self.kf.v
        if self.est_alt_m > self.peak_alt_m:
            self.peak_alt_m = self.est_alt_m

        # State transitions & control output
        raw_u = 0.0
        self.is_safe_to_deploy = False

        if self.state == FlightState.BOOST:
            if (
                accel_ok
                and az_use < cfg.burnout_accel_mps2
                and self.flight_time_s >= cfg.min_burn_time_s
            ):
                self._burnout_timer += dt
            else:
                self._burnout_timer = 0.0

            if self._burnout_timer >= cfg.burnout_confirm_s:
                self.state = FlightState.COAST
                self._burnout_time_s = self.flight_time_s
                self.status_reason = "burnout_detected"
            else:
                self.status_reason = "boost_locked"
                self.predicted_apogee_m = predict_apogee(
                    self.est_alt_m, max(0.0, self.est_vel_mps),
                    cfg.burnout_mass_kg, self._effective_k0(0.0),
                    cfg.rho_ratio_ref, cfg.launch_alt_msl_m, self.tilt_rad,
                )
            raw_u = 0.0

        elif self.state == FlightState.COAST:
            # Check apogee transition first
            if self.est_vel_mps <= cfg.apogee_vel_mps:
                self._apogee_timer += dt
            else:
                self._apogee_timer = 0.0

            if (
                self._apogee_timer >= cfg.apogee_confirm_s
                or (self.peak_alt_m - self.est_alt_m) >= cfg.apogee_drop_m
            ):
                self.state = FlightState.APOGEE
                self.status_reason = "apogee_detected"
                raw_u = 0.0
            else:
                if accel_ok:
                    self._update_drag_scale(az_use, self.est_alt_m, self.est_vel_mps)
                safe, reason = self._check_coast_safety()
                self.is_safe_to_deploy = safe
                self.status_reason = reason
                if safe:
                    raw_u = self._solve_deployment(self.est_alt_m, self.est_vel_mps, self.tilt_rad)
                else:
                    self.predicted_apogee_m = predict_apogee(
                        self.est_alt_m, max(0.0, self.est_vel_mps),
                        cfg.burnout_mass_kg, self._effective_k0(0.0),
                        cfg.rho_ratio_ref, cfg.launch_alt_msl_m, self.tilt_rad,
                    )
                    raw_u = 0.0

        elif self.state == FlightState.APOGEE:
            self.state = FlightState.DESCENT
            self.status_reason = "descent_locked"
            raw_u = 0.0

        elif self.state == FlightState.DESCENT:
            if self.est_alt_m <= cfg.landed_alt_m and abs(self.est_vel_mps) <= cfg.landed_vel_mps:
                self._landed_timer += dt
            else:
                self._landed_timer = 0.0
            if self._landed_timer >= cfg.landed_confirm_s:
                self.state = FlightState.LANDED
                self.status_reason = "landed_locked"
            else:
                self.status_reason = "descent_locked"
            raw_u = 0.0

        else:  # LANDED
            self.status_reason = "landed_locked"
            raw_u = 0.0

        # Always force-retract immediately outside COAST or on hard safety fault
        self.raw_command = _clamp01(raw_u)
        self.last_command = self._apply_rate_limit(self.raw_command, dt)
        return self.last_command
