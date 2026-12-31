"""1D/2D rocket flight simulator, sensor/servo models, and Monte Carlo runner.

Uses the AeroTech F32T thrust curve and closed-rocket parameters extracted from
`Guided Rocket.ork` (default `dt = 0.01 s`, RK4 sub-stepping for accuracy).

Airbrake, flight, and sensor noise defaults are centralized in `src/config.py`.
Active control calls the pluggable function `compute_airbrake_cmd` imported
from `src/algorithm.py`, so you can swap or edit the control law without
touching physics code.

Barometer math is strictly temperature-independent ISA:
    h = 44330 * (1 - (P / P0) ** 0.190295)

CLI usage examples:
    python -m src.sim --mode nominal --plot
    python -m src.sim --mode nominal --target-ft 800 --wind-mps 3 --wind-dir-deg 180 --rod-tilt-deg 4
    python -m src.sim --mode nominal --brake-cd 1.35 --deploy-speed-deg-s 480 --baro-p-std-pa 2.0
    python -m src.sim --mode mc --trials 300 --plot
    python -m src.sim --mode gen-launch1 --out data/synthetic_launch1.csv
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Dict, Deque, List, Optional, Tuple

import numpy as np

from . import algorithm as _algorithm_mod
from .algorithm import compute_airbrake_cmd
from .config import (
    AIRBRAKE_CONFIG,
    AirbrakeConfig,
    FLIGHT_CONFIG,
    FlightConfig,
    ISA_SEA_LEVEL_PRESSURE_PA,
    SENSOR_NOISE_CONFIG,
    SensorNoiseConfig,
    alt_isa_to_pressure,
    get_section as _get_section,
    pressure_to_alt_isa,
)
from .controller import (
    AirbrakeController,
    ControllerConfig,
    G0,
    isa_density_ratio,
)


_VEH = _get_section("vehicle")
_SIM = _get_section("sim")
_MC = _get_section("monte_carlo")


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DEFAULT_THRUST_CSV = DATA_DIR / "f32t_thrust_curve.csv"
DEFAULT_BASELINE_JSON = DATA_DIR / "vehicle_baseline.json"
DEFAULT_PLOTS_DIR = ROOT_DIR / "plots"


@dataclass
class MotorCurve:
    """Interpolated motor thrust and mass curve."""

    time_s: np.ndarray
    thrust_n: np.ndarray
    mass_kg: np.ndarray
    motor_mass_kg: np.ndarray
    burnout_time_s: float

    @classmethod
    def from_csv(cls, path: Path = DEFAULT_THRUST_CSV) -> "MotorCurve":
        t_list, T_list, m_list, mm_list = [], [], [], []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                t_list.append(float(row["time_s"]))
                T_list.append(float(row["thrust_n"]))
                m_list.append(float(row["mass_kg"]))
                mm_list.append(float(row["motor_mass_kg"]))
        t = np.array(t_list, dtype=float)
        T = np.array(T_list, dtype=float)
        m = np.array(m_list, dtype=float)
        mm = np.array(mm_list, dtype=float)
        burning = np.where(T > 0.0)[0]
        burnout_t = float(t[burning[-1]]) if len(burning) else float(t[-1])
        return cls(t, T, m, mm, burnout_t)

    def thrust(self, t: float, scale: float = 1.0) -> float:
        if t < 0.0 or t > self.time_s[-1]:
            return 0.0
        return float(np.interp(t, self.time_s, self.thrust_n)) * scale

    def prop_mass_remaining(self, t: float) -> float:
        mm_spent = float(self.motor_mass_kg[-1])
        mm_now = float(np.interp(t, self.time_s, self.motor_mass_kg, left=self.motor_mass_kg[0], right=mm_spent))
        return max(0.0, mm_now - mm_spent)


@dataclass
class VehicleParams:
    """Physical truth parameters for the rocket simulation (from `config.yaml`)."""

    dry_mass_burnout_kg: float = float(_VEH["dry_mass_burnout_kg"]) * FLIGHT_CONFIG.mass_scale
    k_closed_0: float = float(_VEH["k_closed_0"])
    delta_k_max_0: float = AIRBRAKE_CONFIG.delta_k_max_0
    area_curve_exponent: float = AIRBRAKE_CONFIG.deploy_curve_exponent
    ref_area_m2: float = float(_VEH["ref_area_m2"])
    launch_rod_length_m: float = FLIGHT_CONFIG.launch_rod_length_m
    launch_rod_angle_deg: float = FLIGHT_CONFIG.launch_rod_tilt_deg
    # 2D stability/aerodynamic parameters
    static_margin_m: float = float(_VEH["static_margin_m"])
    cn_alpha_per_rad: float = float(_VEH["cn_alpha_per_rad"])
    moi_pitch_kg_m2: float = float(_VEH["moi_pitch_kg_m2"])
    pitch_damping: float = float(_VEH["pitch_damping"])
    # Environment
    rho_ratio_ref: float = FLIGHT_CONFIG.air_density_ratio
    launch_alt_msl_m: float = FLIGHT_CONFIG.launch_alt_msl_m
    wind_mps: float = FLIGHT_CONFIG.wind_x_mps
    wind_gust_std_mps: float = 0.0
    thrust_scale: float = FLIGHT_CONFIG.thrust_scale
    # Recovery proxy (disabled during apogee control eval; optional for passive descent)
    chute_enabled: bool = bool(_VEH["chute_enabled"])
    chute_delay_after_apogee_s: float = float(_VEH["chute_delay_after_apogee_s"])
    chute_k_0: float = float(_VEH["chute_k_0"])
    main_chute_alt_m: float = float(_VEH["main_chute_alt_m"])
    main_chute_k_0: float = float(_VEH["main_chute_k_0"])


@dataclass
class ServoConfig:
    """Servo actuator dynamics (defaults sourced from `config.yaml`)."""

    max_rate_per_s: float = AIRBRAKE_CONFIG.max_rate_per_s
    latency_s: float = AIRBRAKE_CONFIG.servo_latency_s
    deadband: float = AIRBRAKE_CONFIG.servo_deadband


@dataclass
class SimConfig:
    """Top-level simulator settings (defaults sourced from `config.yaml`)."""

    dt: float = float(_SIM["dt_s"])
    substeps: int = int(_SIM["substeps"])
    dim: int = int(_SIM["dim"])
    pad_wait_s: float = float(_SIM["pad_wait_s"])
    max_time_s: float = float(_SIM["max_time_s"])
    stop_after_apogee_s: float = float(_SIM["stop_after_apogee_s"])
    controller_period_steps: int = int(_SIM["controller_period_steps"])
    enable_controller: bool = True
    vehicle: VehicleParams = field(default_factory=VehicleParams)
    sensors: SensorNoiseConfig = field(default_factory=lambda: replace(SENSOR_NOISE_CONFIG))
    servo: ServoConfig = field(default_factory=ServoConfig)
    seed: Optional[int] = None if _SIM.get("seed") is None else int(_SIM["seed"])


@dataclass
class SimResult:
    """Logged time-series and summary metrics from a single flight simulation."""

    time_s: np.ndarray
    x_m: np.ndarray
    alt_m: np.ndarray
    vx_mps: np.ndarray
    vz_mps: np.ndarray
    az_true_mps2: np.ndarray
    tilt_deg: np.ndarray
    u_cmd: np.ndarray
    u_actual: np.ndarray
    est_alt_m: np.ndarray
    est_vel_mps: np.ndarray
    pred_apogee_m: np.ndarray
    state: List[str]
    status_reason: List[str]
    # Sensor logs (exact AGENTS.md CSV schema ready)
    pressure_pa: np.ndarray
    temp_c: np.ndarray
    baro_alt_m: np.ndarray
    accel_x: np.ndarray
    accel_y: np.ndarray
    accel_z: np.ndarray
    gyro_x: np.ndarray
    gyro_y: np.ndarray
    gyro_z: np.ndarray
    # Summary metrics
    apogee_m: float
    apogee_time_s: float
    max_vel_mps: float
    max_accel_mps2: float
    max_tilt_deg: float
    max_u_actual: float
    tilt_cutoff_triggered: bool
    target_apogee_m: float
    error_m: float

    @property
    def apogee_ft(self) -> float:
        return self.apogee_m / 0.3048

    @property
    def error_ft(self) -> float:
        return self.error_m / 0.3048


@dataclass
class MonteCarloConfig:
    """Uncertainty ranges for Monte Carlo evaluation (defaults from `config.yaml`)."""

    n_trials: int = int(_MC["n_trials"])
    seed: int = int(_MC["seed"])
    thrust_scale_std: float = float(_MC["thrust_scale_std"])
    mass_std_kg: float = float(_MC["mass_std_kg"])
    k_closed_rel_std: float = float(_MC["k_closed_rel_std"])
    delta_k_rel_std: float = float(_MC["delta_k_rel_std"])
    rho_rel_std: float = float(_MC["rho_rel_std"])
    launch_angle_max_deg: float = float(_MC["launch_angle_max_deg"])
    wind_mps_std: float = float(_MC["wind_mps_std"])
    wind_gust_std_mps: float = float(_MC["wind_gust_std_mps"])
    baro_std_range_m: Tuple[float, float] = (float(_MC["baro_std_range_m"][0]), float(_MC["baro_std_range_m"][1]))
    baro_bias_std_m: float = float(_MC["baro_bias_std_m"])
    accel_std_range_mps2: Tuple[float, float] = (float(_MC["accel_std_range_mps2"][0]), float(_MC["accel_std_range_mps2"][1]))
    accel_bias_std_mps2: float = float(_MC["accel_bias_std_mps2"])
    gyro_bias_std_rps: float = float(_MC["gyro_bias_std_rps"])
    servo_rate_range: Tuple[float, float] = (float(_MC["servo_rate_range"][0]), float(_MC["servo_rate_range"][1]))
    servo_latency_range_s: Tuple[float, float] = (float(_MC["servo_latency_range_s"][0]), float(_MC["servo_latency_range_s"][1]))
    area_exp_range: Tuple[float, float] = (float(_MC["area_exp_range"][0]), float(_MC["area_exp_range"][1]))


def _simulate_barometer(
    true_alt_m: float,
    sn: SensorNoiseConfig,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """Simulate BMP581/PNUT pressure & altitude using temperature-independent ISA math.

    Always enforces:
        h = 44330 * (1 - (P / P0) ** 0.190295)
    """
    p0 = sn.pressure_base_pa if sn.pressure_base_pa > 0 else ISA_SEA_LEVEL_PRESSURE_PA
    p_true = alt_isa_to_pressure(true_alt_m, p0)

    # 1) Optional direct pressure noise (Pa)
    p_meas = p_true
    if sn.baro_pressure_std_pa > 0.0:
        p_meas = max(100.0, p_meas + float(rng.normal(0.0, sn.baro_pressure_std_pa)))

    # Convert pressure strictly via temperature-independent ISA formula
    alt_meas = pressure_to_alt_isa(p_meas, p0) + sn.baro_bias_m

    # 2) Optional altitude-domain noise (kept strictly consistent with pressure_pa)
    if sn.baro_alt_std_m > 0.0:
        alt_meas += float(rng.normal(0.0, sn.baro_alt_std_m))
    if sn.baro_alt_std_m > 0.0 or sn.baro_bias_m != 0.0:
        p_meas = alt_isa_to_pressure(alt_meas, p0)

    return p_meas, alt_meas


def _clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(x)


def run_simulation(
    sim_cfg: Optional[SimConfig] = None,
    ctrl_cfg: Optional[ControllerConfig] = None,
    motor: Optional[MotorCurve] = None,
    controller: Optional[AirbrakeController] = None,
) -> SimResult:
    """Run a single closed-loop (or passive) 1D/2D flight simulation.

    When `controller` is None (default), invokes the pluggable
    `src.algorithm.compute_airbrake_cmd(dt, accel_z, gyro, baro_alt_m, config)`
    so swapping `src/algorithm.py` requires zero edits to this simulator.
    """
    cfg = sim_cfg if sim_cfg is not None else SimConfig()
    c_cfg = ctrl_cfg if ctrl_cfg is not None else ControllerConfig()
    mot = motor if motor is not None else MotorCurve.from_csv()

    use_pluggable = controller is None
    if use_pluggable:
        reset_fn = getattr(_algorithm_mod, "_reset", None)
        if callable(reset_fn):
            reset_fn(c_cfg)
    else:
        controller.reset()

    rng = np.random.default_rng(cfg.seed)
    v = cfg.vehicle
    sn = cfg.sensors
    sv = cfg.servo
    dt = cfg.dt
    sub_dt = dt / max(1, cfg.substeps)

    # Servo transport latency buffer
    delay_steps = max(0, int(round(sv.latency_s / dt)))
    cmd_buf: Deque[float] = deque([0.0] * (delay_steps + 1), maxlen=delay_steps + 1)
    u_actual = 0.0
    u_cmd = 0.0

    # State: [x, z, vx, vz, theta, omega]
    rod_angle = math.radians(v.launch_rod_angle_deg) if cfg.dim == 2 else 0.0
    x = 0.0
    z = 0.0
    vx = 0.0
    vz = 0.0
    theta = rod_angle
    omega = 0.0
    lifted_off = False
    apogee_reached = False
    apogee_time = 0.0
    apogee_alt = 0.0
    max_vel = 0.0
    max_accel = 0.0
    max_tilt = abs(math.degrees(theta))
    tilt_cutoff_triggered = False

    def drag_k_sea_level(u: float) -> float:
        u_c = _clamp01(u)
        return v.k_closed_0 + v.delta_k_max_0 * (u_c ** v.area_curve_exponent)

    def deriv(
        st: Tuple[float, float, float, float, float, float],
        t_flight: float,
        u_dep: float,
        wind_now: float,
        is_lifted: bool,
    ) -> Tuple[float, float, float, float, float, float, float]:
        xs, zs, vxs, vzs, th, om = st
        m = v.dry_mass_burnout_kg + mot.prop_mass_remaining(t_flight)
        T = mot.thrust(t_flight, v.thrust_scale) if t_flight >= 0.0 else 0.0
        rho_r = v.rho_ratio_ref * isa_density_ratio(zs, v.launch_alt_msl_m)
        rho = 1.225 * rho_r

        # Optional passive parachute drag after apogee
        chute_k = 0.0
        if v.chute_enabled and apogee_reached:
            if t_flight >= apogee_time + v.chute_delay_after_apogee_s:
                chute_k = v.chute_k_0 * rho_r
            if zs <= v.main_chute_alt_m and vzs < 0.0:
                chute_k = max(chute_k, v.main_chute_k_0 * rho_r)

        if cfg.dim == 1:
            k_eff = drag_k_sea_level(u_dep) * rho_r + chute_k
            drag = k_eff * vzs * abs(vzs)
            az_net = (T - drag) / m - G0
            if not is_lifted and az_net <= 0.0:
                return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, G0)
            accel_z_spec = (T - drag) / m
            return (0.0, vzs, 0.0, az_net, 0.0, 0.0, accel_z_spec)

        # 2D pitch-plane dynamics
        bx, bz = math.sin(th), math.cos(th)
        nx, nz = math.cos(th), -math.sin(th)
        vrx, vrz = vxs - wind_now, vzs
        v_sq = vrx * vrx + vrz * vrz
        v_axial = vrx * bx + vrz * bz
        v_norm = vrx * nx + vrz * nz

        k_eff = drag_k_sea_level(u_dep) * rho_r
        drag_axial = k_eff * v_axial * abs(v_axial)

        on_rod = math.hypot(xs, zs) < v.launch_rod_length_m and vzs >= 0.0
        if on_rod:
            a_along = (T - drag_axial) / m - G0 * bz
            if not is_lifted and a_along <= 0.0:
                return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, G0 * bz)
            ax = a_along * bx
            az_net = a_along * bz
            return (vxs, vzs, ax, az_net, 0.0, 0.0, (T - drag_axial) / m)

        if v_sq > 0.25 and not (v.chute_enabled and apogee_reached):
            alpha = math.atan2(v_norm, abs(v_axial) + 1e-6)
            alpha_clamped = max(-0.5, min(0.5, alpha))
            q_dyn = 0.5 * rho * v_sq
            f_norm = -q_dyn * v.ref_area_m2 * v.cn_alpha_per_rad * alpha_clamped
            torque = q_dyn * v.ref_area_m2 * v.cn_alpha_per_rad * alpha_clamped * v.static_margin_m
            torque -= v.pitch_damping * om
            alpha_rot = torque / max(1e-4, v.moi_pitch_kg_m2)
        else:
            f_norm = 0.0
            alpha_rot = -v.pitch_damping * om / max(1e-4, v.moi_pitch_kg_m2)

        fx = (T - drag_axial) * bx + f_norm * nx
        fz = (T - drag_axial) * bz + f_norm * nz - m * G0
        if chute_k > 0.0:
            v_tot = math.sqrt(v_sq)
            fx -= chute_k * v_tot * vrx
            fz -= chute_k * v_tot * vrz

        return (vxs, vzs, fx / m, fz / m, om, alpha_rot, (T - drag_axial) / m)

    def _active_telemetry() -> Tuple[float, float, float, str, str]:
        ctrl_obj = getattr(_algorithm_mod, "_controller", None) if use_pluggable else controller
        if ctrl_obj is not None:
            return (
                ctrl_obj.est_alt_m,
                ctrl_obj.est_vel_mps,
                ctrl_obj.predicted_apogee_m,
                ctrl_obj.state.value,
                ctrl_obj.status_reason,
            )
        return (0.0, 0.0, 0.0, "ACTIVE", "custom_algorithm")

    # Logs
    logs: Dict[str, list] = {
        k: []
        for k in (
            "time_s", "x_m", "alt_m", "vx_mps", "vz_mps", "az_true_mps2",
            "tilt_deg", "u_cmd", "u_actual", "est_alt_m", "est_vel_mps",
            "pred_apogee_m", "state", "status_reason",
            "pressure_pa", "temp_c", "baro_alt_m",
            "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z",
        )
    }

    total_time = cfg.pad_wait_s + cfg.max_time_s
    n_steps = int(round(total_time / dt))

    for step in range(n_steps + 1):
        t_log = step * dt
        t_flight = t_log - cfg.pad_wait_s
        wind_now = v.wind_mps + (rng.normal(0.0, v.wind_gust_std_mps) if v.wind_gust_std_mps > 0.0 else 0.0)

        _, _, _, az_true, _, _, az_spec_true = deriv(
            (x, z, vx, vz, theta, omega), t_flight, u_actual, wind_now, lifted_off
        )

        # Temperature-independent BMP581/PNUT barometer simulation
        p_meas, baro_meas = _simulate_barometer(z, sn, rng)
        # Reference temperature logged to CSV (never used in barometer altitude math)
        temp_now = sn.temp_base_c - 0.0065 * z

        az_meas = az_spec_true + sn.accel_bias_mps2 + float(rng.normal(0.0, sn.accel_std_mps2))
        az_meas = max(-sn.accel_sat_mps2, min(sn.accel_sat_mps2, az_meas))
        ax_meas = float(rng.normal(0.0, sn.accel_std_mps2))
        ay_meas = float(rng.normal(0.0, sn.accel_std_mps2))

        gx_meas = sn.gyro_bias_rps[0] + float(rng.normal(0.0, sn.gyro_std_rps))
        gy_meas = omega + sn.gyro_bias_rps[1] + float(rng.normal(0.0, sn.gyro_std_rps))
        gz_meas = sn.gyro_bias_rps[2] + float(rng.normal(0.0, sn.gyro_std_rps))

        # Run flight controller / pluggable algorithm at configured rate
        if cfg.enable_controller and (step % max(1, cfg.controller_period_steps) == 0):
            ctrl_dt = dt * max(1, cfg.controller_period_steps)
            if use_pluggable:
                u_cmd = _clamp01(compute_airbrake_cmd(ctrl_dt, az_meas, (gx_meas, gy_meas, gz_meas), baro_meas, c_cfg))
            else:
                u_cmd = _clamp01(controller.update(ctrl_dt, az_meas, (gx_meas, gy_meas, gz_meas), baro_meas))
            _, _, _, _, reason_now = _active_telemetry()
            if reason_now in ("tilt_exceeded", "tilt_cutoff_latched"):
                tilt_cutoff_triggered = True
        elif not cfg.enable_controller:
            u_cmd = 0.0

        # Servo latency & rate limiting
        cmd_buf.append(u_cmd)
        u_delayed = cmd_buf[0]
        if abs(u_delayed - u_actual) >= sv.deadband or u_delayed == 0.0:
            max_step = sv.max_rate_per_s * dt
            u_actual = max(0.0, min(1.0, u_actual + max(-max_step, min(max_step, u_delayed - u_actual))))

        if cfg.enable_controller:
            est_alt, est_vel, pred_ap, state_now, reason_now = _active_telemetry()
        else:
            est_alt, est_vel, pred_ap, state_now, reason_now = (0.0, 0.0, 0.0, "PASSIVE", "passive")

        logs["time_s"].append(t_log)
        logs["x_m"].append(x)
        logs["alt_m"].append(z)
        logs["vx_mps"].append(vx)
        logs["vz_mps"].append(vz)
        logs["az_true_mps2"].append(az_true)
        logs["tilt_deg"].append(math.degrees(theta))
        logs["u_cmd"].append(u_cmd)
        logs["u_actual"].append(u_actual)
        logs["est_alt_m"].append(est_alt)
        logs["est_vel_mps"].append(est_vel)
        logs["pred_apogee_m"].append(pred_ap)
        logs["state"].append(state_now)
        logs["status_reason"].append(reason_now)
        logs["pressure_pa"].append(p_meas)
        logs["temp_c"].append(temp_now)
        logs["baro_alt_m"].append(baro_meas)
        logs["accel_x"].append(ax_meas)
        logs["accel_y"].append(ay_meas)
        logs["accel_z"].append(az_meas)
        logs["gyro_x"].append(gx_meas)
        logs["gyro_y"].append(gy_meas)
        logs["gyro_z"].append(gz_meas)

        if z > apogee_alt:
            apogee_alt = z
            apogee_time = t_flight
        if vz > max_vel:
            max_vel = vz
        if az_true > max_accel:
            max_accel = az_true
        if abs(math.degrees(theta)) > max_tilt:
            max_tilt = abs(math.degrees(theta))

        if t_flight > 0.5 and vz < 0.0 and not apogee_reached:
            apogee_reached = True

        if apogee_reached and cfg.stop_after_apogee_s > 0.0:
            if t_flight >= apogee_time + cfg.stop_after_apogee_s:
                break
        if apogee_reached and z <= 0.0:
            break

        # Advance physics via sub-stepped RK4
        for s_i in range(max(1, cfg.substeps)):
            ts = t_flight + s_i * sub_dt
            st0 = (x, z, vx, vz, theta, omega)
            d1 = deriv(st0, ts, u_actual, wind_now, lifted_off)
            if not lifted_off and (d1[2] != 0.0 or d1[3] != 0.0):
                lifted_off = True
            st1 = tuple(st0[j] + 0.5 * sub_dt * d1[j] for j in range(6))
            d2 = deriv(st1, ts + 0.5 * sub_dt, u_actual, wind_now, lifted_off)
            st2 = tuple(st0[j] + 0.5 * sub_dt * d2[j] for j in range(6))
            d3 = deriv(st2, ts + 0.5 * sub_dt, u_actual, wind_now, lifted_off)
            st3 = tuple(st0[j] + sub_dt * d3[j] for j in range(6))
            d4 = deriv(st3, ts + sub_dt, u_actual, wind_now, lifted_off)
            x, z, vx, vz, theta, omega = (
                st0[j] + (sub_dt / 6.0) * (d1[j] + 2.0 * d2[j] + 2.0 * d3[j] + d4[j])
                for j in range(6)
            )
            if z < 0.0:
                z = 0.0
                if vz < 0.0:
                    vz = 0.0
            if not lifted_off:
                x = z = vx = vz = omega = 0.0
                theta = rod_angle

    target_m = c_cfg.target_apogee_m
    u_arr = np.array(logs["u_actual"], dtype=float)

    return SimResult(
        time_s=np.array(logs["time_s"], dtype=float),
        x_m=np.array(logs["x_m"], dtype=float),
        alt_m=np.array(logs["alt_m"], dtype=float),
        vx_mps=np.array(logs["vx_mps"], dtype=float),
        vz_mps=np.array(logs["vz_mps"], dtype=float),
        az_true_mps2=np.array(logs["az_true_mps2"], dtype=float),
        tilt_deg=np.array(logs["tilt_deg"], dtype=float),
        u_cmd=np.array(logs["u_cmd"], dtype=float),
        u_actual=u_arr,
        est_alt_m=np.array(logs["est_alt_m"], dtype=float),
        est_vel_mps=np.array(logs["est_vel_mps"], dtype=float),
        pred_apogee_m=np.array(logs["pred_apogee_m"], dtype=float),
        state=logs["state"],
        status_reason=logs["status_reason"],
        pressure_pa=np.array(logs["pressure_pa"], dtype=float),
        temp_c=np.array(logs["temp_c"], dtype=float),
        baro_alt_m=np.array(logs["baro_alt_m"], dtype=float),
        accel_x=np.array(logs["accel_x"], dtype=float),
        accel_y=np.array(logs["accel_y"], dtype=float),
        accel_z=np.array(logs["accel_z"], dtype=float),
        gyro_x=np.array(logs["gyro_x"], dtype=float),
        gyro_y=np.array(logs["gyro_y"], dtype=float),
        gyro_z=np.array(logs["gyro_z"], dtype=float),
        apogee_m=apogee_alt,
        apogee_time_s=apogee_time,
        max_vel_mps=max_vel,
        max_accel_mps2=max_accel,
        max_tilt_deg=max_tilt,
        max_u_actual=float(u_arr.max()) if len(u_arr) else 0.0,
        tilt_cutoff_triggered=tilt_cutoff_triggered,
        target_apogee_m=target_m,
        error_m=apogee_alt - target_m,
    )


def export_flight_csv(result: SimResult, out_path: Path) -> None:
    """Export simulated sensor stream matching AGENTS.md Launch 1 CSV schema."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "timestamp_ms", "pressure_pa", "temp_c", "baro_alt_m",
            "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z",
        ])
        for i in range(len(result.time_s)):
            w.writerow([
                int(round(result.time_s[i] * 1000.0)),
                f"{result.pressure_pa[i]:.2f}",
                f"{result.temp_c[i]:.2f}",
                f"{result.baro_alt_m[i]:.4f}",
                f"{result.accel_x[i]:.4f}",
                f"{result.accel_y[i]:.4f}",
                f"{result.accel_z[i]:.4f}",
                f"{result.gyro_x[i]:.5f}",
                f"{result.gyro_y[i]:.5f}",
                f"{result.gyro_z[i]:.5f}",
            ])


def run_monte_carlo(
    mc_cfg: Optional[MonteCarloConfig] = None,
    base_sim_cfg: Optional[SimConfig] = None,
    ctrl_cfg: Optional[ControllerConfig] = None,
    motor: Optional[MotorCurve] = None,
    enable_controller: bool = True,
) -> Dict[str, object]:
    """Run randomized Monte Carlo trials with controller using nominal parameters."""
    mc = mc_cfg if mc_cfg is not None else MonteCarloConfig()
    b_sim = base_sim_cfg if base_sim_cfg is not None else SimConfig()
    c_cfg = ctrl_cfg if ctrl_cfg is not None else ControllerConfig()
    mot = motor if motor is not None else MotorCurve.from_csv()
    rng = np.random.default_rng(mc.seed)

    apogees_m = np.zeros(mc.n_trials, dtype=float)
    errors_m = np.zeros(mc.n_trials, dtype=float)
    max_tilts_deg = np.zeros(mc.n_trials, dtype=float)
    max_u = np.zeros(mc.n_trials, dtype=float)
    tilt_cutoffs = 0
    passive_undershoots = 0

    for i in range(mc.n_trials):
        vp = replace(
            b_sim.vehicle,
            thrust_scale=float(max(0.85, min(1.15, rng.normal(b_sim.vehicle.thrust_scale, mc.thrust_scale_std)))),
            dry_mass_burnout_kg=float(max(0.50, b_sim.vehicle.dry_mass_burnout_kg + rng.normal(0.0, mc.mass_std_kg))),
            k_closed_0=float(max(0.0004, b_sim.vehicle.k_closed_0 * rng.normal(1.0, mc.k_closed_rel_std))),
            delta_k_max_0=float(max(0.0008, b_sim.vehicle.delta_k_max_0 * rng.normal(1.0, mc.delta_k_rel_std))),
            rho_ratio_ref=float(max(0.85, min(1.15, rng.normal(b_sim.vehicle.rho_ratio_ref, mc.rho_rel_std)))),
            area_curve_exponent=float(rng.uniform(*mc.area_exp_range)),
            launch_rod_angle_deg=float(rng.uniform(0.0, mc.launch_angle_max_deg)) if b_sim.dim == 2 else 0.0,
            wind_mps=float(rng.normal(b_sim.vehicle.wind_mps, mc.wind_mps_std)) if b_sim.dim == 2 else 0.0,
            wind_gust_std_mps=mc.wind_gust_std_mps if b_sim.dim == 2 else 0.0,
        )
        sn = replace(
            b_sim.sensors,
            baro_pressure_std_pa=0.0,
            baro_alt_std_m=float(rng.uniform(*mc.baro_std_range_m)),
            baro_bias_m=float(rng.normal(0.0, mc.baro_bias_std_m)),
            accel_std_mps2=float(rng.uniform(*mc.accel_std_range_mps2)),
            accel_bias_mps2=float(rng.normal(0.0, mc.accel_bias_std_mps2)),
            gyro_bias_rps=(
                float(rng.normal(0.0, mc.gyro_bias_std_rps)),
                float(rng.normal(0.0, mc.gyro_bias_std_rps)),
                float(rng.normal(0.0, mc.gyro_bias_std_rps)),
            ),
        )
        sv = replace(
            b_sim.servo,
            max_rate_per_s=float(rng.uniform(*mc.servo_rate_range)),
            latency_s=float(rng.uniform(*mc.servo_latency_range_s)),
        )
        trial_cfg = replace(
            b_sim,
            vehicle=vp,
            sensors=sn,
            servo=sv,
            enable_controller=enable_controller,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        res = run_simulation(trial_cfg, c_cfg, motor=mot)
        apogees_m[i] = res.apogee_m
        errors_m[i] = res.error_m
        max_tilts_deg[i] = res.max_tilt_deg
        max_u[i] = res.max_u_actual
        if res.tilt_cutoff_triggered:
            tilt_cutoffs += 1
        if res.apogee_m < c_cfg.target_apogee_m - 0.5 and res.max_u_actual < 0.02:
            passive_undershoots += 1

    abs_err_m = np.abs(errors_m)
    abs_err_ft = abs_err_m / 0.3048
    return {
        "n_trials": mc.n_trials,
        "target_m": c_cfg.target_apogee_m,
        "target_ft": c_cfg.target_apogee_m / 0.3048,
        "apogees_m": apogees_m,
        "errors_m": errors_m,
        "max_tilts_deg": max_tilts_deg,
        "max_u": max_u,
        "mean_error_m": float(np.mean(errors_m)),
        "std_error_m": float(np.std(errors_m)),
        "mae_m": float(np.mean(abs_err_m)),
        "rmse_m": float(np.sqrt(np.mean(errors_m ** 2))),
        "p90_abs_err_m": float(np.percentile(abs_err_m, 90)),
        "p95_abs_err_m": float(np.percentile(abs_err_m, 95)),
        "max_abs_err_m": float(np.max(abs_err_m)),
        "pct_within_5ft": float(100.0 * np.mean(abs_err_ft <= 5.0)),
        "pct_within_10ft": float(100.0 * np.mean(abs_err_ft <= 10.0)),
        "pct_within_15ft": float(100.0 * np.mean(abs_err_ft <= 15.0)),
        "tilt_cutoffs": tilt_cutoffs,
        "passive_undershoots": passive_undershoots,
    }


def _plot_nominal(res_active: SimResult, res_passive: SimResult, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.suptitle("TARC Guided Rocket — Nominal Closed-Loop Flight (F32-8)", fontsize=13)

    ax = axes[0, 0]
    ax.plot(res_passive.time_s, res_passive.alt_m / 0.3048, "--", color="#888", label="Passive (closed)")
    ax.plot(res_active.time_s, res_active.alt_m / 0.3048, color="#1f77b4", lw=2, label="True Alt (active)")
    ax.plot(res_active.time_s, res_active.est_alt_m / 0.3048, ":", color="#ff7f0e", label="KF Est Alt")
    ax.axhline(res_active.target_apogee_m / 0.3048, color="#d62728", ls="-.", lw=1, label=f"Target ({res_active.target_apogee_m/0.3048:.1f} ft)")
    ax.set_ylabel("Altitude (ft)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(res_active.time_s, res_active.vz_mps, color="#1f77b4", lw=2, label="True Vz")
    ax.plot(res_active.time_s, res_active.est_vel_mps, ":", color="#ff7f0e", label="KF Est Vz")
    ax.set_ylabel("Vertical Velocity (m/s)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(res_active.time_s, res_active.u_cmd, "--", color="#9467bd", label="Algorithm cmd")
    ax.plot(res_active.time_s, res_active.u_actual, color="#2ca02c", lw=2, label="Servo actual")
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("Airbrake Deployment (0–1)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    valid = res_active.pred_apogee_m > 0
    if np.any(valid):
        ax.plot(res_active.time_s[valid], res_active.pred_apogee_m[valid] / 0.3048, color="#1f77b4", lw=1.8, label="Predicted Apogee")
    ax.axhline(res_active.target_apogee_m / 0.3048, color="#d62728", ls="-.", lw=1, label="Target")
    ax.set_ylabel("Predicted Apogee (ft)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_mc(stats_active: Dict[str, object], stats_passive: Dict[str, object], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    target_ft = float(stats_active["target_ft"])
    ap_act_ft = np.asarray(stats_active["apogees_m"]) / 0.3048
    ap_pas_ft = np.asarray(stats_passive["apogees_m"]) / 0.3048
    err_ft = np.asarray(stats_active["errors_m"]) / 0.3048

    ax = axes[0]
    ax.hist(ap_pas_ft, bins=30, alpha=0.45, color="#888", label="Passive (no brakes)")
    ax.hist(ap_act_ft, bins=30, alpha=0.75, color="#1f77b4", label="Active airbrakes")
    ax.axvline(target_ft, color="#d62728", ls="--", lw=1.5, label=f"Target {target_ft:.0f} ft")
    ax.set_xlabel("Apogee Altitude (ft)")
    ax.set_ylabel("Count")
    ax.set_title(f"Apogee Distribution (N={stats_active['n_trials']})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist(err_ft, bins=30, color="#2ca02c", alpha=0.75)
    ax.axvline(0.0, color="#d62728", ls="--", lw=1.2)
    ax.axvline(-5.0, color="#555", ls=":", lw=1)
    ax.axvline(5.0, color="#555", ls=":", lw=1, label="±5 ft band")
    ax.set_xlabel("Apogee Error (ft)")
    ax.set_ylabel("Count")
    ax.set_title(
        f"MAE {float(stats_active['mae_m'])/0.3048:.2f} ft | "
        f"±5 ft: {float(stats_active['pct_within_5ft']):.1f}% | "
        f"±10 ft: {float(stats_active['pct_within_10ft']):.1f}%"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="TARC Active Airbrake Flight Simulator")
    parser.add_argument("--mode", choices=["nominal", "mc", "gen-launch1"], default="nominal")
    parser.add_argument("--dim", type=int, choices=[1, 2], default=int(_SIM["dim"]))
    parser.add_argument("--trials", type=int, default=int(_MC["n_trials"]))
    parser.add_argument("--adapt", action="store_true", help="Enable online drag adaptation")
    parser.add_argument("--plot", action="store_true", help="Save PNG plots to plots/")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "synthetic_launch1.csv")

    # Flight parameter overrides (defaults from src/config.py -> FLIGHT_CONFIG)
    parser.add_argument("--target-ft", type=float, default=FLIGHT_CONFIG.target_apogee_ft)
    parser.add_argument("--wind-mps", type=float, default=FLIGHT_CONFIG.wind_speed_mps)
    parser.add_argument("--wind-dir-deg", type=float, default=FLIGHT_CONFIG.wind_direction_deg)
    parser.add_argument("--rod-tilt-deg", type=float, default=FLIGHT_CONFIG.launch_rod_tilt_deg)
    parser.add_argument("--mass-scale", type=float, default=FLIGHT_CONFIG.mass_scale)
    parser.add_argument("--thrust-scale", type=float, default=FLIGHT_CONFIG.thrust_scale)
    parser.add_argument("--rho-ratio", type=float, default=FLIGHT_CONFIG.air_density_ratio)

    # Airbrake parameter overrides (defaults from src/config.py -> AIRBRAKE_CONFIG)
    parser.add_argument("--brake-cd", type=float, default=AIRBRAKE_CONFIG.brake_cd)
    parser.add_argument("--brake-area-m2", type=float, default=AIRBRAKE_CONFIG.brake_area_m2)
    parser.add_argument("--brake-exp", type=float, default=AIRBRAKE_CONFIG.deploy_curve_exponent)
    parser.add_argument("--deploy-speed-deg-s", type=float, default=AIRBRAKE_CONFIG.deploy_speed_deg_per_s)
    parser.add_argument("--deploy-speed-per-s", type=float, default=AIRBRAKE_CONFIG.deploy_speed_per_s)

    # Sensor noise overrides (defaults from src/config.py -> SENSOR_NOISE_CONFIG)
    parser.add_argument("--baro-p-std-pa", type=float, default=SENSOR_NOISE_CONFIG.baro_pressure_std_pa)
    parser.add_argument("--baro-alt-std-m", type=float, default=SENSOR_NOISE_CONFIG.baro_alt_std_m)
    parser.add_argument("--baro-bias-m", type=float, default=SENSOR_NOISE_CONFIG.baro_bias_m)
    parser.add_argument("--accel-std", type=float, default=SENSOR_NOISE_CONFIG.accel_std_mps2)
    parser.add_argument("--accel-bias", type=float, default=SENSOR_NOISE_CONFIG.accel_bias_mps2)
    parser.add_argument("--gyro-std", type=float, default=SENSOR_NOISE_CONFIG.gyro_std_rps)

    args = parser.parse_args()

    ab_cfg = AirbrakeConfig(
        brake_cd=args.brake_cd,
        brake_area_m2=args.brake_area_m2,
        deploy_curve_exponent=args.brake_exp,
        deploy_speed_deg_per_s=args.deploy_speed_deg_s,
        deploy_speed_per_s=args.deploy_speed_per_s,
    )
    fl_cfg = FlightConfig(
        target_apogee_ft=args.target_ft,
        wind_speed_mps=args.wind_mps,
        wind_direction_deg=args.wind_dir_deg,
        launch_rod_tilt_deg=args.rod_tilt_deg,
        mass_scale=args.mass_scale,
        thrust_scale=args.thrust_scale,
        air_density_ratio=args.rho_ratio,
    )
    sn_cfg = SensorNoiseConfig(
        baro_pressure_std_pa=args.baro_p_std_pa,
        baro_alt_std_m=args.baro_alt_std_m,
        baro_bias_m=args.baro_bias_m,
        accel_std_mps2=args.accel_std,
        accel_bias_mps2=args.accel_bias,
        gyro_std_rps=args.gyro_std,
    )

    c_cfg = ControllerConfig(
        target_apogee_m=fl_cfg.target_apogee_m,
        burnout_mass_kg=float(_VEH["dry_mass_burnout_kg"]) * fl_cfg.mass_scale,
        delta_k_max_0=ab_cfg.delta_k_max_0,
        area_curve_exponent=ab_cfg.deploy_curve_exponent,
        rho_ratio_ref=fl_cfg.air_density_ratio,
        max_slew_rate_per_s=ab_cfg.max_rate_per_s,
        enable_drag_adaptation=args.adapt,
    )
    vp = VehicleParams(
        dry_mass_burnout_kg=float(_VEH["dry_mass_burnout_kg"]) * fl_cfg.mass_scale,
        delta_k_max_0=ab_cfg.delta_k_max_0,
        area_curve_exponent=ab_cfg.deploy_curve_exponent,
        launch_rod_angle_deg=fl_cfg.launch_rod_tilt_deg,
        rho_ratio_ref=fl_cfg.air_density_ratio,
        wind_mps=fl_cfg.wind_x_mps,
        thrust_scale=fl_cfg.thrust_scale,
    )
    sv_cfg = ServoConfig(
        max_rate_per_s=ab_cfg.max_rate_per_s,
        latency_s=ab_cfg.servo_latency_s,
        deadband=ab_cfg.servo_deadband,
    )
    s_cfg = SimConfig(dim=args.dim, vehicle=vp, sensors=sn_cfg, servo=sv_cfg)

    if args.mode == "gen-launch1":
        vp_l1 = replace(vp, k_closed_0=0.00105, wind_mps=1.5, launch_rod_angle_deg=2.5)
        sn_l1 = replace(sn_cfg, baro_pressure_std_pa=0.0, baro_alt_std_m=0.22, accel_std_mps2=0.18, accel_bias_mps2=0.15)
        passive_cfg = replace(s_cfg, pad_wait_s=2.0, stop_after_apogee_s=2.0, enable_controller=False, vehicle=vp_l1, sensors=sn_l1, seed=7)
        res = run_simulation(passive_cfg, c_cfg)
        export_flight_csv(res, args.out)
        print(f"Wrote synthetic passive Launch 1 log to {args.out} ({len(res.time_s)} rows)")
        print(f"  True k_closed_0={vp_l1.k_closed_0:.6f} kg/m, apogee={res.apogee_m:.2f} m ({res.apogee_ft:.2f} ft)")
        print(f"  True baro_std={sn_l1.baro_alt_std_m:.3f} m, accel_std={sn_l1.accel_std_mps2:.3f} m/s^2, gyro_std={sn_l1.gyro_std_rps:.4f} rad/s")
        return

    if args.mode == "nominal":
        res_act = run_simulation(replace(s_cfg, enable_controller=True), c_cfg)
        res_pas = run_simulation(replace(s_cfg, enable_controller=False), c_cfg)
        print(f"Passive apogee: {res_pas.apogee_m:.2f} m ({res_pas.apogee_ft:.2f} ft) at t={res_pas.apogee_time_s:.3f} s")
        print(
            f"Active  apogee: {res_act.apogee_m:.2f} m ({res_act.apogee_ft:.2f} ft) "
            f"| target: {args.target_ft:.1f} ft | err: {res_act.error_m:+.2f} m ({res_act.error_ft:+.2f} ft) "
            f"| max u: {res_act.max_u_actual:.2f} | max tilt: {res_act.max_tilt_deg:.1f} deg"
        )
        if args.plot:
            plot_path = DEFAULT_PLOTS_DIR / "nominal_flight.png"
            _plot_nominal(res_act, res_pas, plot_path)
            print(f"Saved plot: {plot_path}")
        return

    mc_cfg = MonteCarloConfig(n_trials=args.trials)
    stats_act = run_monte_carlo(mc_cfg, s_cfg, c_cfg, enable_controller=True)
    stats_pas = run_monte_carlo(mc_cfg, s_cfg, c_cfg, enable_controller=False)
    print(f"=== Monte Carlo ({args.trials} trials, dim={args.dim}, target={args.target_ft:.1f} ft, adapt={args.adapt}) ===")
    print(f"Passive  mean err: {stats_pas['mean_error_m']/0.3048:+.2f} ft  std: {stats_pas['std_error_m']/0.3048:.2f} ft  MAE: {stats_pas['mae_m']/0.3048:.2f} ft")
    print(f"Active   mean err: {stats_act['mean_error_m']/0.3048:+.2f} ft  std: {stats_act['std_error_m']/0.3048:.2f} ft  MAE: {stats_act['mae_m']/0.3048:.2f} ft  RMSE: {stats_act['rmse_m']/0.3048:.2f} ft")
    print(f"         P90 |err|: {stats_act['p90_abs_err_m']/0.3048:.2f} ft  P95 |err|: {stats_act['p95_abs_err_m']/0.3048:.2f} ft  Max |err|: {stats_act['max_abs_err_m']/0.3048:.2f} ft")
    print(f"         Within ±5 ft: {stats_act['pct_within_5ft']:.1f}%  |  ±10 ft: {stats_act['pct_within_10ft']:.1f}%  |  ±15 ft: {stats_act['pct_within_15ft']:.1f}%")
    print(f"         Tilt cutoffs: {stats_act['tilt_cutoffs']}  |  Passive undershoots: {stats_act['passive_undershoots']}")
    if args.plot:
        plot_path = DEFAULT_PLOTS_DIR / "monte_carlo.png"
        _plot_mc(stats_act, stats_pas, plot_path)
        print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
