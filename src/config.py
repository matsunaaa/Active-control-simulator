"""Centralized, pure-Python configuration for airbrakes, flight, and sensors.

EDIT THIS FILE directly to tune the rocket, airbrakes, environment, or sensor
noise without touching physics code in `sim.py` or control logic in `algorithm.py`.

"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Tuple


# Standard ISA barometer constants (temperature-independent formula)
#   h = 44330 * (1 - (P / P0) ** 0.190295)
ISA_BARO_SCALE_M = 44330.0
ISA_BARO_EXPONENT = 0.190295
ISA_SEA_LEVEL_PRESSURE_PA = 101325.0
RHO_SEA_LEVEL_KG_M3 = 1.225
FT_TO_M = 0.3048


def pressure_to_alt_isa(
    pressure_pa: float,
    p0_pa: float = ISA_SEA_LEVEL_PRESSURE_PA,
) -> float:
    """Convert pressure (Pa) to altitude (m) using temperature-independent ISA formula."""
    ratio = max(1e-6, pressure_pa / p0_pa)
    return ISA_BARO_SCALE_M * (1.0 - (ratio ** ISA_BARO_EXPONENT))


def alt_isa_to_pressure(
    alt_m: float,
    p0_pa: float = ISA_SEA_LEVEL_PRESSURE_PA,
) -> float:
    """Exact inverse of `pressure_to_alt_isa`: altitude (m) -> pressure (Pa)."""
    base = max(1e-6, 1.0 - alt_m / ISA_BARO_SCALE_M)
    return p0_pa * (base ** (1.0 / ISA_BARO_EXPONENT))


@dataclass
class AirbrakeConfig:
    """Editable airbrake geometry, aerodynamic drag, and servo actuator parameters.

    Defaults match the baseline airbrake sizing (`58 mm` equivalent disk, Cd=1.2)
    and KST X10 Mini V8.0 digital servo (`~0.10 s / 60 deg`).
    """

    # Aerodynamics: delta_k_max_0 = 0.5 * 1.225 * brake_cd * brake_area_m2
    brake_cd: float = 1.20
    brake_area_m2: float = math.pi * (0.058 / 2.0) ** 2   # ~0.002642 m^2
    deploy_curve_exponent: float = 1.0                    # drag frac = u ** exponent (1.0 = linear)

    # Actuator speed: edit deg/s + full stroke angle (or override deploy_speed_per_s directly)
    deploy_speed_deg_per_s: float = 600.0                 # KST X10 Mini V8.0 (~0.10 s per 60 deg)
    full_stroke_deg: float = 60.0                         # Servo throw from u=0.0 to u=1.0
    deploy_speed_per_s: float | None = None               # Optional direct normalized/s override

    # Servo transport delay & mechanical deadband
    servo_latency_s: float = 0.02
    servo_deadband: float = 0.003

    @property
    def max_rate_per_s(self) -> float:
        """Normalized deployment rate (fraction/s) in [0, 1] space."""
        if self.deploy_speed_per_s is not None:
            return float(self.deploy_speed_per_s)
        return self.deploy_speed_deg_per_s / max(1e-6, self.full_stroke_deg)

    @property
    def delta_k_max_0(self) -> float:
        """Sea-level additional drag parameter k = 0.5 * rho_0 * Cd * A at u=1.0."""
        return 0.5 * RHO_SEA_LEVEL_KG_M3 * self.brake_cd * self.brake_area_m2


@dataclass
class FlightConfig:
    """Editable flight target, environment, launch rail, and vehicle scaling."""

    target_apogee_ft: float = 800.0
    wind_speed_mps: float = 0.0
    wind_direction_deg: float = 0.0        # 0=+x tailwind, 180=-x headwind, 90/270=crosswind
    launch_rod_tilt_deg: float = 0.0       # Launch rail tilt from vertical (+x plane)
    launch_rod_length_m: float = 1.0
    mass_scale: float = 1.0                # Multiplies burnout mass (e.g. 1.02 = +2% heavier)
    thrust_scale: float = 1.0              # Multiplies motor thrust curve
    air_density_ratio: float = 1.0         # Launch-site rho / 1.225 (elevation/weather)
    launch_alt_msl_m: float = 0.0
    sea_level_pressure_pa: float = ISA_SEA_LEVEL_PRESSURE_PA

    @property
    def target_apogee_m(self) -> float:
        return self.target_apogee_ft * FT_TO_M

    @property
    def wind_x_mps(self) -> float:
        """Horizontal wind component projected into the 2D pitch plane."""
        return self.wind_speed_mps * math.cos(math.radians(self.wind_direction_deg))


@dataclass
class SensorNoiseConfig:
    """Editable BMP581 barometer and BMI088 IMU noise/bias parameters.

    Barometer altitude is ALWAYS computed via the temperature-independent ISA
    formula `h = 44330 * (1 - (P / P0) ** 0.190295)`.
    """

    baro_pressure_std_pa: float = 0.0      # Direct BMP581 pressure RMS noise (Pa); ~2.4 Pa ≈ 0.20 m
    baro_alt_std_m: float = 0.20           # Additional/equivalent altitude RMS noise (m)
    baro_bias_m: float = 0.0               # Constant altitude offset (m)
    pressure_base_pa: float = ISA_SEA_LEVEL_PRESSURE_PA
    temp_base_c: float = 15.0              # Logged for reference only; never used in baro math
    accel_std_mps2: float = 0.15           # BMI088 accel RMS noise (m/s^2)
    accel_bias_mps2: float = 0.0           # Vertical accel bias (m/s^2)
    accel_sat_mps2: float = 156.9064       # +/-16g BMI088 range
    gyro_std_rps: float = 0.005            # BMI088 gyro RMS noise (rad/s)
    gyro_bias_rps: Tuple[float, float, float] = (0.0, 0.0, 0.0)


# Default editable instances — tweak values here to change repo defaults globally
AIRBRAKE_CONFIG = AirbrakeConfig()
FLIGHT_CONFIG = FlightConfig()
SENSOR_NOISE_CONFIG = SensorNoiseConfig()
