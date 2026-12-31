"""Pure-Python YAML configuration loader and ISA barometer math.

All tunable numbers live in `config.yaml` at the repository root with inline
comments explaining units. This module loads `config.yaml` using ONLY the
Python standard library (no PyYAML required), so it drops straight onto the
onboard Raspberry Pi Zero alongside `algorithm.py`, `controller.py`, and
`estimator.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Standard ISA barometer constants (temperature-independent formula)
#   h = 44330 * (1 - (P / P0) ** 0.190295)
ISA_BARO_SCALE_M = 44330.0
ISA_BARO_EXPONENT = 0.190295
ISA_SEA_LEVEL_PRESSURE_PA = 101325.0
RHO_SEA_LEVEL_KG_M3 = 1.225
FT_TO_M = 0.3048


def _find_default_config_path() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here.parent / "config.yaml", here / "config.yaml", Path.cwd() / "config.yaml"):
        if candidate.is_file():
            return candidate
    return here.parent / "config.yaml"


DEFAULT_CONFIG_PATH = _find_default_config_path()


def _strip_yaml_comment(line: str) -> str:
    """Remove trailing `# ...` comment outside quotes."""
    in_single = False
    in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
    return line.rstrip()


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a YAML scalar or inline `[a, b, c]` sequence using stdlib only."""
    val = raw.strip()
    if val == "" or val.lower() in ("null", "none", "~"):
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in inner.split(",")]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        if any(c in val for c in (".", "e", "E")):
            return float(val)
        return int(val)
    except ValueError:
        return val


def load_yaml_config(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Parse a nested `section -> key: value` YAML file with stdlib only."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    root: Dict[str, Dict[str, Any]] = {}
    current_section: Optional[str] = None

    for lineno, raw_line in enumerate(cfg_path.read_text(encoding="utf-8").splitlines(), start=1):
        clean = _strip_yaml_comment(raw_line)
        if not clean.strip():
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        stripped = clean.strip()
        if ":" not in stripped:
            raise ValueError(f"Invalid YAML syntax at {cfg_path}:{lineno}: {raw_line!r}")
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        if indent == 0:
            if rest == "":
                root.setdefault(key, {})
                current_section = key
            else:
                root[key] = _parse_yaml_scalar(rest)  # type: ignore[assignment]
                current_section = None
        else:
            if current_section is None:
                raise ValueError(f"Unexpected indented key at {cfg_path}:{lineno}: {raw_line!r}")
            root[current_section][key] = _parse_yaml_scalar(rest)

    return root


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


RAW_CONFIG: Dict[str, Dict[str, Any]] = load_yaml_config()


def _sec(name: str) -> Dict[str, Any]:
    return RAW_CONFIG.get(name, {})


@dataclass
class AirbrakeConfig:
    """Airbrake geometry, drag, and servo actuator parameters (from `config.yaml`)."""

    brake_cd: float = float(_sec("airbrake")["brake_cd"])
    brake_area_m2: float = float(_sec("airbrake")["brake_area_m2"])
    deploy_curve_exponent: float = float(_sec("airbrake")["deploy_curve_exponent"])
    deploy_speed_deg_per_s: float = float(_sec("airbrake")["deploy_speed_deg_per_s"])
    full_stroke_deg: float = float(_sec("airbrake")["full_stroke_deg"])
    deploy_speed_per_s: Optional[float] = (
        None
        if _sec("airbrake").get("deploy_speed_per_s") is None
        else float(_sec("airbrake")["deploy_speed_per_s"])
    )
    servo_latency_s: float = float(_sec("airbrake")["servo_latency_s"])
    servo_deadband: float = float(_sec("airbrake")["servo_deadband"])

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
    """Flight target, environment, launch rail, and vehicle scaling (from `config.yaml`)."""

    target_apogee_ft: float = float(_sec("flight")["target_apogee_ft"])
    wind_speed_mps: float = float(_sec("flight")["wind_speed_mps"])
    wind_direction_deg: float = float(_sec("flight")["wind_direction_deg"])
    launch_rod_tilt_deg: float = float(_sec("flight")["launch_rod_tilt_deg"])
    launch_rod_length_m: float = float(_sec("flight")["launch_rod_length_m"])
    mass_scale: float = float(_sec("flight")["mass_scale"])
    thrust_scale: float = float(_sec("flight")["thrust_scale"])
    air_density_ratio: float = float(_sec("flight")["air_density_ratio"])
    launch_alt_msl_m: float = float(_sec("flight")["launch_alt_msl_m"])
    sea_level_pressure_pa: float = float(_sec("flight")["sea_level_pressure_pa"])

    @property
    def target_apogee_m(self) -> float:
        return self.target_apogee_ft * FT_TO_M

    @property
    def wind_x_mps(self) -> float:
        """Horizontal wind component projected into the 2D pitch plane."""
        return self.wind_speed_mps * math.cos(math.radians(self.wind_direction_deg))


@dataclass
class SensorNoiseConfig:
    """BMP581 barometer and BMI088 IMU noise/bias parameters (from `config.yaml`)."""

    baro_pressure_std_pa: float = float(_sec("sensors")["baro_pressure_std_pa"])
    baro_alt_std_m: float = float(_sec("sensors")["baro_alt_std_m"])
    baro_bias_m: float = float(_sec("sensors")["baro_bias_m"])
    pressure_base_pa: float = float(_sec("sensors")["pressure_base_pa"])
    temp_base_c: float = float(_sec("sensors")["temp_base_c"])
    accel_std_mps2: float = float(_sec("sensors")["accel_std_mps2"])
    accel_bias_mps2: float = float(_sec("sensors")["accel_bias_mps2"])
    accel_sat_mps2: float = float(_sec("sensors")["accel_sat_mps2"])
    gyro_std_rps: float = float(_sec("sensors")["gyro_std_rps"])
    gyro_bias_rps: Tuple[float, float, float] = (
        float(_sec("sensors")["gyro_bias_rps"][0]),
        float(_sec("sensors")["gyro_bias_rps"][1]),
        float(_sec("sensors")["gyro_bias_rps"][2]),
    )


def reload_config(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Reload `config.yaml` (e.g., for testing alternate config files)."""
    global RAW_CONFIG, AIRBRAKE_CONFIG, FLIGHT_CONFIG, SENSOR_NOISE_CONFIG
    RAW_CONFIG = load_yaml_config(path)
    AIRBRAKE_CONFIG = AirbrakeConfig()
    FLIGHT_CONFIG = FlightConfig()
    SENSOR_NOISE_CONFIG = SensorNoiseConfig()
    return RAW_CONFIG


def get_section(name: str) -> Dict[str, Any]:
    """Return a parsed top-level section dict from the loaded `config.yaml`."""
    return dict(RAW_CONFIG.get(name, {}))


# Loaded singleton defaults backed directly by config.yaml
AIRBRAKE_CONFIG = AirbrakeConfig()
FLIGHT_CONFIG = FlightConfig()
SENSOR_NOISE_CONFIG = SensorNoiseConfig()
