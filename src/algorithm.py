"""Pluggable active airbrake control algorithm (SIL & Raspberry Pi Zero).

Exports a SINGLE public function:
    compute_airbrake_cmd(dt, accel_z, gyro, baro_alt_m, config) -> float

Swap or edit this file to experiment with different control laws without
modifying `sim.py`.

Strict SIL separation:
    Imports ONLY Python stdlib and `controller`. Zero NumPy, SciPy, Matplotlib,
    or simulator dependencies, so this module drops straight onto the Pi Zero.
"""

from __future__ import annotations

from typing import Optional, Tuple

try:
    from .controller import AirbrakeController, ControllerConfig
except ImportError:  # pragma: no cover - supports flat deployment on Pi Zero
    from controller import AirbrakeController, ControllerConfig


__all__ = ["compute_airbrake_cmd"]

_controller: Optional[AirbrakeController] = None
_active_config: Optional[ControllerConfig] = None


def _reset(config: Optional[ControllerConfig] = None) -> None:
    """Internal helper used by `sim.py` to clear state between flight runs."""
    global _controller, _active_config
    _active_config = config if config is not None else ControllerConfig()
    _controller = AirbrakeController(_active_config)


def _get_controller(config: Optional[ControllerConfig]) -> AirbrakeController:
    global _controller, _active_config
    if _controller is None:
        _reset(config)
    elif config is not None and config is not _active_config:
        _reset(config)
    assert _controller is not None
    return _controller


def compute_airbrake_cmd(
    dt: float,
    accel_z: float,
    gyro: Tuple[float, float, float],
    baro_alt_m: float,
    config: Optional[ControllerConfig] = None,
) -> float:
    """Compute normalized airbrake deployment command in [0.0, 1.0].

    Args:
        dt: Time step since previous call (seconds).
        accel_z: BMI088 body-axis specific force along +Z (nose) in m/s^2.
        gyro: 3-tuple (gx, gy, gz) body angular rates in rad/s.
        baro_alt_m: Temperature-independent BMP581 altitude in meters.
        config: Optional `ControllerConfig` overriding defaults.

    Returns:
        Normalized servo deployment fraction clamped to [0.0, 1.0].
    """
    ctrl = _get_controller(config)
    cmd = ctrl.update(dt, accel_z, gyro, baro_alt_m)
    if cmd <= 0.0:
        return 0.0
    if cmd >= 1.0:
        return 1.0
    return float(cmd)
