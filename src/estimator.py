"""Pure-Python Linear Kalman Filters for vertical flight state estimation.

Designed to run directly on a Raspberry Pi Zero (zero NumPy/SciPy dependency)
while sharing identical math between simulation-in-the-loop (SIL) and flight.

Convention:
    - Altitude `h` is meters above ground level (AGL), positive upward.
    - Velocity `v` is vertical velocity in m/s, positive upward.
    - Accelerometer control input `a_meas_mps2` is *net* world-frame vertical
      acceleration (m/s^2, positive upward, gravity already subtracted):
          a_meas = accel_z_specific_force * cos(tilt) - 9.80665
      Thus on the pad, `a_meas ≈ 0.0`; during boost, `a_meas > 0`; during coast,
      `a_meas < -g` (gravity + aerodynamic drag opposing upward motion).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple


try:
    from .config import get_section as _get_section
except ImportError:  # pragma: no cover - supports flat deployment on Pi Zero
    from config import get_section as _get_section


_EST = _get_section("estimator")


@dataclass
class EstimatorConfig:
    """Noise and gating parameters for the barometer + IMU Kalman filter.

    Defaults are loaded from the `estimator:` section of `config.yaml`.
    """

    baro_noise_std_m: float = float(_EST["baro_noise_std_m"])
    accel_process_std_mps2: float = float(_EST["accel_process_std_mps2"])
    bias_rw_std_mps2_sqrt_s: float = float(_EST["bias_rw_std_mps2_sqrt_s"])
    init_alt_std_m: float = float(_EST["init_alt_std_m"])
    init_vel_std_mps: float = float(_EST["init_vel_std_mps"])
    init_bias_std_mps2: float = float(_EST["init_bias_std_mps2"])
    innovation_gate_sigma: Optional[float] = (
        None if _EST.get("innovation_gate_sigma") is None else float(_EST["innovation_gate_sigma"])
    )
    accel_clamp_mps2: float = float(_EST["accel_clamp_mps2"])


class KalmanFilter3State:
    """3-state Linear Kalman Filter tracking [altitude_m, velocity_mps, accel_bias_mps2].

    Model:
        h_{k+1} = h_k + v_k * dt + 0.5 * (u_k - b_k) * dt^2
        v_{k+1} = v_k + (u_k - b_k) * dt
        b_{k+1} = b_k
        z_k     = h_k + w_k,   w_k ~ N(0, R)
    """

    def __init__(self, config: Optional[EstimatorConfig] = None) -> None:
        self.cfg = config if config is not None else EstimatorConfig()
        self.h: float = 0.0
        self.v: float = 0.0
        self.b: float = 0.0
        # 3x3 covariance matrix stored as explicit floats for speed on Pi Zero
        self._p00 = self.cfg.init_alt_std_m ** 2
        self._p01 = 0.0
        self._p02 = 0.0
        self._p11 = self.cfg.init_vel_std_mps ** 2
        self._p12 = 0.0
        self._p22 = self.cfg.init_bias_std_mps2 ** 2
        self.last_innovation_m: float = 0.0
        self.last_update_accepted: bool = True
        self.rejected_updates: int = 0

    def reset(self, h: float = 0.0, v: float = 0.0, b: float = 0.0) -> None:
        self.h = float(h)
        self.v = float(v)
        self.b = float(b)
        self._p00 = self.cfg.init_alt_std_m ** 2
        self._p01 = 0.0
        self._p02 = 0.0
        self._p11 = self.cfg.init_vel_std_mps ** 2
        self._p12 = 0.0
        self._p22 = self.cfg.init_bias_std_mps2 ** 2
        self.last_innovation_m = 0.0
        self.last_update_accepted = True
        self.rejected_updates = 0

    @property
    def state(self) -> Tuple[float, float, float]:
        """Return (altitude_m, velocity_mps, accel_bias_mps2)."""
        return (self.h, self.v, self.b)

    @property
    def covariance(self) -> Tuple[Tuple[float, float, float], ...]:
        """Return symmetric 3x3 covariance matrix as nested tuples."""
        return (
            (self._p00, self._p01, self._p02),
            (self._p01, self._p11, self._p12),
            (self._p02, self._p12, self._p22),
        )

    def predict(self, dt: float, a_meas_mps2: float) -> Tuple[float, float, float]:
        """Propagate state and covariance forward by `dt` seconds."""
        if not math.isfinite(dt) or dt <= 0.0:
            return self.state
        if not math.isfinite(a_meas_mps2):
            a_meas_mps2 = self.b  # Hold zero net acceleration if IMU sample invalid
        limit = self.cfg.accel_clamp_mps2
        if a_meas_mps2 > limit:
            a_meas_mps2 = limit
        elif a_meas_mps2 < -limit:
            a_meas_mps2 = -limit

        a_net = a_meas_mps2 - self.b
        dt2 = dt * dt
        half_dt2 = 0.5 * dt2

        # State propagation
        self.h += self.v * dt + half_dt2 * a_net
        self.v += a_net * dt
        # self.b unchanged (random walk)

        # Covariance propagation: P' = F * P * F^T + Q
        # F = [[1, dt, -0.5*dt^2],
        #      [0,  1,      -dt ],
        #      [0,  0,        1 ]]
        p00, p01, p02 = self._p00, self._p01, self._p02
        p11, p12, p22 = self._p11, self._p12, self._p22

        # Compute FP rows
        fp00 = p00 + dt * p01 - half_dt2 * p02
        fp01 = p01 + dt * p11 - half_dt2 * p12
        fp02 = p02 + dt * p12 - half_dt2 * p22

        fp11 = p11 - dt * p12
        fp12 = p12 - dt * p22

        # Process noise Q from white accel noise (sigma_a) and bias RW (sigma_b)
        sa2 = self.cfg.accel_process_std_mps2 ** 2
        sb2 = self.cfg.bias_rw_std_mps2_sqrt_s ** 2
        q00 = sa2 * (0.25 * dt2 * dt2)
        q01 = sa2 * (0.5 * dt2 * dt)
        q11 = sa2 * dt2
        q22 = sb2 * dt

        # Symmetric FP * F^T + Q (upper triangle)
        np00 = fp00 + dt * fp01 - half_dt2 * fp02 + q00
        np01 = fp01 - dt * fp02 + q01
        np02 = fp02
        np11 = fp11 - dt * fp12 + q11
        np12 = fp12
        np22 = p22 + q22

        # Enforce positive diagonal
        self._p00 = max(np00, 1e-12)
        self._p01 = np01
        self._p02 = np02
        self._p11 = max(np11, 1e-12)
        self._p12 = np12
        self._p22 = max(np22, 1e-12)

        return self.state

    def update(self, baro_alt_m: float, r_override: Optional[float] = None) -> bool:
        """Fuse scalar barometer altitude measurement (AGL, m).

        Returns True if accepted, False if rejected by finiteness or innovation gate.
        """
        if not math.isfinite(baro_alt_m):
            self.last_update_accepted = False
            self.rejected_updates += 1
            return False

        r = (self.cfg.baro_noise_std_m ** 2) if r_override is None else max(float(r_override), 1e-9)
        y = baro_alt_m - self.h
        s = self._p00 + r
        self.last_innovation_m = y

        gate = self.cfg.innovation_gate_sigma
        if gate is not None and s > 0.0 and (y * y) > (gate * gate * s):
            self.last_update_accepted = False
            self.rejected_updates += 1
            return False

        inv_s = 1.0 / s
        k0 = self._p00 * inv_s
        k1 = self._p01 * inv_s
        k2 = self._p02 * inv_s

        self.h += k0 * y
        self.v += k1 * y
        self.b += k2 * y

        # Joseph-form-equivalent stabilized update for rank-1 H = [1, 0, 0]
        p00, p01, p02 = self._p00, self._p01, self._p02
        p11, p12, p22 = self._p11, self._p12, self._p22
        omk0 = 1.0 - k0

        self._p00 = max(omk0 * omk0 * p00 + k0 * k0 * r, 1e-12)
        self._p01 = omk0 * (p01 - k1 * p00) + k0 * k1 * r
        self._p02 = omk0 * (p02 - k2 * p00) + k0 * k2 * r
        self._p11 = max(p11 - 2.0 * k1 * p01 + k1 * k1 * s, 1e-12)
        self._p12 = p12 - k1 * p02 - k2 * p01 + k1 * k2 * s
        self._p22 = max(p22 - 2.0 * k2 * p02 + k2 * k2 * s, 1e-12)

        self.last_update_accepted = True
        return True

    def step(self, dt: float, a_meas_mps2: float, baro_alt_m: float) -> Tuple[float, float, float]:
        """Convenience predict + update cycle."""
        self.predict(dt, a_meas_mps2)
        self.update(baro_alt_m)
        return self.state


class KalmanFilter2State:
    """2-state Linear Kalman Filter tracking [altitude_m, velocity_mps].

    Simpler alternative to `KalmanFilter3State` when accelerometer bias is
    already calibrated out on the pad.
    """

    def __init__(self, config: Optional[EstimatorConfig] = None) -> None:
        self.cfg = config if config is not None else EstimatorConfig()
        self.h: float = 0.0
        self.v: float = 0.0
        self._p00 = self.cfg.init_alt_std_m ** 2
        self._p01 = 0.0
        self._p11 = self.cfg.init_vel_std_mps ** 2
        self.last_innovation_m: float = 0.0
        self.last_update_accepted: bool = True

    def reset(self, h: float = 0.0, v: float = 0.0) -> None:
        self.h = float(h)
        self.v = float(v)
        self._p00 = self.cfg.init_alt_std_m ** 2
        self._p01 = 0.0
        self._p11 = self.cfg.init_vel_std_mps ** 2
        self.last_innovation_m = 0.0
        self.last_update_accepted = True

    @property
    def state(self) -> Tuple[float, float]:
        return (self.h, self.v)

    def predict(self, dt: float, a_meas_mps2: float) -> Tuple[float, float]:
        if not math.isfinite(dt) or dt <= 0.0:
            return self.state
        if not math.isfinite(a_meas_mps2):
            a_meas_mps2 = 0.0
        limit = self.cfg.accel_clamp_mps2
        a_net = max(-limit, min(limit, a_meas_mps2))

        dt2 = dt * dt
        self.h += self.v * dt + 0.5 * a_net * dt2
        self.v += a_net * dt

        sa2 = self.cfg.accel_process_std_mps2 ** 2
        p00, p01, p11 = self._p00, self._p01, self._p11
        self._p00 = max(p00 + 2.0 * dt * p01 + dt2 * p11 + 0.25 * sa2 * dt2 * dt2, 1e-12)
        self._p01 = p01 + dt * p11 + 0.5 * sa2 * dt2 * dt
        self._p11 = max(p11 + sa2 * dt2, 1e-12)
        return self.state

    def update(self, baro_alt_m: float, r_override: Optional[float] = None) -> bool:
        if not math.isfinite(baro_alt_m):
            self.last_update_accepted = False
            return False
        r = (self.cfg.baro_noise_std_m ** 2) if r_override is None else max(float(r_override), 1e-9)
        y = baro_alt_m - self.h
        s = self._p00 + r
        self.last_innovation_m = y

        gate = self.cfg.innovation_gate_sigma
        if gate is not None and s > 0.0 and (y * y) > (gate * gate * s):
            self.last_update_accepted = False
            return False

        inv_s = 1.0 / s
        k0 = self._p00 * inv_s
        k1 = self._p01 * inv_s
        self.h += k0 * y
        self.v += k1 * y

        omk0 = 1.0 - k0
        p00, p01, p11 = self._p00, self._p01, self._p11
        self._p00 = max(omk0 * omk0 * p00 + k0 * k0 * r, 1e-12)
        self._p01 = omk0 * (p01 - k1 * p00) + k0 * k1 * r
        self._p11 = max(p11 - 2.0 * k1 * p01 + k1 * k1 * s, 1e-12)
        self.last_update_accepted = True
        return True

    def step(self, dt: float, a_meas_mps2: float, baro_alt_m: float) -> Tuple[float, float]:
        self.predict(dt, a_meas_mps2)
        self.update(baro_alt_m)
        return self.state
