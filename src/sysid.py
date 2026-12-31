"""System identification for passive Launch 1 flight CSV logs.

Expected CSV schema (from AGENTS.md):
    timestamp_ms, pressure_pa, temp_c, baro_alt_m,
    accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z

Outputs:
    - Pad baseline & sensor noise std devs (BMP581 altitude/pressure, BMI088 IMU)
    - Automatically detected flight phases (liftoff, burnout, apogee)
    - Sea-level normalized aerodynamic drag parameter k_0 = 0.5 * rho_0 * Cd * A
      and effective Cd (primary: RK4 trajectory least-squares; cross-check: direct
      accelerometer deceleration fit)
    - Optional JSON export for direct use by `sim.py` and `controller.py`

CLI usage:
    python -m src.sysid data/synthetic_launch1.csv --out data/calibrated_params.json --plot
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from .config import (
    ISA_BARO_EXPONENT,
    ISA_BARO_SCALE_M,
    ISA_SEA_LEVEL_PRESSURE_PA,
    RHO_SEA_LEVEL_KG_M3,
)
from .controller import G0, isa_density_ratio


R_DRY_AIR = 287.058
RHO_SEA_LEVEL = RHO_SEA_LEVEL_KG_M3

REQUIRED_COLUMNS = (
    "timestamp_ms", "pressure_pa", "temp_c", "baro_alt_m",
    "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z",
)


@dataclass
class PadNoiseStats:
    n_samples: int
    duration_s: float
    baro_alt_mean_m: float
    baro_alt_std_m: float
    pressure_mean_pa: float
    pressure_std_pa: float
    temp_mean_c: float
    rho_pad_kg_m3: float
    accel_x_std_mps2: float
    accel_y_std_mps2: float
    accel_z_mean_mps2: float
    accel_z_std_mps2: float
    accel_z_bias_mps2: float
    gyro_x_std_rps: float
    gyro_y_std_rps: float
    gyro_z_std_rps: float
    gyro_bias_rps: Tuple[float, float, float]


@dataclass
class SysIdResult:
    source_csv: str
    burnout_mass_kg: float
    ref_area_m2: float
    liftoff_time_s: float
    burnout_time_s: float
    apogee_time_s: float
    coast_slice_s: Tuple[float, float]
    apogee_alt_agl_m: float
    k_0_kg_m: float                 # Sea-level normalized 0.5*1.225*Cd*A
    k_0_se_kg_m: float              # Approximate 1-sigma standard error
    k_pad_kg_m: float               # At launch-pad air density
    cd_eff: float                   # Effective Cd using ref_area_m2
    k_0_accel_check_kg_m: float     # Independent cross-check from coast accel_z
    traj_rmse_alt_m: float
    fit_h0_m: float
    fit_v0_mps: float
    pad_stats: PadNoiseStats

    def to_dict(self) -> dict:
        return asdict(self)


def load_flight_csv(csv_path: Path) -> Dict[str, np.ndarray]:
    """Load flight CSV log matching AGENTS.md schema."""
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {csv_path}")
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")
        cols: Dict[str, list] = {c: [] for c in REQUIRED_COLUMNS}
        for row in reader:
            for c in REQUIRED_COLUMNS:
                cols[c].append(float(row[c]))
    data = {c: np.array(v, dtype=float) for c, v in cols.items()}
    data["time_s"] = (data["timestamp_ms"] - data["timestamp_ms"][0]) / 1000.0
    if len(data["time_s"]) < 20:
        raise ValueError(f"Too few rows ({len(data['time_s'])}) in {csv_path}")
    return data


def _smooth(x: np.ndarray, window: int = 9) -> np.ndarray:
    if window <= 1 or len(x) < window:
        return x.copy()
    w = window if window % 2 == 1 else window + 1
    kernel = np.ones(w, dtype=float) / w
    padded = np.pad(x, (w // 2, w // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def detect_phases(
    time_s: np.ndarray,
    baro_alt_m: np.ndarray,
    accel_z: np.ndarray,
    liftoff_accel_mps2: float = 25.0,
    burnout_accel_mps2: float = 2.0,
    min_burn_s: float = 1.0,
    pad_margin_s: float = 0.20,
) -> Tuple[int, int, int, int]:
    """Return indices (pad_end_idx, liftoff_idx, burnout_idx, apogee_idx)."""
    az_s = _smooth(accel_z, 5)
    alt_s = _smooth(baro_alt_m, 11)

    # Liftoff: first sustained accel above threshold
    above = np.where(az_s > liftoff_accel_mps2)[0]
    if len(above) == 0:
        # Fallback to altitude rise
        alt_base = np.median(alt_s[: max(10, len(alt_s) // 10)])
        above = np.where(alt_s - alt_base > 5.0)[0]
    if len(above) == 0:
        raise ValueError("Could not detect liftoff in flight log.")
    liftoff_idx = int(above[0])

    # Pad window ends slightly before liftoff
    t_pad_end = time_s[liftoff_idx] - pad_margin_s
    pad_end_idx = int(np.searchsorted(time_s, max(time_s[0], t_pad_end)))
    pad_end_idx = max(10, min(pad_end_idx, liftoff_idx))

    # Burnout: first time after min_burn_s where smoothed accel_z drops below threshold
    burn_search = np.where(
        (time_s >= time_s[liftoff_idx] + min_burn_s) & (az_s < burnout_accel_mps2)
    )[0]
    if len(burn_search) == 0:
        raise ValueError("Could not detect motor burnout in flight log.")
    burnout_idx = int(burn_search[0])

    # Apogee: peak smoothed altitude after burnout
    post_burn = alt_s[burnout_idx:]
    apogee_idx = burnout_idx + int(np.argmax(post_burn))

    return pad_end_idx, liftoff_idx, burnout_idx, apogee_idx


def pressure_array_to_alt_isa(
    pressure_pa: np.ndarray,
    p0_pa: float = ISA_SEA_LEVEL_PRESSURE_PA,
) -> np.ndarray:
    """Compute altitude (m) strictly via temperature-independent ISA pressure ratio.

    h = 44330 * (1 - (P / P0) ** 0.190295)
    """
    ratio = np.maximum(1e-6, pressure_pa / p0_pa)
    return ISA_BARO_SCALE_M * (1.0 - np.power(ratio, ISA_BARO_EXPONENT))


def compute_pad_noise(
    data: Dict[str, np.ndarray],
    pad_end_idx: int,
    alt_isa_m: Optional[np.ndarray] = None,
) -> PadNoiseStats:
    """Measure sensor baseline and noise standard deviations on the pad."""
    sl = slice(0, pad_end_idx)
    p_mean = float(np.mean(data["pressure_pa"][sl]))
    t_mean_c = float(np.mean(data["temp_c"][sl]))
    rho_pad = p_mean / (R_DRY_AIR * max(180.0, t_mean_c + 273.15))
    az_mean = float(np.mean(data["accel_z"][sl]))
    alt_series = alt_isa_m if alt_isa_m is not None else pressure_array_to_alt_isa(data["pressure_pa"])
    return PadNoiseStats(
        n_samples=int(pad_end_idx),
        duration_s=float(data["time_s"][pad_end_idx - 1] - data["time_s"][0]),
        baro_alt_mean_m=float(np.mean(alt_series[sl])),
        baro_alt_std_m=float(np.std(alt_series[sl], ddof=1)),
        pressure_mean_pa=p_mean,
        pressure_std_pa=float(np.std(data["pressure_pa"][sl], ddof=1)),
        temp_mean_c=t_mean_c,
        rho_pad_kg_m3=rho_pad,
        accel_x_std_mps2=float(np.std(data["accel_x"][sl], ddof=1)),
        accel_y_std_mps2=float(np.std(data["accel_y"][sl], ddof=1)),
        accel_z_mean_mps2=az_mean,
        accel_z_std_mps2=float(np.std(data["accel_z"][sl], ddof=1)),
        accel_z_bias_mps2=az_mean - G0,
        gyro_x_std_rps=float(np.std(data["gyro_x"][sl], ddof=1)),
        gyro_y_std_rps=float(np.std(data["gyro_y"][sl], ddof=1)),
        gyro_z_std_rps=float(np.std(data["gyro_z"][sl], ddof=1)),
        gyro_bias_rps=(
            float(np.mean(data["gyro_x"][sl])),
            float(np.mean(data["gyro_y"][sl])),
            float(np.mean(data["gyro_z"][sl])),
        ),
    )


def _integrate_coast_rk4(
    t: np.ndarray,
    h0: float,
    v0: float,
    k_0: float,
    mass_kg: float,
    rho_ratio_ref: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate 1D vertical coast trajectory at timestamps `t`."""
    n = len(t)
    h = np.empty(n, dtype=float)
    v = np.empty(n, dtype=float)
    h[0] = h0
    v[0] = v0

    def acc(hv: float, vv: float) -> float:
        rho_r = rho_ratio_ref * isa_density_ratio(hv)
        k_eff = k_0 * rho_r
        return -G0 - (k_eff / mass_kg) * vv * abs(vv)

    for i in range(n - 1):
        dt = float(t[i + 1] - t[i])
        hi, vi = float(h[i]), float(v[i])
        k1h, k1v = vi, acc(hi, vi)
        k2h, k2v = vi + 0.5 * dt * k1v, acc(hi + 0.5 * dt * k1h, vi + 0.5 * dt * k1v)
        k3h, k3v = vi + 0.5 * dt * k2v, acc(hi + 0.5 * dt * k2h, vi + 0.5 * dt * k2v)
        k4h, k4v = vi + dt * k3v, acc(hi + dt * k3h, vi + dt * k3v)
        h[i + 1] = hi + (dt / 6.0) * (k1h + 2.0 * k2h + 2.0 * k3h + k4h)
        v[i + 1] = vi + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return h, v


def identify_flight(
    csv_path: Path,
    burnout_mass_kg: float = 0.617,
    ref_area_m2: float = 0.008,
    coast_start_margin_s: float = 0.20,
    coast_end_margin_s: float = 0.30,
    p0_pa: float = ISA_SEA_LEVEL_PRESSURE_PA,
) -> Tuple[SysIdResult, Dict[str, np.ndarray]]:
    """Run full system identification on a passive flight CSV log.

    Barometer altitude is always computed strictly from `pressure_pa` via the
    temperature-independent ISA formula `h = 44330 * (1 - (P / P0) ** 0.190295)`.
    """
    data = load_flight_csv(csv_path)
    t = data["time_s"]
    alt = pressure_array_to_alt_isa(data["pressure_pa"], p0_pa=p0_pa)
    az = data["accel_z"]

    pad_end_idx, liftoff_idx, burnout_idx, apogee_idx = detect_phases(t, alt, az)
    pad_stats = compute_pad_noise(data, pad_end_idx, alt_isa_m=alt)
    alt_agl = alt - pad_stats.baro_alt_mean_m
    rho_ratio_ref = pad_stats.rho_pad_kg_m3 / RHO_SEA_LEVEL

    # Slice clean coast window (exclude motor tail-off & apogee/ejection transient)
    t_coast_start = t[burnout_idx] + coast_start_margin_s
    t_coast_end = t[apogee_idx] - coast_end_margin_s
    mask = (t >= t_coast_start) & (t <= t_coast_end)
    if np.count_nonzero(mask) < 20:
        raise ValueError("Coast window too short after applying margins.")

    tc = t[mask]
    hc = alt_agl[mask]
    azc = az[mask] - pad_stats.accel_z_bias_mps2

    # Initial guess for (h0, v0, k_0)
    h0_init = float(np.mean(hc[: min(5, len(hc))]))
    dt_init = float(tc[min(10, len(tc) - 1)] - tc[0])
    v0_init = float((np.mean(hc[min(10, len(hc) - 1) : min(15, len(hc))]) - h0_init) / max(dt_init, 0.05))
    k0_init = 0.001

    def residuals(params: np.ndarray) -> np.ndarray:
        h0, v0, k0 = params
        h_sim, _ = _integrate_coast_rk4(tc, h0, v0, k0, burnout_mass_kg, rho_ratio_ref)
        return h_sim - hc

    sol = least_squares(
        residuals,
        x0=np.array([h0_init, max(10.0, v0_init), k0_init], dtype=float),
        bounds=([-20.0, 0.0, 1e-5], [300.0, 200.0, 0.05]),
    )
    h0_fit, v0_fit, k0_fit = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]))
    h_fit, v_fit = _integrate_coast_rk4(tc, h0_fit, v0_fit, k0_fit, burnout_mass_kg, rho_ratio_ref)
    resid = h_fit - hc
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    # Approximate 1-sigma standard error on k_0 from Jacobian
    dof = max(1, len(resid) - 3)
    s2 = float(np.sum(resid ** 2)) / dof
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
        k0_se = float(math.sqrt(max(0.0, cov[2, 2])))
    except np.linalg.LinAlgError:
        k0_se = float("nan")

    # Cross-check: direct drag fit from coast accelerometer specific force
    # During coast, D = -accel_z * m = k_0 * rho_ratio * v^2
    hi_q = v_fit > 18.0
    if np.count_nonzero(hi_q) >= 10:
        rho_c = rho_ratio_ref * np.array([isa_density_ratio(float(hv)) for hv in h_fit[hi_q]])
        x_q = rho_c * (v_fit[hi_q] ** 2)
        d_meas = -azc[hi_q] * burnout_mass_kg
        k0_accel_check = float(np.dot(x_q, d_meas) / max(1e-9, np.dot(x_q, x_q)))
    else:
        k0_accel_check = float("nan")

    k_pad = k0_fit * rho_ratio_ref
    cd_eff = k0_fit / (0.5 * RHO_SEA_LEVEL * ref_area_m2)
    apogee_agl = float(np.max(_smooth(alt_agl[burnout_idx : min(len(alt_agl), apogee_idx + 15)], 7)))

    res = SysIdResult(
        source_csv=str(csv_path),
        burnout_mass_kg=burnout_mass_kg,
        ref_area_m2=ref_area_m2,
        liftoff_time_s=float(t[liftoff_idx]),
        burnout_time_s=float(t[burnout_idx]),
        apogee_time_s=float(t[apogee_idx]),
        coast_slice_s=(float(tc[0]), float(tc[-1])),
        apogee_alt_agl_m=apogee_agl,
        k_0_kg_m=k0_fit,
        k_0_se_kg_m=k0_se,
        k_pad_kg_m=k_pad,
        cd_eff=cd_eff,
        k_0_accel_check_kg_m=k0_accel_check,
        traj_rmse_alt_m=rmse,
        fit_h0_m=h0_fit,
        fit_v0_mps=v0_fit,
        pad_stats=pad_stats,
    )
    diag = {
        "time_s": t,
        "alt_agl_m": alt_agl,
        "coast_t": tc,
        "coast_h_meas": hc,
        "coast_h_fit": h_fit,
        "coast_v_fit": v_fit,
        "coast_resid": resid,
    }
    return res, diag


def _plot_sysid(res: SysIdResult, diag: Dict[str, np.ndarray], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    fig.suptitle(f"Launch 1 System ID — k0 = {res.k_0_kg_m:.6f} kg/m (Cd_eff = {res.cd_eff:.3f})", fontsize=12)

    ax = axes[0]
    ax.plot(diag["coast_t"], diag["coast_h_meas"], ".", ms=2.5, alpha=0.55, color="#1f77b4", label="Baro AGL (coast slice)")
    ax.plot(diag["coast_t"], diag["coast_h_fit"], "-", lw=2.0, color="#d62728", label="RK4 Drag Fit")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Altitude AGL (m)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(diag["coast_t"], diag["coast_resid"], "-", lw=1.2, color="#2ca02c")
    ax.axhline(0.0, color="#333", ls="--", lw=1)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Altitude Residual (m)")
    ax.set_title(f"Fit RMSE = {res.traj_rmse_alt_m:.3f} m  |  Baro pad std = {res.pad_stats.baro_alt_std_m:.3f} m")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Passive Launch 1 Flight System Identification")
    parser.add_argument("csv_path", type=Path, help="Path to passive flight CSV log")
    parser.add_argument("--mass-kg", type=float, default=0.617, help="Burnout mass (rocket + spent casing)")
    parser.add_argument("--ref-area-m2", type=float, default=0.008, help="Reference area (m^2)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON path to save calibrated parameters")
    parser.add_argument("--plot", action="store_true", help="Save fit diagnostic plot to plots/sysid_fit.png")
    args = parser.parse_args()

    res, diag = identify_flight(args.csv_path, burnout_mass_kg=args.mass_kg, ref_area_m2=args.ref_area_m2)
    p = res.pad_stats
    print(f"=== System Identification: {args.csv_path} ===")
    print(f"  Phases (s): liftoff={res.liftoff_time_s:.2f}, burnout={res.burnout_time_s:.2f}, apogee={res.apogee_time_s:.2f}")
    print(f"  Coast fit slice: {res.coast_slice_s[0]:.2f}s to {res.coast_slice_s[1]:.2f}s  |  apogee AGL={res.apogee_alt_agl_m:.2f} m ({res.apogee_alt_agl_m/0.3048:.2f} ft)")
    print(f"  k_0 (sea level):   {res.k_0_kg_m:.6f} ± {res.k_0_se_kg_m:.6f} kg/m  (Cd_eff={res.cd_eff:.4f} on A={res.ref_area_m2:.5f} m^2)")
    print(f"  k_0 (accel check): {res.k_0_accel_check_kg_m:.6f} kg/m")
    print(f"  Traj fit RMSE:     {res.traj_rmse_alt_m:.3f} m")
    print(f"  Pad noise ({p.n_samples} samples, {p.duration_s:.2f} s):")
    print(f"    baro_alt_std={p.baro_alt_std_m:.3f} m  |  accel_z_std={p.accel_z_std_mps2:.3f} m/s^2 (bias={p.accel_z_bias_mps2:+.3f})")
    print(f"    gyro_std=({p.gyro_x_std_rps:.4f}, {p.gyro_y_std_rps:.4f}, {p.gyro_z_std_rps:.4f}) rad/s  |  rho_pad={p.rho_pad_kg_m3:.4f} kg/m^3")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            json.dump(res.to_dict(), f, indent=2)
        print(f"Saved calibrated parameters: {args.out}")

    if args.plot:
        out_plot = Path(__file__).resolve().parent.parent / "plots" / "sysid_fit.png"
        _plot_sysid(res, diag, out_plot)
        print(f"Saved plot: {out_plot}")


if __name__ == "__main__":
    main()
