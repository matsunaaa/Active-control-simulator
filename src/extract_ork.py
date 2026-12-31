"""Extract motor thrust curve and reference flight data from Guided Rocket.ork.

OpenRocket `.ork` files are ZIP archives containing an XML file (`rocket.ork`).
This script parses the default simulation branch and exports:
  - data/f32t_thrust_curve.csv  (time_s, thrust_n, mass_kg, motor_mass_kg)
  - data/openrocket_ref_flight.csv  (full ascent & key columns for validation)
  - data/vehicle_baseline.json  (baseline geometry, mass, aero, and sim summary)
"""

from __future__ import annotations

import csv
import json
import math
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


DEFAULT_ORK = Path(__file__).resolve().parent.parent / "Guided Rocket.ork"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def parse_ork(ork_path: Path = DEFAULT_ORK) -> dict:
    with zipfile.ZipFile(ork_path, "r") as zf:
        xml_name = zf.namelist()[0]
        xml_bytes = zf.read(xml_name)

    root = ET.fromstring(xml_bytes)
    sim = root.find(".//simulation")
    if sim is None:
        raise ValueError(f"No <simulation> found in {ork_path}")

    branch = sim.find(".//databranch")
    if branch is None:
        raise ValueError(f"No <databranch> found in {ork_path}")

    fd = sim.find("flightdata")
    fd_attrib = fd.attrib if fd is not None else {}

    cols = branch.attrib["types"].split(",")
    idx = {name: i for i, name in enumerate(cols)}

    rows: list[list[float]] = []
    for dp in branch.findall("datapoint"):
        if not dp.text:
            continue
        vals = [float(x) if x != "NaN" else float("nan") for x in dp.text.split(",")]
        rows.append(vals)

    events = [
        {"time_s": float(ev.attrib["time"]), "type": ev.attrib["type"]}
        for ev in branch.findall("event")
        if "time" in ev.attrib and "type" in ev.attrib
    ]

    # Identify key events
    burnout_t = next((e["time_s"] for e in events if e["type"] == "burnout"), None)
    apogee_t = next((e["time_s"] for e in events if e["type"] == "apogee"), None)
    liftoff_t = next((e["time_s"] for e in events if e["type"] == "liftoff"), 0.0)
    proxy_deploy_t = next(
        (e["time_s"] for e in events if e["type"] == "recoverydevicedeployment"),
        None,
    )

    # Extract closed-airframe drag statistics (after launch rod, before proxy chute)
    t_col = [r[idx["Time"]] for r in rows]
    cd_col = [r[idx["Drag coefficient"]] for r in rows]
    rho_col = [r[idx["Air density"]] for r in rows]
    area_0 = rows[0][idx["Reference area"]]
    rho_0 = rows[0][idx["Air density"]]

    closed_cds = [
        cd
        for t, cd in zip(t_col, cd_col)
        if 0.4 <= t < (proxy_deploy_t - 0.01 if proxy_deploy_t else apogee_t or 999.0)
        and not math.isnan(cd)
    ]
    closed_cds.sort()
    cd_closed_med = closed_cds[len(closed_cds) // 2]
    k_closed_0 = 0.5 * rho_0 * cd_closed_med * area_0

    # Proxy airbrake chute inside Guided Rocket.ork (58 mm diameter, Cd = 1.2)
    brake_cd = 1.2
    brake_diam_m = 0.058
    for chute in root.iter("parachute"):
        if chute.findtext("name") == "Parachute":
            brake_cd = float(chute.findtext("cd", "1.2"))
            brake_diam_m = float(chute.findtext("diameter", "0.058"))
            break
    brake_area_m2 = math.pi * (0.5 * brake_diam_m) ** 2
    delta_k_max_0 = 0.5 * rho_0 * brake_cd * brake_area_m2

    motor_elem = root.find(".//motor")
    motor_info = {
        "manufacturer": motor_elem.findtext("manufacturer") if motor_elem is not None else "AeroTech",
        "designation": motor_elem.findtext("designation") if motor_elem is not None else "F32T",
        "delay_s": float(motor_elem.findtext("delay", "8.0")) if motor_elem is not None else 8.0,
        "diameter_m": float(motor_elem.findtext("diameter", "0.024")) if motor_elem is not None else 0.024,
        "length_m": float(motor_elem.findtext("length", "0.095")) if motor_elem is not None else 0.095,
    }

    # Burnout index
    burnout_idx = min(range(len(t_col)), key=lambda i: abs(t_col[i] - (burnout_t or 2.064)))
    apogee_idx = max(range(len(rows)), key=lambda i: rows[i][idx["Altitude"]])

    baseline = {
        "source_file": ork_path.name,
        "simulation_name": sim.findtext("name"),
        "motor": motor_info,
        "loaded_mass_kg": rows[0][idx["Mass"]],
        "burnout_mass_kg": rows[burnout_idx][idx["Mass"]],
        "motor_init_mass_kg": rows[0][idx["Motor mass"]],
        "motor_spent_mass_kg": rows[burnout_idx][idx["Motor mass"]],
        "dry_mass_no_motor_kg": round(rows[burnout_idx][idx["Mass"]] - rows[burnout_idx][idx["Motor mass"]], 4),
        "ref_area_m2": area_0,
        "ref_diameter_m": round(math.sqrt(4.0 * area_0 / math.pi), 5),
        "launch_rod_length_m": float(sim.findtext("conditions/launchrodlength", "1.0")),
        "rho_0_kg_m3": rho_0,
        "cd_closed_median": cd_closed_med,
        "k_closed_0_kg_m": round(k_closed_0, 7),
        "proxy_brake_cd": brake_cd,
        "proxy_brake_diameter_m": brake_diam_m,
        "proxy_brake_area_m2": round(brake_area_m2, 7),
        "delta_k_max_0_kg_m": round(delta_k_max_0, 7),
        "k_open_0_kg_m": round(k_closed_0 + delta_k_max_0, 7),
        "proxy_brake_deploy_time_s": proxy_deploy_t,
        "cg_burnout_m": rows[burnout_idx][idx["CG location"]],
        "cp_burnout_m": rows[burnout_idx][idx["CP location"]],
        "stability_calibers_burnout": rows[burnout_idx][idx["Stability margin calibers"]],
        "events": {
            "liftoff_s": liftoff_t,
            "burnout_s": burnout_t,
            "apogee_s": apogee_t,
        },
        "reference_metrics": {
            "max_altitude_m": float(fd_attrib.get("maxaltitude", rows[apogee_idx][idx["Altitude"]])),
            "max_velocity_mps": float(fd_attrib.get("maxvelocity", max(r[idx["Vertical velocity"]] for r in rows))),
            "max_accel_mps2": float(fd_attrib.get("maxacceleration", max(r[idx["Vertical acceleration"]] for r in rows))),
            "max_mach": float(fd_attrib.get("maxmach", max(r[idx["Mach number"]] for r in rows))),
            "time_to_apogee_s": float(fd_attrib.get("timetoapogee", t_col[apogee_idx])),
            "optimum_altitude_m": float(branch.attrib.get("optimumAltitude", 0.0)),
        },
    }

    return {
        "cols": cols,
        "idx": idx,
        "rows": rows,
        "events": events,
        "baseline": baseline,
    }


def export_all(ork_path: Path = DEFAULT_ORK, data_dir: Path = DATA_DIR) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    parsed = parse_ork(ork_path)
    idx = parsed["idx"]
    rows = parsed["rows"]
    baseline = parsed["baseline"]
    burnout_s = baseline["events"]["burnout_s"] or 2.064
    apogee_s = baseline["events"]["apogee_s"] or 7.457

    # 1) Thrust curve through burnout (+ one zero anchor point)
    thrust_path = data_dir / "f32t_thrust_curve.csv"
    with thrust_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "thrust_n", "mass_kg", "motor_mass_kg"])
        wrote_zero = False
        for r in rows:
            t = r[idx["Time"]]
            T = r[idx["Thrust"]]
            m = r[idx["Mass"]]
            mm = r[idx["Motor mass"]]
            if t <= burnout_s + 0.05:
                w.writerow([f"{t:.4f}", f"{max(0.0, T):.4f}", f"{m:.5f}", f"{mm:.5f}"])
                if t >= burnout_s and T <= 0.0:
                    wrote_zero = True
        if not wrote_zero:
            w.writerow([f"{burnout_s + 0.01:.4f}", "0.0000", f"{baseline['burnout_mass_kg']:.5f}", f"{baseline['motor_spent_mass_kg']:.5f}"])

    # 2) Reference ascent trajectory from OpenRocket (for simulator validation)
    ref_path = data_dir / "openrocket_ref_flight.csv"
    with ref_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "time_s", "altitude_m", "vz_mps", "az_mps2",
            "mass_kg", "thrust_n", "drag_n", "cd", "rho_kg_m3", "zenith_rad",
        ])
        for r in rows:
            t = r[idx["Time"]]
            if t <= apogee_s + 1.0:
                w.writerow([
                    f"{t:.4f}",
                    f"{r[idx['Altitude']]:.4f}",
                    f"{r[idx['Vertical velocity']]:.4f}",
                    f"{r[idx['Vertical acceleration']]:.4f}",
                    f"{r[idx['Mass']]:.5f}",
                    f"{r[idx['Thrust']]:.4f}",
                    f"{r[idx['Drag force']]:.4f}",
                    f"{r[idx['Drag coefficient']]:.5f}",
                    f"{r[idx['Air density']]:.5f}",
                    f"{r[idx['Vertical orientation (zenith)']]:.5f}",
                ])

    # 3) Baseline vehicle JSON
    baseline_path = data_dir / "vehicle_baseline.json"
    with baseline_path.open("w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)

    return baseline


if __name__ == "__main__":
    info = export_all()
    print(f"Exported OpenRocket baseline for '{info['simulation_name']}' ({info['motor']['manufacturer']} {info['motor']['designation']}):")
    print(f"  Loaded mass:      {info['loaded_mass_kg']:.4f} kg  |  Burnout mass: {info['burnout_mass_kg']:.4f} kg  |  Dry (no motor): {info['dry_mass_no_motor_kg']:.4f} kg")
    print(f"  k_closed_0:       {info['k_closed_0_kg_m']:.6f} kg/m  (Cd_med={info['cd_closed_median']:.4f}, A_ref={info['ref_area_m2']:.5f} m^2)")
    print(f"  delta_k_max_0:    {info['delta_k_max_0_kg_m']:.6f} kg/m  (proxy d={info['proxy_brake_diameter_m']*1000:.1f} mm, Cd={info['proxy_brake_cd']:.2f})")
    print(f"  OR max altitude:  {info['reference_metrics']['max_altitude_m']:.2f} m ({info['reference_metrics']['max_altitude_m']/0.3048:.2f} ft) at {info['reference_metrics']['time_to_apogee_s']:.3f} s")
