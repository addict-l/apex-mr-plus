#!/usr/bin/env python3
"""Franka Emika Panda 7-DOF FCI Trajectory Validator.

Validates joint trajectories against Franka Emika Panda FCI position, velocity,
acceleration, jerk, continuity, endpoint rest, and workspace geofence bounds.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any


DEFAULT_LIMITS_PATH = Path(__file__).with_name("panda_limits.yaml")


def _resolve_default_limits_path() -> Path:
    if DEFAULT_LIMITS_PATH.exists():
        return DEFAULT_LIMITS_PATH
    try:
        from ament_index_python.packages import get_package_share_directory

        candidate = Path(get_package_share_directory("dualarm_motion_tpg")) / "config" / "panda_limits.yaml"
        if candidate.exists():
            return candidate
    except Exception:
        pass
    return DEFAULT_LIMITS_PATH


def load_limits(path: Path | None = None) -> dict[str, Any]:
    resolved = path if path is not None else _resolve_default_limits_path()
    raw = resolved.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        import yaml  # type: ignore

        data = yaml.safe_load(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid limits config: {resolved}")
        return data


def _is_finite_vec(vec: Any, expected_len: int) -> bool:
    if not isinstance(vec, (list, tuple)) or len(vec) != expected_len:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vec)


def validate_trajectory(
    traj: dict[str, Any],
    limits_cfg: dict[str, Any] | None = None,
    profile_override: str | None = None,
) -> dict[str, Any]:
    """Validate a single Panda 7-DOF trajectory dictionary.

    Expected schema:
    {
      "trajectory_id": "optional_name",
      "arm_id": "left" | "right",
      "profile": "normal" | "first_bringup",   # optional, default "normal"
      "start_q": [7 floats],                   # optional measured joint state
      "points": [
        {"time_from_start": float, "positions": [7 floats],
         "velocities": [7 floats] (optional),
         "accelerations": [7 floats] (optional)}
      ],
      "tcp_positions": [[x, y, z], ...]        # optional world-frame TCP samples
    }
    """
    cfg = limits_cfg if limits_cfg is not None else load_limits()
    dof = int(cfg["dof"])
    hard = cfg["fci_hard_limits"]
    profile_name = profile_override or traj.get("profile") or "normal"
    if profile_name not in cfg["profiles"]:
        return {
            "passed": False,
            "profile": profile_name,
            "violations": [{"code": "UNKNOWN_PROFILE", "message": f"Unknown profile '{profile_name}'"}],
            "metrics": {},
        }

    prof = cfg["profiles"][profile_name]
    geofence = cfg["workspace_geofence_m"]

    q_min = [v + prof["position_margin_rad"] for v in hard["q_min_rad"]]
    q_max = [v - prof["position_margin_rad"] for v in hard["q_max_rad"]]
    dq_lim = [v * prof["vel_scale"] for v in hard["dq_max_rad_s"]]
    ddq_lim = [v * prof["acc_scale"] for v in hard["ddq_max_rad_s2"]]
    dddq_lim = [v * prof["jerk_scale"] for v in hard["dddq_max_rad_s3"]]

    violations: list[dict[str, Any]] = []
    points = traj.get("points")
    if not isinstance(points, list) or len(points) < 2:
        return {
            "passed": False,
            "trajectory_id": traj.get("trajectory_id", ""),
            "profile": profile_name,
            "violations": [{"code": "INSUFFICIENT_POINTS", "message": "Trajectory must have at least 2 points"}],
            "metrics": {},
        }

    times: list[float] = []
    qs: list[list[float]] = []
    declared_vs: list[list[float] | None] = []
    declared_as: list[list[float] | None] = []

    for idx, pt in enumerate(points):
        if not isinstance(pt, dict):
            violations.append({"code": "BAD_POINT", "sample": idx, "message": "Point must be an object"})
            continue
        t = pt.get("time_from_start")
        q = pt.get("positions")
        if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t) or t < 0.0:
            violations.append({"code": "BAD_TIMESTAMP", "sample": idx, "value": t})
            continue
        if not _is_finite_vec(q, dof):
            violations.append({"code": "BAD_POSITIONS", "sample": idx, "message": f"Expected {dof} finite floats"})
            continue
        times.append(float(t))
        qs.append([float(x) for x in q])

        v = pt.get("velocities")
        if v is not None and len(v) > 0:
            if not _is_finite_vec(v, dof):
                violations.append({"code": "BAD_VELOCITIES", "sample": idx})
                declared_vs.append(None)
            else:
                declared_vs.append([float(x) for x in v])
        else:
            declared_vs.append(None)

        a = pt.get("accelerations")
        if a is not None and len(a) > 0:
            if not _is_finite_vec(a, dof):
                violations.append({"code": "BAD_ACCELERATIONS", "sample": idx})
                declared_as.append(None)
            else:
                declared_as.append([float(x) for x in a])
        else:
            declared_as.append(None)

    if violations:
        return {
            "passed": False,
            "trajectory_id": traj.get("trajectory_id", ""),
            "profile": profile_name,
            "violations": violations[:50],
            "metrics": {},
        }

    n = len(times)
    dts: list[float] = []
    for i in range(n - 1):
        dt = times[i + 1] - times[i]
        dts.append(dt)
        if dt <= 0.0:
            violations.append({"code": "NON_MONOTONIC_TIME", "sample": i + 1, "dt": dt})
        elif dt < prof["min_dt_s"]:
            violations.append({"code": "DT_TOO_SMALL", "sample": i + 1, "dt": dt, "min_dt_s": prof["min_dt_s"]})
        elif dt > prof["max_dt_s"] + 1e-9:
            violations.append({"code": "DT_TOO_LARGE", "sample": i + 1, "dt": dt, "max_dt_s": prof["max_dt_s"]})

    # Start continuity check against measured start_q
    if "start_q" in traj and traj["start_q"] is not None:
        sq = traj["start_q"]
        if not _is_finite_vec(sq, dof):
            violations.append({"code": "BAD_START_Q"})
        else:
            for j in range(dof):
                diff = abs(qs[0][j] - float(sq[j]))
                if diff > prof["start_continuity_tol_rad"]:
                    violations.append({
                        "code": "START_DISCONTINUITY",
                        "joint": j + 1,
                        "measured": diff,
                        "limit": prof["start_continuity_tol_rad"],
                    })

    # Position limits + margin tracking
    min_pos_margin = float("inf")
    for i in range(n):
        for j in range(dof):
            lo_margin = qs[i][j] - hard["q_min_rad"][j]
            hi_margin = hard["q_max_rad"][j] - qs[i][j]
            min_pos_margin = min(min_pos_margin, lo_margin, hi_margin)
            if qs[i][j] < q_min[j] or qs[i][j] > q_max[j]:
                violations.append({
                    "code": "POSITION_LIMIT",
                    "sample": i,
                    "time_s": times[i],
                    "joint": j + 1,
                    "measured": qs[i][j],
                    "allowed_range": [q_min[j], q_max[j]],
                })

    # Finite-difference velocities (interval midpoints)
    fd_vs: list[list[float]] = []
    max_vel_ratio = 0.0
    for i in range(n - 1):
        dt = dts[i]
        if dt <= 0.0:
            continue
        v_vec = [(qs[i + 1][j] - qs[i][j]) / dt for j in range(dof)]
        fd_vs.append(v_vec)
        for j in range(dof):
            ratio = abs(v_vec[j]) / dq_lim[j]
            max_vel_ratio = max(max_vel_ratio, ratio)
            if abs(v_vec[j]) > dq_lim[j] + 1e-6:
                violations.append({
                    "code": "VELOCITY_LIMIT",
                    "sample": i,
                    "time_s": times[i],
                    "joint": j + 1,
                    "measured": abs(v_vec[j]),
                    "limit": dq_lim[j],
                })

    # Consistency check if declared velocities exist
    for i in range(n - 1):
        if i >= len(fd_vs):
            break
        v0, v1 = declared_vs[i], declared_vs[i + 1]
        if v0 is not None and v1 is not None:
            for j in range(dof):
                avg_decl = 0.5 * (v0[j] + v1[j])
                if abs(avg_decl - fd_vs[i][j]) > prof["declared_vs_fd_vel_tol_rad_s"]:
                    violations.append({
                        "code": "VELOCITY_INCONSISTENT_WITH_POSITIONS",
                        "sample": i,
                        "joint": j + 1,
                        "declared_avg": avg_decl,
                        "finite_diff": fd_vs[i][j],
                        "tol": prof["declared_vs_fd_vel_tol_rad_s"],
                    })

    # Endpoint rest velocity checks (both finite-difference and declared)
    if fd_vs:
        for label, vec in (("START_VELOCITY", fd_vs[0]), ("END_VELOCITY", fd_vs[-1])):
            for j in range(dof):
                if abs(vec[j]) > prof["endpoint_vel_tol_rad_s"] + 1e-6:
                    violations.append({
                        "code": f"{label}_NONZERO",
                        "joint": j + 1,
                        "measured": abs(vec[j]),
                        "limit": prof["endpoint_vel_tol_rad_s"],
                    })
    for label, vec in (("DECLARED_START_VEL", declared_vs[0]), ("DECLARED_END_VEL", declared_vs[-1])):
        if vec is not None:
            for j in range(dof):
                if abs(vec[j]) > prof["endpoint_vel_tol_rad_s"] + 1e-6:
                    violations.append({
                        "code": f"{label}_NONZERO",
                        "joint": j + 1,
                        "measured": abs(vec[j]),
                        "limit": prof["endpoint_vel_tol_rad_s"],
                    })

    # Finite-difference accelerations
    fd_as: list[list[float]] = []
    acc_dts: list[float] = []
    max_acc_ratio = 0.0
    for i in range(len(fd_vs) - 1):
        dt_avg = 0.5 * (dts[i] + dts[i + 1])
        if dt_avg <= 0.0:
            continue
        acc_dts.append(dt_avg)
        a_vec = [(fd_vs[i + 1][j] - fd_vs[i][j]) / dt_avg for j in range(dof)]
        fd_as.append(a_vec)
        for j in range(dof):
            ratio = abs(a_vec[j]) / ddq_lim[j]
            max_acc_ratio = max(max_acc_ratio, ratio)
            if abs(a_vec[j]) > ddq_lim[j] + 1e-6:
                violations.append({
                    "code": "ACCELERATION_LIMIT",
                    "sample": i + 1,
                    "time_s": times[i + 1],
                    "joint": j + 1,
                    "measured": abs(a_vec[j]),
                    "limit": ddq_lim[j],
                })

    for label, vec in (("DECLARED_START_ACC", declared_as[0]), ("DECLARED_END_ACC", declared_as[-1])):
        if vec is not None:
            for j in range(dof):
                if abs(vec[j]) > prof["endpoint_acc_tol_rad_s2"] + 1e-6:
                    violations.append({
                        "code": f"{label}_NONZERO",
                        "joint": j + 1,
                        "measured": abs(vec[j]),
                        "limit": prof["endpoint_acc_tol_rad_s2"],
                    })

    # Finite-difference jerks (critical for Franka FCI reflex prevention)
    max_jerk_ratio = 0.0
    for i in range(len(fd_as) - 1):
        dt_j = 0.5 * (acc_dts[i] + acc_dts[i + 1])
        if dt_j <= 0.0:
            continue
        for j in range(dof):
            jerk = (fd_as[i + 1][j] - fd_as[i][j]) / dt_j
            ratio = abs(jerk) / dddq_lim[j]
            max_jerk_ratio = max(max_jerk_ratio, ratio)
            if abs(jerk) > dddq_lim[j] + 1e-6:
                violations.append({
                    "code": "JERK_LIMIT",
                    "sample": i + 1,
                    "time_s": times[i + 1],
                    "joint": j + 1,
                    "measured": abs(jerk),
                    "limit": dddq_lim[j],
                })

    # Optional workspace TCP geofence check
    tcp_positions = traj.get("tcp_positions")
    if tcp_positions is not None:
        if not isinstance(tcp_positions, list):
            violations.append({"code": "BAD_TCP_POSITIONS"})
        else:
            for idx, xyz in enumerate(tcp_positions):
                if not _is_finite_vec(xyz, 3):
                    violations.append({"code": "BAD_TCP_XYZ", "sample": idx})
                    continue
                x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
                if not (
                    geofence["x_min"] <= x <= geofence["x_max"]
                    and geofence["y_min"] <= y <= geofence["y_max"]
                    and geofence["z_min"] <= z <= geofence["z_max"]
                ):
                    violations.append({
                        "code": "GEOFENCE_BREACH",
                        "sample": idx,
                        "xyz": [x, y, z],
                        "geofence": geofence,
                    })

    return {
        "passed": len(violations) == 0,
        "trajectory_id": traj.get("trajectory_id", ""),
        "arm_id": traj.get("arm_id", ""),
        "profile": profile_name,
        "sample_count": n,
        "violation_count": len(violations),
        "violations": violations[:50],
        "metrics": {
            "duration_s": round(times[-1] - times[0], 6),
            "min_pos_margin_rad": round(min_pos_margin, 6),
            "max_vel_ratio_of_profile": round(max_vel_ratio, 6),
            "max_acc_ratio_of_profile": round(max_acc_ratio, 6),
            "max_jerk_ratio_of_profile": round(max_jerk_ratio, 6),
        },
    }


def validate_file(path: Path, profile_override: str | None = None) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    limits_cfg = load_limits()
    if isinstance(data, dict) and "trajectories" in data and isinstance(data["trajectories"], list):
        results = [validate_trajectory(t, limits_cfg, profile_override) for t in data["trajectories"]]
        return {
            "file": str(path),
            "passed": len(results) > 0 and all(r["passed"] for r in results),
            "trajectory_count": len(results),
            "results": results,
        }
    res = validate_trajectory(data, limits_cfg, profile_override)
    return {
        "file": str(path),
        "passed": res["passed"],
        "trajectory_count": 1,
        "results": [res],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Franka Panda Gate 3 FCI trajectory validator")
    parser.add_argument("files", nargs="+", type=Path, help="Trajectory JSON file(s) to validate")
    parser.add_argument("--profile", choices=["normal", "first_bringup"], default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    file_reports = [validate_file(p, args.profile) for p in args.files]
    overall = all(r["passed"] for r in file_reports)
    payload = {"passed": overall, "files": file_reports}

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
