"""Verify archived Stage B schedules, sampled replays, native receipts and public videos."""
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "v2"
CASES = ("B1", "B2", "B3")
ARMS = {"A", "B"}
SLOTS = {"L2_f", "L2_b", "R2_f", "R2_b"}
REPLAY_GATES = {
    "passed", "collisions_zero", "unapproved_collisions_zero", "max_bottom_error_le_1e-11",
    "parts_seated_9", "support_zones_4", "arms_home", "attachments_complete",
    "handovers_complete", "withdrawals_complete",
}
SLICED_EDGE = ("m0048_s1::p0000", "m0050_s1::p0000", "type2", "motion_conflict")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_bytes(data, digest, size, label):
    require(len(data) == size and hashlib.sha256(data).hexdigest() == digest,
            f"{label}: archived byte count or SHA-256 differs")


def load_case(case, name, receipt):
    path = DATA / case / name
    if name in ("tpg.json", "replay.json"):
        with gzip.open(str(path) + ".gz", "rb") as stream:
            data = stream.read()
    else:
        data = path.read_bytes()
    record = receipt["source_blobs"][name]
    check_bytes(data, record["sha256"], record["size"], f"{case}/{name}")
    return json.loads(data)


def check_graph(case, tpg, receipt):
    order = {node: index for index, node in enumerate(tpg["topological_order"])}
    schedule = {row["id"]: row for row in tpg["nominal_schedule"]}
    ids = {node["id"] for node in tpg["nodes"]}
    require(ids == set(order) == set(schedule) and
            len(ids) == len(tpg["nodes"]) == len(tpg["nominal_schedule"]) == len(tpg["topological_order"]),
            "node IDs or topological order disagree")
    for node in tpg["nodes"]:
        path = node["q_samples"]
        require(path and path[0] == node["q_start"] and path[-1] == node["q_end"] and
                all(len(q) == 6 and all(map(math.isfinite, q)) for q in path),
                f"{node['id']}: incomplete six-joint path")
    for edge in tpg["edges"]:
        a, b = edge["source"], edge["target"]
        require(order[a] < order[b] and schedule[a]["end"] <= schedule[b]["start"],
                f"{a} -> {b}: dependency violated")
    end = max(row["end"] for row in schedule.values())
    require(end == tpg["nominal_makespan"] and tpg["plan_sha256"] == receipt["plan_sha256"],
            "plan identity or makespan differs")
    require(math.isclose(receipt["base_makespan_s"] - end, receipt["m4_gain_s"], abs_tol=1e-12),
            "Stage B ablation differs")
    if case == "B1":
        require(any(tuple(edge.get(k) for k in ("source", "target", "type", "reason")) == SLICED_EDGE
                    for edge in tpg["edges"]), "B1 slicing edge missing")
    return schedule


def check_replay(replay, validation, schedule, receipt, case):
    require(replay["passed"] and validation["passed"] and replay["validation"] == validation and
            replay["scene_sha256"] == receipt["scene_sha256"] and
            validation["reference_plan_sha256"] == receipt["plan_sha256"], "replay identity or native result differs")
    frames = replay["sample_states"]
    times = [frame["time_s"] for frame in frames]
    gaps = [b - a for a, b in zip(times, times[1:])]
    require(times[0] == 0 and times[-1] == replay["seconds"] == max(r["end"] for r in schedule.values()) and
            len(times) == validation["native_samples"] and min(gaps) > 0 and
            max(gaps) == validation["maximum_time_step_s"], "sample timeline differs")
    recorded = Counter((e["node_id"], e["event"], e["time_s"]) for e in replay["events"])
    scheduled = Counter((node, event, row[field]) for node, row in schedule.items()
                        for event, field in (("start", "start"), ("finish", "end")))
    require(recorded == scheduled, "replay event stream differs from schedule")

    parts = validation["part_positions"]
    require(len(parts) == 9 and validation["collisions"] == validation["unapproved_collisions"] == 0,
            "native seating count or collision result differs")
    errors = []
    for row in parts.values():
        point = [axis[3] for axis in row["observed_bottom"][:3]]
        error = math.dist(point, row["target_bottom_m"])
        require(math.isclose(error, row["position_error_m"], rel_tol=1e-12, abs_tol=1e-18),
                "recorded bottom-position error differs")
        errors.append(error)
    require(max(errors) <= 1e-11 and math.isclose(max(errors), validation["maximum_part_position_error_m"],
                                                 rel_tol=1e-12, abs_tol=1e-18), "seating tolerance exceeded")
    zones = validation["support_zones"]
    require(len(zones) == 4 and {z["slot"] for z in zones} == SLOTS and
            all(z["passed"] and not z["collision"] and z["clearance_m"] >= 0 for z in zones),
            "support-zone audit differs")
    require(set(validation["home_errors_rad"]) == ARMS and max(validation["home_errors_rad"].values()) <= 1e-6 and
            frames[0]["state"]["q"] == frames[-1]["state"]["q"], "return-home check failed")

    owners = {part: None for part in parts}
    transitions = []
    for frame in frames:
        state = frame["state"]
        require(set(state["q"]) == ARMS and all(len(q) == 6 and all(map(math.isfinite, q))
                for q in state["q"].values()) and set(state["parts"]) == set(parts), "invalid state sample")
        for part, row in state["parts"].items():
            current = row["owner"]
            require(current is None or current in ARMS, "unknown owning arm")
            if owners[part] != current:
                transitions.append((part, owners[part], current))
                owners[part] = current
    def changes(events):
        return Counter((e["part"], e["giver"], e["receiver"]) for e in events)

    require(Counter(transitions) == changes(validation["all_attachment_events"]) and not any(owners.values()) and
            len(transitions) == receipt["attachments_expected"], "sampled attachments differ")
    transfers = [t for t in transitions if t[1] and t[2]]
    withdrawals = validation["handover_withdrawals"]
    require(Counter(transfers) == changes(validation["handover_events"]) and
            Counter(x[0] for x in transfers) == Counter(w["part"] for w in withdrawals) and
            len(transfers) == receipt["handovers_expected"] == (4 if case == "B2" else 0) and
            all(w["native"]["ok"] and w["native"]["minimum_distance_m"] > 0 for w in withdrawals),
            "handover or withdrawal records differ")

    gates = receipt["judge_gates"]
    expected = REPLAY_GATES | ({"key_edge_m0048_s1_m0050_s1"} if case == "B1" else set())
    require(set(gates) == expected, "judge gate inventory differs")
    failed = {name for name, passed in gates.items() if not passed}
    require(receipt["judge_ok"] and receipt["stage_b_passed"] and
            receipt["judge_aggregate"] == all(gates.values()) and
            failed == ({"key_edge_m0048_s1_m0050_s1"} if case == "B1" else set()), "judge gates differ")
    return len(frames), len(transfers)


def main():
    receipts = json.loads((DATA / "receipts.json").read_bytes())
    for case in CASES:
        receipt = receipts["cases"][case]
        try:
            graph, replay, validation = (load_case(case, name, receipt)
                                        for name in ("tpg.json", "replay.json", "validation.json"))
            schedule = check_graph(case, graph, receipt)
            frames, transfers = check_replay(replay, validation, schedule, receipt, case)
            print(f"{case}: {len(schedule)} nodes, {len(graph['edges'])} edges, {replay['seconds']:.6f} s, "
                  f"{frames} sampled states, 9 placed, 4 support zones, {transfers} handovers")
        except (KeyError, ValueError, TypeError, OSError) as exc:
            raise ValueError(f"{case}: {exc}") from exc
    require(set(receipts["videos"]) == {"mode-a.mp4", "mode-b.mp4", "handovers.mp4"}, "video inventory differs")
    for filename, video in receipts["videos"].items():
        data = (HERE.parent / "docs" / "media" / filename).read_bytes()
        check_bytes(data, video["sha256"], video["size_bytes"], filename)
        require(abs(video["frame_count"] / video["fps"] - video["source_kinematic_seconds"]) <= 1 / video["fps"],
                f"{filename}: recorded frame count outside timing tolerance")
        print(f"{filename}: SHA-256 verified, {video['frame_count']} recorded frames")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, TypeError, OSError) as error:
        sys.exit(f"Verification failed: {error}")
