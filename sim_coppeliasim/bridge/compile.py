"""Check bridge inputs or compile the geometric reference and temporal plan."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "planner"), str(ROOT.parent / "dualarm_skillnet")]
import bridge_inputs as inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inputs", help="check the three locked symbolic plans with the Python standard library")
    build = sub.add_parser("compile", help="generate a fresh reference and temporal plan")
    build.add_argument("case", choices=("A1", "A2", "A3", "B1", "B2", "B3"))
    build.add_argument("--corpus", required=True, type=Path, help="native scene/ and meshes/ export directory")
    build.add_argument("--exchange", required=True, type=Path, help="directory containing ur5e_dual_kinematics.json")
    build.add_argument("--out", required=True, type=Path, help="output directory for this run")
    args = parser.parse_args()
    if args.command == "inputs":
        for layout, mode in (("L0_nominal", "mode_a"), ("L0_nominal", "mode_b"), ("H3_asym_stagger", "mode_a")):
            plan, _, _ = inputs.load_plan(layout, mode)
            print(f"{layout}/{mode}: {len(plan['actions'])} symbolic actions, task SHA-256 verified")
        return
    inputs.configure(args.corpus, args.exchange, args.out)
    try:
        inputs.check_inputs()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    from bridge_compiler import run_case

    result = run_case(args.case)
    print(json.dumps({key: result[key] for key in ("case", "ok", "makespan", "primitive_counts")}, indent=2))


if __name__ == "__main__":
    main()
