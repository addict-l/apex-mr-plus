# Dual-arm SkillNet planner

SkillNet schedules symbolic assembly actions for two arms. Each action has preconditions, effects, a duration and resource requirements. The planner checks three-valued capability evidence and can overlap independent actions. The optional motion backend compiles a schedule into contact-aware motions for two simulated UR5 arms.

## Run a handover

From this directory, use Python 3.11. The symbolic planner uses the standard library.

```shell
python -X utf8 -m skillnet run tasks/s1_reach_handover.toml --no-proposal
```

The example picks the red block with arm B, hands it to A and places it at `board_l1`. Expected symbolic makespan is **57.724578033 s**. The admissible lower bound equals this cost. The default backend checks the symbolic plan. Native collision and dynamics validation require a separate simulator run. The command writes `plan.json`, `report.md`, `taskgraph.json` and `taskgraph.mmd` under `out/s1_reach_handover/`.

## Recover after a fault

```shell
python -X utf8 -m skillnet.recovery prepare tasks/s1_nearest_arm.toml --out out/recovery
python -c "import json,pathlib; p=pathlib.Path('out/recovery'); s=json.loads((p/'plans.json').read_text(encoding='utf-8'))['checkpoints'][0]['state']; (p/'fault.json').write_text(json.dumps(dict(state=s,disabled_skills=dict(A=['place']))),encoding='utf-8')"
python -X utf8 -m skillnet.recovery recover tasks/s1_nearest_arm.toml --bundle out/recovery --snapshot out/recovery/fault.json --compare
```

The fault disables arm A's placement skill at the stored initial checkpoint. The backup assigns both actions to B and matches the cold-search cost of **42.316483936 s**. Preparing with `--backups 0` exercises the candidate-graph search for the same fault.

## Tests

```shell
python -X utf8 -m unittest tests.test_search tests.test_library tests.test_engine tests.test_oracle tests.test_backup_graph_recovery
python -m pip install -r requirements-test.txt
python -X utf8 -m unittest discover -s tests -t .
```

The first command checks scheduling, grounding, capability evidence and recovery with the standard library. The full suite includes geometry and simulator-adapter tests. Live CoppeliaSim and local-model integration tests opt in separately through `SKILLNET_LIVE_SIM` and `SKILLNET_LIVE_MODEL`. The simulator integration uses CoppeliaSim Edu 4.10 on Windows and supports `COPPELIASIM_ROOT`.

## Source and reproducibility

The motion core comes from the v1.3.5 candidate. This portfolio combines it with 11 standard tasks, the simulator task files and the backup/candidate-graph search from `db774898ea73b59d4a9327ff49149712f38d2524`. Two compatibility fixes preserve replay behavior across the combined sources. A parking cache hit now reuses the endpoint policy that was actually requested, and archived qualification and calibration evidence resolves relative to this checkout. Historical experiment drivers, full run folders and original receipts remain in the [frozen source archive](https://github.com/addict-l/apex-mr-plus/tree/eaf0132e0886c51955a4ebe903b9bbe136f7ff2f/frozen_v135_algorithm_and_ppt).

The retained inputs for regression include the 200 qualified tasks, the samples for calibration and measured arm homes. [Regression fixture provenance](tests/fixtures/README.md)
