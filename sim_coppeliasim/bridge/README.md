# Nine-block bridge · Final Release v2

Two simulated arms stack eight blocks into two piers and place a deck. This read-only simulation archive contains the adopted Stage B motion compiler. The [Panda workspace](../../panda_ros2/) targets Franka hardware.

The [original scene](https://github.com/addict-l/apex-mr-plus/blob/eaf0132e0886c51955a4ebe903b9bbe136f7ff2f/frozen_v135_algorithm_and_ppt/algorithm/lego_bridge_showcase/assets/scene_manifest.json) names the arms `UR5_A` and `UR5_B`. The geometry export for this same scene uses the historical filename `ur5e_dual_kinematics.json`.

| Case | Layout and policy | Handovers | Completion time |
| --- | --- | ---: | ---: |
| B1 | Nominal, free reach, split the two conflicting approach and exit primitives | 0 | 35.361138 s |
| B2 | Nominal, restricted reach, reuse same-arm parking seeds | 4 | 58.006047 s |
| B3 | Staggered stock, free reach | 0 | 41.048567 s |

All three cases omit the last intermediate outboard park after verified release, retreat and clearance of outstanding duties. Both arms still return home. From a locked symbolic plan, the compiler computes grasp and handover poses, checks motions with Pinocchio and Coal, then builds a temporal plan graph with the [APEX-MR scheduler](../dualarm_skillnet/apexmr/tpg.py). The recorded independent CoppeliaSim checks replayed kinematic motion on a stopped scene.

## Run

From the directory containing `bridge/`, check the three task–plan pairs with Python 3.11 and the standard library:

```sh
python -B bridge/compile.py inputs
```

To recompute a reference trajectory, collision checks and temporal plan, use Python 3.11 with Pinocchio 4.1.0, Coal 3.0.4, NumPy 2.4.6 and SciPy 1.17.1. Supply your authorized native geometry export. Its corpus directory contains `scene/{shapes,rules,seats}.json` and 68 OBJ meshes. The exchange directory contains `ur5e_dual_kinematics.json`. The CLI verifies all 72 external files against the [release fingerprints](inputs/geometry_hashes.json). Use a fresh output directory for each run.

```sh
python -B bridge/compile.py compile B2 --corpus /path/to/corpus --exchange /path/to/exchange --out /path/to/new-run
```

The reference and schedule are written to `candidates/B2/` under the output directory. A1–A3 run the corresponding cases with the final intermediate park enabled. The original simulator scene, vendor meshes and kinematic export are external assets. Without them, the input check and the repository's historical evidence remain available.

During portfolio packaging, all three Stage B runs reproduced every archived reference joint path, graph edge and scheduled task time exactly. That comparison covered 111, 147 and 110 motion tasks respectively. The independent simulator replay figures refer to the original validation run.
