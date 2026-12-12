# Nine-block bridge evidence

These three runs use two simulated six-axis UR5 arms in CoppeliaSim. Each time below is the duration of the scheduled robot motions. The paired baseline used the same layout before the planner allowed a direct return home after the arm's final placement.

| Run | Layout and assignment | Baseline → final (s) | TPG nodes / edges | Replay samples | Handovers |
| --- | --- | ---: | ---: | ---: | ---: |
| [B1](v2/B1/) | Nominal bridge, free arm assignment | 37.209134 → 35.361138 | 111 / 258 | 5,144 | 0 |
| [B2](v2/B2/) | Nominal bridge, cross-zone transfers | 59.854042 → 58.006047 | 147 / 322 | 7,205 | 4 |
| [B3](v2/B3/) | Asymmetrically staggered bridge, free assignment | 42.896563 → 41.048567 | 110 / 261 | 4,419 | 0 |

The independent native replay judge recorded zero unauthorized collisions, all nine blocks seated, four passing deck support-zone checks and both arms back home in each run. B2 records two transfers in each direction, followed by four withdrawal clearance checks. The native validation sampled synchronized poses in a stopped simulation scene. These measurements cover the sampled poses. Continuous clearance between samples, grasp forces under load and physical robot performance remain unmeasured.

## Verify the files locally

From the directory containing `evidence/`, run the following command with Python 3.11 and its standard library.

```sh
python evidence/verify.py
```

The script checks the decompressed SHA-256 and byte length of each graph, replay and native validation result. It checks graph order, timestamps, six-joint paths and the start and finish event of each node against the replay. It reconstructs part ownership from every sampled state and recomputes the final position errors from the native part measurements. It also verifies the three video hashes against their release receipts. The original simulator supplied the collision and support measurements. This command reads those records offline.

## Files and provenance

- Each case contains `tpg.json.gz`, the original `candidates/B*/tpg.json` compressed losslessly, including primitive metadata, dependency reasons, geometric query results, joint paths and schedules. The `replay.json.gz` file contains every synchronized sample and event. The two gzip members decompress independently.
- Each `validation.json` retains the original native judge output byte for byte. It includes the target and observed bottom pose for every part, the four support-zone readings, jaw attachment and handover events, and return-home errors.
- The public receipt extracts retain historical SHA-256 values for the original candidate reference, graph, replay, native validation and judge receipts. They also identify the source reports and the video files. The original process command lines and workstation paths were omitted from these extracts. The reference trajectories are represented by their hashes. The graph joint paths and native replay samples are included in full. [Release receipt extracts](v2/receipts.json)
- The overviews preserve the original replay clocks at 24 fps. The 15-second close-up combines four transfer windows and a deck-placement window from B2. [Mode A](../docs/media/mode-a.mp4) · [Mode B](../docs/media/mode-b.mp4) · [Handover detail](../docs/media/handovers.mp4)

## Why the B1 judge aggregate reads false

The original judge emitted `gates_passed=false` for B1. Its replay result and nine required checks all passed. The same aggregate included an additional graph query that reported a missing edge between two M3 trajectory slices. The Stage B review checked the delivered graph separately and found the directed `type2 / motion_conflict` edge from `m0048_s1::p0000` to `m0050_s1::p0000`. Both historical readings are preserved in the receipt extracts. The offline verifier requires the original negative aggregate, the passing replay gates and the edge in the archived graph. [B1 validation](v2/B1/validation.json) · [Release receipt extracts](v2/receipts.json)
