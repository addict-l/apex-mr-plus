# Regression inputs

These files let the tests replay the original generated tasks, check allocation on 200 qualified task roots, and rebuild the fitted cost model from 67 recorded simulator action durations. The fixture tree preserves historical names so the receipts can be compared with their source. The `source_summary` and `source_plan` values in the calibration record are relative to the historical project. The calibration tool translates those references into this fixture tree.

Two offline checks also use data from the retained local run archive. The F3/005 `qualify_log.json` has source SHA-256 `1d4b4cf44739c2c57ea0316071aff761c423d263a692a2777d8b11bc5502ee27`. Workstation-specific path fields have been made relative. The F3/021 terminal probe uses the measured six-joint home positions from the workcell record with source SHA-256 `d24dff99765f6a8fbc173f21d169a06f99bf9460445b8f8897e1b6e76ba0dfe9`. Its local fixture contains only the task identifier and both home configurations. The test checks the task against the original fixed-cohort task digest.

The fixture files are reference inputs. Live runs write new outputs to separate directories.
