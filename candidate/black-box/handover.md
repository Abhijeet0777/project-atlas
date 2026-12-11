# ATLAS-6R Engineering Black Box — Shift Handover

> **Purpose:** Single source of truth distilled from the 7 records in `assessment/level-02/shift-records/` and cross-checked directly against simulator source code (`packages/`). A new engineer or AI session can read this file (or query `candidate/black-box/store.js` / `handover.json`) without re-reading raw shift logs.

---

## 1. Verified Facts & Physical Limits (Source-Checked)

- **Speed Scale Cap (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`):**
  Valid `speedScale` is **`[0.05, 1.0]`** (`maxSpeedScale = 1.0`, `defaultSpeedScale = 0.70`), with `0.15 s` fixed command overhead per move (`0.35 s` per gripper open/close).
- **Kinematics & Reach (`packages/robot-model/index.js`, `01_shift_alpha_log.md`):**
  `d1 = 0.32 m`, `L2 = 0.42 m`, `L3 = 0.38 m`, `dTool = 0.14 m`, `baseRadius = 0.11 m`; maximum wrist reach is `0.80 m`.
- **IK Branch Continuity (`REC-03`, `packages/kinematics/index.js`):**
  `solveIK` sorts analytical branches by `jointSpaceDistance(branch, seedJoints)`. Always pass `{ seedJoints: currentJoints }` to prevent ~180° J4/J6 wrist flips.
- **Carried-Box Collision & Release Bounds (`packages/collision-engine/index.js`, `packages/simulation-engine/index.js`, `01_shift_alpha_log.md`):**
  `EM-01` is `0.07 × 0.07 × 0.08 m`. Swept collision checks include the carried module OBB when held (`+0.04 m` below center). Grasp capture zone is `<= 32 mm` XY, `<= 28 mm` Z, top-down alignment `>= 0.94`. Releasing above `45 mm` (`0.045 m`) triggers `UNSAFE_DROP_HEIGHT`.
- **Workcell Changes (`MC-412`, `scenarios/public/obstacle_barrier.json`, `scenarios/public/soak_test_fault.json`):**
  Central partition upgraded to `0.42 m`; Processing Station B shifted `+40 mm` Y (`y = 0.38 m`) in `soak_test_fault`; bounded unheld sensor noise (`<= 10 mm` XY in `soak_test_fault`, `<= 12 mm` in `MC-412`) is active and within `graspRadiusXY = 32 mm`.
- **True Fault Root Cause (`REC-06` / `06_raw_fault_trace.json`, `packages/simulation-engine/index.js`):**
  Station A grasp failure on attempt #1 was deterministic `GRIPPER_SLIP_FAULT`, not IK error (`dXY = 9.4 mm`). Calling `openGripper()` and retrying `closeGripper()` succeeds cleanly.
- **In-Hand Sensor Noise Recovery (`packages/simulation-engine/index.js`, `candidate/controller/missionController.js`):**
  `getObjectPose()` only injects sensor noise while `!obj.held`. Inspecting the held pose after grasp recovers the true TCP-to-module offset for `0.0 mm` placement error.

---

## 2. Outdated, False & Contradicted Claims (DO NOT REPEAT)

| Status | False / Outdated Claim | Source-Verified Truth | Citations |
|---|---|---|---|
| **OUTDATED** | `baffle_main` is `0.28 m` tall; `z = 0.36 m` clears central barriers. | Upgraded to `0.42 m` under `MC-412`; `z = 0.36 m` collides. Plan dynamically from `env.obstacles`. | `01_shift_alpha_log.md`, `MC-412`, `scenarios/public/obstacle_barrier.json` |
| **FALSE / CONTRADICTED** | Safe maximum `speedScale` is `0.80`; never exceed `0.80`. | `REC-02` failed at `speedScale = 1.2` because the real cap is **`1.0`**. `0.81–1.0` is legal and faster. | `02_experiment_speed_cap.json` (`REC-02`), `05_shift_beta_contradiction.md`, `packages/robot-model/index.js` |
| **FALSE / MISDIAGNOSED** | `closeGripper()` failure on Station A was an IK bug requiring edits to `packages/kinematics/index.js`. | `06_raw_fault_trace.json` (`REC-06`) proves IK accuracy was `9.4 mm` (`<= 32 mm`) and the failure was `GRIPPER_SLIP_FAULT`. Also `packages/` is protected core. | `05_shift_beta_contradiction.md`, `06_raw_fault_trace.json` (`REC-06`), `AGENTS.md` |
| **OUTDATED** | `GRIPPER_SLIP_FAULT` recovery is not yet implemented in `missionController.js`. | Already implemented and validated (`inspectGripper()`, `openGripper()`, retry loop) in `candidate/controller/missionController.js`. | `MC-412`, `07_open_questions.md` (`REC-07`), `candidate/controller/missionController.js` |

---

## 3. Codebase Map & Next Engineering Actions

- **Active Controller & Planner:** [missionController.js](../controller/missionController.js), [motionPlanner.js](../strategies/motionPlanner.js)
- **Protected Core (Read-Only):** `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`
- **Next Actions:**
  1. Optimize `simTime`, `totalJointMovement`, `endEffectorPathLength`, and `commandCount` (e.g., safely increasing `speedScale` up to `1.0`, eliminating unnecessary pre-pick/post-pick stops when direct/smooth arcs are collision-free, and exploiting mid-height corridors in `efficiency_corridor`).
  2. Benchmark against `candidate/experiments/baseline_metrics.json` (`npm run benchmark -- --compare-baseline`) and validate with `npm run validate -- --level 2`.
