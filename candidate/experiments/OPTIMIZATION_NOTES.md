# Level 2 Optimization Notes

## 1. Baseline Diagnosis (`candidate/experiments/baseline_metrics.json`)
Profiling the Level 1 controller across all 6 benchmark scenarios (`baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, `obstacle_inner_block`, `efficiency_corridor`, `soak_test_fault`) revealed three main bottlenecks:
1. **Conservative `speedScale` (`0.70–0.85`)**: Shift Beta (`02_experiment_speed_cap.json`, `05_shift_beta_contradiction.md`) falsely assumed `0.80` was the safe cap, even though `ROBOT_MODEL.timing.maxSpeedScale = 1.0` (`packages/robot-model/index.js`).
2. **Mandatory pre-pick / post-pick / pre-place intermediate stops**: Each vertical waypoint stop added `0.15 s` dispatch/settle overhead plus deceleration/re-acceleration time, even when direct or 1-hop swept paths between terminals were collision-free.
3. **Suboptimal 1-hop corridor selection & extra J6 rotation**: In `efficiency_corridor` and `obstacle_pillar_shifted`, Lazy PRM stopped at the first feasible path rather than evaluating lowest-cost 1-hop corridors first, and picking rotated square `EM-01` modules at `targetObj.yaw` added unnecessary J6 twist when `dest.yawTolerance == null`.

## 2. Hypotheses & Implemented Changes
- **Hypothesis 1 (`speedScale = 1.0`)**: Since every move segment is pre-verified by swept collision checking (`checkCollision({ fromJoints, toJoints })`), running at `maxSpeedScale = 1.0` cuts joint motion duration without violating limits or collisions.
- **Hypothesis 2 (`findBestOneHopPath` + terminal shortcutting)**: Ranking candidate 1-hop midpoints by `estimateMoveCost(qStart, qMid) + estimateMoveCost(qMid, qGoal)` (checking up to 150 top candidates) and smoothing across `[qHome, ..., qPick]` and `[qPick, ..., qPlace]` using `estimatePathCost` eliminates redundant stops and detours.
- **Hypothesis 3 (`yaw = 0` when `dest.yawTolerance == null`)**: Avoids unnecessary J6 rotation on symmetric square modules (`0.07 × 0.07 m`).

## 3. Before / After Benchmark Results (`npm run benchmark -- --compare-baseline`)
- **Pass Rate:** `12/12` (100%, `0` collisions, `0` violations) both before and after.
- **Aggregate (`6 scenarios × 2 seeds`):**
  - `avgTime`: `5.5539 s` → `3.9245 s` (**+29.34%** faster)
  - `avgJoint`: `8.756 rad` → `8.2638 rad` (**+5.62%** less joint travel)
  - `avgPath`: `1.735 m` → `1.6117 m` (**+7.11%** shorter TCP path)
  - `avgCmds`: `8.33` → `6.00` (**+27.97%** fewer commands)
- **Per-Scenario Highlights:**
  - `baseline`: `4.8666 s` (`7 cmds`) → `2.8945 s` (`4 cmds`)
  - `obstacle_barrier`: `5.4118 s` (`8 cmds`) → `3.4266 s` (`5 cmds`)
  - `obstacle_pillar_shifted`: `5.5711 s` (`8 cmds`) → `4.016 s` (`6 cmds`)
  - `efficiency_corridor`: `5.9065 s` (`9 cmds`) → `3.8842 s` (`6 cmds`)
  - `soak_test_fault`: `6.126 s` (`10 cmds`) → `4.1502 s` (`7 cmds`)

## 4. Trade-Offs Accepted
- Running at `speedScale = 1.0` maximizes joint velocities/accelerations (`2.0–4.0 rad/s`), leaving zero velocity headroom on real hardware if unmodeled dynamics or payload inertia occurred.
- Direct-to-pick / direct-to-place shortcutting uses `2–3 mm` swept safety margins instead of mandatory `11 cm` vertical pre-pick/post-pick clearance stops; this relies on accurate obstacle geometry and `checkCollision` fidelity, and falls back automatically to lifted `qPre`/`qLift` waypoints whenever direct segments fail collision checks.
