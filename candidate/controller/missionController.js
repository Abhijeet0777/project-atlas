/**
 * PROJECT ATLAS — Fault-Resilient, Efficiency-Optimized Mission Controller (Level 2)
 *
 * Reads workspace, platforms, obstacles, target object, and destination
 * dynamically via `tools.scanEnvironment()` and `tools.getObjectPose()`.
 * Uses full legal joint speed (`speedScale = 1.0`), cost-optimal 1-hop / Lazy PRM
 * collision-free planning, shortcut smoothing across pick/place terminals to
 * remove redundant stops when swept clearances allow, and recovers cleanly from
 * sensor noise and GRIPPER_SLIP_FAULT.
 *
 * Pure ES module (no Node `fs` imports) so it runs identically in both the
 * browser 3D dashboard and the headless CLI simulator.
 */

import {
  estimatePathCost,
  isConfigFree,
  isSegmentFree,
  planJointPath,
  shortcutJointPath,
} from '../strategies/motionPlanner.js';

function mat3Vec(M, v) {
  return [
    M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
    M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
    M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
  ];
}

function mat3TransposeVec(M, v) {
  return [
    M[0][0] * v[0] + M[1][0] * v[1] + M[2][0] * v[2],
    M[0][1] * v[0] + M[1][1] * v[1] + M[2][1] * v[2],
    M[0][2] * v[0] + M[1][2] * v[1] + M[2][2] * v[2],
  ];
}

/**
 * Find a collision-free (approachJoints, terminalJoints) pair for a vertical
 * pick or place pose, testing all valid IK branches and approach clearances.
 */
function resolveApproachPair(tools, terminalPos, yaw, seedJoints, safetyMargin = 0) {
  const ikTerm = tools.solveIK({ position: terminalPos, yaw }, { seedJoints });
  if (!ikTerm.ok) {
    return { ok: false, code: ikTerm.code, message: ikTerm.message };
  }

  const termBranches = ikTerm.data.allSolutions || [{ joints: ikTerm.data.joints }];
  const dzCandidates = [0.06, 0.09, 0.12, 0.16, 0.20];

  for (const sol of termBranches) {
    const qTerm = sol.joints;
    if (!isConfigFree(tools, qTerm, safetyMargin)) continue;

    for (const dz of dzCandidates) {
      const prePos = [terminalPos[0], terminalPos[1], terminalPos[2] + dz];
      const ikPre = tools.solveIK({ position: prePos, yaw }, { seedJoints: qTerm });
      if (!ikPre.ok) continue;

      const qPre = ikPre.data.joints;
      if (!isConfigFree(tools, qPre, 0.002)) continue;
      if (isSegmentFree(tools, qPre, qTerm, safetyMargin)) {
        return { ok: true, qPre, qTerm, prePos };
      }
    }
  }

  return {
    ok: false,
    code: 'NO_COLLISION_FREE_IK',
    message: `Could not find a collision-free approach pair for pose [${terminalPos.join(', ')}].`,
  };
}

/**
 * Find a collision-free vertical lift configuration directly above `fromJoints`.
 */
function findPostPickLift(tools, fromJoints, fromTcpPos, yaw) {
  const dzCandidates = [0.11, 0.08, 0.15, 0.06, 0.20];
  for (const dz of dzCandidates) {
    const liftPos = [fromTcpPos[0], fromTcpPos[1], fromTcpPos[2] + dz];
    const ik = tools.solveIK({ position: liftPos, yaw }, { seedJoints: fromJoints });
    if (!ik.ok) continue;
    const qLift = ik.data.joints;
    if (isConfigFree(tools, qLift, 0.002) && isSegmentFree(tools, fromJoints, qLift, 0)) {
      return { ok: true, qLift, liftPos };
    }
  }
  return { ok: false };
}

/**
 * Execute a list of joint waypoints sequentially.
 */
function executeJointWaypoints(tools, waypoints, speedScale) {
  for (let i = 1; i < waypoints.length; i++) {
    const res = tools.moveJoints(waypoints[i], { speedScale });
    if (!res.ok) return res;
  }
  return { ok: true };
}

/**
 * Main mission entry point called by the simulator / dashboard.
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */
export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const initState = tools.getRobotState().data;
  const dest = env.destination;
  const targetId = dest?.targetObjectId || env.objects?.[0]?.id;

  if (!targetId || !dest) {
    return {
      controller: 'atlas-optimized-planner-v2',
      ok: false,
      error: 'Missing target object or destination in environment scan.',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const objRes = tools.getObjectPose(targetId);
  if (!objRes.ok) {
    return {
      controller: 'atlas-optimized-planner-v2',
      ok: false,
      error: objRes.message,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const targetObj = objRes.data;
  // When destination does not constrain yaw, pick at current yaw=0 to avoid extra J6 twist
  const pickYaw = dest.yawTolerance != null ? (targetObj.yaw ?? 0) : 0;

  if (initState.gripper?.state !== 'open') {
    tools.openGripper();
  }

  // 1. Resolve pick configuration (plus pre-pick fallback)
  const pickPair = resolveApproachPair(tools, targetObj.position, pickYaw, initState.joints, 0);
  if (!pickPair.ok) {
    return {
      controller: 'atlas-optimized-planner-v2',
      ok: false,
      error: pickPair.message,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const maxSpeed = tools.getRobotSpec().timing?.maxSpeedScale ?? 1.0;

  // 2. Plan approach directly to pick pose (or fall back via pre-pick if needed)
  let fullApproachPath = null;
  let approachStrategy = 'direct-to-pick';

  const directApp = planJointPath(tools, initState.joints, pickPair.qTerm, env, {
    yawHint: pickYaw,
    speedScale: maxSpeed,
    safetyMargin: 0.003,
  });
  if (directApp.ok) {
    fullApproachPath = directApp.path;
    approachStrategy = directApp.strategy;
  } else {
    const approachPlan = planJointPath(tools, initState.joints, pickPair.qPre, env, {
      yawHint: pickYaw,
      speedScale: maxSpeed,
    });
    if (!approachPlan.ok) {
      return {
        controller: 'atlas-optimized-planner-v2',
        ok: false,
        error: `Approach planning failed: ${approachPlan.message}`,
        missionStatus: tools.getMissionStatus().data,
      };
    }
    approachStrategy = approachPlan.strategy;
    fullApproachPath = shortcutJointPath(tools, [...approachPlan.path, pickPair.qTerm], 0.002);
  }

  const previewWaypoints = fullApproachPath.map((q) => tools.computeFK(q).data.tcp.position);
  tools.setPlannedPath(previewWaypoints);

  const moveApp = executeJointWaypoints(tools, fullApproachPath, maxSpeed);
  if (!moveApp.ok) {
    return {
      controller: 'atlas-optimized-planner-v2',
      ok: false,
      error: `Approach move failed: ${moveApp.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 3. Close gripper with fault recovery (handles GRIPPER_SLIP_FAULT)
  let grasped = false;
  let graspAttempts = 0;
  const maxGraspAttempts = 5;

  while (graspAttempts < maxGraspAttempts) {
    graspAttempts++;
    const closeRes = tools.closeGripper();
    const grip = tools.inspectGripper().data;

    if (closeRes.ok && grip.holdingObjectId === targetId) {
      grasped = true;
      break;
    }

    tools.openGripper();

    if (closeRes.code === 'OBJECT_NOT_IN_RANGE') {
      const refreshed = tools.getObjectPose(targetId);
      if (refreshed.ok) {
        const curJoints = tools.getJointPositions().data;
        const ikFix = tools.solveIK(
          { position: refreshed.data.position, yaw: pickYaw },
          { seedJoints: curJoints }
        );
        if (ikFix.ok && isSegmentFree(tools, curJoints, ikFix.data.joints, 0)) {
          tools.moveJoints(ikFix.data.joints, { speedScale: 0.7 });
        }
      }
    }
  }

  if (!grasped) {
    return {
      controller: 'atlas-optimized-planner-v2',
      ok: false,
      error: `Failed to grasp "${targetId}" after ${graspAttempts} attempts.`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 4. Measure true in-hand offset to eliminate bounded pre-grasp sensor noise
  const heldObj = tools.getObjectPose(targetId).data;
  const postGraspJoints = tools.getJointPositions().data;
  const fkGrasp = tools.computeFK(postGraspJoints).data;
  let localOffsetTcp = [0, 0, 0];

  if (heldObj.held && !heldObj.uncertainty?.enabled) {
    const diffWorld = [
      heldObj.position[0] - fkGrasp.tcp.position[0],
      heldObj.position[1] - fkGrasp.tcp.position[1],
      heldObj.position[2] - fkGrasp.tcp.position[2],
    ];
    localOffsetTcp = mat3TransposeVec(fkGrasp.tcp.orientation.rotationMatrix, diffWorld);
  }

  // 5. Compute noise-compensated destination release TCP pose
  const releaseYaw = dest.yawTolerance != null ? (dest.yaw ?? 0) : pickYaw;
  const releasePoseFrame = tools.createTopDownPose([0, 0, 0], releaseYaw);
  const worldOffsetAtRelease = mat3Vec(releasePoseFrame.orientation.rotationMatrix, localOffsetTcp);
  const objHeight = heldObj.size?.[2] ?? 0.08;
  const surfaceZ = dest.surfaceZ ?? (dest.position[2] - objHeight * 0.5);
  const targetReleaseObjZ = surfaceZ + objHeight * 0.5 + 0.004;

  const placeTcpPos = [
    dest.position[0] - worldOffsetAtRelease[0],
    dest.position[1] - worldOffsetAtRelease[1],
    targetReleaseObjZ - worldOffsetAtRelease[2],
  ];

  const placePair = resolveApproachPair(tools, placeTcpPos, releaseYaw, postGraspJoints, 0);
  if (!placePair.ok) {
    return {
      controller: 'atlas-optimized-planner-v2',
      ok: false,
      error: `Place IK resolution failed: ${placePair.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 6. Plan complete carried-object trajectory from `postGraspJoints` to `placePair.qTerm`
  //    Accept direct or 1-hop (`path.length <= 3`) immediately; otherwise compare against
  //    lifted pre-place routing + shortcut smoothing and pick the lower-cost path.
  let fullCarryPath = null;
  let carryStrategy = 'direct-to-place';

  if (isSegmentFree(tools, postGraspJoints, placePair.qTerm, 0.004)) {
    fullCarryPath = [postGraspJoints, placePair.qTerm];
  } else {
    const directPlanner = planJointPath(tools, postGraspJoints, placePair.qTerm, env, {
      yawHint: releaseYaw,
      speedScale: maxSpeed,
      safetyMargin: 0.003,
    });
    if (directPlanner.ok && directPlanner.path.length <= 3) {
      fullCarryPath = directPlanner.path;
      carryStrategy = directPlanner.strategy;
    } else {
      const liftRes = findPostPickLift(tools, postGraspJoints, fkGrasp.tcp.position, pickYaw);
      const liftStart = liftRes.ok ? liftRes.qLift : postGraspJoints;
      const carryPlan = planJointPath(tools, liftStart, placePair.qPre, env, {
        yawHint: releaseYaw,
        speedScale: maxSpeed,
      });
      if (carryPlan.ok) {
        const rawCarry = liftRes.ok
          ? [postGraspJoints, ...carryPlan.path, placePair.qTerm]
          : [...carryPlan.path, placePair.qTerm];
        const smoothedLifted = shortcutJointPath(tools, rawCarry, 0.002);
        const spec = tools.getRobotSpec();
        const liftedCost = estimatePathCost(smoothedLifted, spec, maxSpeed);
        const directCost = directPlanner.ok ? estimatePathCost(directPlanner.path, spec, maxSpeed) : Infinity;
        if (liftedCost <= directCost) {
          fullCarryPath = smoothedLifted;
          carryStrategy = carryPlan.strategy;
        } else {
          fullCarryPath = directPlanner.path;
          carryStrategy = directPlanner.strategy;
        }
      } else if (directPlanner.ok) {
        fullCarryPath = directPlanner.path;
        carryStrategy = directPlanner.strategy;
      } else {
        return {
          controller: 'atlas-optimized-planner-v2',
          ok: false,
          error: `Carry planning failed: ${carryPlan.message}`,
          missionStatus: tools.getMissionStatus().data,
        };
      }
    }
  }

  tools.setPlannedPath([
    ...previewWaypoints,
    ...fullCarryPath.map((q) => tools.computeFK(q).data.tcp.position),
  ]);

  const moveCarry = executeJointWaypoints(tools, fullCarryPath, maxSpeed);
  if (!moveCarry.ok) {
    return {
      controller: 'atlas-optimized-planner-v2',
      ok: false,
      error: `Carry move failed: ${moveCarry.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 7. Release cleanly onto Station B
  const releaseRes = tools.openGripper();
  if (!releaseRes.ok) {
    return {
      controller: 'atlas-optimized-planner-v2',
      ok: false,
      error: `Release failed: ${releaseRes.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  return {
    controller: 'atlas-optimized-planner-v2',
    ok: true,
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    strategies: {
      approach: approachStrategy,
      carry: carryStrategy,
      graspAttempts,
    },
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
