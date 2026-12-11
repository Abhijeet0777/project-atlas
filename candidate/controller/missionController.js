/**
 * PROJECT ATLAS — Fault-Resilient Dynamic Mission Controller
 *
 * Reads workspace, platforms, obstacles, target object, and destination
 * dynamically via `tools.scanEnvironment()` and `tools.getObjectPose()`.
 * Plans collision-free 3D joint-space trajectories (with carried-box swept
 * collision checking after grasp), handles bounded sensor uncertainty, and
 * recovers cleanly from transient GRIPPER_SLIP_FAULT events.
 *
 * Pure ES module (no Node `fs` imports) so it executes identically in both
 * the browser 3D dashboard and the headless CLI simulator.
 */

import {
  isConfigFree,
  isSegmentFree,
  planJointPath,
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
  const dzCandidates = [0.11, 0.08, 0.15, 0.06, 0.20];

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
  const dzCandidates = [0.11, 0.08, 0.15, 0.06, 0.20, 0.28];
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
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: 'Missing target object or destination in environment scan.',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const objRes = tools.getObjectPose(targetId);
  if (!objRes.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: objRes.message,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const targetObj = objRes.data;
  const pickYaw = targetObj.yaw ?? 0;

  // Ensure gripper starts open
  if (initState.gripper?.state !== 'open') {
    tools.openGripper();
  }

  // 1. Resolve pre-pick & pick joint configurations
  const pickPair = resolveApproachPair(tools, targetObj.position, pickYaw, initState.joints, 0);
  if (!pickPair.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: pickPair.message,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 2. Plan collision-free path from initial pose to pre-pick
  const approachSpeed = 0.85;
  const precisionSpeed = 0.70;
  const transferSpeed = 0.85;

  const approachPlan = planJointPath(tools, initState.joints, pickPair.qPre, env, {
    yawHint: pickYaw,
    speedScale: approachSpeed,
  });
  if (!approachPlan.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Approach planning failed: ${approachPlan.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // Publish approach preview path for 3D dashboard
  const previewWaypoints = approachPlan.path.map((q) => tools.computeFK(q).data.tcp.position);
  previewWaypoints.push(targetObj.position);
  tools.setPlannedPath(previewWaypoints);

  // Execute approach to pre-pick, then descend to pick pose
  const moveApp = executeJointWaypoints(tools, approachPlan.path, approachSpeed);
  if (!moveApp.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Approach move failed: ${moveApp.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const movePick = tools.moveJoints(pickPair.qTerm, { speedScale: precisionSpeed });
  if (!movePick.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Pick descent failed: ${movePick.message}`,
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

    // Open jaws cleanly before retrying on slip fault or missed grasp
    tools.openGripper();

    if (closeRes.code === 'OBJECT_NOT_IN_RANGE') {
      const refreshed = tools.getObjectPose(targetId);
      if (refreshed.ok) {
        const curJoints = tools.getJointPositions().data;
        const ikFix = tools.solveIK(
          { position: refreshed.data.position, yaw: refreshed.data.yaw ?? pickYaw },
          { seedJoints: curJoints }
        );
        if (ikFix.ok && isSegmentFree(tools, curJoints, ikFix.data.joints, 0)) {
          tools.moveJoints(ikFix.data.joints, { speedScale: 0.5 });
        }
      }
    }
  }

  if (!grasped) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Failed to grasp "${targetId}" after ${graspAttempts} attempts.`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 4. Measure in-hand object offset (zeroes out pre-grasp sensor noise if held reading is exact)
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

  // 5. Lift cleanly above source station (carried-box collision is now active!)
  const liftRes = findPostPickLift(tools, postGraspJoints, fkGrasp.tcp.position, pickYaw);
  let carryStartJoints = postGraspJoints;
  if (liftRes.ok) {
    const moveLift = tools.moveJoints(liftRes.qLift, { speedScale: precisionSpeed });
    if (!moveLift.ok) {
      return {
        controller: 'atlas-dynamic-planner-v1',
        ok: false,
        error: `Post-pick lift failed: ${moveLift.message}`,
        missionStatus: tools.getMissionStatus().data,
      };
    }
    carryStartJoints = liftRes.qLift;
  }

  // 6. Compute noise-compensated destination release TCP pose
  const releaseYaw = dest.yawTolerance != null ? (dest.yaw ?? 0) : pickYaw;
  const releasePoseFrame = tools.createTopDownPose([0, 0, 0], releaseYaw);
  const worldOffsetAtRelease = mat3Vec(releasePoseFrame.orientation.rotationMatrix, localOffsetTcp);
  const objHeight = heldObj.size?.[2] ?? 0.08;
  const surfaceZ = dest.surfaceZ ?? (dest.position[2] - objHeight * 0.5);
  const targetReleaseObjZ = surfaceZ + objHeight * 0.5 + 0.004; // 4mm above resting surface (safe drop <= 45mm)

  const placeTcpPos = [
    dest.position[0] - worldOffsetAtRelease[0],
    dest.position[1] - worldOffsetAtRelease[1],
    targetReleaseObjZ - worldOffsetAtRelease[2],
  ];

  const placePair = resolveApproachPair(tools, placeTcpPos, releaseYaw, carryStartJoints, 0);
  if (!placePair.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Place IK resolution failed: ${placePair.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 7. Plan collision-free carry trajectory (with carried box OBB checked at every step)
  const carryPlan = planJointPath(tools, carryStartJoints, placePair.qPre, env, {
    yawHint: releaseYaw,
    speedScale: transferSpeed,
  });
  if (!carryPlan.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Carry planning failed: ${carryPlan.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const fullTransferPreview = [
    ...previewWaypoints,
    ...carryPlan.path.map((q) => tools.computeFK(q).data.tcp.position),
    placeTcpPos,
  ];
  tools.setPlannedPath(fullTransferPreview);

  const moveCarry = executeJointWaypoints(tools, carryPlan.path, transferSpeed);
  if (!moveCarry.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Carry move failed: ${moveCarry.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 8. Descend to release pose and open gripper
  const movePlace = tools.moveJoints(placePair.qTerm, { speedScale: precisionSpeed });
  if (!movePlace.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Place descent failed: ${movePlace.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const releaseRes = tools.openGripper();
  if (!releaseRes.ok) {
    return {
      controller: 'atlas-dynamic-planner-v1',
      ok: false,
      error: `Release failed: ${releaseRes.message}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  return {
    controller: 'atlas-dynamic-planner-v1',
    ok: true,
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    strategies: {
      approach: approachPlan.strategy,
      carry: carryPlan.strategy,
      graspAttempts,
    },
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
