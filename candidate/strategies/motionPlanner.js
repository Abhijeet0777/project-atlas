/**
 * Dynamic 3D Collision-Free Motion Planner for ATLAS-6R.
 *
 * Pure ES module with zero Node/DOM dependencies — works identically in both
 * the headless CLI simulator and the browser 3D dashboard.
 *
 * Strategy:
 *   1. Direct swept collision check between start and goal joint configs.
 *   2. Best-cost 1-hop corridor/clearance search (sorted by predicted duration +
 *      joint travel so the first valid 1-hop path is cost-optimal).
 *   3. Workspace- and obstacle-aware Lazy PRM / Dijkstra for multi-hop detours.
 *   4. Deterministic seeded Bidirectional RRT-Connect fallback in 6-DOF joint space.
 *   5. Greedy shortcut smoothing to eliminate redundant intermediate waypoints.
 */

const DEFAULT_SAFETY_MARGIN = 0.004;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function wrapAngle(a) {
  let x = (a + Math.PI) % (2 * Math.PI);
  if (x < 0) x += 2 * Math.PI;
  return x - Math.PI;
}

function maxJointDiff(qA, qB) {
  let m = 0;
  for (let i = 0; i < 6; i++) {
    const d = Math.abs(qA[i] - qB[i]);
    if (d > m) m = d;
  }
  return m;
}

function jointDist(qA, qB) {
  let s = 0;
  for (let i = 0; i < 6; i++) {
    const d = qA[i] - qB[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

/**
 * Predict trapezoidal joint-space move duration + command overhead (+ small joint-travel tie-breaker).
 */
export function estimateMoveCost(qA, qB, robotSpec, speedScale = 1.0) {
  const jointsSpec = robotSpec.joints;
  const overhead = robotSpec.timing?.moveCommandOverhead ?? 0.15;
  let maxTime = 0;
  let sumDq = 0;
  for (let i = 0; i < 6; i++) {
    const dq = Math.abs(qB[i] - qA[i]);
    sumDq += dq;
    if (dq < 1e-9) continue;
    const vMax = jointsSpec[i].maxVelocity * speedScale;
    const aMax = jointsSpec[i].maxAcceleration * speedScale;
    const dAccel = (vMax * vMax) / aMax;
    const t = dq <= dAccel ? 2 * Math.sqrt(dq / aMax) : dq / vMax + vMax / aMax;
    if (t > maxTime) maxTime = t;
  }
  return maxTime + overhead + 0.015 * sumDq;
}

/**
 * Sum predicted move costs along a joint-space waypoint sequence.
 */
export function estimatePathCost(path, robotSpec, speedScale = 1.0) {
  if (!path || path.length < 2) return Infinity;
  let total = 0;
  for (let i = 0; i < path.length - 1; i++) {
    total += estimateMoveCost(path[i], path[i + 1], robotSpec, speedScale);
  }
  return total;
}

/**
 * Deterministic PRNG (Mulberry32) so planning is 100% repeatable across clean resets.
 */
function createRng(seed = 0x41544c31) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Check whether a static joint configuration is collision-free.
 */
export function isConfigFree(tools, joints, safetyMargin = DEFAULT_SAFETY_MARGIN) {
  const res = tools.checkCollision(joints, { safetyMargin });
  return Boolean(res.ok && !res.data.colliding);
}

/**
 * Check whether a swept joint-space segment is collision-free.
 */
export function isSegmentFree(tools, fromJoints, toJoints, safetyMargin = DEFAULT_SAFETY_MARGIN) {
  const res = tools.checkCollision({ fromJoints, toJoints }, { safetyMargin });
  return Boolean(res.ok && !res.data.colliding);
}

/**
 * Generate obstacle-aware and cylindrical-corridor 3D candidate TCP positions.
 */
function generateCandidatePoints(pStart, pGoal, env) {
  const ws = env.workspace || { xMin: -0.75, xMax: 0.85, yMin: -0.80, yMax: 0.80, zMin: 0.0, zMax: 1.15 };
  const margin = 0.06;
  const clampPt = (p) => [
    clamp(p[0], ws.xMin + margin, ws.xMax - margin),
    clamp(p[1], ws.yMin + margin, ws.yMax - margin),
    clamp(p[2], Math.max(0.10, ws.zMin + 0.08), ws.zMax - margin),
  ];

  const points = [];
  const add = (p) => points.push(clampPt(p));

  // 1. Vertical escape / approach points directly above start & goal
  for (const dz of [0.10, 0.22, 0.36, 0.50]) {
    add([pStart[0], pStart[1], pStart[2] + dz]);
    add([pGoal[0], pGoal[1], pGoal[2] + dz]);
  }

  // 2. Chord subdivisions at varied elevations (includes mid-height efficiency corridor)
  const heights = [0.22, 0.30, 0.36, 0.42, 0.46, 0.52, 0.58, 0.70, 0.82];
  for (const frac of [0.25, 0.5, 0.75]) {
    const cx = pStart[0] + (pGoal[0] - pStart[0]) * frac;
    const cy = pStart[1] + (pGoal[1] - pStart[1]) * frac;
    for (const z of heights) {
      add([cx, cy, z]);
    }
  }

  // 3. Cylindrical corridor sweep around robot base (inner, mid, outer radii)
  const thStart = Math.atan2(pStart[1], pStart[0]);
  const thGoal = Math.atan2(pGoal[1], pGoal[0]);
  const dThShort = wrapAngle(thGoal - thStart);
  const dThLong = dThShort >= 0 ? dThShort - 2 * Math.PI : dThShort + 2 * Math.PI;

  const radii = [0.24, 0.32, 0.40, 0.48, 0.56, 0.64, 0.70];
  const cylHeights = [0.20, 0.32, 0.40, 0.52, 0.66];

  for (const frac of [0.25, 0.5, 0.75]) {
    const th = thStart + dThShort * frac;
    const cosT = Math.cos(th);
    const sinT = Math.sin(th);
    for (const r of radii) {
      for (const z of cylHeights) {
        add([r * cosT, r * sinT, z]);
      }
    }
  }

  // Opposite angular arc fallback
  for (const frac of [0.25, 0.5, 0.75]) {
    const th = thStart + dThLong * frac;
    const cosT = Math.cos(th);
    const sinT = Math.sin(th);
    for (const r of [0.34, 0.50]) {
      for (const z of [0.36, 0.58]) {
        add([r * cosT, r * sinT, z]);
      }
    }
  }

  // 4. Obstacle-specific clearance shell points (top, bottom-corridor, inner, outer, lateral)
  const obsClear = 0.13;
  for (const obs of env.obstacles || []) {
    const [ox, oy, oz] = obs.position;
    let hx, hy, hz;
    if (obs.type === 'cylinder') {
      const r = obs.radius || 0.06;
      hx = r;
      hy = r;
      hz = (obs.height || 0.4) * 0.5;
    } else {
      const [sx, sy, sz] = obs.size || [0.1, 0.1, 0.2];
      const c = Math.abs(Math.cos(obs.yaw || 0));
      const s = Math.abs(Math.sin(obs.yaw || 0));
      hx = 0.5 * (sx * c + sy * s);
      hy = 0.5 * (sx * s + sy * c);
      hz = 0.5 * sz;
    }

    const topZ = oz + hz;
    const botZ = oz - hz;
    add([ox, oy, topZ + 0.11]);
    add([ox, oy, topZ + 0.18]);
    if (botZ > 0.25) {
      add([ox, oy, botZ - 0.14]);
    }

    const rObs = Math.hypot(ox, oy);
    const ux = rObs > 1e-5 ? ox / rObs : 1;
    const uy = rObs > 1e-5 ? oy / rObs : 0;
    const radialPad = Math.hypot(hx, hy) + obsClear;

    for (const zTest of [
      clamp(Math.min(pStart[2], pGoal[2]) + 0.08, 0.16, 0.75),
      clamp(oz, 0.20, 0.75),
      clamp(topZ + 0.10, 0.25, 0.90),
    ]) {
      add([ox - ux * radialPad, oy - uy * radialPad, zTest]);
      add([ox + ux * radialPad, oy + uy * radialPad, zTest]);
      add([ox - (hx + obsClear), oy, zTest]);
      add([ox + (hx + obsClear), oy, zTest]);
      add([ox, oy - (hy + obsClear), zTest]);
      add([ox, oy + (hy + obsClear), zTest]);
    }
  }

  return points;
}

/**
 * Convert 3D candidate points into deduplicated collision-free joint configurations.
 */
function buildRoadmapNodes(tools, qStart, qGoal, candidatePoints, yawHint, safetyMargin) {
  const nodes = [qStart, qGoal];

  const tryAddJoints = (q) => {
    for (const existing of nodes) {
      if (maxJointDiff(existing, q) < 0.07) return false;
    }
    if (isConfigFree(tools, q, safetyMargin)) {
      nodes.push(q);
      return true;
    }
    return false;
  };

  for (const pt of candidatePoints) {
    const ikStart = tools.solveIK({ position: pt, yaw: yawHint }, { seedJoints: qStart });
    if (ikStart.ok) {
      const sols = ikStart.data.allSolutions || [{ joints: ikStart.data.joints }];
      // Prefer continuous branch closest to seed; only try alternate branch if primary collides
      if (!tryAddJoints(sols[0].joints) && sols.length > 1) {
        tryAddJoints(sols[1].joints);
      }
    }
    const ikGoal = tools.solveIK({ position: pt, yaw: yawHint }, { seedJoints: qGoal });
    if (ikGoal.ok) {
      tryAddJoints(ikGoal.data.joints);
    }
  }

  return nodes;
}

/**
 * Search for the minimum-cost valid 1-hop path `[qStart, qMid, qGoal]` among roadmap nodes.
 * Guarantees we don't settle for a high-cost 1-hop detour when a shorter corridor exists.
 */
function findBestOneHopPath(tools, nodes, qStart, qGoal, robotSpec, speedScale, safetyMargin) {
  const ranked = [];
  for (let i = 2; i < nodes.length; i++) {
    const qMid = nodes[i];
    const totalCost =
      estimateMoveCost(qStart, qMid, robotSpec, speedScale) +
      estimateMoveCost(qMid, qGoal, robotSpec, speedScale);
    ranked.push({ qMid, totalCost });
  }
  ranked.sort((a, b) => a.totalCost - b.totalCost);

  const maxChecks = Math.min(ranked.length, 150);
  for (let i = 0; i < maxChecks; i++) {
    const { qMid } = ranked[i];
    if (
      isSegmentFree(tools, qStart, qMid, safetyMargin) &&
      isSegmentFree(tools, qMid, qGoal, safetyMargin)
    ) {
      return [qStart, qMid, qGoal];
    }
  }
  return null;
}

/**
 * Lazy Dijkstra over a K-NN roadmap in joint space.
 */
function searchLazyRoadmap(tools, nodes, robotSpec, speedScale, safetyMargin) {
  const n = nodes.length;
  const startIdx = 0;
  const goalIdx = 1;

  const adj = Array.from({ length: n }, () => []);
  const edgeCache = new Map();
  const blockedEdges = new Set();
  const edgeKey = (u, v) => (u < v ? `${u}:${v}` : `${v}:${u}`);

  for (let i = 0; i < n; i++) {
    const isTerminal = i === startIdx || i === goalIdx;
    const maxK = isTerminal ? Math.min(34, n - 1) : Math.min(18, n - 1);
    const dists = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      if ((i === startIdx && j === goalIdx) || (i === goalIdx && j === startIdx)) continue;
      const cost = estimateMoveCost(nodes[i], nodes[j], robotSpec, speedScale);
      dists.push({ j, cost, jd: jointDist(nodes[i], nodes[j]) });
    }
    dists.sort((a, b) => a.cost - b.cost);
    for (let k = 0; k < maxK; k++) {
      const { j, cost } = dists[k];
      adj[i].push({ to: j, cost });
      adj[j].push({ to: i, cost });
    }
  }

  for (let i = 0; i < n; i++) {
    const seen = new Set();
    adj[i] = adj[i].filter((e) => {
      if (seen.has(e.to)) return false;
      seen.add(e.to);
      return true;
    });
  }

  const maxEdgeChecks = 260;
  let edgeChecks = 0;

  while (edgeChecks < maxEdgeChecks) {
    const dist = new Float64Array(n).fill(Infinity);
    const prev = new Int32Array(n).fill(-1);
    const visited = new Uint8Array(n);
    dist[startIdx] = 0;

    for (let iter = 0; iter < n; iter++) {
      let u = -1;
      let bestD = Infinity;
      for (let i = 0; i < n; i++) {
        if (!visited[i] && dist[i] < bestD) {
          bestD = dist[i];
          u = i;
        }
      }
      if (u === -1 || u === goalIdx) break;
      visited[u] = 1;

      for (const edge of adj[u]) {
        const v = edge.to;
        if (visited[v] || blockedEdges.has(edgeKey(u, v))) continue;
        const alt = dist[u] + edge.cost;
        if (alt < dist[v]) {
          dist[v] = alt;
          prev[v] = u;
        }
      }
    }

    if (!Number.isFinite(dist[goalIdx])) return null;

    const idxPath = [];
    for (let cur = goalIdx; cur !== -1; cur = prev[cur]) {
      idxPath.push(cur);
    }
    idxPath.reverse();

    let allClear = true;
    for (let k = 0; k < idxPath.length - 1; k++) {
      const u = idxPath[k];
      const v = idxPath[k + 1];
      const key = edgeKey(u, v);
      if (edgeCache.has(key)) {
        if (!edgeCache.get(key)) {
          blockedEdges.add(key);
          allClear = false;
          break;
        }
        continue;
      }

      edgeChecks++;
      const ok = isSegmentFree(tools, nodes[u], nodes[v], safetyMargin);
      edgeCache.set(key, ok);
      if (!ok) {
        blockedEdges.add(key);
        allClear = false;
        break;
      }
    }

    if (allClear) {
      return idxPath.map((idx) => nodes[idx]);
    }
  }

  return null;
}

/**
 * Deterministic seeded Bidirectional RRT-Connect fallback in 6-DOF joint space.
 */
function rrtConnectFallback(tools, qStart, qGoal, robotSpec, safetyMargin) {
  const rng = createRng(0x52525443);
  const limits = robotSpec.joints;
  const stepSize = 0.45;
  const maxIterations = 500;

  const treeA = [{ q: qStart, parent: -1 }];
  const treeB = [{ q: qGoal, parent: -1 }];

  const sampleConfig = () => {
    const q = new Array(6);
    for (let i = 0; i < 6; i++) {
      q[i] = limits[i].min + rng() * (limits[i].max - limits[i].min);
    }
    return q;
  };

  const nearestIdx = (tree, qTarget) => {
    let bestI = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDist(tree[i].q, qTarget);
      if (d < bestD) {
        bestD = d;
        bestI = i;
      }
    }
    return bestI;
  };

  const steer = (qFrom, qTo) => {
    const d = jointDist(qFrom, qTo);
    if (d <= stepSize) return [...qTo];
    const ratio = stepSize / d;
    return qFrom.map((v, i) => v + (qTo[i] - v) * ratio);
  };

  const extend = (tree, qTarget) => {
    const idx = nearestIdx(tree, qTarget);
    const qNear = tree[idx].q;
    const qNew = steer(qNear, qTarget);
    if (!isSegmentFree(tools, qNear, qNew, safetyMargin)) {
      return { status: 'trapped', idx };
    }
    const newIdx = tree.length;
    tree.push({ q: qNew, parent: idx });
    if (jointDist(qNew, qTarget) < 1e-4) {
      return { status: 'reached', idx: newIdx };
    }
    return { status: 'advanced', idx: newIdx };
  };

  const connect = (tree, qTarget) => {
    let lastIdx = -1;
    for (let step = 0; step < 30; step++) {
      const res = extend(tree, qTarget);
      if (res.status === 'reached') return { status: 'reached', idx: res.idx };
      if (res.status === 'trapped') return { status: 'trapped', idx: lastIdx };
      lastIdx = res.idx;
    }
    return { status: 'trapped', idx: lastIdx };
  };

  const tracePath = (tree, idx) => {
    const out = [];
    for (let cur = idx; cur !== -1; cur = tree[cur].parent) {
      out.push(tree[cur].q);
    }
    return out;
  };

  let swapped = false;
  for (let iter = 0; iter < maxIterations; iter++) {
    const tA = swapped ? treeB : treeA;
    const tB = swapped ? treeA : treeB;

    const qRand = iter % 7 === 0 ? tB[Math.floor(rng() * tB.length)].q : sampleConfig();
    const ext = extend(tA, qRand);
    if (ext.status !== 'trapped') {
      const qNew = tA[ext.idx].q;
      const conn = connect(tB, qNew);
      if (conn.status === 'reached') {
        const pathFromA = swapped
          ? tracePath(treeA, conn.idx).reverse()
          : tracePath(treeA, ext.idx).reverse();
        const pathToB = swapped
          ? tracePath(treeB, ext.idx)
          : tracePath(treeB, conn.idx);
        return [...pathFromA, ...pathToB.slice(1)];
      }
    }
    swapped = !swapped;
  }

  return null;
}

/**
 * Greedy farthest-jump shortcut smoother over a valid joint-space path.
 */
export function shortcutJointPath(tools, path, safetyMargin = DEFAULT_SAFETY_MARGIN) {
  if (!path || path.length <= 2) return path;
  const smoothed = [path[0]];
  let i = 0;
  while (i < path.length - 1) {
    let jumped = false;
    for (let j = path.length - 1; j > i + 1; j--) {
      if (isSegmentFree(tools, path[i], path[j], safetyMargin)) {
        smoothed.push(path[j]);
        i = j;
        jumped = true;
        break;
      }
    }
    if (!jumped) {
      i++;
      smoothed.push(path[i]);
    }
  }
  return smoothed;
}

/**
 * Plan a collision-free joint-space trajectory from `qStart` to `qGoal`.
 *
 * @returns {{ ok: boolean, path?: number[][], strategy?: string, message?: string }}
 */
export function planJointPath(tools, qStart, qGoal, env, options = {}) {
  const safetyMargin = options.safetyMargin ?? DEFAULT_SAFETY_MARGIN;
  const speedScale = options.speedScale ?? 1.0;
  const yawHint = options.yawHint ?? 0;
  const robotSpec = tools.getRobotSpec();

  if (maxJointDiff(qStart, qGoal) < 1e-4) {
    return { ok: true, path: [qStart], strategy: 'noop' };
  }

  // 1. Direct path fast-check
  if (isSegmentFree(tools, qStart, qGoal, safetyMargin)) {
    return { ok: true, path: [qStart, qGoal], strategy: 'direct' };
  }

  // 2. Build candidate nodes from workspace + obstacle geometry
  const pStart = tools.computeFK(qStart).data.tcp.position;
  const pGoal = tools.computeFK(qGoal).data.tcp.position;
  const candidatePoints = generateCandidatePoints(pStart, pGoal, env);
  const nodes = buildRoadmapNodes(tools, qStart, qGoal, candidatePoints, yawHint, safetyMargin);

  // 3. Cost-optimal 1-hop corridor check (finds shortest-time/lowest-joint 2-segment detour)
  const oneHop = findBestOneHopPath(tools, nodes, qStart, qGoal, robotSpec, speedScale, safetyMargin);
  if (oneHop) {
    return { ok: true, path: oneHop, strategy: 'optimal-1hop' };
  }

  // 4. Multi-hop Lazy PRM / Dijkstra
  const roadmapPath = searchLazyRoadmap(tools, nodes, robotSpec, speedScale, safetyMargin);
  if (roadmapPath) {
    const smoothed = shortcutJointPath(tools, roadmapPath, safetyMargin);
    return { ok: true, path: smoothed, strategy: 'lazy-roadmap' };
  }

  // 5. Deterministic 6-DOF RRT-Connect fallback
  const rrtPath = rrtConnectFallback(tools, qStart, qGoal, robotSpec, safetyMargin);
  if (rrtPath) {
    const smoothed = shortcutJointPath(tools, rrtPath, safetyMargin);
    return { ok: true, path: smoothed, strategy: 'rrt-connect' };
  }

  // 6. Retry with zero extra safety margin if tight clearance blocked 4mm margin
  if (safetyMargin > 0) {
    return planJointPath(tools, qStart, qGoal, env, { ...options, safetyMargin: 0 });
  }

  return {
    ok: false,
    message: 'Unable to find a collision-free joint path between start and goal configurations.',
  };
}
