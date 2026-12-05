import { physicalStep } from './step-location.js';

const analysisCache = new WeakMap();

const PHYSICAL_STAGES = new Set(['move', 'grasp', 'release', 'hold', 'act', 'act_pose', 'absolute_target']);
const MOTION_STAGES = new Set(['move', 'act', 'act_pose', 'absolute_target']);

function vec3(v) {
  if (!Array.isArray(v) || v.length < 3) return null;
  const x = Number(v[0]);
  const y = Number(v[1]);
  const z = Number(v[2]);
  return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) ? [x, y, z] : null;
}

function vec4(v) {
  if (!Array.isArray(v) || v.length < 4) return null;
  const q = [Number(v[0]), Number(v[1]), Number(v[2]), Number(v[3])];
  return q.every(Number.isFinite) ? q : null;
}

function dist3(a, b) {
  if (!a || !b) return null;
  const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  return Number.isFinite(d) ? d : null;
}

function quatAngleRad(a, b) {
  const qa = vec4(a);
  const qb = vec4(b);
  if (!qa || !qb) return null;
  const na = Math.hypot(qa[0], qa[1], qa[2], qa[3]);
  const nb = Math.hypot(qb[0], qb[1], qb[2], qb[3]);
  if (na < 1e-8 || nb < 1e-8) return null;
  const dot = Math.abs((qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]) / (na * nb));
  const ang = 2 * Math.acos(Math.min(1, dot));
  return Number.isFinite(ang) ? ang : null;
}

function readGripper(frame) {
  const arm = frame?.observation?.arms?.arm;
  if (typeof arm?.gripper === 'number' && Number.isFinite(arm.gripper)) return arm.gripper;
  if (typeof frame?.execution?.actual_gripper === 'number' && Number.isFinite(frame.execution.actual_gripper)) {
    return frame.execution.actual_gripper;
  }
  const q = frame?.observation?.gripper_qpos;
  if (Array.isArray(q) && q.length >= 2) {
    const a = Number(q[0]);
    const b = Number(q[1]);
    if (Number.isFinite(a) && Number.isFinite(b)) {
      return Math.max(0, Math.min(1, (Math.abs(a) + Math.abs(b)) / 0.08));
    }
  }
  return null;
}

function readGripperCmd(frame) {
  const arm = frame?.observation?.arms?.arm;
  if (typeof arm?.gripper_command === 'number' && Number.isFinite(arm.gripper_command)) return arm.gripper_command;
  if (typeof frame?.execution?.target_gripper === 'number' && Number.isFinite(frame.execution.target_gripper)) {
    return frame.execution.target_gripper;
  }
  const cmdGrip = frame?.action?.command?.gripper;
  if (typeof cmdGrip === 'number' && Number.isFinite(cmdGrip)) return cmdGrip;
  if (cmdGrip === 'close') return 0;
  if (cmdGrip === 'open') return 1;
  return null;
}

export function frameStage(frame) {
  if (!frame) return 'observe';
  return frame.execution?.tool || frame.tool_name || frame.action?.command?.stage || 'observe';
}

export function stageTone(stage) {
  if (stage === 'grasp') return 'success';
  if (stage === 'release') return 'purple';
  if (stage === 'locate') return 'info';
  if (stage === 'hold') return 'warning';
  if (MOTION_STAGES.has(stage)) return 'brand';
  return 'neutral';
}

export function analyzeEpisodeTrajectory(episode) {
  if (!episode || typeof episode !== 'object') {
    return { points: [], locatesBySnapshot: new Map(), summary: { frameCount: 0, hasTelemetry: false } };
  }
  if (analysisCache.has(episode)) return analysisCache.get(episode);

  const frames = Array.isArray(episode.frames) ? episode.frames : [];
  const points = [];
  const locatesBySnapshot = new Map();

  let prevPos = null;
  let prevQuat = null;
  let prevMoveTarget = null;
  let prevMoveTargetQuat = null;
  let prevVisualPos = null;
  let prevExternalPos = null;
  let prevWristPos = null;
  let pathLengthM = 0;
  let moveCount = 0;
  let graspCount = 0;
  let releaseCount = 0;
  let holdCount = 0;
  let locateCount = 0;
  let invalidLocates = 0;
  let unreachedMoves = 0;
  let repeatedTargets = 0;
  let lowMotionCount = 0;
  let dualCamCount = 0;
  const posErrorsMm = [];
  const zVals = [];
  const deltaValsMm = [];
  const gripVals = [];

  for (let i = 0; i < frames.length; i += 1) {
    const frame = frames[i];
    const stage = frameStage(frame);
    const isPhysical = PHYSICAL_STAGES.has(stage);
    const step = physicalStep(frame);
    const pos = vec3(
      frame?.observation?.eef_pos ||
        frame?.observation?.arms?.arm?.control_pose?.position ||
        frame?.execution?.actual_position,
    );
    let deltaM = null;
    if (pos) {
      zVals.push(pos[2]);
      if (prevPos) {
        deltaM = dist3(pos, prevPos);
        if (deltaM !== null) {
          pathLengthM += deltaM;
          deltaValsMm.push(deltaM * 1000);
        }
      }
      prevPos = pos;
    }
    const quat =
      vec4(frame?.execution?.actual_quaternion) || vec4(frame?.observation?.arms?.arm?.control_pose?.quaternion);
    let deltaRotRad = null;
    if (quat) {
      if (prevQuat) deltaRotRad = quatAngleRad(quat, prevQuat);
      prevQuat = quat;
    }
    if (deltaRotRad === null && typeof frame?.execution?.stop_evidence?.total_rotation_rad === 'number') {
      deltaRotRad = frame.execution.stop_evidence.total_rotation_rad;
    }

    const gripper = readGripper(frame);
    const gripperCmd = readGripperCmd(frame);
    if (gripper !== null) gripVals.push(gripper);
    if (frame?.external_image && frame?.wrist_image) dualCamCount += 1;

    const targetPos = vec3(
      frame?.execution?.target_position || frame?.action?.feedback?.resolved_target || frame?.action?.command?.target,
    );
    const targetQuat = vec4(frame?.execution?.target_quaternion);
    const rawErrM =
      typeof frame?.execution?.position_error_m === 'number'
        ? frame.execution.position_error_m
        : typeof frame?.action?.feedback?.target_error_m === 'number'
          ? frame.action.feedback.target_error_m
          : null;
    const posErrorMm = rawErrM !== null && Number.isFinite(rawErrM) ? rawErrM * 1000 : null;
    const rawTolM = typeof frame?.execution?.position_tolerance_m === 'number' ? frame.execution.position_tolerance_m : null;
    const posTolMm = rawTolM !== null && Number.isFinite(rawTolM) ? rawTolM * 1000 : null;
    const poseReached = typeof frame?.execution?.pose_reached === 'boolean' ? frame.execution.pose_reached : null;
    const stepsExecuted =
      frame?.execution?.steps_executed ?? frame?.action?.feedback?.steps_executed ?? frame?.action?.feedback?.executed_steps ?? null;
    const requestedSteps = frame?.execution?.requested_steps ?? null;
    const stopReason = frame?.execution?.stop_reason || null;

    let repeatedTarget = false;
    const rotSmall = deltaRotRad === null || deltaRotRad < 0.05;
    const lowMotion = Boolean(MOTION_STAGES.has(stage) && deltaM !== null && deltaM < 0.01 && rotSmall);

    if (MOTION_STAGES.has(stage)) {
      moveCount += 1;
      if (poseReached === false) unreachedMoves += 1;
      if (posErrorMm !== null) posErrorsMm.push(posErrorMm);
      if (lowMotion) lowMotionCount += 1;
      if (targetPos && prevMoveTarget) {
        const gap = dist3(targetPos, prevMoveTarget);
        const qGap = targetQuat && prevMoveTargetQuat ? quatAngleRad(targetQuat, prevMoveTargetQuat) : null;
        const rotUnchanged = qGap === null || qGap < 0.05;
        if (gap !== null && gap < 0.002 && rotUnchanged) {
          repeatedTarget = true;
          repeatedTargets += 1;
        }
      }
      if (targetPos) prevMoveTarget = targetPos;
      if (targetQuat) prevMoveTargetQuat = targetQuat;
    } else if (stage === 'grasp') {
      graspCount += 1;
    } else if (stage === 'release') {
      releaseCount += 1;
    } else if (stage === 'hold') {
      holdCount += 1;
    }

    const locate = frame?.locate || null;
    if (locate || stage === 'locate') {
      locateCount += 1;
      if (locate?.geometry?.valid === false) invalidLocates += 1;
      const snap = locate?.source_snapshot_id || frame?.snapshot_id;
      if (snap && locate?.observations?.length) {
        if (!locatesBySnapshot.has(snap)) locatesBySnapshot.set(snap, []);
        const list = locatesBySnapshot.get(snap);
        list.push({
          framePos: i,
          frameId: frame.index ?? i,
          label: `L${list.length + 1}`,
          observations: locate.observations,
          geometry: locate.geometry || null,
          coordinate_order: locate.coordinate_order || 'row_col',
        });
      }
    }

    points.push({
      position: i,
      frameId: frame?.index ?? i,
      step,
      stage,
      isPhysical,
      pos,
      z: pos ? pos[2] : null,
      deltaM,
      deltaMm: deltaM !== null ? deltaM * 1000 : null,
      deltaRotRad,
      deltaRotDeg: deltaRotRad !== null ? (deltaRotRad * 180) / Math.PI : null,
      gripper,
      gripperCmd,
      targetPos,
      posErrorMm,
      posTolMm,
      poseReached,
      stepsExecuted,
      requestedSteps,
      stopReason,
      repeatedTarget,
      lowMotion,
      locate,
      prevVisualPos,
      prevExternalPos,
      prevWristPos,
      hasExternal: Boolean(frame?.external_image),
      hasWrist: Boolean(frame?.wrist_image),
    });

    if (frame?.external_image || frame?.wrist_image) prevVisualPos = i;
    if (frame?.external_image && stage !== 'locate') prevExternalPos = i;
    else if (frame?.external_image && prevExternalPos === null) prevExternalPos = i;
    if (frame?.wrist_image && stage !== 'locate') prevWristPos = i;
    else if (frame?.wrist_image && prevWristPos === null) prevWristPos = i;
  }

  const lastStateFrame = [...frames].reverse().find((f) => typeof f?.observation?.ended === 'boolean');
  const summary = {
    frameCount: frames.length,
    physicalCount: moveCount + graspCount + releaseCount + holdCount,
    moveCount,
    graspCount,
    releaseCount,
    holdCount,
    locateCount,
    invalidLocates,
    unreachedMoves,
    repeatedTargets,
    lowMotionCount,
    dualCamCount,
    pathLengthM: zVals.length ? pathLengthM : null,
    maxPosErrorMm: posErrorsMm.length ? Math.max(...posErrorsMm) : null,
    meanPosErrorMm: posErrorsMm.length ? posErrorsMm.reduce((s, v) => s + v, 0) / posErrorsMm.length : null,
    minZ: zVals.length ? Math.min(...zVals) : null,
    maxZ: zVals.length ? Math.max(...zVals) : null,
    maxDeltaMm: deltaValsMm.length ? Math.max(...deltaValsMm) : null,
    minGripper: gripVals.length ? Math.min(...gripVals) : null,
    maxGripper: gripVals.length ? Math.max(...gripVals) : null,
    hasTelemetry: zVals.length >= 2 || gripVals.length >= 2,
    hasSpatial: zVals.length >= 2,
    ended: lastStateFrame ? lastStateFrame.observation.ended : null,
    maxStep: points.reduce((m, p) => (p.step !== null && p.step > m ? p.step : m), 0),
  };

  const result = { points, locatesBySnapshot, summary };
  analysisCache.set(episode, result);
  return result;
}

function cameraMatchesObservation(cameraSlot, obsCamera) {
  const name = String(obsCamera || '').toLowerCase();
  if (cameraSlot === 'external') return name === 'agentview' || name === 'triangulate_agentview' || name === 'scene';
  return name === 'robot0_eye_in_hand' || name === 'triangulate_robot0_eye_in_hand' || name === 'wrist';
}

export function locatePinsForCamera(frame, cameraSlot, analysis) {
  if (!frame) return [];
  const size = frame.image_sizes?.[cameraSlot];
  const width = Array.isArray(size) && size[0] > 0 ? Number(size[0]) : 320;
  const height = Array.isArray(size) && size[1] > 0 ? Number(size[1]) : 320;
  const pins = [];

  const entries = frame.locate
    ? [
        {
          label: 'LOC',
          isSelf: true,
          observations: frame.locate.observations || [],
          geometry: frame.locate.geometry || null,
          coordinate_order: frame.locate.coordinate_order || 'row_col',
        },
      ]
    : frame.snapshot_id
      ? analysis?.locatesBySnapshot?.get(frame.snapshot_id) || []
      : [];

  for (const item of entries) {
    const obs = (item.observations || []).find((o) => cameraMatchesObservation(cameraSlot, o.camera));
    if (!obs || !Array.isArray(obs.pixel) || obs.pixel.length < 2) continue;
    const isRowCol = (item.coordinate_order || 'row_col') === 'row_col';
    const px = isRowCol ? Number(obs.pixel[1]) : Number(obs.pixel[0]);
    const py = isRowCol ? Number(obs.pixel[0]) : Number(obs.pixel[1]);
    if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
    pins.push({
      label: item.label,
      isSelf: Boolean(item.isSelf),
      px,
      py,
      row: Math.round(py),
      col: Math.round(px),
      xPct: (px / width) * 100,
      yPct: (py / height) * 100,
      valid: item.geometry?.valid !== false,
      xyz: Array.isArray(item.geometry?.point_xyz) ? item.geometry.point_xyz : null,
      rayDeg: typeof item.geometry?.ray_angle_deg === 'number' ? item.geometry.ray_angle_deg : null,
      reproj: Array.isArray(item.geometry?.reprojection_errors_px)
        ? item.geometry.reprojection_errors_px
        : item.geometry?.reprojection_errors_px && typeof item.geometry.reprojection_errors_px === 'object'
          ? Object.values(item.geometry.reprojection_errors_px)
          : null,
    });
  }
  return pins;
}
