import { calibrationTab } from './views-calibration.js';
import { icon, escapeHtml, safeCssToken, safeHref, statusBadge, armLabel, modelLabel, formatDuration, formatTermination, formatVector, formatNumber, syntaxJson } from './lib.js';
import { conversationTab } from './views-conversation.js';
import { actionTimeline } from './views-action-links.js';
import { evidenceKind, physicalStep } from './step-location.js';
import { renderFrameScrubber } from './frame-scrubber.js';
import {
  analyzeEpisodeTrajectory,
  frameStage,
  stageTone,
  renderEpisodeQualityBar,
  renderTelemetryStrip,
  renderSpatialPathCard,
  locateOverlayMarkup,
  renderFrameContextSidebar,
  renderVideoActionBar,
} from './trajectory-viz.js';

export function frameLabel(frame, position, count) {
  if (!frame) return 'No locatable camera frame';
  const step = physicalStep(frame);
  return `Frame ${frame.index ?? position} · ${position + 1} / ${count} · ${step === null ? 'Simulation step unrecorded' : `Simulation step ${step}`}`;
}

export function stepNotice(selection) {
  if (!selection) return '';
  const { requestedStep, actualStep, frameIndex, match, evidence, invalidStep } = selection;
  const request = requestedStep === null ? '' : `Requested simulation step ${requestedStep}. `;
  const actual = frameIndex === null ? 'No locatable camera frame for this simulation step. ' : `Showing ${actualStep === null ? 'unrecorded simulation step' : `actual simulation step ${actualStep}`}. `;
  const relation = match === 'nearest' ? 'Exact frame missing; showing nearest recorded frame. Camera views and evidence below correspond to the actual step, not the requested step. ' : match === 'exact' ? 'Exact simulation step matched. ' : '';
  const proof = { action: 'Action tool result located.', receipt: 'Execution receipt located.', observation: 'Observation tool evidence only; does not prove robot arm motion.', none: 'No matching tool evidence.' }[evidence] || 'No matching action evidence.';
  return `<div class="step-location-notice ${match === 'nearest' || match === 'unavailable' || invalidStep ? 'warning' : ''}" role="status">${escapeHtml((invalidStep ? 'Invalid step: must be a non-negative integer; step jump skipped. ' : request) + actual + relation + proof)}</div>`;
}

function gripperMeter(actual, cmd = null) {
  if (typeof actual !== 'number' || !Number.isFinite(actual)) return '—';
  const pct = Math.max(0, Math.min(100, actual * 100));
  const cmdPct = typeof cmd === 'number' && Number.isFinite(cmd) ? Math.max(0, Math.min(100, cmd * 100)) : null;
  const stateTag = actual >= 0.85 ? 'open' : actual <= 0.05 ? 'closed' : 'holding?';
  const tone = actual >= 0.85 ? 'neutral' : actual <= 0.05 ? 'warning' : 'success';
  return `<div class="gripper-meter">
    <div class="gripper-track"><div class="gripper-fill ${tone}" style="width:${pct.toFixed(1)}%"></div>${cmdPct !== null ? `<span class="gripper-cmd-tick" style="left:${cmdPct.toFixed(1)}%" title="Commanded ${cmd.toFixed(2)}"></span>` : ''}</div>
    <span class="gripper-nums mono">${actual.toFixed(3)}${cmd !== null ? ` / cmd ${cmd.toFixed(2)}` : ''} <small class="gripper-tag ${tone}">${stateTag}</small></span>
  </div>`;
}

export function cameraViews(frame, position = 0, options = {}) {
  const { episode = null, compareMode = 'single', peekPrev = false, showLocatePins = true, analysis = null } = options;
  const point = analysis?.points?.[position] || null;
  const prevExtPos = point?.prevExternalPos ?? null;
  const prevWristPos = point?.prevWristPos ?? null;
  const prevExtFrame = episode && prevExtPos !== null ? episode.frames?.[prevExtPos] : null;
  const prevWristFrame = episode && prevWristPos !== null ? episode.frames?.[prevWristPos] : null;

  // Before / After side-by-side comparison mode on matching camera (never mixes wrist vs external)
  if (compareMode === 'prev' && frame) {
    const useExt = Boolean(frame.external_image && prevExtFrame?.external_image);
    const useWrist = !useExt && Boolean(frame.wrist_image && prevWristFrame?.wrist_image);
    if (useExt || useWrist) {
      const cam = useExt ? 'external' : 'wrist';
      const camShort = useExt ? 'EXT' : 'WRIST';
      const camName = useExt ? 'External camera' : 'Wrist camera';
      const prevFrame = useExt ? prevExtFrame : prevWristFrame;
      const prevPos = useExt ? prevExtPos : prevWristPos;
      const prevStep = physicalStep(prevFrame);
      const curStep = physicalStep(frame);
      const prevUrl = safeHref(prevFrame[`${cam}_image`]);
      const curUrl = safeHref(frame[`${cam}_image`]);
      const prevDesc = `Before (${camName}) · Frame ${prevFrame.index ?? prevPos} · ${prevStep === null ? 'Step unrecorded' : `Step ${prevStep}`}`;
      const curDesc = `${camName} · Frame ${frame.index ?? position} · ${curStep === null ? 'Simulation step unrecorded' : `Simulation step ${curStep}`}`;
      const overlay = curUrl ? locateOverlayMarkup(frame, cam, analysis, showLocatePins) : '';
      return `<div class="camera-panel compare-before">
          <span class="camera-label compare-tag-before">BEFORE (${camShort}) · F${escapeHtml(prevFrame.index ?? prevPos)}${prevStep !== null ? ` · S${escapeHtml(prevStep)}` : ''}</span>
          ${prevUrl ? `<img id="before-image" class="camera-image" data-camera-image="before" hidden src="${escapeHtml(prevUrl)}" alt="${escapeHtml(prevDesc)}">` : ''}
          <div class="camera-placeholder" id="before-placeholder">${escapeHtml(prevUrl ? `Loading ${prevDesc}` : `${prevDesc}: image unavailable`)}</div>
          <span class="camera-pixel-readout mono" hidden></span>
        </div>
        <div class="camera-panel compare-after">
          <span class="camera-label compare-tag-after">AFTER (${camShort}) · F${escapeHtml(frame.index ?? position)}${curStep !== null ? ` · S${escapeHtml(curStep)}` : ''}</span>
          ${curUrl ? `<img id="${cam}-image" class="camera-image" data-camera-image="${cam}" hidden src="${escapeHtml(curUrl)}" alt="${escapeHtml(curDesc)}">${overlay}` : ''}
          <div class="camera-placeholder" id="${cam}-placeholder">${escapeHtml(curUrl ? `Loading ${curDesc}` : `${curDesc}: image unavailable`)}</div>
          <span class="camera-pixel-readout mono" hidden></span>
        </div>`;
    }
  }

  // Dual cam view (with per-camera Flicker / Peek Previous support when holding B or toggling Prev)
  return [['external', 'EXTERNAL RGB', 'External camera', prevExtPos, prevExtFrame], ['wrist', 'WRIST RGB', 'Wrist camera', prevWristPos, prevWristFrame]]
    .map(([camera, title, label, slotPrevPos, slotPrevFrame]) => {
      const peeking = Boolean(peekPrev && slotPrevFrame && slotPrevFrame[`${camera}_image`]);
      const displayFrame = peeking ? slotPrevFrame : frame;
      const displayPos = peeking ? slotPrevPos : position;
      const step = physicalStep(displayFrame);
      const where = displayFrame ? `Frame ${displayFrame.index ?? displayPos} · ${step === null ? 'Simulation step unrecorded' : `Simulation step ${step}`}` : 'No matching frame';
      const url = safeHref(displayFrame?.[`${camera}_image`]);
      const description = `${label} · ${where}`;
      const overlay = url && !peeking ? locateOverlayMarkup(displayFrame, camera, analysis, showLocatePins) : '';
      const peekBadge = peeking ? `<span class="camera-peek-badge">PEEK PREV · F${escapeHtml(displayFrame.index ?? displayPos)}${step !== null ? ` · S${escapeHtml(step)}` : ''}</span>` : '';
      return `<div class="camera-panel${peeking ? ' is-peeking' : ''}"><span class="camera-label">${title}</span>${peekBadge}${url ? `<img id="${camera}-image" class="camera-image" data-camera-image="${camera}" hidden src="${escapeHtml(url)}" alt="${escapeHtml(description)}">${overlay}` : ''}<div class="camera-placeholder" id="${camera}-placeholder">${escapeHtml(url ? `Loading ${description}` : `${description}: image not recorded for this frame`)}</div><span class="camera-pixel-readout mono" hidden></span></div>`;
    }).join('');
}

export function renderEpisodeLoading(id) {
  return `<button class="back-link" data-action="go-episodes">${icon('arrowLeft')}Back to Episodes</button><div class="loading-panel"><div class="boot-spinner"></div><div>Loading trajectory and events for <span class="mono">${escapeHtml(id)}</span>…</div></div>`;
}

function attemptSwitcher(episode) {
  if (!Array.isArray(episode.attempts) || episode.attempts.length <= 1) return '';
  const buttons = episode.attempts
    .filter((a) => a.has_session)
    .map((a) => {
      const targetId = a.public_episode_key || a.episode_key;
      const isCurrent = a.attempt_id === episode.attempt_id;
      const badge = a.selected ? ' ★' : (a.classification ? ` (${a.classification})` : '');
      return `<button class="button small ${isCurrent ? 'primary' : ''}" data-action="open-episode" data-id="${escapeHtml(targetId)}" ${isCurrent ? 'aria-current="page"' : ''}>${escapeHtml(a.attempt_id)}${escapeHtml(badge)}</button>`;
    })
    .join('');
  return buttons ? `<div class="attempt-switcher" style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;align-items:center"><span class="meta-label" style="margin-right:4px">Attempts:</span>${buttons}</div>` : '';
}

function episodeHeader(episode) {
  const convCount = episode.conversation?.messages?.length ?? episode.conversation_messages ?? null;
  const turnsText = episode.model_calls != null
    ? (convCount != null ? `${episode.model_calls} model turns (${convCount} conv msgs) · ` : `${episode.model_calls} model turns · `)
    : '';
  const videoHref = safeHref(episode.video);
  return `<button class="back-link" data-action="go-episodes">${icon('arrowLeft')}Back to Episodes</button>
    <header class="episode-header"><div class="page-header" style="margin-bottom:0"><div class="page-heading"><div class="episode-title-line"><h1 class="page-title">${escapeHtml(episode.episode)}</h1>${statusBadge(episode.success)}</div><div class="episode-meta"><span>${icon('robot')}${escapeHtml(armLabel(episode.arm))}</span><span>${icon('database')}Init state ${escapeHtml(episode.init)}</span><span>${icon('activity')}${escapeHtml(turnsText)}${escapeHtml(episode.actions ?? '—')} ${episode.format === 'work_dir' ? 'tool events' : 'actions'} · ${escapeHtml(formatNumber(episode.steps))} sim steps</span><span>${icon('clock')}${escapeHtml(formatDuration(episode.wall_seconds))}</span><span>${icon('code')}${escapeHtml(modelLabel(episode.model))}</span>${episode.attempt_id ? `<span>Attempt ${escapeHtml(episode.attempt_id)}</span>` : ''}</div>${attemptSwitcher(episode)}</div><div class="page-actions"><button class="button" data-action="copy-episode-link">${icon('link')}Copy current link</button>${videoHref ? `<a class="button primary" href="${escapeHtml(videoHref)}" target="_blank" rel="noopener">${icon('video')}Open video</a>` : ''}</div></div></header>`;
}

function tabs(episode, active) {
  const items = [
    ['conversation', 'Conversation', episode.conversation?.messages?.length || 0],
    ...(episode.calibration ? [['calibration', 'Calibration', '']] : []),
    ['requests', 'Model Input', episode.model_calls ?? ''],
    ['trajectory', 'Frames', episode.frames.length],
    ['video', 'Video', ''],
    ['events', 'Events', episode.timeline.length],
    ['raw', 'Raw JSON', ''],
  ];
  return `<nav class="tabs" aria-label="Episode detail tabs">${items.map(([id, label, count]) => `<button class="tab ${active === id ? 'active' : ''}" data-action="episode-tab" data-tab="${escapeHtml(id)}">${escapeHtml(label)}${count !== '' ? `<span class="tab-count">${escapeHtml(count)}</span>` : ''}</button>`).join('')}</nav>`;
}

export function actionPanel(frame, point = null, analysis = null) {
  const observation = frame?.observation;
  const action = frame?.action;
  if (!frame) return '';
  const step = physicalStep(frame);

  // Rich physical execution telemetry from work_dir trajectory.jsonl (move / grasp / release / hold)
  if (frame.execution) {
    const exec = frame.execution;
    const stage = String(exec.tool || 'action');
    const isMove = stage === 'move';
    const badges = [];
    if (exec.profile) badges.push(`<span class="exec-chip neutral">${escapeHtml(exec.profile)}</span>`);
    if (exec.pose_reached === true) badges.push('<span class="exec-chip success">REACHED</span>');
    else if (exec.pose_reached === false) badges.push(`<span class="exec-chip warning">UNREACHED${exec.stop_reason ? ` · ${escapeHtml(exec.stop_reason)}` : ''}</span>`);
    else if (exec.stop_reason) badges.push(`<span class="exec-chip neutral">${escapeHtml(exec.stop_reason)}</span>`);
    if (point?.lowMotion) badges.push('<span class="exec-chip warning">LOW MOTION</span>');
    if (point?.repeatedTarget) badges.push('<span class="exec-chip warning">REPEATED TARGET</span>');
    if (observation?.ended === true) badges.push('<span class="exec-chip success">ENDED</span>');

    const posErrMm = typeof exec.position_error_m === 'number' ? exec.position_error_m * 1000 : null;
    const tolMm = typeof exec.position_tolerance_m === 'number' ? exec.position_tolerance_m * 1000 : null;
    const oriRad = typeof exec.orientation_error_rad === 'number' ? exec.orientation_error_rad : null;
    const oriTolRad = typeof exec.orientation_tolerance_rad === 'number' ? exec.orientation_tolerance_rad : null;
    const actualGrip = typeof observation?.arms?.arm?.gripper === 'number' ? observation.arms.arm.gripper : exec.actual_gripper;
    const cmdGrip = typeof observation?.arms?.arm?.gripper_command === 'number' ? observation.arms.arm.gripper_command : exec.target_gripper;
    const deltaHtml = point?.deltaMm != null
      ? `<span class="${point.lowMotion ? 'warning-text' : ''}">${point.deltaMm.toFixed(1)} mm</span>`
      : '—';
    const deltaRotRad = point?.deltaRotRad ?? (typeof exec.stop_evidence?.total_rotation_rad === 'number' ? exec.stop_evidence.total_rotation_rad : null);
    const stopEv = exec.stop_evidence && typeof exec.stop_evidence === 'object' ? exec.stop_evidence : null;
    const stopEvParts = [];
    if (stopEv) {
      if (typeof stopEv.total_translation_m === 'number') stopEvParts.push(`Δpos ${(stopEv.total_translation_m * 1000).toFixed(1)} mm`);
      if (typeof stopEv.total_rotation_rad === 'number') stopEvParts.push(`Δrot ${(stopEv.total_rotation_rad * 180 / Math.PI).toFixed(1)}°`);
      if (typeof stopEv.position_reached === 'boolean') stopEvParts.push(`pos:${stopEv.position_reached ? 'ok' : 'no'}`);
      if (typeof stopEv.orientation_reached === 'boolean') stopEvParts.push(`ori:${stopEv.orientation_reached ? 'ok' : 'no'}`);
      if (Array.isArray(stopEv.remaining_delta_xyz)) stopEvParts.push(`rem ${formatVector(stopEv.remaining_delta_xyz)}`);
    }

    return `<div class="action-panel-header">
        <span class="action-stage stage-tone-${safeCssToken(stageTone(stage))}">${escapeHtml(stage)}</span>
        <div class="exec-badges">${badges.join('')}</div>
        <span class="action-index">Frame ${escapeHtml(frame.index)}${step !== null ? ` · Simulation step ${escapeHtml(step)}` : ''}${frame.remaining_steps != null ? ` · ${escapeHtml(frame.remaining_steps)} left` : ''}</span>
      </div>
      <div class="action-content">
        ${isMove ? `
          <div><div class="meta-label">Target position (m)</div><div class="action-value">${formatVector(exec.target_position)}</div></div>
          <div><div class="meta-label">Actual position (m)</div><div class="action-value">${formatVector(exec.actual_position ?? observation?.eef_pos)}</div></div>
          <div><div class="meta-label">Position error</div><div class="action-value ${exec.pose_reached === false ? 'warning-text' : ''}">${posErrMm === null ? '—' : `${posErrMm.toFixed(1)} mm`}${tolMm !== null ? ` <small>/ tol ${tolMm.toFixed(0)} mm</small>` : ''}</div></div>
          <div><div class="meta-label">Step ΔEEF</div><div class="action-value">${deltaHtml}</div></div>
          ${deltaRotRad !== null && deltaRotRad >= 0.01 ? `<div><div class="meta-label">Step ΔRot</div><div class="action-value">${deltaRotRad.toFixed(3)} <small>rad (${(deltaRotRad * 180 / Math.PI).toFixed(1)}°)</small></div></div>` : ''}
          <div><div class="meta-label">Executed steps</div><div class="action-value">${escapeHtml(exec.steps_executed ?? '—')}${exec.requested_steps != null ? ` <small>/ ${escapeHtml(exec.requested_steps)} max</small>` : ''}</div></div>
          <div><div class="meta-label">Gripper (actual / cmd)</div><div class="action-value">${gripperMeter(actualGrip, cmdGrip)}</div></div>
          ${oriRad !== null ? `<div><div class="meta-label">Orientation error</div><div class="action-value">${oriRad.toFixed(4)} <small>rad (${(oriRad * 180 / Math.PI).toFixed(1)}°)${oriTolRad !== null ? ` / tol ${(oriTolRad * 180 / Math.PI).toFixed(1)}°` : ''}</small></div></div>` : ''}
          ${stopEvParts.length ? `<div><div class="meta-label">Stop evidence</div><div class="action-value mono">${escapeHtml(stopEvParts.join(' · '))}</div></div>` : ''}
        ` : `
          <div><div class="meta-label">Gripper (actual / cmd)</div><div class="action-value">${gripperMeter(actualGrip, cmdGrip)}</div></div>
          <div><div class="meta-label">EEF position (m)</div><div class="action-value">${formatVector(observation?.eef_pos ?? exec.actual_position)}</div></div>
          <div><div class="meta-label">Executed steps</div><div class="action-value">${escapeHtml(exec.steps_executed ?? '—')}${exec.requested_steps != null ? ` <small>/ ${escapeHtml(exec.requested_steps)} req</small>` : ''}</div></div>
          <div><div class="meta-label">Step ΔEEF</div><div class="action-value">${deltaHtml}</div></div>
          <div><div class="meta-label">Stop reason</div><div class="action-value">${escapeHtml(exec.stop_reason || '—')}</div></div>
          <div><div class="meta-label">Remaining budget</div><div class="action-value">${escapeHtml(frame.remaining_steps ?? '—')} <small>steps</small></div></div>
        `}
      </div>`;
  }

  // Triangulation locate geometry card
  if (frame.locate) {
    const loc = frame.locate;
    const g = loc.geometry || {};
    const valid = g.valid !== false;
    const extObs = (loc.observations || []).find(o => /agentview|scene/i.test(o.camera || ''));
    const wristObs = (loc.observations || []).find(o => /eye_in_hand|wrist/i.test(o.camera || ''));
    const reprojVals = Array.isArray(g.reprojection_errors_px)
      ? g.reprojection_errors_px
      : (g.reprojection_errors_px && typeof g.reprojection_errors_px === 'object'
        ? Object.values(g.reprojection_errors_px)
        : []);
    const reproj = reprojVals.length
      ? `${reprojVals.map(v => Number(v).toFixed(2)).join(' / ')} px`
      : '—';
    return `<div class="action-panel-header">
        <span class="action-stage stage-tone-info">LOCATE · ${escapeHtml(loc.method || 'triangulate')}</span>
        <div class="exec-badges">
          <span class="exec-chip ${valid ? 'success' : 'danger'}">${valid ? 'GEOMETRY VALID' : 'GEOMETRY INVALID'}</span>
          ${g.reasons?.length ? `<span class="exec-chip danger">${escapeHtml(g.reasons.join(', '))}</span>` : ''}
        </div>
        <span class="action-index">Frame ${escapeHtml(frame.index)}${loc.source_state_version != null ? ` · Source state v${escapeHtml(loc.source_state_version)}` : ''}</span>
      </div>
      <div class="action-content">
        <div><div class="meta-label">Triangulated 3D point (m)</div><div class="action-value">${formatVector(g.point_xyz)}</div></div>
        <div><div class="meta-label">Ray angle</div><div class="action-value">${typeof g.ray_angle_deg === 'number' ? `${g.ray_angle_deg.toFixed(1)}°` : '—'}</div></div>
        <div><div class="meta-label">Reprojection error</div><div class="action-value ${!valid ? 'danger-text' : ''}">${reproj}${typeof g.max_allowed_reprojection_error_px === 'number' ? ` <small>≤ ${g.max_allowed_reprojection_error_px} px</small>` : ''}</div></div>
        <div><div class="meta-label">External pixel (${escapeHtml(loc.coordinate_order || 'row_col')})</div><div class="action-value">${extObs?.pixel ? escapeHtml(`[${extObs.pixel.join(', ')}]`) : '—'}</div></div>
        <div><div class="meta-label">Wrist pixel (${escapeHtml(loc.coordinate_order || 'row_col')})</div><div class="action-value">${wristObs?.pixel ? escapeHtml(`[${wristObs.pixel.join(', ')}]`) : '—'}</div></div>
      </div>`;
  }

  const kind = evidenceKind(action ? { name: action.command?.stage || 'act' } : { name: 'observe' });
  if (!action || kind === 'observation') {
    const armGrip = observation?.arms?.arm?.gripper;
    const armCmd = observation?.arms?.arm?.gripper_command;
    const snapLocates = frame.snapshot_id ? (analysis?.locatesBySnapshot?.get(frame.snapshot_id) || []) : [];
    return `<div class="action-panel-header"><span class="action-stage">${escapeHtml(frame.tool_name || 'OBSERVATION')}</span>${snapLocates.length ? `<div class="exec-badges"><span class="exec-chip info">${snapLocates.length} locate target${snapLocates.length > 1 ? 's' : ''} on snapshot</span></div>` : ''}<span class="action-index">Frame ${escapeHtml(frame.index)}${step !== null ? ` · Simulation step ${escapeHtml(step)}` : ''}</span></div><div class="action-content"><div><div class="meta-label">EEF position</div><div class="action-value">${formatVector(observation?.eef_pos)}</div></div><div><div class="meta-label">${typeof armGrip === 'number' ? 'Gripper (actual / cmd)' : 'Gripper qpos'}</div><div class="action-value">${typeof armGrip === 'number' ? gripperMeter(armGrip, armCmd) : formatVector(observation?.gripper_qpos, 4)}</div></div><div><div class="meta-label">${point?.deltaMm != null ? 'Step ΔEEF' : 'Actions remaining'}</div><div class="action-value">${point?.deltaMm != null ? `${point.deltaMm.toFixed(1)} mm` : escapeHtml(observation?.actions_remaining ?? '—')}</div></div></div>`;
  }
  if (kind === 'request' || kind === 'receipt') return `<div class="action-panel-header"><span class="action-stage">${kind === 'request' ? 'MODEL REQUEST' : 'EXECUTION RECEIPT'}</span><span class="action-index">Frame ${escapeHtml(frame.index)}</span></div><div class="no-action">${kind === 'request' ? 'Model requests and HTTP errors do not count as robot arm motion evidence.' : 'This frame comes from an execution receipt; refer to the linked tool result for action outcomes. Wait calls are not counted as extra actions.'}</div>`;
  const command = action.command || {};
  const feedback = action.feedback || {};
  return `<div class="action-panel-header"><span class="action-stage">${escapeHtml(command.stage || 'ACTION')}</span><span class="action-index">${Number.isInteger(action.call) ? `call ${action.call}` : `action ${escapeHtml(frame.index)}`} · Frame ${escapeHtml(frame.index)}${step !== null ? ` · Simulation step ${escapeHtml(step)}` : ''}</span></div><div class="action-content">
    <div><div class="meta-label">${command.distance !== undefined ? 'Requested distance' : command.target ? 'Requested target' : 'Requested delta'}</div><div class="action-value">${command.distance !== undefined ? escapeHtml(command.distance) : formatVector(command.target ?? command.translation_delta_m ?? command.delta)} <small>m</small></div></div>
    <div><div class="meta-label">Actual delta</div><div class="action-value">${formatVector(feedback.actual_delta)} <small>m</small></div></div>
    <div><div class="meta-label">Resolved target</div><div class="action-value">${formatVector(feedback.resolved_target)}</div></div>
    <div><div class="meta-label">Gripper</div><div class="action-value">${escapeHtml(command.gripper ?? '—')}</div></div>
    <div><div class="meta-label">Executed steps</div><div class="action-value">${escapeHtml(feedback.executed_steps ?? feedback.steps_executed ?? '—')}</div></div>
    <div><div class="meta-label">Target error</div><div class="action-value">${feedback.target_error_m === undefined ? '—' : `${(feedback.target_error_m * 1000).toFixed(2)} mm`}</div></div>
    ${command.rotation_delta_rotvec_rad || command.eef_quat ? `
    <div><div class="meta-label">${command.eef_quat ? 'Requested absolute eef_quat (xyzw)' : 'Requested world rotation (rotvec, rad)'}</div><div class="action-value">${formatVector(command.eef_quat ?? command.rotation_delta_rotvec_rad, 4)}</div></div>
    <div><div class="meta-label">Actual world rotation (rotvec, rad)</div><div class="action-value">${formatVector(feedback.actual_rotation_rotvec_rad, 4)}</div></div>
    <div><div class="meta-label">Target quaternion (xyzw)</div><div class="action-value">${formatVector(feedback.target_quaternion_xyzw, 4)}</div></div>
    <div><div class="meta-label">End quaternion (xyzw)</div><div class="action-value">${formatVector(feedback.end_quaternion_xyzw, 4)}</div></div>
    <div><div class="meta-label">Orientation error</div><div class="action-value">${feedback.orientation_error_rad === undefined ? '—' : `${Number(feedback.orientation_error_rad).toFixed(4)} rad`}</div></div>` : ''}
  </div>`;
}

function stepList(episode, current, options = {}) {
  const { sidebarMode = 'steps', stepFilter = 'all', analysis = analyzeEpisodeTrajectory(episode) } = options;
  const hasPhysical = analysis.summary.physicalCount > 0;
  const items = episode.frames.map((frame, position) => ({ frame, position, point: analysis.points[position] }))
    .filter(({ point }) => stepFilter !== 'physical' || point?.isPhysical);

  const body = sidebarMode === 'context'
    ? `<div class="step-list context-pane" id="frame-context-body">${renderFrameContextSidebar(episode, current, analysis)}</div>`
    : `<div class="step-list" id="step-list">${items.map(({ frame, position, point }) => {
        const stage = point?.stage || frameStage(frame);
        const tone = stageTone(stage);
        const step = physicalStep(frame);
        const badges = [];
        if (point?.poseReached === false && point?.posErrorMm !== null) badges.push(`<span class="step-pill warning">${point.posErrorMm.toFixed(0)}mm</span>`);
        else if (point?.lowMotion) badges.push('<span class="step-pill neutral">low Δ</span>');
        if (point?.repeatedTarget) badges.push('<span class="step-pill warning">repeat</span>');
        if (stage === 'grasp' && point?.gripper !== null) badges.push(`<span class="step-pill success">g${point.gripper.toFixed(2)}</span>`);
        if (stage === 'locate' && point?.locate?.geometry?.valid === false) badges.push('<span class="step-pill danger">invalid</span>');
        const subParts = [
          step === null ? 'Unrecorded step' : `Step ${step}`,
          `F${frame.index ?? position}`,
          point?.deltaMm != null && point.deltaMm >= 0.5 ? `Δ${point.deltaMm.toFixed(0)}mm` : '',
        ].filter(Boolean);
        const thumbUrl = safeHref(frame.external_image || frame.wrist_image);
        return `<button class="step-item ${position === current ? 'active' : ''}" data-action="select-frame" data-frame="${position}" data-step-item="${position}">
          <span class="step-rail"><span class="step-dot tone-${safeCssToken(tone)}">${escapeHtml(frame.index ?? position)}</span></span>
          <span class="step-info">
            <span class="step-title-row"><span class="step-title">${escapeHtml(stage)}</span>${badges.join('')}</span>
            <span class="step-subtitle">${escapeHtml(subParts.join(' · '))}</span>
          </span>
          ${thumbUrl ? `<img class="step-thumb" src="${escapeHtml(thumbUrl)}" loading="lazy" alt="">` : ''}
        </button>`;
      }).join('')}</div>`;

  return `<aside class="card step-sidebar">
    <div class="card-header step-sidebar-header">
      <div class="segmented" role="group" aria-label="Sidebar panel">
        <button class="segment ${sidebarMode === 'steps' ? 'active' : ''}" data-action="sidebar-mode" data-mode="steps" aria-pressed="${sidebarMode === 'steps'}">Steps</button>
        <button class="segment ${sidebarMode === 'context' ? 'active' : ''}" data-action="sidebar-mode" data-mode="context" aria-pressed="${sidebarMode === 'context'}">Context</button>
      </div>
      ${sidebarMode === 'steps' && hasPhysical ? `<div class="step-filter-pills">
        <button class="step-filter-btn ${stepFilter === 'all' ? 'active' : ''}" data-action="step-filter" data-filter="all">All ${episode.frames.length}</button>
        <button class="step-filter-btn ${stepFilter === 'physical' ? 'active' : ''}" data-action="step-filter" data-filter="physical">Phys ${analysis.summary.physicalCount}</button>
      </div>` : `<span class="card-meta">${episode.frames.length} frames</span>`}
    </div>
    ${body}
  </aside>`;
}

function trajectory(episode, current, viewOpts = {}) {
  const analysis = analyzeEpisodeTrajectory(episode);
  const frame = current === null ? null : episode.frames[current];
  const point = Number.isInteger(current) ? analysis.points[current] : null;
  const max = Math.max(0, episode.frames.length - 1);
  const compareMode = viewOpts.compareMode || 'single';
  const peekPrev = Boolean(viewOpts.peekPrev);
  const showLocatePins = viewOpts.showLocatePins !== false;
  const hasCompare = Boolean(frame && ((frame.external_image && point?.prevExternalPos !== null) || (!frame.external_image && frame.wrist_image && point?.prevWristPos !== null)));
  const hasPrev = Boolean(point && (point.prevExternalPos !== null || point.prevWristPos !== null));
  const hasLocates = analysis.summary.locateCount > 0;

  return `<div class="trajectory-layout">
    <div class="trajectory-main-col">
      <section class="card viewer-card">
        <div class="viewer-toolbar">
          <span class="viewer-title">Multi-view observation</span>
          <span class="status-badge ${episode.execution_verified ? 'success' : 'neutral'}">${episode.execution_verified ? 'VERIFIED' : 'UNVERIFIED'}</span>
          ${episode.frames.length > 1 ? `<div class="viewer-mode-controls">
            <div class="segmented" role="group" aria-label="Camera layout mode">
              <button class="segment ${compareMode === 'single' ? 'active' : ''}" data-action="compare-mode" data-mode="single" aria-pressed="${compareMode === 'single'}">Dual cam</button>
              <button class="segment ${compareMode === 'prev' ? 'active' : ''}" data-action="compare-mode" data-mode="prev" aria-pressed="${compareMode === 'prev'}" ${hasCompare ? '' : 'disabled'} title="Side-by-side comparison with previous frame of the same camera">Before / After</button>
            </div>
            <button class="button small ghost peek-btn ${peekPrev ? 'active' : ''}" data-action="toggle-peek-prev" aria-pressed="${peekPrev}" ${hasPrev ? '' : 'disabled'} title="Toggle or hold B key to flicker previous frame">${icon('layers')}Prev (B)</button>
            ${hasLocates ? `<button class="button small ghost pin-btn ${showLocatePins ? 'active' : ''}" data-action="toggle-locate-pins" aria-pressed="${showLocatePins}" title="Toggle triangulation locate pixel pins">${icon('crosshair')}Locate pins</button>` : ''}
          </div>` : ''}
          <span class="viewer-step" id="frame-label">${escapeHtml(frameLabel(frame, current, episode.frames.length))}</span>
        </div>
        <div class="camera-grid" id="camera-grid">${cameraViews(frame, current, { episode, compareMode, peekPrev, showLocatePins, analysis })}</div>
        <div class="playback-bar">
          <div class="playback-controls"><button class="icon-button" data-action="first-frame" title="First frame" aria-label="First frame">${icon('skipBack')}</button><button class="icon-button" data-action="previous-frame" title="Previous frame" aria-label="Previous frame">${icon('chevronLeft')}</button><button class="play-button" data-action="toggle-play" id="play-button" title="Play / Pause" aria-label="Play or pause" ${episode.frames.length < 2 ? 'disabled' : ''}>${icon('play')}</button><button class="icon-button" data-action="next-frame" title="Next frame" aria-label="Next frame">${icon('chevronRight')}</button><button class="icon-button" data-action="last-frame" title="Last frame" aria-label="Last frame">${icon('skipForward')}</button><span class="playback-time" id="playback-time">${frame ? current : '—'} / ${max}</span></div>
          ${renderTelemetryStrip(episode, current, analysis)}
          ${renderFrameScrubber(episode, current)}
        </div>
        <div class="action-panel" id="action-panel">${actionPanel(frame, point, analysis)}</div>
      </section>
      ${renderSpatialPathCard(episode, current, analysis)}
    </div>
    ${stepList(episode, current, { ...viewOpts, analysis })}
  </div>`;
}

function videoTab(episode, analysis = analyzeEpisodeTrajectory(episode)) {
  const videoHref = safeHref(episode.video);
  const posterHref = safeHref(episode.poster);
  if (!videoHref) {
    return `<section class="card"><div class="card-header"><div class="card-title">${icon('video')}Rollout video</div></div><div class="empty-state">${icon('video')}<div>No rollout video recorded for this episode.</div></div></section>`;
  }
  const syncBar = renderVideoActionBar(episode, analysis);
  return `<section class="card"><div class="card-header"><div class="card-title">${icon('video')}Rollout video</div><span class="card-meta">${escapeHtml(episode.actions ?? '—')} ${episode.format === 'work_dir' ? 'tool events' : 'actions'} · ${escapeHtml(episode.steps ?? '—')} simulation steps</span></div><div class="video-shell${syncBar ? ' video-shell-split' : ''}"><div class="video-stage"><video id="rollout-video" class="video-player" controls preload="metadata" playsinline ${posterHref ? `poster="${escapeHtml(posterHref)}"` : ''} src="${escapeHtml(videoHref)}">Your browser does not support video playback.</video><div class="video-caption">${escapeHtml(episode.episode)} · ${escapeHtml(formatTermination(episode.termination))} · Official success: <span class="${episode.success ? 'success-text' : 'danger-text'}">${escapeHtml(Boolean(episode.success))}</span></div></div>${syncBar ? `<div class="video-sync-col">${syncBar}</div>` : ''}</div></section>`;
}

function eventDetail(event) {
  if (event.type === 'agent_message' || event.type === 'error') return `<div class="agent-message">${escapeHtml(event.text || '')}</div>`;
  return `<div class="meta-label">Arguments</div><pre class="json-block">${syntaxJson(event.arguments || {})}</pre>${event.error ? `<div class="meta-label" style="margin-top:12px">Error</div><div class="agent-message danger-text">${escapeHtml(event.error)}</div>` : ''}${event.result ? `<div class="meta-label" style="margin-top:12px">Result · image payloads omitted</div><pre class="json-block">${syntaxJson(event.result)}</pre>` : ''}`;
}

function eventsTab(episode) {
  return `<section class="card"><div class="card-header"><div class="card-title">${icon('activity')}Event timeline</div><span class="card-meta">${episode.timeline.length} completed items</span></div><div class="event-list">${episode.timeline.map((event, index) => `<article class="event-item" data-event="${index}"><button class="event-summary" data-action="toggle-event"><span class="event-type-icon ${event.type === 'agent_message' ? 'agent' : event.type === 'error' ? 'error' : ''}">${icon(event.type === 'agent_message' ? 'message' : event.type === 'error' ? 'info' : 'tool')}</span><span><span class="event-heading">${escapeHtml(event.title)}</span><span class="event-subheading" style="display:block">${escapeHtml(event.server || event.type)} · ${escapeHtml(event.id || `item_${index}`)}</span></span><span class="event-status"><span class="${event.status === 'error' || event.status === 'failed' ? 'danger-text' : 'success-text'}">${escapeHtml(event.status)}</span>${icon('chevronRight', 'event-chevron')}</span></button><div class="event-detail">${eventDetail(event)}</div></article>`).join('')}</div></section>`;
}

function rawTab(episode) {
  const { frames, timeline, final_message, conversation, ...summary } = episode;
  const raw = { ...summary, final_message, frame_count: frames.length, event_count: timeline.length, message_count: conversation?.messages?.length || 0 };
  return `<section class="card"><div class="raw-toolbar"><span class="card-title">${icon('code')}Episode summary</span><span class="card-meta">Images and event payloads load on demand</span><button class="button small" data-action="download-episode">${icon('download')}Download full JSON</button></div>${(episode.raw_records || []).map(name => `<p><a href="/api/episodes/${encodeURIComponent(episode.episode)}/records/${encodeURIComponent(name)}">Download full ${escapeHtml(name)}</a></p>`).join('')}<pre class="raw-view">${syntaxJson(raw)}</pre></section>`;
}

export function sameTaskSwitcherBar(episode, peers = []) {
  if (!Array.isArray(peers) || peers.length < 2) return '';
  const taskLabel = episode?.task || '';
  const pills = peers.map((peer) => {
    const cls = ['same-task-pill'];
    if (peer.isCurrent) cls.push('active');
    if (peer.outcome === 'pass' || peer.outcome === 'success') cls.push('pass');
    else if (peer.outcome === 'fail' || peer.outcome === 'failure') cls.push('fail');
    else if (peer.outcome === 'invalid') cls.push('invalid');
    else if (peer.outcome === 'running') cls.push('running');
    const mark = (peer.outcome === 'pass' || peer.outcome === 'success')
      ? '✓'
      : (peer.outcome === 'fail' || peer.outcome === 'failure')
        ? '✗'
        : peer.outcome === 'invalid'
          ? '!'
          : '·';
    const baseTag = peer.isBaseline ? '<span class="same-task-tag">[BASE]</span>' : '';
    const repTag = peer.repeatLabel ? `<span class="same-task-tag">${escapeHtml(peer.repeatLabel)}</span>` : '';
    const stepsTag = peer.steps != null ? `<span class="same-task-tag">· ${escapeHtml(String(peer.steps))}st</span>` : '';
    const inner = `<span class="same-task-mark">${mark}</span><span class="same-task-name">${escapeHtml(peer.runName)}</span>${repTag}${baseTag}${stepsTag}`;
    if (!peer.episodeId || peer.hasTrace === false) {
      return `<span class="${cls.join(' ')}" style="opacity:0.6;cursor:default" title="No recorded trace for ${escapeHtml(peer.runName)}">${inner}</span>`;
    }
    return `<button type="button" class="${cls.join(' ')}" data-action="switch-same-task-episode" data-id="${escapeHtml(peer.episodeId)}" ${peer.isCurrent ? 'aria-current="page"' : ''} title="Switch to ${escapeHtml(peer.runName)} (${escapeHtml(peer.outcome || 'unknown')})">${inner}</button>`;
  }).join('');
  return `<div class="same-task-bar" role="navigation" aria-label="Same task in compared runs">
    <span class="same-task-label">${icon('compare')}<span>Same task${taskLabel ? ` · ${escapeHtml(taskLabel)}` : ''}:</span></span>
    <div class="same-task-pills">${pills}</div>
    <a class="button small ghost" href="#/compare">← Comparison</a>
  </div>`;
}

function requestsTab(episode) {
  const standaloneHref = `/static/trace/requests.html?episode=${encodeURIComponent(episode.episode)}`;
  return `<section class="card inline-requests-card" id="inline-requests-host" data-episode-id="${escapeHtml(episode.episode)}">
    <div class="card-header">
      <div class="card-title">${icon('code')}Model Input · Recorded Requests</div>
      <a class="button small ghost" href="${escapeHtml(standaloneHref)}" target="_blank" rel="noopener">Open full page</a>
    </div>
    <p class="inline-requests-notice">Shows the full archived context for each request: system instructions, conversation history, tool calls and results, images, and tool definitions. Request indices do not equal action numbers.</p>
    <div class="inline-requests-bar">
      <button type="button" class="button small" data-req-el="previous" aria-label="Previous request">Previous</button>
      <button type="button" class="button small" data-req-el="next" aria-label="Next request">Next</button>
      <label class="inline-requests-select-label">Request <select class="select" data-req-el="select" aria-label="Select request"></select></label>
      <a class="button small ghost" data-req-el="download" hidden>Download raw JSON</a>
      <button type="button" class="button small ghost" data-req-el="expand">Expand all</button>
      <button type="button" class="button small ghost" data-req-el="collapse">Collapse all</button>
      <label class="inline-requests-raw-toggle"><input type="checkbox" data-req-el="raw"> View raw archived JSON</label>
    </div>
    <p class="inline-requests-status" data-req-el="status" role="status">Loading request list…</p>
    <div class="inline-requests-body" data-req-el="content"></div>
  </section>`;
}

export function renderEpisode(episode, activeTab = 'conversation', currentFrame = 0, conversationRole = 'all', linkedActionId = null, selection = null, viewOpts = {}) {
  const analysis = analyzeEpisodeTrajectory(episode);
  let content;
  if (activeTab === 'conversation') content = conversationTab(episode, conversationRole, linkedActionId);
  else if (activeTab === 'calibration') content = calibrationTab(episode);
  else if (activeTab === 'requests') content = requestsTab(episode);
  else if (activeTab === 'video') content = videoTab(episode, analysis);
  else if (activeTab === 'events') content = eventsTab(episode);
  else if (activeTab === 'raw') content = rawTab(episode);
  else content = trajectory(episode, currentFrame, viewOpts);
  const finalMessage = episode.final_message && activeTab === 'trajectory' ? `<section class="card" style="margin-top:14px"><div class="card-header"><div class="card-title">${icon('message')}Agent final message</div></div><div class="card-body"><div class="agent-message">${escapeHtml(episode.final_message)}</div></div></section>` : '';
  const linkedTimeline = ['conversation', 'trajectory'].includes(activeTab) ? actionTimeline(episode, linkedActionId, activeTab === 'conversation' ? 'conversation' : 'frames') : '';
  const body = activeTab === 'conversation' ? content + linkedTimeline : content + linkedTimeline;
  return `${episodeHeader(episode)}${sameTaskSwitcherBar(episode, viewOpts.sameTaskPeers)}${renderEpisodeQualityBar(episode, analysis)}${tabs(episode, activeTab)}<div id="step-location">${stepNotice(selection)}</div>${body}${finalMessage}<div class="footer-note">${icon('info')}This page displays only recorded trace observations and official outcomes; agent self-reports are not treated as proof of task success.</div>`;
}
