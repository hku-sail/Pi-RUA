import { icon, escapeHtml, formatVector, safeHref } from './lib.js';
import { evidenceForFrame, evidenceKind, framePosition, physicalStep, toolReceipt } from './step-location.js';

export function actionLinks(episode) {
  return episode?.conversation?.action_links || [];
}

export function actionLinkById(episode, id) {
  return actionLinks(episode).find((link) => link.id === id) || null;
}

export function actionLinkForFrame(episode, frame) {
  return frame == null ? null : evidenceForFrame(episode, Number(frame));
}

export function actionLinkLabel(link, compact = false, episode = null) {
  if (!link) return 'No linked action';
  const kind = evidenceKind(link, episode);
  if (kind === 'request') return 'Model request / HTTP error';
  if (kind === 'receipt') return `Tool result · ${link.frame == null ? 'no frame' : `F${link.frame}`}`;
  if (kind === 'tool') return `${link.name || 'Tool'} · ${link.frame == null ? 'no frame' : `F${link.frame}`}`;
  if (Number.isInteger(link.call)) return `Call ${link.call} · ${link.frame === null ? 'no frame' : `F${link.frame}`}`;
  if (link.kind === 'observe') {
    if (link.frame === 0) return compact ? 'Start' : 'Initial observation';
    return compact ? `Obs ${link.frame ?? '—'}` : `Observation at Frame ${link.frame ?? '—'}`;
  }
  if (link.frame === null) return compact ? 'Act · no frame' : 'Act without a new frame';
  return compact ? `A${link.frame}` : `Action ${link.frame}`;
}

function formatRotateSpec(rot) {
  if (!rot || typeof rot !== 'object') return '—';
  const axis = rot.axis ? String(rot.axis) : '?';
  const ang = typeof rot.angle_rad === 'number' && Number.isFinite(rot.angle_rad)
    ? `${rot.angle_rad.toFixed(2)} rad (${(rot.angle_rad * 180 / Math.PI).toFixed(0)}°)`
    : (rot.angle_deg != null ? `${rot.angle_deg}°` : '?');
  const frame = rot.frame ? ` ${rot.frame}` : '';
  return `${axis} ${ang}${frame}`;
}

function formatActionCommand(rawArgs) {
  if (typeof rawArgs === 'string') {
    const snippet = rawArgs.length > 96 ? `${rawArgs.slice(0, 96)}…` : rawArgs;
    return `<span class="warning-text">invalid JSON args <b class="mono">${escapeHtml(snippet)}</b></span>`;
  }
  const args = rawArgs && typeof rawArgs === 'object' ? rawArgs : {};
  if (Array.isArray(args.targets) && args.targets.length) {
    const t0 = args.targets[0] && typeof args.targets[0] === 'object' ? args.targets[0] : {};
    const parts = [];
    if (Array.isArray(t0.position)) parts.push(`<span>pos <b class="mono">${escapeHtml(formatVector(t0.position))}</b></span>`);
    if (t0.rotate && typeof t0.rotate === 'object') parts.push(`<span>rotate <b class="mono">${escapeHtml(formatRotateSpec(t0.rotate))}</b></span>`);
    if (!Array.isArray(t0.position) && !t0.rotate && Array.isArray(t0.pose)) parts.push(`<span>pose <b class="mono">${escapeHtml(formatVector(t0.pose.slice(0, 3)))}</b></span>`);
    if (t0.gripper !== undefined || args.gripper !== undefined) parts.push(`<span>gripper <b class="mono">${escapeHtml(t0.gripper ?? args.gripper)}</b></span>`);
    if (args.profile) parts.push(`<span>profile <b class="mono">${escapeHtml(args.profile)}</b></span>`);
    if (args.max_steps !== undefined || args.steps !== undefined) parts.push(`<span>max steps <b class="mono">${escapeHtml(args.max_steps ?? args.steps)}</b></span>`);
    if (parts.length) return parts.join('');
  }
  return `<span>${args.distance !== undefined ? `distance <b class="mono">${escapeHtml(args.distance)} m</b>` : `Δ <b class="mono">${escapeHtml(formatVector(args.delta))}</b>`}</span><span>gripper <b class="mono">${escapeHtml(args.gripper ?? '—')}</b></span><span>requested steps <b class="mono">${escapeHtml(args.steps ?? args.max_steps ?? '—')}</b></span>`;
}

export function actionFocus(episode, link, mode = 'conversation') {
  if (!link) {
    return `<div class="linked-empty">${icon('info')}<span>${mode === 'frames' ? 'No matching tool evidence for this frame; actions or request records from other frames are not reused.' : 'Select a tool record above to highlight the linked Assistant decision, Tool result, and camera frame.'}</span></div>`;
  }
  const rawArgs = link.arguments;
  const kind = evidenceKind(link, episode);
  const position = kind === 'request' ? null : framePosition(episode, link.frame);
  const linkedFrame = position === null ? null : episode.frames[position];
  const step = physicalStep(linkedFrame);
  const noFrame = !linkedFrame;
  const frameText = noFrame ? 'No linked camera frame' : `Frame ${link.frame} · ${step === null ? 'Simulation step unrecorded' : `Simulation step ${step}`}`;
  const receipt = toolReceipt(episode, link);
  const kindLabel = { action: 'ACTION CALL', observation: 'OBSERVATION', receipt: 'EXECUTION RECEIPT', request: 'MODEL REQUEST', tool: 'TOOL' }[kind];
  const camera = (url, label) => {
    const safeUrl = safeHref(url);
    return safeUrl ? `<img src="${escapeHtml(safeUrl)}" alt="${label} · ${escapeHtml(frameText)}">` : `<div class="linked-camera-missing">${label}<br>Not recorded</div>`;
  };
  const media = mode === 'conversation' && !noFrame ? `<button class="linked-focus-media" data-action="linked-open-frame" title="Open ${escapeHtml(frameText)}">${camera(linkedFrame.external_image, 'External camera')}${camera(linkedFrame.wrist_image, 'Wrist camera')}<span>${icon('camera')}${escapeHtml(frameText)}</span></button>` : '';
  return `<div class="linked-focus ${noFrame ? 'no-frame' : ''}">
    <div class="linked-focus-main"><div class="linked-focus-heading"><span class="linked-focus-kind">${escapeHtml(kindLabel)}</span><strong>${escapeHtml(actionLinkLabel(link, false, episode))}</strong><span class="linked-stage">${escapeHtml(link.stage || link.kind)}</span>${link.status === 'failed' || link.status === 'error' ? '<span class="message-flag failed">failed</span>' : ''}</div>
      <div class="linked-flow"><button data-action="linked-scroll-message" data-target="conversation-message-${escapeHtml(link.assistant_index)}"><span class="flow-role assistant">A</span><span><small>DECISION</small>Assistant #${escapeHtml(link.assistant_index + 1)}</span>${icon('chevronRight')}</button><span class="linked-flow-arrow">→</span>${link.tool_index === null ? '<span class="linked-flow-missing">Tool result missing</span>' : `<button data-action="linked-scroll-message" data-target="conversation-message-${escapeHtml(link.tool_index)}"><span class="flow-role tool">T</span><span><small>TOOL RESULT</small>Tool #${escapeHtml(link.tool_index + 1)}</span>${icon('chevronRight')}</button>`}<span class="linked-flow-arrow">→</span>${noFrame ? `<span class="linked-flow-missing">${icon('xCircle')}No frame</span>` : `<button data-action="linked-open-frame"><span class="flow-role frame">F</span><span><small>CAMERA</small>${escapeHtml(frameText)}</span>${icon('chevronRight')}</button>`}</div>
      <div class="linked-command">${kind === 'action' ? formatActionCommand(rawArgs) : `<span>${kind === 'request' ? 'Model request or HTTP error; does not serve as robot arm motion evidence.' : kind === 'receipt' ? 'Execution receipt; wait calls themselves are not additional robot arm actions.' : 'Observation or tool record; not counted as a robot arm action.'}</span>`}${noFrame ? '<span class="warning-text">No linked new camera frame; conversation anchor preserved only</span>' : `<span>${escapeHtml(frameText)}</span>`}</div>
      ${mode === 'frames' && receipt ? `<details class="linked-evidence" open><summary>Tool result · ${escapeHtml(link.name || link.kind)} · Tool #${escapeHtml(receipt.index + 1)}</summary><pre>${escapeHtml(typeof receipt.content === 'string' ? receipt.content : JSON.stringify(receipt.content, null, 2))}</pre></details>` : ''}
      <div class="linked-focus-actions">${mode === 'frames' ? `<button class="button small" data-action="linked-show-conversation">${icon('message')}View linked conversation</button>` : ''}${!noFrame && mode === 'conversation' ? `<button class="button small" data-action="linked-open-frame">${icon('camera')}Open linked camera frame</button>` : ''}</div>
    </div>${media}</div>`;
}

export function actionTimeline(episode, selectedId = null, mode = 'conversation') {
  const links = actionLinks(episode);
  if (!links.length) return '';
  const selected = actionLinkById(episode, selectedId);
  return `<section class="card linked-actions-card"><div class="linked-actions-header"><div class="linked-actions-title">${icon('activity')}<strong>Linked tool evidence</strong><span>Assistant → Tool result → Frame</span><span class="linked-count">${links.length} records</span></div><div class="linked-actions-controls"><button class="icon-button" data-action="linked-navigate" data-direction="-1" title="Previous linked step">${icon('chevronLeft')}</button><button class="icon-button" data-action="linked-navigate" data-direction="1" title="Next linked step">${icon('chevronRight')}</button>${mode === 'conversation' ? `<button class="button small ghost" data-action="linked-clear" ${selected ? '' : 'disabled'}>Clear selection</button>` : '<span class="linked-count">Following current frame</span>'}</div></div>
    <div class="linked-action-track" id="linked-action-track">${links.map((link) => {
      const active = selected?.id === link.id;
      const failed = link.status === 'failed' || link.status === 'error';
      const kind = evidenceKind(link, episode);
      const label = kind === 'request' ? 'MODEL REQUEST' : kind === 'receipt' ? 'RECEIPT' : kind === 'observation' ? (link.frame === 0 ? 'START' : 'OBSERVE') : String(link.stage || 'TOOL').toUpperCase();
      return `<button class="linked-action-node ${active ? 'active' : ''} ${failed ? 'failed' : ''} ${link.frame === null ? 'no-frame' : ''}" data-action="select-linked-action" data-action-link="${escapeHtml(link.id)}" data-link-id="${escapeHtml(link.id)}" aria-pressed="${active}" title="Assistant #${escapeHtml(link.assistant_index + 1)} → Tool ${link.tool_index === null ? 'missing' : `#${escapeHtml(link.tool_index + 1)}`} → ${link.frame === null ? 'no frame' : `Frame ${escapeHtml(link.frame)}`}"><span class="linked-node-top"><span class="linked-node-sequence">${escapeHtml(String(link.sequence + 1).padStart(2, '0'))}</span><span class="linked-node-label">${escapeHtml(label)}</span></span><span class="linked-node-name">${escapeHtml(actionLinkLabel(link, true, episode))}</span><span class="linked-node-flow"><b>A${escapeHtml(link.assistant_index + 1)}</b><i>→</i><b>T${link.tool_index === null ? '—' : escapeHtml(link.tool_index + 1)}</b><i>→</i><b>${link.frame === null || kind === 'request' ? 'no frame' : `F${escapeHtml(link.frame)}`}</b></span></button>`;
    }).join('')}</div><div id="linked-action-focus">${actionFocus(episode, selected, mode)}</div></section>`;
}
