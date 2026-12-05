import { esc, escapeHtml, html, isRaw, raw, safeCssToken, safeHref, setMarkup as sharedSetMarkup } from '../shared/html.js';
import { countLabel, duration, fmt, fmtCompact, fmtPct, fmtUsd, shellQuote } from '../shared/format.js';

export { esc, escapeHtml, html, raw, safeCssToken, safeHref };
export { countLabel, duration, fmt, fmtCompact, fmtPct, fmtUsd, shellQuote };
export {
  clearCustomModelCfg,
  computeAggregateCost,
  computeUsageCost,
  getModelProfile,
  loadCustomModelCfg,
  presetForModel,
  saveCustomModelCfg,
  usageTokens,
} from './model_pricing.js';

export const $ = (id) => document.getElementById(id);

export const timeLabel = (t) =>
  t ? new Date(t * 1000).toLocaleTimeString('en-GB', { timeZone: 'Asia/Shanghai', hour12: false }) : '—';

export function relativeTime(ts) {
  if (!ts) return '—';
  const delta = Math.max(0, Date.now() / 1000 - ts);
  if (delta < 60) return 'just now';
  if (delta < 3600) return `${Math.floor(delta / 60)}m ago`;
  if (delta < 86400) return `${Math.floor(delta / 3600)}h ago`;
  if (delta < 86400 * 7) return `${Math.floor(delta / 86400)}d ago`;
  return new Date(ts * 1000).toLocaleDateString('en-GB', { month: 'short', day: 'numeric', timeZone: 'Asia/Shanghai' });
}

export const requestLabel = (id) => String(id || '').split('/').slice(-1)[0] || '—';
export const shortExchangeId = (exId) => String(exId || '').split('/').slice(-1)[0] || '';

export const ACTIVE_STATES = new Set(['running', 'deploying', 'archiving', 'retry_wait']);
export const BATCH_ACTIVE_STATES = new Set(['running', 'deploying', 'archiving', 'retry_wait', 'draining']);
export const isActiveRun = (r) => Boolean(r && ACTIVE_STATES.has(r.state));
export const isArchivedBatch = (d) =>
  Boolean(d && (d.state === 'finished' || (d.scheduler === 'dynamic_worklist' && d.state === 'completed')));

export const stateText = (s) => ({
  running: 'Running',
  pending: 'Pending',
  deploying: 'Deploying',
  archiving: 'Archiving',
  retry_wait: 'Retry wait',
  blocked: 'Blocked',
  needs_review: 'Needs review',
  draining: 'Draining',
  waiting: 'Watching',
  completed: 'Finished',
  finished: 'Finished',
  prepared: 'Ready',
  cancelled_by_user: 'Cancelled',
  interrupted: 'Interrupted',
}[s] || s || '—');

export const suiteLabel = (s) => ({
  libero_spatial: 'Spatial',
  libero_object: 'Object',
  libero_goal: 'Goal',
  libero_10: 'LIBERO-10',
}[s] || s || 'Ungrouped');

export function taskOutcome(r) {
  const archSuffix = r.archive_pending ? ` · Archiving(${r.archive_pending})` : '';
  if (r.job_state === 'RETRY_WAIT' || r.state === 'retry_wait') {
    return { label: `Retry wait${archSuffix}`, kind: 'running' };
  }
  if (r.job_state === 'BLOCKED' || r.state === 'blocked') {
    return { label: `Blocked${archSuffix}`, kind: 'unknown' };
  }
  if (r.job_state === 'NEEDS_REVIEW' || r.state === 'needs_review') {
    return { label: `Needs review${archSuffix}`, kind: 'unknown' };
  }
  if (r.job_state === 'INTERRUPTED' || r.state === 'interrupted') {
    return { label: `Interrupted${archSuffix}`, kind: 'unknown' };
  }
  if (r.accepted === false) return { label: `Invalid${archSuffix}`, kind: 'invalid' };
  if (r.state === 'completed') {
    if (r.success === true) return { label: `Passed${archSuffix}`, kind: 'success' };
    if (r.success === false) return { label: `Failed${archSuffix}`, kind: 'failure' };
    return { label: `Awaiting verdict${archSuffix}`, kind: 'unknown' };
  }
  if (isActiveRun(r)) {
    return {
      label: `${r.success === true ? 'Simulator success · finalizing' : stateText(r.state)}${archSuffix}`,
      kind: 'running',
    };
  }
  if (r.state === 'pending') return { label: `Pending${archSuffix}`, kind: 'pending' };
  return { label: `${stateText(r.state)} · Awaiting verdict${archSuffix}`, kind: 'unknown' };
}

export const errorText = (v) => (typeof v === 'string' ? v : JSON.stringify(v));

export function taskErrors(r) {
  const entries = [];
  for (const [field, label] of [
    ['failure_category', 'Failure category'],
    ['stop_reason', 'Stop reason'],
    ['error', 'Task error'],
    ['runner_error', 'Runner error'],
  ]) {
    if (r[field]) entries.push(`${label}: ${errorText(r[field])}`);
  }
  if (r.watchdog_timeout) entries.push('Runner watchdog timed out');
  if (r.exit_code != null && r.exit_code !== 0) entries.push(`Process exit code: ${r.exit_code}`);
  return entries;
}

export function prettyJson(val) {
  if (val == null || val === '') return '';
  if (typeof val !== 'string') return JSON.stringify(val, null, 2);
  const trimmed = val.trim();
  if ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
    try {
      return JSON.stringify(JSON.parse(trimmed), null, 2);
    } catch {
      return val;
    }
  }
  return val;
}

export function contextTone(ratio) {
  if (ratio == null) return '';
  if (ratio >= 0.85) return 'danger';
  if (ratio >= 0.65) return 'warn';
  return 'ok';
}

export function runActivitySummary(r) {
  if (!isActiveRun(r)) return null;
  const pendingReq = (r.requests || []).filter((q) => !q.complete && !q.error).at(-1);
  const runningCall = (r.calls || []).filter((c) => c.status === 'running' || c.status === 'dispatching').at(-1);
  if (runningCall) {
    const dur = runningCall.started_at ? ` · ${duration(Date.now() / 1000 - runningCall.started_at)}` : '';
    return { kind: 'tool', text: `Executing ${runningCall.name || 'tool'}${dur}` };
  }
  if (pendingReq) {
    return { kind: 'model', text: `Waiting model ${requestLabel(pendingReq.id)} · ${duration(pendingReq.elapsed_s)}` };
  }
  return { kind: 'state', text: `${stateText(r.state)} · ${duration(r.elapsed_s)}` };
}

export function cameraLabel(name) {
  return ({ agentview: 'External camera', robot0_eye_in_hand: 'Wrist camera' })[name] || name || 'Camera';
}

export function titleFor(run) {
  return run?.task_title || run?.instruction || run?.task || 'Untitled task';
}

export function setMarkup(el, markup) {
  if (!el) return;
  const key = isRaw(markup) ? markup.value : String(markup ?? '');
  if (el._markup === key) return;
  sharedSetMarkup(el, markup);
  el._markup = key;
}

export function formatModelLabel(model) {
  if (!model) return 'Model not recorded';
  const match = /^(.*?)(?:_reasoning_(minimal|low|medium|high|xhigh))$/i.exec(model);
  const base = match ? match[1] : model;
  if (!match) return base;
  const effort = match[2].charAt(0).toUpperCase() + match[2].slice(1).toLowerCase();
  return `${base} · ${effort}`;
}

const ENV_TURN_NAMES = new Set([
  'move', 'grasp', 'grip', 'gripper', 'release', 'hold',
  'step', 'act', 'act_pose', 'actor_act', 'absolute_target',
  'finish', 'submit_subtask',
]);

export function envTurnStats(r) {
  const calls = Array.isArray(r?.calls) ? r.calls : [];
  let total = 0;
  const counts = {};
  for (const c of calls) {
    const shortName = String(c?.name || '').split(/__|[:./]/).pop();
    if (!ENV_TURN_NAMES.has(shortName)) continue;
    total += 1;
    counts[shortName] = (counts[shortName] || 0) + 1;
  }
  const breakdown = Object.entries(counts).map(([k, v]) => `${k} ${v}`).join(' · ');
  return { total, counts, breakdown };
}

export function buildFrameGroups(frames) {
  if (!Array.isArray(frames) || !frames.length) return [];
  const groups = [];
  let current = null;
  for (const f of frames) {
    const key = `${f.batch_id || ''}::${f.call_id || ''}::${f.state_version ?? ''}::${Math.round((f.timestamp || 0) * 10)}`;
    if (!current || current.key !== key) {
      current = { key, batch_id: f.batch_id || '', state_version: f.state_version, timestamp: f.timestamp, frames: [] };
      groups.push(current);
    }
    current.frames.push(f);
  }
  return groups;
}

const actionNames = { move: 'Move', grasp: 'Grasp', release: 'Release', hold: 'Hold' };

export function actionRows(r) {
  const rows = [];
  for (const c of r.calls || []) {
    if (!Object.hasOwn(actionNames, c.name)) continue;
    const observed = r.frames.find((f) => f.call_id === c.id && Number.isInteger(f.state_version));
    let step = observed?.state_version;
    if (step == null && c.output) {
      try {
        const o = typeof c.output === 'string' ? JSON.parse(c.output) : c.output;
        step = o?.state?.native_steps;
      } catch {
        /* ignore unparseable tool output */
      }
    }
    rows.push({ id: c.id, label: actionNames[c.name], step: Number.isInteger(step) ? step : null, call: c });
  }
  return rows;
}

export function nearestGroup(groups, action) {
  let choice = -1;
  let delta = Infinity;
  for (const [i, g] of groups.entries()) {
    if (g.frames.some((f) => f.call_id === action.id)) return i;
    if (action.step == null || !Number.isInteger(g.state_version)) continue;
    const distance = Math.abs(g.state_version - action.step);
    if (distance < delta || (distance === delta && choice >= 0 && g.frames.length > groups[choice].frames.length)) {
      choice = i;
      delta = distance;
    }
  }
  return choice;
}

export function describeBatch(batch) {
  if (!batch) return '';
  const isRawBatch = String(batch.id || '').endsWith('-raw');
  const cleanName = String(batch.name || '')
    .replace(/(?:[（(]原始批次[）)]|\s*\(Original\))\s*$/i, '')
    .trim();
  const label = cleanName || String(batch.id || 'Unnamed batch');
  const livePrefix = batch.live ? '● LIVE · ' : '';
  return livePrefix + (isRawBatch ? `${label} (Original)` : label);
}

export function buildBatchLabels(batches) {
  const baseLabels = batches.map((b) => describeBatch(b));
  const counts = new Map();
  baseLabels.forEach((label) => counts.set(label, (counts.get(label) || 0) + 1));
  return batches.map((b, idx) => {
    const label = baseLabels[idx];
    if ((counts.get(label) || 0) <= 1) return label;
    const stamp = /(\d{8}T\d{6}Z)/.exec(b.name || '');
    const suffix = stamp ? stamp[1] : String(b.id || '').slice(0, 8);
    return suffix ? `${label} · ${suffix}` : label;
  });
}
