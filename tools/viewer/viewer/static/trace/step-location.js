// Physical steps, stored frame IDs and array positions are different coordinates.
export function nonnegativeInteger(value) {
  if (typeof value === 'string' && !/^\d+$/.test(value)) return null;
  if (typeof value !== 'string' && typeof value !== 'number') return null;
  const number = Number(value);
  return Number.isSafeInteger(number) && number >= 0 ? number : null;
}

export function physicalStep(frame) {
  for (const value of [frame?.observation?.native_steps, frame?.native_steps, frame?.simulation_frame]) {
    const step = nonnegativeInteger(value);
    if (step !== null) return step;
  }
  return null;
}

export function framePosition(episode, frameId) {
  const id = nonnegativeInteger(frameId);
  if (id === null) return null;
  const position = (episode?.frames || []).findIndex((frame, index) => (frame.index ?? index) === id);
  return position < 0 ? null : position;
}

export function toolReceipt(episode, link) {
  if (!Number.isInteger(link?.tool_index)) return null;
  const message = episode?.conversation?.messages?.find(item => item.index === link.tool_index);
  if (message?.role !== 'tool') return null;
  if (message.tool_call_id && link.call_id && message.tool_call_id !== link.call_id) return null;
  return message;
}

export function evidenceKind(link, episode) {
  if (!link) return 'none';
  const name = String(link.name || link.stage || link.kind || '').split('__').pop().split('.').pop().toLowerCase();
  const receipt = toolReceipt(episode, link);
  const transportError = /\bHTTP\s*(?:status\s*)?429\b|\bToo Many Requests\b|["'](?:status_code|http_status)["']\s*:\s*429\b|\brate_limit(?:_error|_exceeded)?\b/i;
  if (/^(?:request|model_request|request_error|http_error|provider_error|429)$/.test(name)
      || /request|http|provider/.test(link.kind || '')
      || [link.status_code, link.http_status, receipt?.status_code].includes(429)
      || transportError.test(String(link.error || '') + '\n' + String(receipt?.content || ''))) return 'request';
  if (['wait_for_tool', 'wait_for_tools', 'get_tool_result'].includes(name)) return 'receipt';
  if (link.kind === 'observe' || ['observe', 'capture_scene', 'view_env_state', 'locate'].includes(name)) return 'observation';
  if (['act', 'act_pose', 'move', 'grasp', 'release', 'hold', 'actor_act', 'absolute_target'].includes(name)) return 'action';
  return 'tool';
}

const evidenceRank = { action: 3, receipt: 2, observation: 1 };

export function evidenceForFrame(episode, position) {
  const frame = episode?.frames?.[position];
  if (!frame) return null;
  const id = frame.index ?? position;
  return (episode.conversation?.action_links || [])
    .filter(link => link.frame === id && toolReceipt(episode, link) && evidenceRank[evidenceKind(link, episode)])
    .sort((a, b) => evidenceRank[evidenceKind(b, episode)] - evidenceRank[evidenceKind(a, episode)]
      || (b.sequence ?? 0) - (a.sequence ?? 0))[0] || null;
}

export function selectionForFrame(episode, position, requestedStep = null) {
  const frame = episode?.frames?.[position];
  const actualStep = physicalStep(frame);
  const link = frame ? evidenceForFrame(episode, position) : null;
  return {
    requestedStep, actualStep, frameIndex: frame ? position : null,
    match: !frame ? 'unavailable' : requestedStep === null ? 'current' : actualStep === requestedStep ? 'exact' : 'nearest',
    linkId: link?.id ?? null, evidence: evidenceKind(link, episode),
  };
}

export function resolveStep(episode, requestedStep, frameHint = null) {
  const candidates = (episode?.frames || []).map((frame, index) => ({ frame, index, step: physicalStep(frame) }))
    .filter(item => item.step !== null && (item.frame.external_image || item.frame.wrist_image));
  const hinted = candidates.find(item => item.index === frameHint && item.step === requestedStep);
  candidates.sort((a, b) => Math.abs(a.step - requestedStep) - Math.abs(b.step - requestedStep)
    || a.step - b.step
    || (evidenceRank[evidenceKind(evidenceForFrame(episode, b.index), episode)] || 0)
      - (evidenceRank[evidenceKind(evidenceForFrame(episode, a.index), episode)] || 0)
    || a.index - b.index);
  return selectionForFrame(episode, (hinted || candidates[0])?.index ?? null, requestedStep);
}

export function readEpisodeLocation(location) {
  const params = new URLSearchParams(location.search);
  const rawStep = params.get('step');
  const step = nonnegativeInteger(rawStep);
  const message = /^conversation-message-\d+$/.test(params.get('message') || '') ? params.get('message') : null;
  const requestedTab = params.get('tab') === 'frames' ? 'trajectory' : params.get('tab');
  const tab = ['conversation', 'trajectory', 'calibration', 'requests', 'video', 'events', 'raw'].includes(requestedTab) ? requestedTab : null;
  return { step, frame: nonnegativeInteger(params.get('frame')), message,
    invalidStep: rawStep !== null && step === null,
    tab: message ? 'conversation' : tab || (step !== null ? 'trajectory' : 'conversation') };
}

export function episodePositionUrl(href, { episodeId, step = null, frame = null, tab = 'conversation', message = null }) {
  const url = new URL(href);
  for (const key of ['step', 'frame', 'tab', 'message']) url.searchParams.delete(key);
  if (nonnegativeInteger(step) !== null) url.searchParams.set('step', String(step));
  if (nonnegativeInteger(frame) !== null) url.searchParams.set('frame', String(frame));
  if (tab) url.searchParams.set('tab', tab);
  if (message) url.searchParams.set('message', message);
  url.hash = `#/episode/${encodeURIComponent(episodeId)}`;
  return url.toString();
}
