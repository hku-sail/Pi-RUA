import { icon, escapeHtml, safeCssToken, safeHref, syntaxJson } from './lib.js';
import { actionLinkById } from './views-action-links.js';

const ROLES = {
  user: 'User', assistant: 'Assistant', tool: 'Tool', system: 'System', developer: 'Developer',
};

function roleLabel(message) {
  return Object.hasOwn(ROLES, message.role) ? ROLES[message.role] : (message.role || 'Unknown role');
}

function messageType(message) {
  if (message.compaction) return 'Context compaction';
  switch (message.role) {
    case 'system': return 'System instructions';
    case 'developer': return 'Developer instructions';
    case 'user':
      return /^\s*<environment_context[\s>]/.test(message.content) ? 'Environment context' : 'User input';
    case 'tool': return 'Tool result';
    case 'assistant':
      if (message.tool_calls?.length) return 'Tool call';
      if (!message.content && message.thinking) return 'Reasoning';
      return 'Assistant reply';
    default: return 'Message';
  }
}

function excerpt(text, limit) {
  const line = text.replace(/\s+/g, ' ').trim();
  return line.length > limit ? line.slice(0, limit).trimEnd() + '…' : line;
}

function preview(message) {
  if (message.content?.trim()) return excerpt(message.content, 100);
  if (message.tool_calls?.length) return message.tool_calls.map(call => call.name).join(', ');
  if (message.images?.length) return `${message.images.length} ${message.images.length === 1 ? 'image' : 'images'}`;
  if (message.thinking) return 'Reasoning available';
  return 'No text';
}

function messageText(message, expanded) {
  const text = message.content || '';
  if (!text) return '';
  const full = `<div class="message-text">${escapeHtml(text)}</div>`;
  if (text.length <= 720 && text.split('\n').length <= 9) return full;
  return `<details class="message-fold" ${expanded ? 'open' : ''}>
    <summary><span class="message-preview">${escapeHtml(excerpt(text, 160))}</span><span class="fold-label">Full text · ${text.length} characters</span></summary>
    <div class="reader-disclosure-body">${full}</div></details>`;
}

function toolCalls(message, expanded) {
  if (!message.tool_calls?.length) return '';
  return `<div class="assistant-tool-calls">${message.tool_calls.map(call => `<details class="assistant-tool-call" ${expanded ? 'open' : ''}>
    <summary><span class="tool-call-icon">${icon('tool')}</span><span class="tool-call-name">${escapeHtml(call.name)}</span>
    <span class="tool-call-args">${escapeHtml(excerpt(JSON.stringify(call.arguments) ?? '', 90))}</span>${icon('chevronRight', 'event-chevron')}</summary>
    <div class="reader-disclosure-body"><pre class="json-block">${syntaxJson(call.arguments)}</pre></div></details>`).join('')}</div>`;
}

const CAMERA_LABELS = new Map([
  ['agentview', 'External camera'], ['External RGB', 'External camera'],
  ['robot0_eye_in_hand', 'Wrist camera'], ['Wrist RGB', 'Wrist camera'],
  ['triangulate_agentview', 'External camera (triangulation overlay)'],
  ['triangulate_robot0_eye_in_hand', 'Wrist camera (triangulation overlay)'],
]);

function receiptPayload(message) {
  if (message.role !== 'tool' || !message.content) return null;
  const raw = message.content.replace(/^Wall time:[^\n]*\r?\nOutput:\s*/, '').trim();
  try {
    const value = JSON.parse(raw);
    // MCP sometimes wraps the tool's JSON in a single text part.
    const payload = Array.isArray(value) && value.length === 1 && value[0]?.type === 'text'
      ? JSON.parse(value[0].text) : value;
    return payload && typeof payload === 'object' && !Array.isArray(payload) ? payload : null;
  } catch {
    return null;
  }
}

function receiptSummary(message, payload) {
  if (!payload) return '';
  const parts = [];
  const step = payload.state?.native_steps ?? payload.native_steps;
  if (Number.isInteger(step) && step >= 0) parts.push(`Simulation step ${step}`);
  if (Array.isArray(payload.image_cameras)) {
    const labels = payload.image_cameras.filter(name => typeof name === 'string' && name)
      .map(name => CAMERA_LABELS.get(name) || name);
    if (labels.length === 2 && labels.includes('External camera (triangulation overlay)') && labels.includes('Wrist camera (triangulation overlay)')) {
      parts.push('Triangulation overlays');
    } else if (labels.length) {
      parts.push(labels.join(', '));
    }
  }
  if (Number.isInteger(message.frame)) parts.push(`Frame ${message.frame}`);
  if (!parts.length) {
    if (typeof payload.path === 'string') parts.push(payload.path);
    else if (Array.isArray(payload.entries)) parts.push(`${payload.entries.length} directory ${payload.entries.length === 1 ? 'entry' : 'entries'}`);
    if (typeof payload.status === 'string') parts.push(`Job status: ${payload.status}`);
    if (typeof payload.method === 'string') parts.push(`Method: ${payload.method}`);
    if (payload.submitted === true) parts.push('Submitted');
    if (!parts.length && typeof payload.call_ok === 'boolean') parts.push(payload.call_ok ? 'Tool call succeeded' : 'Tool call failed');
  }
  return parts.join(' · ');
}

function media(message, payload, frame) {
  const images = message.images || [];
  const hasFrame = Number.isInteger(message.frame);
  if (!images.length && !hasFrame) return '';
  const framesAction = hasFrame ? `data-action="conversation-frame" data-frame="${message.frame}"` : '';
  const photos = images.map((image, i) => {
    const nativeLabel = CAMERA_LABELS.get(image.label);
    const camera = payload?.image_cameras?.length === images.length ? payload.image_cameras[i] : null;
    const matchedFrameLabel = image.url === frame?.external_image ? 'External camera' : image.url === frame?.wrist_image ? 'Wrist camera' : null;
    const label = escapeHtml(CAMERA_LABELS.get(camera) || nativeLabel || matchedFrameLabel || camera ||
      (image.label === 'Recorded model image' ? 'Archived image' : image.label) || 'Archived image');
    const caption = label.replace(' (triangulation overlay)', '');
    const imgUrl = safeHref(image.url);
    if (!imgUrl) return '';
    const photo = `<img src="${escapeHtml(imgUrl)}" loading="lazy" alt="${label}"><span>${icon('camera')}${caption}</span>`;
    return hasFrame ? `<button class="message-image-button" ${framesAction} title="View Frame ${message.frame}">${photo}</button>`
      : `<div class="message-image-button">${photo}</div>`;
  }).join('');
  const frameLink = hasFrame ? `<button class="frame-link" ${framesAction}>${icon('skipForward')}View Frame ${message.frame}</button>` : '';
  return `<div class="message-media">${photos ? `<div class="message-media-grid">${photos}</div>` : ''}${frameLink}</div>`;
}

function sourceDetails(message) {
  const fields = [
    ['Role', message.role], ['Source', message.origin], ['Request number', message.request_call],
    ['Tool call ID', message.tool_call_id], ['Status', message.status],
  ];
  for (const call of message.tool_calls || []) {
    if (call.id) fields.push([`${call.name} · Call ID`, call.id]);
  }
  return `<details class="wire-source message-source"><summary>Message source</summary><div class="reader-disclosure-body"><dl>${fields
    .filter(([, value]) => value !== undefined && value !== null && value !== '')
    .map(([key, value]) => `<dt>${escapeHtml(key)}</dt><dd>${escapeHtml(value)}</dd>`).join('')}</dl></div></details>`;
}

function messageCard(message, linkKind, receipt, frame) {
  const label = escapeHtml(roleLabel(message));
  const type = messageType(message);
  const linked = Boolean(linkKind);
  const target = `conversation-message-${message.index}`;
  const evidence = media(message, receipt.payload, frame);
  const rawReceipt = receipt.payload || (message.role === 'tool' && /^Wall time:[^\n]*\r?\nOutput:/.test(message.content));
  const body = rawReceipt
    ? `${receipt.summary ? `<p class="receipt-summary">${escapeHtml(receipt.summary)}</p>` : ''}${evidence}
       <details class="receipt-raw"><summary>Raw tool result</summary><div class="reader-disclosure-body"><div class="message-text">${escapeHtml(message.content)}</div></div></details>`
    : `${messageText(message, linked || ['system', 'developer'].includes(message.role))}${evidence}`;
  const roleToken = safeCssToken(message.role, 'unknown');
  const linkToken = linkKind ? safeCssToken(linkKind, '') : '';
  return `<article class="conversation-message role-${roleToken} ${linked ? `linked-message linked-${linkToken}` : ''}" id="${escapeHtml(target)}" data-message-index="${escapeHtml(message.index)}" data-role="${escapeHtml(message.role)}" data-message-type="${escapeHtml(type)}">
    <div class="message-avatar" aria-hidden="true">${escapeHtml(roleLabel(message).slice(0, 1))}</div>
    <div class="message-main"><header class="message-header">
      <span class="message-number">#${escapeHtml(message.index + 1)}</span><strong class="message-type">${escapeHtml(type)}</strong><span class="message-role">${label}</span>
      ${linked ? `<span class="linked-message-tag">${linkKind === 'decision' ? 'Linked decision' : 'Linked result'}</span>` : ''}
      ${['failed', 'error'].includes(message.status) ? '<span class="message-flag failed">Failed</span>' : ''}
      <button class="message-anchor" data-action="copy-message-link" data-target="${escapeHtml(target)}" title="Copy message link" aria-label="Copy link to message #${escapeHtml(message.index + 1)}">${icon('link')}</button>
    </header>
    ${message.thinking ? `<details class="thinking-block"><summary>${icon('activity')}Reasoning</summary><div class="reader-disclosure-body"><div class="message-text">${escapeHtml(message.thinking)}</div></div></details>` : ''}
    ${body}${toolCalls(message, linkKind === 'decision')}${sourceDetails(message)}</div></article>`;
}

function indexItem(message, linkKind, summary) {
  const type = messageType(message);
  const roleToken = safeCssToken(message.role, 'unknown');
  const linkToken = linkKind ? safeCssToken(linkKind, '') : '';
  return `<button class="conversation-index-item role-${roleToken} ${linkKind ? `linked-index linked-${linkToken}` : ''}" data-action="conversation-jump" data-target="conversation-message-${escapeHtml(message.index)}" data-message-type="${escapeHtml(type)}">
    <span class="index-role" aria-hidden="true">${escapeHtml(roleLabel(message).slice(0, 1))}</span>
    <span class="index-copy"><span class="index-title">${escapeHtml(type)}<span class="index-number">#${escapeHtml(message.index + 1)}</span></span><span class="index-preview">${escapeHtml(summary || preview(message))}</span></span></button>`;
}

// Known adapters generate these notes for the viewer. Archived message content
// and metadata from other sources are displayed verbatim.
const SOURCE_NOTES = {
  provider_history: 'Requests and responses are read from request.provider.json.gz and response.body.gz in the run directory.',
  gateway_snapshot: 'Messages from gateway_snapshot.json are shown in event order across context compactions. Images use local robot frames.',
  codex_events: 'Reconstructed from prompt.txt and codex_events.jsonl. Full provider requests were not recorded.',
  claude_events: 'Messages come from claude_events.jsonl, the task from prompt.txt, and system instructions from gateway_snapshot.json. Call IDs link tool results to frames. See Model Input for full requests.',
  harness_requests_and_events: 'Request snapshots may repeat earlier messages. Duplicate system instructions are omitted. Tool results come from events.jsonl. Calls with zero steps have no new frame.',
};

function sourceDescription(conversation) {
  let label = conversation.label;
  let note = conversation.note;
  if (conversation.source === 'provider_history' && label?.includes('Wire') && /\p{Script=Han}/u.test(label)) {
    const resets = label.match(/(\d+)\D*$/u);
    label = resets ? `Archived requests and responses · Context resets: ${resets[1]}` : 'Archived requests and responses';
  }
  if (Object.hasOwn(SOURCE_NOTES, conversation.source) && /\p{Script=Han}/u.test(note || '')) {
    note = SOURCE_NOTES[conversation.source];
  }
  return { label, note };
}

export function conversationTab(episode, role = 'all', linkedActionId = null) {
  const conversation = episode.conversation || {};
  const messages = conversation.messages || [];
  const matchesRole = (message, filter) => filter === 'all' || message.role === filter || (filter === 'system' && message.role === 'developer');
  const visible = messages.filter(message => matchesRole(message, role));
  const linkedAction = actionLinkById(episode, linkedActionId);
  const highlights = new Map();
  if (linkedAction) {
    highlights.set(linkedAction.assistant_index, 'decision');
    if (Number.isInteger(linkedAction.tool_index)) highlights.set(linkedAction.tool_index, 'observation');
  }
  const frames = new Map((episode.frames || []).map((frame, i) => [frame.index ?? i, frame]));
  const receipts = new Map(visible.map(message => {
    const payload = receiptPayload(message);
    return [message.index, { payload, summary: receiptSummary(message, payload) }];
  }));
  const filters = [['all', 'All'], ['user', 'User'], ['assistant', 'Assistant'], ['tool', 'Tool'], ['system', 'System &amp; developer']];
  const filterButtons = filters.map(([id, label]) => `<button class="segment ${role === id ? 'active' : ''}" data-action="conversation-filter" data-role="${id}" aria-pressed="${role === id}">${label}<span class="tab-count">${messages.filter(message => matchesRole(message, id)).length}</span></button>`).join('');
  const position = visible.length ? `Message #${visible[0].index + 1}` : 'No messages';
  const { label, note } = sourceDescription(conversation);
  const source = `<details class="wire-source conversation-source conversation-source-details"><summary>${conversation.source === 'provider_history' ? 'Wire archive' : 'Trace source'}</summary>
    ${label ? `<p>${escapeHtml(label)}</p>` : ''}
    ${conversation.source ? `<p class="mono">${escapeHtml(conversation.source)}</p>` : ''}
    ${note ? `<p>${escapeHtml(note)}</p>` : ''}
    ${typeof conversation.reconstructed === 'boolean' ? `<p>${conversation.reconstructed ? 'Reconstructed from archived records' : 'Original message sequence'}</p>` : ''}</details>`;
  return `<section class="card conversation-card conversation-workbench" data-reader-mode="fixed" data-index-open="false" aria-label="Conversation reader">
    <div class="conversation-toolbar reader-toolbar">
      <div class="reader-toolbar-main"><h2 class="card-title">${icon('message')}Conversation trajectory</h2><span id="readerPosition">${escapeHtml(position)}</span>
        <div class="reader-mode-switch segmented" role="group" aria-label="Reading mode">
          <button class="segment active" data-action="reader-mode" data-mode="fixed" aria-pressed="true">Fixed view</button>
          <button class="segment" data-action="reader-mode" data-mode="continuous" aria-pressed="false">Continuous view</button></div>
        <button class="button small ghost reader-index-toggle" data-action="toggle-reader-index" aria-controls="conversationIndex" aria-expanded="false">${icon('menu')}Message index</button>
      </div>
      <div class="conversation-filterbar"><div class="segmented" role="group" aria-label="Filter by role">${filterButtons}</div>
        <span class="filter-count">${visible.length} ${visible.length === 1 ? 'message' : 'messages'}</span>
        <div class="conversation-actions"><button class="button small ghost" data-action="expand-messages">Expand all</button><button class="button small ghost" data-action="collapse-messages">Collapse all</button></div>
        ${source}</div>
    </div>
    <div class="conversation-layout"><aside class="conversation-index" id="conversationIndex" aria-label="Message index">
      <div class="conversation-index-label">Message index<button class="button small ghost reader-index-close" data-action="reader-index-close" aria-label="Close message index">Close</button></div><div class="conversation-index-list">${visible.map(message => indexItem(message, highlights.get(message.index), receipts.get(message.index).summary)).join('')}</div></aside>
      <div id="readerThread" class="conversation-thread" tabindex="-1" aria-label="Message thread">${visible.length
        ? visible.map(message => messageCard(message, highlights.get(message.index), receipts.get(message.index), frames.get(message.frame))).join('')
        : `<div class="empty-state">${icon('message')}<div>${messages.length ? 'No messages for this role.' : 'No messages in this trace.'}</div></div>`}</div>
    </div></section>`;
}
