import { escapeHtml } from './lib.js';
import { physicalStep, resolveStep, evidenceKind } from './step-location.js';

function entriesFor(episode) {
  const links = new Map((episode.conversation?.action_links || []).map(link => [link.tool_index, link]));
  const entries = (episode.conversation?.messages || []).map(message => {
    const calls = (message.tool_calls || []).map(call => [call.name, call.id, JSON.stringify(call.arguments)].join(' '));
    const link = message.role === 'tool' ? links.get(message.index) : null;
    const receipt = link && (!message.tool_call_id || !link.call_id || message.tool_call_id === link.call_id) ? link : null;
    const group = message.role !== 'tool' ? 'Messages' :
      receipt && evidenceKind(receipt, episode) === 'request' ? 'Requests' : 'Tool results';
    const title = '#' + (message.index + 1) + ' · ' + (receipt?.name || message.role);
    const text = [message.tool_call_id || receipt?.call_id, ...calls, message.content, message.thinking].filter(Boolean).join(' ').replace(/\s+/g, ' ').trim();
    return { title, text, group, message: 'conversation-message-' + message.index };
  });
  for (const [position, frame] of (episode.frames || []).entries()) {
    const step = physicalStep(frame);
    entries.push({title: 'Frame ' + (frame.index ?? position), text: step === null ? 'Simulation step unavailable' : 'Simulation step ' + step,
      group: 'Frames', tab: 'trajectory', frame: position});
  }
  return entries;
}

export function openTraceFind(episode, navigate) {
  const dialog = document.getElementById('trace-find');
  if (dialog.open) return;
  const input = dialog.querySelector('input');
  const list = dialog.querySelector('[role=listbox]');
  const entries = entriesFor(episode);
  let results = [];
  let cursor = 0;
  function select(index, scroll) {
    const previous = list.querySelector('[aria-selected=true]');
    previous?.setAttribute('aria-selected', 'false');
    cursor = index;
    const option = list.querySelector('[data-result="' + index + '"]');
    if (!option) { input.removeAttribute('aria-activedescendant'); return; }
    input.setAttribute('aria-activedescendant', option.id);
    option.setAttribute('aria-selected', 'true');
    if (scroll) option.scrollIntoView({block:'nearest'});
  }
  function update() {
    const query = input.value.trim().toLowerCase();
    const stepQuery = /^step:\s*(\d+)$/.exec(query);
    let matches;
    if (stepQuery && Number.isSafeInteger(Number(stepQuery[1]))) {
      const step = Number(stepQuery[1]);
      const resolved = resolveStep(episode, step);
      const frame = episode.frames?.[resolved.frameIndex];
      matches = frame ? [{group:'Frames', title:'Frame ' + (frame.index ?? resolved.frameIndex),
        text: resolved.actualStep === step ? 'Simulation step ' + step : 'Nearest recorded step ' + resolved.actualStep + ' to requested step ' + step,
        step, tab:'trajectory', frame:resolved.frameIndex}] : [];
    } else if (/^#\d+$/.test(query)) {
      matches = entries.filter(item => item.message === 'conversation-message-' + (Number(query.slice(1)) - 1));
    } else {
      matches = query ? entries.filter(e => (e.title + ' ' + e.text).toLowerCase().includes(query)) : [];
    }
    results = [];
    const sections = [];
    for (const group of ['Messages','Tool results','Requests','Frames']) {
      const items = matches.filter(e => e.group === group);
      if (!items.length) continue;
      const options = items.map(item => {
        const index = results.push(item) - 1;
        const at = item.text.toLowerCase().indexOf(query);
        const start = Math.max(0, at - 36);
        const slice = item.text.slice(start, start + 125);
        const offset = at - start;
        const preview = offset >= 0 ? escapeHtml(slice.slice(0, offset)) + '<mark>' +
          escapeHtml(slice.slice(offset, offset + query.length)) + '</mark>' + escapeHtml(slice.slice(offset + query.length)) : escapeHtml(slice);
        return '<div role="option" aria-selected="false" id="trace-match-' + index + '" data-result="' + index + '"><strong>' + escapeHtml(item.title) + '</strong><span>' + (start ? '…' : '') + preview + (start + slice.length < item.text.length ? '…' : '') + '</span></div>';
      });
      sections.push('<div role="group" aria-label="' + group + '"><h3>' + group + '</h3>' + options.join('') + '</div>');
    }
    list.innerHTML = sections.join('');
    dialog.querySelector('[role=status]').textContent = query ? results.length ? results.length + (results.length === 1 ? ' match' : ' matches') : 'No matching evidence' : 'Search text, a tool call ID, a message number, or step:198.';
    list.scrollTop = 0;
    select(0, false);
  }
  function go(index) {
    const item = results[index];
    if (!item) return;
    dialog.close();
    navigate(item);
  }
  dialog.onkeydown = e => {
    e.stopPropagation();
    if (e.key === 'Escape' && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      dialog.close();
    }
  };
  input.oninput = update;
  input.onkeydown = e => {
    if (e.isComposing || e.keyCode === 229 || !results.length) return;
    if (e.key === 'Enter') { e.preventDefault(); go(cursor); }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      select((cursor + (e.key === 'ArrowDown' ? 1 : -1) + results.length) % results.length, true);
    }
  };
  dialog.onclick = e => {
    const item = e.target.closest('[data-result]');
    if (item) go(Number(item.dataset.result));
    else if (e.target.closest('[data-dismiss-find]') || e.target === dialog) dialog.close();
  };
  dialog.onclose = () => {
    if (dialog.open) return;
    input.oninput = input.onkeydown = dialog.onclick = dialog.onkeydown = dialog.onclose = null;
    list.replaceChildren();
  };
  input.value = '';
  update();
  dialog.showModal();
  input.focus();
}
