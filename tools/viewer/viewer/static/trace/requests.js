import { fetchJson } from '../shared/api.js';

function buildSection(title, value, open = true) {
  const detail = document.createElement('details');
  detail.open = open;
  const summary = document.createElement('summary');
  summary.textContent = title;
  detail.append(summary);
  const images = [];
  // Render inline raster images and validated local archive media only.
  const text =
    typeof value === 'string'
      ? value
      : JSON.stringify(
          value,
          (key, item) => {
            if (
              item?.type === 'image' &&
              item.source?.type === 'base64' &&
              /^image\/(png|jpeg|webp|gif)$/.test(item.source.media_type) &&
              /^[A-Za-z0-9+/=\s]+$/.test(item.source.data)
            ) {
              images.push(`data:${item.source.media_type};base64,${item.source.data}`);
              return `[Image ${images.length} shown below; full payload in raw JSON]`;
            }
            if (typeof item === 'string' && /^\/media\/[a-zA-Z0-9_-]+\/[a-f0-9]{64}\.png$/.test(item)) {
              images.push(item);
              return `[Archived local image ${images.length}: ${item}]`;
            }
            if (typeof item === 'string' && /^data:image\/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/=\s]+$/.test(item)) {
              images.push(item);
              return `[Image ${images.length} shown below; full payload in raw JSON]`;
            }
            return item;
          },
          2,
        );
  const pre = document.createElement('pre');
  pre.textContent = text ?? '(Not recorded)';
  detail.append(pre);
  for (const [index, src] of images.entries()) {
    const img = document.createElement('img');
    img.src = src;
    img.alt = `${title} image ${index + 1}`;
    img.loading = 'lazy';
    detail.append(img);
  }
  return detail;
}

export async function mountRequestsViewer(root, episodeId) {
  if (!root || !episodeId) return () => {};
  const base = `/api/episodes/${encodeURIComponent(episodeId)}/requests`;
  const select = root.querySelector('[data-req-el="select"], #request');
  const content = root.querySelector('[data-req-el="content"], #content');
  const status = root.querySelector('[data-req-el="status"], #status');
  const download = root.querySelector('[data-req-el="download"], #download');
  const rawToggle = root.querySelector('[data-req-el="raw"], #raw');
  const previous = root.querySelector('[data-req-el="previous"], #previous');
  const next = root.querySelector('[data-req-el="next"], #next');
  const expand = root.querySelector('[data-req-el="expand"], #expand');
  const collapse = root.querySelector('[data-req-el="collapse"], #collapse');
  if (!select || !content || !status) return () => {};

  let controller = null;
  let disposed = false;

  async function showRequest() {
    controller?.abort();
    controller = new AbortController();
    const signal = controller.signal;
    content.replaceChildren();
    if (download) download.hidden = true;
    if (previous) previous.disabled = select.selectedIndex <= 0;
    if (next) next.disabled = select.selectedIndex >= select.options.length - 1;
    status.textContent = 'Loading full request…';
    try {
      const file = select.value;
      const request = await fetchJson(
        `${base}/${encodeURIComponent(file)}${rawToggle?.checked ? '?download=1' : ''}`,
        { signal, timeoutMs: 30000 },
      );
      if (signal.aborted || disposed) return;
      let kind = 'unlabeled';
      try {
        kind = JSON.parse(request.client_metadata?.['x-codex-turn-metadata'] || '{}').request_kind || kind;
      } catch {
        /* Keep original metadata visible below. */
      }
      const chat = Array.isArray(request.messages) && !Object.hasOwn(request, 'system');
      const anthropic = Array.isArray(request.messages) && !chat;
      const provider = request.viewer_note?.includes('DeepSeek') || (chat && /^deepseek/i.test(request.model || ''));
      const source =
        provider && chat
          ? 'Provider API request · Chat Completions'
          : anthropic
            ? 'Gateway archived request · Anthropic Messages'
            : file.includes('_effective')
              ? 'Gateway effective archived request'
              : 'Gateway archived request · Responses (excludes unlogged downstream transforms)';
      const input = Array.isArray(request.messages) ? request.messages : request.input;
      status.textContent = `${file} · model: ${request.model || 'unrecorded'} · ${source} · request_kind: ${kind} · ${Array.isArray(input) ? input.length : 0} input items. Full instructions and history shown without truncation.`;
      if (download) {
        download.href = `${base}/${encodeURIComponent(file)}?download=1`;
        download.hidden = false;
      }
      if (rawToggle?.checked) {
        const pre = document.createElement('pre');
        pre.textContent = JSON.stringify(request, null, 2);
        content.append(pre);
        return;
      }
      const { instructions, system, tools, input: _responseInput, messages: _messages, ...metadata } = request;
      const heading = document.createElement('h2');
      heading.textContent = 'System prompt';
      content.append(heading);
      if (instructions !== undefined) content.append(buildSection('instructions · Top-level instructions', instructions));
      if (system !== undefined) content.append(buildSection('system · Top-level system message', system));
      const systemMessages = Array.isArray(input) ? input.filter((m) => ['system', 'developer'].includes(m.role)) : [];
      const note = document.createElement('p');
      note.textContent = systemMessages.length
        ? `${systemMessages.length} additional system / developer message(s) appear in their original order in the context below.`
        : instructions === undefined && system === undefined
          ? 'No separate system / developer instructions were recorded for this request; only archived inputs are shown below.'
          : 'Full archived inputs are shown below in original order.';
      content.append(note);
      const history = document.createElement('h2');
      history.textContent = 'Context · Full message order';
      content.append(history);
      if (Array.isArray(input)) {
        input.forEach((item, index) =>
          content.append(
            buildSection(
              `Input ${index + 1} · ${item.role || item.type || 'item'}${['system', 'developer'].includes(item.role) ? ' · System guidance' : ''}${item.name ? ` · ${item.name}` : ''}`,
              item,
            ),
          ),
        );
      } else {
        content.append(buildSection('Input', input));
      }
      content.append(buildSection(`Tools · All tool definitions (${tools?.length || 0} top-level entries)`, tools || []));
      content.append(buildSection('Other request fields · model / metadata / generation options', metadata));
    } catch (error) {
      if (error.name !== 'AbortError' && !disposed) status.textContent = error.message;
    }
  }

  select.addEventListener('change', showRequest);
  rawToggle?.addEventListener('change', showRequest);
  previous?.addEventListener('click', () => {
    if (select.selectedIndex > 0) {
      select.selectedIndex -= 1;
      showRequest();
    }
  });
  next?.addEventListener('click', () => {
    if (select.selectedIndex < select.options.length - 1) {
      select.selectedIndex += 1;
      showRequest();
    }
  });
  expand?.addEventListener('click', () => content.querySelectorAll('details').forEach((d) => { d.open = true; }));
  collapse?.addEventListener('click', () => content.querySelectorAll('details').forEach((d) => { d.open = false; }));

  try {
    const { files } = await fetchJson(base, { timeoutMs: 20000 });
    if (disposed) return () => {};
    select.replaceChildren(
      ...(files || []).map((file) => {
        const option = document.createElement('option');
        option.value = file;
        option.textContent = file;
        return option;
      }),
    );
    select.disabled = !files?.length;
    if (files?.length) {
      select.value = files.find((f) => f.includes('_effective')) || files[0];
      await showRequest();
    } else {
      status.textContent = 'No wire requests were archived for this episode; reconstructed events cannot substitute for raw model inputs.';
    }
  } catch (error) {
    if (!disposed) {
      select.disabled = true;
      status.textContent = `${error.message}. This view is available for traces with archived wire_*.json requests; check Frames or Events for other formats.`;
    }
  }

  return () => {
    disposed = true;
    controller?.abort();
  };
}

if (typeof document !== 'undefined' && document.body?.dataset?.standaloneRequests === '1') {
  const episode = new URLSearchParams(location.search).get('episode');
  mountRequestsViewer(document, episode);
}
