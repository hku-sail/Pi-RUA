const RAW_HTML = Symbol('pi_rua.raw_html');

const HTML_ESCAPE_MAP = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
};

export function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => HTML_ESCAPE_MAP[ch]);
}

export const esc = escapeHtml;

export function safeCssToken(value, fallback = 'default') {
  const token = String(value ?? '').replace(/[^A-Za-z0-9_-]/g, '-').replace(/^-+|-+$/g, '');
  return token || fallback;
}

export function safeHref(value) {
  if (typeof value !== 'string') return '';
  const trimmed = value.trim();
  if (!trimmed || /[\u0000-\u001f\u007f]/.test(trimmed)) return '';
  if ((trimmed.startsWith('/') && !trimmed.startsWith('//') && !trimmed.startsWith('/\\')) || trimmed.startsWith('./') || trimmed.startsWith('#')) {
    return trimmed;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return trimmed;
    }
  } catch {
    return '';
  }
  return '';
}

export function raw(markup) {
  return { [RAW_HTML]: true, value: String(markup ?? '') };
}

export function isRaw(value) {
  return Boolean(value && typeof value === 'object' && value[RAW_HTML] === true);
}

function renderPart(part) {
  if (part == null || part === false) return '';
  if (isRaw(part)) return part.value;
  if (Array.isArray(part)) return part.map(renderPart).join('');
  return escapeHtml(part);
}

export function html(strings, ...values) {
  let out = '';
  for (let i = 0; i < strings.length; i += 1) {
    out += strings[i];
    if (i < values.length) out += renderPart(values[i]);
  }
  return raw(out);
}

export function toHtmlString(value) {
  return isRaw(value) ? value.value : escapeHtml(value);
}

export function setMarkup(el, markup) {
  if (!el) return;
  const text = isRaw(markup) ? markup.value : String(markup ?? '');
  if (!text) {
    el.replaceChildren();
    return;
  }
  const tpl = document.createElement('template');
  tpl.innerHTML = text;
  el.replaceChildren(tpl.content);
}
