// Animate the original disclosure's layout box. No cloned text, images or overlay copies.
export class DisclosureMotion {
  constructor(container, { onChange = () => {}, onSettle = () => {}, onStart = () => {} } = {}) {
    this.container = container;
    this.onChange = onChange;
    this.onSettle = onSettle;
    this.onStart = onStart;
    this.records = new Map();
    this.parts = new Map();
    this.abort = new AbortController();
    this.reduced = window.matchMedia('(prefers-reduced-motion: reduce)');

    for (const [index, detail] of [...container.querySelectorAll('details')].entries()) {
      const summary = detail.querySelector(':scope > summary');
      if (!summary) continue;
      let body = detail.querySelector(':scope > .reader-disclosure-body');
      // Old templates remain usable while static assets are updated independently.
      if (!body) {
        body = document.createElement('div');
        body.className = 'reader-disclosure-body';
        for (const node of [...detail.childNodes]) if (node !== summary) body.append(node);
        detail.append(body);
      }
      body.id ||= `${detail.closest('[data-message-index]')?.id || 'reader'}-disclosure-${index}`;
      detail.dataset.readerDisclosure = '';
      summary.setAttribute('aria-controls', body.id);
      this.parts.set(detail, { summary, body });
      this.setSemantics(detail, detail.open);
    }

    const options = { signal: this.abort.signal };
    container.addEventListener('click', event => {
      const summary = event.target.closest('summary');
      const detail = summary?.parentElement;
      if (event.defaultPrevented || event.button !== 0 || !this.parts.has(detail)
          || this.parts.get(detail).summary !== summary
          || event.target.closest('a, button, input, select, textarea')) return;
      event.preventDefault();
      this.onStart();
      this.set(detail, !this.expanded(detail));
    }, options);
    container.addEventListener('toggle', event => {
      const detail = event.target;
      if (!this.parts.has(detail)) return;
      const record = this.records.get(detail);
      // A native close (including find-in-page or external code) wins over a running animation.
      if (record && !detail.open) this.set(detail, false, { animate: false });
      else if (!record) this.setSemantics(detail, detail.open);
    }, { ...options, capture: true });
    this.reduced.addEventListener('change', () => { if (this.reduced.matches) this.finishAll(); }, options);
    window.addEventListener('resize', () => this.finishAll(), options);
    document.fonts?.addEventListener('loadingdone', () => this.finishAll(), options);
  }

  expanded(detail) { return this.records.get(detail)?.expanded ?? detail.open; }

  setSemantics(detail, expanded) {
    const parts = this.parts.get(detail);
    if (!parts) return;
    if (!expanded && parts.body.contains(document.activeElement)) parts.summary.focus({ preventScroll: true });
    detail.dataset.readerExpanded = String(expanded);
    parts.summary.setAttribute('aria-expanded', String(expanded));
    parts.body.inert = !expanded;
    parts.body.setAttribute('aria-hidden', String(!expanded));
  }

  inViewport(detail) {
    const rect = detail.getBoundingClientRect();
    const internal = /^(auto|scroll)$/.test(getComputedStyle(this.container).overflowY);
    const area = internal ? this.container.getBoundingClientRect() : { top: 0, bottom: window.innerHeight };
    return rect.bottom > Math.max(0, area.top) && rect.top < Math.min(window.innerHeight, area.bottom);
  }

  set(detail, expanded, { animate = true } = {}) {
    const parts = this.parts.get(detail);
    if (!parts) { detail.open = expanded; return; }
    const previous = this.records.get(detail);
    if (!previous && detail.open === expanded) { this.setSemantics(detail, expanded); return; }
    if (previous?.expanded === expanded && animate && !this.reduced.matches) return;

    const from = detail.getBoundingClientRect().height;
    const original = previous?.original || { height: detail.style.height, overflow: detail.style.overflow };
    // Freeze the current interpolated height before cancel, so reversing never jumps to an endpoint.
    detail.style.height = `${from}px`;
    detail.style.overflow = 'clip';
    if (previous) {
      this.records.delete(detail);
      previous.animation?.cancel();
    }
    const record = { expanded, original, animation: null };
    this.records.set(detail, record);
    this.setSemantics(detail, expanded);

    if (!animate || this.reduced.matches || typeof detail.animate !== 'function' || !this.inViewport(detail)) {
      this.finish(detail, record);
      this.onChange(detail, expanded);
      return;
    }

    // The fixed outer height keeps measurements from moving siblings or clamping the reader scroll.
    detail.open = true;
    const style = getComputedStyle(detail);
    const edges = ['paddingTop', 'paddingBottom', 'borderTopWidth', 'borderBottomWidth']
      .reduce((sum, key) => sum + (parseFloat(style[key]) || 0), 0);
    const openHeight = parts.summary.getBoundingClientRect().height + parts.body.getBoundingClientRect().height + edges;
    detail.open = false;
    const closedHeight = parts.summary.getBoundingClientRect().height + edges;
    detail.open = true;
    const to = expanded ? openHeight : closedHeight;
    const distance = Math.abs(to - from);
    if (distance < 1) {
      this.finish(detail, record);
      this.onChange(detail, expanded);
      return;
    }

    const theme = getComputedStyle(this.container);
    const configured = parseFloat(theme.getPropertyValue('--reader-motion-duration'));
    const milliseconds = Number.isFinite(configured) ? Math.max(0, configured) : 220;
    if (!milliseconds) {
      this.finish(detail, record);
      this.onChange(detail, expanded);
      return;
    }
    const duration = previous ? milliseconds * Math.max(.35, Math.min(1, distance / Math.max(1, openHeight - closedHeight))) : milliseconds;
    const easing = theme.getPropertyValue('--reader-motion-easing').trim() || 'cubic-bezier(0.2, 0, 0, 1)';
    detail.dataset.disclosureAnimating = '';
    try {
      record.animation = detail.animate([{ height: `${from}px` }, { height: `${to}px` }], { duration, easing, fill: 'both' });
      record.animation.onfinish = () => this.finish(detail, record);
    } catch {
      this.finish(detail, record);
    }
    this.onChange(detail, expanded);
  }

  finish(detail, record) {
    if (this.records.get(detail) !== record) return;
    this.records.delete(detail);
    // Set the final native state while the last animated box still holds the layout.
    detail.open = record.expanded;
    detail.style.height = record.original.height;
    detail.style.overflow = record.original.overflow;
    record.animation?.cancel();
    detail.removeAttribute('data-disclosure-animating');
    this.setSemantics(detail, record.expanded);
    this.onSettle(detail, record.expanded);
  }

  finishAll() {
    for (const [detail, record] of [...this.records]) this.finish(detail, record);
  }

  destroy() {
    this.finishAll();
    this.abort.abort();
    this.parts.clear();
  }
}
