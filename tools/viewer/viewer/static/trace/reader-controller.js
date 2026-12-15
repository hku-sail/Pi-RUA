// Own transient reading state, never trace data or frame selection.
import { DisclosureMotion } from './disclosure-motion.js';

const TOGGLE = '[data-action="toggle-reader-index"], [data-action="reader-index-toggle"]';
const MESSAGE = '.conversation-message[data-message-index]';
const MODES = new Set(['fixed', 'continuous']);

export class ReaderController {
  constructor() {
    this.sessions = new Map();
    this.preferredMode = 'fixed';
    this.root = null;
    this.generation = 0;
    this.pendingUpdate = null;
    this.pendingRestore = null;
  }

  session(episodeId) {
    if (!this.sessions.has(episodeId)) this.sessions.set(episodeId, {
      role: 'all', mode: this.preferredMode, views: new Map(), details: new Map(), innerScroll: new Map(),
    });
    return this.sessions.get(episodeId);
  }

  savedRole(episodeId) { return this.session(episodeId).role; }

  currentMessageId(episodeId) {
    if (this.root?.isConnected && this.episodeId === episodeId) {
      this.refresh();
      return this.currentId;
    }
    const saved = this.session(episodeId);
    return saved.views.get(saved.role)?.id || null;
  }

  beforeRender() {
    this.capture();
    this.motion?.destroy();
    this.motion = null;
    this.abort?.abort();
    this.generation += 1;
    cancelAnimationFrame(this.pendingUpdate);
    cancelAnimationFrame(this.pendingRestore);
    this.pendingUpdate = this.pendingRestore = null;
    this.root = this.thread = this.index = this.indexList = null;
    this.currentId = this.pinnedTarget = null;
    this.restoring = false;
    this.indexOpen = false;
  }

  mount({ episodeId, role = 'all', total = 0, targetId = null }) {
    this.root = document.querySelector('.conversation-workbench') || document.querySelector('.conversation-card');
    this.thread = this.root?.querySelector('.conversation-thread');
    if (!this.thread) { this.root = null; return; }
    this.episodeId = episodeId;
    this.role = role;
    this.total = total;
    this.saved = this.session(episodeId);
    this.saved.role = role;
    this.messages = [...this.thread.querySelectorAll(MESSAGE)];
    this.index = this.root.querySelector('.conversation-index');
    this.indexList = this.root.querySelector('.conversation-index-list');
    this.indexButtons = [...this.root.querySelectorAll('[data-action="conversation-jump"]')];
    this.abort = new AbortController();
    this.thread.setAttribute('tabindex', '0');
    if (!this.thread.id) this.thread.id = 'readerThread';
    if (this.index && !this.index.id) this.index.id = 'conversationIndex';
    this.applyMode();
    this.setIndexOpen(false, { returnFocus: false });
    this.restoreDetails();
    this.motion = new DisclosureMotion(this.thread, {
      onStart: () => this.cancelRestore(),
      onChange: (detail, open) => {
        this.saved.details.set(this.nodeKey(detail), open);
        this.queueUpdate();
      },
      onSettle: () => this.queueUpdate(),
    });

    const listen = (target, type, handler, options = {}) => target?.addEventListener(type, handler, { ...options, signal: this.abort.signal });
    listen(this.thread, 'scroll', () => this.queueUpdate(), { passive: true });
    listen(window, 'scroll', () => this.queueUpdate(), { passive: true });
    listen(this.indexList, 'scroll', () => {
      const snapshot = this.saved.views.get(this.role);
      if (snapshot && !this.restoring) snapshot.indexScroll = this.indexList.scrollTop;
    }, { passive: true });
    listen(this.root, 'toggle', event => {
      if (event.target.tagName !== 'DETAILS' || !event.target.isConnected) return;
      this.saved.details.set(this.nodeKey(event.target), this.motion?.expanded(event.target) ?? event.target.open);
      this.queueUpdate();
    }, { capture: true });
    listen(this.root, 'load', () => this.queueUpdate(), { capture: true });
    listen(document, 'keydown', event => this.keydown(event));
    listen(document, 'pointerdown', event => {
      if (this.indexOpen && !this.index?.contains(event.target) && !event.target.closest(TOGGLE)) this.setIndexOpen(false);
      const owner = event.target.closest(MESSAGE);
      if (owner && this.thread.contains(owner)) {
        // A disclosure/frame click belongs to this message even when a short list cannot scroll it to the top.
        this.pinnedTarget = owner.id;
        this.refresh();
      }
    });
    listen(window, 'wheel', event => {
      if (!this.index?.contains(event.target)) { this.pinnedTarget = null; this.cancelRestore(); }
    }, { passive: true });
    listen(this.thread, 'touchmove', () => { this.pinnedTarget = null; this.cancelRestore(); }, { passive: true });
    listen(window, 'resize', () => {
      const snapshot = this.saved.views.get(this.role);
      this.setIndexOpen(false, { returnFocus: false });
      this.scheduleRestore(snapshot);
    });

    const snapshot = this.saved.views.get(role);
    this.scheduleRestore(snapshot, targetId);
  }

  nodeKey(node) {
    const owner = node.closest(MESSAGE) || this.root;
    const tag = node.tagName.toLowerCase();
    const kind = node.dataset.readerKey || [...node.classList].join('.');
    const siblings = [...owner.querySelectorAll(tag)].filter(item => (item.dataset.readerKey || [...item.classList].join('.')) === kind);
    return `${owner.dataset.messageIndex ?? 'reader'}:${tag}:${kind}:${siblings.indexOf(node)}`;
  }

  restoreDetails() {
    for (const detail of this.root.querySelectorAll('details')) {
      const key = this.nodeKey(detail);
      if (this.saved.details.has(key)) detail.open = this.saved.details.get(key);
    }
    for (const node of this.thread.querySelectorAll('pre, .message-text')) {
      const scroll = this.saved.innerScroll.get(this.nodeKey(node));
      if (scroll) { node.scrollTop = scroll.top; node.scrollLeft = scroll.left; }
    }
  }

  capture() {
    if (!this.root?.isConnected) return;
    // Never persist a half-open layout or the temporary native open state used during exit.
    this.motion?.finishAll();
    // A new tab/role may already be selected in app state; this mounted role still owns the DOM.
    for (const detail of this.root.querySelectorAll('details')) this.saved.details.set(this.nodeKey(detail), detail.open);
    for (const node of this.thread.querySelectorAll('pre, .message-text')) {
      this.saved.innerScroll.set(this.nodeKey(node), { top: node.scrollTop, left: node.scrollLeft });
    }
    if (!this.restoring) {
      this.refresh();
      if (this.trackingReading() || !this.saved.views.has(this.role)) this.saved.views.set(this.role, this.snapshot());
    }
  }

  internalScroll() {
    return !!this.thread && /^(auto|scroll)$/.test(getComputedStyle(this.thread).overflowY);
  }

  readingTop() {
    if (this.internalScroll()) return this.thread.getBoundingClientRect().top + this.thread.clientTop + 12;
    const topbar = Math.max(0, document.querySelector('.topbar')?.getBoundingClientRect().bottom || 0);
    const toolbar = this.root?.querySelector('.reader-toolbar');
    const sticky = toolbar && ['sticky', 'fixed'].includes(getComputedStyle(toolbar).position);
    return topbar + (sticky ? toolbar.offsetHeight : 0) + 12;
  }

  readingBottom() {
    return this.internalScroll() ? this.thread.getBoundingClientRect().bottom : window.innerHeight;
  }

  trackingReading() {
    // Going up to the non-sticky desktop toolbar is navigation, not reading the first message again.
    const rect = this.thread.getBoundingClientRect();
    return this.internalScroll() ? rect.top < window.innerHeight && rect.bottom > 0
      : rect.top <= this.readingTop() + 1 && rect.bottom > this.readingTop();
  }

  visibleMessage() {
    const top = this.readingTop();
    const pinned = this.messages.find(message => message.id === this.pinnedTarget);
    if (pinned) {
      const rect = pinned.getBoundingClientRect();
      if (rect.bottom > top && rect.top < this.readingBottom()) return pinned;
      this.pinnedTarget = null;
    }
    if (!this.trackingReading()) {
      const previous = this.messages.find(message => message.id === this.currentId);
      if (previous) return previous;
    }
    return this.messages.find(message => message.getBoundingClientRect().bottom > top + 1) || this.messages.at(-1) || null;
  }

  snapshot() {
    const current = this.messages.find(message => message.id === this.currentId) || this.visibleMessage();
    return {
      id: current?.id || null,
      offset: current ? current.getBoundingClientRect().top - this.readingTop() : 0,
      scrollTop: this.thread.scrollTop, windowY: window.scrollY,
      indexScroll: this.indexList?.scrollTop || 0, pinnedTarget: this.pinnedTarget,
    };
  }

  queueUpdate() {
    if (this.restoring || this.pendingUpdate !== null) return;
    this.pendingUpdate = requestAnimationFrame(() => {
      this.pendingUpdate = null;
      if (!this.root?.isConnected || this.restoring) return;
      this.refresh();
      if (this.trackingReading()) this.saved.views.set(this.role, this.snapshot());
    });
  }

  refresh() {
    if (!this.root?.isConnected) return;
    const current = this.visibleMessage();
    const changed = this.currentId !== (current?.id || null);
    this.currentId = current?.id || null;
    for (const message of this.messages) message.classList.toggle('reader-current', message === current);
    for (const button of this.indexButtons) {
      const active = button.dataset.target === current?.id;
      button.classList.toggle('reader-current', active);
      button.classList.toggle('is-current', active);
      if (active) button.setAttribute('aria-current', 'true'); else button.removeAttribute('aria-current');
    }
    const position = this.root.querySelector('#readerPosition');
    if (position) {
      const type = current?.dataset.messageType || current?.querySelector('.message-role')?.textContent || 'Message';
      const ordinal = current ? Number(current.dataset.messageIndex) + 1 : null;
      const filter = this.role === 'all' ? '' : ` · Filtered ${this.messages.indexOf(current) + 1} of ${this.messages.length}`;
      position.textContent = current ? `Message #${ordinal} of ${this.total} · ${type}${filter}` : `No matching messages · ${this.total} total`;
      position.setAttribute('aria-live', 'polite');
      position.setAttribute('aria-atomic', 'true');
    }
    if (changed) this.keepIndexVisible();
  }

  keepIndexVisible() {
    const button = this.indexButtons.find(item => item.dataset.target === this.currentId);
    if (!button || !this.indexList?.clientHeight) return;
    const node = button.getBoundingClientRect(), list = this.indexList.getBoundingClientRect();
    if (node.top < list.top) this.indexList.scrollTop += node.top - list.top;
    else if (node.bottom > list.bottom) this.indexList.scrollTop += node.bottom - list.bottom;
  }

  scrollMessage(message, offset = 0) {
    const delta = message.getBoundingClientRect().top - this.readingTop() - offset;
    if (this.internalScroll()) this.thread.scrollTo({ top: Math.max(0, this.thread.scrollTop + delta), behavior: 'instant' });
    else window.scrollTo({ top: Math.max(0, window.scrollY + delta), behavior: 'instant' });
  }

  cancelRestore() {
    cancelAnimationFrame(this.pendingRestore);
    this.pendingRestore = null;
    this.restoring = false;
  }

  scheduleRestore(snapshot, targetId = null) {
    this.cancelRestore();
    this.restoring = true;
    const generation = this.generation;
    const restoreFrame = requestAnimationFrame(async () => {
      // The reading font can change the wrapped height of all preceding messages.
      // Align a deep link using its final layout, unless navigation cancelled it.
      if (targetId && document.fonts?.status === 'loading') await document.fonts.ready;
      if (!this.root?.isConnected || generation !== this.generation || this.pendingRestore !== restoreFrame) return;
      const target = this.messages.find(message => message.id === targetId);
      const anchor = this.messages.find(message => message.id === snapshot?.id);
      if (target) {
        if (this.internalScroll()) this.root.scrollIntoView({ block: 'start', behavior: 'instant' });
        this.pinnedTarget = target.id;
        this.scrollMessage(target);
      } else if (snapshot) {
        window.scrollTo({ top: snapshot.windowY, behavior: 'instant' });
        this.pinnedTarget = snapshot.pinnedTarget || null;
        if (anchor) this.scrollMessage(anchor, snapshot.offset);
        else if (this.internalScroll()) this.thread.scrollTop = snapshot.scrollTop;
      } else if (this.messages.length) {
        this.thread.scrollTop = 0;
      }
      this.pendingRestore = requestAnimationFrame(() => {
        this.pendingRestore = null;
        if (!this.root?.isConnected || generation !== this.generation) return;
        this.restoring = false;
        this.refresh();
        if (snapshot && !targetId && this.indexList) this.indexList.scrollTop = snapshot.indexScroll;
        this.saved.views.set(this.role, this.snapshot());
      });
    });
    this.pendingRestore = restoreFrame;
  }

  jump(targetId, { focus = false } = {}) {
    if (!this.root?.isConnected) return false;
    const target = this.messages.find(message => message.id === targetId);
    if (!target) return false;
    this.cancelRestore();
    if (this.indexOpen) this.setIndexOpen(false, { returnFocus: false });
    if (this.internalScroll()) this.root.scrollIntoView({ block: 'start', behavior: 'instant' });
    this.pinnedTarget = target.id;
    this.scrollMessage(target);
    if (focus) { target.setAttribute('tabindex', '-1'); target.focus({ preventScroll: true }); }
    this.refresh();
    this.saved.views.set(this.role, this.snapshot());
    return true;
  }

  applyMode() {
    this.root.dataset.readerMode = this.saved.mode;
    for (const button of this.root.querySelectorAll('[data-action="reader-mode"]')) {
      const active = button.dataset.mode === this.saved.mode;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    }
  }

  setMode(mode) {
    if (!this.root?.isConnected || !MODES.has(mode)) return;
    this.capture();
    const snapshot = { ...(this.saved.views.get(this.role) || this.snapshot()) };
    this.saved.mode = this.preferredMode = mode;
    this.applyMode();
    if (this.internalScroll()) {
      this.root.scrollIntoView({ block: 'start', behavior: 'instant' });
      snapshot.windowY = window.scrollY;
    }
    this.scheduleRestore(snapshot);
  }

  setExpanded(open) {
    if (!this.root?.isConnected) return;
    this.cancelRestore();
    this.refresh();
    const snapshot = this.snapshot();
    const anchor = this.messages.find(message => message.id === snapshot.id);
    const anchorIndex = this.messages.indexOf(anchor);
    for (const detail of this.thread.querySelectorAll('details')) {
      // Batch changes before the reading anchor commit together, then compensate before paint.
      // Only visible disclosures at/after the anchor need to travel on screen.
      const animate = !anchor || this.messages.indexOf(detail.closest(MESSAGE)) >= anchorIndex;
      if (this.motion) this.motion.set(detail, open, { animate });
      else detail.open = open;
      this.saved.details.set(this.nodeKey(detail), open);
    }
    if (anchor && Math.abs(anchor.getBoundingClientRect().top - this.readingTop() - snapshot.offset) > 1) {
      this.scrollMessage(anchor, snapshot.offset);
    }
    this.queueUpdate();
  }

  captureSource(messageId) {
    const message = this.messages?.find(item => item.id === messageId);
    if (!this.root?.isConnected || !message) return null;
    this.cancelRestore();
    this.pinnedTarget = message.id;
    this.capture();
    this.saved.views.set(this.role, this.snapshot());
    return {
      episodeId: this.episodeId, messageId, role: this.role, mode: this.saved.mode,
      view: { ...this.saved.views.get(this.role) },
      details: [...this.saved.details], innerScroll: [...this.saved.innerScroll],
    };
  }

  restoreSource(source) {
    if (!source || !source.view || typeof source.episodeId !== 'string'
        || !['all', 'user', 'assistant', 'tool', 'system'].includes(source.role)) return false;
    const saved = this.session(source.episodeId);
    saved.role = source.role;
    saved.mode = MODES.has(source.mode) ? source.mode : 'fixed';
    saved.views.set(source.role, { ...source.view });
    saved.details = new Map(source.details || []);
    saved.innerScroll = new Map(source.innerScroll || []);
    return true;
  }

  setIndexOpen(open, { returnFocus = true, trigger = null } = {}) {
    if (!this.root?.isConnected) return;
    const mobile = window.matchMedia('(max-width: 760px)').matches;
    const wasOpen = this.indexOpen;
    this.indexOpen = mobile && !!open;
    this.root.dataset.indexOpen = String(this.indexOpen);
    this.root.classList.toggle('index-open', this.indexOpen);
    for (const button of this.root.querySelectorAll(TOGGLE)) {
      button.setAttribute('aria-expanded', String(this.indexOpen));
      if (this.index) button.setAttribute('aria-controls', this.index.id);
    }
    if (this.index) {
      this.index.inert = mobile && !this.indexOpen;
      this.index.setAttribute('aria-hidden', String(mobile && !this.indexOpen));
    }
    if (this.indexOpen) {
      this.indexTrigger = trigger || this.root.querySelector(TOGGLE);
      this.keepIndexVisible();
      const button = this.indexButtons.find(item => item.dataset.target === this.currentId) || this.indexButtons[0];
      if (button) button.focus({ preventScroll: true });
      else if (this.index) { this.index.tabIndex = -1; this.index.focus({ preventScroll: true }); }
    } else if (wasOpen && returnFocus) {
      const trigger = this.indexTrigger?.isConnected ? this.indexTrigger : this.root.querySelector(TOGGLE);
      trigger?.focus({ preventScroll: true });
    }
  }

  toggleIndex(trigger) { this.setIndexOpen(!this.indexOpen, { trigger }); }

  keydown(event) {
    if (this.indexOpen && event.key === 'Escape') {
      event.preventDefault(); event.stopPropagation(); this.setIndexOpen(false); return;
    }
    if (this.indexOpen && event.key === 'Tab') {
      const focusable = [...this.index.querySelectorAll('button, a[href], [tabindex]')]
        .filter(node => !node.disabled && node.tabIndex >= 0 && node.getClientRects().length);
      const first = focusable[0], last = focusable.at(-1);
      if (!first) { event.preventDefault(); return; }
      if (event.shiftKey && (document.activeElement === first || !this.index.contains(document.activeElement))) {
        event.preventDefault(); last.focus({ preventScroll: true });
      } else if (!event.shiftKey && (document.activeElement === last || !this.index.contains(document.activeElement))) {
        event.preventDefault(); first.focus({ preventScroll: true });
      }
    }
    if (!this.indexOpen && !event.target.closest('button, a, input, select, textarea, summary, [contenteditable="true"]')
        && ['PageDown', 'PageUp', 'Home', 'End', 'ArrowDown', 'ArrowUp', ' '].includes(event.key)) {
      this.pinnedTarget = null;
      this.cancelRestore();
    }
  }
}
