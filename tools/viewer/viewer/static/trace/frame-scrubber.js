import { escapeHtml } from './lib.js';
import { physicalStep } from './step-location.js';

export function frameBubbleText(frame, position, hasFrames = true) {
  if (!frame) return hasFrames ? 'No matching frame' : 'No frame';
  const frameId = frame.index ?? position;
  const step = physicalStep(frame);
  return step === null ? `Frame ${frameId}` : `Frame ${frameId} · Simulation step ${step}`;
}

export function frameAriaValueText(frame, position, count) {
  if (!frame) return count ? 'No matching frame selected' : 'No frames recorded';
  const frameId = frame.index ?? position;
  const step = physicalStep(frame);
  const ordinal = `${position + 1} of ${count}`;
  return step === null
    ? `Frame ${frameId}, ${ordinal}`
    : `Frame ${frameId}, Simulation step ${step}, ${ordinal}`;
}

export function frameTickLabel(frame, position) {
  if (!frame) return '—';
  const frameId = frame.index ?? position;
  const step = physicalStep(frame);
  return step === null ? `Frame ${frameId}` : `Frame ${frameId} · Step ${step}`;
}

export function scrubberRatio(position, count) {
  if (!Number.isInteger(position) || !Number.isInteger(count) || count <= 1) return 0;
  return Math.max(0, Math.min(1, position / (count - 1)));
}

export function resolveSliderKeyTarget(key, current, max) {
  if (!Number.isInteger(max) || max < 0) return null;
  if (!Number.isInteger(current)) {
    if (['ArrowRight', 'ArrowUp', 'ArrowLeft', 'ArrowDown', 'Home', 'PageUp', 'PageDown'].includes(key)) return 0;
    if (key === 'End') return max;
    return null;
  }
  const base = Math.max(0, Math.min(max, current));
  const pageStep = Math.max(1, Math.min(5, Math.ceil(max / 5)));
  if (key === 'ArrowRight' || key === 'ArrowUp') return Math.min(max, base + 1);
  if (key === 'ArrowLeft' || key === 'ArrowDown') return Math.max(0, base - 1);
  if (key === 'Home') return 0;
  if (key === 'End') return max;
  if (key === 'PageUp') return Math.min(max, base + pageStep);
  if (key === 'PageDown') return Math.max(0, base - pageStep);
  return null;
}

export function renderFrameScrubber(episode, current) {
  const frames = episode?.frames || [];
  const count = frames.length;
  const max = Math.max(0, count - 1);
  const hasFrame = Number.isInteger(current) && current >= 0 && current < count;
  const frame = hasFrame ? frames[current] : null;
  const ratio = hasFrame ? scrubberRatio(current, count) : 0;
  const progress = ratio * 100;
  const bubbleText = frameBubbleText(frame, current, count > 0);
  const ariaText = frameAriaValueText(frame, current, count);
  const hasStep = Boolean(frame && physicalStep(frame) !== null);
  const startTick = count ? frameTickLabel(frames[0], 0) : '—';
  const endTick = count ? frameTickLabel(frames[max], max) : '—';
  const countLabel = count ? `${count} recorded ${count === 1 ? 'frame' : 'frames'}` : 'No recorded frames';

  return `<div class="frame-scrubber" id="frame-scrubber" data-empty="${hasFrame ? 'false' : 'true'}" data-has-step="${hasStep ? 'true' : 'false'}" style="--progress:${progress}%;--ratio:${ratio}">
    <div class="scrubber-rail">
      <div class="scrubber-bubble" id="frame-scrubber-bubble" role="presentation" aria-hidden="true"><span class="scrubber-bubble-text">${escapeHtml(bubbleText)}</span><span class="scrubber-bubble-arrow" aria-hidden="true"></span></div>
      <input id="frame-slider" class="timeline-slider" type="range" min="0" max="${max}" step="1" value="${hasFrame ? current : 0}" style="--progress:${progress}%" aria-label="Recorded frame timeline" aria-valuemin="0" aria-valuemax="${max}" aria-valuenow="${hasFrame ? current : 0}" aria-valuetext="${escapeHtml(ariaText)}" aria-keyshortcuts="ArrowLeft ArrowRight Home End PageUp PageDown Space" ${!count ? 'disabled' : ''}>
    </div>
    <div class="frame-ticks" aria-hidden="true"><span>${escapeHtml(startTick)}</span><span class="frame-ticks-center">${escapeHtml(countLabel)}</span><span>${escapeHtml(endTick)}</span></div>
    <span class="sr-only" id="frame-scrubber-status" role="status" aria-live="polite" aria-atomic="true"></span>
  </div>`;
}

let feedbackTimer = null;
let pendingInteraction = null;
let pendingInteractionAt = 0;

function consumePendingInteraction() {
  if (!pendingInteraction || Date.now() - pendingInteractionAt > 180) {
    pendingInteraction = null;
    return null;
  }
  const value = pendingInteraction;
  pendingInteraction = null;
  return value;
}

export function positionScrubberBubble(root = document.getElementById('frame-scrubber')) {
  if (!root) return;
  const slider = root.querySelector('#frame-slider');
  const bubble = root.querySelector('#frame-scrubber-bubble');
  if (!slider || !bubble) return;
  const sliderWidth = slider.clientWidth;
  const bubbleWidth = bubble.offsetWidth;
  if (!sliderWidth || !bubbleWidth) return;

  const max = Number(slider.max) || 0;
  const value = Number(slider.value) || 0;
  const ratio = max > 0 ? Math.max(0, Math.min(1, value / max)) : 0;
  const thumbSize = parseFloat(getComputedStyle(root).getPropertyValue('--thumb-size')) || 14;
  const thumbRadius = thumbSize / 2;
  const thumbX = thumbRadius + ratio * Math.max(0, sliderWidth - thumbRadius * 2);
  const bubbleLeft = Math.max(0, Math.min(Math.max(0, sliderWidth - bubbleWidth), thumbX - bubbleWidth / 2));
  const arrowX = Math.max(10, Math.min(Math.max(10, bubbleWidth - 10), thumbX - bubbleLeft));

  root.style.setProperty('--bubble-left', `${bubbleLeft.toFixed(2)}px`);
  root.style.setProperty('--arrow-x', `${arrowX.toFixed(2)}px`);
  root.dataset.positioned = 'true';
}

function flashFeedback(root, interaction, edge = null) {
  if (!root || !interaction) return;
  clearTimeout(feedbackTimer);
  root.dataset.feedback = interaction;
  root.dataset.active = 'true';
  if (edge) root.dataset.edge = edge;
  else delete root.dataset.edge;
  feedbackTimer = setTimeout(() => {
    if (!root.isConnected) return;
    delete root.dataset.feedback;
    delete root.dataset.edge;
    if (root.dataset.scrubbing !== 'true') delete root.dataset.active;
  }, interaction === 'keyboard' ? 950 : 450);
}

export function syncFrameScrubber(episode, index, options = {}) {
  const frames = episode?.frames || [];
  const count = frames.length;
  const max = Math.max(0, count - 1);
  const hasFrame = Number.isInteger(index) && index >= 0 && index < count;
  const frame = hasFrame ? frames[index] : null;
  const ratio = hasFrame ? scrubberRatio(index, count) : 0;
  const progress = ratio * 100;
  const bubbleText = frameBubbleText(frame, index, count > 0);
  const ariaText = frameAriaValueText(frame, index, count);
  const hasStep = Boolean(frame && physicalStep(frame) !== null);

  const slider = document.getElementById('frame-slider');
  if (slider) {
    slider.max = String(max);
    slider.value = String(hasFrame ? index : 0);
    slider.disabled = !count;
    slider.style.setProperty('--progress', `${progress}%`);
    slider.setAttribute('aria-valuemax', String(max));
    slider.setAttribute('aria-valuenow', String(hasFrame ? index : 0));
    slider.setAttribute('aria-valuetext', ariaText);
  }

  const root = document.getElementById('frame-scrubber');
  if (!root) return;
  root.dataset.empty = hasFrame ? 'false' : 'true';
  root.dataset.hasStep = hasStep ? 'true' : 'false';
  root.style.setProperty('--progress', `${progress}%`);
  root.style.setProperty('--ratio', String(ratio));

  const textNode = root.querySelector('.scrubber-bubble-text');
  if (textNode) textNode.textContent = bubbleText;

  positionScrubberBubble(root);

  const interaction = options.interaction || consumePendingInteraction();
  if (interaction) flashFeedback(root, interaction, options.edge || null);
  if (options.announce || interaction === 'keyboard') {
    const status = document.getElementById('frame-scrubber-status');
    if (status) status.textContent = ariaText;
  }
}

let initialized = false;
let lastTouchScrubAt = 0;

export function shouldIgnoreRangeInput(slider) {
  const root = slider?.closest?.('#frame-scrubber');
  return Boolean(root?.dataset.inputMode === 'touch' && Date.now() - lastTouchScrubAt < 120);
}

export function initFrameScrubber({ getEpisode, getFrame, setFrame, togglePlayback }) {
  if (initialized || typeof document === 'undefined') return;
  initialized = true;

  const endScrub = () => {
    const root = document.getElementById('frame-scrubber');
    if (!root) return;
    delete root.dataset.scrubbing;
    delete root.dataset.inputMode;
    if (!root.dataset.feedback) delete root.dataset.active;
  };

  const mapClientXToFrame = (slider, clientX) => {
    const rect = slider.getBoundingClientRect();
    const max = Number(slider.max) || 0;
    if (!rect.width || max <= 0) return 0;
    const root = slider.closest('#frame-scrubber');
    const thumbSize = (root ? parseFloat(getComputedStyle(root).getPropertyValue('--thumb-size')) : 0) || 14;
    const thumbRadius = thumbSize / 2;
    const usable = Math.max(1, rect.width - thumbRadius * 2);
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left - thumbRadius) / usable));
    return Math.round(ratio * max);
  };

  document.addEventListener('pointerdown', (event) => {
    if (event.target?.id !== 'frame-slider' || event.target.disabled) return;
    const root = event.target.closest('#frame-scrubber');
    if (!root) return;
    const mode = event.pointerType === 'touch' ? 'touch' : 'pointer';
    root.dataset.scrubbing = 'true';
    root.dataset.inputMode = mode;
    root.dataset.active = 'true';
    positionScrubberBubble(root);
  });

  document.addEventListener('pointerenter', (event) => {
    if (event.target?.id !== 'frame-slider') return;
    positionScrubberBubble(event.target.closest('#frame-scrubber'));
  }, true);

  document.addEventListener('touchstart', (event) => {
    if (event.target?.id !== 'frame-slider' || event.target.disabled) return;
    const root = event.target.closest('#frame-scrubber');
    if (!root) return;
    root.dataset.scrubbing = 'true';
    root.dataset.inputMode = 'touch';
    root.dataset.active = 'true';
    const touch = event.touches?.[0];
    if (touch) {
      lastTouchScrubAt = Date.now();
      const next = mapClientXToFrame(event.target, touch.clientX);
      if (next !== getFrame()) setFrame(next, { interaction: 'touch' });
      else positionScrubberBubble(root);
    } else {
      positionScrubberBubble(root);
    }
  }, { passive: true });

  document.addEventListener('touchmove', (event) => {
    if (event.target?.id !== 'frame-slider' || event.target.disabled) return;
    const touch = event.touches?.[0];
    if (!touch) return;
    lastTouchScrubAt = Date.now();
    const next = mapClientXToFrame(event.target, touch.clientX);
    if (next !== getFrame()) setFrame(next, { interaction: 'touch' });
  }, { passive: true });

  window.addEventListener('pointerup', endScrub);
  window.addEventListener('pointercancel', endScrub);
  window.addEventListener('touchend', endScrub);
  window.addEventListener('touchcancel', endScrub);

  document.addEventListener('focusin', (event) => {
    if (event.target?.id !== 'frame-slider') return;
    const root = event.target.closest('#frame-scrubber');
    if (!root) return;
    root.dataset.focused = 'true';
    positionScrubberBubble(root);
  });

  document.addEventListener('focusout', (event) => {
    if (event.target?.id !== 'frame-slider') return;
    const root = event.target.closest('#frame-scrubber');
    if (!root) return;
    delete root.dataset.focused;
    endScrub();
  });

  document.addEventListener('keydown', (event) => {
    const target = event.target;
    if (target?.id === 'frame-slider') {
      const episode = getEpisode();
      const count = episode?.frames?.length || 0;
      if (!count) return;
      if (event.key === ' ') {
        event.preventDefault();
        togglePlayback();
        flashFeedback(target.closest('#frame-scrubber'), 'keyboard');
        return;
      }
      const max = count - 1;
      const current = getFrame();
      const next = resolveSliderKeyTarget(event.key, current, max);
      if (next === null) return;
      event.preventDefault();
      const edge = next === current ? (current === 0 ? 'start' : current === max ? 'end' : null) : null;
      if (next !== current) setFrame(next, { interaction: 'keyboard', announce: true });
      else syncFrameScrubber(episode, current, { interaction: 'keyboard', announce: true, edge });
      return;
    }

    if (['INPUT', 'SELECT', 'TEXTAREA', 'VIDEO'].includes(target?.tagName)) return;
    if (!document.getElementById('frame-slider')) return;
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
      pendingInteraction = 'keyboard';
      pendingInteractionAt = Date.now();
    }
  }, true);

  window.addEventListener('resize', () => positionScrubberBubble());
  document.fonts?.ready?.then(() => positionScrubberBubble());

  const appRoot = document.getElementById('app');
  if (appRoot && typeof MutationObserver !== 'undefined') {
    const observer = new MutationObserver(() => {
      const scrubber = document.getElementById('frame-scrubber');
      if (scrubber && scrubber.dataset.positioned !== 'true') {
        requestAnimationFrame(() => positionScrubberBubble(scrubber));
      }
    });
    observer.observe(appRoot, { childList: true });
  }
}
