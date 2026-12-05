const toastTimers = new WeakMap();

export async function fetchJson(url, options = {}) {
  const { timeoutMs = 20000, signal: externalSignal, ...fetchOpts } = options;
  const controller = new AbortController();
  const onExternalAbort = () => controller.abort(externalSignal?.reason);
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort(externalSignal.reason);
    else externalSignal.addEventListener('abort', onExternalAbort, { once: true });
  }
  const timer = timeoutMs > 0 ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const response = await fetch(url, { ...fetchOpts, signal: controller.signal });
    if (!response.ok) {
      let message = `HTTP ${response.status}`;
      try {
        const body = await response.json();
        message = body?.error || body?.detail || message;
      } catch {
        /* keep status code */
      }
      const err = new Error(message);
      err.status = response.status;
      throw err;
    }
    return await response.json();
  } catch (error) {
    if (error?.name === 'AbortError' && !externalSignal?.aborted) {
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s: ${url}`);
    }
    if (error instanceof TypeError) {
      throw new Error(`Could not reach viewer server at ${url}`);
    }
    throw error;
  } finally {
    if (timer !== null) clearTimeout(timer);
    if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
  }
}

export function createSseClient(url, { event = 'message', onEvent, onOpen, onError, initialBackoffMs = 1000, maxBackoffMs = 15000 } = {}) {
  let source = null;
  let retryTimer = null;
  let backoff = initialBackoffMs;
  let closed = false;

  function connect() {
    if (closed) return;
    if (source) {
      try { source.close(); } catch { /* ignore */ }
      source = null;
    }
    source = new EventSource(url);
    source.onopen = () => {
      backoff = initialBackoffMs;
      if (onOpen) onOpen();
    };
    const handleMessage = (ev) => {
      let parsed = null;
      try {
        parsed = JSON.parse(ev.data);
      } catch (err) {
        if (onError) onError(err);
        return;
      }
      if (onEvent) onEvent(parsed, ev);
    };
    if (event && event !== 'message') {
      source.addEventListener(event, handleMessage);
    } else {
      source.onmessage = handleMessage;
    }
    source.onerror = (err) => {
      if (onError) onError(err);
      if (closed) return;
      if (source && source.readyState === EventSource.CLOSED) {
        clearTimeout(retryTimer);
        retryTimer = setTimeout(connect, backoff);
        backoff = Math.min(maxBackoffMs, backoff * 2);
      }
    };
  }

  connect();

  return {
    close() {
      closed = true;
      clearTimeout(retryTimer);
      if (source) {
        try { source.close(); } catch { /* ignore */ }
        source = null;
      }
    },
    reconnect() {
      if (closed) return;
      backoff = initialBackoffMs;
      connect();
    },
  };
}

export function showToast(message, { elementId = 'toast', durationMs = 2200 } = {}) {
  const node = document.getElementById(elementId);
  if (!node) return;
  node.textContent = String(message ?? '');
  node.classList.add('show');
  const prev = toastTimers.get(node);
  if (prev) clearTimeout(prev);
  toastTimers.set(
    node,
    setTimeout(() => node.classList.remove('show'), durationMs),
  );
}

export const toast = showToast;

export async function copyText(text, successMessage = 'Copied to clipboard', toastOpts = {}) {
  const str = String(text ?? '');
  try {
    await navigator.clipboard.writeText(str);
    showToast(successMessage, toastOpts);
    return true;
  } catch {
    try {
      const ta = document.createElement('textarea');
      ta.value = str;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      showToast(successMessage, toastOpts);
      return true;
    } catch {
      showToast('Copy failed', toastOpts);
      return false;
    }
  }
}
