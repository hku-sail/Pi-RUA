function sanitizeNextTarget(raw) {
  if (typeof raw !== 'string') return '/dashboard';
  const trimmed = raw.trim();
  if (!trimmed || !trimmed.startsWith('/') || trimmed.startsWith('//')) return '/dashboard';
  return trimmed;
}

function readFragmentKey() {
  const hash = location.hash.replace(/^#/, '');
  if (!hash) return '';
  const params = new URLSearchParams(hash);
  return (params.get('key') || '').trim();
}

function scrubFragment() {
  if (location.hash) {
    history.replaceState(null, '', location.pathname + location.search);
  }
}

async function submitSessionKey(entryKey, nextTarget, statusEl, submitBtn) {
  if (!entryKey) {
    if (statusEl) statusEl.textContent = 'Please enter an access key.';
    return;
  }
  if (submitBtn) submitBtn.disabled = true;
  if (statusEl) statusEl.textContent = 'Signing in…';
  try {
    const response = await fetch('/api/auth/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'same-origin',
      body: JSON.stringify({ entry_key: entryKey, next: nextTarget }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data?.ok) {
      if (statusEl) statusEl.textContent = data?.error || `Sign-in failed (HTTP ${response.status})`;
      if (submitBtn) submitBtn.disabled = false;
      return;
    }
    const target = sanitizeNextTarget(data.redirect || nextTarget);
    location.replace(target);
  } catch {
    if (statusEl) statusEl.textContent = 'Could not reach viewer server. Retry in a moment.';
    if (submitBtn) submitBtn.disabled = false;
  }
}

function initLoginPage() {
  const form = document.getElementById('loginForm');
  const input = document.getElementById('entryKeyInput');
  const statusEl = document.getElementById('loginStatus');
  const submitBtn = form?.querySelector('button[type="submit"]') || null;
  const nextTarget = sanitizeNextTarget(new URLSearchParams(location.search).get('next') || '/dashboard');

  const fragmentKey = readFragmentKey();
  if (fragmentKey) {
    scrubFragment();
    submitSessionKey(fragmentKey, nextTarget, statusEl, submitBtn);
  }

  if (form) {
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      const key = (input?.value || '').trim();
      submitSessionKey(key, nextTarget, statusEl, submitBtn);
    });
  }
}

initLoginPage();
