export function fmt(n, d = 1) {
  if (n == null || Number.isNaN(Number(n))) return '—';
  return Number(n).toLocaleString('en-US', {
    maximumFractionDigits: d,
    minimumFractionDigits: d === 0 ? 0 : Math.min(d, 1),
  });
}

export function formatNumber(value) {
  if (value == null || Number.isNaN(Number(value))) return '0';
  return new Intl.NumberFormat('en-US').format(Number(value));
}

export function fmtCompact(n) {
  if (n == null || Number.isNaN(Number(n))) return '—';
  const v = Number(n);
  if (Math.abs(v) >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (Math.abs(v) >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (Math.abs(v) >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(Math.round(v));
}

export function fmtPct(ratio, d = 1) {
  if (ratio == null || Number.isNaN(Number(ratio))) return '—';
  return `${(Number(ratio) * 100).toFixed(d)}%`;
}

export function fmtUsd(x) {
  if (x == null || Number.isNaN(Number(x))) return '—';
  const v = Number(x);
  if (v === 0) return '$0.00';
  if (Math.abs(v) < 0.01) return `$${v.toFixed(4)}`;
  if (Math.abs(v) < 1) return `$${v.toFixed(3)}`;
  return `$${v.toFixed(2)}`;
}

export function duration(sec) {
  if (sec == null || Number.isNaN(Number(sec))) return '—';
  const s = Math.max(0, Number(sec));
  if (s < 1) return `${Math.round(s * 1000)} ms`;
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${Math.round(s % 60)}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) return '—';
  const total = Math.max(0, Math.round(Number(seconds)));
  if (total < 60) return `${total}s`;
  const minutes = Math.floor(total / 60);
  const hours = Math.floor(minutes / 60);
  return hours ? `${hours}h ${minutes % 60}m` : `${minutes}m ${total % 60}s`;
}

export function timeLabel(ts) {
  if (!ts) return '—';
  return new Date(ts * 1000).toLocaleTimeString([], { hour12: false });
}

export function relativeTime(ts) {
  if (!ts) return '—';
  const d = Math.max(0, Math.floor(Date.now() / 1000 - ts));
  if (d < 5) return 'just now';
  if (d < 60) return `${d}s ago`;
  if (d < 3600) return `${Math.floor(d / 60)}m ago`;
  return `${Math.floor(d / 3600)}h ago`;
}

export function formatDate(value) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat('en-GB', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
    timeZone: 'Asia/Shanghai',
  }).format(date);
}

export function formatShortDate(value) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat('en-GB', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
    timeZone: 'Asia/Shanghai',
  }).format(date);
}

export function stateText(s) {
  return (
    {
      running: 'Running',
      pending: 'Queued',
      queued: 'Queued',
      passed: 'Passed',
      failed: 'Failed',
      invalid: 'Invalid',
      error: 'Error',
      finished: 'Finished',
      stopped: 'Stopped',
      completed: 'Completed',
      cancelled: 'Cancelled',
      aborted: 'Aborted',
      blocked: 'Blocked',
    }[s] || (s ? s[0].toUpperCase() + s.slice(1) : '—')
  );
}

export function countLabel(n, singular, plural = `${singular}s`) {
  return `${fmt(n, 0)} ${Number(n) === 1 ? singular : plural}`;
}

export function shellQuote(value) {
  const text = String(value ?? '');
  if (/^[A-Za-z0-9_./:-]+$/.test(text)) return text;
  return `'${text.replace(/'/g, "'\\''")}'`;
}

export function prettyJson(value) {
  return JSON.stringify(value, null, 2);
}

export function formatVector(vector, precision = 3) {
  if (!Array.isArray(vector)) return '—';
  return `[${vector.map((item) => Number(item).toFixed(precision)).join(', ')}]`;
}

export function modelLabel(model) {
  if (!model) return '—';
  return String(model).split('/').pop();
}
