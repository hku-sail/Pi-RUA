(() => {
  let failed = false;

  window.__viewerBootError = (title, detail, command = '') => {
    if (failed || document.querySelector('.app-shell')) return;
    failed = true;
    const app = document.getElementById('app');
    if (!app) return;
    app.innerHTML = '';
    const screen = document.createElement('div');
    screen.className = 'boot-screen';
    const card = document.createElement('section');
    card.className = 'boot-card';
    const heading = document.createElement('h1');
    heading.textContent = title;
    const message = document.createElement('p');
    message.textContent = detail;
    card.append(heading, message);
    if (command) {
      const code = document.createElement('code');
      code.textContent = command;
      card.appendChild(code);
    }
    const hint = document.createElement('small');
    hint.textContent = `Current URL: ${location.href}`;
    card.appendChild(hint);
    screen.appendChild(card);
    app.appendChild(screen);
  };

  if (location.protocol === 'file:') {
    window.__viewerBootError(
      'Start the trace server first',
      'Start the Trace Viewer server from the project directory, then open the URL printed in the terminal.',
      './exp viewer --port 8765',
    );
  }

  window.addEventListener(
    'error',
    (event) => {
      const target = event.target;
      if (target && target.id === 'app-module-script') {
        window.__viewerBootError(
          'Application script could not be loaded',
          'Check that the server can serve /static/trace/app.js, lib.js, and the view modules.',
        );
      } else if (target && (target.tagName === 'LINK' || target.tagName === 'SCRIPT')) {
        window.__viewerBootError(
          'Page assets could not be loaded',
          `Could not load ${target.href || target.src || 'an asset'}. Check the server log.`,
        );
      }
    },
    true,
  );

  setTimeout(() => {
    if (!failed && !document.querySelector('.app-shell')) {
      window.__viewerBootError(
        'Page load timed out',
        'Check the server, access to TRACE_ROOT, and the browser console.',
      );
    }
  }, 60000);
})();
