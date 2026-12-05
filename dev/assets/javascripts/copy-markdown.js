(() => {
  const BUTTON_CLASS = "pi-rua-copy-md-btn";

  function markdownUrlForLocation() {
    const { pathname } = window.location;
    if (pathname.endsWith("/index.html")) return "./index.md";
    if (pathname.endsWith(".html")) return pathname.replace(/\.html$/, ".md");
    return pathname.endsWith("/") ? "./index.md" : `${pathname}/index.md`;
  }

  function injectCopyButton() {
    if (window.location.pathname.endsWith("/404.html")) return;
    const article = document.querySelector("article.md-content__inner");
    const heading = article && article.querySelector("h1");
    if (!article || !heading || article.querySelector(`.${BUTTON_CLASS}`)) return;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `md-content__button ${BUTTON_CLASS}`;
    btn.title = "Copy page source as Markdown";
    btn.textContent = "Copy as Markdown";
    btn.style.cssText =
      "float:right;margin:0.25rem 0 0.5rem 0.75rem;padding:0.2rem 0.55rem;" +
      "font-size:0.72rem;border:1px solid var(--md-default-fg-color--lighter);" +
      "border-radius:0.25rem;background:transparent;color:var(--md-default-fg-color--light);" +
      "cursor:pointer;";

    btn.addEventListener("click", async () => {
      const original = btn.textContent;
      try {
        const res = await fetch(markdownUrlForLocation(), { credentials: "same-origin" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        await navigator.clipboard.writeText(await res.text());
        btn.textContent = "Copied!";
      } catch (_err) {
        btn.textContent = "Copy failed";
      }
      window.setTimeout(() => {
        btn.textContent = original;
      }, 1800);
    });

    article.insertBefore(btn, heading);
  }

  if (typeof window.document$ !== "undefined" && window.document$.subscribe) {
    window.document$.subscribe(injectCopyButton);
  } else {
    document.addEventListener("DOMContentLoaded", injectCopyButton);
  }
})();
