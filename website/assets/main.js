/* Shared site behaviour: theme + reveal. Page-specific JS stays inline per page. */
(function () {
  const root = document.documentElement;
  let stored;
  try { stored = localStorage.getItem('lightstack-theme'); } catch { /* preference is optional */ }
  const prefers = matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  root.setAttribute('data-theme', stored === 'dark' || stored === 'light' ? stored : prefers);

  function refreshToggle() {
    const btn = document.getElementById('themeToggle');
    if (!btn) return;
    btn.setAttribute('aria-label',
      root.getAttribute('data-theme') === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  }

  document.addEventListener('DOMContentLoaded', () => {
    refreshToggle();
    if ('IntersectionObserver' in window && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      const reveals = document.querySelectorAll('.reveal');
      const io = new IntersectionObserver((es) => es.forEach((e) => {
        if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
      }), { threshold: 0 });
      root.setAttribute('data-reveal', '');
      reveals.forEach((el) => io.observe(el));
    }
    const menu = document.querySelector('.mobile-nav');
    if (menu) {
      menu.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && menu.open) {
          menu.open = false;
          menu.querySelector('summary').focus();
        }
      });
      document.addEventListener('click', (event) => {
        if (menu.open && !menu.contains(event.target)) menu.open = false;
      });
    }
  });

  window.lightstackSetTheme = function (theme) {
    root.setAttribute('data-theme', theme);
    try { localStorage.setItem('lightstack-theme', theme); } catch { /* session theme still works */ }
    const m = document.querySelector('meta[name="theme-color"]');
    if (m) m.content = getComputedStyle(document.documentElement).getPropertyValue('--paper').trim();
    refreshToggle();
    document.dispatchEvent(new CustomEvent('lightstack:theme', { detail: { theme } }));
  };

  document.addEventListener('click', (e) => {
    if (e.target.closest('#themeToggle')) {
      const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      window.lightstackSetTheme(next);
    }
  });
})();
