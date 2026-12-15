// Main interactions: theme, reveal, title links.
const root = document.documentElement;
const toggle = document.getElementById('theme-toggle');
const metaTheme = document.querySelector('meta[name="theme-color"]');

const THEME_COLORS = { dark: '#121417', light: '#faf8f3' };

function applyTheme(next, persist = true) {
  root.setAttribute('data-theme', next);
  toggle?.setAttribute('aria-pressed', String(next === 'dark'));
  toggle?.setAttribute('aria-label', next === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  if (metaTheme) metaTheme.setAttribute('content', THEME_COLORS[next]);
  if (persist) {
    try { localStorage.setItem('theme', next); } catch { /* private mode */ }
  }
}

function currentTheme() {
  return root.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

// Sync toggle state with theme set in <head> (avoids FOUC mismatch).
applyTheme(currentTheme(), false);

toggle?.addEventListener('click', () => {
  const next = currentTheme() === 'dark' ? 'light' : 'dark';
  // Smooth cross-fade where supported, instant otherwise.
  if (document.startViewTransition) {
    document.startViewTransition(() => applyTheme(next));
  } else {
    applyTheme(next);
  }
});

// Follow OS changes only when the user has no saved preference.
try {
  if (!localStorage.getItem('theme')) {
    window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', (e) => {
      applyTheme(e.matches ? 'light' : 'dark', false);
    });
  }
} catch { /* ignore */ }

// --- Staggered scroll reveal ---
const revealEls = document.querySelectorAll('.reveal');
if ('IntersectionObserver' in window && revealEls.length) {
  // Stagger siblings inside the same parent for a cascading feel.
  const groups = new Map();
  revealEls.forEach((el) => {
    const parent = el.parentElement;
    if (!groups.has(parent)) groups.set(parent, []);
    groups.get(parent).push(el);
  });
  groups.forEach((items) => {
    if (items.length > 1) {
      items.forEach((el, i) => {
        if (i > 0 && i <= 5 && !el.classList.contains('reveal-delay-1')) {
          el.style.transitionDelay = `${Math.min(i * 60, 300)}ms`;
        }
      });
    }
  });

  const obs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        e.target.classList.add('visible');
        obs.unobserve(e.target);
      }
    });
  }, { threshold: 0.08, rootMargin: '0px 0px -30px 0px' });
  revealEls.forEach((el) => obs.observe(el));
} else {
  revealEls.forEach((el) => el.classList.add('visible'));
}

// --- Selected / All publications ---
const pubListEl = document.getElementById('pub-list');
const filterEl = document.querySelector('.pub-filter');
if (pubListEl) {
  const items = [...pubListEl.querySelectorAll('.pub-item')];

  // Show each year once: hide the label on rows that repeat the previous visible year.
  const markYears = () => {
    let prev = null;
    items.forEach((item) => {
      if (getComputedStyle(item).display === 'none') return;
      item.classList.toggle('year-repeat', item.dataset.year === prev);
      prev = item.dataset.year;
    });
  };

  const selectedCount = items.filter((i) => i.dataset.selected === 'true').length;
  if (filterEl && selectedCount && selectedCount < items.length) {
    const buttons = filterEl.querySelectorAll('button');
    const allLink = document.createElement('button');
    allLink.type = 'button';
    allLink.className = 'pub-filter-all';
    allLink.textContent = `Show all ${items.length} publications`;
    pubListEl.after(allLink);

    const setFilter = (mode) => {
      pubListEl.classList.toggle('only-selected', mode === 'selected');
      buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.filter === mode)));
      allLink.hidden = mode !== 'selected';
      // Rows hidden at load never intersected, so reveal them now.
      if (mode === 'all') items.forEach((i) => i.classList.add('visible'));
      markYears();
    };
    buttons.forEach((b) => b.addEventListener('click', () => setFilter(b.dataset.filter)));
    allLink.addEventListener('click', () => setFilter('all'));
    filterEl.hidden = false;
    setFilter('selected');
  } else {
    markYears();
  }
}

// --- Portrait: wireframe/clay render to real photo (loaded lazily; the <img> remains the fallback) ---
const photoWrap = document.querySelector('.profile-photo');
if (photoWrap && 'IntersectionObserver' in window) {
  import('./sim2real-portrait.js')
    .then((m) => m.initSim2RealPortrait(photoWrap))
    .catch(() => { /* keep the plain photo */ });
}

// --- Footer year ---
const yearEl = document.getElementById('year');
if (yearEl) yearEl.textContent = String(new Date().getFullYear());

// --- Linkify publication and thesis titles to their primary link ---
document.querySelectorAll('.pub-item, .thesis-card').forEach((item) => {
  const title = item.querySelector('.pub-title');
  const primary = item.querySelector('.pub-meta a');
  if (!title || !primary || title.querySelector('a')) return;
  const link = document.createElement('a');
  link.href = primary.href;
  link.rel = 'noopener noreferrer';
  link.textContent = title.textContent;
  title.replaceChildren(link);
});
