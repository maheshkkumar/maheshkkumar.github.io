// Main interactions: theme, reveal, title links, citations.
import { citations } from './citations.js';

const root = document.documentElement;
const toggle = document.getElementById('theme-toggle');
const metaTheme = document.querySelector('meta[name="theme-color"]');

const THEME_COLORS = { dark: '#12110e', light: '#f5f0e4' };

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
        if (i > 0 && i <= 5) {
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
    allLink.addEventListener('click', (e) => {
      setFilter('all');
      // The button hides itself, so hand focus to the first newly shown paper.
      // Only keyboard activation (detail 0) should scroll to it.
      items.find((i) => i.dataset.selected !== 'true')
        ?.querySelector('.pub-title a, .pub-meta a')
        ?.focus({ preventScroll: e.detail > 0 });
    });
    filterEl.hidden = false;
    setFilter('selected');
  } else {
    markYears();
  }
}

// --- Footer year ---
const yearEl = document.getElementById('year');
if (yearEl) yearEl.textContent = String(new Date().getFullYear());

// --- Link each title and stamp to the row's primary link ---
document.querySelectorAll('.pub-item').forEach((item) => {
  const title = item.querySelector('.pub-title');
  const primary = item.querySelector('.pub-meta a');
  if (!title || !primary || title.querySelector('a')) return;
  const link = document.createElement('a');
  link.href = primary.href;
  link.rel = 'noopener noreferrer';
  link.textContent = title.textContent;
  title.replaceChildren(link);

  // Mouse/touch shortcut only: the title already provides the keyboard stop.
  const art = item.querySelector('.pub-thumb .art');
  if (art) {
    const stampLink = document.createElement('a');
    stampLink.href = primary.href;
    stampLink.rel = 'noopener noreferrer';
    stampLink.tabIndex = -1;
    art.replaceWith(stampLink);
    stampLink.append(art);
  }
});

// --- "Cite" copies the paper's BibTeX ---
document.querySelectorAll('.pub-item').forEach((item) => {
  const bibtex = citations[item.querySelector('.pub-thumb')?.dataset.art];
  const meta = item.querySelector('.pub-meta');
  if (!bibtex || !meta) return;
  // The separator belongs to the wrapper so it isn't part of the button.
  const wrap = document.createElement('span');
  wrap.setAttribute('aria-live', 'polite');
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'pub-cite';
  button.title = 'Copy BibTeX';
  button.textContent = 'Cite';
  let timer;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(bibtex);
      button.textContent = 'BibTeX copied';
    } catch {
      button.textContent = 'Copy failed';
    }
    clearTimeout(timer);
    timer = setTimeout(() => { button.textContent = 'Cite'; }, 1800);
  });
  wrap.append(button);
  meta.append(wrap);
});

// --- Touch screens have no hover: play each stamp once as it scrolls into view ---
if ('IntersectionObserver' in window && window.matchMedia('(hover: none)').matches) {
  const stampObs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      e.target.closest('.pub-item').classList.add('play');
      stampObs.unobserve(e.target);
    });
  }, { threshold: 1, rootMargin: '0px 0px -12% 0px' });
  document.querySelectorAll('.pub-item .pub-thumb').forEach((el) => stampObs.observe(el));
}
