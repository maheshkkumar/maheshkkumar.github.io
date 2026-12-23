// Main interactions: theme, reveal, title links, citations.
import { citations } from './citations.js';

const root = document.documentElement;
const toggle = document.getElementById('theme-toggle');
const metaTheme = document.querySelector('meta[name="theme-color"]');

const THEME_COLORS = { dark: '#1d1914', light: '#f5f0e4' };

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

// --- Selected / all publications ---
const pubListEl = document.getElementById('pub-list');
// The heading says when only some papers are listed; Album always shows them all.
function nameList() {
  const { classList } = pubListEl;
  const some = classList.contains('only-selected') && !classList.contains('album');
  document.getElementById('pubs-heading').textContent = some ? 'Selected publications' : 'Publications';
}
if (pubListEl) {
  const items = [...pubListEl.querySelectorAll('.pub-item')];

  const extras = items.filter((i) => i.dataset.selected !== 'true');
  if (extras.length && extras.length < items.length) {
    const toggleAll = document.createElement('button');
    toggleAll.type = 'button';
    toggleAll.className = 'pub-toggle';
    pubListEl.after(toggleAll);

    const showAll = (all) => {
      pubListEl.classList.toggle('only-selected', !all);
      nameList();
      toggleAll.textContent = all ? 'Show selected only' : `Show all ${items.length} publications`;
      // Rows hidden at load never intersected, so reveal them now.
      if (all) items.forEach((i) => i.classList.add('visible'));
    };
    toggleAll.addEventListener('click', (e) => {
      const all = pubListEl.classList.contains('only-selected');
      showAll(all);
      if (all) {
        // Continue from the first newly shown paper.
        // Only keyboard activation (detail 0) should scroll to it.
        extras[0].querySelector('.pub-title a')?.focus({ preventScroll: e.detail > 0 });
      } else {
        // The list just got much shorter: keep the button in view.
        toggleAll.scrollIntoView({ block: 'center', behavior: 'instant' });
      }
    });
    showAll(false);
  }
}

// --- Stamps introduce themselves: each acts out its paper once when first seen ---
const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
const INTRO_MS = 3600; // a little longer than the longest stamp animation
const unseen = new Set(document.querySelectorAll('.pub-item .pub-thumb'));
const fullyVisible = (stamp) => {
  const { top, bottom, width } = stamp.getBoundingClientRect();
  return width > 0 && top >= 0 && bottom <= window.innerHeight;
};
let stampObs = null;
// Play the stamps one after another, then let go so hovering can replay them.
function introduce(stamps, step) {
  stamps.forEach((stamp, i) => {
    unseen.delete(stamp);
    stampObs?.unobserve(stamp);
    if (calm.matches) return;
    const item = stamp.closest('.pub-item');
    setTimeout(() => {
      if (item.classList.contains('play')) return;
      item.classList.add('play');
      setTimeout(() => item.classList.remove('play'), INTRO_MS);
    }, i * step);
  });
}
if ('IntersectionObserver' in window) {
  stampObs = new IntersectionObserver((entries) => {
    // While stamps glide between views, wait: they are introduced on landing.
    if (root.classList.contains('gliding')) return;
    introduce(entries.filter((e) => e.isIntersecting).map((e) => e.target), 200);
  }, { threshold: 1, rootMargin: '0px 0px -12% 0px' });
  unseen.forEach((stamp) => stampObs.observe(stamp));
}

// --- Stamps glide between List and Album (instant where unsupported or motion is reduced) ---
let lastGlide = null;
function glideStamps(update, landed) {
  if (!document.startViewTransition || calm.matches) {
    update();
    landed();
    return;
  }
  const stamps = [...pubListEl.querySelectorAll('.pub-thumb')];
  // Only stamps on screen take part, so nothing flies in from far down the page.
  const nameVisible = () => stamps.forEach((stamp) => {
    const { top, bottom, width } = stamp.getBoundingClientRect();
    const onScreen = width > 0 && bottom > 0 && top < window.innerHeight;
    stamp.style.viewTransitionName = onScreen ? `stamp-${stamp.dataset.art}` : '';
  });
  nameVisible();
  root.classList.add('gliding');
  const glide = document.startViewTransition(() => {
    const before = new Set(stamps.filter((stamp) => stamp.style.viewTransitionName));
    update();
    nameVisible();
    // Keep the name on stamps that leave the screen, so they glide out.
    before.forEach((stamp) => { stamp.style.viewTransitionName = `stamp-${stamp.dataset.art}`; });
  });
  lastGlide = glide;
  glide.ready.catch(() => { /* skipped, e.g. by a second click: the view still changes */ });
  glide.finished.finally(() => {
    if (lastGlide !== glide) return;
    root.classList.remove('gliding');
    stamps.forEach((stamp) => { stamp.style.viewTransitionName = ''; });
    landed();
  });
}

// --- List / Album view: the album shows every stamp as one sheet ---
const pubHeader = document.querySelector('#publications .section-header');
if (pubListEl && pubHeader) {
  const views = document.createElement('div');
  views.className = 'view-switch';
  views.setAttribute('role', 'group');
  views.setAttribute('aria-label', 'Publications view');
  let showingAlbum = false;
  const buttons = ['List', 'Album'].map((name) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = name;
    button.setAttribute('aria-pressed', String(name === 'List'));
    button.addEventListener('click', () => {
      const album = name === 'Album';
      // The list itself changes a moment later, so remember the choice here.
      if (album === showingAlbum) return;
      showingAlbum = album;
      glideStamps(() => {
        pubListEl.classList.toggle('album', album);
        nameList();
        // Rows hidden in the short list never intersected, so reveal them now.
        if (album) pubListEl.querySelectorAll('.pub-item').forEach((i) => i.classList.add('visible'));
        buttons.forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
      }, () => {
        // A quick wave across the album; back in the list, only stamps not seen yet.
        const stamps = [...pubListEl.querySelectorAll('.pub-thumb')].filter(fullyVisible);
        introduce(album ? stamps : stamps.filter((stamp) => unseen.has(stamp)), 90);
      });
    });
    return button;
  });
  views.append(...buttons);
  pubHeader.append(views);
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
  if (title.dataset.short) {
    // Album view swaps the full title for a short one.
    const full = document.createElement('span');
    full.className = 'title-full';
    full.textContent = title.textContent;
    const short = document.createElement('span');
    short.className = 'title-short';
    short.textContent = title.dataset.short;
    link.replaceChildren(full, short);
  }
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
