// Portrait as depth-lifted, anisotropic Gaussian splats.
//
// Splats are sampled from the photo where it has detail (eyes, hair, collar get many small
// splats; the flat wall gets fewer, larger ones). Each splat is an ellipse stretched along
// the local image structure, like a trained 3D Gaussian. Depth comes from a monocular depth
// map with hard person/background edges (images/portrait-splat.png: R depth, G background
// depth continued behind the person, B band behind the silhouette). A hidden layer of
// background splats (colour from images/portrait-behind.jpg) fills what the head uncovers
// when the view turns.
//
// Splats assemble on load, turn toward the cursor and pull apart in depth on hover/tap.
// The plain <img> stays in the DOM as the fallback and for screen readers.

const RES = 320;             // analysis grid over the square crop
const TARGET = 26000;        // expected number of foreground/background splats
const BEHIND_RATE = 0.35;    // sampling rate for fill splats in the silhouette band
const DEPTH = 0.55;          // z range in clip units (photo spans -1..1)
const CAM = 3.2;             // camera distance for the perspective divide
const MAX_YAW = 0.17;        // radians, ~10 degrees
const MAX_PITCH = 0.11;
const ASSEMBLE_MS = 1600;
const MAX_POINT = 48;        // px; keeps point sprites well under driver limits

const VERT = `
attribute vec3 a_pos;
attribute vec3 a_col;
attribute vec3 a_from;
attribute float a_rand;
attribute vec3 a_shape;     // sigma along, sigma across (clip units), angle
uniform float u_t;
uniform float u_spread;
uniform vec2 u_rot;
uniform float u_halfpx;     // canvas half-width in device pixels
varying vec3 v_col;
varying float v_alpha;
varying vec2 v_sig;         // sigmas in pixels
varying vec2 v_dir;         // cos, sin of ellipse angle
varying float v_size;
void main() {
  float local = clamp((u_t - a_rand * 0.4) / 0.6, 0.0, 1.0);
  float e = 1.0 - pow(1.0 - local, 3.0);
  vec3 p = a_pos;
  p.z = p.z * (1.0 + 2.2 * u_spread) + (a_rand - 0.5) * 0.25 * u_spread;
  p.xy *= (${CAM.toFixed(1)} - a_pos.z) / ${CAM.toFixed(1)}; // rest pose reproduces the photo exactly
  p = mix(a_from, p, e);
  float cy = cos(u_rot.x), sy = sin(u_rot.x);
  p = vec3(cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z);
  float cx = cos(u_rot.y), sx = sin(u_rot.y);
  p = vec3(p.x, cx * p.y - sx * p.z, sx * p.y + cx * p.z);
  float w = (${CAM.toFixed(1)} - p.z) / ${CAM.toFixed(1)};
  float zoom = 1.0 + 0.45 * (abs(u_rot.x) + abs(u_rot.y)); // keep the circle's edge covered
  gl_Position = vec4(p.xy * zoom, 0.0, w);
  float shrink = 1.0 - 0.3 * u_spread;                      // gaps open up as splats separate
  v_sig = a_shape.xy * u_halfpx * zoom * shrink / w;
  v_dir = vec2(cos(a_shape.z), sin(a_shape.z));
  v_size = min(6.0 * max(v_sig.x, v_sig.y) + 1.0, ${MAX_POINT.toFixed(1)});
  gl_PointSize = v_size;
  v_col = a_col;
  v_alpha = e;
}`;

const FRAG = `
precision mediump float;
varying vec3 v_col;
varying float v_alpha;
varying vec2 v_sig;
varying vec2 v_dir;
varying float v_size;
void main() {
  vec2 d = (gl_PointCoord - 0.5) * v_size;            // pixels from centre, y down like the image
  vec2 r = vec2(v_dir.x * d.x + v_dir.y * d.y, -v_dir.y * d.x + v_dir.x * d.y);
  vec2 q = r / max(v_sig, vec2(0.35));
  float m = dot(q, q);
  if (m > 9.0) discard;                                // 3 sigma
  float a = exp(-0.5 * m) * v_alpha;
  gl_FragColor = vec4(v_col * a, a);
}`;

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

function sample(img, crop) {
  const c = document.createElement('canvas');
  c.width = c.height = RES;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, crop.x, crop.y, crop.s, crop.s, 0, 0, RES, RES);
  return ctx.getImageData(0, 0, RES, RES).data;
}

function boxBlur(src, r) {
  const n = RES, tmp = new Float32Array(n * n), out = new Float32Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      let s = 0, c = 0;
      for (let k = -r; k <= r; k++) { const xx = x + k; if (xx >= 0 && xx < n) { s += src[y * n + xx]; c++; } }
      tmp[y * n + x] = s / c;
    }
  }
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      let s = 0, c = 0;
      for (let k = -r; k <= r; k++) { const yy = y + k; if (yy >= 0 && yy < n) { s += tmp[yy * n + x]; c++; } }
      out[y * n + x] = s / c;
    }
  }
  return out;
}

function buildSplats(color, depth, behind) {
  const n = RES, N = n * n;
  // Luminance gradients and a smoothed structure tensor.
  const lum = new Float32Array(N);
  for (let i = 0; i < N; i++) lum[i] = (0.299 * color[i * 4] + 0.587 * color[i * 4 + 1] + 0.114 * color[i * 4 + 2]) / 255;
  const jxx = new Float32Array(N), jyy = new Float32Array(N), jxy = new Float32Array(N), mag = new Float32Array(N);
  for (let y = 1; y < n - 1; y++) {
    for (let x = 1; x < n - 1; x++) {
      const i = y * n + x;
      const gx = (lum[i - n + 1] + 2 * lum[i + 1] + lum[i + n + 1] - lum[i - n - 1] - 2 * lum[i - 1] - lum[i + n - 1]) / 8;
      const gy = (lum[i + n - 1] + 2 * lum[i + n] + lum[i + n + 1] - lum[i - n - 1] - 2 * lum[i - n] - lum[i - n + 1]) / 8;
      jxx[i] = gx * gx; jyy[i] = gy * gy; jxy[i] = gx * gy;
      mag[i] = Math.hypot(gx, gy);
    }
  }
  const Jxx = boxBlur(jxx, 2), Jyy = boxBlur(jyy, 2), Jxy = boxBlur(jxy, 2), detail = boxBlur(mag, 1);

  // Importance: detail attracts splats; every region keeps a base density.
  const imp = new Float32Array(N);
  let sum = 0;
  for (let i = 0; i < N; i++) { imp[i] = 0.25 + Math.min(1, detail[i] / 0.06); sum += imp[i]; }
  const k = TARGET / sum;

  const cell = 2 / n; // clip units per grid cell
  const pts = [];
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const i = y * n + x;
      const accept = Math.min(1, imp[i] * k);
      if (Math.random() < accept) {
        const spacing = 1 / Math.sqrt(accept);                  // in cells
        const sig = 0.72 * spacing * cell;
        const a = Jxx[i], b = Jyy[i], c2 = Jxy[i];
        const tr = a + b + 1e-6;
        const coh = Math.min(1, Math.sqrt((a - b) * (a - b) + 4 * c2 * c2) / tr);
        const theta = 0.5 * Math.atan2(2 * c2, a - b) + Math.PI / 2; // along the edge
        const along = sig * (1 + 1.3 * coh), across = sig / (1 + 0.3 * coh);
        const px = ((x + Math.random()) / n) * 2 - 1;
        const py = 1 - ((y + Math.random()) / n) * 2;
        const z = (depth[i * 4] / 255 - 0.5) * DEPTH;
        pts.push([px, py, z, color[i * 4] / 255, color[i * 4 + 1] / 255, color[i * 4 + 2] / 255, along, across, theta]);
      }
      // Fill splats behind the silhouette: only seen when the head moves aside.
      if (depth[i * 4 + 2] > 127 && Math.random() < BEHIND_RATE) {
        const sig = 0.62 / Math.sqrt(BEHIND_RATE) * cell;
        const px = ((x + Math.random()) / n) * 2 - 1;
        const py = 1 - ((y + Math.random()) / n) * 2;
        const z = (depth[i * 4 + 1] / 255 - 0.5) * DEPTH;
        pts.push([px, py, z, behind[i * 4] / 255, behind[i * 4 + 1] / 255, behind[i * 4 + 2] / 255, sig, sig, 0]);
      }
    }
  }
  pts.sort((p, q) => p[2] - q[2]); // back to front; painter's order holds for small rotations

  const count = pts.length;
  const pos = new Float32Array(count * 3), col = new Float32Array(count * 3);
  const from = new Float32Array(count * 3), rnd = new Float32Array(count), shape = new Float32Array(count * 3);
  pts.forEach((p, idx) => {
    pos.set(p.slice(0, 3), idx * 3);
    col.set(p.slice(3, 6), idx * 3);
    shape.set(p.slice(6, 9), idx * 3);
    const ang = Math.random() * Math.PI * 2;
    const rad = 1.4 + Math.random() * 1.2;
    from.set([p[0] + Math.cos(ang) * rad, p[1] + Math.sin(ang) * rad, p[2] - 0.6 - Math.random()], idx * 3);
    rnd[idx] = Math.random();
  });
  return { count, pos, col, from, rnd, shape };
}

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

export async function initSplatPortrait(wrap) {
  const img = wrap?.querySelector('img');
  if (!img) return;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

  const canvas = document.createElement('canvas');
  canvas.className = 'splat-canvas';
  canvas.setAttribute('aria-hidden', 'true');
  const gl = canvas.getContext('webgl', { premultipliedAlpha: true, antialias: false, alpha: true });
  if (!gl) return;

  const asset = (p) => new URL(p, import.meta.url).href;
  const [photo, depthImg, behindImg] = await Promise.all([
    img.complete && img.naturalWidth ? img : loadImage(img.currentSrc || img.src),
    loadImage(asset('../images/portrait-splat.png')),
    loadImage(asset('../images/portrait-behind.jpg')),
  ]);
  // Same centre crop as object-fit: cover on a square box.
  const s = Math.min(photo.naturalWidth, photo.naturalHeight);
  const crop = { x: (photo.naturalWidth - s) / 2, y: (photo.naturalHeight - s) / 2, s };
  const full = (im) => ({ x: 0, y: 0, s: im.naturalWidth });
  const colors = sample(photo, crop);
  const splats = buildSplats(colors, sample(depthImg, full(depthImg)), sample(behindImg, full(behindImg)));

  // Average photo colour fills any pinholes once assembled (matters most on dark backgrounds).
  let ar = 0, ag = 0, ab = 0;
  for (let i = 0; i < colors.length; i += 4) { ar += colors[i]; ag += colors[i + 1]; ab += colors[i + 2]; }
  const m = colors.length / 4;
  const fill = [(ar / m) | 0, (ag / m) | 0, (ab / m) | 0].join(' ');
  let fillShown = -1;
  const setFill = (o) => {
    const q = Math.round(o * 20) / 20; // only touch the style when it visibly changes
    if (q !== fillShown) { fillShown = q; canvas.style.backgroundColor = `rgb(${fill} / ${q})`; }
  };

  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
  gl.useProgram(prog);

  const attr = (name, data, size) => {
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, name);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
  };
  attr('a_pos', splats.pos, 3);
  attr('a_col', splats.col, 3);
  attr('a_from', splats.from, 3);
  attr('a_rand', splats.rnd, 1);
  attr('a_shape', splats.shape, 3);
  const u = (name) => gl.getUniformLocation(prog, name);
  const uT = u('u_t'), uSpread = u('u_spread'), uRot = u('u_rot'), uHalf = u('u_halfpx');

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 0);

  wrap.appendChild(canvas);

  const resize = () => {
    const rect = img.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = canvas.height = Math.round(rect.width * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform1f(uHalf, canvas.width / 2);
    kick();
  };

  // --- animation state ---
  const start = performance.now();
  const state = { yaw: 0, pitch: 0, spread: 0 };
  const target = { yaw: 0, pitch: 0, spread: 0 };
  let raf = 0, visible = true, live = false, assembled = false;

  const frame = (now) => {
    raf = 0;
    const t = Math.min((now - start) / ASSEMBLE_MS, 1);
    state.yaw += (target.yaw - state.yaw) * 0.08;
    state.pitch += (target.pitch - state.pitch) * 0.08;
    state.spread += (target.spread - state.spread) * 0.1;
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform1f(uT, t);
    gl.uniform1f(uSpread, state.spread);
    gl.uniform2f(uRot, state.yaw, state.pitch);
    gl.drawArrays(gl.POINTS, 0, splats.count);
    if (!live) {
      live = true;
      wrap.classList.add('splat-live'); // photo fades out as the splats fly in
    }
    if (t >= 1) assembled = true;
    // Fill pinholes at rest; fade out as the splats pull apart so the gaps read as gaps.
    setFill(assembled ? 1 - state.spread : 0);
    const settled = t >= 1
      && Math.abs(target.yaw - state.yaw) < 1e-4
      && Math.abs(target.pitch - state.pitch) < 1e-4
      && Math.abs(target.spread - state.spread) < 1e-3;
    if (!settled) kick();
  };
  function kick() {
    if (!raf && visible) raf = requestAnimationFrame(frame);
  }

  // Cursor anywhere on the page turns the portrait toward it (fine pointers only).
  if (window.matchMedia('(pointer: fine)').matches) {
    window.addEventListener('pointermove', (e) => {
      const r = canvas.getBoundingClientRect();
      const dx = (e.clientX - (r.left + r.width / 2)) / (window.innerWidth / 2);
      const dy = (e.clientY - (r.top + r.height / 2)) / (window.innerHeight / 2);
      target.yaw = Math.max(-1, Math.min(1, dx)) * MAX_YAW;
      target.pitch = Math.max(-1, Math.min(1, dy)) * MAX_PITCH;
      kick();
    }, { passive: true });
    wrap.addEventListener('pointerenter', () => { target.spread = 1; kick(); });
    wrap.addEventListener('pointerleave', () => { target.spread = 0; kick(); });
  } else {
    // Touch: tap pulls the splats apart in depth, then they settle back.
    let timer;
    wrap.addEventListener('click', () => {
      target.spread = 1;
      target.yaw = MAX_YAW * 0.8;
      kick();
      clearTimeout(timer);
      timer = setTimeout(() => { target.spread = 0; target.yaw = 0; kick(); }, 1400);
    });
  }

  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    kick();
  }).observe(canvas);
  new ResizeObserver(resize).observe(img);
  resize();
}
