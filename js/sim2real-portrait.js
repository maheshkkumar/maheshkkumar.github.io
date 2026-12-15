// Portrait "sim to real": a mesh lifted from a monocular depth map is shown as a
// wireframe, then as an untextured clay sculpt that turns on a short turntable move,
// then the real photo wipes across it. Afterwards the render sweeps back across now and
// then, at random intervals and from a random side. Nothing tracks the pointer, so the
// canvas only draws during the intro and those short sweeps.
//
// Assets (all cropped like the photo's object-fit: cover square):
//   images/portrait-depth.png     R: depth with hard person/background edges,
//                                 G: cavity / ambient occlusion (baked offline),
//                                 B: soft person mask (edge-aware, full detail)
//   images/portrait-normals.webp  surface normals (Marigold), RGB = n * 0.5 + 0.5,
//                                 x right, y up, z toward the viewer
// The mesh is one continuous surface, so the rest pose reproduces the photo exactly.
// The plain <img> stays in the DOM as the fallback and for screen readers.

const GRID = 192;            // mesh vertices per side
const WIRE_CELLS = 24;       // wireframe density on the person (quads per side, split by a diagonal)
const DEPTH = 0.55;          // z range in clip units (photo spans -1..1)
const CAM = 3.2;             // camera distance for the perspective divide
const EDGE_CUT = 0.08;       // depth jump (0..1) that splits person from background
const WIPE_OFF = 1.25;       // wipe position that puts the whole portrait on one side
const KEY_LIGHT = [-0.5, 0.6, 0.62];

// Load sequence (ms), played once per browser session: wireframe scans over the photo,
// clay fades in, a short turntable move shows the relief, then the photo wipes across.
const T_WIRE = [0, 700];
const T_CLAY = [500, 1100];
const T_ORBIT = [800, 2000];
const T_WIPE = [2000, 2800];
const ORBIT_YAW = 0.3;
const SEEN_KEY = 'portrait-intro-seen';

// Random sweeps after the intro: render wipes in, holds while turning slightly, wipes out.
const SWEEP_GAP = [6000, 13000];   // ms between sweeps
const SWEEP_MS = 900;              // each wipe
const SWEEP_HOLD = [900, 2200];    // ms the render stays fully visible
const SWEEP_YAW = 0.16;            // max turn during a sweep

const VERT = `#version 300 es
in vec2 a_uv;
in float a_z;
in vec2 a_attr;             // silhouette edge, cavity (ambient occlusion)
uniform vec2 u_rot;
out vec2 v_uv;
out vec2 v_attr;
out float v_x;
out float v_y;
void main() {
  vec3 p = vec3(a_uv.x * 2.0 - 1.0, 1.0 - a_uv.y * 2.0, a_z);
  p.xy *= (${CAM.toFixed(1)} - p.z) / ${CAM.toFixed(1)}; // rest pose reproduces the photo exactly
  float cy = cos(u_rot.x), sy = sin(u_rot.x);
  p = vec3(cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z);
  float cx = cos(u_rot.y), sx = sin(u_rot.y);
  p = vec3(p.x, cx * p.y - sx * p.z, sx * p.y + cx * p.z);
  float w = (${CAM.toFixed(1)} - p.z) / ${CAM.toFixed(1)};
  float zoom = 1.0 + 0.45 * (abs(u_rot.x) + abs(u_rot.y)); // keep the circle's edge covered
  gl_Position = vec4(p.xy * zoom, -p.z * 0.25 * w, w);
  v_uv = a_uv;
  v_attr = a_attr;
  v_x = p.x * zoom / w;
  v_y = p.y * zoom / w;
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec2 v_attr;
in float v_x;
in float v_y;
uniform sampler2D u_photo;
uniform sampler2D u_normals;
uniform sampler2D u_depth;
uniform vec4 u_photoCrop;   // uv offset/scale into the photo texture
uniform vec2 u_rot;         // yaw, pitch (normals turn with the mesh)
uniform vec3 u_light;       // light direction in view space
uniform float u_wire;       // wireframe opacity
uniform float u_scan;       // wireframe scan-in line (screen y, top to bottom)
uniform float u_clay;       // clay opacity
uniform float u_wipe;       // boundary along u_side: photo before it, render after it
uniform float u_side;       // +1: photo on the left; -1: photo on the right
uniform vec3 u_ink;
uniform vec3 u_clayCol;     // lit plaster colour of the figure
uniform vec3 u_backCol;     // backdrop colour
uniform vec3 u_shadeCol;    // cool shadow tint
out vec4 o;

float grid(vec2 uv, float cells) {
  vec2 g = uv * cells;
  vec2 fw = fwidth(g);
  vec2 a = abs(fract(g - 0.5) - 0.5) / fw;
  float dg = g.x - g.y;
  float b = abs(fract(dg - 0.5) - 0.5) / fwidth(dg);
  return 1.0 - clamp(min(min(a.x, a.y), b) - 0.25, 0.0, 1.0);
}

void main() {
  vec3 real = texture(u_photo, u_photoCrop.xy + v_uv * u_photoCrop.zw).rgb;
  float person = smoothstep(0.35, 0.65, texture(u_depth, v_uv).b);
  float edge = v_attr.x;
  float cavity = v_attr.y;

  // Surface normal from the normal map, turned with the mesh.
  vec3 n = normalize(texture(u_normals, v_uv).rgb * 2.0 - 1.0);
  float cy = cos(u_rot.x), sy = sin(u_rot.x);
  n = vec3(cy * n.x + sy * n.z, n.y, -sy * n.x + cy * n.z);
  float cx = cos(u_rot.y), sx = sin(u_rot.y);
  n = vec3(n.x, cx * n.y - sx * n.z, sx * n.y + cx * n.z);

  // Clay: key light, cool shadow side, soft sheen, rim, cavity darkening.
  vec3 l = normalize(u_light);
  float ndl = dot(n, l);
  float diff = max(ndl, 0.0);
  float wrap = ndl * 0.5 + 0.5;
  float spec = pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 24.0);
  float rim = pow(1.0 - max(n.z, 0.0), 3.0);
  vec3 lit = mix(u_shadeCol, u_clayCol, 0.3 + 0.7 * diff) * (0.8 + 0.2 * wrap);
  lit *= 1.0 - 0.35 * cavity;
  lit += vec3(spec * 0.22 + rim * 0.1);
  // The backdrop stays flat and quiet so the figure reads first. Where the mesh bridges the
  // silhouette's depth jump it reads as backdrop in shadow, so the figure stands free.
  float cut = smoothstep(0.3, 0.9, edge);
  vec3 back = u_backCol * (0.9 + 0.1 * wrap) * (1.0 - 0.18 * cut);
  vec3 clay = mix(back, lit, person);

  float scan = smoothstep(u_scan - 0.05, u_scan, -v_y);
  float lineFig = grid(v_uv, ${WIRE_CELLS.toFixed(1)}) * person * (1.0 - cut * (1.0 - person));
  float lineBack = grid(v_uv, ${(WIRE_CELLS / 2).toFixed(1)}) * (1.0 - person) * (1.0 - cut) * 0.35;
  float line = max(lineFig, lineBack) * u_wire * (1.0 - scan) * mix(1.0, 0.25, u_clay); // wire recedes once lit

  // Render side (premultiplied): ink lines over clay; before the clay arrives, lines alone.
  vec3 simP = u_ink * line + clay * u_clay * (1.0 - line);
  float simA = line + u_clay * (1.0 - line);

  float along = v_x * u_side;   // screen x measured in the sweep's direction
  float realSide = 1.0 - smoothstep(u_wipe - 0.004, u_wipe + 0.004, along);
  float seam = (1.0 - smoothstep(0.0, 0.012, abs(along - u_wipe))) * step(abs(u_wipe), 1.1) * 0.9;
  vec3 col = mix(simP, real, realSide);
  float alpha = mix(simA, 1.0, realSide);
  o = vec4(u_ink * seam + col * (1.0 - seam), seam + alpha * (1.0 - seam));
}`;

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

function readPixels(img, n) {
  const c = document.createElement('canvas');
  c.width = c.height = n;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, n, n);
  return ctx.getImageData(0, 0, n, n).data;
}

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

// One continuous surface over the grid, with per-vertex silhouette and cavity attributes.
function buildMesh(depthPx) {
  const n = GRID;
  const zs = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++) zs[i] = depthPx[i * 4] / 255;

  const uv = new Float32Array(n * n * 2), z = new Float32Array(n * n), attr = new Float32Array(n * n * 2);
  const at = (x, y) => zs[Math.min(n - 1, Math.max(0, y)) * n + Math.min(n - 1, Math.max(0, x))];
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const i = y * n + x;
      uv[i * 2] = x / (n - 1);
      uv[i * 2 + 1] = y / (n - 1);
      z[i] = (zs[i] - 0.5) * DEPTH;
      let jump = 0;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) jump = Math.max(jump, Math.abs(at(x + dx, y + dy) - zs[i]));
      attr[i * 2] = jump > EDGE_CUT ? 1 : 0;
      attr[i * 2 + 1] = depthPx[i * 4 + 1] / 255; // baked cavity: recessed = darker
    }
  }
  const idx = new Uint32Array((n - 1) * (n - 1) * 6);
  let k = 0;
  for (let y = 0; y < n - 1; y++) {
    for (let x = 0; x < n - 1; x++) {
      const a = y * n + x, b = a + 1, c = a + n, d = c + 1;
      idx.set([a, b, c, b, d, c], k); k += 6;
    }
  }
  return { uv, z, attr, idx };
}

function texture(gl, unit, src, mipmaps) {
  const t = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, mipmaps ? gl.BROWSER_DEFAULT_WEBGL : gl.NONE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mipmaps ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
  if (mipmaps) gl.generateMipmap(gl.TEXTURE_2D);
  return t;
}

function hexToRgb(str, fallback) {
  const m = /#([0-9a-f]{6})/i.exec(str || '');
  if (!m) return fallback;
  const v = parseInt(m[1], 16);
  return [(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255];
}

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const clamp01 = (t) => Math.min(1, Math.max(0, t));
const phase = (now, [a, b]) => ease(clamp01((now - a) / (b - a)));

function seenIntro() {
  try { return sessionStorage.getItem(SEEN_KEY) === '1'; } catch { return false; }
}
function markIntroSeen() {
  try { sessionStorage.setItem(SEEN_KEY, '1'); } catch { /* private mode */ }
}

export async function initSim2RealPortrait(wrap) {
  const img = wrap?.querySelector('img');
  if (!img) return;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

  const canvas = document.createElement('canvas');
  canvas.className = 'portrait-canvas';
  canvas.setAttribute('aria-hidden', 'true');
  const gl = canvas.getContext('webgl2', { premultipliedAlpha: true, antialias: true, alpha: true });
  if (!gl) return;

  const asset = (p) => new URL(p, import.meta.url).href;
  const [photo, depthImg, normalImg] = await Promise.all([
    img.complete && img.naturalWidth ? img : loadImage(img.currentSrc || img.src),
    loadImage(asset('../images/portrait-depth.png')),
    loadImage(asset('../images/portrait-normals.webp')),
  ]);
  const meshData = buildMesh(readPixels(depthImg, GRID));

  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
  gl.useProgram(prog);

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const attr = (name, data, size) => {
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, name);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
  };
  attr('a_uv', meshData.uv, 2);
  attr('a_z', meshData.z, 1);
  attr('a_attr', meshData.attr, 2);
  const ib = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, meshData.idx, gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  const indexCount = meshData.idx.length;

  // Textures: photo (colour-managed, mipmapped); normals and depth/mask as raw data.
  texture(gl, 0, photo, true);
  texture(gl, 1, normalImg, false);
  texture(gl, 2, depthImg, false);
  const s = Math.min(photo.naturalWidth, photo.naturalHeight);
  const photoCrop = [
    (photo.naturalWidth - s) / 2 / photo.naturalWidth, (photo.naturalHeight - s) / 2 / photo.naturalHeight,
    s / photo.naturalWidth, s / photo.naturalHeight,
  ];

  const u = (name) => gl.getUniformLocation(prog, name);
  const U = {
    rot: u('u_rot'), light: u('u_light'), crop: u('u_photoCrop'), wire: u('u_wire'), scan: u('u_scan'),
    clay: u('u_clay'), wipe: u('u_wipe'), side: u('u_side'), ink: u('u_ink'), clayCol: u('u_clayCol'),
    backCol: u('u_backCol'), shadeCol: u('u_shadeCol'),
  };
  gl.uniform1i(u('u_photo'), 0);
  gl.uniform1i(u('u_normals'), 1);
  gl.uniform1i(u('u_depth'), 2);
  gl.uniform4fv(U.crop, photoCrop);
  gl.uniform3fv(U.light, KEY_LIGHT);

  // Theme colours: ink follows the page accent; plaster figure on a quiet backdrop.
  const applyTheme = () => {
    const dark = document.documentElement.getAttribute('data-theme') === 'dark';
    const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent');
    const ink = hexToRgb(accent, [0.17, 0.3, 0.49]);
    gl.uniform3fv(U.ink, ink);
    if (dark) {
      gl.uniform3fv(U.clayCol, [0.82, 0.81, 0.78]);
      gl.uniform3fv(U.backCol, [0.2, 0.22, 0.26]);
      gl.uniform3fv(U.shadeCol, [0.17, 0.21, 0.31]);
    } else {
      gl.uniform3fv(U.clayCol, [0.96, 0.94, 0.9]);
      gl.uniform3fv(U.backCol, [0.7, 0.72, 0.75]);
      gl.uniform3fv(U.shadeCol, ink.map((c) => 0.3 + c * 0.55));
    }
    kick();
  };
  new MutationObserver(applyTheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 0);

  wrap.append(canvas);

  const resize = () => {
    const rect = img.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = canvas.height = Math.round(rect.width * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
    kick();
  };

  // --- animation state ---
  const skipIntro = seenIntro();
  const start = performance.now() - (skipIntro ? T_WIPE[1] : 0);
  let raf = 0, visible = true, live = false, intro = !skipIntro;
  let sweep = null, sweepTimer = 0;
  const rand = (a, b) => a + Math.random() * (b - a);

  const scheduleSweep = () => {
    clearTimeout(sweepTimer);
    sweepTimer = setTimeout(() => {
      if (!visible || document.hidden) { scheduleSweep(); return; }
      sweep = {
        t0: performance.now(),
        side: Math.random() < 0.5 ? 1 : -1,
        hold: rand(...SWEEP_HOLD),
        yaw: rand(-SWEEP_YAW, SWEEP_YAW),
      };
      kick();
    }, rand(...SWEEP_GAP));
  };

  const frame = (now) => {
    raf = 0;
    const t = now - start;
    let wipe = WIPE_OFF, side = 1, yaw = 0, pitch = 0;
    if (intro) {
      // turntable: swing left, overshoot right, settle front
      const o = clamp01((t - T_ORBIT[0]) / (T_ORBIT[1] - T_ORBIT[0]));
      yaw = -ORBIT_YAW * Math.sin(o * Math.PI * 1.5) * (1 - o);
      pitch = yaw * 0.15;
      wipe = -WIPE_OFF + 2 * WIPE_OFF * phase(t, T_WIPE);
      if (t >= T_WIPE[1]) { intro = false; markIntroSeen(); scheduleSweep(); }
    } else if (sweep) {
      const st = now - sweep.t0;
      const total = SWEEP_MS * 2 + sweep.hold;
      const amt = st < SWEEP_MS ? ease(st / SWEEP_MS)
        : st < SWEEP_MS + sweep.hold ? 1
        : 1 - ease(clamp01((st - SWEEP_MS - sweep.hold) / SWEEP_MS));
      side = sweep.side;
      wipe = WIPE_OFF - 2 * WIPE_OFF * amt;
      yaw = sweep.yaw * Math.sin(Math.PI * clamp01(st / total));
      pitch = yaw * 0.2;
      if (st >= total) { sweep = null; scheduleSweep(); }
    }

    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform2f(U.rot, yaw, pitch);
    gl.uniform1f(U.wire, phase(t, T_WIRE));
    gl.uniform1f(U.scan, -1.1 + 2.2 * phase(t, T_WIRE));
    gl.uniform1f(U.clay, phase(t, T_CLAY));
    gl.uniform1f(U.wipe, wipe);
    gl.uniform1f(U.side, side);
    gl.bindVertexArray(vao);
    gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);

    if (!live && t >= T_CLAY[0]) {
      live = true;
      wrap.classList.add('portrait-live'); // wireframe scans over the photo, then clay replaces it
    }
    if (intro || sweep) kick(); // otherwise idle: nothing to draw until the next sweep
  };
  function kick() {
    if (!raf && visible) raf = requestAnimationFrame(frame);
  }
  if (skipIntro) scheduleSweep();

  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    kick();
  }).observe(canvas);
  new ResizeObserver(resize).observe(img);
  applyTheme();
  resize();
}
