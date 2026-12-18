// SPDX-License-Identifier: MPL-2.0
const canvas = document.getElementById('view');
const ctx = canvas.getContext('2d');
const $ = (id) => document.getElementById(id);
const S = 10;                      // pixels per metre

const ui = new WebUI();
let world = null, staticLayer = null, st = null, goal = null;
let closeMode = false, closureSeq = null;
const prevCounts = {}, seenEvents = new Set();
const COLOURS = { GREEN: '#3fb950', YELLOW: '#f2c94c', RED: '#f85149' };
const MODE_COLOUR = { MANUAL: '#e6e9ef', FSD: '#3fb950', ARRIVED: '#2f81f7', BLOCKED: '#d29922', STOPPED: '#f85149' };
const RULES = [['red_light', 'Red lights'], ['stop_sign', 'Stop signs'], ['yield', 'Pedestrians'],
               ['speeding', 'Speeding'], ['off_road', 'Off road'], ['collision', 'Collisions']];

// ---- websocket ------------------------------------------------------------
ui.on_connect(() => { setConn(true); ui.send_message('get_initial_state'); });
ui.on_disconnect(() => setConn(false));
ui.on_message('world', onWorld);
ui.on_message('state', (s) => { st = s; updatePanel(); });
function setConn(on) { const c = $('conn'); c.textContent = on ? 'connected' : 'board disconnected'; c.className = 'conn ' + (on ? 'on' : 'off'); }

// ---- drawing helpers (world coordinates: metres, y up) --------------------------
function toWorldTransform(g) { g.setTransform(S, 0, 0, -S, 0, canvas.height); }
function label(g, str, x, y, size, color) {
  g.save(); g.translate(x, y); g.scale(1, -1); g.fillStyle = color; g.font = `bold ${size}px system-ui, sans-serif`;
  g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(str, 0, 0); g.restore();
}
function octagon(g, x, y, r) {
  g.beginPath();
  for (let i = 0; i < 8; i++) { const a = Math.PI / 8 + i * Math.PI / 4; i ? g.lineTo(x + r * Math.cos(a), y + r * Math.sin(a)) : g.moveTo(x + r * Math.cos(a), y + r * Math.sin(a)); }
  g.closePath();
}

function onWorld(w) {
  world = w;
  canvas.width = w.W * S; canvas.height = w.H * S;
  staticLayer = document.createElement('canvas'); staticLayer.width = canvas.width; staticLayer.height = canvas.height;
  const g = staticLayer.getContext('2d'); toWorldTransform(g);
  const { half, sidewalk: sw, links, nodes } = w;                                // street links + intersection boxes (so removed streets stay solid)
  const rects = links.concat(nodes);
  g.fillStyle = '#273039'; g.fillRect(0, 0, w.W, w.H);                         // ground
  g.fillStyle = '#4b5666';                                                      // sidewalks
  rects.forEach(([ax, ay, bx, by]) => g.fillRect(ax - sw, ay - sw, bx - ax + 2 * sw, by - ay + 2 * sw));
  w.buildings.forEach(([bx0, by0, bx1, by1, h]) => {                            // buildings
    const l = 36 + (h - 6) / 16 * 16;
    g.fillStyle = 'rgba(0,0,0,.35)'; g.fillRect(bx0 + 0.7, by0 - 0.7, bx1 - bx0, by1 - by0);
    g.fillStyle = `hsl(215, 14%, ${l}%)`; g.fillRect(bx0, by0, bx1 - bx0, by1 - by0);
    g.fillStyle = `hsl(215, 14%, ${l + 6}%)`; g.fillRect(bx0 + 0.8, by0 + 0.8, bx1 - bx0 - 1.6, by1 - by0 - 1.6);
  });
  g.fillStyle = '#4b5666';                                                      // pavements again, over any building shadow
  rects.forEach(([ax, ay, bx, by]) => g.fillRect(ax - sw, ay - sw, bx - ax + 2 * sw, by - ay + 2 * sw));
  g.fillStyle = '#1c2027';                                                      // asphalt
  rects.forEach(([ax, ay, bx, by]) => g.fillRect(ax, ay, bx - ax, by - ay));
  g.strokeStyle = '#d9b84a'; g.lineWidth = 0.18; g.setLineDash([2, 2]);        // centre lines, link by link
  links.forEach(([ax, ay, bx, by]) => { g.beginPath(); if (bx - ax > by - ay) { g.moveTo(ax, (ay + by) / 2); g.lineTo(bx, (ay + by) / 2); } else { g.moveTo((ax + bx) / 2, ay); g.lineTo((ax + bx) / 2, by); } g.stroke(); });
  g.setLineDash([]);
  w.crosswalks.forEach((c) => {                                                 // zebra crossings
    g.save(); g.translate(c.cx, c.cy); g.rotate(Math.atan2(c.wy, c.wx)); g.fillStyle = '#d8dde6';
    for (let u = -c.half_u + 0.5; u < c.half_u; u += 1.0) g.fillRect(-c.half_w, u - 0.25, 2 * c.half_w, 0.5);
    g.restore();
  });
  w.stop_lines.forEach((s) => {                                                 // stop lines + stop signs
    g.save(); g.translate(s.x, s.y); g.rotate(s.yaw); g.fillStyle = '#e6e9ef'; g.fillRect(-0.2, -1.65, 0.4, 3.3); g.restore();
    if (s.kind === 'stop') {
      octagon(g, s.sx, s.sy, 0.85); g.fillStyle = '#d93636'; g.fill(); g.strokeStyle = '#fff'; g.lineWidth = 0.1; g.stroke();
      label(g, 'STOP', s.sx, s.sy, 0.38, '#fff');
    }
  });
  w.zones.forEach((z) => {                                                      // speed limit signs
    g.fillStyle = '#fff'; g.fillRect(z.x - 0.7, z.y - 0.9, 1.4, 1.8); g.strokeStyle = '#111'; g.lineWidth = 0.1; g.strokeRect(z.x - 0.7, z.y - 0.9, 1.4, 1.8);
    label(g, String(Math.round(z.limit * 3.6)), z.x, z.y, 0.8, '#111');
  });
}

function draw() {
  requestAnimationFrame(draw);
  if (!world) { ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#8b93a1'; ctx.fillText('waiting for the city…', 20, 30); return; }
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(staticLayer, 0, 0); toWorldTransform(ctx);
  if (!st) return;
  ((st.closures || {}).closed || []).forEach((id) => {                          // closed streets + barriers
    const i = world.link_ids.indexOf(id);
    if (i < 0) return;
    const [ax, ay, bx, by] = world.links[i];
    ctx.fillStyle = 'rgba(248,81,73,.22)'; ctx.fillRect(ax, ay, bx - ax, by - ay);
    world.barriers[id].forEach(([x0, y0, x1, y1]) => {
      const tall = y1 - y0 > x1 - x0, len = tall ? y1 - y0 : x1 - x0;
      for (let u = 0, n = 0; u < len - 0.01; u += 0.875, n++) {
        ctx.fillStyle = n % 2 ? '#fff' : '#f0883e';
        if (tall) ctx.fillRect(x0 - 0.2, y0 + u, x1 - x0 + 0.4, 0.875); else ctx.fillRect(x0 + u, y0 - 0.2, 0.875, y1 - y0 + 0.4);
      }
    });
  });
  // signal lamps
  world.stop_lines.forEach((s) => {
    if (s.kind !== 'signal') return;
    const c = COLOURS[(st.signals || {})[s.id]] || '#555';
    ctx.fillStyle = '#0b0d11'; ctx.fillRect(s.hx - 0.6, s.hy - 0.6, 1.2, 1.2);
    ctx.save(); ctx.shadowColor = c; ctx.shadowBlur = 14; ctx.fillStyle = c; ctx.beginPath(); ctx.arc(s.hx, s.hy, 0.42, 0, 7); ctx.fill(); ctx.restore();
  });
  const p = st.pose;
  if (st.path && st.path.length > 1) {                                           // planned route
    ctx.strokeStyle = '#58a6ff'; ctx.lineWidth = 0.38; ctx.setLineDash([1.2, 0.9]); ctx.beginPath();
    st.path.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.setLineDash([]);
  }
  if (goal && st.has_goal) {                                                     // destination
    ctx.strokeStyle = '#f0883e'; ctx.lineWidth = 0.3; ctx.beginPath(); ctx.arc(goal.x, goal.y, 1.3, 0, 7);
    ctx.moveTo(goal.x - 2, goal.y); ctx.lineTo(goal.x + 2, goal.y); ctx.moveTo(goal.x, goal.y - 2); ctx.lineTo(goal.x, goal.y + 2); ctx.stroke();
  }
  (st.peds || []).forEach((q) => {                                               // pedestrians
    ctx.fillStyle = 'rgba(0,0,0,.4)'; ctx.beginPath(); ctx.arc(q.x + 0.12, q.y - 0.12, 0.5, 0, 7); ctx.fill();
    ctx.fillStyle = q.state === 'cross' ? '#ffd166' : '#b8935a'; ctx.beginPath(); ctx.arc(q.x, q.y, 0.5, 0, 7); ctx.fill();
  });
  if (!p) return;
  if (st.scan) {                                                                 // lidar
    ctx.strokeStyle = 'rgba(63,185,80,0.28)'; ctx.lineWidth = 0.07;
    const ox = p.x + 2.0 * Math.cos(p.yaw), oy = p.y + 2.0 * Math.sin(p.yaw);
    st.scan.ranges.forEach((r, i) => {
      if (r >= st.scan.max - 0.05) return;
      const a = p.yaw + st.scan.min + i * st.scan.inc;
      ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox + r * Math.cos(a), oy + r * Math.sin(a)); ctx.stroke();
    });
  }
  ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.yaw);                        // the car
  ctx.fillStyle = 'rgba(0,0,0,.4)'; ctx.fillRect(-2.0, -1.1, 4.2, 1.8);
  ctx.fillStyle = MODE_COLOUR[st.mode] || '#e6e9ef'; ctx.fillRect(-2.1, -0.9, 4.2, 1.8);
  ctx.fillStyle = '#10151c'; ctx.fillRect(0.1, -0.7, 1.2, 1.4); ctx.fillRect(-1.5, -0.7, 0.9, 1.4);
  ctx.fillStyle = '#ffe9a0'; ctx.fillRect(1.9, -0.8, 0.25, 0.4); ctx.fillRect(1.9, 0.4, 0.25, 0.4);
  ctx.restore();
}
requestAnimationFrame(draw);

// ---- panel ---------------------------------------------------------------------
function updatePanel() {
  const badge = $('mode-badge'); badge.textContent = st.mode; badge.className = 'badge ' + st.mode.toLowerCase();
  $('btn-fsd').disabled = !st.has_goal;
  const b = st.behavior || {}, info = b.info || {}, rules = st.rules || {};
  $('drv-rules').classList.toggle('on', (b.driver || 'rules') === 'rules');
  $('drv-learned').classList.toggle('on', b.driver === 'learned');
  const text = st.mode === 'FSD' && b.text ? b.text : ({ MANUAL: 'Manual driving', ARRIVED: 'Arrived', BLOCKED: 'Blocked', STOPPED: 'Stopped' }[st.mode] || '');
  $('behavior').textContent = text.charAt(0).toUpperCase() + text.slice(1);
  if (st.pose) {
    $('v-kmh').textContent = Math.abs(st.pose.v * 3.6).toFixed(0);
    $('v-pos').textContent = st.pose.x.toFixed(0) + ', ' + st.pose.y.toFixed(0) + ' m';
    $('v-yaw').textContent = (((st.pose.yaw * 180 / Math.PI) % 360 + 360) % 360).toFixed(0) + '°';
  }
  const lim = rules.limit != null ? rules.limit : info.limit;
  $('v-limit').textContent = lim != null ? Math.round(lim * 3.6) : '-';
  $('v-next').textContent = st.mode === 'FSD' && (info.next || []).length
    ? 'next: ' + info.next.map((n) => `${n.type} in ${Math.max(0, n.dist).toFixed(0)} m`).join(', ') : 'next: -';
  if (st.scan) {
    const front = st.scan.ranges.slice(75, 105);
    $('v-front').textContent = Math.min(...front) >= st.scan.max - 0.05 ? 'clear' : Math.min(...front).toFixed(1) + ' m';
  }
  const cl = st.closures || { closed: [], note: '', seq: 0 };
  $('v-closed').textContent = cl.closed.length ? cl.closed.length + ' closed' : '';
  if (closureSeq !== null && cl.seq !== closureSeq && cl.note) toast(cl.note.charAt(0).toUpperCase() + cl.note.slice(1));
  closureSeq = cl.seq;
  $('v-goal').textContent = st.has_goal && goal ? goal.x.toFixed(0) + ', ' + goal.y.toFixed(0) : 'none';
  $('hint').textContent = {
    MANUAL: st.reason || (st.has_goal ? 'Destination set. Press F to engage FSD.' : 'Click a road to set a destination, then press F.'),
    FSD: 'FSD is driving. Any drive key takes over.',
    ARRIVED: 'Arrived. Click a new destination or drive.',
    BLOCKED: 'Blocked: ' + (b.text || st.reason || 'unknown') + '. Drive, or pick another destination.',
    STOPPED: 'Stopped. Drive or pick a destination.',
  }[st.mode] || '';
  $('conn').textContent = st.connected ? 'connected' : 'ROS not connected'; $('conn').className = 'conn ' + (st.connected ? 'on' : 'off');
  const counts = rules.counts || {}; let total = 0;
  const list = $('rules'); if (!list.children.length) list.innerHTML = RULES.map(([k, n]) => `<li id="r-${k}"><span>${n}</span><b>0</b></li>`).join('');
  RULES.forEach(([k]) => {
    const n = counts[k] || 0, li = $('r-' + k); total += n;
    li.querySelector('b').textContent = n; li.classList.toggle('bad', n > 0);
    if (prevCounts[k] !== undefined && n > prevCounts[k]) { li.classList.remove('flash'); void li.offsetWidth; li.classList.add('flash'); }
    prevCounts[k] = n;
  });
  $('v-total').textContent = total ? total + ' violation' + (total > 1 ? 's' : '') : 'clean';
  const evs = rules.events || [];
  $('events').innerHTML = evs.slice(-3).reverse().map((e) => `<div>${e.t.toFixed(0)} s: ${e.text}</div>`).join('');
  evs.forEach((e) => { const key = e.t + e.text; if (!seenEvents.has(key)) { seenEvents.add(key); if (seenEvents.size > 1) toast(e.text); } });
}
let toastTimer = null;
function toast(msg) { const t = $('toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), 2200); }

// ---- input -----------------------------------------------------------------------
canvas.addEventListener('click', (e) => {
  if (!world) return;
  const r = canvas.getBoundingClientRect();
  const x = (e.clientX - r.left) * canvas.width / r.width / S, y = world.H - (e.clientY - r.top) * canvas.height / r.height / S;
  if (closeMode || e.shiftKey) { toggleClosure(x, y); return; }
  goal = { x, y }; ui.send_message('goal', { x, y });
});
function toggleClosure(x, y) {
  const i = world.links.findIndex(([ax, ay, bx, by]) => x >= ax - 0.5 && x <= bx + 0.5 && y >= ay - 0.5 && y <= by + 0.5);
  if (i < 0) { toast('Click on a street between two intersections'); return; }
  const id = world.link_ids[i];
  ui.send_message('closure', { id, closed: !((st && st.closures && st.closures.closed) || []).includes(id) });
}
function setCloseMode(on) { closeMode = on; $('btn-close').classList.toggle('on', on); canvas.classList.toggle('closing', on); }
$('btn-close').onclick = () => setCloseMode(!closeMode);
$('btn-reopen').onclick = () => ui.send_message('closure', { reopen_all: true });
$('drv-rules').onclick = () => ui.send_message('driver', { name: 'rules' });
$('drv-learned').onclick = () => ui.send_message('driver', { name: 'learned' });
$('btn-fsd').onclick = () => ui.send_message('mode', { request: 'FSD' });
$('btn-manual').onclick = () => ui.send_message('mode', { request: 'MANUAL' });
$('btn-stop').onclick = () => ui.send_message('mode', { request: 'STOP' });

const keys = new Set();
const DRIVE = { w: [1, 0], arrowup: [1, 0], s: [-1, 0], arrowdown: [-1, 0], a: [0, 1], arrowleft: [0, 1], d: [0, -1], arrowright: [0, -1] };
function sendDrive() {
  let lin = 0, ang = 0;
  keys.forEach((k) => { lin += DRIVE[k][0]; ang += DRIVE[k][1]; });
  ui.send_message('drive', { lin: Math.sign(lin), ang: Math.sign(ang) });
}
window.addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  if (k in DRIVE) { e.preventDefault(); keys.add(k); sendDrive(); }
  else if (!e.repeat && k === 'f') ui.send_message('mode', { request: 'FSD' });
  else if (!e.repeat && k === 'c') setCloseMode(!closeMode);
  else if (!e.repeat && k === 'm') ui.send_message('mode', { request: 'MANUAL' });
  else if (!e.repeat && k === ' ') { e.preventDefault(); keys.clear(); ui.send_message('mode', { request: 'STOP' }); }
});
window.addEventListener('keyup', (e) => { keys.delete(e.key.toLowerCase()); sendDrive(); });
window.addEventListener('blur', () => { keys.clear(); sendDrive(); });
setInterval(() => { if (keys.size) sendDrive(); }, 100);   // keep the deadman fed while a key is held
