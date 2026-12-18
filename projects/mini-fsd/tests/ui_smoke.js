// Headless smoke test of assets/app.js: stub DOM/canvas objects, feed it the real world and a real state, fail on any thrown error.
// This does NOT replace looking at the page in a browser. Run with ./run.sh uitest
const fs = require('fs'), vm = require('vm');
const fx = JSON.parse(fs.readFileSync('/ui/fixture.json'));
const calls = { fill: 0, stroke: 0, text: 0 };
const ctxProxy = () => new Proxy({}, { get: (t, k) => {
  if (k === 'measureText') return () => ({ width: 10 });
  if (k === 'fillRect' || k === 'fill') return () => { calls.fill++; };
  if (k === 'stroke' || k === 'strokeRect') return () => { calls.stroke++; };
  if (k === 'fillText') return () => { calls.text++; };
  return k in t ? t[k] : () => {};
}, set: (t, k, v) => { t[k] = v; return true; } });
function el(id) {
  const e = { id, style: {}, children: [], classList: { add() {}, remove() {}, toggle() {} }, _html: '', textContent: '',
    addEventListener(n, f) { this['on_' + n] = f; }, querySelector: () => el('child'), getContext: () => ctxProxy(), getBoundingClientRect() { return { left: 0, top: 0, width: this.width, height: this.height }; },
    width: 1120, height: 720, offsetWidth: 1 };
  Object.defineProperty(e, 'innerHTML', { get() { return this._html; }, set(v) { this._html = v; this.children = v ? [el('li')] : []; } });
  return e;
}
const els = {}, handlers = {};
let rafCalls = 0;
const sandbox = {
  document: { getElementById: (id) => (els[id] = els[id] || el(id)), createElement: () => el('created') },
  window: { addEventListener() {}, location: { host: 'x' } },
  console, Math, Set, setInterval: () => 0, setTimeout: () => 0, clearTimeout() {}, atob: (s) => Buffer.from(s, 'base64').toString('binary'),
  requestAnimationFrame: (f) => { if (rafCalls++ < 1) sandbox._frame = f; },
  io: () => ({ on() {} }),
  WebUI: class { constructor() {} on_connect(f) { handlers.connect = f; } on_disconnect(f) { handlers.disc = f; }
    on_message(n, f) { handlers[n] = f; } send_message(n, d) { (handlers._sent = handlers._sent || []).push([n, d]); } },
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync('/a/app.js', 'utf8'), sandbox);
const frame = () => { rafCalls = 0; sandbox._frame && sandbox._frame(); };
handlers.connect();
handlers.world(fx.world);
handlers.state(fx.state); frame(); frame(); frame();
for (const mode of ['MANUAL', 'ARRIVED', 'BLOCKED', 'STOPPED']) { handlers.state({ ...fx.state, mode, path: [], has_goal: false, scan: null, behavior: {}, rules: {} }); frame(); }
handlers.state({ ...fx.state, behavior: { ...fx.state.behavior, driver: 'learned', text: 'learned policy: target 3.0 m/s' } }); frame();
handlers.state({ connected: false, pose: null, mode: 'MANUAL', reason: '', has_goal: false, path: [], signals: {}, peds: [], behavior: {}, rules: {} }); frame();
els['drv-rules'].onclick(); els['drv-learned'].onclick(); els['btn-fsd'].onclick();
const sent = (handlers._sent || []).filter((m) => m[0] === 'driver' || m[0] === 'mode').map((m) => m[0] + ':' + JSON.stringify(m[1]));
if (!sent.includes('driver:{"name":"learned"}') || !sent.includes('mode:{"request":"FSD"}')) throw new Error('buttons sent the wrong messages: ' + sent);
// closing a road: in close mode a click on a street must ask to close exactly that street
handlers.state({ ...fx.state, closures: { closed: [], note: '', seq: 2 } });
els['btn-close'].onclick();
const [ax, ay, bx, by] = fx.world.links[3];
els.view.on_click({ clientX: (ax + bx) / 2 * 10, clientY: (fx.world.H - (ay + by) / 2) * 10, shiftKey: false });
const last = handlers._sent[handlers._sent.length - 1];
if (last[0] !== 'closure' || last[1].id !== fx.world.link_ids[3] || last[1].closed !== true) throw new Error('wrong closure message: ' + JSON.stringify(last));
handlers.state({ ...fx.state, closures: { closed: [fx.world.link_ids[3]], note: 'road closed', seq: 3 } }); frame();
els.view.on_click({ clientX: (ax + bx) / 2 * 10, clientY: (fx.world.H - (ay + by) / 2) * 10, shiftKey: false });
if (handlers._sent[handlers._sent.length - 1][1].closed !== false) throw new Error('second click should reopen');
console.log('closure clicks OK');
console.log('draw calls: fill', calls.fill, 'stroke', calls.stroke, 'text', calls.text, '| buttons sent:', sent.join(' '));
console.log('UI smoke test OK');
