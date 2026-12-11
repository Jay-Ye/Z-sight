import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import * as P from './parts.js';

const root = document.getElementById('viewer');
const FACE = new THREE.Vector3(57.79, 0, 531.29), UP = new THREE.Vector3(Math.sin(P.TILT), 0, Math.cos(P.TILT));
const BOLTS = [[-15, 70], [-1, 70], [-15, -70], [-1, -70]];
const STEP = 2.2, HOLD = 3, TOTAL = 5 * STEP, LIFT = 55;

function start() {
  const stage = root.querySelector('.v-stage');
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  stage.prepend(renderer.domElement);
  const scene = new THREE.Scene(); P.lights(scene);
  const cam = new THREE.PerspectiveCamera(26, 1, 10, 5000); cam.up.set(0, 0, 1);
  const target = new THREE.Vector3(4, 0, 531);
  const ctl = new OrbitControls(cam, renderer.domElement);
  ctl.enableZoom = ctl.enablePan = false; ctl.enableDamping = true; ctl.target.copy(target);
  ctl.minPolarAngle = 0.25; ctl.maxPolarAngle = 2.5;
  renderer.domElement.style.touchAction = 'pan-y';

  // Each entry: object, step it belongs to, where it starts relative to its final position.
  const moving = [];
  const add = (obj, at, step, from, a = 0, b = 1) => {
    obj.position.copy(at); scene.add(obj);
    const mats = new Set(); obj.traverse(o => o.material && mats.add(o.material));
    moving.push({ obj, at: at.clone(), step, from, a, b, mats: [...mats] });
  };
  const v = (x, y, z) => new THREE.Vector3(x, y, z);
  scene.add(P.head());
  add(P.bridge(), v(0, 0, 0), -1, v(0, 0, 0));
  moving[0].ghost = true;   // see-through while the cold-shoe plate goes into the recess underneath
  add(P.coldshoe(), FACE, 0, UP.clone().multiplyScalar(-38), 0, 0.4);
  add(P.lockwheel(), FACE, 0, UP.clone().multiplyScalar(32), 0.3, 0.7);
  add(P.ballhead(), FACE.clone().addScaledVector(UP, P.WHEEL), 0, UP.clone().multiplyScalar(28), 0.6, 1);
  moving.forEach(m => { m.lifted = true; });   // assembled off the robot, lowered together in step 2
  add(P.cradle(), v(0, 0, 0), 2, v(-120, 0, 0));
  for (const [x, y] of BOLTS) {
    add(P.nut(), v(x, y, 453), 3, v(0, 0, -45), 0, 0.5);
    add(P.washer(), v(x, y, 490), 3, v(0, 0, 55), 0.3, 0.8);
    add(P.screw(), v(x, y, 490.8), 3, v(0, 0, 70), 0.4, 1);
  }
  add(P.camera(), FACE.clone().addScaledVector(UP, P.BALL + P.WHEEL).add(v(0, 0, P.PLATE)), 4, v(0, 0, 60));

  const ease = x => x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  const clamp = x => Math.min(1, Math.max(0, x));
  const btns = [...root.querySelectorAll('.v-steps button')], play = root.querySelector('.v-play');
  let t = 0, playing = true, stopAt = null, hold = 0, seen = false, dirty = true;

  function pose() {
    const lift = LIFT * (1 - ease(clamp(t / STEP - 1)));
    for (const m of moving) {
      const p = clamp(t / STEP - m.step), q = clamp((p - m.a) / (m.b - m.a));
      const k = 1 - ease(clamp((q - 0.12) / 0.78));
      m.obj.visible = q > 0;
      m.obj.position.copy(m.at).addScaledVector(m.from, k);
      if (m.lifted) m.obj.position.z += lift;
      const op = m.ghost ? 1 - 0.65 * Math.sin(Math.PI * clamp(t / (0.5 * STEP))) : 1;
      for (const x of m.mats) { const tr = op < 0.995; if (x.transparent !== tr) { x.transparent = tr; x.depthWrite = !tr; x.needsUpdate = true; } x.opacity = tr ? op : 1; }
    }
    const cur = Math.min(4, Math.floor(t / STEP - 1e-6));
    btns.forEach((b, i) => {
      b.classList.toggle('on', i === Math.max(0, cur));
      b.firstElementChild.firstElementChild.style.width = clamp(t / STEP - i) * 100 + '%';
    });
    dirty = true;
  }
  const label = () => { root.classList.toggle('paused', !playing); play.setAttribute('aria-label', playing ? 'Pause' : 'Play'); };
  btns.forEach((b, i) => b.addEventListener('click', () => { t = i * STEP; stopAt = (i + 1) * STEP; playing = true; hold = 0; label(); pose(); }));
  play.addEventListener('click', () => { playing = !playing; stopAt = null; if (playing && t >= TOTAL) t = 0; hold = 0; label(); pose(); });
  ctl.addEventListener('change', () => { dirty = true; });

  let dir = new THREE.Vector3(0.62, -1, 0.42).normalize();
  function size() {
    const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return;
    renderer.setSize(w, h); cam.aspect = w / h;
    const half = Math.tan(cam.fov * Math.PI / 360), dist = Math.max(142 / half, 128 / (half * cam.aspect));
    if (cam.position.lengthSq()) dir = cam.position.clone().sub(target).normalize();
    cam.position.copy(target).addScaledVector(dir, dist);
    cam.updateProjectionMatrix(); ctl.update(); dirty = true;
  }
  new ResizeObserver(size).observe(stage); size();
  new IntersectionObserver(e => { seen = e[0].isIntersecting; }, { threshold: 0.2 }).observe(stage);
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { playing = false; t = TOTAL; }
  label(); pose(); root.classList.add('ready');

  let last = performance.now();
  renderer.setAnimationLoop(now => {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    if (!seen) return;
    if (playing) {
      if (t < TOTAL) {
        t = Math.min(TOTAL, t + dt);
        if (stopAt !== null && t >= stopAt) { t = stopAt; playing = false; stopAt = null; label(); }
        pose();
      } else if ((hold += dt) > HOLD) { hold = 0; t = 0; pose(); }
    }
    ctl.update();
    if (dirty) { renderer.render(scene, cam); dirty = false; }
  });
  root.seek = s => { playing = false; t = s * STEP; label(); pose(); };
}
try { start(); } catch (e) { console.warn('3D viewer unavailable', e); root.classList.add('failed'); root.querySelector('canvas')?.remove(); }
