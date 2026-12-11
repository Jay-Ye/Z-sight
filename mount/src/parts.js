import * as THREE from 'three';
import meshes from './meshes.json';

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const u16 = s => new Uint16Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer);

// Area-weighted normals, split where neighbouring faces differ by more than ~32 degrees.
function unpack({ min, size, pos, idx }) {
  const p = u16(pos), t = u16(idx), nf = t.length / 3, at = i => V(...[0, 1, 2].map(k => min[k] + p[i * 3 + k] / 65535 * size));
  const face = [], unit = [], near = Array.from({ length: p.length / 3 }, () => []);
  for (let f = 0; f < nf; f++) {
    const a = at(t[f * 3]), n = at(t[f * 3 + 1]).sub(a).cross(at(t[f * 3 + 2]).sub(a));
    face.push(n); unit.push(n.clone().normalize());
    for (let k = 0; k < 3; k++) near[t[f * 3 + k]].push(f);
  }
  const P = new Float32Array(nf * 9), N = new Float32Array(nf * 9), s = V(0, 0, 0);
  for (let f = 0; f < nf; f++) for (let k = 0; k < 3; k++) {
    const i = t[f * 3 + k], o = f * 9 + k * 3;
    s.set(0, 0, 0);
    for (const g of near[i]) if (unit[g].dot(unit[f]) > 0.85) s.add(face[g]);
    at(i).toArray(P, o); s.normalize().toArray(N, o);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(P, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
  return g;
}

const mat = (color, roughness = 0.6, metalness = 0) => new THREE.MeshStandardMaterial({ color, roughness, metalness, side: THREE.DoubleSide });
const group = (...c) => { const g = new THREE.Group(); g.add(...c); return g; };
// Solid of revolution about +Z from [radius, z] pairs.
const lathe = (pts, m, seg = 48) => {
  const g = new THREE.LatheGeometry(pts.map(([r, z]) => new THREE.Vector2(r, z)), seg).toNonIndexed();
  g.rotateX(Math.PI / 2); g.computeVertexNormals();
  return new THREE.Mesh(g, m);
};
const tube = (r, z0, z1, m, seg) => lathe([[0, z0], [r, z0], [r, z1], [0, z1]], m, seg);
const prism = (shape, depth, m, bevel = 0) => new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth: depth - 2 * bevel, bevelEnabled: bevel > 0, bevelSize: bevel, bevelThickness: bevel, bevelOffset: -bevel, bevelSegments: 4, curveSegments: 32 }).translate(0, 0, bevel), m);
const hexShape = af => { const s = new THREE.Shape(), r = af / Math.sqrt(3); for (let i = 0; i < 6; i++) s[i ? 'lineTo' : 'moveTo'](r * Math.cos(i * Math.PI / 3), r * Math.sin(i * Math.PI / 3)); s.closePath(); return s; };
const hole = (s, path) => { s.holes.push(path); return s; };
const circle = r => new THREE.Path().absarc(0, 0, r, 0, Math.PI * 2, true);

export const steel = () => mat('#a9b0b7', 0.35, 0.55);
export const head = () => new THREE.Mesh(unpack(meshes.head), mat('#dfe3e7', 0.7));
export const bridge = () => new THREE.Mesh(unpack(meshes.bridge), mat('#ef8b22'));
export const cradle = () => new THREE.Mesh(unpack(meshes.cradle), mat('#2f78c4'));

// M4 hardware, local origin under the screw head / at the underside of washer and nut.
export function screw() {
  const m = steel(), cap = new THREE.Shape().absarc(0, 0, 3.5, 0, Math.PI * 2);
  const pts = [[0, -40]];
  for (let z = -39.65; z < -16; z += 0.7) pts.push([1.62, z], [2, z + 0.35]);
  pts.push([2, -16], [2, 0]);
  return group(prism(hole(cap, new THREE.Path(hexShape(3).getPoints().reverse())), 4, m, 0.25), tube(3.2, 0.2, 1.8, m), lathe(pts, m, 28));
}
export const washer = () => prism(hole(new THREE.Shape().absarc(0, 0, 4.5, 0, Math.PI * 2), circle(2.15)), 0.8, steel());
export const nut = () => group(prism(hole(hexShape(7), circle(2)), 3.6, steel(), 0.2), lathe([[2, 3.6], [3.2, 3.6], [3.1, 5], [2.1, 5], [2, 3.6]], steel()), lathe([[1.85, 3.9], [2.7, 3.9], [2.7, 5.05], [1.85, 5.05], [1.85, 3.9]], mat('#3f72dc')));

// SmallRig ball head, proportioned from product photos (not vendor CAD). Origin: centre of the bridge's flat face.
export const TILT = Math.PI / 6, BALL = 23, PLATE = 23;
const black = () => mat('#2b2f34', 0.42, 0.35);
function knurled(r, h, m, bore = 0) {
  const s = new THREE.Shape(), n = 60;
  for (let i = 0; i < n * 2; i++) { const a = i * Math.PI / n, q = i % 2 ? r - 0.7 : r; s[i ? 'lineTo' : 'moveTo'](q * Math.cos(a), q * Math.sin(a)); }
  s.closePath(); if (bore) hole(s, circle(bore));
  return prism(s, h, m, 0.3);
}
const quarter = (z0, z1, m) => { const p = [[0, z0]]; for (let z = z0; z < z1 - 0.6; z += 1.27) p.push([2.6, z], [3.17, z + 0.63]); p.push([2.6, z1], [0, z1]); return lathe(p, m, 32); };
export function ballhead() {
  const dark = black(), metal = steel();
  const base = group(lathe([[0, 0], [8, 0], [8, 0.5], [11.7, 0.5], [12.2, 1], [12.2, 17], [10, 19], [10, 28], [9.5, 28.6], [7.4, 28.6], [6.8, 27]], dark));
  const wing = new THREE.Shape(); wing.moveTo(-12.7, 0); wing.lineTo(12.7, 0); wing.lineTo(12.7, 7.5); wing.quadraticCurveTo(0, 12.5, -12.7, 7.5); wing.closePath();
  const w = prism(wing, 8, dark, 0.6);
  w.matrixAutoUpdate = false; w.matrix.makeBasis(V(0, 0, 1), V(0, -1, 0), V(1, 0, 0)).setPosition(-4, -17.6, 13.2);
  const pin = tube(2.4, 11, 16, metal, 24), collar = tube(4.8, 15.6, 17.8, dark, 32);
  for (const o of [pin, collar]) { o.rotation.x = Math.PI / 2; o.position.z = 10.3; base.add(o); }
  base.add(w); base.rotation.y = TILT;
  const wheel = knurled(12.7, 6, dark); wheel.position.z = 17;
  const top = group(new THREE.Mesh(new THREE.SphereGeometry(8, 40, 28), dark), tube(3.1, 6, 17.2, metal), wheel, quarter(PLATE, 28.6, metal));
  top.position.set(Math.sin(TILT) * BALL, 0, Math.cos(TILT) * BALL);
  return group(base, top);
}
// Fastening that comes with the ball head, all along the face normal from the centre of the flat face:
// the cold-shoe plate sits in the head-side recess with its 1/4-20 stud through the bore, and the knurled
// wheel is the nut on top of the face. The ball head's threaded hole then screws onto the stud.
export const WHEEL = 4.5;
export function coldshoe() {
  const r = 1.5, h = 9, s = new THREE.Shape();
  s.moveTo(-h + r, -h); s.lineTo(h - r, -h); s.lineTo(h, -h + r); s.lineTo(h, h - r); s.lineTo(h - r, h); s.lineTo(-h + r, h); s.lineTo(-h, h - r); s.lineTo(-h, -h + r); s.closePath();
  const plate = prism(s, 2.6, black(), 0.3); plate.position.z = -8.6;
  const g = group(plate, quarter(-6, 9, steel())); g.rotation.y = TILT;
  return group(g);
}
export function lockwheel() {
  const g = group(knurled(12.5, WHEEL, black(), 3.2)); g.rotation.y = TILT;
  return group(g);
}
// Stereo camera, 170 x 32 x 27 mm envelope. Origin: centre of its underside.
export function camera() {
  const w = 170, d = 32, h = 27, r = 13, s = new THREE.Shape();
  s.moveTo(-w / 2 + r, 0); s.lineTo(w / 2 - r, 0); s.absarc(w / 2 - r, r, r, -Math.PI / 2, 0); s.lineTo(w / 2, h - r);
  s.absarc(w / 2 - r, h - r, r, 0, Math.PI / 2); s.lineTo(-w / 2 + r, h); s.absarc(-w / 2 + r, h - r, r, Math.PI / 2, Math.PI); s.lineTo(-w / 2, r); s.absarc(-w / 2 + r, r, r, Math.PI, Math.PI * 1.5);
  const g = group(prism(s, d, mat('#262c32', 0.45, 0.3), 1.6));
  for (const x of [-60, 60]) {
    const ring = lathe([[7, 0], [10, 0], [10, 1.2], [8.4, 1.4], [7, 0.4]], mat('#59626b', 0.3, 0.6)); ring.position.set(x, h / 2, d);
    const glass = new THREE.Mesh(new THREE.SphereGeometry(11, 32, 16, 0, Math.PI * 2, 0, 0.72), mat('#0c1a2b', 0.12, 0.4)); glass.rotation.x = Math.PI / 2; glass.position.set(x, h / 2, d - 8.1);
    g.add(ring, glass);
  }
  // local x -> robot +Y, y -> +Z, z -> +X
  g.matrixAutoUpdate = false;
  g.matrix.makeBasis(V(0, 1, 0), V(0, 0, 1), V(1, 0, 0)).setPosition(-d / 2, 0, 0);
  return group(g);
}
export function lights(scene) {
  scene.add(new THREE.HemisphereLight('#ffffff', '#b9bec6', 2.1));
  const k = new THREE.DirectionalLight('#ffffff', 2.3); k.position.set(2, -3, 5); scene.add(k);
  const f = new THREE.DirectionalLight('#ffffff', 0.9); f.position.set(-4, 3, 1); scene.add(f);
}
