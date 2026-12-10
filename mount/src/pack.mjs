// Packs the assembly STLs (mm, robot frame: +X forward, +Y left, +Z up) into meshes.json.
// node pack.mjs <folder with assembly/ and reference/> <output.json>
import fs from 'node:fs';
const [root, out] = process.argv.slice(2);
const files = { bridge: 'assembly/01_forehead_bridge.stl', cradle: 'assembly/02_conformal_cradle.stl', head: 'reference/head_link_mm.stl' };
const res = {};
for (const [name, file] of Object.entries(files)) {
  const b = fs.readFileSync(`${root}/${file}`), n = b.readUInt32LE(80);
  const min = [1e9, 1e9, 1e9], max = [-1e9, -1e9, -1e9], raw = [];
  for (let i = 0; i < n; i++) for (let v = 0; v < 3; v++) for (let k = 0; k < 3; k++) {
    const x = b.readFloatLE(84 + i * 50 + 12 + v * 12 + k * 4);
    raw.push(x); min[k] = Math.min(min[k], x); max[k] = Math.max(max[k], x);
  }
  const size = Math.max(...max.map((m, k) => m - min[k])), map = new Map(), pos = [], idx = [];
  for (let i = 0; i < raw.length; i += 3) {
    const q = [0, 1, 2].map(k => Math.round((raw[i + k] - min[k]) / size * 65535)), key = q.join();
    if (!map.has(key)) { map.set(key, pos.length / 3); pos.push(...q); }
    idx.push(map.get(key));
  }
  const tri = [];
  for (let i = 0; i < idx.length; i += 3) { const [a, c, d] = idx.slice(i, i + 3); if (a !== c && c !== d && a !== d) tri.push(a, c, d); }
  if (pos.length / 3 > 65535) throw new Error(`${name}: too many vertices`);
  const b64 = a => Buffer.from(new Uint16Array(a).buffer).toString('base64');
  res[name] = { min, size, pos: b64(pos), idx: b64(tri) };
  console.log(name, tri.length / 3, 'triangles', min.map(x => x.toFixed(1)), max.map(x => x.toFixed(1)));
}
fs.writeFileSync(out, JSON.stringify(res));
