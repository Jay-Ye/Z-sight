(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fmt = v => (Math.round(v * 10) / 10).toFixed(1).replace(/\.0$/, '');

  /* ---------- nav + hero ---------- */
  const nav = $('#nav');
  const onScroll = () => nav.classList.toggle('solid', scrollY > innerHeight - 80);
  addEventListener('scroll', onScroll, { passive: true }); onScroll();

  const heroVideo = $('#heroVideo'), heroToggle = $('#heroToggle');
  if (reduced) { heroVideo.removeAttribute('autoplay'); heroVideo.pause(); heroToggle.textContent = 'Play video'; }
  // hero chapters: [label, seconds in the cut]
  const SEGS = [['Push the chair in', 8], ['Shelve the book', 29 / 3], ['Throw away the trash', 13], ['Put the fruit in the fridge', 22]];
  const segHost = $('#heroSegs'); let acc = 0;
  const segs = SEGS.map(([label, d]) => {
    const b = el('button', 'seg-btn', `<i><b></b></i><span>${label}</span>`), s = { b, bar: null, t0: acc, d };
    s.bar = b.querySelector('b'); b.style.flex = `${d} 1 0`; acc += d;
    b.addEventListener('click', () => { heroVideo.currentTime = s.t0 + 0.01; paintSegs(); });
    segHost.append(b); return s;
  });
  function paintSegs() {
    const t = heroVideo.currentTime;
    segs.forEach(s => {
      const p = Math.max(0, Math.min(1, (t - s.t0) / s.d));
      s.bar.style.width = p * 100 + '%';
      s.b.classList.toggle('on', t >= s.t0 && t < s.t0 + s.d);
    });
  }
  (function tick() { paintSegs(); requestAnimationFrame(tick); })();

  heroToggle.addEventListener('click', () => {
    if (heroVideo.paused) { heroVideo.play(); heroToggle.textContent = 'Pause video'; }
    else { heroVideo.pause(); heroToggle.textContent = 'Play video'; }
  });

  /* ---------- bars ---------- */
  // rows: {name, v, ghost, ours, ref, text, sub}
  function renderBars(host, rows, max) {
    host.innerHTML = '';
    rows.forEach(r => {
      const row = el('div', 'bar' + (r.ours ? ' ours' : ''));
      row.append(el('span', 'name', r.name));
      const track = el('div', 'track');
      if (r.ghost != null) { const g = el('i', 'ghost'); g.dataset.w = (r.ghost / max * 100); track.append(g); }
      const f = el('i', 'fill'); f.dataset.w = (r.v / max * 100); track.append(f);
      if (r.ref != null) { const t = el('i', 'ref'); t.style.left = `calc(${r.ref / max * 100}% - 1px)`; track.append(t); }
      row.append(track);
      row.append(el('span', 'val', (r.text ?? fmt(r.v)) + (r.sub ? `<small>${r.sub}</small>` : '')));
      host.append(row);
    });
  }
  function grow(host) {
    requestAnimationFrame(() => requestAnimationFrame(() => {
      host.querySelectorAll('[data-w]').forEach(n => { n.style.width = n.dataset.w + '%'; });
    }));
  }
  const growIO = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { grow(e.target); growIO.unobserve(e.target); } }), { threshold: 0.25 });
  const growOnView = host => growIO.observe(host);

  /* ---------- data ---------- */
  const M = {
    z: '<span class="nw"><svg class="z"><use href="#zglyph"/></svg>-sight</span>',
    fw: 'Fast-WAM', psi: 'Ψ<sub>0</sub>', gr: 'GR00T N1.7', pi: 'π<sub>0.5</sub>'
  };
  const ORDER = ['z', 'fw', 'psi', 'gr', 'pi'];

  // trial counts (out of 10) by number of completed stages, from the paper's appendix
  const TASKS = [
    { id: 'dog', name: 'Dog', kind: 'Pick and place', instr: 'Put the plush dog into the bin.', demos: 60, dur: '15.9 s', cam: 'RealSense', cap: 'Z-sight on Unitree G1.',
      stages: ['Place the toy dog on the box', 'The dog is contained within the box'],
      c: { z: [0, 1, 9], fw: [3, 1, 6], pi: [3, 0, 7], gr: [1, 0, 9], psi: [2, 1, 7] } },
    { id: 'puffs', name: 'Puffs', kind: 'Pick, turn, place', instr: 'Put the puffs into the drawer.', demos: 49, dur: '27.7 s', cam: 'RealSense', cap: 'Z-sight on Unitree G1.',
      stages: ['Pick up the puffs box', 'Turn around and place it in the drawer'],
      c: { z: [2, 2, 6], fw: [0, 4, 6], pi: [2, 3, 5], gr: [4, 3, 3], psi: [3, 2, 5] } },
    { id: 'chair', name: 'Chair', kind: 'Walk and push', instr: 'Push the chair under the table.', demos: 70, dur: '35.4 s', cam: 'ZED 2i', cap: 'Z-sight on Unitree G1, shown in real time.',
      stages: ['Push the chair under the table', 'Reach the target pose and return to standing'],
      c: { z: [1, 0, 9], fw: [4, 0, 6], pi: [6, 0, 4], gr: [5, 2, 3], psi: [4, 0, 6] } },
    { id: 'book', name: 'Book', kind: 'Pick, walk, shelve', instr: 'Put the book on the shelf.', demos: 61, dur: '54.7 s', cam: 'ZED 2i', cap: 'Z-sight on Unitree G1, shown in real time.',
      stages: ['Pick up and hold the book', 'Walk and place it on the shelf'],
      c: { z: [1, 3, 6], fw: [2, 3, 5], pi: [9, 1, 0], gr: [4, 5, 1], psi: [4, 3, 3] } },
    { id: 'trash', name: 'Trash', kind: 'Four stages', instr: 'Throw the trash into the bin.', demos: 58, dur: '56.8 s', cam: 'ZED 2i', cap: 'Z-sight on Unitree G1, shown in real time.',
      stages: ['Pick up the bottle', 'Pick up the paper', 'Throw the bottle in the bin', 'Throw the paper in the bin'],
      c: { z: [0, 1, 1, 1, 7], fw: [2, 1, 2, 1, 4], pi: [9, 0, 1, 0, 0], gr: [2, 3, 2, 0, 3], psi: [2, 2, 4, 0, 2] } },
    { id: 'fruit', name: 'Fruit', kind: 'Four stages', instr: 'Put the fruit bowl in the fridge.', demos: 57, dur: '83.7 s', cam: 'ZED 2i', cap: 'Z-sight on Unitree G1, shown in real time.',
      stages: ['Pick up the fruit plate', 'Open the fridge door', 'Place the plate inside', 'Close the door'],
      c: { z: [1, 2, 0, 0, 7], fw: [4, 1, 0, 0, 5], pi: [9, 1, 0, 0, 0], gr: [4, 3, 0, 0, 3], psi: [4, 5, 0, 0, 1] } }
  ];
  const score = c => {
    const n = c.length - 1;
    return { sr: c[n] * 10, prog: c.reduce((s, k, i) => s + k * i / n, 0) * 10 };
  };

  /* ---------- tasks ---------- */
  const tabs = $('#taskTabs'), tv = $('#taskVideo'), tinfo = $('#taskInfo'), tcap = $('#taskCap');
  function showTask(i, play) {
    const t = TASKS[i];
    [...tabs.children].forEach((b, j) => { b.setAttribute('aria-selected', j === i); b.tabIndex = j === i ? 0 : -1; });
    tv.poster = `assets/img/${t.id}.jpg`;
    tv.src = `assets/video/${t.id}.mp4`;
    tv.setAttribute('aria-label', `Robot video: ${t.instr}`);
    if (play) tv.play().catch(() => {});
    tcap.textContent = t.cap;
    tinfo.innerHTML = '';
    tinfo.append(el('blockquote', '', `“${t.instr}”`));
    tinfo.append(el('p', 'meta', `${t.demos} demonstrations, ${t.dur} on average. Head camera: ${t.cam}.`));
    const st = el('div'); st.append(el('h4', '', 'Stages, equal credit each'));
    const ol = el('ol', 'steps'); t.stages.forEach(s => ol.append(el('li', '', `<span>${s}</span>`))); st.append(ol);
    tinfo.append(st);
    const res = el('div'); res.append(el('h4', '', 'Success over 10 trials, progress in light'));
    const bars = el('div', 'bars');
    renderBars(bars, ORDER.map(m => { const s = score(t.c[m]); return { name: M[m], v: s.sr, ghost: s.prog, ours: m === 'z', text: `${s.sr}%` }; }), 100);
    res.append(bars); tinfo.append(res); grow(bars);
  }
  TASKS.forEach((t, i) => {
    const b = el('button', 'tab', `${t.name}<small>${t.kind}</small>`);
    b.setAttribute('role', 'tab');
    b.addEventListener('click', () => showTask(i, true));
    b.addEventListener('keydown', e => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      const j = (i + (e.key === 'ArrowRight' ? 1 : TASKS.length - 1)) % TASKS.length;
      showTask(j, true); tabs.children[j].focus();
    });
    tabs.append(b);
  });
  showTask(5, false);
  // autoplay the task video once it scrolls into view, pause when it leaves
  new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting && !reduced) tv.play().catch(() => {}); else tv.pause();
  }), { threshold: 0.5 }).observe(tv);

  /* ---------- results ---------- */
  const g1 = ORDER.map(m => {
    const s = TASKS.map(t => score(t.c[m]));
    const sr = s.reduce((a, b) => a + b.sr, 0) / 6, prog = s.reduce((a, b) => a + b.prog, 0) / 6;
    return { name: M[m], v: sr, ghost: prog, ours: m === 'z', text: `${sr.toFixed(1)}%`, sub: `${prog.toFixed(1)} progress` };
  });
  const g1Host = $('#g1Avg'); g1Host.style.setProperty('--lab', '104px');
  renderBars(g1Host, g1, 100); growOnView(g1Host);
  g1Host.querySelectorAll('.bar').forEach(b => b.style.gridTemplateColumns = 'var(--lab, 104px) 1fr 96px');

  const sAvg = $('#simpleAvg');
  renderBars(sAvg, [
    { name: M.z, v: 81.9, ours: true, text: '81.9%' }, { name: M.gr, v: 72.3, text: '72.3%' },
    { name: M.fw, v: 66.0, text: '66.0%' }, { name: M.psi, v: 65.8, text: '65.8%' }
  ], 100); growOnView(sAvg);

  // per-task SIMPLE: [task, Z-sight, GR00T N1.7, Fast-WAM, Psi0]
  const SIMPLE = [
    ['BendHandover', 78.9, 83.3, 85.6, 66.7], ['BendPickAndPlace', 72.2, 66.7, 40.0, 52.2],
    ['BendPick', 87.8, 85.6, 75.6, 72.2], ['CloseDoor', 98.9, 95.6, 97.8, 98.9],
    ['Handover', 94.4, 64.4, 94.4, 71.1], ['LocomotionPickBetweenTables', 84.4, 53.3, 70.0, 73.3],
    ['OpenFaucet', 71.1, 58.9, 10.0, 53.3], ['OpenOven', 84.4, 83.3, 63.3, 67.8],
    ['OpenTrashCan', 84.4, 76.7, 72.2, 48.9], ['PickAndPlaceAndHugContainer', 53.3, 37.8, 32.2, 38.9],
    ['PushOfficeChair', 78.9, 70.0, 63.3, 68.9], ['XMovePick', 93.3, 92.2, 87.8, 77.8]
  ];
  const tip = $('#tip');
  const dots = $('#simpleTasks');
  SIMPLE.forEach(([name, z, gr, fw, psi]) => {
    const row = el('div', 'drow'); row.tabIndex = 0;
    row.setAttribute('aria-label', `${name}: Z-sight ${z}, GR00T N1.7 ${gr}, Fast-WAM ${fw}, Psi-0 ${psi}`);
    row.append(el('span', 'name', name)); row.querySelector('.name').title = name;
    const axis = el('div', 'axis');
    [gr, fw, psi].forEach(v => { const d = el('b'); d.style.left = v + '%'; axis.append(d); });
    const o = el('b', 'o'); o.style.left = z + '%'; axis.append(o);
    row.append(axis); row.append(el('span', 'val', z.toFixed(1)));
    const show = () => {
      tip.innerHTML = `<b>${name}</b>` + [[M.z, z, 1], [M.gr, gr], [M.fw, fw], [M.psi, psi]]
        .sort((a, b) => b[1] - a[1]).map(r => `<div class="row${r[2] ? ' o' : ''}"><span>${r[0]}</span><span>${r[1].toFixed(1)}</span></div>`).join('');
      tip.hidden = false;
      const rc = row.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
      tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, rc.left + rc.width / 2 - w / 2)) + 'px';
      tip.style.top = (rc.top - h - 8 < 8 ? rc.bottom + 8 : rc.top - h - 8) + 'px';
    };
    const hide = () => { tip.hidden = true; };
    row.addEventListener('mouseenter', show); row.addEventListener('focus', show);
    row.addEventListener('mouseleave', hide); row.addEventListener('blur', hide);
    dots.append(row);
  });
  addEventListener('scroll', () => { tip.hidden = true; }, { passive: true });

  // tables: best value per column is bolded; lower=false means higher is better
  function table(host, head, rows, oursIdx) {
    const cols = head.length - 1;
    const best = Array.from({ length: cols }, (_, c) => Math.max(...rows.map(r => typeof r[c + 1] === 'number' ? r[c + 1] : -1)));
    host.innerHTML = '<thead><tr>' + head.map(h => `<th>${h}</th>`).join('') + '</tr></thead><tbody>' +
      rows.map((r, i) => `<tr${i === oursIdx ? ' class="ours"' : ''}>` + r.map((v, c) => {
        if (c === 0) return `<td>${v}</td>`;
        const txt = typeof v === 'number' ? v.toFixed(1) : v;
        return `<td${v === best[c - 1] ? ' class="best"' : ''}>${txt}</td>`;
      }).join('') + '</tr>').join('') + '</tbody>';
  }
  table($('#liberoTbl'), ['Method', 'Spatial', 'Object', 'Goal', 'Long', 'Avg.'], [
    ['π<sub>0</sub>', 96.8, 98.8, 95.8, 85.2, 94.1], [M.pi, 98.8, 98.2, 98.0, 92.4, 96.9],
    [M.gr, 97.7, 98.5, 97.5, 94.4, 97.0], ['VLA-JEPA', 96.2, 99.6, 97.2, 95.8, 97.2],
    ['Motus', 96.8, 99.8, 96.6, 97.6, 97.7], [M.fw, 98.2, 100.0, 97.0, 95.2, 97.6],
    ['starVLA', 97.8, 98.6, 96.2, 93.8, 96.6], [M.z, 97.2, 100.0, 97.0, 96.6, 97.7]
  ], 7);
  table($('#twinTbl'), ['Method', 'C2C', 'C2R', 'Avg.'], [
    [M.gr, 43.6, 20.7, 32.2], ['starVLA', 46.5, 3.2, 24.8], ['π<sub>0</sub>', 46.4, 16.3, 31.4],
    [M.pi, 70.7, 46.0, 58.3], ['Abot-M0', 57.4, 30.4, 43.9], ['Xiaomi Robotics-0', 62.9, 18.2, 40.5],
    [M.fw, 77.8, 1.9, 39.8], ['X-WAM', 70.0, 25.8, 47.9], ['Spatial Forcing', 77.2, 26.7, 52.0],
    [M.z, 82.4, 39.0, 60.7]
  ], 9);
  table($('#ablTbl'), ['Variant', 'SIMPLE Hard', 'G1 Dog', 'LIBERO', 'C2C', 'C2R'], [
    [M.z, 73.1, 90.0, 97.7, 82.4, 40.1],
    ['No future-prediction loss', 25.0, 30.0, 74.7, 60.9, 11.6],
    ['No foresight branch', 68.3, 40.0, 95.4, 76.3, 22.0]
  ], 0);
  table($('#designTbl'), ['Prediction target', 'SIMPLE Hard', 'C2C', 'C2R'], [
    ['Implicit alignment to DINOv2 <small>FLARE-style</small>', 67.5, 74.6, 20.9],
    ['Denoise frozen DINOv2-B features', 70.8, 76.7, 26.6],
    [M.z + ' <small>co-evolving native tokens</small>', 73.1, 82.4, 40.1]
  ], 2);

  const lat = $('#latency');
  renderBars(lat, [
    { name: M.gr, v: 60.0, text: '60.0 ms', sub: 'no future prediction' }, { name: M.z, v: 109.5, ours: true, text: '109.5 ms', sub: 'predicts the future online' },
    { name: M.pi, v: 120.5, text: '120.5 ms', sub: 'no future prediction' }, { name: M.psi, v: 149.7, text: '149.7 ms', sub: 'no future prediction' },
    { name: M.fw, v: 155.9, text: '155.9 ms', sub: 'future skipped at test time' }
  ], 170); growOnView(lat);
  lat.querySelectorAll('.bar').forEach(b => b.style.gridTemplateColumns = 'var(--lab, 104px) 1fr 176px');

  /* ---------- token grids ---------- */
  const GW = 16, GH = 12;
  const hexGrid = h => { const a = []; for (let i = 0; i < h.length; i += 6) a.push([parseInt(h.slice(i, i + 2), 16), parseInt(h.slice(i + 2, i + 4), 16), parseInt(h.slice(i + 4, i + 6), 16)]); return a; };
  const NOW = hexGrid('b5b4a6b3b2a4c4c8d0e6eaf2f7f9f8fafcfbfafdfafafdfafafdf8fafdf8f7edcb5248263428047e724eb79a40b99c42afb0a4acada1b1b7b9d7dddfeaeff5f6fbfffafdfafafdfafcfcf2f3f3e9aaa38b2a230b1b1b131d1d158c7221ae9443a9aba0a5a79ca1a6a4c3c8c6d7dfe6e3ebf2e7ecf1e7ecf1ebede4c5c7be4a493b19180a10110d0d0e0a1a0f00695e379e9e94939389898b80a1a398707575535858454b47393f3b8c8e857f8178060703030400090c070306010707000c0c048c8c827c7c7263645858594d2f322d2225203333292a2a203e3e36303028000201000201030603010401040300090803898a7e78796d5a584332301b382e19756b56966b06e5ba5572694e140b00000000000000000300020502040501050602898a7e75766a52513925240c40361e443a22803f00df9e4ec7aa8c2407000000000000000003000003000607030b0c0887877d7171674848341a1a06131202232212482a07e4c6a3948369281700000000000000000200000300080a0113150c8386836d706d383929191a0a10130c23261f554e446c655b443e22312b0f06070500010000010013141021231a13150c666c6e595f6136392c676a5d1f2521181e1a1c1705322d1b473d1c392f0e0f100c020300080800404036514f4548463ca4afad646f6d939582c3c5b262645b191b12211f0d2826142d2a1b232011090b0225271e857f637872562d290c827e619da690a2ab9587918abac4bd0f120b1b1e17181b14191c151719100b0d04545339aaa98fe0d6a7dbd1a239351e423e27');
  const FUT = hexGrid('fafdfafafdfafafdfafafdfae5e4d849483c1a1b171415114234057b6d3e88733b6e5921655a3c776c4ec4ba994b4120f7fdf9f7fdf9f3f9f3eff5efc8cbc43b3e3714151108090506060012120a443816594d2b7e785ad4ceb06a6b67bebfbbe8efe9e4ebe5d9e3ded4ded9aaafad202523030504090b0a010401020502090800575648e5e6d88f90829aa0b0eff5ffcfd9d4c7d1cc99a4a085908c858b89121816000300020502030603030603060b09b6bbb9bec0bf707271e6ebf1f7fcff949b974047431c1f1823261f474a430e110a000201000201010401070a07434544aaacab292d32aeb2b7f7fcfaf8fdfb1a1e141c20161e221821251b24261b0a0c010100003230314c3b2e4b3a2d84847a202016b2b292ccccacadb0adf5f8f51c1e131e20151f2116222419242718191c0d292013564d405a1c00da9c4dcac07a6d631deff0cafbfcd67f827b43463f1a1f111d22141f22132225162929132c2c161e1d0d2423137b4115c88e62ebd0a76e532a8888749f9f8b3e413c121510191e101c21132023142427182f3024292a1e16190a20231450442de9ddc6f3e9c88f856433352a1b1d12474a45262924191c0b1d200f20220f25271434362261634f111a2b252e3f3c3c34d5d5cdf0efd5f9f8de8d8f8416180d1a1d1643463f1114051d201121230f2628149b9f8bc9cdb95f6563121816939888e1e6d6eef0daf9fbe5fbfcee919284181a0f26281d0508001c1f1221250e5559426c7c7ec8d8da313731444a44d5dbc6e5ebd6edf1ddf2f6e2fcfef3fcfef39799901a1c13');
  const OTHER = hexGrid('89655ddfbbb3645659c0b2b57e828d41455094887c7064588a78638876617975766f6b6c63605f595655483c30271b0fbe5f409c3d1e22211e666562494e508e93952c32464c52667f674f5d452d684c2b634726564834544632392c1d2c1f10de7c41bc5a1f2619132518124f382d48312681868e42474f55493f3b2f25614323674929553b1c482e0f322410201200986127ba83496c3c2a3000004c5252c1c7c7a3c1e7516f9540372c463d3261432365472760421f5335122821130a0300271a00685b41bb76518a4520c9e2fa90a9c1305a905b85bb2d241b3a312873522d7756316b4f2c472b0817150b0a080026272122231d726147b4a3896495d424559435485d899cb17155328064415d432c442a132a1d0f1c0f010d0b030b09012f322b252821171a151d201b284b77163965917434caad6db58d4e835b1c5d432a4e341b120f0a09060108040017130c3639322e312a0f120d0b0e091c1b0d5a594befbc49f5c24fdda840cf9a32a98142673f002f210d241602110900322a1a474a433437301316130104010c0c004f4f3bf1d451f2d552e3a638cf9224a1753a6539000e0c041d1b130c0800151108f7faf5c4c7c2616461040704060904232621231b083e362382540aa4762ca878346d3d00422d146c573e959895373a37e9ece9e2e5e2dee1dc7f827d3e4444474d4d6467641f221f0e0f0b090a0623110032200c040300403f3c74786e7b7f75fafdfad6d9d6f8fef8cbd1cb8d989b545f62f9fdf3eff3e9b0b4a8565a4e12131106070500010037383675776e686a61');

  let seed = 7;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const gauss = () => { let u = 0; for (let i = 0; i < 4; i++) u += rnd(); return (u - 2) * 1.732; };
  const noiseGrid = () => Array.from({ length: GW * GH }, () => [0, 1, 2].map(() => Math.max(0, Math.min(255, 128 + gauss() * 58))));

  function drawGrid(cv, a, b, t, alpha = 1) {
    // draws lerp(a, b, t); a and b are arrays of [r,g,b]
    const c = cv.getContext('2d'), W = cv.width, H = cv.height, gap = Math.round(W / 160);
    const cw = (W - gap * (GW - 1)) / GW, ch = (H - gap * (GH - 1)) / GH;
    c.globalAlpha = 1; c.fillStyle = '#0f2023'; c.fillRect(0, 0, W, H); c.globalAlpha = alpha;
    for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
      const i = y * GW + x, p = a[i], q = b ? b[i] : p;
      c.fillStyle = `rgb(${p[0] + (q[0] - p[0]) * t | 0},${p[1] + (q[1] - p[1]) * t | 0},${p[2] + (q[2] - p[2]) * t | 0})`;
      c.beginPath(); c.roundRect(x * (cw + gap), y * (ch + gap), cw, ch, gap); c.fill();
    }
    c.globalAlpha = 1;
  }

  /* ---------- co-denoising ---------- */
  const cvNow = $('#cvNow'), cvFut = $('#cvFut'), cvAct = $('#cvAct');
  const dnStep = $('#dnStep'), dnOut = $('#dnOut'), dnTau = $('#dnTau'), dnPlay = $('#dnPlay');
  const K = 10, LANES = 6, PTS = 30;
  const target = Array.from({ length: LANES }, (_, l) => Array.from({ length: PTS }, (_, i) => {
    const x = i / (PTS - 1);
    return 0.62 * Math.sin(x * (2.2 + l * 0.9) + l * 1.7) * (0.55 + 0.45 * Math.cos(x * 3.1 + l)) + 0.2 * Math.sin(x * 7 + l * 2.3) * x;
  }));
  let futNoise, actNoise;
  const resample = () => { futNoise = noiseGrid(); actNoise = target.map(r => r.map(() => gauss() * 0.75)); };
  resample();

  function drawAct(t) { // t = share of target, 0..1
    const c = cvAct.getContext('2d'), W = cvAct.width, H = cvAct.height, lane = H / LANES, padX = 26;
    c.clearRect(0, 0, W, H);
    c.strokeStyle = '#1c3134'; c.lineWidth = 1;
    for (let i = 0; i < PTS; i += 5) { const x = padX + i / (PTS - 1) * (W - 2 * padX); c.beginPath(); c.moveTo(x, 8); c.lineTo(x, H - 8); c.stroke(); }
    c.lineWidth = 3.5; c.lineJoin = 'round'; c.lineCap = 'round';
    for (let l = 0; l < LANES; l++) {
      const cy = lane * (l + 0.5);
      c.strokeStyle = `rgba(164,139,240,${0.5 + 0.5 * (1 - l / LANES)})`;
      c.beginPath();
      for (let i = 0; i < PTS; i++) {
        const v = (1 - t) * actNoise[l][i] + t * target[l][i];
        const x = padX + i / (PTS - 1) * (W - 2 * padX), y = cy - v * lane * 0.46;
        i ? c.lineTo(x, y) : c.moveTo(x, y);
      }
      c.stroke();
    }
  }
  function drawDenoise(k) {
    const t = k / K;
    drawGrid(cvFut, futNoise, FUT, t);
    drawAct(t);
    const ks = Math.round(k);
    dnStep.value = ks; dnOut.textContent = `${ks} / ${K}`; dnTau.textContent = (1 - ks / K).toFixed(1);
  }
  drawGrid(cvNow, NOW, null, 0);

  let playing = !reduced, raf = 0, t0 = 0, visible = false;
  const STEP = 520, EASE = 300, HOLD = 2400, TOTAL = K * STEP + HOLD;
  function frame(now) {
    if (!t0) t0 = now;
    let e = now - t0;
    if (e >= TOTAL) { t0 = now; e = 0; resample(); }
    const s = Math.min(K, Math.floor(e / STEP)), into = e - s * STEP;
    // each step eases from s to s+1, then holds until the next one
    const x = Math.min(1, into / EASE);
    drawDenoise(s >= K ? K : s + 1 - Math.pow(1 - x, 3));
    raf = playing && visible ? requestAnimationFrame(frame) : 0;
  }
  const start = () => { if (!raf && playing && visible) raf = requestAnimationFrame(frame); };
  const stop = () => { cancelAnimationFrame(raf); raf = 0; };
  const setPlaying = p => {
    playing = p; dnPlay.textContent = p ? 'Pause' : 'Play';
    dnPlay.setAttribute('aria-label', p ? 'Pause the animation' : 'Play the animation');
    if (p) { t0 = 0; if (+dnStep.value >= K) resample(); else t0 = performance.now() - (+dnStep.value) * STEP; start(); } else stop();
  };
  dnPlay.addEventListener('click', () => setPlaying(!playing));
  dnStep.addEventListener('input', () => { if (playing) setPlaying(false); drawDenoise(+dnStep.value); });
  new IntersectionObserver(es => es.forEach(e => { visible = e.isIntersecting; visible ? start() : stop(); }), { threshold: 0.2 }).observe($('#denoise'));
  if (reduced) { dnPlay.textContent = 'Play'; drawDenoise(K); } else drawDenoise(0);

  /* ---------- interventions ---------- */
  const PROBES = [
    { id: 'model', name: 'Model prediction', tag: 'unmodified', v: [73.1, 82.4, 40.1], desc: 'The action expert reads the model’s own forming prediction of the future. This is Z-sight as deployed.' },
    { id: 'n1', name: 'Noise, declared as noise', tag: 'σ = 1', v: [61.7, 79.0, 33.9], desc: 'Gaussian noise replaces the prediction, and the stream is labelled as fully uncertain. The policy falls back on the current observation and keeps most of its performance.' },
    { id: 'nt', name: 'Noise, passed off as a prediction', tag: 'σ = τ', v: [16.7, 50.5, 15.3], desc: 'The same noise, now labelled with the normal schedule so the policy trusts it. Success collapses: the policy relies on the declared uncertainty.' },
    { id: 'swap', name: 'Another episode’s prediction', tag: 'swap', v: [11.7, 7.5, 4.0], desc: 'A valid prediction from a different episode, with the right statistics and the right schedule, but the wrong scene. The content has to match this observation.' },
    { id: 'copy', name: 'Present frame as the future', tag: 'copy', v: [5.8, 7.8, 2.0], desc: 'The stream asserts that nothing will change by repeating the present tokens. The robot behaves as if the scene were static.' },
    { id: 'cut', name: 'Attention to foresight blocked', tag: 'detach', v: [7.5, 5.8, 1.8], desc: 'The prediction is still generated, but the action expert is not allowed to attend to it.' }
  ];
  const BENCH = ['SIMPLE Hard', 'RoboTwin C2C', 'RoboTwin C2R'];
  const opts = $('#probeOpts'), pbars = $('#probeBars'), pdesc = $('#probeDesc'), cvP = $('#cvProbe');
  const probeNoise = noiseGrid();
  renderBars(pbars, BENCH.map((b, i) => ({ name: b, v: 0, ref: PROBES[0].v[i], text: '' })), 100);
  function showProbe(i) {
    const p = PROBES[i];
    [...opts.children].forEach((b, j) => { b.setAttribute('aria-checked', j === i); b.tabIndex = j === i ? 0 : -1; });
    pdesc.textContent = p.desc;
    [...pbars.children].forEach((row, j) => {
      row.querySelector('.fill').style.width = p.v[j] + '%';
      row.querySelector('.val').textContent = p.v[j].toFixed(1) + '%';
    });
    const g = { model: FUT, n1: probeNoise, nt: probeNoise, swap: OTHER, copy: NOW, cut: FUT }[p.id];
    drawGrid(cvP, g, null, 0, p.id === 'n1' ? 0.35 : p.id === 'cut' ? 0.28 : 1);
    if (p.id === 'cut') {
      const c = cvP.getContext('2d'); c.strokeStyle = '#eef4f3'; c.lineWidth = 5; c.lineCap = 'round';
      c.beginPath(); c.moveTo(cvP.width * 0.3, cvP.height * 0.28); c.lineTo(cvP.width * 0.7, cvP.height * 0.72);
      c.moveTo(cvP.width * 0.7, cvP.height * 0.28); c.lineTo(cvP.width * 0.3, cvP.height * 0.72); c.stroke();
    }
  }
  PROBES.forEach((p, i) => {
    const b = el('button', 'opt', `<b>${p.name}</b><span>${p.tag}</span>`);
    b.setAttribute('role', 'radio');
    b.addEventListener('click', () => showProbe(i));
    b.addEventListener('keydown', e => {
      const d = (e.key === 'ArrowDown' || e.key === 'ArrowRight') ? 1 : (e.key === 'ArrowUp' || e.key === 'ArrowLeft') ? -1 : 0;
      if (!d) return; e.preventDefault();
      const j = (i + d + PROBES.length) % PROBES.length; showProbe(j); opts.children[j].focus();
    });
    opts.append(b);
  });
  showProbe(0);

  /* ---------- data mix ---------- */
  const MIX = [
    ['EgoDex', 829.4, 'human video', '#0b7d74'], ['EgoVerse', 1147.7, 'human video', '#14a094'],
    ['AgiBot World', 2721.6, 'robot', '#0e1f21'], ['Humanoid Everyday', 31.8, 'robot', '#7b8a8b']
  ];
  const mix = $('#mixbar');
  MIX.forEach(([n, h, kind, col]) => {
    const s = el('div', 'seg' + (h < 100 ? ' tiny' : ''), `<i style="background:${col}"></i><span><b>${n}</b>${h.toLocaleString('en-US')} h, ${kind}</span>`);
    s.style.flex = `${h} 0 0`;
    mix.append(s);
  });

  /* ---------- bibtex ---------- */
  const copyBtn = $('#copyBib');
  copyBtn.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('#bibtex').textContent); copyBtn.textContent = 'Copied'; }
    catch { copyBtn.textContent = 'Select and copy manually'; }
    setTimeout(() => { copyBtn.textContent = 'Copy BibTeX'; }, 1800);
  });
})();
