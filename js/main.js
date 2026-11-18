(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fmt = v => (Math.round(v * 10) / 10).toFixed(1).replace(/\.0$/, '');

  /* ---------- hero ---------- */
  const heroVideo = $('#heroVideo');
  if (reduced) { heroVideo.removeAttribute('autoplay'); heroVideo.pause(); }

  // hero chapters: [label, seconds in the cut]
  const SEGS = [['Chair', 13 / 3], ['Trash', 13], ['Book', 29 / 3], ['Fruit', 22]];
  const segHost = $('#heroSegs'); let acc = 0;
  const segs = SEGS.map(([label, d]) => {
    const b = el('button', 'seg-btn', `<i><b></b></i><span>${label}</span>`), s = { b, bar: null, t0: acc, d };
    s.bar = b.querySelector('b'); b.style.flex = `${d} 1 0`; acc += d;
    b.addEventListener('click', () => { heroVideo.currentTime = s.t0 + 0.01; heroVideo.play().catch(() => {}); paintSegs(); });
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

  /* ---------- names ---------- */
  const Z = '<span class="nw"><svg class="z"><use href="#zglyph"/></svg>-sight</span>';
  const FW = 'Fast-WAM', PSI = 'Ψ<sub>0</sub>', GR = 'GR00T N1.7', PI = 'π<sub>0.5</sub>';

  /* ---------- task videos ---------- */
  const VIDEOS = [
    ['chair', 'Push the chair under the table.', '1× speed'], ['book', 'Put the book on the shelf.', '1× speed'],
    ['trash', 'Throw the trash into the bin.', '1× speed'], ['fruit', 'Put the fruit bowl in the fridge.', '1× speed'],
    ['dog', 'Put the plush dog into the bin.', ''], ['puffs', 'Put the puffs into the drawer.', '']
  ];
  const vgrid = $('#vgrid');
  const vio = new IntersectionObserver(es => es.forEach(e => {
    const v = e.target;
    if (e.isIntersecting && !reduced && !v.dataset.userPaused) v.play().catch(() => {}); else v.pause();
  }), { threshold: 0.5 });
  VIDEOS.forEach(([id, instr, speed]) => {
    const f = el('figure');
    const v = el('video'); v.muted = true; v.loop = true; v.playsInline = true; v.preload = 'none';
    v.poster = `assets/img/${id}.jpg`; v.src = `assets/video/${id}.mp4`;
    v.setAttribute('aria-label', `Robot video: ${instr} Click to play or pause.`); v.tabIndex = 0;
    const toggle = () => { if (v.paused) { delete v.dataset.userPaused; v.play().catch(() => {}); } else { v.dataset.userPaused = '1'; v.pause(); } };
    v.addEventListener('click', toggle);
    v.addEventListener('keydown', e => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); toggle(); } });
    f.append(v, el('figcaption', '', `<b>“${instr}”</b>${speed ? ' ' + speed : ''}`));
    vgrid.append(f); vio.observe(v);
  });

  /* ---------- tables ---------- */
  // best value per numeric column is bolded
  function table(host, head, rows, oursIdx, digits = 1) {
    const cols = head.length - 1;
    const best = Array.from({ length: cols }, (_, c) => Math.max(...rows.map(r => typeof r[c + 1] === 'number' ? r[c + 1] : -1)));
    host.innerHTML = '<thead><tr>' + head.map(h => `<th>${h}</th>`).join('') + '</tr></thead><tbody>' +
      rows.map((r, i) => `<tr${i === oursIdx ? ' class="ours"' : ''}>` + r.map((v, c) => {
        if (c === 0 || typeof v !== 'number') return `<td>${v}</td>`;
        const d = Array.isArray(digits) ? digits[c - 1] : digits;
        return `<td${v === best[c - 1] ? ' class="best"' : ''}>${v.toFixed(d)}</td>`;
      }).join('') + '</tr>').join('') + '</tbody>';
  }
  table($('#g1Tbl'), ['Method', 'Dog', 'Puffs', 'Chair', 'Book', 'Trash', 'Fruit', 'Average'], [
    [Z, 90, 60, 90, 60, 70, 70, 73.3], [FW, 60, 60, 60, 50, 40, 50, 53.3], [PSI, 70, 50, 60, 30, 20, 10, 40.0],
    [GR, 90, 30, 30, 10, 30, 30, 36.7], [PI, 70, 50, 40, 0, 0, 0, 26.7]
  ], 0, [0, 0, 0, 0, 0, 0, 1]);
  table($('#probeTbl'), ['What the action expert reads', 'Declared as', 'SIMPLE Hard', 'C2C', 'C2R'], [
    ['The model’s own prediction', 'prediction', 73.1, 82.4, 40.1],
    ['Gaussian noise', 'pure noise', 61.7, 79.0, 33.9],
    ['Gaussian noise', 'prediction', 16.7, 50.5, 15.3],
    ['Another episode’s prediction', 'prediction', 11.7, 7.5, 4.0],
    ['The present frame, repeated', 'prediction', 5.8, 7.8, 2.0],
    ['Nothing (attention blocked)', 'prediction', 7.5, 5.8, 1.8]
  ], 0);

  /* ---------- SIMPLE bars ---------- */
  const sAvg = $('#simpleAvg');
  [[Z, 81.9, 1], [GR, 72.3], [FW, 66.0], [PSI, 65.8]].forEach(([name, v, ours]) => {
    const row = el('div', 'bar' + (ours ? ' ours' : ''));
    row.append(el('span', 'name', name));
    const track = el('div', 'track'), f = el('i', 'fill'); f.dataset.w = v; track.append(f); row.append(track);
    row.append(el('span', 'val', v.toFixed(1) + '%'));
    sAvg.append(row);
  });
  new IntersectionObserver((es, io) => es.forEach(e => {
    if (!e.isIntersecting) return;
    requestAnimationFrame(() => requestAnimationFrame(() => sAvg.querySelectorAll('[data-w]').forEach(n => { n.style.width = n.dataset.w + '%'; })));
    io.disconnect();
  }), { threshold: 0.3 }).observe(sAvg);

  /* ---------- token grids ---------- */
  const GW = 16, GH = 12;
  const hexGrid = h => { const a = []; for (let i = 0; i < h.length; i += 6) a.push([parseInt(h.slice(i, i + 2), 16), parseInt(h.slice(i + 2, i + 4), 16), parseInt(h.slice(i + 4, i + 6), 16)]); return a; };
  const NOW = hexGrid('b5b4a6b3b2a4c4c8d0e6eaf2f7f9f8fafcfbfafdfafafdfafafdf8fafdf8f7edcb5248263428047e724eb79a40b99c42afb0a4acada1b1b7b9d7dddfeaeff5f6fbfffafdfafafdfafcfcf2f3f3e9aaa38b2a230b1b1b131d1d158c7221ae9443a9aba0a5a79ca1a6a4c3c8c6d7dfe6e3ebf2e7ecf1e7ecf1ebede4c5c7be4a493b19180a10110d0d0e0a1a0f00695e379e9e94939389898b80a1a398707575535858454b47393f3b8c8e857f8178060703030400090c070306010707000c0c048c8c827c7c7263645858594d2f322d2225203333292a2a203e3e36303028000201000201030603010401040300090803898a7e78796d5a584332301b382e19756b56966b06e5ba5572694e140b00000000000000000300020502040501050602898a7e75766a52513925240c40361e443a22803f00df9e4ec7aa8c2407000000000000000003000003000607030b0c0887877d7171674848341a1a06131202232212482a07e4c6a3948369281700000000000000000200000300080a0113150c8386836d706d383929191a0a10130c23261f554e446c655b443e22312b0f06070500010000010013141021231a13150c666c6e595f6136392c676a5d1f2521181e1a1c1705322d1b473d1c392f0e0f100c020300080800404036514f4548463ca4afad646f6d939582c3c5b262645b191b12211f0d2826142d2a1b232011090b0225271e857f637872562d290c827e619da690a2ab9587918abac4bd0f120b1b1e17181b14191c151719100b0d04545339aaa98fe0d6a7dbd1a239351e423e27');
  const FUT = hexGrid('fafdfafafdfafafdfafafdfae5e4d849483c1a1b171415114234057b6d3e88733b6e5921655a3c776c4ec4ba994b4120f7fdf9f7fdf9f3f9f3eff5efc8cbc43b3e3714151108090506060012120a443816594d2b7e785ad4ceb06a6b67bebfbbe8efe9e4ebe5d9e3ded4ded9aaafad202523030504090b0a010401020502090800575648e5e6d88f90829aa0b0eff5ffcfd9d4c7d1cc99a4a085908c858b89121816000300020502030603030603060b09b6bbb9bec0bf707271e6ebf1f7fcff949b974047431c1f1823261f474a430e110a000201000201010401070a07434544aaacab292d32aeb2b7f7fcfaf8fdfb1a1e141c20161e221821251b24261b0a0c010100003230314c3b2e4b3a2d84847a202016b2b292ccccacadb0adf5f8f51c1e131e20151f2116222419242718191c0d292013564d405a1c00da9c4dcac07a6d631deff0cafbfcd67f827b43463f1a1f111d22141f22132225162929132c2c161e1d0d2423137b4115c88e62ebd0a76e532a8888749f9f8b3e413c121510191e101c21132023142427182f3024292a1e16190a20231450442de9ddc6f3e9c88f856433352a1b1d12474a45262924191c0b1d200f20220f25271434362261634f111a2b252e3f3c3c34d5d5cdf0efd5f9f8de8d8f8416180d1a1d1643463f1114051d201121230f2628149b9f8bc9cdb95f6563121816939888e1e6d6eef0daf9fbe5fbfcee919284181a0f26281d0508001c1f1221250e5559426c7c7ec8d8da313731444a44d5dbc6e5ebd6edf1ddf2f6e2fcfef3fcfef39799901a1c13');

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
  const dnStep = $('#dnStep'), dnOut = $('#dnOut'), dnPlay = $('#dnPlay');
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
    dnStep.value = ks; dnOut.textContent = `step ${ks} / ${K}`;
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

  /* ---------- bibtex ---------- */
  const copyBtn = $('#copyBib');
  copyBtn.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('#bibtex').textContent); copyBtn.textContent = 'Copied'; }
    catch { copyBtn.textContent = 'Copy failed'; }
    setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1800);
  });
})();
