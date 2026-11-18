(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- hero ---------- */
  const heroVideo = $('#heroVideo');
  if (reduced) { heroVideo.removeAttribute('autoplay'); heroVideo.pause(); }

  // In-app browsers (WeChat in particular) ignore the autoplay attribute. Start playback when the
  // WeChat bridge is ready, and again on the first touch as a general fallback.
  const kick = () => {
    if (reduced) return;
    document.querySelectorAll('video').forEach(v => {
      if (v !== heroVideo && (v.dataset.userPaused || !v.dataset.visible)) return;
      v.muted = true; v.play().catch(() => {});
    });
  };
  if (window.WeixinJSBridge) kick(); else document.addEventListener('WeixinJSBridgeReady', kick, false);
  ['touchstart', 'click'].forEach(t => document.addEventListener(t, kick, { once: true, passive: true }));

  // hero chapters: one bar per task, [label, seconds in the cut]
  const segHost = $('#heroSegs'); let acc = 0;
  const segs = [['Chair', 13 / 3], ['Trash', 13], ['Book', 29 / 3], ['Fruit', 22]].map(([label, d]) => {
    const b = el('button', 'seg-btn', '<i><b></b></i>'), s = { b, bar: null, t0: acc, d };
    b.type = 'button';
    b.setAttribute('aria-label', `Jump to the ${label} task`);
    s.bar = b.querySelector('b'); b.style.flex = `${d} 1 0`; acc += d;
    b.addEventListener('click', () => { heroVideo.currentTime = s.t0 + 0.01; heroVideo.play().catch(() => {}); });
    segHost.append(b); return s;
  });
  (function tick() {
    const t = heroVideo.currentTime;
    segs.forEach(s => {
      s.bar.style.width = Math.max(0, Math.min(1, (t - s.t0) / s.d)) * 100 + '%';
      s.b.classList.toggle('on', t >= s.t0 && t < s.t0 + s.d);
    });
    requestAnimationFrame(tick);
  })();

  // side rail: shown once the hero is scrolled past, marks the section in view
  const rail = $('#rail'), railLinks = [...rail.querySelectorAll('a')];
  const railTargets = railLinks.map(l => $(l.getAttribute('href')));
  const syncRail = () => {
    rail.classList.toggle('show', scrollY > innerHeight * 0.85);
    let cur = 0;
    railTargets.forEach((t, i) => { if (t.getBoundingClientRect().top < innerHeight * 0.35) cur = i; });
    railLinks.forEach((l, i) => l.classList.toggle('on', i === cur));
  };
  addEventListener('scroll', syncRail, { passive: true }); addEventListener('resize', syncRail); syncRail();

  /* ---------- names ---------- */
  const Z = '<span class="nw"><svg class="z" aria-hidden="true"><use href="#zglyph"/></svg><span class="vh">Z</span>-sight</span>';

  /* ---------- task videos ---------- */
  // [file id, caption, badge]
  const VIDEOS = ['Push the chair under the table.', 'Put the book on the shelf.', 'Throw the trash into the bin.', 'Put the fruit bowl in the fridge.', 'Put the plush dog into the bin.', 'Put the puffs into the drawer.']
    .map((c, i) => [['chair', 'book', 'trash', 'fruit', 'dog', 'puffs'][i], c, 'autonomous, 1× speed']);
  const SIM_VIDEOS = [
    ['sim_bendhandover', 'BendHandover', 'simulation, 1× speed'], ['sim_locopick', 'LocomotionPickBetweenTables', 'simulation, 1× speed'],
    ['sim_openoven', 'OpenOven', 'simulation, 1× speed'], ['sim_opentrash', 'OpenTrashCan', 'simulation, 1× speed'],
    ['sim_hug', 'PickAndPlaceAndHugContainer', 'simulation, 1× speed'], ['sim_pushchair', 'PushOfficeChair', 'simulation, 1× speed']
  ];
  const mmss = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
  const ICON = {
    play: '<svg viewBox="0 0 16 16"><path d="M4.5 2.8v10.4L13 8z"/></svg>',
    pause: '<svg viewBox="0 0 16 16"><path d="M4 3h3v10H4zM9 3h3v10H9z"/></svg>',
    full: '<svg viewBox="0 0 16 16" class="line"><path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/></svg>'
  };
  const vio = new IntersectionObserver(es => es.forEach(e => {
    const v = e.target;
    if (e.isIntersecting) v.dataset.visible = '1'; else delete v.dataset.visible;
    if (e.isIntersecting && !reduced && !v.dataset.userPaused) v.play().catch(() => {}); else v.pause();
  }), { threshold: 0.6 });
  function carousel(vrow, vPrev, vNext, items) {
  items.forEach(([id, instr, badgeText]) => {
    const f = el('figure'), wrap = el('div', 'vwrap');
    const v = el('video'); v.muted = true; v.loop = true; v.playsInline = true; v.preload = 'metadata';
    ['webkit-playsinline', 'x5-playsinline'].forEach(k => v.setAttribute(k, '')); v.setAttribute('x5-video-player-type', 'h5-page'); v.setAttribute('muted', '');
    v.poster = `assets/img/${id}.jpg`; v.src = `assets/video/${id}.mp4`;
    v.setAttribute('aria-label', `Robot video: ${instr}`);
    const badge = el('span', 'vbadge', badgeText);
    const ctl = el('div', 'vctl');
    const bPlay = el('button', 'vbtn', ICON.play); bPlay.type = 'button'; bPlay.setAttribute('aria-label', 'Play');
    const cur = el('span', 'vtime', '0:00'), dur = el('span', 'vtime', '0:00');
    const seek = el('input'); seek.type = 'range'; seek.min = 0; seek.max = 1000; seek.step = 1; seek.value = 0; seek.setAttribute('aria-label', 'Seek');
    const bFull = el('button', 'vbtn ghost', ICON.full); bFull.type = 'button'; bFull.setAttribute('aria-label', 'Full screen');
    ctl.append(bPlay, cur, seek, dur, bFull);

    const toggle = () => { if (v.paused) { delete v.dataset.userPaused; v.play().catch(() => {}); } else { v.dataset.userPaused = '1'; v.pause(); } };
    const paint = () => {
      const d = v.duration || 0, p = d ? v.currentTime / d : 0;
      if (!seek.matches(':active')) seek.value = Math.round(p * 1000);
      seek.style.setProperty('--p', (seek.value / 10) + '%');
      cur.textContent = mmss(v.currentTime); dur.textContent = mmss(d);
    };
    v.addEventListener('click', toggle);
    bPlay.addEventListener('click', toggle);
    v.addEventListener('play', () => { bPlay.innerHTML = ICON.pause; bPlay.setAttribute('aria-label', 'Pause'); });
    v.addEventListener('pause', () => { bPlay.innerHTML = ICON.play; bPlay.setAttribute('aria-label', 'Play'); });
    ['timeupdate', 'loadedmetadata', 'seeked'].forEach(t => v.addEventListener(t, paint));
    seek.addEventListener('input', () => {
      if (v.duration) v.currentTime = seek.value / 1000 * v.duration;
      seek.style.setProperty('--p', (seek.value / 10) + '%'); cur.textContent = mmss(v.currentTime);
    });
    bFull.addEventListener('click', () => {
      if (document.fullscreenElement) document.exitFullscreen();
      else if (v.requestFullscreen) v.requestFullscreen().catch(() => {});
      else if (v.webkitEnterFullscreen) v.webkitEnterFullscreen();
    });
    wrap.append(v, badge, ctl);
    f.append(wrap, el('figcaption', '', instr));
    vrow.append(f); vio.observe(v);
  });
  // carousel arrows
  const step = () => { const f = vrow.querySelector('figure'); return f.getBoundingClientRect().width + parseFloat(getComputedStyle(vrow).columnGap || 16); };
  const syncNav = () => {
    vPrev.disabled = vrow.scrollLeft < 4;
    vNext.disabled = vrow.scrollLeft > vrow.scrollWidth - vrow.clientWidth - 4;
  };
  vPrev.addEventListener('click', () => vrow.scrollBy({ left: -step(), behavior: reduced ? 'auto' : 'smooth' }));
  vNext.addEventListener('click', () => vrow.scrollBy({ left: step(), behavior: reduced ? 'auto' : 'smooth' }));
  vrow.addEventListener('scroll', syncNav, { passive: true }); addEventListener('resize', syncNav); syncNav();
  }
  carousel($('#vrow'), $('#vPrev'), $('#vNext'), VIDEOS);
  carousel($('#simRow'), $('#simPrev'), $('#simNext'), SIM_VIDEOS);

  /* ---------- tables ---------- */
  function table(host, head, rows, { oursIdx = -1, digits = 1, lowerCols = [], sepIdx = [] } = {}) {
    const cols = head.length - 1;
    const best = Array.from({ length: cols }, (_, c) => {
      const vals = rows.map(r => r[c + 1]).filter(v => typeof v === 'number');
      if (!vals.length) return null;
      return lowerCols.includes(c + 1) ? Math.min(...vals) : Math.max(...vals);
    });
    host.innerHTML = '<thead><tr>' + head.map(h => `<th>${h}</th>`).join('') + '</tr></thead><tbody>' +
      rows.map((r, i) => {
        const cls = [i === oursIdx ? 'ours' : '', sepIdx.includes(i) ? 'sep' : ''].filter(Boolean).join(' ');
        return `<tr${cls ? ` class="${cls}"` : ''}>` + r.map((v, c) => {
          if (c === 0 || typeof v !== 'number') return `<td>${v}</td>`;
          const d = Array.isArray(digits) ? digits[c - 1] : digits;
          return `<td${v === best[c - 1] ? ' class="best"' : ''}>${v.toFixed(d)}</td>`;
        }).join('') + '</tr>';
      }).join('') + '</tbody>';
  }

  table($('#probeTbl'), ['Foresight stream input', 'Noise schedule', 'SIMPLE Hard', 'C2C', 'C2R'], [
    ['Model prediction (unmodified)', 'shared (σ = τ)', 73.1, 82.4, 40.1],
    ['Gaussian noise', 'uncertain (σ = 1)', 61.7, 79.0, 33.9],
    ['Gaussian noise', 'shared (σ = τ)', 16.7, 50.5, 15.3],
    ['Swapped prediction (other episode)', 'shared (σ = τ)', 11.7, 7.5, 4.0]
  ], { oursIdx: 0 });

  table($('#mseTbl'), ['Future tokens supplied to action expert', 'Action MSE ↓', 'Relative change'], [
    ['Model’s own prediction (σ = τ)', 0.0495, 'reference'],
    ['Ground-truth future tokens (σ = τ)', 0.0436, '−11.9%'],
    ['Clean present-frame tokens (σ = 0)', 0.0635, '+28.3%']
  ], { oursIdx: 0, digits: 4, lowerCols: [1] });

  table($('#designTbl'), ['Variant', 'SIMPLE Hard', 'C2C', 'C2R'], [
    [Z + ': co-evolving native tokens + joint denoising', 73.1, 82.4, 40.1],
    ['Frozen DINOv2-B targets + joint denoising', 70.8, 76.7, 26.6],
    ['FLARE-style alignment to DINOv2-B', 67.5, 74.6, 20.9],
    ['No foresight branch (action-only VLA)', 68.3, 76.3, 22.0],
    ['No future-prediction loss (same 3.18B model)', 25.0, 60.9, 11.6]
  ], { oursIdx: 0, sepIdx: [3] });

  /* ---------- charts (paper Figs. 5 and 7) ---------- */
  const COL = { z: '#e0525c', gr: '#6c9fbd', fw: '#65aa94', psi: '#daa65c', pi: '#a78aba' };
  const NAME = { z: 'Z‑sight', gr: 'GR00T N1.7', fw: 'Fast‑WAM', psi: 'Ψ₀', pi: 'π₀.₅' };
  const NS = 'http://www.w3.org/2000/svg';
  const S = (tag, attrs, parent, text) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    if (parent) parent.append(n);
    return n;
  };
  const legend = (host, keys, extra = '') => {
    host.innerHTML = keys.map(k => `<span><i style="background:${COL[k]}"></i>${k === 'z' ? Z : NAME[k]}</span>`).join('') + extra;
  };
  const revealOnView = host => new IntersectionObserver((es, io) => es.forEach(e => {
    if (e.isIntersecting) { host.classList.add('in'); io.disconnect(); }
  }), { threshold: 0.3 }).observe(host);
  const yAxis = (svg, x0, x1, y, ticks) => ticks.forEach(t => {
    S('line', { x1: x0, x2: x1, y1: y(t), y2: y(t), class: t ? 'grid' : 'axis' }, svg);
    S('text', { x: x0 - 8, y: y(t) + 4, class: 'tick', 'text-anchor': 'end' }, svg, t);
  });

  // latency: horizontal bars, median ms per action chunk
  (() => {
    const host = $('#latencyBars'), max = 270;
    [['gr', 60.0, 'no foresight'], ['z', 109.5, 'online foresight'], ['pi', 120.5, 'no foresight'], ['psi', 149.7, 'no foresight'], ['fw', 155.9, 'foresight off at test time']]
      .forEach(([k, v, note], i) => {
        const row = el('div', 'hbar' + (k === 'z' ? ' ours' : ''));
        row.append(el('span', 'name', k === 'z' ? Z : NAME[k]));
        const track = el('div', 'track'), fill = el('i'); fill.style.background = COL[k]; fill.style.transitionDelay = i * 70 + 'ms';
        fill.dataset.w = v / max * 100; track.append(fill);
        const lab = el('span', 'lab', `<b>${v.toFixed(1)} ms</b> ${note}`); lab.style.left = `calc(${v / max * 100}% + 10px)`; lab.style.transitionDelay = i * 70 + 500 + 'ms';
        track.append(lab); row.append(track); host.append(row);
      });
    new IntersectionObserver((es, io) => es.forEach(e => {
      if (!e.isIntersecting) return;
      host.classList.add('in'); host.querySelectorAll('[data-w]').forEach(n => { n.style.width = n.dataset.w + '%'; }); io.disconnect();
    }), { threshold: 0.4 }).observe(host);
  })();

  // SIMPLE: [L0, L1, L2, Average] mean and std over three passes
  (() => {
    const host = $('#simpleChart'), keys = ['z', 'gr', 'fw', 'psi'];
    const mean = { z: [86.7, 85.8, 73.1, 81.9], gr: [78.1, 71.9, 66.9, 72.3], fw: [75.0, 71.4, 51.7, 66.0], psi: [72.2, 68.3, 56.9, 65.8] };
    const std = { z: [4.6, 3.0, 1.0, 2.5], gr: [0.5, 1.0, 1.9, 0.4], fw: [0.8, 2.7, 1.4, 0.6], psi: [2.1, 4.6, 2.1, 0.7] };
    const W = 520, H = 340, l = 44, r = 8, t = 16, b = 36;
    const svg = S('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'SIMPLE success rate by difficulty level for four methods' }, host);
    const y = v => t + (H - t - b) * (1 - v / 100);
    yAxis(svg, l, W - r, y, [0, 20, 40, 60, 80, 100]);
    S('text', { x: 12, y: (t + H - b) / 2, class: 'tick', 'text-anchor': 'middle', transform: `rotate(-90 12 ${(t + H - b) / 2})` }, svg, 'Success rate (%)');
    const gw = (W - l - r) / 4, bw = gw * 0.19;
    ['L0', 'L1', 'L2', 'Average'].forEach((lab, g) => {
      const cx = l + gw * (g + 0.5);
      S('text', { x: cx, y: H - 12, class: 'xlab' + (g === 3 ? ' strong' : ''), 'text-anchor': 'middle' }, svg, lab);
      keys.forEach((k, i) => {
        const v = mean[k][g], s = std[k][g], x = cx + (i - 2) * bw * 1.06 + bw * 0.03, d = g * 90 + i * 45;
        const bar = S('rect', { x, y: y(v), width: bw, height: y(0) - y(v), fill: COL[k], rx: 2, class: 'rise' }, svg);
        bar.style.transitionDelay = d + 'ms';
        S('title', {}, bar, `${NAME[k]}, ${lab}: ${v.toFixed(1)} ± ${s.toFixed(1)}`);
        const eb = S('g', { class: 'fade err' }, svg), mx = x + bw / 2;
        S('line', { x1: mx, x2: mx, y1: y(v - s), y2: y(v + s) }, eb);
        S('line', { x1: mx - 3, x2: mx + 3, y1: y(v + s), y2: y(v + s) }, eb);
        S('line', { x1: mx - 3, x2: mx + 3, y1: y(v - s), y2: y(v - s) }, eb);
        S('text', { x: mx, y: y(v + s) - 4, class: 'val sm fade' + (k === 'z' ? ' strong' : ''), 'text-anchor': 'middle' }, svg, v.toFixed(1));
      });
    });

    // radar, tasks clockwise from the top, columns: Z-sight, GR00T N1.7, Fast-WAM, Psi0
    const tasks = [
      ['Bend|Handover', 78.9, 83.3, 85.6, 66.7], ['BendPick|AndPlace', 72.2, 66.7, 40.0, 52.2], ['BendPick', 87.8, 85.6, 75.6, 72.2],
      ['CloseDoor', 98.9, 95.6, 97.8, 98.9], ['Handover', 94.4, 64.4, 94.4, 71.1], ['LocomotionPick|BetweenTables', 84.4, 53.3, 70.0, 73.3],
      ['PickAndPlace|AndHugContainer', 53.3, 37.8, 32.2, 38.9], ['OpenOven', 84.4, 83.3, 63.3, 67.8], ['OpenTrash|Can', 84.4, 76.7, 72.2, 48.9],
      ['OpenFaucet', 71.1, 58.9, 10.0, 53.3], ['PushOffice|Chair', 78.9, 70.0, 63.3, 68.9], ['XMove|Pick', 93.3, 92.2, 87.8, 77.8]
    ];
    const RW = 520, RH = 340, cx = 260, cy = 172, R = 118;
    const rs = S('svg', { viewBox: `0 0 ${RW} ${RH}`, role: 'img', 'aria-label': 'SIMPLE success rate on each of 12 tasks for four methods' }, host);
    const pt = (i, v) => { const a = -Math.PI / 2 + i * Math.PI / 6; return [cx + Math.cos(a) * R * v / 100, cy + Math.sin(a) * R * v / 100]; };
    [20, 40, 60, 80, 100].forEach(v => {
      S('circle', { cx, cy, r: R * v / 100, class: 'grid ring' }, rs);
      if (v < 100) S('text', { x: cx + R * v / 100, y: cy - 4, class: 'tick', 'text-anchor': 'middle' }, rs, v);
    });
    tasks.forEach((row, i) => {
      const [x, yy] = pt(i, 100); S('line', { x1: cx, y1: cy, x2: x, y2: yy, class: 'grid' }, rs);
      const [lx, ly] = pt(i, 111), c = Math.cos(-Math.PI / 2 + i * Math.PI / 6);
      const lines = row[0].split('|'), anchor = Math.abs(c) < 0.01 ? 'middle' : c > 0 ? 'start' : 'end';
      const base = ly + 4 - (lines.length - 1) * 6.5 + (i === 0 ? -6 : i === 6 ? 8 : 0);
      const tx = S('text', { x: lx, y: base, class: 'rlab', 'text-anchor': anchor }, rs);
      lines.forEach((ln, n) => S('tspan', { x: lx, dy: n ? 13 : 0 }, tx, ln));
    });
    ['psi', 'fw', 'gr', 'z'].forEach((k, n) => {
      const col = { z: 1, gr: 2, fw: 3, psi: 4 }[k];
      const p = S('polygon', {
        points: tasks.map((row, i) => pt(i, row[col]).map(q => q.toFixed(1)).join(',')).join(' '),
        fill: COL[k], 'fill-opacity': k === 'z' ? 0.13 : 0.03, stroke: COL[k], 'stroke-width': k === 'z' ? 2.4 : 1.4, 'stroke-linejoin': 'round', class: 'pop'
      }, rs);
      p.style.transformOrigin = `${cx}px ${cy}px`; p.style.transitionDelay = n * 140 + 'ms';
    });
    const tip = $('#tip'), hover = S('g', { class: 'hover' }, rs);
    const spoke = S('line', { x1: cx, y1: cy, class: 'spoke' }, hover);
    const marks = keys.map(k => S('circle', { r: 4, fill: COL[k], class: 'mark' }, hover));
    const hide = () => { hover.classList.remove('on'); tip.hidden = true; };
    tasks.forEach((row, i) => {
      const a0 = -Math.PI / 2 + (i - 0.5) * Math.PI / 6, a1 = a0 + Math.PI / 6, RR = R * 1.5;
      const w = S('path', { d: `M${cx},${cy} L${cx + Math.cos(a0) * RR},${cy + Math.sin(a0) * RR} A${RR},${RR} 0 0 1 ${cx + Math.cos(a1) * RR},${cy + Math.sin(a1) * RR} Z`, class: 'wedge', tabindex: 0, 'aria-label': `${row[0].replace('|', '')}: ` + keys.map((k, n) => `${NAME[k]} ${row[n + 1]}`).join(', ') }, rs);
      const show = ev => {
        const [ex, ey] = pt(i, 100); spoke.setAttribute('x2', ex); spoke.setAttribute('y2', ey);
        keys.forEach((k, n) => { const [mx, my] = pt(i, row[n + 1]); marks[n].setAttribute('cx', mx); marks[n].setAttribute('cy', my); });
        hover.classList.add('on');
        tip.innerHTML = `<b>${row[0].replace('|', '')}</b>` + keys.map((k, n) => [k, row[n + 1]]).sort((p, q) => q[1] - p[1])
          .map(([k, v]) => `<div class="row"><span><i style="background:${COL[k]}"></i>${k === 'z' ? Z : NAME[k]}</span><span>${v.toFixed(1)}</span></div>`).join('');
        tip.hidden = false;
        const box = rs.getBoundingClientRect(), sc = box.width / RW, tw = tip.offsetWidth, th = tip.offsetHeight;
        const hasPtr = ev && ev.clientX != null && ev.type !== 'focus';
        const px = hasPtr ? ev.clientX : box.left + ex * sc, py = hasPtr ? ev.clientY : box.top + ey * sc;
        tip.style.left = Math.max(8, Math.min(innerWidth - tw - 8, px + 16)) + 'px';
        tip.style.top = Math.max(8, Math.min(innerHeight - th - 8, py + 16)) + 'px';
      };
      w.addEventListener('pointerenter', show); w.addEventListener('pointermove', show); w.addEventListener('focus', show); w.addEventListener('click', show);
      w.addEventListener('pointerleave', hide); w.addEventListener('blur', hide);
    });
    addEventListener('scroll', hide, { passive: true });
    legend($('#simpleLegend'), keys);
    revealOnView(host);
  })();

  // Unitree G1: trial counts (out of 10) by number of completed stages
  (() => {
    const host = $('#g1Chart'), keys = ['z', 'gr', 'fw', 'psi', 'pi'];
    const counts = {
      Dog: { z: [0, 1, 9], fw: [3, 1, 6], pi: [3, 0, 7], gr: [1, 0, 9], psi: [2, 1, 7] },
      Puffs: { z: [2, 2, 6], fw: [0, 4, 6], pi: [2, 3, 5], gr: [4, 3, 3], psi: [3, 2, 5] },
      Chair: { z: [1, 0, 9], fw: [4, 0, 6], pi: [6, 0, 4], gr: [5, 2, 3], psi: [4, 0, 6] },
      Book: { z: [1, 3, 6], fw: [2, 3, 5], pi: [9, 1, 0], gr: [4, 5, 1], psi: [4, 3, 3] },
      Trash: { z: [0, 1, 1, 1, 7], fw: [2, 1, 2, 1, 4], pi: [9, 0, 1, 0, 0], gr: [2, 3, 2, 0, 3], psi: [2, 2, 4, 0, 2] },
      Fruit: { z: [1, 2, 0, 0, 7], fw: [4, 1, 0, 0, 5], pi: [9, 1, 0, 0, 0], gr: [4, 3, 0, 0, 3], psi: [4, 5, 0, 0, 1] }
    };
    const score = c => { const n = c.length - 1; return [c[n] * 10, c.reduce((s, k, i) => s + k * i / n, 0) * 10]; };
    const panels = Object.entries(counts).map(([task, m]) => [task, Object.fromEntries(keys.map(k => [k, score(m[k])]))]);
    panels.push(['Average', Object.fromEntries(keys.map(k => [k, [0, 1].map(q => panels.reduce((s, p) => s + p[1][k][q], 0) / 6)]))]);
    const W = 1040, H = 330, l = 44, r = 4, t = 16, b = 40;
    const svg = S('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Success rate and progress on six Unitree G1 tasks for five methods' }, host);
    const y = v => t + (H - t - b) * (1 - v / 100);
    yAxis(svg, l, W - r, y, [0, 20, 40, 60, 80, 100]);
    S('text', { x: 12, y: (t + H - b) / 2, class: 'tick', 'text-anchor': 'middle', transform: `rotate(-90 12 ${(t + H - b) / 2})` }, svg, 'Success / progress (%)');
    const pw = (W - l - r) / 7, pad = 9, bw = (pw - 2 * pad) / 5;
    panels.forEach(([task, m], g) => {
      const x0 = l + pw * g;
      S('text', { x: x0 + pw / 2, y: H - 14, class: 'xlab' + (g === 6 ? ' strong' : ''), 'text-anchor': 'middle' }, svg, task);
      keys.forEach((k, i) => {
        const [sr, prog] = m[k], x = x0 + pad + i * bw + 1.5, w = bw - 3, d = g * 70 + i * 35;
        if (prog > sr) {
          const pb = S('rect', { x, y: y(prog), width: w, height: y(0) - y(prog), fill: COL[k], 'fill-opacity': 0.24, stroke: COL[k], 'stroke-width': 1, rx: 2, class: 'rise' }, svg);
          pb.style.transitionDelay = d + 'ms';
        }
        const bar = S('rect', { x, y: y(sr), width: w, height: Math.max(0, y(0) - y(sr)), fill: COL[k], rx: 2, class: 'rise' }, svg);
        bar.style.transitionDelay = d + 'ms';
        S('title', {}, bar, `${NAME[k]}, ${task}: ${+sr.toFixed(1)}% success, ${+prog.toFixed(1)}% progress`);
        const inside = sr > 0;
        S('text', { x: x + w / 2, y: inside ? y(sr) + 13 : y(sr) - 4, class: 'val fade' + (inside ? ' on' : ''), 'text-anchor': 'middle' }, svg, +sr.toFixed(1));
      });
    });
    legend($('#g1Legend'), keys, '<span class="sep"></span><span><i class="solid"></i>Success rate</span><span><i class="light"></i>Progress</span>');
    revealOnView(host);
  })();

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

  function drawAct(t) {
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
