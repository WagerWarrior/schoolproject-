/* One Semester In: interactive front end. Data comes from data.js (21_export_web_data.py). */
(() => {
  'use strict';
  const D = window.PROJECT;
  if (!D) {
    document.body.insertAdjacentHTML('afterbegin',
      '<p style="padding:90px 24px;text-align:center">data.js is missing. Run <code>python 21_export_web_data.py</code> first.</p>');
    return;
  }
  const M = D.metrics;
  const MODEL = D.model;
  const CUTOFF = MODEL.cutoff;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const pct = v => (v * 100).toFixed(1) + '%';
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const easeOut = t => 1 - Math.pow(1 - t, 3);
  const easeInOut = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const C = { text: hex(css('--text')), drop: hex(css('--drop')), stay: hex(css('--stay')),
              flag: hex(css('--flag')), miss: hex(css('--miss')), faint: hex(css('--faint')) };
  const svgNS = 'http://www.w3.org/2000/svg';
  const svgEl = (tag, attrs = {}, parent) => {
    const el = document.createElementNS(svgNS, tag);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(el);
    return el;
  };

  /* ---------- Model: same math as the sklearn pipeline (checked by the export script) ---------- */
  function score(profile) {
    let z = MODEL.intercept;
    for (const [col, cats] of Object.entries(MODEL.categories)) {
      const i = cats.indexOf(profile[col]);
      if (i >= 0) z += MODEL.category_weights[col][i];
    }
    MODEL.numeric_columns.forEach((col, i) => {
      z += MODEL.numeric_weights[i] * (profile[col] - MODEL.numeric_mean[i]) / MODEL.numeric_scale[i];
    });
    MODEL.binary_columns.forEach((col, i) => { z += MODEL.binary_weights[i] * profile[col]; });
    return 1 / (1 + Math.exp(-z));
  }
  const selfCheck = Math.abs(score(D.alex.profile) - D.alex.score);
  console.info(`Alex score in browser ${score(D.alex.profile).toFixed(6)} vs pipeline ${D.alex.score.toFixed(6)} (diff ${selfCheck.toExponential(1)})`);

  /* ---------- Shared helpers ---------- */
  function onceVisible(el, fn, threshold = .25) {
    const io = new IntersectionObserver(entries => entries.forEach(e => {
      if (e.isIntersecting) { fn(e.target); io.unobserve(e.target); }
    }), { threshold });
    io.observe(el);
  }
  function countUp(el, to, { decimals = 0, suffix = '', dur = 1400, prefix = '' } = {}) {
    if (reduce) { el.textContent = prefix + to.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) + suffix; return; }
    const t0 = performance.now();
    const tick = now => {
      const t = clamp((now - t0) / dur, 0, 1);
      const v = to * easeOut(t);
      el.textContent = prefix + v.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) + suffix;
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  function segmented(root, onChange) {
    const pill = document.createElement('span');
    pill.className = 'pill';
    root.prepend(pill);
    const buttons = $$('button', root);
    const place = () => {
      const on = buttons.find(b => b.getAttribute('aria-checked') === 'true');
      pill.style.left = on.offsetLeft + 'px';
      pill.style.width = on.offsetWidth + 'px';
    };
    const select = (b, focus) => {
      buttons.forEach(x => { x.setAttribute('aria-checked', String(x === b)); x.tabIndex = x === b ? 0 : -1; });
      place();
      if (focus) b.focus();
      onChange(b.dataset);
    };
    buttons.forEach((b, i) => {
      b.tabIndex = b.getAttribute('aria-checked') === 'true' ? 0 : -1;
      b.addEventListener('click', () => select(b));
      b.addEventListener('keydown', e => {
        const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (d) { e.preventDefault(); select(buttons[(i + d + buttons.length) % buttons.length], true); }
      });
    });
    addEventListener('resize', place);
    document.fonts?.ready.then(place);
    requestAnimationFrame(place);
    return { set: v => select(buttons.find(b => Object.values(b.dataset).includes(String(v)))) };
  }
  function setRangeFill(input, color) {
    const p = (input.value - input.min) / ((input.max - input.min) || 1) * 100;
    input.style.setProperty('--p', p + '%');
    if (color) input.style.setProperty('--fill', color);
  }

  /* ---------- Page chrome: progress bar, nav highlight, reveals ---------- */
  const bar = $('.progress span');
  addEventListener('scroll', () => {
    const h = document.documentElement;
    bar.style.transform = `scaleX(${h.scrollTop / (h.scrollHeight - h.clientHeight)})`;
  }, { passive: true });
  const navLinks = $$('.topbar nav a');
  const navIO = new IntersectionObserver(entries => entries.forEach(e => {
    if (e.isIntersecting) navLinks.forEach(a => a.classList.toggle('is-current', a.getAttribute('href') === '#' + e.target.id));
  }), { rootMargin: '-45% 0px -50% 0px' });
  $$('main > section[id]').forEach(s => navIO.observe(s));
  $$('.section-head, .cards, .cutoff-panel, .versus, .importance, .callout, .lab, .limit-grid').forEach(el => {
    el.classList.add('reveal');
    onceVisible(el, t => t.classList.add('is-in'), .12);
  });
  $$('.lede [data-count]').forEach(el => countUp(el, +el.dataset.count, { dur: 1800 }));

  /* ---------- Hero: ambient field of 885 drifting students ---------- */
  (function hero() {
    const canvas = $('.hero-canvas');
    const ctx = canvas.getContext('2d');
    let W, H, dpr, dots = [], running = true, mouse = { x: -999, y: -999 };
    const N = 885;
    function resize() {
      dpr = Math.min(devicePixelRatio || 1, 2);
      W = canvas.clientWidth; H = canvas.clientHeight;
      canvas.width = W * dpr; canvas.height = H * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      dots = Array.from({ length: N }, (_, i) => {
        const kind = i < 284 ? 'drop' : 'stay';
        return { x: Math.random() * W, y: Math.random() * H, vx: (Math.random() - .5) * .25, vy: (Math.random() - .5) * .25,
                 r: 1.2 + Math.random() * 1.8, c: C[kind], a: .25 + Math.random() * .5, ph: Math.random() * 6.28, ox: 0, oy: 0 };
      });
    }
    function frame(t) {
      if (!running) return;
      ctx.clearRect(0, 0, W, H);
      for (const d of dots) {
        d.x += d.vx; d.y += d.vy;
        if (d.x < -10) d.x = W + 10; if (d.x > W + 10) d.x = -10;
        if (d.y < -10) d.y = H + 10; if (d.y > H + 10) d.y = -10;
        const dx = d.x - mouse.x, dy = d.y - mouse.y, dist = Math.hypot(dx, dy);
        const push = dist < 140 ? (140 - dist) / 140 : 0;
        d.ox += ((dx / (dist || 1)) * push * 36 - d.ox) * .08;
        d.oy += ((dy / (dist || 1)) * push * 36 - d.oy) * .08;
        const tw = .65 + .35 * Math.sin(t / 900 + d.ph);
        ctx.fillStyle = `rgba(${d.c},${d.a * tw})`;
        ctx.beginPath(); ctx.arc(d.x + d.ox, d.y + d.oy, d.r, 0, 6.283); ctx.fill();
      }
      requestAnimationFrame(frame);
    }
    resize();
    addEventListener('resize', resize);
    canvas.parentElement.addEventListener('pointermove', e => {
      const r = canvas.getBoundingClientRect(); mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
    });
    canvas.parentElement.addEventListener('pointerleave', () => { mouse = { x: -999, y: -999 }; });
    if (reduce) { running = true; frame(0); running = false; return; }
    new IntersectionObserver(([e]) => {
      const was = running; running = e.isIntersecting;
      if (running && !was) requestAnimationFrame(frame);
    }).observe(canvas);
    requestAnimationFrame(frame);
  })();

  /* ---------- Cohort: 885 dots become the confusion matrix ---------- */
  (function cohort() {
    const canvas = $('.cohort-canvas');
    const ctx = canvas.getContext('2d');
    const counts = { TP: M.true_positive, FN: M.false_negative, FP: M.false_positive, TN: M.true_negative };
    const groups = [];
    for (const g of ['TP', 'FN', 'FP', 'TN']) for (let i = 0; i < counts[g]; i++) groups.push(g);
    const N = groups.length;
    // Shuffle so the crowd mixes outcomes.
    const order = groups.map((_, i) => i).sort(() => Math.random() - .5);
    const dots = groups.map((g, i) => ({ g, rank: order[i], cur: null, from: null, to: null, delay: Math.random() * 380 }));
    let W, H, dpr, s, layouts = [], step = -1, t0 = 0, labels = [], labelAlpha = [];

    function block(rect, list, cols) {
      // Fill list of dots into rect as a grid starting at the given anchor corner.
      const out = new Map();
      cols = cols || Math.max(1, Math.floor(rect.w / s));
      list.forEach((d, i) => {
        const c = i % cols, r = Math.floor(i / cols);
        const x = rect.align === 'right' ? rect.x + rect.w - (c + .5) * s : rect.x + (c + .5) * s;
        const y = rect.valign === 'bottom' ? rect.y + rect.h - (r + .5) * s : rect.y + (r + .5) * s;
        out.set(d, { x, y });
      });
      return out;
    }
    function compute() {
      dpr = Math.min(devicePixelRatio || 1, 2);
      W = canvas.clientWidth; H = canvas.clientHeight;
      canvas.width = W * dpr; canvas.height = H * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const small = W < 520;
      const padL = small ? 26 : 92, padT = small ? 44 : 58, gap = small ? 26 : 34;
      const qw = (W - padL - gap - 8) / 2, qh = (H - padT - gap - 8) / 2;
      // Uniform dot spacing so area stays proportional to count; largest block (TN) must fit.
      s = Math.sqrt(qw * qh / counts.TN);
      while (Math.ceil(counts.TN / Math.floor(qw / s)) * s > qh) s *= .97;
      const r = Math.max(1.6, s * .34);
      const by = g => dots.filter(d => d.g === g);
      const tp = by('TP'), fn = by('FN'), fp = by('FP'), tn = by('TN');
      const dropDots = [...tp, ...fn], otherDots = [...fp, ...tn];

      // Step 0: sunflower crowd.
      const R = Math.min(W, H) * .44, cx = W / 2, cy = H / 2 + 10;
      const L0 = new Map();
      dots.forEach(d => {
        const k = d.rank + .5, rad = R * Math.sqrt(k / N), th = k * 2.39996;
        L0.set(d, { x: cx + rad * Math.cos(th), y: cy + rad * Math.sin(th) });
      });
      // Step 1: actual outcome, two blocks.
      const bw = (W - gap) / 2;
      const tallest = Math.ceil(otherDots.length / Math.max(1, Math.floor(bw / s))) * s;
      const top1 = Math.max(padT, (H - tallest) / 2);
      const L1 = new Map([...block({ x: 0, y: top1, w: bw, h: H - top1 }, dropDots),
                          ...block({ x: bw + gap, y: top1, w: bw, h: H - top1 }, otherDots)]);
      // Steps 2-4: 2x2 matrix. Rows: actual dropout / other. Columns: flagged / not flagged.
      const x0 = padL, x1 = padL + qw + gap, y0 = padT, y1 = padT + qh + gap;
      const qcols = Math.floor(qw / s);
      const L2 = new Map([
        ...block({ x: x0, y: y0, w: qw, h: qh, align: 'right', valign: 'bottom' }, tp, qcols),
        ...block({ x: x1, y: y0, w: qw, h: qh, valign: 'bottom' }, fn, qcols),
        ...block({ x: x0, y: y1, w: qw, h: qh, align: 'right' }, fp, qcols),
        ...block({ x: x1, y: y1, w: qw, h: qh }, tn, qcols),
      ]);
      const look = (pos, step) => d => {
        const p = pos.get(d);
        let col = C.text, a = .8, ring = 0, hollow = 0;
        const isDrop = d.g === 'TP' || d.g === 'FN', flagged = d.g === 'TP' || d.g === 'FP';
        if (step === 0) { col = C.text; a = .55; }
        if (step === 1) { col = isDrop ? C.drop : C.stay; a = isDrop ? .95 : .55; }
        if (step >= 2) { col = isDrop ? C.drop : C.stay; a = isDrop ? .95 : .55; ring = flagged ? 1 : 0; }
        if (step === 3) {
          if (!isDrop) a = .12, ring = flagged ? .15 : 0;
          if (d.g === 'FN') { hollow = 1; col = C.miss; }
        }
        if (step === 4) {
          if (!flagged) a = .14, hollow = d.g === 'FN' ? 1 : 0, col = d.g === 'FN' ? C.miss : col;
          if (d.g === 'FP') { col = C.flag; a = .95; }
        }
        return { x: p.x, y: p.y, r, col, a, ring, hollow };
      };
      layouts = [L0, L1, L2, L2, L2].map((pos, i) => new Map(dots.map(d => [d, look(pos, i)(d)])));

      // Labels: [text, count, x, y, align, color, steps]
      const lab = (text, n, x, y, align, color, steps, size = 13) => ({ text, n, x, y, align, color, steps, size });
      const midL = x0 + qw / 2, midR = x1 + qw / 2;
      const box = list => {
        const ys = list.map(d => L2.get(d).y);
        return { top: Math.min(...ys) - s / 2, bottom: Math.max(...ys) + s / 2 };
      };
      const bTP = box(tp), bFN = box(fn), bFP = box(fp), bTN = box(tn);
      const above = b => Math.max(y0 + 36, (y0 + b.top) / 2);
      const below = b => Math.min(y1 + qh - 34, (b.bottom + y1 + qh) / 2);
      labels = [
        lab('Actual dropout', counts.TP + counts.FN, bw / 2, top1 - 18, 'center', C.drop, [1]),
        lab('Enrolled or graduated', counts.FP + counts.TN, bw + gap + bw / 2, top1 - 18, 'center', C.stay, [1]),
        lab('Flagged', null, midL, padT - 22, 'center', C.flag, [2, 3, 4]),
        lab('Not flagged', null, midR, padT - 22, 'center', C.text, [2, 3, 4]),
        ...(small ? [
          { ...lab('Actual dropout', null, 10, y0 + qh / 2, 'center', C.drop, [2, 3, 4], 11), rot: true },
          { ...lab('Actual other', null, 10, y1 + qh / 2, 'center', C.stay, [2, 3, 4], 11), rot: true },
        ] : [
          lab('Actual', null, padL - 14, y0 + qh / 2 - 8, 'right', C.drop, [2, 3, 4]),
          lab('dropout', null, padL - 14, y0 + qh / 2 + 8, 'right', C.drop, [2, 3, 4]),
          lab('Actual', null, padL - 14, y1 + qh / 2 - 8, 'right', C.stay, [2, 3, 4]),
          lab('other', null, padL - 14, y1 + qh / 2 + 8, 'right', C.stay, [2, 3, 4]),
        ]),
        lab('Caught', counts.TP, midL, above(bTP), 'center', C.drop, [3, 4], 15),
        lab('Missed', counts.FN, midR, above(bFN), 'center', C.miss, [3], 15),
        lab('False alarm', counts.FP, midL, below(bFP), 'center', C.flag, [4], 15),
        lab('Correctly not flagged', counts.TN, midR, (bTN.top + bTN.bottom) / 2, 'center', C.stay, [4], 15),
      ];
      labelAlpha = labels.map((l, i) => labelAlpha[i] || 0);
      if (step >= 0) dots.forEach(d => { d.cur = { ...layouts[step].get(d) }; d.from = d.cur; d.to = d.cur; });
    }
    function go(next) {
      if (next === step) return;
      step = next;
      t0 = performance.now();
      dots.forEach(d => { d.from = d.cur ? { ...d.cur } : { ...layouts[step].get(d) }; d.to = layouts[step].get(d); });
      kick();
    }
    let animating = false;
    function kick() { if (!animating) { animating = true; requestAnimationFrame(draw); } }
    const mix = (a, b, t) => a + (b - a) * t;
    const mixC = (a, b, t) => [0, 1, 2].map(i => Math.round(mix(a[i], b[i], t)));
    function draw(now) {
      ctx.clearRect(0, 0, W, H);
      let busy = false;
      const ringC = C.flag.join(',');
      for (const d of dots) {
        const t = reduce ? 1 : clamp((now - t0 - d.delay) / 1100, 0, 1);
        if (t < 1) busy = true;
        const e = easeInOut(t), f = d.from, g = d.to;
        const c = { x: mix(f.x, g.x, e), y: mix(f.y, g.y, e), r: mix(f.r, g.r, e), a: mix(f.a, g.a, e),
                    ring: mix(f.ring, g.ring, e), hollow: mix(f.hollow, g.hollow, e), col: mixC(f.col, g.col, e) };
        d.cur = c;
        // Small arc in flight so dots swoop rather than slide.
        const lift = Math.sin(e * Math.PI) * 18 * ((d.rank % 7) / 7 - .5);
        const x = c.x + lift, y = c.y - lift * .6;
        if (c.hollow < 1) {
          ctx.fillStyle = `rgba(${c.col},${c.a * (1 - c.hollow)})`;
          ctx.beginPath(); ctx.arc(x, y, c.r, 0, 6.283); ctx.fill();
        }
        if (c.hollow > 0) {
          ctx.strokeStyle = `rgba(${c.col},${c.hollow * Math.min(.9, c.a + .1)})`; ctx.lineWidth = 1.2;
          ctx.beginPath(); ctx.arc(x, y, c.r * .85, 0, 6.283); ctx.stroke();
        }
        if (c.ring > .02) {
          ctx.strokeStyle = `rgba(${ringC},${c.ring * .9})`; ctx.lineWidth = 1.1;
          ctx.beginPath(); ctx.arc(x, y, c.r + 1.3, 0, 6.283); ctx.stroke();
        }
      }
      labels.forEach((l, i) => {
        const target = l.steps.includes(step) ? 1 : 0;
        labelAlpha[i] += (target - labelAlpha[i]) * (reduce ? 1 : .12);
        if (Math.abs(target - labelAlpha[i]) > .01) busy = true;
        const a = labelAlpha[i];
        if (a < .01) return;
        ctx.textAlign = l.align;
        ctx.textBaseline = 'middle';
        if (l.n != null && l.steps.some(x => x >= 3)) {
          // Big count on a dark plate for legibility over dots.
          const big = W < 520 ? l.size * 1.9 : l.size * 2.4;
          ctx.font = `500 ${big}px Fraunces, Georgia, serif`;
          const w = Math.max(ctx.measureText(String(l.n)).width, 80) + 28;
          ctx.fillStyle = `rgba(11,16,25,${.82 * a})`;
          roundRect(l.x - w / 2, l.y - 34, w, 66, 12); ctx.fill();
          ctx.fillStyle = `rgba(${l.color},${a})`;
          ctx.fillText(String(l.n), l.x, l.y - 8);
          ctx.font = `500 11px "Geist Mono", monospace`;
          ctx.fillStyle = `rgba(${C.text},${.75 * a})`;
          ctx.fillText(l.text.toUpperCase(), l.x, l.y + 20);
        } else if (l.rot) {
          ctx.save(); ctx.translate(l.x, l.y); ctx.rotate(-Math.PI / 2);
          ctx.font = `500 ${l.size}px Geist, system-ui, sans-serif`;
          ctx.fillStyle = `rgba(${l.color},${a})`;
          ctx.fillText(l.text, 0, 0);
          ctx.restore();
        } else {
          ctx.font = `500 ${l.size}px Geist, system-ui, sans-serif`;
          ctx.fillStyle = `rgba(${l.color},${a})`;
          ctx.fillText(l.n != null ? `${l.text} · ${l.n}` : l.text, l.x, l.y);
        }
      });
      if (busy) requestAnimationFrame(draw); else animating = false;
    }
    function roundRect(x, y, w, h, r) {
      ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
      ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
    }
    compute();
    go(0);
    let resizeTimer;
    addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { compute(); kick(); }, 120); });
    document.fonts?.ready.then(kick);
    const steps = $$('.step');
    const io = new IntersectionObserver(entries => entries.forEach(e => {
      if (e.isIntersecting) {
        steps.forEach(s => s.classList.toggle('is-active', s === e.target));
        go(+e.target.dataset.step);
      }
    }), { rootMargin: '-45% 0px -45% 0px' });
    steps.forEach(s => io.observe(s));
    steps[0].classList.add('is-active');
  })();

  /* ---------- Scorecard ---------- */
  (function scorecard() {
    const tp = M.true_positive, fn = M.false_negative, fp = M.false_positive, tn = M.true_negative;
    const cards = [
      { label: 'Recall', v: M.recall, color: C.drop, q: 'Of the actual dropouts, how many did we catch?',
        f: `${tp} ÷ ${tp + fn} = ${pct(M.recall)}` },
      { label: 'Precision', v: M.precision, color: C.flag, q: 'Of the students we flagged, how many had a dropout outcome?',
        f: `${tp} ÷ ${tp + fp} = ${pct(M.precision)}` },
      { label: 'F1', v: M.F1, color: C.text, q: 'One number that balances precision and recall.',
        f: `2·P·R ÷ (P + R) = ${M.F1.toFixed(3)}`, dec: true },
      { label: 'Accuracy', v: M.accuracy, color: C.stay, q: 'Of all 885 test students, how many were classified correctly?',
        f: `(${tp} + ${tn}) ÷ ${tp + fn + fp + tn} = ${pct(M.accuracy)}` },
    ];
    const root = $('#metric-cards');
    cards.forEach(c => {
      const b = document.createElement('button');
      b.className = 'card';
      b.setAttribute('aria-label', `${c.label}: ${c.dec ? c.v.toFixed(3) : pct(c.v)}. ${c.q} ${c.f}`);
      b.innerHTML = `<div class="card-inner">
        <div class="card-face front">
          <svg class="card-ring" viewBox="0 0 120 120"><circle class="track" cx="60" cy="60" r="48"/>
            <circle class="arc" cx="60" cy="60" r="48" pathLength="1" style="stroke:rgb(${c.color})"/></svg>
          <span class="card-label">${c.label}</span>
          <span class="card-value">0</span>
          <span class="card-hint">Tap to see the math ↻</span>
        </div>
        <div class="card-face back">
          <span class="card-label">${c.label}</span>
          <h3>${c.q}</h3>
          <p class="formula">${c.f}</p>
        </div></div>`;
      b.addEventListener('click', () => b.classList.toggle('is-flipped'));
      root.appendChild(b);
      onceVisible(b, () => {
        $('.arc', b).style.strokeDashoffset = 1 - c.v;
        c.dec ? countUp($('.card-value', b), c.v, { decimals: 3 }) : countUp($('.card-value', b), c.v * 100, { decimals: 1, suffix: '%' });
      }, .4);
    });
    $('#mini-metrics').innerHTML = [
      ['ROC-AUC', M.ROC_AUC.toFixed(3)], ['Average precision', M.average_precision.toFixed(3)],
      ['PR-AUC (trapezoidal)', M.PR_AUC_trapezoidal.toFixed(3)], ['False-alarm rate', pct(M.false_positive_rate)],
    ].map(([k, v]) => `<span>${k}<b>${v}</b></span>`).join('');
  })();

  /* ---------- Cutoff explorer ---------- */
  (function cutoffExplorer() {
    const cutoffs = [.3, .4, .5, .6];
    const rows = [['recall', 'Recall', '--drop'], ['precision', 'Precision', '--flag'], ['F1', 'F1', '--text'], ['accuracy', 'Accuracy', '--stay']];
    const barsEl = $('#cutoff-bars');
    barsEl.innerHTML = rows.map(([k, name, col]) => `<div class="bar-row" data-k="${k}"><span class="name">${name}</span>
      <span class="bar-track"><span class="bar-fill" style="background:var(${col});transform:scaleX(0)"></span></span>
      <span class="val">0</span></div>`).join('');
    const waffle = $('#waffle');
    waffle.innerHTML = '<i></i>'.repeat(100);
    const cells = $$('i', waffle);
    const range = $('#cutoff-range');
    let version = 'B', shown = false;
    const bestF1 = v => Math.max(...D.cutoffs.filter(r => r.version === v).map(r => r.F1));
    function render() {
      const k = cutoffs[+range.value];
      const row = D.cutoffs.find(r => r.version === version && Math.abs(r.cutoff - k) < 1e-9);
      $('#cutoff-out').textContent = k.toFixed(1);
      setRangeFill(range, css('--flag'));
      if (!shown) return;
      rows.forEach(([key]) => {
        const el = $(`.bar-row[data-k="${key}"]`, barsEl);
        $('.bar-fill', el).style.transform = `scaleX(${row[key]})`;
        $('.val', el).textContent = row[key].toFixed(3);
      });
      const caught = Math.round(row.recall * 100);
      cells.forEach((c, i) => {
        c.style.transitionDelay = reduce ? '0ms' : `${Math.abs(i - caught) * 6}ms`;
        c.classList.toggle('on', i < caught);
      });
      $('#waffle-n').textContent = caught;
      const note = $('#chosen-note');
      if (version === 'B' && k === CUTOFF) note.innerHTML = '<b>Our choice.</b> Highest mean validation F1 for B, catching more dropouts at the cost of more false alarms.';
      else if (row.F1 === bestF1(version)) note.innerHTML = `Highest F1 for ${version} among these cutoffs. Model A uses enrollment information only.`;
      else note.innerHTML = `F1 is <b style="color:var(--text)">${(row.F1 - bestF1(version)).toFixed(3)}</b> below the best cutoff for ${version}.`;
    }
    range.addEventListener('input', render);
    segmented($('#cutoff-version'), ds => { version = ds.v; render(); });
    onceVisible($('.cutoff-panel'), () => { shown = true; render(); }, .3);
    render();
  })();

  /* ---------- A vs B ---------- */
  (function versus() {
    const get = name => D.comparison.find(r => r.model === name);
    const pairs = [['Logistic', 'Logistic regression'], ['Tree', 'Decision tree'], ['Forest', 'Random forest']];
    const root = $('#versus-chart');
    const base = get('Baseline');
    root.innerHTML = pairs.map(([key, full]) => `<div class="pair" data-key="${key}">
        <div class="pair-name">${key}<small>${full}</small></div>
        <div class="pair-bars">
          <div class="vbar a"><span class="tag">A</span><span class="bar-track"><span class="bar-fill" style="transform:scaleX(0)"></span></span><span class="val">0</span></div>
          <div class="vbar b"><span class="tag">B</span><span class="bar-track"><span class="bar-fill" style="transform:scaleX(0)"></span></span><span class="val">0</span></div>
          <span class="delta"></span>
        </div></div>`).join('') + (base ? `<div class="pair baseline"><div class="pair-name">Baseline<small>Always the majority class</small></div>
        <div class="pair-bars"><div class="vbar a"><span class="tag">–</span><span class="bar-track"><span class="bar-fill" style="transform:scaleX(0)"></span></span><span class="val">0</span></div></div></div>` : '');
    let metric = 'F1', shown = false;
    function render() {
      if (!shown) return;
      $$('.pair', root).forEach((el, i) => {
        const vals = el.classList.contains('baseline') ? [base[metric]]
          : [get(el.dataset.key + ' A')[metric], get(el.dataset.key + ' B')[metric]];
        $$('.vbar', el).forEach((vb, j) => {
          const fill = $('.bar-fill', vb);
          fill.style.transitionDelay = reduce ? '0ms' : `${i * 70 + j * 90}ms`;
          fill.style.transform = `scaleX(${vals[j]})`;
          $('.val', vb).textContent = vals[j].toFixed(3);
        });
        const delta = $('.delta', el);
        if (delta) {
          const d = vals[1] - vals[0];
          delta.textContent = `${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(3)} with semester one`;
          delta.style.color = d >= 0 ? 'var(--stay)' : 'var(--miss)';
        }
      });
    }
    segmented($('#versus-metric'), ds => { metric = ds.m; render(); });
    onceVisible(root, () => { shown = true; root.classList.add('is-in'); render(); }, .25);
  })();

  /* ---------- What mattered ---------- */
  const FRIENDLY = {
    'Curricular units 1st sem (approved)': 'Courses passed', 'Curricular units 1st sem (enrolled)': 'Courses enrolled',
    'Curricular units 1st sem (credited)': 'Courses credited', 'Curricular units 1st sem (grade)': 'Average grade',
    'Curricular units 1st sem (evaluations)': 'Assessment attempts', 'Curricular units 1st sem (without evaluations)': 'Courses without assessments',
    'Course': 'Degree program', 'Application mode': 'Admission route', 'Age at enrollment': 'Age at enrollment',
    "Mother's qualification": "Mother's education", "Father's qualification": "Father's education",
    "Mother's occupation": "Mother's occupation", "Father's occupation": "Father's occupation",
    'Daytime/evening attendance': 'Daytime / evening', 'Previous qualification': 'Previous education',
    'Application order': 'Application preference order', 'Displaced': 'Studying away from home',
  };
  (function importance() {
    const rows = D.importance;
    const max = Math.max(...rows.map(r => r.mean + r.std));
    const root = $('#importance');
    root.innerHTML = rows.map((r, i) => {
      const sem = r.column.startsWith('Curricular');
      const lo = Math.max(0, r.mean - r.std) / max * 100, hi = (r.mean + r.std) / max * 100;
      return `<div class="imp-row ${sem ? 'semester' : ''} ${i === 0 ? 'top' : ''}" title="${r.column}">
        <span class="name">${FRIENDLY[r.column] || r.column}<span class="kind">${sem ? 'semester 1' : 'enrollment'}</span></span>
        <span class="bar-track"><span class="bar-fill" style="width:${Math.max(0, r.mean) / max * 100}%;transform:scaleX(0)"></span>
          <span class="whisker" style="left:${lo}%;width:${Math.max(0, hi - lo)}%"></span></span>
        <span class="val">${r.mean.toFixed(4)}</span></div>`;
    }).join('');
    const els = $$('.imp-row', root);
    let n = 6, shown = false;
    function render() {
      els.forEach((el, i) => {
        el.classList.toggle('hidden', i >= n);
        const fill = $('.bar-fill', el);
        fill.style.transition = reduce ? 'none' : `transform .9s ${i * 60}ms var(--ease)`;
        fill.style.transform = shown && i < n ? 'scaleX(1)' : 'scaleX(0)';
      });
    }
    segmented($('#importance-count'), ds => { n = +ds.n; render(); });
    onceVisible(root, () => { shown = true; render(); }, .2);
    render();
    onceVisible($('.callout-num'), el => countUp(el, +el.dataset.countDec, { decimals: 3 }), .6);
  })();

  /* ---------- Alex: live model playground ---------- */
  (function alexLab() {
    const P = 'Curricular units 1st sem ';
    const ENROLLED = P + '(enrolled)', PASSED = P + '(approved)';
    const base = { ...D.alex.profile };          // Alex's example values (never modified)
    const profile = { ...base };                 // the answers currently in use
    const presets = {
      rough: { [ENROLLED]: 6, [P + '(evaluations)']: 9, [PASSED]: 1, [P + '(grade)']: 10 },
      strong: { [ENROLLED]: 6, [P + '(evaluations)']: 6, [PASSED]: 6, [P + '(grade)']: 14.5 },
    };
    const PRESET_NAMES = { rough: 'Rough first semester', strong: 'Strong start' };

    /* Field definitions. `cap: true` means the value can't be more than courses enrolled. */
    const NUMBER_FIELDS = {
      semester: [
        { col: ENROLLED, label: 'Courses enrolled', min: 0, max: 20, step: 1,
          help: 'How many courses the student signed up for in the first semester.', eg: 'Alex took 6 courses.' },
        { col: PASSED, label: 'Courses passed', min: 0, max: 20, step: 1, key: true, cap: true,
          help: 'How many of those courses the student passed. Can’t be more than courses enrolled.', eg: 'Alex passed 4 of 6.' },
        { col: P + '(grade)', label: 'Average grade', min: 0, max: 20, step: 0.1, decimal: true,
          help: 'Average first-semester grade on a 0–20 scale (20 is the highest). Decimals like 12.5 are fine.', eg: 'Alex averaged 12.0.' },
        { col: P + '(evaluations)', label: 'Assessment attempts', min: 0, max: 40, step: 1,
          help: 'Total exams or assessments the student sat. A course can have more than one, so this can be higher than courses enrolled.', eg: 'Alex sat 6.' },
        { col: P + '(credited)', label: 'Courses credited', min: 0, max: 20, step: 1, cap: true,
          help: 'Courses counted from earlier study, so the student didn’t have to take them again.', eg: 'Alex has 0.' },
        { col: P + '(without evaluations)', label: 'Courses without assessments', min: 0, max: 20, step: 1, cap: true,
          help: 'Enrolled courses where the student never sat any assessment.', eg: 'Alex has 0.' },
      ],
      enrollment: [
        { col: 'Age at enrollment', label: 'Age at enrollment', min: 17, max: 70, step: 1,
          help: 'The student’s age when they first enrolled.', eg: 'Alex was 20.' },
        { col: 'Application order', label: 'Application preference order', min: 0, max: 9, step: 1,
          help: 'Where this program was on the student’s application list. 1 is first choice. Order 0 has a documented ambiguity in the source data.', eg: 'Alex’s first choice (1).' },
      ],
    };
    const SELECT_FIELDS = {
      enrollment: [
        { col: 'Course', label: 'Degree program', help: 'The program the student enrolled in.' },
        { col: 'Application mode', label: 'Admission route', help: 'How the student applied and was admitted.' },
        { col: 'Previous qualification', label: 'Previous education', help: 'The student’s schooling before enrolling.' },
      ],
      family: [
        { col: "Mother's qualification", label: 'Mother’s education', help: 'Highest schooling of the student’s mother.' },
        { col: "Father's qualification", label: 'Father’s education', help: 'Highest schooling of the student’s father.' },
        { col: "Mother's occupation", label: 'Mother’s occupation', help: 'The mother’s type of work.' },
        { col: "Father's occupation", label: 'Father’s occupation', help: 'The father’s type of work.' },
      ],
    };
    const ALL_NUMBERS = [...NUMBER_FIELDS.semester, ...NUMBER_FIELDS.enrollment];
    const LABEL = {};                 // column -> friendly label, used in messages
    const ui = {};                    // column -> { el, badge, ... } for re-rendering
    const idFor = col => 'f-' + col.replace(/\W+/g, '-').toLowerCase();
    const fmt = (f, v) => f && f.decimal && Number.isInteger(+v * 10) ? (+v).toFixed(1) : String(v);
    const shown = col => {            // how a value is written in messages and badges
      const f = ALL_NUMBERS.find(x => x.col === col);
      if (col === 'Daytime/evening attendance') return profile[col] ? 'Daytime' : 'Evening';
      if (col === 'Displaced') return profile[col] ? 'Yes' : 'No';
      return f ? fmt(f, profile[col]) : profile[col];
    };
    const exampleText = col => {
      const v = base[col], f = ALL_NUMBERS.find(x => x.col === col);
      if (col === 'Daytime/evening attendance') return v ? 'Daytime' : 'Evening';
      if (col === 'Displaced') return v ? 'Yes' : 'No';
      return f ? fmt(f, v) : v;
    };

    // Shared wrapper: label, "Alex's example" badge, the control(s), help text.
    function fieldShell(col, label, helpHtml, controlHtml, extraClass = '') {
      const id = idFor(col);
      LABEL[col] = label;
      const wrap = document.createElement('div');
      wrap.className = 'field ' + extraClass;
      wrap.dataset.col = col;
      wrap.innerHTML = `<div class="field-top"><label id="${id}-label" for="${id}">${label}</label><span class="badge" id="${id}-badge"></span></div>
        ${controlHtml}
        <p class="help" id="${id}-help">${helpHtml}</p>
        <p class="field-error" id="${id}-error" hidden></p>`;
      ui[col] = { el: wrap, badge: $('.badge', wrap), error: $('.field-error', wrap) };
      return wrap;
    }

    /* Number fields: a slider and a typing box that always show the same value. */
    function buildNumber(f, root) {
      const id = idFor(f.col);
      const wrap = fieldShell(f.col, f.label, `${f.help} <span class="eg">Example: ${f.eg}</span>`,
        `<div class="field-inputs">
          <input type="range" id="${id}" min="${f.min}" max="${f.max}" step="${f.step}" aria-describedby="${id}-help">
          <input type="text" class="num" id="${id}-num" inputmode="${f.decimal ? 'decimal' : 'numeric'}" autocomplete="off"
            aria-labelledby="${id}-label" aria-describedby="${id}-help ${id}-error" title="Type an exact number">
        </div>`, f.key ? 'key' : '');
      root.appendChild(wrap);
      const range = $('input[type=range]', wrap), box = $('.num', wrap);
      Object.assign(ui[f.col], { range, box, f });
      range.addEventListener('input', () => setValue(f.col, +range.value, { from: 'slider' }));
      box.addEventListener('input', () => typed(f, false));
      box.addEventListener('change', () => typed(f, true));          // Enter or leaving the box
      box.addEventListener('blur', () => restoreIfInvalid(f));
      box.addEventListener('keydown', e => {                          // arrow keys step like a slider
        const d = { ArrowUp: 1, ArrowDown: -1 }[e.key];
        if (!d) return;
        e.preventDefault();
        const max = f.cap ? Math.min(f.max, profile[ENROLLED]) : f.max;
        const next = clamp(Math.round((profile[f.col] + d * f.step) * 10) / 10, f.min, max);
        setValue(f.col, next, { from: 'typed' });
      });
    }

    /* Check a typed value. Invalid input never changes the answer in use; we say why instead. */
    function check(f, raw) {
      const text = raw.trim();
      const range = `${f.min} to ${f.max}`;
      if (text === '') return { error: `Type a number from ${range}.` };
      const ok = f.decimal ? /^\d+(\.\d*)?$/.test(text) : /^\d+$/.test(text);   // \"12.\" is fine mid-typing
      if (!ok) return { error: f.decimal ? `Use a number from ${range}, like 12 or 12.5.` : `Use a whole number from ${range} (no letters or decimals).` };
      const v = Number(text);
      if (v < f.min || v > f.max) return { error: `${f.label} must be from ${range}.` };
      if (f.cap && v > profile[ENROLLED]) return { error: `${f.label} can’t be more than courses enrolled (${profile[ENROLLED]}). Raise courses enrolled first if you need more.` };
      return { value: v };
    }
    function typed(f, committed) {
      const { box } = ui[f.col];
      const r = check(f, box.value);
      if (r.error) return showError(f.col, `${r.error} The score is still using ${shown(f.col)}.`);
      clearError(f.col);
      // While still typing, don't apply an enrolled value that would lower other answers
      // (typing "12" passes through "1"). Apply it once the user presses Enter or leaves the box.
      if (f.col === ENROLLED && !committed && capsAffected(r.value).length) {
        return showError(f.col, `Press Enter or click away to use ${r.value}. This will also lower ${capsAffected(r.value).map(c => LABEL[c].toLowerCase()).join(' and ')} to ${r.value}.`, true);
      }
      if (r.value !== profile[f.col]) setValue(f.col, r.value, { from: 'typed' });
    }
    function restoreIfInvalid(f) {
      const { box } = ui[f.col];
      if (check(f, box.value).error) {
        showError(f.col, `“${box.value.trim() || 'blank'}” wasn’t used, so ${f.label.toLowerCase()} is still ${shown(f.col)}.`);
        box.value = shown(f.col);
      }
    }
    function showError(col, msg, soft = false) {
      const u = ui[col];
      u.error.textContent = msg; u.error.hidden = false;
      u.error.classList.toggle('soft', soft);
      if (u.box) u.box.setAttribute('aria-invalid', String(!soft));
    }
    function clearError(col) {
      const u = ui[col];
      if (!u.error.hidden) { u.error.hidden = true; u.error.textContent = ''; }
      if (u.box) u.box.removeAttribute('aria-invalid');
    }
    const capped = ALL_NUMBERS.filter(f => f.cap).map(f => f.col);
    const capsAffected = enrolled => capped.filter(c => profile[c] > enrolled);

    /* Menus (dropdowns). */
    function buildSelect(f, root) {
      const id = idFor(f.col);
      const options = MODEL.categories[f.col].map(c => `<option>${c.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</option>`).join('');
      root.appendChild(fieldShell(f.col, f.label, `${f.help} <span class="eg">Example: Alex’s is “${base[f.col]}”.</span>`,
        `<select id="${id}" aria-describedby="${id}-help">${options}</select>`, 'select-field'));
      const sel = $('select', ui[f.col].el);
      ui[f.col].select = sel;
      sel.addEventListener('change', () => setValue(f.col, sel.value, { from: 'menu' }));
    }

    /* Attendance (Daytime/Evening) and "studying away from home" switch. */
    function buildToggles(root) {
      const att = fieldShell('Daytime/evening attendance', 'Attendance',
        'Whether the student mainly attends daytime or evening classes. <span class="eg">Example: Alex studies in the daytime.</span>',
        `<div class="segmented" role="radiogroup" aria-labelledby="${idFor('Daytime/evening attendance')}-label" id="attendance">
          <button type="button" role="radio" aria-checked="true" data-val="1">Daytime</button>
          <button type="button" role="radio" aria-checked="false" data-val="0">Evening</button></div>`, 'toggle-field');
      root.appendChild(att);
      ui['Daytime/evening attendance'].seg = segmented($('#attendance', att), ds => {
        if (+ds.val !== profile['Daytime/evening attendance']) setValue('Daytime/evening attendance', +ds.val, { from: 'menu' });
      });
      const dispId = idFor('Displaced');
      const disp = fieldShell('Displaced', 'Studying away from home',
        'Turn on if the student moved away from their usual home to study. <span class="eg">Example: Alex did not (off).</span>',
        `<label class="switch"><input type="checkbox" id="${dispId}" aria-describedby="${dispId}-help"><span class="switch-track" aria-hidden="true"></span><span class="switch-text">No</span></label>`, 'toggle-field');
      root.appendChild(disp);
      const box = $('input', disp);
      ui.Displaced.check = box;
      box.addEventListener('change', () => setValue('Displaced', box.checked ? 1 : 0, { from: 'menu' }));
    }

    NUMBER_FIELDS.semester.forEach(f => buildNumber(f, $('#semester-fields')));
    NUMBER_FIELDS.enrollment.forEach(f => buildNumber(f, $('#enrollment-fields')));
    buildToggles($('#enrollment-fields'));
    SELECT_FIELDS.enrollment.forEach(f => buildSelect(f, $('#enrollment-fields')));
    SELECT_FIELDS.family.forEach(f => buildSelect(f, $('#family-fields')));
    $$('[data-cutoff]').forEach(el => { el.textContent = CUTOFF; });

    /* Every change goes through here so sliders, boxes and messages stay in sync. */
    function setValue(col, value, { from } = {}) {
      const notes = [];
      if (col === ENROLLED) {
        // Lowering courses enrolled can make other counts impossible, so lower them too and say so.
        capsAffected(value).forEach(c => {
          notes.push(`${LABEL[c]} was lowered from ${profile[c]} to ${value}`);
          profile[c] = value;
          flash(c);
        });
      }
      profile[col] = value;
      Object.keys(ui).forEach(clearError);   // older "wasn't used" messages no longer apply
      if (notes.length) showNotice(`${notes.join('. ')}, because it can’t be more than courses enrolled (${value}).`);
      else if (from !== 'preset') hideNotice();
      markPreset(null);
      render();
      update();
    }

    function flash(col) {
      const el = ui[col].el;
      el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
    }
    function showNotice(text) { $('#lab-notice-text').textContent = text; $('#lab-notice').hidden = false; }
    function hideNotice() { $('#lab-notice').hidden = true; }
    $('#lab-notice-close').addEventListener('click', hideNotice);

    /* Draw every control from `profile`, and mark which answers still match Alex. */
    function render() {
      const enrolled = profile[ENROLLED];
      for (const [col, u] of Object.entries(ui)) {
        if (u.range) {
          u.range.max = u.f.cap ? Math.min(u.f.max, enrolled) : u.f.max;   // slider can't pass enrolled
          u.range.value = profile[col];
          setRangeFill(u.range, u.f.key ? css('--flag') : css('--text'));
          // Don't rewrite the box while someone is typing a value that's already in use (e.g. "12." → 12).
          const typing = document.activeElement === u.box && Number(u.box.value.trim()) === profile[col];
          if (!typing) u.box.value = fmt(u.f, profile[col]);
        }
        if (u.select) u.select.value = profile[col];
        if (u.check) { u.check.checked = profile[col] === 1; $('.switch-text', u.el).textContent = profile[col] ? 'Yes' : 'No'; }
        const same = profile[col] === base[col];
        u.el.classList.toggle('changed', !same);
        u.badge.textContent = same ? 'Alex’s example' : `Changed · Alex: ${exampleText(col)}`;
      }
      if (ui['Daytime/evening attendance'].seg) {
        const want = String(profile['Daytime/evening attendance']);
        const on = $('#attendance [aria-checked="true"]');
        if (on && on.dataset.val !== want) ui['Daytime/evening attendance'].seg.set(want);
      }
      // Summary line under the reset button.
      const changed = Object.keys(ui).filter(c => profile[c] !== base[c]);
      const total = Object.keys(ui).length;
      $('#lab-status').innerHTML = changed.length === 0
        ? `All ${total} answers are <b>Alex’s example values</b>.`
        : `You changed <b>${changed.length}</b> of ${total}: ${changed.map(c => LABEL[c]).join(', ')}. The other ${total - changed.length} are still Alex’s example.`;
      $('#reset-alex').disabled = changed.length === 0;
      renderWalk(changed);
    }

    /* Walkthrough: Alex → change courses passed to 6 → watch the score. */
    const alexScore = score(base), passed6Score = score({ ...base, [PASSED]: 6 });
    const cls = s => (s >= CUTOFF ? 'dropout' : 'other outcome');
    function renderWalk(changed) {
      const atAlex = changed.length === 0;
      const didStep2 = changed.length === 1 && changed[0] === PASSED && profile[PASSED] === 6;
      $('[data-walk="1"]').classList.toggle('done', atAlex || didStep2);
      $('[data-walk="2"]').classList.toggle('done', didStep2);
      $('[data-walk="3"]').classList.toggle('done', didStep2);
      $('#walk-result').innerHTML = `Alex scores <b>${alexScore.toFixed(3)}</b> (${cls(alexScore)}). With 6 courses passed and nothing else changed, the score drops to <b>${passed6Score.toFixed(3)}</b> (${cls(passed6Score)}).`;
    }
    function resetToAlex() {
      Object.assign(profile, base);
      Object.keys(ui).forEach(clearError);
      hideNotice();
      render(); update();
    }
    $('#reset-alex').addEventListener('click', resetToAlex);
    $('[data-walk-act="reset"]').addEventListener('click', resetToAlex);
    $('[data-walk-act="goto"]').addEventListener('click', () => {
      const u = ui[PASSED];
      u.el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'center' });
      flash(PASSED);
      u.box.focus({ preventScroll: true });
      u.box.select();
    });

    function markPreset(name) { $$('.presets .chip').forEach(c => c.classList.toggle('is-active', c.dataset.preset === name)); }
    $$('.presets .chip').forEach(chip => chip.addEventListener('click', () => {
      const name = chip.dataset.preset;
      Object.assign(profile, base, presets[name]);
      Object.keys(ui).forEach(clearError);
      const list = Object.keys(presets[name]).filter(c => presets[name][c] !== base[c]).map(c => `${LABEL[c].toLowerCase()} ${shown(c)}`);
      showNotice(`Loaded the “${PRESET_NAMES[name]}” example: ${list.join(', ')}. Everything else is Alex’s example.`);
      render(); update(); markPreset(name);
    }));

    // Gauge.
    const cx = 120, cy = 120, R = 100;
    const polar = (v, r) => { const th = Math.PI - v * Math.PI; return [cx + r * Math.cos(th), cy - r * Math.sin(th)]; };
    const cutG = $('#gauge-cutoff');
    const [a1, b1] = polar(CUTOFF, R - 14), [a2, b2] = polar(CUTOFF, R + 14), [tx, ty] = polar(CUTOFF, R + 26);
    svgEl('line', { x1: a1, y1: b1, x2: a2, y2: b2 }, cutG);
    svgEl('text', { x: tx, y: ty, 'text-anchor': 'middle' }, cutG).textContent = 'cutoff ' + CUTOFF;
    [[0, '0'], [1, '1']].forEach(([v, t]) => { const [x, y] = polar(v, R); svgEl('text', { x, y: y + 22, 'text-anchor': 'middle' }, cutG).textContent = t; });
    const dock = $('#dock'), dockScore = $('#dock-score'), dockFill = $('#dock-fill'), dockVerdict = $('#dock-verdict');
    $('.dock-cut', dock).style.left = CUTOFF * 100 + '%';
    let controlsVisible = false, gaugeVisible = true;
    const showDock = () => dock.classList.toggle('is-shown', controlsVisible && !gaugeVisible);
    new IntersectionObserver(([e]) => { controlsVisible = e.isIntersecting; showDock(); }).observe($('.lab-controls'));
    new IntersectionObserver(([e]) => { gaugeVisible = e.isIntersecting; showDock(); }, { rootMargin: '-60px 0px 0px 0px' }).observe($('.gauge-readout'));
    const needle = $('#gauge-needle'), fill = $('#gauge-fill'), scoreEl = $('#score');
    let shownScore = 0, target = 0, vel = 0, raf = 0, lastFlag = null;
    function animateGauge() {
      // Critically damped-ish spring toward the target score.
      vel = (vel + (target - shownScore) * .12) * .72;
      shownScore += vel;
      if (reduce || (Math.abs(target - shownScore) < .0005 && Math.abs(vel) < .0005)) { shownScore = target; vel = 0; }
      const s = clamp(shownScore, 0, 1);
      needle.setAttribute('transform', `rotate(${-90 + s * 180} ${cx} ${cy})`);
      fill.setAttribute('stroke-dasharray', `${s} 1`);
      scoreEl.textContent = s.toFixed(3);
      dockScore.textContent = s.toFixed(3);
      dockFill.style.transform = `scaleX(${s})`;
      raf = shownScore === target ? 0 : requestAnimationFrame(animateGauge);
    }

    // What-if curve.
    const wi = $('#whatif');
    const WX0 = 34, WX1 = 350, WY0 = 12, WY1 = 150;
    function drawWhatIf() {
      wi.innerHTML = '';
      const defs = svgEl('defs', {}, wi);
      const g = svgEl('linearGradient', { id: 'whatif-grad', x1: 0, x2: 0, y1: 0, y2: 1 }, defs);
      svgEl('stop', { offset: 0, 'stop-color': css('--drop'), 'stop-opacity': .35 }, g);
      svgEl('stop', { offset: 1, 'stop-color': css('--drop'), 'stop-opacity': 0 }, g);
      const enrolled = profile[P + '(enrolled)'];
      const ks = Array.from({ length: enrolled + 1 }, (_, k) => k);
      const pts = ks.map(k => ({ k, s: score({ ...profile, [P + '(approved)']: k }) }));
      const x = k => enrolled === 0 ? (WX0 + WX1) / 2 : WX0 + (WX1 - WX0) * k / enrolled;
      const y = s => WY1 - (WY1 - WY0) * s;
      [0, .5, 1].forEach(v => {
        svgEl('line', { class: 'axis', x1: WX0, x2: WX1, y1: y(v), y2: y(v), 'stroke-opacity': v === 0 ? 1 : .35 }, wi);
        svgEl('text', { x: WX0 - 8, y: y(v) + 3, 'text-anchor': 'end' }, wi).textContent = v;
      });
      svgEl('line', { class: 'cut', x1: WX0, x2: WX1, y1: y(CUTOFF), y2: y(CUTOFF) }, wi);
      svgEl('text', { x: WX1, y: y(CUTOFF) - 5, 'text-anchor': 'end', style: 'fill:var(--flag)' }, wi).textContent = 'cutoff ' + CUTOFF;
      const path = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.k)},${y(p.s)}`).join('');
      if (pts.length > 1) {
        svgEl('path', { class: 'area', d: `${path}L${x(enrolled)},${WY1}L${x(0)},${WY1}Z` }, wi);
        svgEl('path', { class: 'line', d: path }, wi);
      }
      const step = Math.ceil(ks.length / 10);
      pts.forEach(p => {
        const cur = p.k === profile[P + '(approved)'];
        const c = svgEl('circle', { class: 'pt' + (cur ? ' current' : ''), cx: x(p.k), cy: y(p.s), r: cur ? 7 : 4.5,
          fill: p.s >= CUTOFF ? css('--drop') : css('--stay') }, wi);
        svgEl('title', {}, c).textContent = `${p.k} passed → score ${p.s.toFixed(3)}`;
        const hit = svgEl('rect', { class: 'hit', x: x(p.k) - 12, y: WY0, width: 24, height: WY1 - WY0 + 20, tabindex: 0,
          role: 'button', 'aria-label': `Set courses passed to ${p.k}, score ${p.s.toFixed(3)}` }, wi);
        const pick = () => setValue(PASSED, p.k, { from: 'chart' });
        hit.addEventListener('click', pick);
        hit.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
        if (p.k % step === 0 || p.k === enrolled) svgEl('text', { x: x(p.k), y: WY1 + 16, 'text-anchor': 'middle' }, wi).textContent = p.k;
      });
      svgEl('text', { x: (WX0 + WX1) / 2, y: WY1 + 30, 'text-anchor': 'middle' }, wi).textContent = 'courses passed';
    }

    function update() {
      const s = score(profile);
      target = s;
      if (!raf) raf = requestAnimationFrame(animateGauge);
      const flagged = s >= CUTOFF;
      const v = $('#verdict');
      v.className = 'verdict ' + (flagged ? 'flagged' : 'clear');
      v.textContent = flagged ? 'Classified: dropout' : 'Classified: other outcome';
      if (lastFlag !== null && lastFlag !== flagged) { v.classList.add('pop'); }
      lastFlag = flagged;
      dockVerdict.className = 'dock-verdict ' + (flagged ? 'flagged' : 'clear');
      dockVerdict.textContent = flagged ? 'Dropout' : 'Other outcome';
      $('.gauge-card').classList.toggle('is-flagged', flagged);
      $('.gauge-card').classList.toggle('is-clear', !flagged);
      $('#verdict-text').innerHTML = `The model turned the profile into numbers, applied its learned weights and returned <strong>${s.toFixed(3)}</strong>. That is ${flagged ? 'at or above' : 'below'} the <strong>${CUTOFF}</strong> cutoff, so it assigns the <strong>${flagged ? 'dropout' : 'other outcome'}</strong> class.`;
      drawWhatIf();
    }
    render(); update();
  })();
})();
