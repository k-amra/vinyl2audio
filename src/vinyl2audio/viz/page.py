"""The HTML, CSS and JavaScript of the report page. No outside files are used."""
from __future__ import annotations

import html

CSS = r"""
:root{color-scheme:light dark;--bg:#fff;--fg:#1c1c1e;--dim:#66666c;--line:#dddde2;--card:#f6f6f8;--pass:#1a7f37;--warn:#a85106;--link:#1565c0;
--s0:#8a8a90;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647}
@media (prefers-color-scheme:dark){:root{--bg:#151517;--fg:#ececef;--dim:#a0a0a8;--line:#35353b;--card:#1f1f23;
--pass:#4ac26b;--warn:#f0a040;--link:#5aa9ff;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263}}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
:focus-visible{outline:2px solid var(--link);outline-offset:2px}
.deck :focus-visible{outline-color:#4ee}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1280px;margin:0 auto;padding:24px 16px 80px}
h1{margin:0;font-size:28px} h2{margin-top:44px;border-bottom:1px solid var(--line);padding-bottom:4px} h3{margin-top:28px}
nav{display:flex;gap:16px;flex-wrap:wrap;margin:8px 0} a{color:var(--link)}
.lede{font-size:17px;max-width:68ch;margin:8px 0}
table{border-collapse:collapse;margin:8px 0;display:block;overflow-x:auto}
td,th{border-bottom:1px solid var(--line);padding:4px 14px 4px 0;text-align:left;font-variant-numeric:tabular-nums;vertical-align:top}
th{font-size:12px;color:var(--dim);font-weight:600}
.nums td,.nums th{white-space:nowrap}
.versions tr>:first-child{position:sticky;left:0;background:var(--bg)}
.dim{color:var(--dim)} .pill{font-weight:700;font-size:12px}
.pass{color:var(--pass)} .warn{color:var(--warn)}
audio{width:100%} img{max-width:100%;height:auto;display:block} figure{margin:12px 0}
summary{cursor:pointer;margin:8px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px;margin:16px 0}
.tile{background:var(--card);border-radius:10px;padding:10px 14px}
.tile b{display:block;font-size:24px;line-height:1.25} .tile span{color:var(--dim);font-size:12px}
.bars{display:grid;grid-template-columns:max-content 1fr max-content;gap:4px 10px;align-items:center;max-width:620px}
.bars i{display:block;height:10px;border-radius:0 4px 4px 0;background:var(--s1)}
.bars .neg i{background:var(--s0)} .bars span{font-size:13px;font-variant-numeric:tabular-nums}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:12px}
.figs figure{margin:0}
.checks{display:table;width:100%;max-width:900px}
@media (max-width:600px){.checks,.checks tbody{display:block}
.checks tr{display:grid;grid-template-columns:auto 1fr auto;gap:0 10px;border-bottom:1px solid var(--line);padding:6px 0}
.checks td{border:0;padding:0} .checks td.dim{grid-column:1/-1}
.stages tr>:nth-child(2),.stages tr>:nth-child(4){display:none}
.stages td{white-space:nowrap} .stages td:nth-child(3){white-space:normal;overflow-wrap:anywhere}
.versions{font-size:13px} .versions tr>:nth-child(2),.versions tr>:nth-child(3){display:none}}
.spec{position:relative;cursor:pointer;overflow:hidden} .spec img{width:100%;height:260px}
.spec i{position:absolute;top:0;bottom:0;left:0;width:2px;background:#4ee;display:none}
.spec em{position:absolute;top:6px;background:#000c;color:#fff;font-style:normal;font-size:12px;
padding:2px 6px;border-radius:4px;pointer-events:none;white-space:nowrap;display:none;z-index:2}
.ticks{display:flex;justify-content:space-between;color:var(--dim);font-size:12px}

.chart{position:relative;max-width:900px} .chart svg{width:100%;display:block}
.chart text{fill:var(--dim);font-size:11px} .chart .grid{stroke:var(--line);stroke-width:1}
/* the drawing is 900 units wide, so its text must grow as the page narrows; keep these after the rule above */
@media (max-width:760px){.chart text{font-size:17px}}
@media (max-width:520px){.chart text{font-size:26px}}
.chart polyline{fill:none;stroke-width:2;stroke-linejoin:round}
.chart .cut{stroke:var(--warn);stroke-width:1.5;stroke-dasharray:4 4;opacity:.75}
.chart .cross{stroke:var(--dim);stroke-width:1;display:none}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px}
.key{display:inline-flex;align-items:center;gap:5px;cursor:pointer} .key i{width:16px;height:3px;border-radius:2px}
.s0{stroke:var(--s0)} .s1{stroke:var(--s1)} .s2{stroke:var(--s2)} .s3{stroke:var(--s3)} .s4{stroke:var(--s4)}
.s5{stroke:var(--s5)} .s6{stroke:var(--s6)} .s7{stroke:var(--s7)} .s8{stroke:var(--s8)}
.key.s0 i{background:var(--s0)} .key.s1 i{background:var(--s1)} .key.s2 i{background:var(--s2)}
.key.s3 i{background:var(--s3)} .key.s4 i{background:var(--s4)} .key.s5 i{background:var(--s5)}
.key.s6 i{background:var(--s6)} .key.s7 i{background:var(--s7)} .key.s8 i{background:var(--s8)}
.chart .tip{position:absolute;top:30px;background:var(--bg);border:1px solid var(--line);border-radius:6px;
padding:6px 9px;font-size:12px;pointer-events:none;white-space:nowrap;z-index:3}
.chart .tip u{display:inline-block;width:12px;height:3px;margin-right:6px;vertical-align:middle;text-decoration:none}

.deck{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(320px,1fr);gap:16px;background:#121214;color:#e9e9ec;
border-radius:16px;padding:16px;margin:12px 0}
@media (max-width:860px){.deck{grid-template-columns:minmax(0,1fr);padding:10px}}
#turntable{position:relative;aspect-ratio:1110/1040;width:100%;cursor:crosshair;user-select:none;touch-action:pan-y}
#turntable>svg{position:absolute;inset:0;width:100%;height:100%;overflow:visible}
#record,#lens-in>div{border-radius:50%;overflow:hidden}
#record{position:absolute;left:1.8018%;top:1.9231%;width:90.0901%;height:96.1538%;will-change:transform;transform-origin:50% 50%;
box-shadow:0 0 0 1px #ffffff12,0 8px 24px #0009}
#record>*,#lens-in>div>*{position:absolute;left:0;top:0;width:100%;height:100%;max-width:none;display:block}
#turntable.pinned{position:fixed;right:12px;bottom:12px;width:min(340px,55vw);background:#121214;border:1px solid #444;
border-radius:12px;z-index:5}
#turntable.pinned #lens{display:none}
#mini-bar{display:none;position:absolute;left:8px;right:8px;bottom:8px;align-items:center;gap:8px;
background:#000c;color:#fff;padding:4px 8px;border-radius:8px;font-size:12px;font-variant-numeric:tabular-nums;z-index:7}
#mini-bar button{font:inherit;color:#fff;background:#2e2e36;border:1px solid #555;border-radius:6px;padding:2px 8px;cursor:pointer}
#turntable.pinned #mini-bar{display:flex}
#mini-close{margin-left:auto}
.slot{min-width:0}
#arm,#marker,#ring,#hover-ring,#tip,#played,#spindle,#arm-shadow{pointer-events:none}
#grab{cursor:grab;fill:transparent;touch-action:none} #grab:active{cursor:grabbing}
#ring{stroke:#4ee;stroke-opacity:.6;stroke-width:1.6;fill:none}
#hover-ring{stroke:#4ee;stroke-opacity:.42;stroke-width:1.5;stroke-dasharray:5 5;fill:none}
#played circle{fill:none;stroke:#4ee;stroke-opacity:.17}
#marker{fill:#ff4d4d;stroke:#fff;stroke-width:2}
#tip{fill:#7ff;stroke:none}
#hover{position:absolute;pointer-events:none;background:#000c;color:#fff;font-size:12px;padding:2px 7px;border-radius:5px;
transform:translate(12px,-26px);white-space:nowrap;z-index:6}
#lens{position:absolute;left:.5%;bottom:.5%;width:23%;aspect-ratio:1;border-radius:50%;overflow:hidden;background:#0c0c0d;
border:3px solid #55555c;box-shadow:0 6px 18px #000a;pointer-events:none}
#lens-in{position:absolute;left:0;top:0;transform-origin:0 0}
#lens-in>div{position:absolute;left:0;top:0;width:100%;height:100%;transform-origin:50% 50%}
#lens svg.cross{position:absolute;inset:0;width:100%;height:100%}

.panel{display:flex;flex-direction:column;gap:10px;min-width:0}
.panel select,.panel button{font:inherit;color:#e9e9ec;background:#232327;border:1px solid #44444a;border-radius:8px;padding:5px 9px}
.panel button{cursor:pointer;min-width:44px} .panel button:hover{background:#2e2e34}
#play{min-width:96px;font-weight:700}
#ab{min-width:46px;font-weight:700}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap} .row select{flex:1;min-width:0}
.readouts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
.readouts div{background:#1c1c20;border-radius:8px;padding:6px 10px;min-width:0}
.readouts b{display:block;font-size:19px;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.readouts span,.panel .note{font-size:11.5px;color:#9a9aa3}
canvas{display:block;width:100%;border-radius:8px;background:#0c0c0e}
#overview{height:72px;cursor:pointer;touch-action:none} #scope{height:150px}
.panel label{font-size:13px;display:inline-flex;gap:5px;align-items:center;margin-right:10px}
"""

DECK = r"""
<div class='deck'>
<div class='slot'><div id='turntable'>
  <svg viewBox='0 0 1110 1040' aria-hidden='true'>
    <circle cx='520' cy='524' r='514' fill='#000' opacity='.5'/>
    <circle cx='520' cy='520' r='512' fill='#2a2a2f'/><circle cx='520' cy='520' r='505' fill='#0b0b0c'/>
  </svg>
  <div id='record'>@RECORD@
    <svg viewBox='0 0 1000 1000' aria-hidden='true'>@LABEL@</svg>
  </div>
  <svg id='deck-over' viewBox='0 0 1110 1040' role='img' aria-label='Record with tonearm'>
    <defs>
      <linearGradient id='steel' x1='0' y1='0' x2='0' y2='1'>
        <stop offset='0' stop-color='#f2f2f5'/><stop offset='.5' stop-color='#a9a9b2'/><stop offset='1' stop-color='#6c6c76'/>
      </linearGradient>
      <radialGradient id='puck'><stop offset='0' stop-color='#8a8a94'/><stop offset='1' stop-color='#33333a'/></radialGradient>
    </defs>
    <g id='played'></g>
    <circle id='ring' cx='520' cy='520' r='0'/>
    <circle id='hover-ring' cx='520' cy='520' r='0'/>
    <circle id='spindle' cx='520' cy='520' r='9' fill='url(#steel)'/>
    <circle id='marker' r='9'/>
    <circle cx='970' cy='116' r='64' fill='#26262b' stroke='#4a4a52' stroke-width='3'/>
    <g id='arm-shadow' fill='#000' stroke='#000' opacity='.38'>
      <rect x='-112' y='-24' width='66' height='48' rx='9' stroke='none'/>
      <line x1='-50' y1='0' x2='500' y2='0' stroke-width='15' stroke-linecap='round'/>
      <path d='M486 -13 L566 -20 L578 6 L562 17 L486 13 Z' stroke='none'/>
    </g>
    <g id='arm'>
      <line x1='-60' y1='0' x2='0' y2='0' stroke='#9a9aa4' stroke-width='11'/>
      <rect x='-112' y='-24' width='66' height='48' rx='9' fill='url(#steel)'/>
      <rect x='-92' y='-24' width='7' height='48' fill='#4a4a52'/>
      <line x1='0' y1='0' x2='500' y2='0' stroke='#8e8e98' stroke-width='16' stroke-linecap='round'/>
      <line x1='6' y1='-3' x2='494' y2='-3' stroke='#e8e8ee' stroke-width='4' stroke-linecap='round'/>
      <circle r='34' fill='url(#puck)' stroke='#b9b9c2' stroke-width='3'/><circle r='9' fill='#d8d8de'/>
      <path d='M486 -13 L566 -20 L578 6 L562 17 L486 13 Z' fill='#d0453a'/>
      <path d='M490 -10 L560 -16 L563 -9 L492 -4 Z' fill='#fff' opacity='.35'/>
      <path d='M548 14 Q560 40 588 34' fill='none' stroke='#c9c9d0' stroke-width='5' stroke-linecap='round'/>
    </g>
    <circle id='tip' r='4.5'/>
    <circle id='grab' r='38'/>
  </svg>
  <div id='lens'><div id='lens-in'><div></div></div>
    <svg class='cross' viewBox='0 0 100 100'><path d='M50 50 L45 34 L55 34 Z' fill='#7ff' opacity='.9'/></svg></div>
  <div id='hover' hidden></div>
  <div id='mini-bar'><button id='mini-play' type='button' title='Play or pause' aria-label='Play or pause'>&#9654;</button><span id='mini-clock'>0:00.0</span>
    <button id='mini-close' type='button' title='Stop keeping on screen' aria-label='Stop keeping on screen'>&#10005;</button></div>
</div></div>
<div class='panel'>
  <div class='row'>
    <select id='source' aria-label='Part'></select>
    <select id='version' aria-label='Version'></select>
    <button id='ab' type='button' title='Toggle previous audio version (B)'>A/B</button>
  </div>
  <div class='row'>
    <button id='back' type='button' title='One turn back (,)' aria-label='One turn back'>&#9198;</button>
    <button id='play' type='button' title='Play or pause (space)'>&#9654; Play</button>
    <button id='fwd' type='button' title='One turn forward (.)' aria-label='One turn forward'>&#9197;</button>
    <span id='clock' class='note'></span>
  </div>
  <canvas id='overview' role='slider' tabindex='0' aria-label='Position. Click or drag to move.' aria-valuemin='0'></canvas>
  <div class='readouts'>
    <div><span>part</span><b id='r-side'>&ndash;</b></div>
    <div><span>turn of the groove</span><b id='r-turn'>&ndash;</b></div>
    <div id='r-radius'><span>through this part</span><b id='r-progress'>&ndash;</b></div>
    <div><span>time in this part</span><b id='r-time'>&ndash;</b></div>
  </div>
  <canvas id='scope' role='img' aria-label='Groove close-up'></canvas>
  <div class='note'>Groove close-up: 0.2 s around the needle, drawn from the decoded audio, not from the photo.</div>
  <div>
    <label><input type='checkbox' id='spin'> turntable view</label>
    <label><input type='checkbox' id='zoom' checked> lens</label>
    <label><input type='checkbox' id='pin'> keep on screen</label>
    <label id='chain-label'><input type='checkbox' id='chain' checked> play parts in a row</label>
  </div>
  <div class='note'>Click the record to play from that spot, or drag the needle.
  Keys: space play/pause, arrows 5 s (Shift 30 s), , / . one turn, B A/B, 1–9 version.</div>
  <div class='note' id='cannot' role='alert' hidden>This browser cannot play Opus audio. Update it (Safari needs 18.4 or newer) or try another browser.</div>
  <audio id='deck-audio' preload='metadata'></audio>
</div>
</div>
"""

SCRIPT = r"""
const players = [...document.querySelectorAll('audio')];
for (const a of players) a.addEventListener('play', () => players.forEach(o => o !== a && o.pause()));
const fmtClock = s => Math.floor(s / 60) + ':' + (s % 60).toFixed(1).padStart(4, '0');
const syncSpecs = (src, time) => {
  for (const box of document.querySelectorAll('.spec')) {
    if (box.dataset.src !== src) continue;
    const head = box.querySelector('i');
    head.style.display = 'block';
    head.style.left = Math.min(100, Math.max(0, time / (+box.dataset.duration) * 100)) + '%';
  }
};
window._syncSpecs = syncSpecs;
for (const box of document.querySelectorAll('.spec')) {
  const audio = document.getElementById(box.dataset.audio), tip = box.querySelector('em');
  const total = +box.dataset.duration, topHz = +(box.dataset.topHz || 12000);
  box.addEventListener('click', e => {
    const r = box.getBoundingClientRect();
    audio.currentTime = Math.min(total, Math.max(0, (e.clientX - r.left) / r.width * total));
    audio.play();
  });
  box.addEventListener('pointermove', e => {
    const r = box.getBoundingClientRect();
    const fx = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const fy = Math.min(1, Math.max(0, 1 - (e.clientY - r.top) / r.height));
    tip.textContent = fmtClock(fx * total) + ' · ' + (fy * topHz / 1000).toFixed(2) + ' kHz';
    tip.style.display = 'block';
    tip.style.left = (fx > 0.8 ? fx * r.width - tip.offsetWidth - 8 : fx * r.width + 8) + 'px';
  });
  box.addEventListener('pointerleave', () => { tip.style.display = 'none'; });
  audio.addEventListener('timeupdate', () => syncSpecs(box.dataset.src, audio.currentTime));
}
for (const chart of document.querySelectorAll('.chart')) spectrum(chart);
// A button or box used with the mouse or a finger must not keep the keyboard,
// or the next press of space would press it again instead of pausing.
document.addEventListener('click', e => {
  if (!e.detail || !e.target.closest('button, summary, label, input[type=checkbox]')) return;
  setTimeout(() => {
    const el = document.activeElement;
    if (el && el.matches('button, summary, input[type=checkbox]')) el.blur();
  });
});
for (const list of document.querySelectorAll('select')) {
  let byPointer = false;
  list.addEventListener('pointerdown', () => { byPointer = true; });
  list.addEventListener('keydown', () => { byPointer = false; });
  list.addEventListener('change', () => { if (byPointer) list.blur(); });
}
const blob = document.getElementById('needle-data');
if (blob) deck(JSON.parse(blob.textContent));

function spectrum(chart) {
  const d = JSON.parse(chart.dataset.chart), svg = chart.querySelector('svg'),
    cross = svg.querySelector('.cross'), tip = chart.querySelector('.tip');
  const lines = [...svg.querySelectorAll('polyline')];
  const shown = () => lines.filter(l => l.style.display !== 'none');
  for (const box of chart.querySelectorAll('.legend input'))
    box.addEventListener('change', () => lines.filter(l => l.dataset.name === box.dataset.name)
      .forEach(l => l.style.display = box.checked ? '' : 'none'));
  svg.addEventListener('pointermove', e => {
    const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * d.width;
    const at = Math.min(1, Math.max(0, (x - d.left) / (d.right - d.left)));
    const i = Math.round(at * (d.freq.length - 1));
    const px = d.left + i / (d.freq.length - 1) * (d.right - d.left);
    cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.style.display = 'block';
    tip.textContent = '';
    const head = document.createElement('div');
    head.textContent = d.freq[i] + ' Hz';
    tip.append(head);
    for (const line of shown()) {
      const value = d.series[line.dataset.name][i];
      if (value === undefined) continue;
      const row = document.createElement('div'), key = document.createElement('u'), v = document.createElement('b');
      key.style.background = getComputedStyle(line).stroke;
      v.textContent = value.toFixed(1) + ' dB ';
      row.append(key, v, line.dataset.name);
      tip.append(row);
    }
    tip.hidden = false;
    const left = px / d.width * b.width;
    tip.style.left = (left > b.width * .6 ? left - tip.offsetWidth - 10 : left + 10) + 'px';
  });
  svg.addEventListener('pointerleave', () => { cross.style.display = 'none'; tip.hidden = true; });
}

function deck(data) {
  const $ = id => document.getElementById(id);
  const TAU = 2 * Math.PI, frac = v => v - Math.floor(v), clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  // drawing units: the turntable is 1110 x 1040, the outermost groove has radius 480
  const C = {x: 520, y: 520}, P = {x: 970, y: 116}, L = 560, REST = 535;
  const units = r => r * 480 / data.rMax;
  const toCentre = Math.hypot(C.x - P.x, C.y - P.y), base = Math.atan2(C.y - P.y, C.x - P.x);
  const armAngle = u => base - Math.acos(clamp((toCentre ** 2 + L * L - u * u) / (2 * toCentre * L), -1, 1));
  const tipAt = th => ({x: P.x + L * Math.cos(th), y: P.y + L * Math.sin(th)});
  const radiusAt = th => { const s = tipAt(th); return Math.hypot(s.x - C.x, s.y - C.y); };
  const clock = s => Math.floor(s / 60) + ':' + (s % 60).toFixed(1).padStart(4, '0');

  const wave = (q, turn) => q[0] + q[1] * Math.cos(TAU * turn) + q[2] * Math.sin(TAU * turn);
  const end = layer => data.tracks[layer].t[data.tracks[layer].t.length - 1];
  // position on the record at time t of one layer's audio
  function at(layer, t) {
    const T = data.tracks[layer];
    let lo = 0, hi = T.t.length - 2;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (T.t[m] <= t) lo = m; else hi = m - 1; }
    const f = clamp((t - T.t[lo]) / (T.t[lo + 1] - T.t[lo] || 1), 0, 1);
    let r = T.r[lo] + f * (T.r[lo + 1] - T.r[lo]) + (T.radial_shift || 0);
    let turn = frac(T.turn[lo] + T.dir * (t - T.t[lo]) / T.period + (T.turn_shift || 0));
    if (T.warp) {
      turn = frac(turn + wave(T.warp.turn, turn));
      r += wave(T.warp.dr, turn);
    }
    return {r, turn};
  }
  const part = (source, t) => data.sources[source].filter(s => s.from <= t).pop() || data.sources[source][0];
  const length = source => { const s = data.sources[source]; const l = s[s.length - 1]; return l.offset + end(l.layer); };
  function locate(source, time) {
    const s = part(source, time), t = clamp(time - s.offset, 0, end(s.layer));
    return {source, time, layer: s.layer, t, ...at(s.layer, t)};
  }

  const audio = $('deck-audio'), record = $('record'), table = $('turntable');
  const names = {joined: 'whole record'};
  let active = audio, pos = null, started = false, theta = armAngle(REST), lift = 1, locked = false;
  let rotation = 0, smooth = 0, running = false, before = 0, dragging = false, overviewKey = '';
  const prevVersion = {};

  // ---- sources and versions
  for (const source of Object.keys(data.versions)) $('source').add(new Option(names[source] || source, source));
  // while a new file is loading, the player cannot yet say where it is or whether it will play
  let pending = null;
  const waiting = () => pending && active === audio;
  const position = () => waiting() ? pending.time : active.currentTime;
  const going = () => waiting() ? pending.play : !active.paused;
  function load(source, url, time, play) {
    active.pause();
    const wanted = $('version').selectedOptions[0];  // keep the same kind of version on another part
    const nextUrl = url || (data.versions[source].find(v => wanted && v.name === wanted.text) || data.versions[source][0]).url;
    if (audio.dataset.src === source && audio.getAttribute('src') && audio.getAttribute('src') !== nextUrl)
      prevVersion[source] = audio.getAttribute('src');
    $('source').value = source;
    $('version').textContent = '';
    for (const v of data.versions[source]) $('version').add(new Option(v.name, v.url));
    $('version').value = nextUrl;
    if (!prevVersion[source] && data.versions[source].length > 1)
      prevVersion[source] = data.versions[source].find(v => v.url !== nextUrl).url;
    active = audio;
    audio.dataset.src = source;
    if (pending) audio.removeEventListener('loadedmetadata', pending.ready);
    const next = {time, play};
    next.ready = () => { pending = null; if (next.time > 0) audio.currentTime = next.time; wake(); };
    pending = next;
    audio.addEventListener('loadedmetadata', next.ready, {once: true});
    audio.src = $('version').value;
    // asked for now, while still inside the click or tap, which phones require
    if (play) audio.play().catch(() => {});
    pos = locate(source, time);
    smooth = time;
    started = started || time > 0 || play;
    wake();
  }
  // show what a player elsewhere on the page is playing
  function reflect(a) {
    const source = a.dataset.src, url = a.getAttribute('src');
    if (!data.versions[source]) return;
    if ($('source').value !== source) {
      $('source').value = source;
      $('version').textContent = '';
      for (const v of data.versions[source]) $('version').add(new Option(v.name, v.url));
    }
    $('version').value = url;
  }
  $('source').addEventListener('change', () => {
    const next = $('source').value, playing = going();
    let time = 0;
    if (pos) {  // stay at the same place in the music when the other source has this side
      const seg = data.sources[next].find(s => s.layer === pos.layer);
      if (seg) time = Math.max(seg.from, seg.offset + pos.t);
    }
    load(next, null, time, playing);
  });
  $('version').addEventListener('change', () =>
    load($('source').value, $('version').value, position(), going()));

  // ---- transport
  const toggle = () => { if (active.paused) active.play(); else active.pause(); };
  const seek = t => {
    t = clamp(t, 0, length(active.dataset.src));
    if (waiting()) pending.time = t; else active.currentTime = t;
    smooth = t; started = true; wake();
  };
  const step = d => seek(position() + d);
  const period = () => data.tracks[pos ? pos.layer : data.sources[active.dataset.src][0].layer].period;
  const toggleAB = () => {
    const src = $('source').value, alt = prevVersion[src];
    if (alt) load(src, alt, position(), going());
  };
  $('play').addEventListener('click', toggle);
  $('mini-play').addEventListener('click', e => { e.stopPropagation(); toggle(); });
  $('ab').addEventListener('click', toggleAB);
  $('back').addEventListener('click', () => step(-period()));
  $('fwd').addEventListener('click', () => step(period()));
  const inView = () => {
    if (table.classList.contains('pinned')) return true;
    const r = table.getBoundingClientRect();
    return r.bottom > 0 && r.top < window.innerHeight;
  };
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const el = e.target, tag = el.tagName;
    // lists, text boxes and the browser's own players use the keys themselves
    if (/^(SELECT|TEXTAREA|AUDIO)$/.test(tag) || el.isContentEditable || (tag === 'INPUT' && el.type !== 'checkbox')) return;
    // space and Enter press the focused button, link or box, as everywhere else
    if ((e.key === ' ' || e.key === 'Enter') && /^(BUTTON|SUMMARY|A|INPUT)$/.test(tag)) return;
    // arrows scroll a focused wide table sideways
    if (el.classList.contains('scroll') && /^Arrow/.test(e.key)) return;
    // with the turntable out of sight and silent, space scrolls the page
    if (e.key === ' ' && !going() && !inView()) return;
    if (e.key === 'b' || e.key === 'B') { e.preventDefault(); toggleAB(); return; }
    if (/^[1-9]$/.test(e.key)) {
      const list = data.versions[$('source').value];
      const pick = list && list[+e.key - 1];
      if (pick) { e.preventDefault(); load($('source').value, pick.url, position(), going()); }
      return;
    }
    const jump = e.shiftKey ? 30 : 5;
    const act = {' ': toggle, ArrowLeft: () => step(-jump), ArrowRight: () => step(jump),
      ',': () => step(-period()), '.': () => step(period())}[e.key];
    if (act) { e.preventDefault(); act(); }
  });
  for (const a of players) {
    if (!data.sources[a.dataset.src] && a !== audio) continue;
    a.addEventListener('play', () => { active = a; started = true; smooth = a.currentTime; reflect(a); wake(); });
    a.addEventListener('pause', () => { if (a === active) wake(); });
    a.addEventListener('seeked', () => {
      if (!a.paused && a !== active) return;
      active = a; started = true; smooth = a.currentTime; reflect(a); wake();
    });
    a.addEventListener('ended', () => {
      if (a !== active) return;
      const parts = Object.keys(data.tracks), at_ = parts.indexOf(a.dataset.src);
      if (a === audio && $('chain').checked && at_ >= 0 && at_ + 1 < parts.length) load(parts[at_ + 1], null, 0, true);
      else { started = false; wake(); }
    });
  }
  $('chain-label').hidden = Object.keys(data.tracks).length < 2;

  // ---- animation
  function wake() {
    if (running) return;
    running = true; before = performance.now();
    requestAnimationFrame(frame);
  }
  function frame(now) {
    const dt = clamp((now - before) / 1000, 0, .1);
    before = now;
    const playing = !waiting() && !active.paused && !active.ended;
    let time = position();
    if (playing) {  // currentTime moves in small jumps; glide between them
      smooth += dt * active.playbackRate;
      if (Math.abs(time - smooth) > .12) smooth = time; else smooth += (time - smooth) * .08;
      time = smooth;
    } else smooth = time;
    if (started) pos = locate(active.dataset.src, time);
    const spin = $('spin').checked;
    const goal = dragging ? theta : armAngle(started && pos ? units(pos.r) : REST);
    const goalLift = playing && !dragging ? 0 : 1;
    if (locked && Math.abs(goal - theta) < .03) theta = goal;
    else {
      theta += (goal - theta) * Math.min(1, dt * 7);
      locked = Math.abs(goal - theta) < .002;
      if (locked) theta = goal;
    }
    lift += (goalLift - lift) * Math.min(1, dt * 9);
    if (Math.abs(goalLift - lift) < .01) lift = goalLift;
    draw(spin, playing, goal);
    if (playing || dragging || !locked || lift !== goalLift) requestAnimationFrame(frame);
    else running = false;
  }

  function draw(spin, playing, goal) {
    const rad = 180 / Math.PI;
    let groove = null;
    rotation = 0;
    if (pos && started) {
      const u = units(pos.r);
      if (spin) {  // the record turns so that the point being read sits under the needle
        const s = tipAt(armAngle(u));
        rotation = Math.atan2(s.y - C.y, s.x - C.x) * rad - 360 * pos.turn;
        groove = tipAt(theta);
      } else groove = {x: C.x + u * Math.cos(TAU * pos.turn), y: C.y + u * Math.sin(TAU * pos.turn)};
      $('ring').setAttribute('r', u.toFixed(2));
    } else $('ring').setAttribute('r', 0);
    record.style.transform = `rotate(${rotation.toFixed(3)}deg)`;

    for (const id of ['arm', 'arm-shadow', 'grab']) $(id).style.display = spin ? '' : 'none';
    $('arm').setAttribute('transform', `translate(${P.x} ${P.y}) rotate(${(theta * rad).toFixed(3)})`);
    $('arm-shadow').setAttribute('transform',
      `translate(${P.x + 7 + 20 * lift} ${P.y + 9 + 24 * lift}) rotate(${(theta * rad).toFixed(3)})`);
    const tip = spin ? tipAt(theta) : groove;
    $('tip').style.display = tip ? '' : 'none';
    if (tip) for (const id of ['tip', 'grab']) { $(id).setAttribute('cx', tip.x.toFixed(2)); $(id).setAttribute('cy', tip.y.toFixed(2)); }
    $('marker').style.display = !spin && groove ? '' : 'none';
    if (groove) { $('marker').setAttribute('cx', groove.x.toFixed(2)); $('marker').setAttribute('cy', groove.y.toFixed(2)); }

    drawPlayed();
    drawLens(tip);
    drawReadouts(playing);
    drawOverview();
    drawScope();
    if (pos && started && window._syncSpecs) {
      window._syncSpecs(pos.source, pos.time);
      if (pos.source !== pos.layer) window._syncSpecs(pos.layer, pos.t);
    }
  }

  // the part of each side that has been played, as a lighter band
  function drawPlayed() {
    let bands = '';
    if (pos && started) {
      for (const s of data.sources[pos.source]) {
        if (s.from > pos.time) break;
        const first = units(at(s.layer, 0).r);
        const now = units(s.layer === pos.layer ? pos.r : at(s.layer, end(s.layer)).r);
        bands += `<circle cx='520' cy='520' r='${((first + now) / 2).toFixed(1)}' ` +
          `stroke-width='${Math.abs(first - now).toFixed(1)}'/>`;
      }
    }
    $('played').innerHTML = bands;
  }

  const lensRecord = $('lens-in').firstElementChild;
  for (const child of record.children) lensRecord.append(child.cloneNode(true));
  function drawLens(tip) {
    const lens = $('lens'), show = $('zoom').checked && !!tip && started;
    lens.style.visibility = show ? 'visible' : 'hidden';
    if (!show) return;
    const scale = table.clientWidth / 1110, size = lens.clientWidth, zoom = 4;
    const inner = $('lens-in');
    inner.style.width = record.offsetWidth + 'px';
    inner.style.height = record.offsetHeight + 'px';
    const x = (tip.x - 20) * scale, y = (tip.y - 20) * scale;
    inner.style.transform = `translate(${size / 2 - x * zoom}px, ${size / 2 - y * zoom}px) scale(${zoom})`;
    lensRecord.style.transform = record.style.transform;
  }

  function drawReadouts(playing) {
    $('play').innerHTML = playing ? '&#10074;&#10074; Pause' : '&#9654; Play';
    $('mini-play').innerHTML = playing ? '&#10074;&#10074;' : '&#9654;';
    const source = active.dataset.src, total = length(source), now = position();
    const label = clock(now) + ' / ' + clock(total);
    $('clock').textContent = label;
    $('mini-clock').textContent = label;
    const slider = $('overview'), second = String(Math.floor(now));
    if (slider.getAttribute('aria-valuenow') !== second || slider.getAttribute('aria-valuemax') !== String(Math.round(total))) {
      slider.setAttribute('aria-valuemax', String(Math.round(total)));
      slider.setAttribute('aria-valuenow', second);
      slider.setAttribute('aria-valuetext', label);
    }
    if (!pos) return;
    const T = data.tracks[pos.layer];
    const turns = Math.max(1, Math.round(end(pos.layer) / T.period));  // same count as the tile below
    $('r-side').textContent = pos.layer;
    $('r-turn').textContent = Math.min(turns, Math.floor(pos.t / T.period) + 1) + ' / ' + turns;
    $('r-progress').textContent = Math.round(100 * pos.t / end(pos.layer)) + ' %';
    $('r-radius').title = 'Needle radius in the photo: ' + Math.round(pos.r) + ' px';
    $('r-time').textContent = clock(pos.t);
  }

  // ---- waveforms
  const decodeB64 = s => {
    const text = atob(s), values = new Int8Array(text.length);
    for (let i = 0; i < text.length; i++) values[i] = text.charCodeAt(i) << 24 >> 24;
    return values;
  };
  const waves = {};
  for (const [layer, w] of Object.entries(data.scope)) {
    if (w.left && w.right) waves[layer] = {rate: w.rate, left: decodeB64(w.left), right: decodeB64(w.right)};
    else { const v = decodeB64(w.data); waves[layer] = {rate: w.rate, left: v, right: v}; }
  }
  function fit(canvas) {
    const ratio = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(canvas.clientWidth * ratio)), h = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; overviewKey = ''; }
    return canvas.getContext('2d');
  }
  let peaks = null;
  function drawOverview() {
    const canvas = $('overview'), g = fit(canvas), W = canvas.width, H = canvas.height;
    const source = active.dataset.src, total = length(source);
    if (overviewKey !== source + W) {
      overviewKey = source + W;
      peaks = new Float32Array(W);
      for (let x = 0; x < W; x++) {
        const t = x / W * total, s = part(source, t), w = waves[s.layer];
        if (!w) continue;
        const a = Math.floor((t - s.offset) * w.rate), b = Math.floor(((x + 1) / W * total - s.offset) * w.rate);
        let top = 0;
        for (let i = Math.max(0, a); i < Math.min(w.left.length, b); i++) top = Math.max(top, Math.abs(w.left[i]), Math.abs(w.right[i]));
        peaks[x] = top / 127;
      }
    }
    g.clearRect(0, 0, W, H);
    const head = position() / total * W;
    for (let x = 0; x < W; x++) {
      const h = Math.max(1, peaks[x] * (H - 8));
      g.fillStyle = x < head ? '#4ee' : '#54545e';
      g.fillRect(x, (H - h) / 2, 1, h);
    }
    g.font = `${11 * (window.devicePixelRatio || 1)}px system-ui`;
    g.textBaseline = 'top';
    for (const s of data.sources[source]) {
      const x = s.from / total * W;
      g.fillStyle = '#e9e9ec';
      if (s.from > 0) g.fillRect(x, 0, 1, H);
      if (data.sources[source].length > 1) {
        g.fillStyle = '#000b'; g.fillRect(x + 2, 1, g.measureText(s.layer).width + 7, 14 * (window.devicePixelRatio || 1));
        g.fillStyle = '#fff'; g.fillText(s.layer, x + 5, 3);
      }
    }
    g.fillStyle = '#fff';
    g.fillRect(head - 1, 0, 2, H);
  }

  // two groove walls moving together past the needle
  function drawScope() {
    const canvas = $('scope'), g = fit(canvas), W = canvas.width, H = canvas.height;
    g.clearRect(0, 0, W, H);
    const w = pos && waves[pos.layer];
    const span = .2, gap = H * .3, swing = H * .3;
    const sample = (arr, j) => {
      const k = Math.floor(j), v0 = arr[k] || 0, v1 = arr[k + 1] || 0;
      return v0 + (v1 - v0) * (j - k);
    };
    const wall = (arr, i, side) => {
      if (!w || !started) return H / 2 + side * gap / 2;
      return H / 2 + side * gap / 2 - sample(arr, (pos.t + (i / W - .5) * span) * w.rate) / 127 * swing;
    };
    const top = [], bot = [];
    for (let i = 0; i <= W; i += 2) {
      top.push([i, wall(w && w.left, i, -1)]);
      bot.push([i, wall(w && w.right, i, 1)]);
    }
    g.beginPath();
    for (const [i, y] of top) g.lineTo(i, y);
    for (let n = bot.length - 1; n >= 0; n--) g.lineTo(bot[n][0], bot[n][1]);
    g.closePath();
    g.fillStyle = '#26262c'; g.fill();
    g.lineWidth = 2 * (window.devicePixelRatio || 1);
    for (const pts of [top, bot]) {
      g.beginPath();
      for (const [i, y] of pts) g.lineTo(i, y);
      g.strokeStyle = '#d8d8e0'; g.stroke();
    }
    const y = (!w || !started) ? H / 2 : H / 2 - 0.5 * (sample(w.left, pos.t * w.rate) + sample(w.right, pos.t * w.rate)) / 127 * swing;
    const s = H * .05;
    g.fillStyle = '#7ff';
    g.beginPath(); g.moveTo(W / 2, y + s); g.lineTo(W / 2 - s, y - s * 1.6); g.lineTo(W / 2 + s, y - s * 1.6); g.fill();
    g.fillStyle = '#7ff5'; g.fillRect(W / 2, 0, 1, H);
  }

  // ---- pointer: the waveform
  const overview = $('overview');
  const scrub = e => {
    const b = overview.getBoundingClientRect();
    seek((e.clientX - b.left) / b.width * length(active.dataset.src));
  };
  overview.addEventListener('pointerdown', e => { overview.setPointerCapture(e.pointerId); scrub(e); });
  overview.addEventListener('pointermove', e => { if (overview.hasPointerCapture(e.pointerId)) scrub(e); });

  // ---- pointer: the record and the needle
  const local = e => {
    const b = table.getBoundingClientRect(), s = 1110 / b.width;
    return {x: (e.clientX - b.left) * s, y: (e.clientY - b.top) * s, px: e.clientX - b.left, py: e.clientY - b.top};
  };
  // the time whose groove passes closest to this spot
  function findSpot(p) {
    const x = p.x - C.x, y = p.y - C.y;
    const r = Math.hypot(x, y) / 480 * data.rMax, turn = frac(Math.atan2(y, x) / TAU - rotation / 360);
    const mine = active.dataset.src;
    let best = null;
    for (const source of [mine, ...Object.keys(data.sources).filter(s => s !== mine)]) {
      for (const s of data.sources[source]) {
        const T = data.tracks[s.layer];
        const lead = frac(T.dir * (turn - at(s.layer, 0).turn)) * T.period;
        for (let t = lead; t <= end(s.layer); t += T.period) {
          const miss = Math.abs(at(s.layer, t).r - r);
          if (!best || miss < best.miss) best = {miss, source, layer: s.layer, t, time: t + s.offset};
        }
      }
      if (best && best.miss < .01 * data.rMax) break;
    }
    return best && best.miss <= .03 * data.rMax ? best : null;
  }
  // the time at which the needle is at this radius, on the current part if it reaches there
  function findRadius(r) {
    const mine = active.dataset.src;
    let best = null;
    for (const source of [mine, ...Object.keys(data.sources).filter(s => s !== mine)]) {
      for (const s of data.sources[source]) {
        for (let t = Math.max(0, s.from - s.offset); t <= end(s.layer); t += data.tracks[s.layer].period / 4) {
          const miss = Math.abs(at(s.layer, t).r - r);
          if (!best || miss < best.miss) best = {miss, source, time: t + s.offset};
        }
      }
      if (best && best.miss < .01 * data.rMax) break;
    }
    return best;
  }
  const grab = $('grab');
  grab.addEventListener('pointerdown', e => {
    e.preventDefault(); grab.setPointerCapture(e.pointerId); dragging = true; wake();
  });
  grab.addEventListener('pointermove', e => {
    if (!dragging) return;
    const p = local(e);
    theta = clamp(Math.atan2(p.y - P.y, p.x - P.x), armAngle(REST), armAngle(0));
    wake();
  });
  const drop = () => {
    if (!dragging) return;
    dragging = false;
    const r = radiusAt(theta) / 480 * data.rMax, spot = findRadius(r);
    if (spot && spot.miss < .05 * data.rMax) {
      if (spot.source === active.dataset.src) { seek(spot.time); active.play(); }
      else load(spot.source, null, spot.time, true);
    }
    locked = false; wake();
  };
  grab.addEventListener('pointerup', drop);
  grab.addEventListener('pointercancel', drop);
  table.addEventListener('click', e => {
    if (e.target === grab || e.target.closest('#mini-bar')) return;
    const spot = findSpot(local(e));
    if (!spot) return;
    if (active.dataset.src === spot.source) { seek(spot.time); active.play(); }
    else load(spot.source, null, spot.time, true);
  });
  table.addEventListener('pointermove', e => {
    const p = local(e), spot = !dragging && e.pointerType === 'mouse' && findSpot(p), tag = $('hover');
    tag.hidden = !spot;
    $('hover-ring').setAttribute('r', spot ? units(at(spot.layer, spot.t).r).toFixed(2) : 0);
    if (!spot) return;
    tag.textContent = spot.layer + '  ' + clock(spot.t);
    tag.style.left = p.px + 'px'; tag.style.top = p.py + 'px';
  });
  table.addEventListener('pointerleave', () => { $('hover').hidden = true; $('hover-ring').setAttribute('r', 0); });

  $('spin').checked = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  for (const id of ['spin', 'zoom']) $(id).addEventListener('change', () => { locked = false; wake(); });
  $('pin').addEventListener('change', () => {
    table.parentElement.style.minHeight = $('pin').checked ? table.offsetHeight + 'px' : '';
    table.classList.toggle('pinned', $('pin').checked);
    wake();
  });
  $('mini-close').addEventListener('click', e => {
    e.stopPropagation(); $('pin').checked = false; $('pin').dispatchEvent(new Event('change'));
  });
  if (window.matchMedia('(pointer: coarse)').matches) grab.setAttribute('r', 72);  // big enough for a finger
  if (players.some(a => /\.opus$/i.test(a.getAttribute('src') || '')) && !audio.canPlayType('audio/ogg; codecs=opus'))
    $('cannot').hidden = false;
  window.addEventListener('resize', () => { overviewKey = ''; wake(); });
  load(Object.keys(data.versions)[0], null, 0, false);
}
"""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<meta name="description" content="@DESCRIPTION@">
<meta property="og:type" content="website">
<meta property="og:title" content="@TITLE@">
<meta property="og:description" content="@DESCRIPTION@">
<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#151517" media="(prefers-color-scheme: dark)">
<link rel="icon" href="@ICON@">
<style>@CSS@</style></head><body>
<main>
@BODY@
</main>
<script>@SCRIPT@</script>
</body></html>
"""

# a small record; "%3A" keeps the page free of anything that looks like a link to another site
_ICON = ("data:image/svg+xml,<svg xmlns='http%3A//www.w3.org/2000/svg' viewBox='0 0 32 32'>"
         "<circle cx='16' cy='16' r='15' fill='%23111'/><circle cx='16' cy='16' r='6' fill='%23b9402f'/>"
         "<circle cx='16' cy='16' r='1.5' fill='%23fff'/></svg>")


def page(body: str, title: str = "vinyl2audio report", description: str = "") -> str:
    head = PAGE.replace("@TITLE@", html.escape(title)).replace("@DESCRIPTION@", html.escape(description))
    head = head.replace("@ICON@", html.escape(_ICON, quote=False))
    return head.replace("@CSS@", CSS).replace("@SCRIPT@", SCRIPT).replace("@BODY@", body)
