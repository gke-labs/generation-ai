// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

function init(rec) {
  const isDynamic = Boolean(new URLSearchParams(window.location.search).get('src'));

  if (isDynamic) {
    if (rec.notebook) {
      document.title = rec.notebook;
      const h1 = document.querySelector('header h1');
      if (h1) h1.textContent = rec.notebook;
    }

    const metaEl = document.getElementById('recorded-meta');
    if (metaEl) {
      const mins = Math.floor((rec.duration || 0) / 60);
      const secs = String(Math.floor((rec.duration || 0) % 60)).padStart(2, '0');
      metaEl.textContent = `recorded ${rec.recorded || 'unknown'} · real duration ${mins}m${secs}s`;
    }

    const abortedEl = document.getElementById('aborted');
    if (abortedEl) {
      if (rec.aborted) {
        abortedEl.textContent = ` · aborted: ${rec.aborted}`;
        abortedEl.style.color = '#b3261e';
      } else {
        abortedEl.textContent = '';
      }
    }
  }

  const events = rec.events || [];
  const spanByCell = new Map();
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    let span = spanByCell.get(e.cell);
    if (!span) {
      span = { cellIndex: e.cell, startIdx: i, inputIdx: null, endIdx: i + 1 };
      spanByCell.set(e.cell, span);
    } else {
      span.endIdx = i + 1;
    }
    if (e.type === 'input' && span.inputIdx === null) {
      span.inputIdx = i;
    }
  }

  const runnable = [];
  const runnablePosByCell = new Map();
  (rec.cells || []).forEach((c, i) => {
    if (c.type !== 'code') return;
    const span = spanByCell.get(i);
    if (span) runnable.push(span);
  });
  runnable.sort((a, b) => a.startIdx - b.startIdx);
  runnable.forEach((span, idx) => {
    runnablePosByCell.set(span.cellIndex, idx);
  });

  const main = document.getElementById('main');
  main.innerHTML = '';
  let codeNumber = 0;
  const cells = (rec.cells || []).map((c, i) => {
    const el = document.createElement('div');
    el.className = 'cell ' + c.type;
    el.id = 'cell-' + i;
    el.dataset.cellIndex = String(i);
    if (c.type === 'code') {
      codeNumber++;
      const spanIdx = runnablePosByCell.get(i);
      const gutter = document.createElement('div');
      gutter.className = 'gutter';

      const runBtn = document.createElement('button');
      runBtn.type = 'button';
      runBtn.className = 'cell-run';
      runBtn.textContent = '\u25B6';
      runBtn.setAttribute('aria-label', 'Run code cell ' + codeNumber);
      if (spanIdx !== undefined) {
        runBtn.title = 'Run this cell';
        runBtn.onclick = (ev) => {
          ev.stopPropagation();
          runCell(spanIdx);
        };
        el.onclick = (ev) => {
          if (ev.target && ev.target.closest && ev.target.closest('a, button')) return;
          selectSpan(spanIdx, false);
        };
      } else {
        runBtn.disabled = true;
        runBtn.title = 'Not executed in this recording';
      }

      const prompt = document.createElement('div');
      prompt.className = 'prompt';
      prompt.textContent = '[ ]:';
      gutter.appendChild(runBtn);
      gutter.appendChild(prompt);

      const input = document.createElement('div');
      input.className = 'input';
      input.innerHTML = '<pre class="highlight">' + c.html + '</pre>';

      const outputs = document.createElement('div');
      outputs.className = 'outputs';

      el.appendChild(gutter);
      el.appendChild(input);
      el.appendChild(outputs);
    } else {
      el.innerHTML = '<div class="prompt"></div><div class="body">' + c.html + '</div>';
    }
    main.appendChild(el);
    return el;
  });

  const seek = document.getElementById('seek');
  const timeEl = document.getElementById('time');
  const playBtn = document.getElementById('play');
  const speedEl = document.getElementById('speed');
  const gapEl = document.getElementById('gap');
  const followEl = document.getElementById('follow');
  const nextCellBtn = document.getElementById('next-cell');
  const prevCellBtn = document.getElementById('prev-cell');
  const resetBtn = document.getElementById('reset');
  const showAllBtn = document.getElementById('show-all');
  const cellProgressEl = document.getElementById('cell-progress');

  // Effective timeline: real gaps between events, each capped.
  let eff = [];
  function buildTimeline() {
    const cap = parseFloat(gapEl.value);
    eff = [];
    let acc = 0, prev = 0;
    for (const e of events) {
      acc += Math.min(Math.max(e.t - prev, 0), cap);
      prev = e.t;
      eff.push(acc);
    }
  }

  // Apply a stream chunk the way a notebook output area does: \r returns
  // to the start of the current line, \b deletes one character.
  function appendStream(pre, chunk) {
    let text = pre.textContent;
    for (const ch of chunk) {
      if (ch === '\r') {
        const nl = text.lastIndexOf('\n');
        text = text.slice(0, nl + 1);
      } else if (ch === '\b') {
        text = text.slice(0, -1);
      } else {
        text += ch;
      }
    }
    pre.textContent = text;
  }

  function fmt(s) {
    s = Math.max(0, Math.round(s));
    return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
  }

  let counts = {};
  let pendingClear = {};
  function reset() {
    counts = {};
    pendingClear = {};
    for (const el of cells) {
      el.classList.remove('running');
      const o = el.querySelector('.outputs');
      if (o) o.innerHTML = '';
      const p = el.querySelector('.prompt');
      if (p && el.classList.contains('code')) p.textContent = '[ ]:';
    }
  }

  function beforeOutput(cellIndex, out) {
    if (pendingClear[cellIndex]) {
      out.innerHTML = '';
      pendingClear[cellIndex] = false;
    }
  }

  function escapeAttrValue(val) {
    return typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(val) : val;
  }

  function apply(e, shouldScroll) {
    const el = cells[e.cell];
    if (!el) return;
    const out = el.querySelector('.outputs');
    const prompt = el.querySelector('.prompt');
    if (e.type === 'input') {
      el.classList.add('running');
      if (prompt) prompt.textContent = '[*]:';
      counts[e.cell] = e.count;
    } else if (e.type === 'status' && e.state === 'idle') {
      el.classList.remove('running');
      if (prompt && counts[e.cell] != null) prompt.textContent = '[' + counts[e.cell] + ']:';
    } else if (e.type === 'stream') {
      beforeOutput(e.cell, out);
      let pre = out.lastElementChild;
      if (!pre || !pre.classList.contains('stream') || !pre.classList.contains(e.name)) {
        pre = document.createElement('pre');
        pre.className = 'stream ' + e.name;
        out.appendChild(pre);
      }
      appendStream(pre, e.text);
    } else if (e.type === 'display' || e.type === 'update') {
      const existing = e.display_id ? main.querySelector('.display[data-display-id="' + escapeAttrValue(e.display_id) + '"]') : null;
      if (e.type === 'update') {
        if (existing) existing.innerHTML = e.html;
      } else {
        beforeOutput(e.cell, out);
        const d = document.createElement('div');
        d.className = 'display';
        if (e.display_id) d.dataset.displayId = e.display_id;
        d.innerHTML = e.html;
        out.appendChild(d);
      }
    } else if (e.type === 'error') {
      beforeOutput(e.cell, out);
      const pre = document.createElement('pre');
      pre.className = 'error';
      pre.textContent = e.text;
      out.appendChild(pre);
    } else if (e.type === 'clear') {
      if (e.wait) pendingClear[e.cell] = true;
      else {
        out.innerHTML = '';
        pendingClear[e.cell] = false;
      }
    }
    if (shouldScroll && followEl.checked && e.type !== 'status' && el.scrollIntoView) {
      el.scrollIntoView({ block: 'center', behavior: 'smooth' });
    }
  }

  let pos = 0;
  let clock = 0;
  let playing = false;
  let stopPos = null;
  let activeSpanIdx = null;
  let selectedSpanIdx = runnable.length ? 0 : -1;
  let last = null;
  let raf = null;

  function total() {
    return eff.length ? eff[eff.length - 1] : 0;
  }

  function stopPlayback() {
    playing = false;
    stopPos = null;
    activeSpanIdx = null;
    last = null;
    if (raf !== null) {
      cancelAnimationFrame(raf);
      raf = null;
    }
  }

  function completedCellCount() {
    let n = 0;
    for (const span of runnable) {
      if (pos >= span.endIdx) n++;
    }
    return n;
  }

  function updateTimeUI() {
    const tot = total();
    seek.value = tot ? String(Math.round(1000 * clock / tot)) : '0';
    const real = pos ? events[pos - 1].t : 0;
    timeEl.textContent = fmt(clock) + ' / ' + fmt(tot) + ' (real ' + fmt(real) + ')';
  }

  function updateControls() {
    const hasEvents = events.length > 0;
    const hasRunnable = runnable.length > 0;
    const done = completedCellCount();

    if (cellProgressEl) {
      cellProgressEl.textContent = hasRunnable ? `Cell ${done} / ${runnable.length}` : '0 cells';
    }
    if (playBtn) {
      playBtn.disabled = !hasEvents;
      if (playing) {
        playBtn.textContent = 'Pause';
      } else if (hasEvents && pos >= events.length) {
        playBtn.textContent = 'Replay';
      } else {
        playBtn.textContent = 'Play';
      }
    }
    if (nextCellBtn) {
      const canNext = hasRunnable && (
        (playing && activeSpanIdx !== null) ||
        (selectedSpanIdx >= 0 && selectedSpanIdx < runnable.length)
      );
      nextCellBtn.disabled = !canNext;
    }
    if (prevCellBtn) {
      prevCellBtn.disabled = !hasRunnable || (pos === 0 && selectedSpanIdx <= 0);
    }
    if (resetBtn) {
      resetBtn.disabled = !hasEvents || (pos === 0 && !playing && selectedSpanIdx <= 0);
    }
    if (showAllBtn) {
      showAllBtn.disabled = !hasEvents || (pos >= events.length && !playing);
    }
  }

  function selectSpan(idx, shouldScroll) {
    selectedSpanIdx = idx;
    for (const el of cells) {
      el.classList.remove('selected');
    }
    if (idx >= 0 && idx < runnable.length) {
      const el = cells[runnable[idx].cellIndex];
      if (el) {
        el.classList.add('selected');
        if (shouldScroll && followEl.checked && el.scrollIntoView) {
          el.scrollIntoView({ block: 'center', behavior: 'smooth' });
        }
      }
    }
    updateControls();
  }

  function syncSelectionFromPos() {
    if (!runnable.length) {
      selectSpan(-1, false);
      return;
    }
    let nextIdx = runnable.length;
    for (let i = 0; i < runnable.length; i++) {
      if (pos < runnable[i].endIdx) {
        nextIdx = i;
        break;
      }
    }
    selectSpan(nextIdx, false);
  }

  function seekToEventIndex(targetPos) {
    reset();
    const clamped = Math.max(0, Math.min(targetPos, events.length));
    for (let i = 0; i < clamped; i++) {
      apply(events[i], false);
    }
    pos = clamped;
    clock = clamped > 0 ? eff[clamped - 1] : 0;
    updateTimeUI();
  }

  function finishCellStep(finishedIdx) {
    const finishedSpan = runnable[finishedIdx];
    if (finishedSpan && finishedSpan.inputIdx === null) {
      const el = cells[finishedSpan.cellIndex];
      if (el) {
        el.classList.remove('running');
        if (counts[finishedSpan.cellIndex] == null) {
          const prompt = el.querySelector('.prompt');
          if (prompt) prompt.textContent = '[ ]:';
        }
      }
    }
    clock = pos > 0 ? eff[pos - 1] : 0;
    stopPlayback();
    const nextIdx = finishedIdx + 1 < runnable.length ? finishedIdx + 1 : runnable.length;
    selectSpan(nextIdx, false);
    updateTimeUI();
    updateControls();
  }

  function render(shouldScroll) {
    const limit = stopPos !== null ? stopPos : events.length;
    while (pos < limit && eff[pos] <= clock) {
      apply(events[pos++], shouldScroll);
    }
    if (stopPos !== null && pos >= stopPos) {
      finishCellStep(activeSpanIdx);
      return;
    }
    if (stopPos === null && pos >= events.length) {
      clock = total();
    }
    updateTimeUI();
    if (stopPos === null) {
      syncSelectionFromPos();
      if (pos >= events.length && playing) {
        stopPlayback();
        updateControls();
      }
    }
  }

  function tick(now) {
    if (!playing) return;
    if (last !== null) {
      clock += (now - last) / 1000 * parseFloat(speedEl.value);
    }
    last = now;
    render(true);
    if (playing) {
      raf = requestAnimationFrame(tick);
    }
  }

  function runCell(spanIdx) {
    if (spanIdx < 0 || spanIdx >= runnable.length) return;
    const span = runnable[spanIdx];
    stopPlayback();

    // Replay all prior events so earlier cells show their final outputs.
    seekToEventIndex(span.startIdx);
    selectSpan(spanIdx, true);

    stopPos = span.endIdx;
    activeSpanIdx = spanIdx;

    if (span.inputIdx !== null) {
      // Apply setup events through execute_input so [*] appears immediately.
      while (pos <= span.inputIdx) {
        apply(events[pos++], false);
      }
      clock = eff[span.inputIdx];
    } else {
      const el = cells[span.cellIndex];
      if (el) {
        el.classList.add('running');
        const prompt = el.querySelector('.prompt');
        if (prompt) prompt.textContent = '[*]:';
      }
      clock = eff[span.startIdx];
    }

    updateTimeUI();
    if (pos >= stopPos) {
      finishCellStep(spanIdx);
      return;
    }

    playing = true;
    last = null;
    updateControls();
    raf = requestAnimationFrame(tick);
  }

  function runNextCell() {
    if (!runnable.length) return;
    if (playing && activeSpanIdx !== null) {
      const currentIdx = activeSpanIdx;
      const currentEnd = runnable[currentIdx].endIdx;
      stopPlayback();
      seekToEventIndex(currentEnd);
      const nextIdx = currentIdx + 1;
      if (nextIdx < runnable.length) {
        runCell(nextIdx);
      } else {
        selectSpan(runnable.length, false);
        updateControls();
      }
      return;
    }
    if (playing && activeSpanIdx === null) {
      stopPlayback();
      syncSelectionFromPos();
    }
    if (selectedSpanIdx >= 0 && selectedSpanIdx < runnable.length) {
      runCell(selectedSpanIdx);
    }
  }

  function prevCell() {
    if (!runnable.length) return;
    stopPlayback();

    let lastStarted = -1;
    for (let i = 0; i < runnable.length; i++) {
      if (pos > runnable[i].startIdx) {
        lastStarted = i;
      }
    }

    if (lastStarted >= 0) {
      seekToEventIndex(runnable[lastStarted].startIdx);
      selectSpan(lastStarted, true);
    } else if (selectedSpanIdx > 0) {
      selectSpan(selectedSpanIdx - 1, true);
    }
    updateControls();
  }

  function resetNotebook() {
    stopPlayback();
    seekToEventIndex(0);
    selectSpan(runnable.length ? 0 : -1, true);
    updateControls();
  }

  function showAll() {
    if (!events.length) return;
    stopPlayback();
    seekToEventIndex(events.length);
    clock = total();
    updateTimeUI();
    selectSpan(runnable.length, false);
    updateControls();
  }

  playBtn.onclick = () => {
    if (!events.length) return;
    if (playing) {
      stopPlayback();
      updateControls();
      return;
    }
    if (pos >= events.length) {
      seekToEventIndex(0);
    }
    stopPos = null;
    activeSpanIdx = null;
    playing = true;
    last = null;
    updateControls();
    raf = requestAnimationFrame(tick);
  };

  if (nextCellBtn) nextCellBtn.onclick = runNextCell;
  if (prevCellBtn) prevCellBtn.onclick = prevCell;
  if (resetBtn) resetBtn.onclick = resetNotebook;
  if (showAllBtn) showAllBtn.onclick = showAll;

  seek.oninput = () => {
    const wasPlaying = playing;
    const wasContinuous = stopPos === null;
    if (playing && !wasContinuous) {
      stopPlayback();
    }
    if (parseFloat(seek.value) === 0) {
      seekToEventIndex(0);
    } else {
      const targetTime = total() * parseFloat(seek.value) / 1000;
      reset();
      pos = 0;
      clock = targetTime;
      while (pos < events.length && eff[pos] <= clock) {
        apply(events[pos++], false);
      }
      updateTimeUI();
    }
    syncSelectionFromPos();
    updateControls();
    if (wasPlaying && wasContinuous && pos >= events.length) {
      stopPlayback();
      updateControls();
    }
  };

  gapEl.onchange = () => {
    buildTimeline();
    clock = pos > 0 ? eff[pos - 1] : 0;
    updateTimeUI();
    updateControls();
  };

  buildTimeline();
  selectSpan(runnable.length ? 0 : -1, false);
  updateTimeUI();
  updateControls();
}

function showError(message) {
  const main = document.getElementById('main');
  if (!main) return;
  main.innerHTML = '';
  const cell = document.createElement('div');
  cell.className = 'cell';
  const prompt = document.createElement('div');
  prompt.className = 'prompt';
  const outputs = document.createElement('div');
  outputs.className = 'outputs';
  const pre = document.createElement('pre');
  pre.className = 'error';
  pre.textContent = message;
  outputs.appendChild(pre);
  cell.appendChild(prompt);
  cell.appendChild(outputs);
  main.appendChild(cell);
}

function loadRecording() {
  const params = new URLSearchParams(window.location.search);
  const src = params.get('src');
  if (src) {
    let url;
    try {
      url = new URL(src, window.location.href);
    } catch {
      showError(`Invalid recording URL: ${src}`);
      return;
    }

    if (url.protocol !== 'http:' && url.protocol !== 'https:' &&
        !(window.location.protocol === 'file:' && url.protocol === 'file:')) {
      showError('Recording URL must be http or https');
      return;
    }

    if (window.location.origin && window.location.origin !== 'null') {
      if (url.origin !== window.location.origin) {
        showError('Recording URL must be from the same origin');
        return;
      }
    }

    fetch(url.href)
      .then(r => {
        if (!r.ok) throw new Error(`HTTP ${r.status} ${r.statusText}`);
        return r.json();
      })
      .then(init)
      .catch(err => {
        console.error(err);
        document.title = 'Failed to load recording';
        const h1 = document.querySelector('header h1');
        if (h1) h1.textContent = 'Failed to load recording';
        const abortedEl = document.getElementById('aborted');
        if (abortedEl) abortedEl.textContent = '';
        const metaEl = document.getElementById('recorded-meta');
        if (metaEl) metaEl.textContent = '';
        showError(`Failed to load ${src}: ${err.message}`);
      });
    return;
  }

  const el = document.getElementById('recording');
  if (el) {
    const text = el.textContent.trim();
    if (text) {
      try {
        init(JSON.parse(text));
        return;
      } catch (err) {
        console.error(err);
        showError(`Failed to parse embedded recording: ${err.message}`);
        return;
      }
    }
  }

  const main = document.getElementById('main');
  if (main) {
    main.innerHTML = '<div class="cell"><div class="prompt"></div><div class="outputs"><pre class="display">No recording loaded. Specify ?src=&lt;recording.json&gt; in the URL.</pre></div></div>';
  }
}

document.addEventListener('keydown', (ev) => {
  const tag = ev.target && ev.target.tagName;
  if (tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA') return;
  if (ev.key === 'Enter' && ev.shiftKey) {
    ev.preventDefault();
    const nextBtn = document.getElementById('next-cell');
    if (nextBtn && !nextBtn.disabled) nextBtn.click();
    return;
  }
  if (ev.code === 'Space') {
    ev.preventDefault();
    const playBtn = document.getElementById('play');
    if (playBtn && !playBtn.disabled) playBtn.click();
  }
});

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', loadRecording);
} else {
  loadRecording();
}
