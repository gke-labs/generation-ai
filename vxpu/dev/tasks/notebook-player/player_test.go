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

package notebookplayer_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestPlayerAssetsMarkupAndZeroExternalDeps(t *testing.T) {
	htmlBytes, err := os.ReadFile("player.html")
	if err != nil {
		t.Fatalf("read player.html: %v", err)
	}
	cssBytes, err := os.ReadFile("player.css")
	if err != nil {
		t.Fatalf("read player.css: %v", err)
	}
	jsBytes, err := os.ReadFile("player.js")
	if err != nil {
		t.Fatalf("read player.js: %v", err)
	}

	htmlText := string(htmlBytes)
	requiredMarkup := []string{
		`__TITLE__`,
		`__RECORDED__`,
		`__DURATION__`,
		`__ABORTED__`,
		`<link rel="stylesheet" href="player.css">`,
		`<script id="recording" type="application/json"></script>`,
		`<script src="player.js"></script>`,
		`id="next-cell"`,
		`id="prev-cell"`,
		`id="reset"`,
		`id="show-all"`,
		`id="cell-progress"`,
		`id="play"`,
		`id="speed"`,
		`id="gap"`,
		`id="seek"`,
		`id="time"`,
		`id="follow"`,
	}
	for _, want := range requiredMarkup {
		if !strings.Contains(htmlText, want) {
			t.Errorf("player.html missing required markup %q", want)
		}
	}

	// Ensure player assets have no external URL dependencies.
	externalURLRe := regexp.MustCompile(`https?://`)
	for name, content := range map[string]string{
		"player.html": htmlText,
		"player.css":  string(cssBytes),
		"player.js":   string(jsBytes),
	} {
		// Ignore the Apache license header URL.
		body := strings.ReplaceAll(content, "http://www.apache.org/licenses/LICENSE-2.0", "")
		if loc := externalURLRe.FindString(body); loc != "" {
			t.Errorf("%s contains external URL prefix %q", name, loc)
		}
	}
}

func TestRecordNotebookRunPlayerGeneration(t *testing.T) {
	pythonBin, err := exec.LookPath("python3")
	if err != nil {
		t.Skipf("python3 not available: %v", err)
	}

	tmpDir := t.TempDir()
	script := `
import importlib.machinery
import importlib.util
import os
import sys

recorder_path = os.path.abspath(os.path.join("..", "record-notebook-run"))
loader = importlib.machinery.SourceFileLoader("record_notebook_run", recorder_path)
spec = importlib.util.spec_from_loader("record_notebook_run", loader)
mod = importlib.util.module_from_spec(spec)
loader.exec_module(mod)

assets = mod.load_player_assets()
recording = {
    "format": "vxpu-notebook-recording/v1",
    "notebook": "demo's <notebook>.ipynb",
    "recorded": "2026-12-05T12:00:00+00:00",
    "duration": 125.4,
    "errors": 0,
    "aborted": None,
    "cells": [
        {"type": "markdown", "html": "<h1>Demo</h1>"},
        {"type": "code", "source": "print('</script><!--')", "html": "<span>print</span>"},
    ],
    "events": [
        {"type": "input", "count": 1, "t": 0.1, "cell": 1},
        {"type": "stream", "name": "stdout", "text": "</script><!--ok\n", "t": 0.2, "cell": 1},
        {"type": "status", "state": "idle", "t": 0.3, "cell": 1},
    ],
}

out_dir = sys.argv[1]
standalone_path = os.path.join(out_dir, "standalone.html")
shared_root_path = os.path.join(out_dir, "shared-root.html")
shared_prefix_path = os.path.join(out_dir, "shared-prefix.html")

mod.write_player(recording, standalone_path, assets)
mod.write_player(recording, shared_root_path, assets, shared_assets="/")
mod.write_player(recording, shared_prefix_path, assets, shared_assets="/assets/player")
`
	cmd := exec.Command(pythonBin, "-c", script, tmpDir)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("python3 player generation failed: %v\n%s", err, out)
	}

	standaloneBytes, err := os.ReadFile(filepath.Join(tmpDir, "standalone.html"))
	if err != nil {
		t.Fatalf("read standalone.html: %v", err)
	}
	standalone := string(standaloneBytes)

	jsBytes, err := os.ReadFile("player.js")
	if err != nil {
		t.Fatalf("read player.js: %v", err)
	}
	cssBytes, err := os.ReadFile("player.css")
	if err != nil {
		t.Fatalf("read player.css: %v", err)
	}

	if !strings.Contains(standalone, "<style>\n"+string(cssBytes)+"\n</style>") {
		t.Error("standalone.html does not inline player.css verbatim")
	}
	if !strings.Contains(standalone, "<script>\n"+string(jsBytes)+"\n</script>") {
		t.Error("standalone.html does not inline player.js verbatim")
	}
	if !strings.Contains(standalone, "2m05s") {
		t.Error("standalone.html missing formatted duration 2m05s")
	}
	if !strings.Contains(standalone, `\u003c/script>\u003c!--ok`) {
		t.Error("standalone.html did not escape < in embedded recording JSON")
	}
	for _, id := range []string{`id="next-cell"`, `id="prev-cell"`, `id="reset"`, `id="show-all"`, `id="play"`} {
		if !strings.Contains(standalone, id) {
			t.Errorf("standalone.html missing control %s", id)
		}
	}

	sharedRootBytes, err := os.ReadFile(filepath.Join(tmpDir, "shared-root.html"))
	if err != nil {
		t.Fatalf("read shared-root.html: %v", err)
	}
	sharedRoot := string(sharedRootBytes)
	if !strings.Contains(sharedRoot, `<link rel="stylesheet" href="/player.css">`) ||
		!strings.Contains(sharedRoot, `<script src="/player.js"></script>`) {
		t.Error("shared-root.html missing normalized /player.css and /player.js links")
	}

	sharedPrefixBytes, err := os.ReadFile(filepath.Join(tmpDir, "shared-prefix.html"))
	if err != nil {
		t.Fatalf("read shared-prefix.html: %v", err)
	}
	sharedPrefix := string(sharedPrefixBytes)
	if !strings.Contains(sharedPrefix, `<link rel="stylesheet" href="/assets/player/player.css">`) ||
		!strings.Contains(sharedPrefix, `<script src="/assets/player/player.js"></script>`) {
		t.Error("shared-prefix.html missing normalized /assets/player/ links")
	}
}

func TestRecordNotebookRunErrorReporting(t *testing.T) {
	pythonBin, err := exec.LookPath("python3")
	if err != nil {
		t.Skipf("python3 not available: %v", err)
	}

	script := `
import contextlib
import importlib.machinery
import importlib.util
import io
import os
import sys
import types

recorder_path = os.path.abspath(os.path.join("..", "record-notebook-run"))
loader = importlib.machinery.SourceFileLoader("record_notebook_run", recorder_path)
spec = importlib.util.spec_from_loader("record_notebook_run", loader)
mod = importlib.util.module_from_spec(spec)
loader.exec_module(mod)


class CellExecutionError(Exception):
    def __init__(self, traceback_text, ename, evalue):
        super().__init__(traceback_text)
        self.traceback = traceback_text
        self.ename = ename
        self.evalue = evalue


class CellTimeoutError(Exception):
    pass


class DeadKernelError(Exception):
    pass


class FakeNotebookClient:
    behavior = None

    def __init__(self, nb, **kwargs):
        self.nb = nb
        self.kwargs = kwargs

    def process_message(self, msg, cell, cell_index):
        return msg

    def execute(self):
        return self.behavior(self)


nbclient_mod = types.ModuleType("nbclient")
nbclient_mod.NotebookClient = FakeNotebookClient
nbclient_exc = types.ModuleType("nbclient.exceptions")
nbclient_exc.CellExecutionError = CellExecutionError
nbclient_exc.CellTimeoutError = CellTimeoutError
nbclient_exc.DeadKernelError = DeadKernelError

nbformat_mod = types.ModuleType("nbformat")


def fake_read(path, as_version=4):
    cell0 = types.SimpleNamespace(cell_type="code", source="x = 1")
    cell1 = types.SimpleNamespace(cell_type="code", source="run_rpc()")
    cell2 = types.SimpleNamespace(cell_type="code", source="fail_rpc()")
    return types.SimpleNamespace(cells=[cell0, cell1, cell2], metadata={})


nbformat_mod.read = fake_read

pygments_mod = types.ModuleType("pygments")
pygments_mod.highlight = lambda src, lexer, fmt: src
pygments_fmt = types.ModuleType("pygments.formatters")
pygments_fmt.HtmlFormatter = lambda nowrap=True: object()
pygments_lex = types.ModuleType("pygments.lexers")
pygments_lex.PythonLexer = lambda: object()

sys.modules["nbclient"] = nbclient_mod
sys.modules["nbclient.exceptions"] = nbclient_exc
sys.modules["nbformat"] = nbformat_mod
sys.modules["pygments"] = pygments_mod
sys.modules["pygments.formatters"] = pygments_fmt
sys.modules["pygments.lexers"] = pygments_lex

grpc_evalue = (
    "<_InactiveRpcError of RPC that terminated with:\n"
    "\tstatus = StatusCode.INTERNAL\n"
    '\tdetails = "worker crashed on op"\n'
    '\tdebug_error_string = "UNKNOWN:peer reset"\n'
    ">"
)
grpc_traceback_lines = [
    "\x1b[0;31m---------------------------------------------------------------------------\x1b[0m",
    "\x1b[0;31m_InactiveRpcError\x1b[0m                         Traceback (most recent call last)",
    "Cell In[3], line 1\n----> 1 fail_rpc()",
    f"\x1b[0;31m_InactiveRpcError\x1b[0m: {grpc_evalue}",
]


def run_grpc_abort(client):
    client.process_message(
        {
            "msg_type": "error",
            "content": {
                "ename": "_InactiveRpcError",
                "evalue": grpc_evalue,
                "traceback": grpc_traceback_lines,
            },
        },
        client.nb.cells[2],
        2,
    )
    raise CellExecutionError(
        "An error occurred while executing the following cell:\n"
        + "\n".join(grpc_traceback_lines),
        "_InactiveRpcError",
        grpc_evalue,
    )


FakeNotebookClient.behavior = staticmethod(run_grpc_abort)
buf = io.StringIO()
with contextlib.redirect_stderr(buf):
    rec = mod.record("demo.ipynb", 60, "python3", allow_errors=False)
stderr = buf.getvalue()

assert rec["errors"] == 1, rec
assert rec["aborted"] is not None, rec
assert "\n" not in rec["aborted"], rec["aborted"]
assert rec["aborted"] != "CellExecutionError: >", rec["aborted"]
assert "_InactiveRpcError" in rec["aborted"], rec["aborted"]
assert "StatusCode.INTERNAL" in rec["aborted"], rec["aborted"]
assert "\x1b[" not in stderr, stderr
assert "cell 2 error:\n" in stderr, stderr
assert "status = StatusCode.INTERNAL" in stderr, stderr
assert 'details = "worker crashed on op"' in stderr, stderr
assert 'debug_error_string = "UNKNOWN:peer reset"' in stderr, stderr
assert "\n>\n" in stderr, stderr
assert stderr.count("Traceback (most recent call last)") == 1, stderr


def run_allowed_error(client):
    client.process_message(
        {
            "msg_type": "error",
            "content": {
                "ename": "_InactiveRpcError",
                "evalue": grpc_evalue,
                "traceback": grpc_traceback_lines,
            },
        },
        client.nb.cells[1],
        1,
    )


FakeNotebookClient.behavior = staticmethod(run_allowed_error)
buf = io.StringIO()
with contextlib.redirect_stderr(buf):
    rec = mod.record("demo.ipynb", 60, "python3", allow_errors=True)
stderr = buf.getvalue()

assert rec["errors"] == 1, rec
assert rec["aborted"] is None, rec
assert "cell 1 error:\n" in stderr, stderr
assert 'details = "worker crashed on op"' in stderr, stderr


def run_timeout(client):
    raise CellTimeoutError(
        "\x1b[31mA cell timed out while it was being executed, after 60 seconds.\x1b[0m\n"
        "The message was: Cell execution timed out.\n"
        "Cell source: wait_forever()"
    )


FakeNotebookClient.behavior = staticmethod(run_timeout)
buf = io.StringIO()
with contextlib.redirect_stderr(buf):
    rec = mod.record("demo.ipynb", 60, "python3", allow_errors=False)
stderr = buf.getvalue()

assert rec["errors"] == 0, rec
assert rec["aborted"] == "CellTimeoutError: A cell timed out while it was being executed, after 60 seconds.", rec["aborted"]
assert "\x1b[" not in stderr, stderr
assert "The message was: Cell execution timed out." in stderr, stderr
assert "Cell source: wait_forever()" in stderr, stderr


FakeNotebookClient.behavior = staticmethod(lambda client: None)
buf = io.StringIO()
with contextlib.redirect_stderr(buf):
    rec = mod.record("demo.ipynb", 60, "python3", allow_errors=False)
assert rec["errors"] == 0, rec
assert rec["aborted"] is None, rec
assert buf.getvalue() == "", buf.getvalue()
`
	cmd := exec.Command(pythonBin, "-c", script)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("record-notebook-run error reporting test failed: %v\n%s", err, out)
	}
}

func TestPlayerInteractiveStepThroughBehavior(t *testing.T) {
	nodeBin, err := exec.LookPath("node")
	if err != nil {
		t.Skipf("node not available: %v", err)
	}

	// Verify JavaScript syntax first.
	checkCmd := exec.Command(nodeBin, "--check", "player.js")
	if out, err := checkCmd.CombinedOutput(); err != nil {
		t.Fatalf("node --check player.js failed: %v\n%s", err, out)
	}

	// Run behavioral tests against player.js using a minimal DOM and rAF harness.
	harness := `
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

class ClassList {
  constructor(el) { this.el = el; }
  _set() { return new Set((this.el.className || '').split(/\s+/).filter(Boolean)); }
  _write(s) { this.el.className = Array.from(s).join(' '); }
  add(...names) { const s = this._set(); names.forEach(n => s.add(n)); this._write(s); }
  remove(...names) { const s = this._set(); names.forEach(n => s.delete(n)); this._write(s); }
  contains(name) { return this._set().has(name); }
}

function matchesSelector(el, sel) {
  if (!el || !el.tagName) return false;
  const attrMatch = sel.match(/^\.([a-zA-Z0-9_-]+)\[data-display-id="([^"]+)"\]$/);
  if (attrMatch) {
    return el.classList.contains(attrMatch[1]) && el.dataset.displayId === attrMatch[2];
  }
  if (sel.startsWith('.')) return el.classList.contains(sel.slice(1));
  if (sel.startsWith('#')) return el.id === sel.slice(1);
  return el.tagName.toLowerCase() === sel.toLowerCase();
}

class Element {
  constructor(tagName, id = '') {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.className = '';
    this.classList = new ClassList(this);
    this.children = [];
    this.parentNode = null;
    this.dataset = {};
    this.attributes = {};
    this.style = {};
    this.disabled = false;
    this.checked = false;
    this.value = '';
    this.title = '';
    this.onclick = null;
    this.oninput = null;
    this.onchange = null;
    this._text = '';
    this._html = '';
    this.scrolled = 0;
  }
  get textContent() {
    if (this.children.length === 0) return this._text;
    return this.children.map(c => c.textContent).join('');
  }
  set textContent(v) {
    this.children = [];
    this._text = String(v);
    this._html = '';
  }
  get innerHTML() {
    if (this.children.length === 0) return this._html || this._text;
    return this.children.map(c => c.innerHTML).join('');
  }
  set innerHTML(v) {
    this.children = [];
    this._html = String(v);
    this._text = '';
  }
  get lastElementChild() {
    return this.children.length ? this.children[this.children.length - 1] : null;
  }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k]; }
  scrollIntoView() { this.scrolled++; }
  closest(sel) {
    const parts = sel.split(',').map(s => s.trim());
    let cur = this;
    while (cur) {
      if (parts.some(p => matchesSelector(cur, p))) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  querySelector(sel) {
    for (const child of this.children) {
      if (matchesSelector(child, sel)) return child;
      const found = child.querySelector(sel);
      if (found) return found;
    }
    return null;
  }
  click() {
    if (this.disabled) return;
    let stopped = false;
    const ev = {
      target: this,
      stopPropagation() { stopped = true; },
      preventDefault() {},
    };
    let cur = this;
    while (cur && !stopped) {
      if (typeof cur.onclick === 'function') cur.onclick(ev);
      cur = cur.parentNode;
    }
  }
}

const byId = new Map();
function makeEl(tag, id, extra = {}) {
  const el = new Element(tag, id);
  Object.assign(el, extra);
  byId.set(id, el);
  return el;
}

const h1 = new Element('h1');
const main = makeEl('main', 'main');
const nextBtn = makeEl('button', 'next-cell');
const prevBtn = makeEl('button', 'prev-cell');
const resetBtn = makeEl('button', 'reset');
const showAllBtn = makeEl('button', 'show-all');
const cellProgress = makeEl('span', 'cell-progress');
const playBtn = makeEl('button', 'play', { textContent: 'Play' });
const speedEl = makeEl('select', 'speed', { value: '1' });
const gapEl = makeEl('select', 'gap', { value: '2' });
const seekEl = makeEl('input', 'seek', { value: '0' });
const timeEl = makeEl('span', 'time');
const followEl = makeEl('input', 'follow', { checked: true });
const recordedMeta = makeEl('span', 'recorded-meta');
const abortedEl = makeEl('span', 'aborted');

const recording = {
  format: 'vxpu-notebook-recording/v1',
  notebook: 'step-test.ipynb',
  recorded: '2026-12-05T12:00:00+00:00',
  duration: 65.0,
  errors: 0,
  aborted: 'CellExecutionError: boom',
  cells: [
    { type: 'markdown', html: '<h1>Title</h1>' },
    { type: 'code', source: 'print("cell0")', html: 'print("cell0")' },
    { type: 'code', source: 'stream()', html: 'stream()' },
    { type: 'code', source: 'final()', html: 'final()' },
    { type: 'code', source: 'never_ran()', html: 'never_ran()' },
  ],
  events: [
    // Cell 1 (first code cell): finishes at t=1.0
    { type: 'status', state: 'busy', t: 0.0, cell: 1 },
    { type: 'input', count: 1, t: 0.0, cell: 1 },
    { type: 'stream', name: 'stdout', text: 'step 1\rstep 2\n', t: 0.4, cell: 1 },
    { type: 'display', html: '<b>v1</b>', display_id: 'd1', t: 0.8, cell: 1 },
    { type: 'status', state: 'idle', t: 1.0, cell: 1 },
    // Cell 2 (second code cell): starts at exact same t=1.0 to verify zero-gap boundary isolation,
    // then has a 60s idle gap before output (capped at 2s by gap=2).
    { type: 'status', state: 'busy', t: 1.0, cell: 2 },
    { type: 'input', count: 2, t: 1.0, cell: 2 },
    { type: 'stream', name: 'stdout', text: 'tok1 ', t: 61.0, cell: 2 },
    { type: 'update', html: '<b>v2</b>', display_id: 'd1', t: 61.5, cell: 2 },
    { type: 'stream', name: 'stdout', text: 'tok2\n', t: 62.0, cell: 2 },
    { type: 'status', state: 'idle', t: 62.1, cell: 2 },
    // Cell 3 (third code cell): uses clear(wait=True) then output.
    { type: 'status', state: 'busy', t: 63.0, cell: 3 },
    { type: 'input', count: 3, t: 63.0, cell: 3 },
    { type: 'stream', name: 'stdout', text: 'temp\n', t: 63.2, cell: 3 },
    { type: 'clear', wait: true, t: 63.4, cell: 3 },
    { type: 'stream', name: 'stdout', text: 'done\n', t: 63.6, cell: 3 },
    { type: 'status', state: 'idle', t: 63.8, cell: 3 },
    // Cell 4 has no events (aborted before reaching it).
  ],
};

const recEl = makeEl('script', 'recording', { textContent: JSON.stringify(recording) });

const listeners = {};
let nowMs = 0;
let nextRafId = 1;
const rafQueue = new Map();

const sandbox = {
  console,
  URL,
  URLSearchParams,
  CSS: { escape: (s) => s },
  window: { location: { search: '', href: 'http://localhost/player.html', protocol: 'http:', origin: 'http://localhost' } },
  document: {
    title: '',
    readyState: 'complete',
    getElementById: (id) => byId.get(id) || null,
    querySelector: (sel) => (sel === 'header h1' ? h1 : main.querySelector(sel)),
    createElement: (tag) => new Element(tag),
    addEventListener: (name, fn) => {
      listeners[name] = listeners[name] || [];
      listeners[name].push(fn);
    },
  },
  requestAnimationFrame: (cb) => {
    const id = nextRafId++;
    rafQueue.set(id, cb);
    return id;
  },
  cancelAnimationFrame: (id) => {
    rafQueue.delete(id);
  },
};

function stepFrames(ms, step = 100) {
  const end = nowMs + ms;
  while (nowMs <= end && rafQueue.size > 0) {
    const entries = Array.from(rafQueue.entries());
    rafQueue.clear();
    for (const [, cb] of entries) cb(nowMs);
    if (nowMs === end) break;
    nowMs = Math.min(end, nowMs + step);
  }
}

function dispatchKey(key, code, shiftKey = false) {
  let prevented = false;
  const ev = {
    key,
    code,
    shiftKey,
    target: { tagName: 'BODY' },
    preventDefault() { prevented = true; },
  };
  for (const fn of (listeners.keydown || [])) fn(ev);
  return prevented;
}

const playerJS = fs.readFileSync('player.js', 'utf8');
vm.runInNewContext(playerJS, sandbox, { filename: 'player.js' });

const cellEls = main.children;
assert.strictEqual(cellEls.length, 5, 'expected 5 rendered cells');
const c1 = cellEls[1];
const c2 = cellEls[2];
const c3 = cellEls[3];
const c4 = cellEls[4];

// 1. Initial fresh state.
assert.strictEqual(c1.classList.contains('selected'), true, 'first code cell should be selected initially');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(c1.querySelector('.outputs').textContent, '');
assert.strictEqual(c4.querySelector('.cell-run').disabled, true, 'unexecuted cell run button must be disabled');
assert.strictEqual(prevBtn.disabled, true, 'prev button disabled at start');
assert.strictEqual(resetBtn.disabled, true, 'reset button disabled at start');
assert.strictEqual(nextBtn.disabled, false, 'next button enabled at start');
assert.strictEqual(cellProgress.textContent, 'Cell 0 / 3');

// Changing gap while paused at pos === 0 must not apply t=0 events.
gapEl.value = '5';
gapEl.onchange();
assert.strictEqual(c1.classList.contains('running'), false, 'changing gap at start must not start cell 1');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(cellProgress.textContent, 'Cell 0 / 3');
gapEl.value = '2';
gapEl.onchange();

// 2. Shift+Enter runs cell 1, shows [*] immediately, streams output, pauses cleanly without bleeding into cell 2.
assert.strictEqual(dispatchKey('Enter', 'Enter', true), true, 'Shift+Enter should be handled');
assert.strictEqual(c1.classList.contains('running'), true, 'cell 1 should be running immediately');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[*]:', 'cell 1 should show [*] immediately');
assert.strictEqual(c2.classList.contains('running'), false, 'cell 2 must not start while cell 1 runs');

stepFrames(1500, 100);
assert.strictEqual(rafQueue.size, 0, 'playback must pause cleanly at end of cell 1');
assert.strictEqual(c1.classList.contains('running'), false, 'cell 1 should finish');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[1]:');
assert.strictEqual(c1.querySelector('.outputs').querySelector('.stream').textContent, 'step 2\n', 'CR overwrite must work');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[ ]:', 'cell 2 must not bleed even with same timestamp');
assert.strictEqual(c2.classList.contains('selected'), true, 'selection should advance to cell 2');
assert.strictEqual(cellProgress.textContent, 'Cell 1 / 3');
assert.strictEqual(prevBtn.disabled, false);

// Changing gap while paused between cells must keep cell 1 finished and not jump into cell 2.
gapEl.value = '5';
gapEl.onchange();
assert.strictEqual(c1.querySelector('.prompt').textContent, '[1]:');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(c2.querySelector('.outputs').textContent, '');
assert.strictEqual(c2.classList.contains('selected'), true);
assert.strictEqual(cellProgress.textContent, 'Cell 1 / 3');
gapEl.value = '0.5';
gapEl.onchange();
assert.strictEqual(c1.querySelector('.prompt').textContent, '[1]:');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(cellProgress.textContent, 'Cell 1 / 3');
gapEl.value = '2';
gapEl.onchange();

// 3. Run cell 2 via Next button: verify 60s gap is capped at 2s and updates display_id in cell 1.
nextBtn.click();
assert.strictEqual(c2.classList.contains('running'), true);
assert.strictEqual(c2.querySelector('.prompt').textContent, '[*]:');
// Advance 1.5s: still within 2s capped idle gap, no output yet.
stepFrames(1500, 250);
assert.strictEqual(c2.querySelector('.outputs').textContent, '', 'output should wait for capped 2s gap');
assert.strictEqual(c2.classList.contains('running'), true);
// Advance another 2s: finishes streaming tok1 + tok2 and updates cell 1 display.
stepFrames(2000, 200);
assert.strictEqual(rafQueue.size, 0, 'playback must pause cleanly at end of cell 2');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[2]:');
assert.strictEqual(c2.querySelector('.outputs').textContent, 'tok1 tok2\n');
assert.strictEqual(c1.querySelector('.outputs').querySelector('.display').innerHTML, '<b>v2</b>');
assert.strictEqual(c3.classList.contains('selected'), true);
assert.strictEqual(cellProgress.textContent, 'Cell 2 / 3');

// 4. Reset clears outputs back to fresh notebook.
resetBtn.click();
assert.strictEqual(c1.querySelector('.outputs').textContent, '');
assert.strictEqual(c2.querySelector('.outputs').textContent, '');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(c1.classList.contains('selected'), true);
assert.strictEqual(cellProgress.textContent, 'Cell 0 / 3');
assert.strictEqual(prevBtn.disabled, true);

// 5. Per-cell Run button on cell 3 from fresh start ensures cells 1 & 2 final outputs are shown, then replays cell 3.
c3.querySelector('.cell-run').click();
assert.strictEqual(c1.querySelector('.prompt').textContent, '[1]:', 'prior cell 1 must show final prompt');
assert.strictEqual(c1.querySelector('.outputs').querySelector('.display').innerHTML, '<b>v2</b>', 'prior cell 1 display must include cell 2 update');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[2]:', 'prior cell 2 must show final prompt');
assert.strictEqual(c2.querySelector('.outputs').textContent, 'tok1 tok2\n', 'prior cell 2 must show final output');
assert.strictEqual(c3.classList.contains('running'), true, 'cell 3 should be running');
assert.strictEqual(c3.querySelector('.prompt').textContent, '[*]:');

stepFrames(1500, 100);
assert.strictEqual(rafQueue.size, 0, 'cell 3 should pause cleanly when finished');
assert.strictEqual(c3.querySelector('.prompt').textContent, '[3]:');
assert.strictEqual(c3.querySelector('.outputs').textContent, 'done\n', 'clear(wait=True) should replace temp with done');
assert.strictEqual(cellProgress.textContent, 'Cell 3 / 3');
assert.strictEqual(nextBtn.disabled, true, 'next button disabled after last cell completes');
assert.strictEqual(playBtn.textContent, 'Replay');

// 6. Click cell 2 to select (without running), then Shift+Enter replays cell 2 (clearing cell 3).
c2.click();
assert.strictEqual(c2.classList.contains('selected'), true, 'clicking cell 2 selects it');
assert.strictEqual(c3.querySelector('.prompt').textContent, '[3]:', 'selecting cell 2 alone does not alter outputs');
assert.strictEqual(nextBtn.disabled, false, 'selecting cell 2 re-enables Run Cell / Shift+Enter');

dispatchKey('Enter', 'Enter', true);
assert.strictEqual(c2.classList.contains('running'), true, 'Shift+Enter replays selected cell 2');
assert.strictEqual(c3.querySelector('.outputs').textContent, '', 'later cell 3 cleared when replaying cell 2');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[1]:', 'prior cell 1 preserved');

// Pressing Shift+Enter while cell 2 is still running finishes cell 2 and starts cell 3 immediately.
dispatchKey('Enter', 'Enter', true);
assert.strictEqual(c2.classList.contains('running'), false, 'cell 2 snapped to completion');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[2]:');
assert.strictEqual(c2.querySelector('.outputs').textContent, 'tok1 tok2\n');
assert.strictEqual(c3.classList.contains('running'), true, 'cell 3 started immediately');
assert.strictEqual(c3.querySelector('.prompt').textContent, '[*]:');
stepFrames(1500, 100);
assert.strictEqual(c3.querySelector('.prompt').textContent, '[3]:');

// 7. Prev Cell steps backward one cell at a time.
prevBtn.click();
assert.strictEqual(c3.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(c3.querySelector('.outputs').textContent, '');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[2]:');
assert.strictEqual(c3.classList.contains('selected'), true);
assert.strictEqual(cellProgress.textContent, 'Cell 2 / 3');

prevBtn.click();
assert.strictEqual(c2.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[1]:');
assert.strictEqual(c2.classList.contains('selected'), true);
assert.strictEqual(cellProgress.textContent, 'Cell 1 / 3');

prevBtn.click();
assert.strictEqual(c1.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(c1.classList.contains('selected'), true);
assert.strictEqual(cellProgress.textContent, 'Cell 0 / 3');
assert.strictEqual(prevBtn.disabled, true);

// 8. Show All jumps straight to completed notebook.
showAllBtn.click();
assert.strictEqual(c1.querySelector('.prompt').textContent, '[1]:');
assert.strictEqual(c2.querySelector('.prompt').textContent, '[2]:');
assert.strictEqual(c3.querySelector('.prompt').textContent, '[3]:');
assert.strictEqual(c3.querySelector('.outputs').textContent, 'done\n');
assert.strictEqual(seekEl.value, '1000');
assert.strictEqual(playBtn.textContent, 'Replay');
assert.strictEqual(showAllBtn.disabled, true);

// 9. Continuous playback (Space / Play / Pause / Scrubber) still works end-to-end.
resetBtn.click();
assert.strictEqual(dispatchKey(' ', 'Space', false), true, 'Space toggles continuous play');
assert.strictEqual(playBtn.textContent, 'Pause');
// Overshoot total duration in a large frame step at 4x speed.
speedEl.value = '4';
stepFrames(5000, 2500);
assert.strictEqual(rafQueue.size, 0, 'continuous playback stops at end');
assert.strictEqual(playBtn.textContent, 'Replay');
assert.strictEqual(seekEl.value, '1000', 'seek slider must clamp to 1000 after overshot continuous frame');
assert.strictEqual(c3.querySelector('.outputs').textContent, 'done\n');
assert.strictEqual(cellProgress.textContent, 'Cell 3 / 3');
speedEl.value = '1';

// Scrubbing to 0 resets outputs, clears running state, and restores [ ]: prompt.
seekEl.value = '0';
seekEl.oninput();
assert.strictEqual(c1.querySelector('.outputs').textContent, '');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[ ]:', 'scrubbing to 0 must restore [ ]: prompt');
assert.strictEqual(c1.classList.contains('running'), false, 'scrubbing to 0 must not leave cell 1 running');
assert.strictEqual(c1.classList.contains('selected'), true);
assert.strictEqual(cellProgress.textContent, 'Cell 0 / 3');

// 10. Finishing a cell with a large overshot frame clamps clock cleanly so Play does not skip ahead.
speedEl.value = '16';
nextBtn.click();
stepFrames(2000, 1000);
assert.strictEqual(rafQueue.size, 0, 'cell 1 finishes and pauses on overshot frame');
assert.strictEqual(c1.querySelector('.prompt').textContent, '[1]:');
assert.strictEqual(c2.querySelector('.outputs').textContent, '');
// Clicking Play immediately after cell 1 must resume from end of cell 1, not snap into cell 2 outputs.
speedEl.value = '1';
playBtn.click();
stepFrames(1000, 500);
assert.strictEqual(c2.querySelector('.outputs').textContent, '', 'Play after cell 1 must respect capped 2s gap');
playBtn.click(); // pause

// Overshooting the final cell must clamp seek slider to 1000.
speedEl.value = '16';
c3.querySelector('.cell-run').click();
stepFrames(2000, 1000);
assert.strictEqual(rafQueue.size, 0);
assert.strictEqual(seekEl.value, '1000', 'overshooting last cell must clamp seek value to 1000');
speedEl.value = '1';

// 11. Code cell without execute_input resets [*] back to [ ]: when step completes.
sandbox.init({
  format: 'vxpu-notebook-recording/v1',
  notebook: 'no-input-event.ipynb',
  recorded: '2026-12-05T12:00:00+00:00',
  duration: 1.0,
  errors: 0,
  aborted: null,
  cells: [{ type: 'code', source: 'x = 1', html: 'x = 1' }],
  events: [
    { type: 'stream', name: 'stdout', text: 'hi\n', t: 0.5, cell: 0 },
    { type: 'status', state: 'idle', t: 1.0, cell: 0 },
  ],
});
const noInputCell = main.children[0];
nextBtn.click();
assert.strictEqual(noInputCell.classList.contains('running'), true);
assert.strictEqual(noInputCell.querySelector('.prompt').textContent, '[*]:');
stepFrames(2000, 500);
assert.strictEqual(rafQueue.size, 0);
assert.strictEqual(noInputCell.classList.contains('running'), false);
assert.strictEqual(noInputCell.querySelector('.prompt').textContent, '[ ]:');
assert.strictEqual(noInputCell.querySelector('.outputs').textContent, 'hi\n');

console.log('ALL_PLAYER_BEHAVIOR_TESTS_PASSED');
`
	runCmd := exec.Command(nodeBin, "-e", harness)
	out, err := runCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("node player behavioral test failed: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "ALL_PLAYER_BEHAVIOR_TESTS_PASSED") {
		t.Fatalf("unexpected node output: %s", out)
	}
}
