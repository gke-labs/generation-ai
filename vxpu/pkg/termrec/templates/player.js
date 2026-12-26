(function () {
  "use strict";

  function formatSeconds(ms) {
    var clamped = ms < 0 ? 0 : ms;
    return (clamped / 1000).toFixed(1) + "s";
  }

  function createState() {
    return { bold: false, dim: false, italic: false, ul: false, fg: 0, bg: 0 };
  }

  function resetState(st) {
    st.bold = false;
    st.dim = false;
    st.italic = false;
    st.ul = false;
    st.fg = 0;
    st.bg = 0;
  }

  function applySGR(st, params) {
    if (!params) {
      resetState(st);
      return;
    }
    var parts = params.split(";");
    for (var i = 0; i < parts.length; i++) {
      if (parts[i] === "") {
        resetState(st);
        continue;
      }
      var code = parseInt(parts[i], 10);
      if (isNaN(code)) {
        continue;
      }
      if (code === 0) {
        resetState(st);
      } else if (code === 1) {
        st.bold = true;
      } else if (code === 2) {
        st.dim = true;
      } else if (code === 3) {
        st.italic = true;
      } else if (code === 4) {
        st.ul = true;
      } else if (code === 22) {
        st.bold = false;
        st.dim = false;
      } else if (code === 23) {
        st.italic = false;
      } else if (code === 24) {
        st.ul = false;
      } else if ((code >= 30 && code <= 37) || (code >= 90 && code <= 97)) {
        st.fg = code;
      } else if (code === 39) {
        st.fg = 0;
      } else if ((code >= 40 && code <= 47) || (code >= 100 && code <= 107)) {
        st.bg = code;
      } else if (code === 49) {
        st.bg = 0;
      }
    }
  }

  function stateClasses(st, isStderr) {
    var cls = [];
    if (isStderr) cls.push("tr-stderr");
    if (st.bold) cls.push("tr-bold");
    if (st.dim) cls.push("tr-dim");
    if (st.italic) cls.push("tr-italic");
    if (st.ul) cls.push("tr-ul");
    if (st.fg) cls.push("tr-fg-" + st.fg);
    if (st.bg) cls.push("tr-bg-" + st.bg);
    return cls.join(" ");
  }

  function appendStyledText(frag, text, isStderr, st) {
    if (!text) return;
    var cls = stateClasses(st, isStderr);
    if (!cls) {
      frag.appendChild(document.createTextNode(text));
      return;
    }
    var span = document.createElement("span");
    span.className = cls;
    span.appendChild(document.createTextNode(text));
    frag.appendChild(span);
  }

  function appendANSIText(frag, raw, isStderr, st) {
    var text = raw.replace(/\r\n/g, "\n");
    var i = 0;
    while (i < text.length) {
      var esc = text.indexOf("\x1b", i);
      if (esc < 0) {
        appendStyledText(frag, text.slice(i), isStderr, st);
        return;
      }
      if (esc > i) {
        appendStyledText(frag, text.slice(i, esc), isStderr, st);
      }
      if (esc + 1 >= text.length) {
        return;
      }
      var nextChar = text.charAt(esc + 1);
      if (nextChar === "[") {
        var j = esc + 2;
        while (j < text.length) {
          var code = text.charCodeAt(j);
          if (code >= 0x40 && code <= 0x7e) {
            break;
          }
          j++;
        }
        if (j >= text.length) {
          return;
        }
        if (text.charAt(j) === "m") {
          applySGR(st, text.slice(esc + 2, j));
        }
        i = j + 1;
      } else if (nextChar === "]") {
        var k = esc + 2;
        while (k < text.length) {
          if (text.charCodeAt(k) === 0x07) {
            k += 1;
            break;
          }
          if (text.charCodeAt(k) === 0x1b && k + 1 < text.length && text.charCodeAt(k + 1) === 0x5c) {
            k += 2;
            break;
          }
          k++;
        }
        i = k;
      } else {
        i = esc + 2;
      }
    }
  }

  function copyText(text, onDone) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(onDone, function () {
        fallbackCopy(text, onDone);
      });
      return;
    }
    fallbackCopy(text, onDone);
  }

  function fallbackCopy(text, onDone) {
    var area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.left = "-9999px";
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
      onDone();
    } catch (_err) {
      // Ignore copy errors when clipboard access is blocked.
    } finally {
      document.body.removeChild(area);
    }
  }

  function initPlayer(root) {
    if (root.dataset.trInit === "1") {
      return;
    }
    root.dataset.trInit = "1";

    var dataEl = root.querySelector("script.tr-data");
    var screen = root.querySelector("[data-tr-screen]");
    var playBtn = root.querySelector("[data-tr-play]");
    var restartBtn = root.querySelector("[data-tr-restart]");
    var scrub = root.querySelector("[data-tr-scrub]");
    var timeEl = root.querySelector("[data-tr-time]");
    var copyBtn = root.querySelector("[data-tr-copy]");
    var speedBtns = root.querySelectorAll("[data-tr-speed]");

    if (!dataEl || !screen) {
      return;
    }

    var rec;
    try {
      rec = JSON.parse(dataEl.textContent || "{}");
    } catch (_err) {
      return;
    }

    var events = Array.isArray(rec.events) ? rec.events.map(function (ev) {
      return {
        offset: Number(ev.offset_ms || 0),
        isStderr: ev.stream === "TERMINAL_STREAM_STDERR" || ev.stream === 2,
        text: String(ev.text || "")
      };
    }) : [];

    var durationMs = Number(rec.duration_ms || 0);
    if (events.length > 0 && events[events.length - 1].offset > durationMs) {
      durationMs = events[events.length - 1].offset;
    }
    var command = String(rec.command || "");

    var currentMs = durationMs;
    var playing = false;
    var speed = 1;
    var instantMode = false;
    var rafId = 0;
    var lastFrameTs = 0;

    function renderAt(targetMs) {
      var clamped = targetMs < 0 ? 0 : targetMs > durationMs ? durationMs : targetMs;
      currentMs = clamped;

      var frag = document.createDocumentFragment();
      if (command) {
        var promptSpan = document.createElement("span");
        promptSpan.className = "tr-prompt";
        promptSpan.appendChild(document.createTextNode("$ "));
        frag.appendChild(promptSpan);

        var cmdSpan = document.createElement("span");
        cmdSpan.className = "tr-cmd";
        cmdSpan.appendChild(document.createTextNode(command + "\n"));
        frag.appendChild(cmdSpan);
      }

      var st = createState();
      for (var i = 0; i < events.length; i++) {
        if (events[i].offset > clamped) {
          break;
        }
        appendANSIText(frag, events[i].text, events[i].isStderr, st);
      }

      screen.replaceChildren(frag);
      screen.scrollTop = screen.scrollHeight;

      if (scrub) {
        scrub.value = String(durationMs === 0 ? 1 : Math.round(clamped));
      }
      if (timeEl) {
        timeEl.textContent = formatSeconds(clamped) + " / " + formatSeconds(durationMs);
      }
    }

    function updatePlayButton() {
      if (!playBtn) return;
      if (playing) {
        playBtn.textContent = "Pause";
        playBtn.setAttribute("aria-pressed", "true");
      } else if (currentMs >= durationMs) {
        playBtn.textContent = "Replay";
        playBtn.setAttribute("aria-pressed", "false");
      } else {
        playBtn.textContent = "Play";
        playBtn.setAttribute("aria-pressed", "false");
      }
    }

    function stopPlayback() {
      playing = false;
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      updatePlayButton();
    }

    function tick(nowTs) {
      if (!playing) return;
      if (!lastFrameTs) {
        lastFrameTs = nowTs;
      }
      var delta = (nowTs - lastFrameTs) * speed;
      lastFrameTs = nowTs;
      var nextMs = currentMs + delta;
      if (nextMs >= durationMs) {
        renderAt(durationMs);
        stopPlayback();
        return;
      }
      renderAt(nextMs);
      rafId = requestAnimationFrame(tick);
    }

    function startPlayback(fromStart) {
      if (instantMode || durationMs <= 0) {
        stopPlayback();
        renderAt(durationMs);
        updatePlayButton();
        return;
      }
      if (fromStart || currentMs >= durationMs) {
        currentMs = 0;
        renderAt(0);
      }
      playing = true;
      lastFrameTs = 0;
      updatePlayButton();
      rafId = requestAnimationFrame(tick);
    }

    function setSpeed(mode) {
      for (var i = 0; i < speedBtns.length; i++) {
        var btn = speedBtns[i];
        var active = btn.getAttribute("data-tr-speed") === mode;
        btn.classList.toggle("tr-btn-active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      }
      if (mode === "instant") {
        instantMode = true;
        stopPlayback();
        renderAt(durationMs);
        updatePlayButton();
        return;
      }
      instantMode = false;
      speed = Number(mode) || 1;
    }

    if (playBtn) {
      playBtn.addEventListener("click", function () {
        if (playing) {
          stopPlayback();
        } else {
          startPlayback(false);
        }
      });
    }

    if (restartBtn) {
      restartBtn.addEventListener("click", function () {
        stopPlayback();
        if (instantMode) {
          setSpeed("1");
        }
        startPlayback(true);
      });
    }

    if (scrub) {
      scrub.addEventListener("input", function () {
        stopPlayback();
        var val = Number(scrub.value || 0);
        renderAt(durationMs === 0 ? 0 : val);
        updatePlayButton();
      });
    }

    for (var i = 0; i < speedBtns.length; i++) {
      (function (btn) {
        btn.addEventListener("click", function () {
          setSpeed(btn.getAttribute("data-tr-speed") || "1");
        });
      })(speedBtns[i]);
    }

    if (copyBtn) {
      copyBtn.addEventListener("click", function () {
        copyText(command, function () {
          var original = copyBtn.textContent;
          copyBtn.textContent = "Copied";
          window.setTimeout(function () {
            copyBtn.textContent = original;
          }, 1400);
        });
      });
    }

    renderAt(durationMs);
    updatePlayButton();
    root.classList.add("tr-ready");
  }

  function initAll() {
    var players = document.querySelectorAll(".tr-player");
    for (var i = 0; i < players.length; i++) {
      initPlayer(players[i]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
