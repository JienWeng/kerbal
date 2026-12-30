"""Self-contained dark-mode Web Chat UI served at ``GET /`` by ``kerbal serve``."""

from __future__ import annotations

WEBUI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>Kerbal — 1.58-bit Local Inference</title>
<style>
  :root {
    --bg: #0b0e14;
    --surface: #121722;
    --surface-2: #182030;
    --border: #253047;
    --text: #e6edf7;
    --text-muted: #93a3bd;
    --accent: #38bdf8;
    --accent-strong: #0ea5e9;
    --user-bg: #173454;
    --user-border: #275382;
    --assistant-bg: #141b28;
    --green: #34d399;
    --green-bg: rgba(52, 211, 153, 0.12);
    --amber: #fbbf24;
    --amber-bg: rgba(251, 191, 36, 0.12);
    --purple: #a78bfa;
    --purple-bg: rgba(167, 139, 250, 0.14);
    --danger: #f87171;
    --radius: 14px;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }

  * { box-sizing: border-box; }

  html, body {
    margin: 0;
    padding: 0;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    -webkit-font-smoothing: antialiased;
  }

  body {
    display: flex;
    flex-direction: column;
    height: 100dvh;
    overflow: hidden;
  }

  header {
    flex-shrink: 0;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }

  .logo {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    display: grid;
    place-items: center;
    font-weight: 800;
    font-size: 15px;
    color: #fff;
    flex-shrink: 0;
  }

  .model-title {
    font-weight: 650;
    font-size: 15px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .badges {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }

  .badge {
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text-muted);
    font-family: var(--font-mono);
    white-space: nowrap;
  }

  .badge.bit158 {
    color: var(--purple);
    background: var(--purple-bg);
    border-color: rgba(167, 139, 250, 0.35);
  }

  .badge.on {
    color: var(--green);
    background: var(--green-bg);
    border-color: rgba(52, 211, 153, 0.35);
  }

  .badge.off {
    color: var(--amber);
    background: var(--amber-bg);
    border-color: rgba(251, 191, 36, 0.35);
  }

  .badge.device {
    color: var(--accent);
    background: rgba(56, 189, 248, 0.12);
    border-color: rgba(56, 189, 248, 0.35);
  }

  .header-actions {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .btn-ghost {
    background: transparent;
    color: var(--text-muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 12.5px;
    font-weight: 550;
    cursor: pointer;
    transition: background 0.15s, color 0.15s, border-color 0.15s;
  }

  .btn-ghost:hover {
    background: var(--surface-2);
    color: var(--text);
    border-color: #3a4a6b;
  }

  .controls {
    flex-shrink: 0;
    background: rgba(18, 23, 34, 0.72);
    border-bottom: 1px solid var(--border);
    padding: 8px 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px 20px;
  }

  .mode-toggle {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 2px;
  }

  .mode-btn {
    border: none;
    background: transparent;
    color: var(--text-muted);
    font-size: 12.5px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 7px;
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
  }

  .mode-btn.active {
    background: var(--accent-strong);
    color: #fff;
  }

  .slider-group {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    color: var(--text-muted);
  }

  .slider-group label {
    font-weight: 550;
    white-space: nowrap;
  }

  .slider-group input[type="range"] {
    width: 110px;
    accent-color: var(--accent);
    cursor: pointer;
  }

  .slider-val {
    min-width: 36px;
    text-align: right;
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--text);
  }

  main {
    flex: 1;
    overflow-y: auto;
    padding: 18px 16px 24px;
    display: flex;
    flex-direction: column;
  }

  .messages {
    width: 100%;
    max-width: 820px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
    flex: 1;
  }

  .empty-state {
    margin: auto;
    text-align: center;
    max-width: 480px;
    color: var(--text-muted);
    padding: 28px 16px;
  }

  .empty-state h2 {
    margin: 0 0 8px;
    font-size: 19px;
    color: var(--text);
    font-weight: 650;
  }

  .empty-state p {
    margin: 0;
    font-size: 13.5px;
    line-height: 1.55;
  }

  .msg-row {
    display: flex;
    flex-direction: column;
    max-width: 88%;
  }

  .msg-row.user {
    align-self: flex-end;
    align-items: flex-end;
  }

  .msg-row.assistant {
    align-self: flex-start;
    align-items: flex-start;
    width: 100%;
    max-width: 92%;
  }

  .msg-role {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-muted);
    margin: 0 6px 4px;
  }

  .bubble {
    padding: 11px 14px;
    border-radius: var(--radius);
    font-size: 14.5px;
    line-height: 1.55;
    white-space: pre-wrap;
    word-break: break-word;
    border: 1px solid var(--border);
  }

  .msg-row.user .bubble {
    background: var(--user-bg);
    border-color: var(--user-border);
    border-bottom-right-radius: 4px;
  }

  .msg-row.assistant .bubble {
    background: var(--assistant-bg);
    border-bottom-left-radius: 4px;
    min-height: 42px;
    min-width: 60px;
  }

  .msg-row.assistant .bubble.error {
    border-color: rgba(248, 113, 113, 0.5);
    color: var(--danger);
  }

  .metrics {
    margin: 5px 4px 0;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-muted);
  }

  .metrics span {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 6px;
  }

  .composer-wrap {
    flex-shrink: 0;
    background: var(--surface);
    border-top: 1px solid var(--border);
    padding: 10px 16px calc(10px + env(safe-area-inset-bottom, 0px));
  }

  .composer {
    max-width: 820px;
    margin: 0 auto;
    display: flex;
    align-items: flex-end;
    gap: 10px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 8px 10px;
  }

  .composer:focus-within {
    border-color: var(--accent);
  }

  textarea {
    flex: 1;
    background: transparent;
    border: none;
    outline: none;
    color: var(--text);
    font-family: var(--font-sans);
    font-size: 14.5px;
    line-height: 1.45;
    resize: none;
    max-height: 180px;
    min-height: 24px;
    padding: 2px 4px;
  }

  textarea::placeholder {
    color: #677792;
  }

  .send-btn {
    flex-shrink: 0;
    background: var(--accent-strong);
    color: #fff;
    border: none;
    border-radius: 9px;
    padding: 8px 15px;
    font-size: 13.5px;
    font-weight: 650;
    cursor: pointer;
    transition: opacity 0.15s, background 0.15s;
  }

  .send-btn:hover { opacity: 0.92; }
  .send-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .send-btn.stop { background: #dc2626; }

  @media (max-width: 640px) {
    header { padding: 8px 12px; }
    .controls { padding: 8px 12px; gap: 10px 14px; }
    .slider-group input[type="range"] { width: 84px; }
    main { padding: 12px 10px 18px; }
    .composer-wrap { padding: 8px 10px calc(8px + env(safe-area-inset-bottom, 0px)); }
    .msg-row { max-width: 96%; }
  }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="logo">K</div>
      <div class="model-title" id="model-name">kerbal</div>
      <div class="badges">
        <span class="badge" id="badge-size">-- MB</span>
        <span class="badge bit158" id="badge-quant">1.58-bit</span>
        <span class="badge device" id="badge-device">device: --</span>
        <span class="badge off" id="badge-graph">CUDA Graph: --</span>
      </div>
    </div>
    <div class="header-actions">
      <button type="button" class="btn-ghost" id="clear-btn">Clear chat</button>
    </div>
  </header>

  <section class="controls" aria-label="Generation controls">
    <div class="mode-toggle" role="group" aria-label="Inference mode">
      <button type="button" class="mode-btn active" id="mode-chat" data-mode="chat">Chat</button>
      <button type="button" class="mode-btn" id="mode-base" data-mode="base">Base Autocomplete</button>
    </div>

    <div class="slider-group">
      <label for="temp-slider">Temperature</label>
      <input id="temp-slider" type="range" min="0.0" max="1.5" step="0.05" value="0.7" />
      <span class="slider-val" id="temp-val">0.70</span>
    </div>

    <div class="slider-group">
      <label for="max-tokens-slider">Max tokens</label>
      <input id="max-tokens-slider" type="range" min="32" max="512" step="16" value="128" />
      <span class="slider-val" id="max-tokens-val">128</span>
    </div>
  </section>

  <main id="chat-scroll">
    <div class="messages" id="messages">
      <div class="empty-state" id="empty-state">
        <h2>Kerbal Local Inference</h2>
        <p id="empty-hint">
          Chat mode sends conversation history to <code>/v1/chat/completions</code>.
          Switch to <strong>Base Autocomplete</strong> for raw prompt continuation via
          <code>/v1/completions</code>.
        </p>
      </div>
    </div>
  </main>

  <div class="composer-wrap">
    <form class="composer" id="composer-form">
      <textarea
        id="prompt-input"
        rows="1"
        placeholder="Message Kerbal... (Enter to send, Shift+Enter for newline)"
        autocomplete="off"
      ></textarea>
      <button type="submit" class="send-btn" id="send-btn">Send</button>
    </form>
  </div>

<script>
(() => {
  const modelNameEl = document.getElementById("model-name");
  const badgeSizeEl = document.getElementById("badge-size");
  const badgeQuantEl = document.getElementById("badge-quant");
  const badgeDeviceEl = document.getElementById("badge-device");
  const badgeGraphEl = document.getElementById("badge-graph");
  const clearBtn = document.getElementById("clear-btn");
  const modeChatBtn = document.getElementById("mode-chat");
  const modeBaseBtn = document.getElementById("mode-base");
  const tempSlider = document.getElementById("temp-slider");
  const tempValEl = document.getElementById("temp-val");
  const maxTokensSlider = document.getElementById("max-tokens-slider");
  const maxTokensValEl = document.getElementById("max-tokens-val");
  const chatScroll = document.getElementById("chat-scroll");
  const messagesEl = document.getElementById("messages");
  const emptyStateEl = document.getElementById("empty-state");
  const emptyHintEl = document.getElementById("empty-hint");
  const formEl = document.getElementById("composer-form");
  const inputEl = document.getElementById("prompt-input");
  const sendBtn = document.getElementById("send-btn");

  let mode = "chat";
  let modelName = "kerbal";
  let history = [];
  let activeController = null;

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "size N/A";
    const mb = bytes / (1024 * 1024);
    if (mb >= 1024) return (mb / 1024).toFixed(2) + " GB";
    return mb.toFixed(2) + " MB";
  }

  function formatDuration(ms) {
    if (ms < 1000) return Math.round(ms) + " ms";
    return (ms / 1000).toFixed(2) + " s";
  }

  async function loadServerInfo() {
    try {
      const [healthRes, tagsRes] = await Promise.all([
        fetch("/health"),
        fetch("/api/tags"),
      ]);
      if (healthRes.ok) {
        const h = await healthRes.json();
        if (h.model) {
          modelName = h.model;
          modelNameEl.textContent = h.model;
        }
        const dev = String(h.device || "unknown");
        badgeDeviceEl.textContent = dev.toUpperCase();
        const cgOn = Boolean(h.cuda_graph);
        badgeGraphEl.textContent = cgOn ? "CUDA Graph ON" : "CUDA Graph OFF";
        badgeGraphEl.className = "badge " + (cgOn ? "on" : "off");
      }
      if (tagsRes.ok) {
        const t = await tagsRes.json();
        const first = Array.isArray(t.models) && t.models.length ? t.models[0] : null;
        if (first) {
          if (first.name) {
            modelName = first.name;
            modelNameEl.textContent = first.name;
          }
          badgeSizeEl.textContent = formatBytes(Number(first.size || 0));
          const q = first.details && first.details.quantization_level;
          if (q) {
            badgeQuantEl.textContent = q === "1.58bit" ? "1.58-bit" : String(q);
          }
        }
      }
    } catch (_err) {
      badgeGraphEl.textContent = "Server offline";
      badgeGraphEl.className = "badge off";
    }
  }

  function setMode(nextMode) {
    mode = nextMode;
    modeChatBtn.classList.toggle("active", mode === "chat");
    modeBaseBtn.classList.toggle("active", mode === "base");
    if (mode === "chat") {
      inputEl.placeholder = "Message Kerbal... (Enter to send, Shift+Enter for newline)";
      emptyHintEl.innerHTML =
        "Chat mode sends conversation history to <code>/v1/chat/completions</code>. " +
        "Switch to <strong>Base Autocomplete</strong> for raw prompt continuation via " +
        "<code>/v1/completions</code>.";
    } else {
      inputEl.placeholder = "Enter raw prompt to continue... (Enter to send, Shift+Enter for newline)";
      emptyHintEl.innerHTML =
        "Base Autocomplete mode sends raw prompts directly to <code>/v1/completions</code> " +
        "without <code>&lt;|user|&gt;/&lt;|assistant|&gt;</code> chat tags.";
    }
  }

  modeChatBtn.addEventListener("click", () => setMode("chat"));
  modeBaseBtn.addEventListener("click", () => setMode("base"));

  tempSlider.addEventListener("input", () => {
    tempValEl.textContent = Number(tempSlider.value).toFixed(2);
  });

  maxTokensSlider.addEventListener("input", () => {
    maxTokensValEl.textContent = String(maxTokensSlider.value);
  });

  function autoResize() {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 180) + "px";
  }
  inputEl.addEventListener("input", autoResize);

  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!activeController) formEl.requestSubmit();
    }
  });

  clearBtn.addEventListener("click", () => {
    if (activeController) {
      activeController.abort();
      activeController = null;
    }
    history = [];
    messagesEl.innerHTML = "";
    messagesEl.appendChild(emptyStateEl);
    emptyStateEl.style.display = "";
    setGenerating(false);
  });

  function scrollToBottom() {
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  function appendMessage(role, text, roleLabel) {
    if (emptyStateEl.parentNode === messagesEl) {
      emptyStateEl.style.display = "none";
    }
    const row = document.createElement("div");
    row.className = "msg-row " + role;

    const label = document.createElement("div");
    label.className = "msg-role";
    label.textContent = roleLabel || (role === "user" ? "You" : "Kerbal");

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;

    row.appendChild(label);
    row.appendChild(bubble);

    let metricsEl = null;
    if (role === "assistant") {
      metricsEl = document.createElement("div");
      metricsEl.className = "metrics";
      metricsEl.innerHTML = "<span>0 ms</span><span>0.0 tok/s</span>";
      row.appendChild(metricsEl);
    }

    messagesEl.appendChild(row);
    scrollToBottom();
    return { row, bubble, metricsEl };
  }

  function updateMetrics(metricsEl, elapsedMs, tokenCount) {
    if (!metricsEl) return;
    const secs = Math.max(elapsedMs / 1000, 0.001);
    const tps = tokenCount > 0 ? (tokenCount / secs).toFixed(1) : "0.0";
    metricsEl.innerHTML =
      "<span>" + formatDuration(elapsedMs) + "</span>" +
      "<span>~" + tps + " tok/s</span>";
  }

  function setGenerating(isGenerating) {
    if (isGenerating) {
      sendBtn.textContent = "Stop";
      sendBtn.classList.add("stop");
      sendBtn.type = "button";
    } else {
      sendBtn.textContent = "Send";
      sendBtn.classList.remove("stop");
      sendBtn.type = "submit";
    }
  }

  sendBtn.addEventListener("click", () => {
    if (activeController) {
      activeController.abort();
    }
  });

  formEl.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (activeController) return;
    const text = inputEl.value;
    if (!text.trim()) return;

    inputEl.value = "";
    autoResize();

    const isBase = mode === "base";
    appendMessage("user", text, isBase ? "Prompt" : "You");
    const assistant = appendMessage("assistant", "", isBase ? "Completion" : "Kerbal");

    const temperature = Number(tempSlider.value);
    const maxTokens = Number(maxTokensSlider.value);

    let endpoint = "/v1/chat/completions";
    let payload;
    if (isBase) {
      endpoint = "/v1/completions";
      payload = {
        model: modelName,
        prompt: text,
        max_tokens: maxTokens,
        temperature: temperature,
        stream: true,
      };
    } else {
      history.push({ role: "user", content: text });
      payload = {
        model: modelName,
        messages: history,
        max_tokens: maxTokens,
        temperature: temperature,
        stream: true,
      };
    }

    const controller = new AbortController();
    activeController = controller;
    setGenerating(true);

    const t0 = performance.now();
    let fullReply = "";
    let chunkTokens = 0;
    const tickTimer = window.setInterval(() => {
      updateMetrics(assistant.metricsEl, performance.now() - t0, chunkTokens);
    }, 100);

    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!res.ok) {
        const errText = await res.text();
        throw new Error("HTTP " + res.status + ": " + errText);
      }

      const contentType = res.headers.get("content-type") || "";
      if (contentType.includes("text/event-stream") && res.body) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\\n");
          buffer = lines.pop() || "";

          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const dataStr = line.slice(5).trim();
            if (!dataStr || dataStr === "[DONE]") continue;
            let obj;
            try {
              obj = JSON.parse(dataStr);
            } catch (_parseErr) {
              continue;
            }
            const choice = obj.choices && obj.choices[0];
            if (!choice) continue;
            const piece = isBase
              ? (choice.text || "")
              : (choice.delta && choice.delta.content ? choice.delta.content : "");
            if (piece) {
              fullReply += piece;
              chunkTokens += 1;
              assistant.bubble.textContent = fullReply;
              updateMetrics(assistant.metricsEl, performance.now() - t0, chunkTokens);
              scrollToBottom();
            }
          }
        }
      } else {
        const data = await res.json();
        const choice = data.choices && data.choices[0];
        fullReply = isBase
          ? (choice && choice.text ? choice.text : "")
          : (choice && choice.message && choice.message.content ? choice.message.content : "");
        chunkTokens =
          (data.usage && data.usage.completion_tokens) ||
          Math.max(1, Math.round(fullReply.length / 4));
        assistant.bubble.textContent = fullReply;
      }

      updateMetrics(assistant.metricsEl, performance.now() - t0, chunkTokens);
      if (!isBase) {
        history.push({ role: "assistant", content: fullReply });
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        updateMetrics(assistant.metricsEl, performance.now() - t0, chunkTokens);
        if (!isBase && fullReply) {
          history.push({ role: "assistant", content: fullReply });
        }
      } else {
        assistant.bubble.classList.add("error");
        assistant.bubble.textContent = String(err && err.message ? err.message : err);
        if (!isBase) {
          history.pop();
        }
      }
    } finally {
      window.clearInterval(tickTimer);
      activeController = null;
      setGenerating(false);
      inputEl.focus();
    }
  });

  loadServerInfo();
})();
</script>
</body>
</html>
"""


def get_webui_html() -> str:
    """Return the self-contained dark-mode Web Chat UI HTML document."""
    return WEBUI_HTML
