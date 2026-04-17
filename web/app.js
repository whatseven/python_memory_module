(() => {
  const API_BASE = "";
  const STORAGE_KEY = "memory-chat.session";
  const HISTORY_KEY = "memory-chat.history";

  const el = {
    messages: document.getElementById("messages"),
    input: document.getElementById("input"),
    send: document.getElementById("send"),
    session: document.getElementById("session-input"),
    newSession: document.getElementById("new-session"),
    diary: document.getElementById("diary-input"),
    tags: document.getElementById("tags-input"),
    persona: document.getElementById("persona-input"),
  };

  const state = {
    sessionKey: localStorage.getItem(STORAGE_KEY) || "",
    history: loadHistory(),
    pending: false,
  };

  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch (_) {
      return [];
    }
  }

  function saveHistory() {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history.slice(-200)));
  }

  function escapeHtml(s) {
    return String(s)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function renderMessage(msg) {
    const div = document.createElement("div");
    div.className = `msg ${msg.role}`;

    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = msg.role === "user" ? "你" : msg.role === "assistant" ? "助手" : msg.role;
    div.appendChild(meta);

    const body = document.createElement("div");
    body.innerHTML = escapeHtml(msg.content);
    div.appendChild(body);

    if (msg.memory_hits && Array.isArray(msg.memory_hits.results) && msg.memory_hits.results.length > 0) {
      const hits = document.createElement("div");
      hits.className = "hits";
      const header = document.createElement("div");
      header.textContent = "长期记忆命中：";
      hits.appendChild(header);
      msg.memory_hits.results.slice(0, 5).forEach((it) => {
        const h = document.createElement("div");
        h.className = "hit";
        const preview = (it.content || "").slice(0, 140);
        h.textContent = `[score=${it.score}] diary=${it.diary_name} file_id=${it.file_id} chunk=${it.chunk_index} — ${preview}`;
        hits.appendChild(h);
      });
      div.appendChild(hits);
    }

    el.messages.appendChild(div);
    el.messages.scrollTop = el.messages.scrollHeight;
  }

  function renderAll() {
    el.messages.innerHTML = "";
    state.history.forEach(renderMessage);
  }

  function setPending(p) {
    state.pending = p;
    el.send.disabled = p;
    el.send.textContent = p ? "思考中…" : "发送";
  }

  async function sendMessage() {
    const text = el.input.value.trim();
    if (!text || state.pending) return;

    const diary = el.diary.value.trim() || null;
    const tagsRaw = el.tags.value.trim();
    const coreTags = tagsRaw
      ? tagsRaw.split(/[,，]/).map((s) => s.trim()).filter(Boolean)
      : [];

    const sessionInput = el.session.value.trim();
    const sessionKey = sessionInput || state.sessionKey || null;
    const personaText = (el.persona && el.persona.value) ? el.persona.value.trim() : "";

    const userMsg = { role: "user", content: text };
    state.history.push(userMsg);
    saveHistory();
    renderMessage(userMsg);
    el.input.value = "";
    setPending(true);

    try {
      const resp = await fetch(`${API_BASE}/chat/complete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_key: sessionKey,
          message: text,
          diary_name: diary,
          core_tags: coreTags,
          ...(personaText ? { persona: personaText } : {}),
        }),
      });
      if (!resp.ok) {
        const detail = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${detail}`);
      }
      const data = await resp.json();

      state.sessionKey = data.session_key;
      localStorage.setItem(STORAGE_KEY, state.sessionKey);
      el.session.value = state.sessionKey;

      const assistantMsg = {
        role: "assistant",
        content: data.answer,
        memory_hits: data.memory_hits,
      };
      state.history.push(assistantMsg);
      saveHistory();
      renderMessage(assistantMsg);
    } catch (err) {
      const errMsg = { role: "system", content: `请求失败：${err.message}` };
      state.history.push(errMsg);
      saveHistory();
      renderMessage(errMsg);
    } finally {
      setPending(false);
    }
  }

  function newSession() {
    state.sessionKey = "";
    localStorage.removeItem(STORAGE_KEY);
    el.session.value = "";
    state.history = [];
    saveHistory();
    renderAll();
  }

  el.send.addEventListener("click", sendMessage);
  el.input.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      sendMessage();
    }
  });
  el.newSession.addEventListener("click", newSession);

  if (state.sessionKey) el.session.value = state.sessionKey;
  renderAll();
})();
