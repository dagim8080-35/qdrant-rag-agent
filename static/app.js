"use strict";

const state = {
  sessionId: null,
  busy: false,
};

const els = {
  badge: document.getElementById("connection-badge"),
  collection: document.getElementById("stat-collection"),
  vectors: document.getElementById("stat-vectors"),
  llm: document.getElementById("stat-llm"),
  embed: document.getElementById("stat-embed"),
  target: document.getElementById("stat-target"),
  filesCount: document.getElementById("files-count"),
  fileList: document.getElementById("file-list"),
  fileInput: document.getElementById("file-input"),
  dropzone: document.getElementById("dropzone"),
  ingestBtn: document.getElementById("ingest-btn"),
  rebuildBtn: document.getElementById("rebuild-btn"),
  refreshBtn: document.getElementById("refresh-status-btn"),
  resetChatBtn: document.getElementById("reset-chat-btn"),
  notice: document.getElementById("sidebar-notice"),
  messages: document.getElementById("chat-messages"),
  emptyState: document.getElementById("empty-state"),
  chatForm: document.getElementById("chat-form"),
  chatInput: document.getElementById("chat-input"),
  sendBtn: document.getElementById("send-btn"),
};

function setNotice(text, kind = "") {
  els.notice.textContent = text;
  els.notice.className = kind ? `notice ${kind}` : "notice";
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function refreshStatus() {
  try {
    const data = await apiJson("/api/status");
    els.collection.textContent = data.collection_name;
    els.vectors.textContent = String(data.points_count);
    els.llm.textContent = data.llm_model;
    els.embed.textContent = data.embed_model;
    els.target.textContent = data.target;
    els.target.title = data.target;

    if (data.collection_exists && data.points_count > 0) {
      els.badge.textContent = "Ready";
      els.badge.className = "badge badge-ok";
    } else {
      els.badge.textContent = "Not Ingested";
      els.badge.className = "badge badge-warn";
    }
  } catch (err) {
    els.badge.textContent = "Disconnected";
    els.badge.className = "badge badge-err";
    setNotice(err.message, "err");
  }
}

async function refreshFiles() {
  try {
    const data = await apiJson("/api/files");
    const files = data.files || [];
    els.filesCount.textContent = String(files.length);
    els.fileList.textContent = "";

    if (files.length === 0) {
      const li = document.createElement("li");
      li.className = "file-item";
      li.textContent = "No supported files in data/";
      els.fileList.appendChild(li);
      return;
    }

    for (const file of files) {
      const li = document.createElement("li");
      li.className = "file-item";

      const nameSpan = document.createElement("span");
      nameSpan.className = "file-name";
      nameSpan.textContent = file.name;
      nameSpan.title = file.name;

      const meta = document.createElement("span");
      meta.className = "file-meta";

      const sizeSpan = document.createElement("span");
      sizeSpan.textContent = formatBytes(file.size_bytes);
      meta.appendChild(sizeSpan);

      if (!file.name.includes("/")) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn-delete";
        delBtn.textContent = "×";
        delBtn.title = `Delete ${file.name}`;
        delBtn.addEventListener("click", () => deleteFile(file.name));
        meta.appendChild(delBtn);
      }

      li.appendChild(nameSpan);
      li.appendChild(meta);
      els.fileList.appendChild(li);
    }
  } catch (err) {
    setNotice(err.message, "err");
  }
}

async function uploadFiles(fileList) {
  if (!fileList || fileList.length === 0) return;
  const formData = new FormData();
  for (const file of fileList) {
    formData.append("files", file);
  }
  setNotice("Uploading files…");
  try {
    const res = await apiJson("/api/upload", { method: "POST", body: formData });
    setNotice(`Uploaded ${res.uploaded.length} file(s). Click Ingest to index.`, "ok");
    await refreshFiles();
  } catch (err) {
    setNotice(err.message, "err");
  } finally {
    els.fileInput.value = "";
  }
}

async function deleteFile(name) {
  setNotice(`Deleting ${name}…`);
  try {
    await apiJson(`/api/files/${encodeURIComponent(name)}`, { method: "DELETE" });
    setNotice(`Deleted ${name}. Run Rebuild to remove old vectors.`, "ok");
    await refreshFiles();
  } catch (err) {
    setNotice(err.message, "err");
  }
}

async function runIngest(rebuild) {
  if (state.busy) return;
  state.busy = true;
  els.ingestBtn.disabled = true;
  els.rebuildBtn.disabled = true;
  setNotice(rebuild ? "Rebuilding Qdrant collection…" : "Ingesting documents into Qdrant…");

  try {
    const data = await apiJson("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rebuild }),
    });
    state.sessionId = null;
    setNotice(
      `Indexed ${data.files_loaded} file(s) (${data.points_count} vectors in Qdrant).`,
      "ok"
    );
    await refreshStatus();
  } catch (err) {
    setNotice(err.message, "err");
  } finally {
    state.busy = false;
    els.ingestBtn.disabled = false;
    els.rebuildBtn.disabled = false;
  }
}

function appendMessage(role, text, sources = [], isError = false) {
  if (els.emptyState) {
    els.emptyState.style.display = "none";
  }

  const card = document.createElement("div");
  card.className = `message ${role}${isError ? " error" : ""}`;

  const body = document.createElement("div");
  body.textContent = text;
  card.appendChild(body);

  if (sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-details";

    const summary = document.createElement("summary");
    summary.textContent = `Sources (${sources.length})`;
    details.appendChild(summary);

    const list = document.createElement("div");
    list.className = "sources-list";

    for (const src of sources) {
      const srcCard = document.createElement("div");
      srcCard.className = "source-card";

      const header = document.createElement("div");
      header.className = "source-header";

      const fileSpan = document.createElement("span");
      fileSpan.textContent = src.file_name;

      const scoreSpan = document.createElement("span");
      scoreSpan.className = "source-score";
      scoreSpan.textContent =
        typeof src.score === "number" ? `score ${src.score.toFixed(4)}` : "score n/a";

      header.appendChild(fileSpan);
      header.appendChild(scoreSpan);

      const snippet = document.createElement("div");
      snippet.className = "source-snippet";
      snippet.textContent = src.text.length > 280 ? `${src.text.slice(0, 280)}…` : src.text;

      srcCard.appendChild(header);
      srcCard.appendChild(snippet);
      list.appendChild(srcCard);
    }

    details.appendChild(list);
    card.appendChild(details);
  }

  els.messages.appendChild(card);
  els.messages.scrollTop = els.messages.scrollHeight;
  return card;
}

async function sendMessage(text) {
  const clean = text.trim();
  if (!clean || state.busy) return;

  state.busy = true;
  els.sendBtn.disabled = true;
  els.chatInput.value = "";
  autoResizeInput();

  appendMessage("user", clean);
  const pending = appendMessage("assistant", "Searching Qdrant & generating answer…");

  try {
    const data = await apiJson("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: clean, session_id: state.sessionId }),
    });
    state.sessionId = data.session_id;
    pending.remove();
    appendMessage("assistant", data.answer, data.sources || []);
  } catch (err) {
    pending.remove();
    appendMessage("assistant", err.message, [], true);
  } finally {
    state.busy = false;
    els.sendBtn.disabled = false;
    els.chatInput.focus();
  }
}

async function resetChat() {
  if (state.sessionId) {
    await apiJson("/api/chat/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId }),
    }).catch(() => {});
  }
  state.sessionId = null;
  els.messages.textContent = "";
  if (els.emptyState) {
    els.emptyState.style.display = "";
    els.messages.appendChild(els.emptyState);
  }
}

function autoResizeInput() {
  els.chatInput.style.height = "auto";
  els.chatInput.style.height = `${Math.min(els.chatInput.scrollHeight, 140)}px`;
}

els.refreshBtn.addEventListener("click", () => {
  refreshStatus();
  refreshFiles();
});
els.ingestBtn.addEventListener("click", () => runIngest(false));
els.rebuildBtn.addEventListener("click", () => runIngest(true));
els.resetChatBtn.addEventListener("click", resetChat);

els.fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));
els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("drag-over");
});
els.dropzone.addEventListener("dragleave", () => {
  els.dropzone.classList.remove("drag-over");
});
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("drag-over");
  uploadFiles(e.dataTransfer.files);
});

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(els.chatInput.value);
});

els.chatInput.addEventListener("input", autoResizeInput);
els.chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(els.chatInput.value);
  }
});

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => sendMessage(chip.textContent));
}

refreshStatus();
refreshFiles();
