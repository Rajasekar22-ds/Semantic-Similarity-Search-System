/* Shared frontend utilities, model selection state, and modal/CSV helpers. */

const API_BASE = "";
const STORAGE_MODEL_KEY = "selected_semantic_model";

const AppState = {
  getSelectedModel() {
    return localStorage.getItem(STORAGE_MODEL_KEY) || "fasttext";
  },
  setSelectedModel(modelId) {
    localStorage.setItem(STORAGE_MODEL_KEY, modelId);
    this.syncModelPills();
  },
  syncModelPills() {
    const model = this.getSelectedModel();
    const label = model === "word2vec" ? "Word2Vec (100d)" : "FastText (100d)";
    document.querySelectorAll("[data-active-model-label]").forEach((el) => {
      el.textContent = label;
    });
    document.querySelectorAll("[data-model-select]").forEach((sel) => {
      if (sel.value !== model) {
        sel.value = model;
      }
    });
  },
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function showToast(message) {
  let toast = document.getElementById("app-toast");
  if (!toast) {
    toast = document.createElement("div");
    toast.id = "app-toast";
    toast.className = "toast";
    document.body.appendChild(toast);
  }
  toast.textContent = message;
  toast.classList.remove("hidden");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => toast.classList.add("hidden"), 2800);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(`${API_BASE}${url}`, options);
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await res.json()
    : { detail: await res.text() };

  if (!res.ok) {
    const msg =
      typeof data.detail === "string"
        ? data.detail
        : Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg).join("; ")
        : `Request failed with status ${res.status}`;
    throw new Error(msg);
  }
  return data;
}

function downloadCsv(filename, headers, rows) {
  const escapeCell = (val) => {
    const s = String(val == null ? "" : val).replace(/"/g, '""');
    return `"${s}"`;
  };
  const lines = [headers.map(escapeCell).join(",")];
  for (const row of rows) {
    lines.push(row.map(escapeCell).join(","));
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(
      () => showToast("Document text copied to clipboard."),
      () => showToast("Could not copy automatically.")
    );
  } else {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    showToast("Document text copied to clipboard.");
  }
}

function openDocumentModal(title, bodyText) {
  let backdrop = document.getElementById("doc-modal-backdrop");
  if (!backdrop) {
    backdrop = document.createElement("div");
    backdrop.id = "doc-modal-backdrop";
    backdrop.className = "modal-backdrop hidden";
    backdrop.innerHTML = `
      <div class="modal" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 id="doc-modal-title" style="font-size:17px;font-weight:700;"></h3>
          <button type="button" class="btn btn-outline btn-sm" id="doc-modal-close">Close</button>
        </div>
        <div class="modal-body" id="doc-modal-body"></div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary btn-sm" id="doc-modal-copy">Copy Text</button>
          <button type="button" class="btn btn-primary btn-sm" id="doc-modal-done">Done</button>
        </div>
      </div>`;
    document.body.appendChild(backdrop);

    const close = () => backdrop.classList.add("hidden");
    backdrop.querySelector("#doc-modal-close").addEventListener("click", close);
    backdrop.querySelector("#doc-modal-done").addEventListener("click", close);
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) close();
    });
  }

  backdrop.querySelector("#doc-modal-title").textContent = title;
  backdrop.querySelector("#doc-modal-body").textContent = bodyText;
  const copyBtn = backdrop.querySelector("#doc-modal-copy");
  copyBtn.onclick = () => copyText(bodyText);
  backdrop.classList.remove("hidden");
}

function initSidebarNavigation() {
  const toggleBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  if (toggleBtn && sidebar) {
    toggleBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
  }
  AppState.syncModelPills();
  document.querySelectorAll("[data-model-select]").forEach((sel) => {
    sel.addEventListener("change", (e) => {
      AppState.setSelectedModel(e.target.value);
      showToast(`Active model switched to ${e.target.value.toUpperCase()}.`);
    });
  });
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

document.addEventListener("DOMContentLoaded", initSidebarNavigation);
