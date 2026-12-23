/* Serene — Calm Sage Green UI, Markdown, History, Mood, Journal, Reports & ML Views */

// Automatically attach CSRF & authenticated-client markers to same-origin fetch requests
(function installCsrfFetchHook() {
  if (typeof window.fetch !== "function") return;
  const origFetch = window.fetch.bind(window);
  window.fetch = function (input, init = {}) {
    const method = String((init && init.method) || "GET").toUpperCase();
    const urlStr = typeof input === "string" ? input : (input && input.url) || "";
    const isSameOrigin = !/^https?:\/\//i.test(urlStr) || urlStr.startsWith(window.location.origin);
    if (isSameOrigin) {
      const headers = new Headers((init && init.headers) || {});
      if (document.body && document.body.dataset.authenticated === "true" && urlStr.includes("/api/") && !headers.has("X-Authenticated-Client")) {
        headers.set("X-Authenticated-Client", "1");
      }
      if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) {
        const meta = document.querySelector('meta[name="csrf-token"]');
        const token = meta ? meta.getAttribute("content") : "";
        if (token && !headers.has("X-CSRF-Token")) {
          headers.set("X-CSRF-Token", token);
        }
      }
      init = { ...init, headers };
    }
    return origFetch(input, init);
  };
})();

const SETTINGS_KEY = "serene_settings";
const THEME_KEY = "serene_theme";
const SIDEBAR_KEY = "serene_sidebar_collapsed";
const SERENE_LOGO_URL = "/static/images/serene-logo.svg";

const state = {
  conversations: [],
  activeConversationId: null,
  chatHistory: [],
  isGenerating: false,
  abortController: null,
  dassQuestions: [],
  dassAnswers: {},
  settings: loadSettings(),
};

function isAuthenticated() {
  return document.body.dataset.authenticated === "true";
}

function loadSettings() {
  const defaults = {
    model: "rf",
    llmEndpoint: "",
    llmModel: "",
    showMlBadges: false,
    aiPersonality: "empathetic",
  };
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    const merged = raw ? { ...defaults, ...JSON.parse(raw) } : { ...defaults };
    if (document.body && document.body.dataset.userPrefs) {
      const serverPrefs = JSON.parse(document.body.dataset.userPrefs || "{}");
      if (serverPrefs && serverPrefs.settings) {
        merged.model = serverPrefs.settings.model || merged.model;
        merged.llmEndpoint = serverPrefs.settings.llm_endpoint ?? merged.llmEndpoint;
        merged.llmModel = serverPrefs.settings.llm_model ?? merged.llmModel;
        merged.showMlBadges = serverPrefs.settings.show_ml_badges ?? merged.showMlBadges;
        merged.aiPersonality = serverPrefs.ai_personality || merged.aiPersonality;
      }
    }
    return merged;
  } catch (_e) {
    return defaults;
  }
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
  } catch (_e) {}
  if (isAuthenticated()) {
    fetch("/api/preferences", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ai_personality: state.settings.aiPersonality,
        theme: getTheme(),
        settings: {
          model: state.settings.model,
          show_ml_badges: state.settings.showMlBadges,
          llm_endpoint: state.settings.llmEndpoint,
          llm_model: state.settings.llmModel,
        },
      }),
    }).catch(() => {});
  }
}

function stageClass(stage) {
  return "stage-" + String(stage || "minimum").toLowerCase().replace(/\s+/g, "-");
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatTimestamp(raw) {
  if (!raw) {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  const iso = String(raw).includes("T") ? raw : String(raw).replace(" ", "T") + "Z";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(raw);
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

/* Safe Markdown Renderer (headings, lists, code blocks, inline formatting, blockquotes, links) */
function renderInlineMarkdown(text) {
  let out = escapeHtml(text);
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");
  out = out.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );
  return out;
}

function renderMarkdown(markdown) {
  const src = String(markdown || "").replace(/\r\n/g, "\n");
  const blocks = [];
  const codePlaceholders = [];

  const withPlaceholders = src.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_m, lang, code) => {
    const token = `@@CODEBLOCK_${codePlaceholders.length}@@`;
    const cls = lang ? ` class="language-${escapeHtml(lang)}"` : "";
    codePlaceholders.push(`<pre><code${cls}>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`);
    return `\n${token}\n`;
  });

  const lines = withPlaceholders.split("\n");
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
    if (codeMatch) {
      blocks.push(codePlaceholders[Number(codeMatch[1])]);
      i += 1;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      blocks.push(`<h${level}>${renderInlineMarkdown(headingMatch[2])}</h${level}>`);
      i += 1;
      continue;
    }

    if (/^>\s?/.test(trimmed)) {
      const quoteLines = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        quoteLines.push(renderInlineMarkdown(lines[i].trim().replace(/^>\s?/, "")));
        i += 1;
      }
      blocks.push(`<blockquote>${quoteLines.join("<br>")}</blockquote>`);
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInlineMarkdown(lines[i].trim().replace(/^[-*]\s+/, ""))}</li>`);
        i += 1;
      }
      blocks.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInlineMarkdown(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
        i += 1;
      }
      blocks.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const paraLines = [];
    while (i < lines.length) {
      const cur = lines[i].trim();
      if (
        !cur ||
        /^@@CODEBLOCK_\d+@@$/.test(cur) ||
        /^#{1,3}\s+/.test(cur) ||
        /^>\s?/.test(cur) ||
        /^[-*]\s+/.test(cur) ||
        /^\d+\.\s+/.test(cur)
      ) {
        break;
      }
      paraLines.push(renderInlineMarkdown(cur));
      i += 1;
    }
    blocks.push(`<p>${paraLines.join("<br>")}</p>`);
  }

  return blocks.join("");
}

/* ===== Theme Management ===== */
function getTheme() {
  return document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
}

function applyTheme(theme, persistRemote = false) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch (_e) {}

  if (persistRemote && isAuthenticated()) {
    fetch("/api/preferences", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ theme: next }),
    }).catch(() => {});
  }

  const quickLabel = document.getElementById("quickThemeLabel");
  if (quickLabel) {
    quickLabel.textContent = next === "dark" ? "Switch to light sage" : "Switch to dark sage";
  }

  document.querySelectorAll("[data-theme-option]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.themeOption === next);
  });
}

function initThemeAndSidebar() {
  applyTheme(getTheme());

  const appShell = document.getElementById("appShell");
  const collapseBtn = document.getElementById("sidebarCollapseBtn");
  const openBtn = document.getElementById("sidebarOpenBtn");
  const backdrop = document.getElementById("sidebarBackdrop");

  function isMobile() {
    return window.innerWidth <= 960;
  }

  function closeSidebar() {
    if (!appShell) return;
    if (isMobile()) {
      appShell.classList.remove("mobile-sidebar-open");
    } else {
      appShell.classList.add("sidebar-collapsed");
      try {
        localStorage.setItem(SIDEBAR_KEY, "1");
      } catch (_e) {}
    }
  }

  function openSidebar() {
    if (!appShell) return;
    if (isMobile()) {
      appShell.classList.add("mobile-sidebar-open");
    } else {
      appShell.classList.remove("sidebar-collapsed");
      try {
        localStorage.setItem(SIDEBAR_KEY, "0");
      } catch (_e) {}
    }
  }

  if (appShell && !isMobile()) {
    try {
      if (localStorage.getItem(SIDEBAR_KEY) === "1") {
        appShell.classList.add("sidebar-collapsed");
      }
    } catch (_e) {}
  }

  if (collapseBtn) collapseBtn.addEventListener("click", closeSidebar);
  if (openBtn) openBtn.addEventListener("click", openSidebar);
  if (backdrop) backdrop.addEventListener("click", closeSidebar);

  // Profile menu popover
  const profileBtn = document.getElementById("profileMenuBtn");
  const popover = document.getElementById("profilePopover");
  if (profileBtn && popover) {
    profileBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = popover.classList.contains("hidden");
      popover.classList.toggle("hidden", !willOpen);
      profileBtn.setAttribute("aria-expanded", String(willOpen));
    });
    document.addEventListener("click", (e) => {
      if (!popover.contains(e.target) && !profileBtn.contains(e.target)) {
        popover.classList.add("hidden");
        profileBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  // Quick theme toggles
  const quickThemeBtn = document.getElementById("quickThemeToggleBtn");
  const topbarThemeBtn = document.getElementById("topbarThemeBtn");
  const toggleTheme = () => applyTheme(getTheme() === "dark" ? "light" : "dark", true);
  if (quickThemeBtn) quickThemeBtn.addEventListener("click", toggleTheme);
  if (topbarThemeBtn) topbarThemeBtn.addEventListener("click", toggleTheme);

  // Settings Modal
  const modal = document.getElementById("settingsModal");
  const openSettingsBtn = document.getElementById("openSettingsBtn");
  const closeSettingsBtn = document.getElementById("closeSettingsBtn");
  const saveSettingsBtn = document.getElementById("saveSettingsBtn");
  const modelSelect = document.getElementById("chatModelSelect");
  const llmEndpoint = document.getElementById("llmEndpoint");
  const llmModel = document.getElementById("llmModel");
  const toggleMlBadges = document.getElementById("toggleMlBadges");
  const testEngineBtn = document.getElementById("testEngineBtn");
  const engineStatusText = document.getElementById("engineStatusText");

  if (testEngineBtn && engineStatusText) {
    testEngineBtn.addEventListener("click", async () => {
      const urlVal = llmEndpoint ? llmEndpoint.value.trim() : "";
      engineStatusText.textContent = "Checking endpoint…";
      try {
        const res = await fetch(`/api/engine/status?endpoint=${encodeURIComponent(urlVal)}`);
        const data = await res.json();
        engineStatusText.textContent = data.message || (data.available ? "Connected." : "Offline.");
        if (data.available && data.models && data.models.length && llmModel && !llmModel.value.trim()) {
          llmModel.value = data.models[0];
        }
      } catch (_e) {
        engineStatusText.textContent = "Could not check engine status.";
      }
    });
  }

  function syncSettingsUI() {
    if (modelSelect) modelSelect.value = state.settings.model;
    if (llmEndpoint) llmEndpoint.value = state.settings.llmEndpoint;
    if (llmModel) llmModel.value = state.settings.llmModel;
    if (toggleMlBadges) toggleMlBadges.checked = Boolean(state.settings.showMlBadges);
    document.querySelectorAll(".simple-checkin-card").forEach((el) => {
      el.classList.toggle("hidden", !state.settings.showMlBadges);
    });
  }
  syncSettingsUI();

  document.querySelectorAll("[data-theme-option]").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeOption, true));
  });

  function openModal() {
    if (popover) popover.classList.add("hidden");
    if (modal) modal.classList.remove("hidden");
  }
  function closeModal() {
    if (modal) modal.classList.add("hidden");
  }

  if (openSettingsBtn) openSettingsBtn.addEventListener("click", openModal);
  if (closeSettingsBtn) closeSettingsBtn.addEventListener("click", closeModal);
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeModal();
    });
  }
  if (saveSettingsBtn) {
    saveSettingsBtn.addEventListener("click", () => {
      state.settings.model = modelSelect ? modelSelect.value : "rf";
      state.settings.llmEndpoint = llmEndpoint ? llmEndpoint.value.trim() : "";
      state.settings.llmModel = llmModel ? llmModel.value.trim() : "";
      state.settings.showMlBadges = toggleMlBadges ? toggleMlBadges.checked : true;
      saveSettings();
      syncSettingsUI();
      closeModal();
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (modal && !modal.classList.contains("hidden")) closeModal();
      if (popover && !popover.classList.contains("hidden")) popover.classList.add("hidden");
      if (appShell && isMobile()) appShell.classList.remove("mobile-sidebar-open");
    }
  });
}

/* ===== Sidebar Conversations ===== */
async function loadConversationsList() {
  const listEl = document.getElementById("chatHistoryList");
  if (!listEl) return;

  try {
    const res = await fetch("/api/conversations");
    if (!res.ok) return;
    const data = await res.json();
    state.conversations = data.conversations || [];
    renderConversationsList();
  } catch (_e) {}
}

function renderConversationsList() {
  const listEl = document.getElementById("chatHistoryList");
  if (!listEl) return;

  const searchEl = document.getElementById("chatSearchInput");
  const query = searchEl ? searchEl.value.trim().toLowerCase() : "";
  const filtered = query
    ? state.conversations.filter((c) => String(c.title || "").toLowerCase().includes(query))
    : state.conversations;

  if (!filtered.length) {
    listEl.innerHTML = `<div class="history-empty">${query ? "No matching chats" : "No saved chats yet"}</div>`;
    return;
  }

  listEl.innerHTML = "";
  filtered.forEach((conv) => {
    const row = document.createElement("div");
    row.className = `history-item${conv.id === state.activeConversationId ? " active" : ""}`;
    row.dataset.id = String(conv.id);

    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "history-item-btn";
    openBtn.textContent = conv.title || "New conversation";
    openBtn.title = conv.title || "New conversation";
    openBtn.addEventListener("click", () => {
      if (document.body.dataset.page === "chat") {
        openConversation(conv.id);
        const appShell = document.getElementById("appShell");
        if (appShell && window.innerWidth <= 960) {
          appShell.classList.remove("mobile-sidebar-open");
        }
      } else {
        window.location.href = `/chat?conv=${conv.id}`;
      }
    });

    const actions = document.createElement("div");
    actions.className = "history-actions";

    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.className = "history-action-btn";
    renameBtn.title = "Rename chat";
    renameBtn.setAttribute("aria-label", "Rename chat");
    renameBtn.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>';
    renameBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      startInlineRename(row, conv);
    });

    const deleteBtn = document.createElement("button");
    deleteBtn.type = "button";
    deleteBtn.className = "history-action-btn delete";
    deleteBtn.title = "Delete chat";
    deleteBtn.setAttribute("aria-label", "Delete chat");
    deleteBtn.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/></svg>';
    deleteBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await deleteConversationItem(conv.id);
    });

    actions.appendChild(renameBtn);
    actions.appendChild(deleteBtn);
    row.appendChild(openBtn);
    row.appendChild(actions);
    listEl.appendChild(row);
  });
}

function startInlineRename(row, conv) {
  row.innerHTML = "";
  const input = document.createElement("input");
  input.type = "text";
  input.className = "history-rename-input";
  input.value = conv.title || "";
  input.maxLength = 80;
  row.appendChild(input);
  input.focus();
  input.select();

  let committed = false;
  async function commit() {
    if (committed) return;
    committed = true;
    const nextTitle = input.value.trim();
    if (nextTitle && nextTitle !== conv.title) {
      try {
        const res = await fetch(`/api/conversations/${conv.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: nextTitle }),
        });
        if (res.ok) {
          const data = await res.json();
          conv.title = data.conversation.title;
          if (conv.id === state.activeConversationId) {
            const titleEl = document.getElementById("chatTitle");
            if (titleEl) titleEl.textContent = conv.title;
          }
        }
      } catch (_e) {}
    }
    renderConversationsList();
  }

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      commit();
    } else if (e.key === "Escape") {
      committed = true;
      renderConversationsList();
    }
  });
  input.addEventListener("blur", commit);
}

async function deleteConversationItem(conversationId) {
  if (!window.confirm("Delete this conversation?")) return;
  try {
    const res = await fetch(`/api/conversations/${conversationId}`, { method: "DELETE" });
    if (!res.ok) return;
    state.conversations = state.conversations.filter((c) => c.id !== conversationId);
    if (state.activeConversationId === conversationId && document.body.dataset.page === "chat") {
      resetChatToWelcome();
    } else {
      renderConversationsList();
    }
  } catch (_e) {}
}

/* ===== Chat Page ===== */
let chatUI = null;

function welcomeHtml() {
  return `
    <div class="welcome-state" id="welcomeState">
      <img src="${SERENE_LOGO_URL}" alt="Serene" class="welcome-logo" />
      <h1>How are you feeling today?</h1>
      <p class="welcome-sub">
        Take a moment for yourself. Share what's on your mind, and let's explore it together.
      </p>
      <div class="prompt-grid">
        <button type="button" class="prompt-card" data-prompt="I'm feeling stressed and overwhelmed lately.">
          <span class="prompt-title">I'm feeling stressed</span>
          <span class="prompt-desc">Slow down and talk through what's piling up</span>
        </button>
        <button type="button" class="prompt-card" data-prompt="I want to understand my emotions better right now.">
          <span class="prompt-title">I want to understand my emotions</span>
          <span class="prompt-desc">Explore what might be sitting beneath the surface</span>
        </button>
        <button type="button" class="prompt-card" data-prompt="I need help organizing my thoughts and next steps.">
          <span class="prompt-title">I need help organizing my thoughts</span>
          <span class="prompt-desc">Untangle ideas into small, manageable steps</span>
        </button>
        <button type="button" class="prompt-card" data-prompt="I want to reflect on my day and notice what helped.">
          <span class="prompt-title">I want to reflect on my day</span>
          <span class="prompt-desc">A calm check-in to close or reset your day</span>
        </button>
      </div>
    </div>`;
}

function resetChatToWelcome() {
  if (!chatUI) return;
  stopGeneration();
  state.activeConversationId = null;
  state.chatHistory = [];
  if (chatUI.titleEl) chatUI.titleEl.textContent = "Serene";
  if (chatUI.stageBadge) chatUI.stageBadge.classList.add("hidden");
  const insLink = document.getElementById("viewInsightsLink");
  if (insLink) insLink.classList.add("hidden");
  const sumBtn = document.getElementById("summarizeChatBtn");
  if (sumBtn) sumBtn.classList.add("hidden");
  const clearBtn = document.getElementById("clearChatBtn");
  if (clearBtn) clearBtn.classList.add("hidden");
  chatUI.messagesEl.innerHTML = welcomeHtml();
  chatUI.bindPromptCards();
  renderConversationsList();
  window.history.replaceState({}, "", "/chat");
}

function stopGeneration() {
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
  state.isGenerating = false;
  if (chatUI) {
    chatUI.sendBtn.classList.remove("hidden");
    chatUI.stopBtn.classList.add("hidden");
  }
}

let openConvAbort = null;

function showChatBanner(message, { type = "info" } = {}) {
  if (!chatUI || !chatUI.messagesEl) return;
  let banner = document.getElementById("chatStatusBanner");
  if (!banner) {
    banner = document.createElement("div");
    banner.id = "chatStatusBanner";
    banner.className = `flash flash-${type}`;
    banner.style.margin = "12px auto 0";
    banner.style.maxWidth = "760px";
    chatUI.messagesEl.prepend(banner);
  }
  banner.className = `flash flash-${type}`;
  banner.textContent = message;
}

async function openConversation(conversationId) {
  if (!chatUI || !conversationId) return;
  stopGeneration();
  if (openConvAbort) {
    openConvAbort.abort();
  }
  openConvAbort = new AbortController();

  try {
    const res = await fetch(`/api/conversations/${conversationId}`, {
      signal: openConvAbort.signal,
    });
    const data = await res.json().catch(() => ({}));

    if (res.status === 401 || data.auth_required) {
      showChatBanner("Your session expired due to inactivity. Redirecting to sign in…", { type: "info" });
      const nextTarget = encodeURIComponent(`/chat?conv=${conversationId}`);
      window.location.href = `/login?next=${nextTarget}`;
      return;
    }

    if (!res.ok || !data.conversation) {
      if (res.status === 404 && isAuthenticated()) {
        try {
          const sessRes = await fetch("/api/session");
          const sess = await sessRes.json().catch(() => ({}));
          if (sess && sess.authenticated === false) {
            showChatBanner("Your session expired. Redirecting to sign in…", { type: "info" });
            window.location.href = `/login?next=${encodeURIComponent(`/chat?conv=${conversationId}`)}`;
            return;
          }
        } catch (_ignored) {}
      }
      showChatBanner(data.error || "Unable to open this conversation right now.", { type: "error" });
      loadConversationsList();
      return;
    }

    state.activeConversationId = data.conversation.id;
    state.chatHistory = [];
    if (chatUI.titleEl) chatUI.titleEl.textContent = data.conversation.title || "Serene";
    chatUI.messagesEl.innerHTML = "";

    const msgs = data.messages || [];
    if (!msgs.length) {
      chatUI.messagesEl.innerHTML = welcomeHtml();
      chatUI.bindPromptCards();
    } else {
      msgs.forEach((m) => {
        chatUI.appendMessage(m.role, m.content, {
          prediction: m.prediction,
          checkin: m.checkin,
          messageId: m.id,
          llmUsed: m.llm_used,
          timestamp: m.created_at,
        });
        state.chatHistory.push({ role: m.role, content: m.content });
        if (m.role === "assistant" && (m.checkin || m.prediction)) {
          chatUI.updateStagePill(m.prediction, m.checkin);
        }
      });
      chatUI.refreshRegenerateButtons();
      chatUI.scrollToBottom();
    }
    const sumBtn = document.getElementById("summarizeChatBtn");
    if (sumBtn) sumBtn.classList.remove("hidden");
    const insLink = document.getElementById("viewInsightsLink");
    if (insLink && isAuthenticated()) {
      insLink.href = `/reports?conv=${conversationId}`;
      insLink.classList.remove("hidden");
    }
    const clearBtn = document.getElementById("clearChatBtn");
    if (clearBtn) clearBtn.classList.remove("hidden");
    renderConversationsList();
    window.history.replaceState({}, "", `/chat?conv=${conversationId}`);
  } catch (err) {
    if (err && err.name === "AbortError") return;
    showChatBanner("Network issue while loading conversation. Please try again.", { type: "error" });
  }
}

function initChatPage() {
  const messagesEl = document.getElementById("chatMessages");
  const form = document.getElementById("chatForm");
  const input = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");
  const stopBtn = document.getElementById("stopBtn");
  const titleEl = document.getElementById("chatTitle");
  const stageBadge = document.getElementById("sessionStageBadge");

  if (!messagesEl || !form || !input || !sendBtn || !stopBtn) return;

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function autoResize() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 168)}px`;
    sendBtn.disabled = input.value.trim().length === 0;
  }

  function setGenerating(active) {
    state.isGenerating = active;
    sendBtn.classList.toggle("hidden", active);
    stopBtn.classList.toggle("hidden", !active);
  }

  function fallbackCheckin(prediction, safety) {
    const isCrisis = Boolean(
      (prediction && (prediction.suppress_numeric_score || prediction.crisis_detected)) ||
      (safety && safety.level === "crisis")
    );
    if (isCrisis) {
      return {
        is_crisis: true,
        title: "Support Available",
        state_label: "Immediate Support Recommended",
        summary: "It sounds like you may be going through a very difficult moment right now.",
        feeling: "Heavy distress",
        intensity: "Please reach out",
        meaning: "You don't have to carry this alone. Connecting with someone you trust or a helpline can help.",
        suggestion: "Reach out to a trusted person, or call 112 (emergency) or 14416 (Tele-MANAS, India).",
        note: "This is only an AI-generated interpretation of your message. It may not fully reflect how you're feeling.",
        details: {
          main_emotion: "Distress",
          other_emotions: [],
          estimated_intensity: "High priority support",
          explanation: "Immediate support resources are shown directly so your safety comes first.",
          limitations: "Serene is an educational wellness tool, not emergency care or a licensed therapist.",
        },
      };
    }
    const stage = String((prediction && prediction.stage) || "minimum").toLowerCase();
    const map = {
      minimum: { state: "Calm & Steady", feeling: "Calm", intensity: "Low", summary: "Your message sounds calm and reflective right now.", meaning: "You seem to be pausing to check in without strong stress cues.", suggestion: "Keep protecting a little quiet time for rest and steady habits." },
      mild: { state: "Mild Stress", feeling: "Stress", intensity: "Mild", summary: "Your message suggests that you may be experiencing some stress or emotional pressure right now.", meaning: "You may be feeling some pressure or overwhelm lately.", suggestion: "Take a short break, breathe slowly, or talk with someone you trust." },
      moderate: { state: "Moderate Stress", feeling: "Stress", intensity: "Moderate", summary: "Your message suggests that things may be feeling quite heavy or stressful right now.", meaning: "You may be carrying a noticeable amount of emotional weight lately.", suggestion: "Pause, focus on one small step at a time, and consider leaning on someone you trust." },
      severe: { state: "High Stress", feeling: "Heavy stress", intensity: "High", summary: "Your message suggests you may be going through a really demanding stretch right now.", meaning: "Things may feel exhausting to handle alone at the moment.", suggestion: "Consider reaching out to a trusted friend, family member, or counselor for support." },
    };
    const pick = map[stage] || map.mild;
    return {
      is_crisis: false,
      title: "Emotional Check-In",
      state_label: pick.state,
      summary: pick.summary,
      feeling: pick.feeling,
      intensity: pick.intensity,
      meaning: pick.meaning,
      suggestion: pick.suggestion,
      note: "This is only an AI-generated interpretation of your message. It may not fully reflect how you're feeling.",
      details: {
        main_emotion: pick.feeling,
        other_emotions: [],
        estimated_intensity: pick.intensity,
        explanation: `Your wording leaned mostly toward ${pick.feeling.toLowerCase()} cues.`,
        limitations: "This check-in is based only on the wording of a single message. It may misunderstand tone or context and is not a medical diagnosis.",
      },
    };
  }

  function updateStagePill(prediction, checkin) {
    if (!stageBadge || (!prediction && !checkin)) return;
    if (!state.settings.showMlBadges && !(checkin && checkin.is_crisis)) {
      stageBadge.classList.add("hidden");
      return;
    }
    const info = checkin || fallbackCheckin(prediction);
    stageBadge.className = `stage-pill live-reading-pill ${info.is_crisis ? "stage-extremely-severe" : "stage-minimum"}`;
    stageBadge.textContent = info.state_label;
    stageBadge.classList.remove("hidden");
  }

  function refreshRegenerateButtons() {
    messagesEl.querySelectorAll(".regen-btn").forEach((b) => b.remove());
    const assistantRows = messagesEl.querySelectorAll(".msg-row.assistant");
    if (!assistantRows.length) return;
    const lastRow = assistantRows[assistantRows.length - 1];
    const actions = lastRow.querySelector(".msg-actions");
    if (!actions) return;

    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "msg-action-btn regen-btn";
    regenBtn.title = "Regenerate response";
    regenBtn.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg><span>Regenerate</span>';
    regenBtn.addEventListener("click", () => regenerateLastResponse());
    actions.appendChild(regenBtn);
  }

  function buildAssistantExtras(row, rawText, { prediction, checkin, messageId, timestamp, safety, userNeed }) {
    const body = row.querySelector(".msg-body");

    if (checkin || prediction) {
      const info = checkin || fallbackCheckin(prediction, safety);
      if (info.is_crisis || info.is_clarify) {
        const card = document.createElement("div");
        card.className = `crisis-card${info.is_imminent ? " crisis-imminent" : ""}${info.is_clarify ? " crisis-clarify" : ""}`;
        const helplines = (info.helplines || [
          { name: "Tele-MANAS", number: "14416", desc: "Free, confidential, 24/7 mental health support in India" },
          { name: "Emergency", number: "112", desc: "For immediate danger or emergency assistance" },
        ])
          .map(
            (h) => `
            <a class="helpline-item" href="tel:${escapeHtml(h.number)}">
              <span class="helpline-name">${escapeHtml(h.name)}: <strong>${escapeHtml(h.number)}</strong></span>
              <span class="helpline-desc">${escapeHtml(h.desc)}</span>
            </a>`
          )
          .join("");

        card.innerHTML = `
          <h4 class="crisis-title">${escapeHtml(info.title || "You Don't Have to Face This Alone")}</h4>
          <p class="crisis-copy">${escapeHtml(info.summary || "I'm sorry you're going through something so painful. You deserve support.")}</p>
          <div class="crisis-helpline-label">Get Support</div>
          <div class="crisis-helplines">${helplines}</div>
          ${info.guidance ? `<p class="crisis-copy">${escapeHtml(info.guidance)}</p>` : ""}
          ${info.safety_question ? `<p class="crisis-question">${escapeHtml(info.safety_question)}</p>` : ""}
        `;
        body.appendChild(card);
      } else if (state.settings.showMlBadges && userNeed !== "insight_request") {
        const card = document.createElement("div");
        card.className = "simple-checkin-card";
        const emotionText = info.emotion || info.feeling || info.state_label || "Unclear";
        const intensityLevel = ["Low", "Moderate", "High"].includes(info.intensity)
          ? info.intensity
          : "Moderate";

        card.innerHTML = `
          <div class="simple-checkin-top">
            <div class="simple-checkin-field">
              <span class="simple-checkin-label">Emotion</span>
              <span class="simple-checkin-value">${escapeHtml(emotionText)}</span>
            </div>
            <div class="simple-checkin-field simple-checkin-intensity">
              <span class="simple-checkin-label">Intensity</span>
              <span class="intensity-pill intensity-${intensityLevel.toLowerCase()}">${escapeHtml(intensityLevel)}</span>
            </div>
          </div>
          <div class="simple-checkin-suggestion">
            <span class="simple-checkin-label">Suggestion</span>
            <p>${escapeHtml(info.suggestion || "Take a short pause and go one small step at a time.")}</p>
          </div>
        `;
        body.appendChild(card);
      }
    }

    if (userNeed === "insight_request" && isAuthenticated() && state.activeConversationId) {
      const linkCard = document.createElement("div");
      linkCard.className = "insight-chat-pill";
      linkCard.innerHTML = `
        <span>Want the full structured reflection saved privately?</span>
        <a class="btn-ghost btn-sm" href="/reports?conv=${encodeURIComponent(state.activeConversationId)}">Open Mental Health Insights →</a>
      `;
      body.appendChild(linkCard);
    }

    const footer = document.createElement("div");
    footer.className = "msg-footer";

    const actions = document.createElement("div");
    actions.className = "msg-actions";

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "msg-action-btn";
    copyBtn.title = "Copy response";
    copyBtn.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg><span>Copy</span>';
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(rawText);
        copyBtn.classList.add("copied");
        copyBtn.querySelector("span").textContent = "Copied";
        setTimeout(() => {
          copyBtn.classList.remove("copied");
          copyBtn.querySelector("span").textContent = "Copy";
        }, 1600);
      } catch (_e) {}
    });
    actions.appendChild(copyBtn);

    const isCrisisMsg = Boolean((checkin && (checkin.is_crisis || checkin.is_clarify)) || (prediction && prediction.crisis_detected));
    if (isAuthenticated() && messageId && !isCrisisMsg) {
      ["up", "down"].forEach((rating) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "msg-action-btn feedback-btn";
        btn.setAttribute("aria-label", rating === "up" ? "Helpful reply" : "Not helpful reply");
        btn.setAttribute("aria-pressed", "false");
        btn.title = rating === "up" ? "Helpful" : "Not helpful";
        btn.innerHTML =
          rating === "up"
            ? '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3z"/><path d="M7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"/></svg>'
            : '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3z"/><path d="M17 2h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"/></svg>';
        btn.addEventListener("click", async () => {
          try {
            const resp = await fetch("/api/chat/feedback", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ assistant_message_id: messageId, rating }),
            });
            if (resp.ok) {
              actions.querySelectorAll(".feedback-btn").forEach((b) => {
                b.classList.remove("feedback-active");
                b.setAttribute("aria-pressed", "false");
              });
              btn.classList.add("feedback-active");
              btn.setAttribute("aria-pressed", "true");
            }
          } catch (_e) {}
        });
        actions.appendChild(btn);
      });
    }

    const timeEl = document.createElement("span");
    timeEl.className = "msg-timestamp";
    timeEl.textContent = formatTimestamp(timestamp);

    footer.appendChild(actions);
    footer.appendChild(timeEl);
    body.appendChild(footer);
  }

  function appendMessage(role, content, opts = {}) {
    const welcome = document.getElementById("welcomeState");
    if (welcome) welcome.remove();

    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    const inner = document.createElement("div");
    inner.className = "msg-inner";

    if (role === "assistant") {
      const avatar = document.createElement("img");
      avatar.className = "ai-avatar";
      avatar.src = SERENE_LOGO_URL;
      avatar.alt = "Serene";
      inner.appendChild(avatar);
    }

    const body = document.createElement("div");
    body.className = "msg-body";

    const bubble = document.createElement("div");
    bubble.className = `msg-bubble${role === "assistant" ? " markdown-body" : ""}`;
    if (opts.loading) {
      bubble.innerHTML =
        '<div class="typing-indicator" aria-label="Generating response"><span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span></div>';
    } else if (role === "assistant") {
      bubble.innerHTML = renderMarkdown(content);
    } else {
      bubble.textContent = content;
    }
    body.appendChild(bubble);

    if (role === "user") {
      const ts = document.createElement("span");
      ts.className = "msg-timestamp";
      ts.style.marginTop = "4px";
      ts.textContent = formatTimestamp(opts.timestamp);
      body.appendChild(ts);
    }

    inner.appendChild(body);
    row.appendChild(inner);

    if (role === "assistant" && !opts.loading) {
      buildAssistantExtras(row, content, opts);
    }

    messagesEl.appendChild(row);
    scrollToBottom();
    return row;
  }

  async function requestReply(userMessage, { regenerate = false } = {}) {
    if (state.isGenerating) return;
    setGenerating(true);

    const loadingRow = appendMessage("assistant", "", { loading: true });
    const bubble = loadingRow.querySelector(".msg-bubble");
    state.abortController = new AbortController();

    let streamedText = "";
    let metaPrediction = null;
    let metaCheckin = null;
    let metaSafety = null;
    let metaEngine = "hybrid_builtin";
    let metaUserNeed = null;
    let metaConversationInsight = null;
    let metaTimestamp = null;
    let metaMessageId = null;
    let gotFirstToken = false;

    const analysisContext = state.pendingAnalysisContext || "";
    state.pendingAnalysisContext = "";
    const banner = document.getElementById("analysisContextBanner");
    if (banner) banner.remove();

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          message: userMessage,
          conversation_id: state.activeConversationId,
          regenerate,
          model: state.settings.model,
          llm_endpoint: state.settings.llmEndpoint,
          llm_model: state.settings.llmModel,
          analysis_context: analysisContext,
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        bubble.textContent = errData.error || "Something went wrong.";
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          let eventName = "message";
          const dataLines = [];
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).trim());
            }
          }
          if (!dataLines.length) continue;
          let payload;
          try {
            payload = JSON.parse(dataLines.join("\n"));
          } catch (_e) {
            continue;
          }

          if (eventName === "meta") {
            metaPrediction = payload.prediction;
            metaCheckin = payload.checkin || null;
            metaSafety = payload.safety;
            if (payload.conversation) {
              state.activeConversationId = payload.conversation.id;
              if (titleEl) titleEl.textContent = payload.conversation.title || "Serene";
              const sumBtn = document.getElementById("summarizeChatBtn");
              if (sumBtn) sumBtn.classList.remove("hidden");
              const insLink = document.getElementById("viewInsightsLink");
              if (insLink && isAuthenticated()) {
                insLink.href = `/reports?conv=${payload.conversation.id}`;
                insLink.classList.remove("hidden");
              }
              const clearBtn = document.getElementById("clearChatBtn");
              if (clearBtn) clearBtn.classList.remove("hidden");
              window.history.replaceState({}, "", `/chat?conv=${payload.conversation.id}`);
              loadConversationsList();
            }
            updateStagePill(metaPrediction, metaCheckin);
          } else if (eventName === "engine") {
            metaEngine = payload.engine || metaEngine;
          } else if (eventName === "token") {
            if (!gotFirstToken) {
              gotFirstToken = true;
              bubble.classList.add("markdown-body");
            }
            streamedText += payload.delta || "";
            bubble.innerHTML = renderMarkdown(streamedText);
            scrollToBottom();
          } else if (eventName === "done") {
            streamedText = payload.reply || streamedText;
            metaEngine = payload.engine || metaEngine;
            metaUserNeed = payload.user_need || metaUserNeed;
            metaConversationInsight = payload.conversation_insight || null;
            metaSafety = payload.safety || metaSafety;
            metaTimestamp = payload.assistant_message ? payload.assistant_message.created_at : null;
            metaMessageId = payload.assistant_message ? payload.assistant_message.id : null;
            bubble.classList.add("markdown-body");
            bubble.innerHTML = renderMarkdown(streamedText);
            if (payload.conversation) {
              state.activeConversationId = payload.conversation.id;
              loadConversationsList();
            }
          }
        }
      }

      if (streamedText) {
        buildAssistantExtras(loadingRow, streamedText, {
          prediction: metaPrediction,
          checkin: metaCheckin,
          messageId: metaMessageId,
          llmUsed: metaEngine === "ollama_local" || metaEngine === "qwen3_lora_local",
          timestamp: metaTimestamp,
          engine: metaEngine,
          safety: metaSafety,
          userNeed: metaUserNeed,
          conversationInsight: metaConversationInsight,
        });
        refreshRegenerateButtons();
        if (regenerate && state.chatHistory.length && state.chatHistory[state.chatHistory.length - 1].role === "assistant") {
          state.chatHistory[state.chatHistory.length - 1].content = streamedText;
        } else {
          state.chatHistory.push({ role: "user", content: userMessage });
          state.chatHistory.push({ role: "assistant", content: streamedText });
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        if (streamedText.trim()) {
          bubble.classList.add("markdown-body");
          bubble.innerHTML = renderMarkdown(streamedText);
          buildAssistantExtras(loadingRow, streamedText, {
            prediction: metaPrediction,
            checkin: metaCheckin,
            llmUsed: metaEngine === "ollama_local" || metaEngine === "qwen3_lora_local",
            timestamp: metaTimestamp,
            engine: metaEngine,
            safety: metaSafety,
            userNeed: metaUserNeed,
            conversationInsight: metaConversationInsight,
          });
          refreshRegenerateButtons();
          if (regenerate && state.chatHistory.length && state.chatHistory[state.chatHistory.length - 1].role === "assistant") {
            state.chatHistory[state.chatHistory.length - 1].content = streamedText;
          } else {
            state.chatHistory.push({ role: "user", content: userMessage });
            state.chatHistory.push({ role: "assistant", content: streamedText });
          }
        } else {
          bubble.innerHTML = "<em>Generation stopped.</em>";
          if (!regenerate) {
            state.chatHistory.push({ role: "user", content: userMessage });
          }
          refreshRegenerateButtons();
        }
      } else {
        bubble.textContent = "Could not reach the Flask backend. Make sure `app.py` is running.";
      }
    } finally {
      state.abortController = null;
      setGenerating(false);
    }
  }

  async function sendMessage() {
    const msg = input.value.trim();
    if (!msg || state.isGenerating) return;
    input.value = "";
    autoResize();
    appendMessage("user", msg);
    await requestReply(msg);
  }

  async function regenerateLastResponse() {
    if (state.isGenerating) return;
    const lastUser = [...state.chatHistory].reverse().find((m) => m.role === "user");
    if (!lastUser) return;
    const assistantRows = messagesEl.querySelectorAll(".msg-row.assistant");
    if (assistantRows.length) {
      assistantRows[assistantRows.length - 1].remove();
    }
    await requestReply(lastUser.content, { regenerate: true });
  }

  function bindPromptCards() {
    messagesEl.querySelectorAll(".prompt-card").forEach((card) => {
      card.addEventListener("click", () => {
        input.value = card.dataset.prompt || "";
        autoResize();
        sendMessage();
      });
    });
  }

  chatUI = {
    messagesEl,
    sendBtn,
    stopBtn,
    titleEl,
    stageBadge,
    bindPromptCards,
    appendMessage,
    updateStagePill,
    refreshRegenerateButtons,
    scrollToBottom,
  };

  bindPromptCards();
  autoResize();

  input.addEventListener("input", autoResize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage();
  });
  stopBtn.addEventListener("click", stopGeneration);

  const clearChatBtn = document.getElementById("clearChatBtn");
  if (clearChatBtn) {
    clearChatBtn.addEventListener("click", () => resetChatToWelcome());
  }

  const summarizeChatBtn = document.getElementById("summarizeChatBtn");
  if (summarizeChatBtn) {
    summarizeChatBtn.addEventListener("click", async () => {
      if (!state.activeConversationId) return;
      summarizeChatBtn.disabled = true;
      summarizeChatBtn.textContent = "Summarizing…";
      try {
        const res = await fetch(`/api/memories/summarize/${state.activeConversationId}`, {
          method: "POST",
        });
        if (res.ok) {
          summarizeChatBtn.textContent = "Sent to Memory review ✓";
          setTimeout(() => {
            summarizeChatBtn.textContent = "Save to memory";
            summarizeChatBtn.disabled = false;
          }, 2400);
          return;
        }
      } catch (_e) {}
      summarizeChatBtn.textContent = "Save to memory";
      summarizeChatBtn.disabled = false;
    });
  }

  const params = new URLSearchParams(window.location.search);
  const initialConvId = params.get("conv");
  if (initialConvId) {
    openConversation(Number(initialConvId));
  }

  if (params.get("from_analysis") === "1") {
    try {
      const raw = sessionStorage.getItem("serene_analysis_context");
      if (raw) {
        const parsed = JSON.parse(raw);
        sessionStorage.removeItem("serene_analysis_context");
        state.pendingAnalysisContext = parsed.summary || "";
        input.value = "Can you help me understand and reflect on my latest emotion analysis?";
        autoResize();
        const wrap = document.querySelector(".composer-wrap");
        if (wrap) {
          const banner = document.createElement("div");
          banner.id = "analysisContextBanner";
          banner.className = "analysis-context-banner";
          banner.innerHTML = `<span>Attached analysis: <strong>${escapeHtml(parsed.label || "Emotion report")}</strong></span><button type="button" class="history-action-btn" aria-label="Remove attachment">✕</button>`;
          banner.querySelector("button").addEventListener("click", () => {
            state.pendingAnalysisContext = "";
            banner.remove();
          });
          wrap.prepend(banner);
        }
        input.focus();
      }
    } catch (_e) {}
  }
}

/* ===== Emotion & Distress Analyzer Page ===== */
const ANALYZER_LOCAL_KEY = "serene_guest_analyses";
// Monochromatic Sage Green emotion palette
const EMOTION_HEX = {
  sadness: "#253D32",
  fear: "#496B57",
  anger: "#5E806A",
  joy: "#789A83",
  neutral: "#B5CCBA",
};

function initAnalyzerPage() {
  const input = document.getElementById("analyzerInput");
  const runBtn = document.getElementById("runAnalyzeBtn");
  const modelSelect = document.getElementById("analyzerModelSelect");
  const resultsWrap = document.getElementById("analyzerResults");
  const barsContainer = document.getElementById("eaBarsContainer");
  const badgesRow = document.getElementById("eaBadgesRow");
  const interpText = document.getElementById("eaInterpretationText");
  const disclaimerText = document.getElementById("eaDisclaimerText");
  const backendNote = document.getElementById("eaBackendNote");
  const moodSummaryEl = document.getElementById("eaMoodSummary");
  const stressListEl = document.getElementById("eaStressList");
  const positiveListEl = document.getElementById("eaPositiveList");
  const suggestionsEl = document.getElementById("eaSuggestionsList");
  const discussBtn = document.getElementById("discussInChatBtn");
  const refreshBtn = document.getElementById("refreshHistoryBtn");
  const chartWrap = document.getElementById("emotionTrendChart");
  const historyListEl = document.getElementById("analyzerHistoryList");
  const historyNoteEl = document.getElementById("historyComparisonNote");

  if (!input || !runBtn || !resultsWrap) return;

  let latestReport = null;

  function saveGuestAnalysis(report) {
    try {
      const existing = JSON.parse(localStorage.getItem(ANALYZER_LOCAL_KEY) || "[]");
      existing.unshift({
        date: new Date().toISOString().slice(0, 16).replace("T", " "),
        day: new Date().toISOString().slice(0, 10),
        preview: report.input_preview.slice(0, 90),
        emotions: report.emotions,
        dominant: report.dominant_emotion,
        intensity: report.intensity,
        report: report.mood_summary,
      });
      localStorage.setItem(ANALYZER_LOCAL_KEY, JSON.stringify(existing.slice(0, 20)));
    } catch (_e) {}
  }

  function renderReport(report) {
    latestReport = report;
    resultsWrap.classList.remove("hidden");

    if (report.distress && report.distress.suppress_numeric_score) {
      barsContainer.innerHTML = `
        <div class="crisis-card">
          <h4 class="crisis-title">You Don't Have to Face This Alone</h4>
          <p class="crisis-copy">I'm sorry you're going through something so painful. You deserve support, and you don't have to handle this by yourself.</p>
          <div class="crisis-helpline-label">Get Support</div>
          <div class="crisis-helplines">
            <a class="helpline-item" href="tel:14416">
              <span class="helpline-name">Tele-MANAS: <strong>14416</strong></span>
              <span class="helpline-desc">Free, confidential, 24/7 mental health support in India</span>
            </a>
            <a class="helpline-item" href="tel:112">
              <span class="helpline-name">Emergency: <strong>112</strong></span>
              <span class="helpline-desc">For immediate danger or emergency assistance</span>
            </a>
          </div>
          <p class="crisis-question">Are you in immediate danger or thinking about hurting yourself right now?</p>
        </div>`;
      badgesRow.innerHTML = "";
      if (discussBtn) discussBtn.classList.add("hidden");
    } else {
      if (discussBtn) discussBtn.classList.remove("hidden");
      barsContainer.innerHTML = report.emotion_breakdown
        .map(
          (item) => `
          <div class="ea-bar-row">
            <span class="ea-bar-label">${escapeHtml(item.label)}</span>
            <div class="ea-bar-track">
              <div class="ea-bar-fill" style="width:${item.percent}%;background:${item.color}"></div>
            </div>
            <span class="ea-bar-pct">${item.percent}%</span>
          </div>`
        )
        .join("");

      const intensityClass =
        report.intensity.level === "High"
          ? "stage-severe"
          : report.intensity.level === "Moderate"
          ? "stage-moderate"
          : "stage-minimum";

      const friendlyLevel =
        report.distress.stage === "minimum"
          ? "Calm & Steady"
          : report.distress.stage === "mild"
          ? "Mild Stress"
          : report.distress.stage === "moderate"
          ? "Moderate Stress"
          : "High Stress";

      badgesRow.innerHTML = `
        <span class="stage-pill ${intensityClass}">Intensity: ${escapeHtml(report.intensity.level)}</span>
        <span class="stage-pill ${stageClass(report.distress.stage)}">Overall tone: ${escapeHtml(friendlyLevel)}</span>
        ${
          report.safety && report.safety.level !== "safe"
            ? '<span class="safety-chip">Extra Support Helpful</span>'
            : ""
        }
      `;
    }

    interpText.textContent = report.ai_explanation;
    disclaimerText.textContent = report.disclaimer;
    backendNote.textContent = "Based on language cues in this message · Private reflection";

    moodSummaryEl.textContent = report.mood_summary;
    stressListEl.innerHTML = report.stress_indicators.length
      ? report.stress_indicators.map((s) => `<span class="signal-chip stress">${escapeHtml(s)}</span>`).join("")
      : '<span class="muted-xs">No strong stress phrases detected.</span>';
    positiveListEl.innerHTML = report.positive_indicators.length
      ? report.positive_indicators.map((p) => `<span class="signal-chip positive">${escapeHtml(p)}</span>`).join("")
      : '<span class="muted-xs">No explicit positive markers noted.</span>';

    suggestionsEl.innerHTML = report.suggestions
      .map(
        (sg) => `
        <div class="suggestion-item">
          <strong>${escapeHtml(sg.title)}</strong>
          <span>${escapeHtml(sg.detail)}</span>
        </div>`
      )
      .join("");

    resultsWrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function renderTrendChart(daily) {
    if (!daily || !daily.length) {
      chartWrap.innerHTML = '<p class="muted-xs">Run a few analyses across days to see emotion trends here.</p>';
      return;
    }
    const width = Math.max(460, daily.length * 76);
    const height = 160;
    const padL = 34;
    const padB = 26;
    const padT = 12;
    const plotW = width - padL - 18;
    const plotH = height - padB - padT;

    const xFor = (idx) =>
      daily.length === 1 ? padL + plotW / 2 : padL + (idx / (daily.length - 1)) * plotW;
    const yFor = (val) => padT + plotH - (Math.max(0, Math.min(100, val)) / 100) * plotH;

    const emotions = ["sadness", "fear", "anger", "joy", "neutral"];
    const linesSvg = emotions
      .map((emo) => {
        const pts = daily.map((d, i) => `${xFor(i).toFixed(1)},${yFor(d.emotions[emo] || 0).toFixed(1)}`).join(" ");
        const dots = daily
          .map(
            (d, i) =>
              `<circle cx="${xFor(i).toFixed(1)}" cy="${yFor(d.emotions[emo] || 0).toFixed(1)}" r="3.2" fill="${EMOTION_HEX[emo]}"><title>${d.date} · ${emo}: ${d.emotions[emo] || 0}%</title></circle>`
          )
          .join("");
        return `${daily.length > 1 ? `<polyline fill="none" stroke="${EMOTION_HEX[emo]}" stroke-width="2" points="${pts}" />` : ""}${dots}`;
      })
      .join("");

    const xLabels = daily
      .map(
        (d, i) =>
          `<text x="${xFor(i).toFixed(1)}" y="${height - 6}" text-anchor="middle" fill="var(--muted)" font-size="10">${escapeHtml(d.date.slice(5))}</text>`
      )
      .join("");

    const gridSvg = [0, 50, 100]
      .map(
        (tick) =>
          `<line x1="${padL}" y1="${yFor(tick)}" x2="${width - 18}" y2="${yFor(tick)}" stroke="var(--border)" stroke-dasharray="3 3" /><text x="${padL - 6}" y="${yFor(tick) + 3}" text-anchor="end" fill="var(--muted)" font-size="10">${tick}%</text>`
      )
      .join("");

    chartWrap.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Emotion trend across days">
        ${gridSvg}
        ${linesSvg}
        ${xLabels}
      </svg>
      <div class="trend-legend">
        ${emotions
          .map(
            (e) =>
              `<span><span class="trend-legend-dot" style="background:${EMOTION_HEX[e]}"></span>${e[0].toUpperCase() + e.slice(1)}</span>`
          )
          .join("")}
      </div>`;
  }

  function renderHistoryList(recent) {
    if (!recent || !recent.length) {
      historyListEl.innerHTML = '<p class="muted-xs">No saved emotion analyses yet.</p>';
      return;
    }
    historyListEl.innerHTML = recent
      .map(
        (r) => `
        <div class="analyzer-history-item" data-id="${r.id || ""}">
          <div style="min-width:0">
            <strong style="text-transform:capitalize">${escapeHtml(r.dominant)}</strong>
            <span class="muted-xs">· ${escapeHtml(r.date)}</span>
            <div class="muted-xs" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:520px">${escapeHtml(r.preview || r.report)}</div>
          </div>
          <div style="display:flex;align-items:center;gap:6px">
            <span class="stage-pill ${r.intensity && r.intensity.level === "High" ? "stage-severe" : r.intensity && r.intensity.level === "Moderate" ? "stage-moderate" : "stage-minimum"}">${escapeHtml((r.intensity && r.intensity.level) || "Low")}</span>
            ${r.id && isAuthenticated() ? `<button type="button" class="history-action-btn delete an-del-btn" data-id="${r.id}" title="Delete report" aria-label="Delete report">✕</button>` : ""}
          </div>
        </div>`
      )
      .join("");

    historyListEl.querySelectorAll(".an-del-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!window.confirm("Delete this analysis report?")) return;
        const res = await fetch(`/api/analyses/${btn.dataset.id}`, { method: "DELETE" });
        if (res.ok) loadHistoryComparison();
      });
    });
  }

  async function loadHistoryComparison() {
    try {
      const res = await fetch("/api/analyses/compare");
      const data = await res.json();
      if (data.authenticated) {
        historyNoteEl.textContent = "Synced privately across your saved account analyses.";
        renderTrendChart(data.daily);
        renderHistoryList(data.recent);
        return;
      }
    } catch (_e) {}

    // Guest fallback: show recent local browser analyses
    historyNoteEl.textContent = "Showing recent local browser analyses (sign in to sync across devices).";
    try {
      const local = JSON.parse(localStorage.getItem(ANALYZER_LOCAL_KEY) || "[]");
      const byDay = {};
      local.forEach((item) => {
        if (!byDay[item.day]) byDay[item.day] = [];
        byDay[item.day].push(item);
      });
      const daily = Object.keys(byDay)
        .sort()
        .slice(-14)
        .map((day) => {
          const list = byDay[day];
          const emotions = {};
          ["sadness", "fear", "anger", "joy", "neutral"].forEach((e) => {
            emotions[e] = Math.round(list.reduce((s, r) => s + Number((r.emotions || {})[e] || 0), 0) / list.length);
          });
          return { date: day, count: list.length, emotions };
        });
      renderTrendChart(daily);
      renderHistoryList(local.slice(0, 10));
    } catch (_e) {
      renderTrendChart([]);
      renderHistoryList([]);
    }
  }

  async function runAnalysis() {
    const text = input.value.trim();
    if (!text) return;
    runBtn.disabled = true;
    runBtn.textContent = "Analyzing…";
    try {
      const noSaveEl = document.getElementById("analyzerNoSaveText");
      const saveText = !(noSaveEl && noSaveEl.checked);
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          model: modelSelect ? modelSelect.value : "rf",
          save_text: saveText,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.error || "Analysis failed.");
        return;
      }
      renderReport(data);
      if (!isAuthenticated()) saveGuestAnalysis(data);
      await loadHistoryComparison();
    } catch (_e) {
      alert("Could not reach the backend server.");
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "Analyze Emotions";
    }
  }

  runBtn.addEventListener("click", runAnalysis);
  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      input.value = btn.dataset.sample || "";
      runAnalysis();
    });
  });

  if (discussBtn) {
    discussBtn.addEventListener("click", () => {
      if (!latestReport) return;
      const topPairs = latestReport.emotion_breakdown
        .map((b) => `${b.label} ${b.percent}%`)
        .join(", ");
      const summary = `${topPairs}. Intensity: ${latestReport.intensity.level}. Distress reading: ${latestReport.distress.stage}. ${latestReport.mood_summary}`;
      try {
        sessionStorage.setItem(
          "serene_analysis_context",
          JSON.stringify({
            label: `${latestReport.dominant_emotion.toUpperCase()} (${latestReport.emotions[latestReport.dominant_emotion]}%)`,
            summary,
          })
        );
      } catch (_e) {}
      window.location.href = "/?from_analysis=1";
    });
  }

  if (refreshBtn) refreshBtn.addEventListener("click", loadHistoryComparison);
  loadHistoryComparison();
}

/* ===== DASS-21 Clinical Check-in Page ===== */
function initDassPage() {
  const container = document.getElementById("dassQuestionsContainer");
  const progress = document.getElementById("dassProgress");
  const resultsPanel = document.getElementById("dassResultsPanel");
  const resetBtn = document.getElementById("resetDassBtn");
  const submitBtn = document.getElementById("submitDassBtn");

  if (!container || !progress || !resultsPanel) return;

  function updateDassProgress() {
    progress.textContent = `${Object.keys(state.dassAnswers).length} / 21 answered`;
  }

  async function loadDassQuestions() {
    const res = await fetch("/api/questions");
    const data = await res.json();
    state.dassQuestions = data.questions;
    container.innerHTML = "";

    data.questions.forEach((q, idx) => {
      const card = document.createElement("div");
      card.className = "q-item";
      card.innerHTML = `
        <div class="q-top">
          <div><strong>${idx + 1}.</strong> ${escapeHtml(q.text)}</div>
          <span class="q-scale">${q.scale}</span>
        </div>
        <div class="q-options" data-key="${q.key}">
          ${[0, 1, 2, 3]
            .map(
              (v) =>
                `<button type="button" class="q-opt" data-val="${v}" title="${data.options[v].label}">${v}</button>`
            )
            .join("")}
        </div>
      `;
      container.appendChild(card);
    });

    container.querySelectorAll(".q-opt").forEach((btn) => {
      btn.addEventListener("click", () => {
        const group = btn.closest(".q-options");
        const key = group.dataset.key;
        state.dassAnswers[key] = Number(btn.dataset.val);
        group.querySelectorAll(".q-opt").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        updateDassProgress();
      });
    });
  }

  function applyPreset(kind) {
    if (state.dassQuestions.length === 0) {
      loadDassQuestions().then(() => applyPreset(kind));
      return;
    }
    const vals =
      kind === "healthy"
        ? [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
        : kind === "moderate"
        ? [2, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1]
        : [3, 3, 3, 3, 3, 3, 2, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 3, 2, 3, 3];

    state.dassQuestions.forEach((q, i) => {
      state.dassAnswers[q.key] = vals[i];
      const group = document.querySelector(`.q-options[data-key="${q.key}"]`);
      if (group) {
        group.querySelectorAll(".q-opt").forEach((b) => {
          b.classList.toggle("selected", Number(b.dataset.val) === vals[i]);
        });
      }
    });
    updateDassProgress();
  }

  function renderDassResults(data) {
    resultsPanel.classList.remove("hidden");

    const helplineHtml = data.show_helpline
      ? `<div class="helpline-banner">
          <strong>Support Notice:</strong> Your responses indicate elevated distress. Consider reaching out to a licensed counselor or psychiatrist. Free 24×7 helplines: <strong>Tele-MANAS 14416</strong> (India) &bull; <strong>988</strong> (US/Canada) &bull; <strong>111 / 116 123</strong> (UK).
        </div>`
      : "";

    const cardsHtml = ["depression", "anxiety", "stress"]
      .map((scale) => {
        const r = data.results[scale];
        const probsHtml = Object.entries(r.stage_probabilities)
          .map(
            ([stg, p]) => `
            <div class="bar-row">
              <span>${stg}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${Math.round(p * 100)}%"></div></div>
              <span style="text-align:right">${Math.round(p * 100)}%</span>
            </div>`
          )
          .join("");

        return `
          <div class="result-card">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <h3 style="text-transform:capitalize">${scale}</h3>
              <span class="stage-pill ${stageClass(r.rf_stage)}">${r.rf_stage}</span>
            </div>
            <div class="score-big">${r.rf_reg_score} <span>/ 42 (RF Regression)</span></div>
            <div class="muted-xs">
              Ridge Reg: <strong>${r.ridge_reg_score}</strong> &bull;
              Official DASS-21×2: <strong>${r.official_dass21_x2} (${r.official_stage})</strong> &bull;
              Logistic Clf: <strong>${r.lr_stage}</strong>
            </div>
            <div style="display:flex;flex-direction:column;gap:5px;margin-top:4px">${probsHtml}</div>
          </div>`;
      })
      .join("");

    const tipsHtml = data.tips.map((t) => `<li>${escapeHtml(t)}</li>`).join("");

    resultsPanel.innerHTML = `
      ${helplineHtml}
      <div class="results-grid">${cardsHtml}</div>
      <div class="card">
        <h3 style="margin-bottom:8px">Recommended Next Steps &amp; Coping Strategies</h3>
        <ul class="tips-list">${tipsHtml}</ul>
        <p class="muted-xs" style="margin-top:10px">${escapeHtml(data.note)}</p>
      </div>
    `;
    resultsPanel.scrollIntoView({ behavior: "smooth" });
  }

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      state.dassAnswers = {};
      document.querySelectorAll(".q-opt").forEach((b) => b.classList.remove("selected"));
      resultsPanel.classList.add("hidden");
      updateDassProgress();
    });
  }

  if (submitBtn) {
    submitBtn.addEventListener("click", async () => {
      if (Object.keys(state.dassAnswers).length < 21) {
        alert("Please answer all 21 questions (or click a Demo preset button at top right to quick-fill).");
        return;
      }

      const res = await fetch("/api/assess", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answers: state.dassAnswers }),
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.error || "Prediction failed.");
        return;
      }
      renderDassResults(data);
    });
  }

  loadDassQuestions();
}

/* ===== Model & Dataset Dashboard Page ===== */
async function initDashboardPage() {
  const container = document.getElementById("dashboardContent");
  if (!container) return;

  try {
    const res = await fetch("/api/metrics");
    const m = await res.json();

    const dass = m.datasets.dass42;
    const textDs = m.datasets.depseverity;
    const dep = m.dass_models.depression;
    const tm = m.text_models;

    const kpiHtml = `
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="card-label">DASS-42 Valid People</div>
          <div class="kpi-val">${dass.cleaned_rows.toLocaleString()}</div>
          <div class="muted-xs">Removed ${dass.removed_invalid.toLocaleString()} invalid rows</div>
        </div>
        <div class="kpi-card">
          <div class="card-label">Best Depression R²</div>
          <div class="kpi-val">${dep.regression["Ridge Regression"].r2}</div>
          <div class="muted-xs">RF Reg R²: ${dep.regression["Random Forest Regressor"].r2}</div>
        </div>
        <div class="kpi-card">
          <div class="card-label">DepSeverity Posts</div>
          <div class="kpi-val">${textDs.rows.toLocaleString()}</div>
          <div class="muted-xs">4 stages: min / mild / mod / sev</div>
        </div>
        <div class="kpi-card">
          <div class="card-label">Best Chat RF Accuracy</div>
          <div class="kpi-val">${(tm.classification["Random Forest Classifier"].accuracy * 100).toFixed(1)}%</div>
          <div class="muted-xs">Weighted F1: ${tm.classification["Random Forest Classifier"].f1_weighted}</div>
        </div>
      </div>`;

    function buildRegTable(scale) {
      const reg = m.dass_models[scale].regression;
      return `
        <table>
          <thead><tr><th>Model</th><th>MAE ↓</th><th>RMSE ↓</th><th>R² ↑</th></tr></thead>
          <tbody>
            ${Object.entries(reg)
              .map(
                ([name, s]) =>
                  `<tr class="${name.includes("Random Forest") ? "highlight" : ""}">
                    <td>${name}</td><td>${s.mae}</td><td>${s.rmse}</td><td>${s.r2}</td>
                  </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    }

    function buildClsTable(metricsObj) {
      return `
        <table>
          <thead><tr><th>Model</th><th>Accuracy ↑</th><th>Weighted F1 ↑</th><th>Macro F1 ↑</th></tr></thead>
          <tbody>
            ${Object.entries(metricsObj)
              .map(
                ([name, s]) =>
                  `<tr class="${name.includes("Random Forest") ? "highlight" : ""}">
                    <td>${name}</td><td>${(s.accuracy * 100).toFixed(1)}%</td><td>${s.f1_weighted}</td><td>${s.f1_macro}</td>
                  </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    }

    function buildConfusionMatrix(matrix, labels) {
      const maxVal = Math.max(...matrix.flat(), 1);
      const header = `<tr><th></th>${labels.map((l) => `<th>${l.replace("Extremely ", "Ext. ")}</th>`).join("")}</tr>`;
      const rows = matrix
        .map((row, r) => {
          const cells = row
            .map((val) => {
              const alpha = Math.max(0.12, Math.min(0.88, val / maxVal));
              return `<td class="cm-cell" style="background:rgba(73,107,87,${alpha.toFixed(2)});color:${alpha > 0.45 ? "#F5F8F5" : "var(--text)"}">${val}</td>`;
            })
            .join("");
          return `<tr><th>${labels[r].replace("Extremely ", "Ext. ")}</th>${cells}</tr>`;
        })
        .join("");
      return `<table class="cm-table"><thead>${header}</thead><tbody>${rows}</tbody></table>`;
    }

    function buildBars(distObj) {
      const maxVal = Math.max(...Object.values(distObj), 1);
      return Object.entries(distObj)
        .map(
          ([label, count]) => `
          <div class="bar-row" style="grid-template-columns:125px 1fr 64px">
            <span style="text-transform:capitalize">${label}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.round((count / maxVal) * 100)}%"></div></div>
            <span style="text-align:right">${count.toLocaleString()}</span>
          </div>`
        )
        .join("");
    }

    const topFeatHtml = dep.top_features
      .slice(0, 7)
      .map(
        (f) => `
        <div class="bar-row" style="grid-template-columns:60px 1fr 56px">
          <strong>${f.item}</strong>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.round((f.importance / dep.top_features[0].importance) * 100)}%"></div></div>
          <span style="text-align:right">${(f.importance * 100).toFixed(1)}%</span>
        </div>
        <div class="muted-xs" style="margin:-2px 0 8px 68px">${escapeHtml(f.text)}</div>`
      )
      .join("");

    container.innerHTML = `
      ${kpiHtml}
      <div class="card">
        <h3>Methodology: Zero Data Leakage Design</h3>
        <p class="muted-sm" style="margin-top:6px">${escapeHtml(m.methodology_note)}</p>
        <p class="muted-xs" style="margin-top:6px">
          Bonus TIPI Personality + Demographics → Depression benchmark: MAE = <strong>${m.dass_models.tipi_demographics_benchmark.mae}</strong>,
          R² = <strong>${m.dass_models.tipi_demographics_benchmark.r2}</strong>.
        </p>
      </div>
      <div class="two-col">
        <div class="card"><h3 style="margin-bottom:10px">Depression — Regression (Unseen 22–42)</h3>${buildRegTable("depression")}</div>
        <div class="card"><h3 style="margin-bottom:10px">Depression — Classification (5 Stages)</h3>${buildClsTable(dep.classification)}</div>
        <div class="card"><h3 style="margin-bottom:10px">Anxiety — Regression &amp; Classification</h3>${buildRegTable("anxiety")}<div style="margin-top:12px">${buildClsTable(m.dass_models.anxiety.classification)}</div></div>
        <div class="card"><h3 style="margin-bottom:10px">Stress — Regression &amp; Classification</h3>${buildRegTable("stress")}<div style="margin-top:12px">${buildClsTable(m.dass_models.stress.classification)}</div></div>
      </div>
      <div class="two-col">
        <div class="card"><h3 style="margin-bottom:10px">Chat Text Classifier (DepSeverity, 4 Stages)</h3>${buildClsTable(tm.classification)}</div>
        <div class="card"><h3 style="margin-bottom:10px">DepSeverity Text Confusion Matrix (RF)</h3>${buildConfusionMatrix(tm.confusion_matrix_rf, tm.stages)}</div>
      </div>
      <div class="two-col">
        <div class="card"><h3 style="margin-bottom:10px">DASS-42 Confusion Matrix — Depression (RF)</h3>${buildConfusionMatrix(dep.confusion_matrix_rf, dep.stage_order)}</div>
        <div class="card"><h3 style="margin-bottom:10px">Top Random Forest Feature Importances</h3>${topFeatHtml}</div>
      </div>
      <div class="two-col">
        <div class="card"><h3 style="margin-bottom:10px">DASS-42 Depression Stage Distribution</h3><div style="display:flex;flex-direction:column;gap:8px">${buildBars(dass.stage_distributions.depression)}</div></div>
        <div class="card"><h3 style="margin-bottom:10px">DepSeverity Text Label Distribution</h3><div style="display:flex;flex-direction:column;gap:8px">${buildBars(textDs.label_distribution)}</div></div>
      </div>
    `;
  } catch (_err) {
    container.innerHTML = `<p class="muted-sm">Failed to load model metrics from <code>/api/metrics</code>.</p>`;
  }
}

/* ===== Account Page Mood Log ===== */
function initAccountPage() {
  const form = document.getElementById("moodLogForm");
  const moodSelect = document.getElementById("moodSelect");
  const moodNote = document.getElementById("moodNote");
  const listEl = document.getElementById("moodLogList");
  const countEl = document.getElementById("moodLogCount");

  if (!form || !moodSelect || !listEl) return;

  function adjustCount(delta) {
    if (!countEl) return;
    const next = Math.max(0, Number(countEl.textContent || "0") + delta);
    countEl.textContent = String(next);
  }

  function bindDeleteButtons(root = listEl) {
    root.querySelectorAll(".mood-delete-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.id;
        const res = await fetch(`/api/mood-logs/${id}`, { method: "DELETE" });
        if (!res.ok) return;
        const row = listEl.querySelector(`.mood-item[data-id="${id}"]`);
        if (row) row.remove();
        adjustCount(-1);
        if (!listEl.querySelector(".mood-item")) {
          listEl.innerHTML = '<p class="muted-sm" id="moodEmpty">No mood logs recorded yet.</p>';
        }
      });
    });
  }

  bindDeleteButtons();

  const delChatsBtn = document.getElementById("deleteAllChatsBtn");
  const delAnalysesBtn = document.getElementById("deleteAllAnalysesBtn");
  const privacyToast = document.getElementById("privacyActionToast");
  if (delChatsBtn) {
    delChatsBtn.addEventListener("click", async () => {
      if (!window.confirm("Delete ALL saved conversations permanently?")) return;
      const res = await fetch("/api/conversations", { method: "DELETE" });
      if (res.ok) {
        const d = await res.json();
        if (privacyToast) privacyToast.textContent = `Deleted ${d.count} conversation(s).`;
        loadConversationsList();
      }
    });
  }
  if (delAnalysesBtn) {
    delAnalysesBtn.addEventListener("click", async () => {
      if (!window.confirm("Delete ALL saved analysis reports permanently?")) return;
      const res = await fetch("/api/analyses", { method: "DELETE" });
      if (res.ok) {
        const d = await res.json();
        if (privacyToast) privacyToast.textContent = `Deleted ${d.count} analysis record(s).`;
      }
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await fetch("/api/mood-logs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mood: moodSelect.value,
        note: moodNote ? moodNote.value.trim() : "",
      }),
    });
    if (!res.ok) return;
    const data = await res.json();
    const log = data.mood_log;
    const empty = document.getElementById("moodEmpty");
    if (empty) empty.remove();
    const item = document.createElement("div");
    item.className = "mood-item";
    item.dataset.id = String(log.id);
    item.innerHTML = `
      <div>
        <strong>${escapeHtml(log.mood)}</strong>
        <span class="muted-xs">· ${escapeHtml(log.log_date)}</span>
        ${log.note ? `<div class="muted-sm">${escapeHtml(log.note)}</div>` : ""}
      </div>
      <button type="button" class="history-action-btn delete mood-delete-btn" data-id="${log.id}" title="Delete mood log" aria-label="Delete mood log">✕</button>
    `;
    listEl.prepend(item);
    bindDeleteButtons(item);
    if (moodNote) moodNote.value = "";
    adjustCount(1);
  });
}

/* ===== Personal Dashboard Page ===== */
function initPersonalDashboardPage() {
  const streakChip = document.getElementById("pdStreakChip");
  const streakVal = document.getElementById("pdStreakVal");
  const checkinsVal = document.getElementById("pdCheckinsVal");
  const checkinsDelta = document.getElementById("pdCheckinsDelta");
  const selfCareVal = document.getElementById("pdSelfCareVal");
  const selfCareDelta = document.getElementById("pdSelfCareDelta");
  const journalVal = document.getElementById("pdJournalVal");
  const journalDelta = document.getElementById("pdJournalDelta");
  const trendList = document.getElementById("pdTrendStatements");
  const trendNote = document.getElementById("pdTrendNote");
  const todayBanner = document.getElementById("pdTodayMoodBanner");
  const weeklyChart = document.getElementById("pdWeeklyChart");
  const frequentEl = document.getElementById("pdFrequentEmotions");
  const moodHistoryEl = document.getElementById("pdMoodHistory");
  const journalList = document.getElementById("pdJournalList");
  const scTodayList = document.getElementById("pdSelfCareTodayList");
  const recentChatsEl = document.getElementById("pdRecentChats");
  const recentAnalysesEl = document.getElementById("pdRecentAnalyses");
  const suggestionsEl = document.getElementById("pdSuggestions");

  if (!trendList || !weeklyChart) return;

  let selectedMood = "Calm";

  function setSelectedMood(mood) {
    selectedMood = mood;
    document.querySelectorAll(".mood-pick-btn").forEach((btn) => {
      btn.classList.toggle("selected", btn.dataset.mood === mood);
    });
  }
  setSelectedMood(selectedMood);

  document.querySelectorAll(".mood-pick-btn").forEach((btn) => {
    btn.addEventListener("click", () => setSelectedMood(btn.dataset.mood));
  });

  function renderWeeklyBars(series) {
    if (!series || !series.length) {
      weeklyChart.innerHTML = '<p class="muted-xs">No weekly expression entries yet.</p>';
      return;
    }
    const maxCount = Math.max(
      1,
      ...series.map((d) => Object.values(d.counts || {}).reduce((a, b) => a + b, 0))
    );
    const width = 460;
    const height = 165;
    const padL = 28;
    const padB = 26;
    const padT = 12;
    const slotW = (width - padL - 12) / series.length;
    const barW = Math.min(34, slotW * 0.62);
    const plotH = height - padB - padT;
    const emotions = ["sadness", "fear", "anger", "joy", "neutral"];

    const barsSvg = series
      .map((d, idx) => {
        const x = padL + idx * slotW + (slotW - barW) / 2;
        let yCursor = padT + plotH;
        const segments = emotions
          .map((emo) => {
            const c = Number((d.counts || {})[emo] || 0);
            if (!c) return "";
            const segH = (c / maxCount) * plotH;
            yCursor -= segH;
            return `<rect x="${x.toFixed(1)}" y="${yCursor.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(segH, 2).toFixed(1)}" rx="3" fill="${EMOTION_HEX[emo]}"><title>${d.date} · ${emo}: ${c}</title></rect>`;
          })
          .join("");
        const label = `<text x="${(x + barW / 2).toFixed(1)}" y="${height - 7}" text-anchor="middle" fill="var(--muted)" font-size="10">${escapeHtml(d.date.slice(5))}</text>`;
        return `${segments}${label}`;
      })
      .join("");

    const gridSvg = [0, maxCount]
      .map((tick) => {
        const y = padT + plotH - (tick / maxCount) * plotH;
        return `<line x1="${padL}" y1="${y}" x2="${width - 10}" y2="${y}" stroke="var(--border)" stroke-dasharray="3 3"/><text x="${padL - 5}" y="${y + 3}" text-anchor="end" fill="var(--muted)" font-size="10">${tick}</text>`;
      })
      .join("");

    weeklyChart.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Weekly emotional expression counts">
        ${gridSvg}${barsSvg}
      </svg>
      <div class="trend-legend">
        ${emotions
          .map((e) => `<span><span class="trend-legend-dot" style="background:${EMOTION_HEX[e]}"></span>${e[0].toUpperCase() + e.slice(1)}</span>`)
          .join("")}
      </div>`;
  }

  function renderDashboardData(data) {
    const p = data.progress || {};
    if (streakChip) streakChip.textContent = `${p.streak_days || 0}-day streak`;
    if (streakVal) streakVal.textContent = `${p.streak_days || 0}d`;
    if (checkinsVal) checkinsVal.textContent = String(p.checkins_this_week || 0);
    if (checkinsDelta) checkinsDelta.textContent = `Last week: ${p.checkins_last_week || 0}`;
    if (selfCareVal) selfCareVal.textContent = String(p.self_care_this_week || 0);
    if (selfCareDelta) selfCareDelta.textContent = `Last week: ${p.self_care_last_week || 0}`;
    if (journalVal) journalVal.textContent = String(p.journal_this_week || 0);
    if (journalDelta) journalDelta.textContent = `Last week: ${p.journal_last_week || 0}`;

    trendList.innerHTML = (data.trend_statements || [])
      .map((s) => `<li>${escapeHtml(s)}</li>`)
      .join("");
    if (trendNote) trendNote.textContent = data.trend_note || "";

    if (todayBanner) {
      todayBanner.textContent = data.today_mood
        ? `Today logged: ${data.today_mood.mood}${data.today_mood.note ? ` — "${data.today_mood.note}"` : ""}`
        : "No check-in logged yet today.";
    }

    renderWeeklyBars(data.weekly_series || []);

    const freq = data.frequent_emotions || [];
    if (!freq.length) {
      frequentEl.innerHTML = '<p class="muted-xs">No analyzed text entries yet. Try the Emotion Analyzer to populate frequencies.</p>';
    } else {
      const maxF = Math.max(...freq.map((f) => f.count), 1);
      frequentEl.innerHTML = freq
        .map(
          (f) => `
          <div class="ea-bar-row" style="grid-template-columns:86px 1fr 78px">
            <span class="ea-bar-label">${escapeHtml(f.label)}</span>
            <div class="ea-bar-track"><div class="ea-bar-fill" style="width:${Math.round((f.count / maxF) * 100)}%;background:${f.color}"></div></div>
            <span class="muted-xs" style="text-align:right">${f.count} ${f.count === 1 ? "entry" : "entries"}</span>
          </div>`
        )
        .join("");
    }

    const timeline = data.mood_timeline || [];
    moodHistoryEl.innerHTML = timeline.length
      ? timeline
          .map(
            (m) => `
            <div class="mood-dot-card" title="${escapeHtml(m.note || m.mood)}">
              <span class="mood-cat-dot mood-cat-${escapeHtml(m.category)}"></span>
              <span><strong>${escapeHtml(m.mood)}</strong> <span class="muted-xs">${escapeHtml(m.date.slice(5))}</span></span>
            </div>`
          )
          .join("")
      : '<p class="muted-xs">Log a few daily moods above to see your mood mix.</p>';

    // Journal list
    const entries = data.journal_entries || [];
    journalList.innerHTML = entries.length
      ? entries
          .slice(0, 6)
          .map(
            (e) => `
            <div class="pd-item">
              <div style="min-width:0">
                <strong>${escapeHtml(e.title)}</strong> <span class="muted-xs">· ${escapeHtml(e.entry_date)}</span>
                <div class="muted-xs">${escapeHtml(e.content.slice(0, 120))}${e.content.length > 120 ? "…" : ""}</div>
              </div>
              <button type="button" class="history-action-btn delete pd-del-journal" data-id="${e.id}" aria-label="Delete journal entry">✕</button>
            </div>`
          )
          .join("")
      : '<p class="muted-xs">No journal entries yet.</p>';

    journalList.querySelectorAll(".pd-del-journal").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/journal/${btn.dataset.id}`, { method: "DELETE" });
        loadPersonalDashboard();
      });
    });

    // Self-care chips state & today list
    const scToday = data.self_care_today || [];
    const doneNames = new Set(scToday.map((s) => s.activity.toLowerCase()));
    document.querySelectorAll(".self-care-chip").forEach((chip) => {
      chip.classList.toggle("done", doneNames.has(chip.dataset.activity.toLowerCase()));
    });

    scTodayList.innerHTML = scToday.length
      ? scToday
          .map(
            (s) => `
            <div class="pd-item">
              <span>${escapeHtml(s.activity)} <span class="muted-xs">· today</span></span>
              <button type="button" class="history-action-btn delete pd-del-sc" data-id="${s.id}" aria-label="Remove self-care log">✕</button>
            </div>`
          )
          .join("")
      : '<p class="muted-xs">Nothing checked off yet today.</p>';

    scTodayList.querySelectorAll(".pd-del-sc").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/self-care/${btn.dataset.id}`, { method: "DELETE" });
        loadPersonalDashboard();
      });
    });

    // Recent conversations
    const convs = data.recent_conversations || [];
    recentChatsEl.innerHTML = convs.length
      ? convs
          .map(
            (c) => `
            <a class="pd-item pd-item-link" href="/chat?conv=${c.id}">
              <div style="min-width:0">
                <strong>${escapeHtml(c.title)}</strong>
                <div class="muted-xs">${c.message_count || 0} messages</div>
              </div>
            </a>`
          )
          .join("")
      : '<p class="muted-xs">No conversations yet. Start one in Chat Assistant.</p>';

    // Previous analysis reports
    const reps = data.recent_analyses || [];
    recentAnalysesEl.innerHTML = reps.length
      ? reps
          .slice(0, 5)
          .map(
            (r) => `
            <div class="pd-item">
              <div style="min-width:0">
                <strong style="text-transform:uppercase;font-size:10.5px;color:var(--accent)">${escapeHtml(r.source_type)}</strong>
                <span class="muted-xs">· ${escapeHtml(r.date)}</span>
                <div class="muted-xs">${escapeHtml(r.report || r.preview)}</div>
              </div>
            </div>`
          )
          .join("")
      : '<p class="muted-xs">No previous analysis reports saved yet.</p>';

    // Personalized suggestions
    suggestionsEl.innerHTML = (data.suggestions || [])
      .map(
        (sg) => `
        <div class="suggestion-item">
          <strong>${escapeHtml(sg.title)}</strong>
          <span>${escapeHtml(sg.detail)}</span>
        </div>`
      )
      .join("");
  }

  async function loadPersonalDashboard() {
    try {
      const res = await fetch("/api/personal-dashboard");
      if (!res.ok) return;
      renderDashboardData(await res.json());
    } catch (_e) {}
  }

  const moodForm = document.getElementById("pdQuickMoodForm");
  if (moodForm) {
    moodForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!isAuthenticated()) return;
      const noteEl = document.getElementById("pdMoodNote");
      const res = await fetch("/api/mood-logs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mood: selectedMood, note: noteEl ? noteEl.value.trim() : "" }),
      });
      if (res.ok) {
        if (noteEl) noteEl.value = "";
        loadPersonalDashboard();
      }
    });
  }

  const journalForm = document.getElementById("pdJournalForm");
  if (journalForm) {
    journalForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!isAuthenticated()) return;
      const titleEl = document.getElementById("pdJournalTitle");
      const contentEl = document.getElementById("pdJournalContent");
      const content = contentEl ? contentEl.value.trim() : "";
      if (!content) return;
      const res = await fetch("/api/journal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: titleEl ? titleEl.value.trim() : "", content }),
      });
      if (res.ok) {
        if (titleEl) titleEl.value = "";
        if (contentEl) contentEl.value = "";
        loadPersonalDashboard();
      }
    });
  }

  const analyzeJournalBtn = document.getElementById("pdAnalyzeJournalBtn");
  if (analyzeJournalBtn) {
    analyzeJournalBtn.addEventListener("click", () => {
      window.location.href = "/analyzer";
    });
  }

  document.querySelectorAll(".self-care-chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      if (!isAuthenticated()) return;
      await fetch("/api/self-care", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ activity: chip.dataset.activity }),
      });
      loadPersonalDashboard();
    });
  });

  const customCareForm = document.getElementById("pdCustomCareForm");
  if (customCareForm) {
    customCareForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!isAuthenticated()) return;
      const inputEl = document.getElementById("pdCustomCareInput");
      const activity = inputEl ? inputEl.value.trim() : "";
      if (!activity) return;
      const res = await fetch("/api/self-care", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ activity }),
      });
      if (res.ok) {
        if (inputEl) inputEl.value = "";
        loadPersonalDashboard();
      }
    });
  }

  loadPersonalDashboard();
}

/* ===== Personalized AI Memory Page ===== */
function initMemoryPage() {
  const pendingList = document.getElementById("pendingMemoriesList");
  const approvedList = document.getElementById("approvedMemoriesList");
  const pendingPill = document.getElementById("pendingCountPill");
  const approvedPill = document.getElementById("approvedCountPill");
  const convSelect = document.getElementById("summarizeConvSelect");
  const sumForm = document.getElementById("summarizeConvForm");
  const toastEl = document.getElementById("memoryToast");
  const manualForm = document.getElementById("addManualMemoryForm");
  const prefForm = document.getElementById("prefMemoryForm");
  const prefText = document.getElementById("prefMemoryText");
  const personalityLabel = document.getElementById("memPersonalityLabel");

  if (!pendingList || !approvedList) return;

  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    setTimeout(() => {
      if (toastEl.textContent === msg) toastEl.textContent = "";
    }, 3200);
  }

  function renderMemoryCard(mem, isPending) {
    const card = document.createElement("div");
    card.className = `memory-card ${isPending ? "pending" : "approved"}`;

    const tagsHtml = (mem.topic_tags || [])
      .map((t) => `<span class="signal-chip">${escapeHtml(t)}</span>`)
      .join("");

    card.innerHTML = `
      <div class="memory-meta-row">
        <div class="signal-chips">
          <span class="stage-pill ${isPending ? "stage-moderate" : "stage-minimum"}">${isPending ? "Pending review" : "Approved"}</span>
          <span class="muted-xs">${mem.source === "user" ? "Added by you" : "AI summary"} · ${escapeHtml((mem.updated_at || "").slice(0, 16))}</span>
          ${tagsHtml}
        </div>
      </div>
      <div class="memory-summary-text">${escapeHtml(mem.summary)}</div>
      <div class="memory-actions">
        ${isPending ? '<button type="button" class="btn-primary btn-sm mem-approve-btn">Approve</button>' : '<button type="button" class="btn-ghost mem-revoke-btn">Move to review</button>'}
        <button type="button" class="btn-ghost mem-edit-btn">Edit</button>
        <button type="button" class="btn-ghost mem-delete-btn danger-text">Delete</button>
      </div>
    `;

    const approveBtn = card.querySelector(".mem-approve-btn");
    if (approveBtn) {
      approveBtn.addEventListener("click", async () => {
        await fetch(`/api/memories/${mem.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: "approved" }),
        });
        loadMemories();
      });
    }

    const revokeBtn = card.querySelector(".mem-revoke-btn");
    if (revokeBtn) {
      revokeBtn.addEventListener("click", async () => {
        await fetch(`/api/memories/${mem.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: "pending_review" }),
        });
        loadMemories();
      });
    }

    card.querySelector(".mem-edit-btn").addEventListener("click", () => {
      const textEl = card.querySelector(".memory-summary-text");
      const actionsEl = card.querySelector(".memory-actions");
      textEl.innerHTML = `<textarea class="text-input" rows="3">${escapeHtml(mem.summary)}</textarea>`;
      actionsEl.innerHTML = `
        <button type="button" class="btn-primary btn-sm mem-save-edit">${isPending ? "Save & Approve" : "Save changes"}</button>
        <button type="button" class="btn-ghost mem-cancel-edit">Cancel</button>
      `;
      actionsEl.querySelector(".mem-save-edit").addEventListener("click", async () => {
        const nextVal = textEl.querySelector("textarea").value.trim();
        if (!nextVal) return;
        await fetch(`/api/memories/${mem.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ summary: nextVal, status: "approved" }),
        });
        loadMemories();
      });
      actionsEl.querySelector(".mem-cancel-edit").addEventListener("click", loadMemories);
    });

    card.querySelector(".mem-delete-btn").addEventListener("click", async () => {
      if (!window.confirm("Delete this memory permanently?")) return;
      await fetch(`/api/memories/${mem.id}`, { method: "DELETE" });
      loadMemories();
    });

    return card;
  }

  async function loadMemories() {
    const res = await fetch("/api/memories");
    if (!res.ok) return;
    const data = await res.json();

    const pending = data.pending_memories || [];
    const approved = data.approved_memories || [];

    if (pendingPill) pendingPill.textContent = `${pending.length} pending`;
    if (approvedPill) approvedPill.textContent = `${approved.length} approved`;

    pendingList.innerHTML = "";
    if (!pending.length) {
      pendingList.innerHTML = '<p class="muted-xs">No AI summaries waiting for review right now.</p>';
    } else {
      pending.forEach((m) => pendingList.appendChild(renderMemoryCard(m, true)));
    }

    approvedList.innerHTML = "";
    if (!approved.length) {
      approvedList.innerHTML = '<p class="muted-xs">No approved conversation memories yet.</p>';
    } else {
      approved.forEach((m) => approvedList.appendChild(renderMemoryCard(m, false)));
    }

    if (convSelect) {
      const convs = data.conversations || [];
      convSelect.innerHTML = convs.length
        ? convs
            .map((c) => `<option value="${c.id}">${escapeHtml(c.title)} (${c.message_count || 0} msgs)</option>`)
            .join("")
        : '<option value="">No conversations available yet</option>';
    }

    if (prefText && data.preference_memory) {
      prefText.value = data.preference_memory.memory_summary || "";
    }
    if (personalityLabel) {
      personalityLabel.textContent = String(data.ai_personality || "empathetic").replace("_", " ");
    }
  }

  if (sumForm && convSelect) {
    sumForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const convId = convSelect.value;
      if (!convId) return;
      const res = await fetch(`/api/memories/summarize/${convId}`, { method: "POST" });
      if (res.ok) {
        showToast("Summary created and added to Pending Review below.");
        loadMemories();
      } else {
        const err = await res.json().catch(() => ({}));
        showToast(err.error || "Could not summarize conversation.");
      }
    });
  }

  if (manualForm) {
    manualForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const summaryEl = document.getElementById("manualMemSummary");
      const tagsEl = document.getElementById("manualMemTags");
      const summary = summaryEl ? summaryEl.value.trim() : "";
      if (!summary) return;
      const res = await fetch("/api/memories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          summary,
          topic_tags: tagsEl ? tagsEl.value : "",
        }),
      });
      if (res.ok) {
        if (summaryEl) summaryEl.value = "";
        if (tagsEl) tagsEl.value = "";
        loadMemories();
      }
    });
  }

  if (prefForm && prefText) {
    prefForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const res = await fetch("/api/memory", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ memory_summary: prefText.value }),
      });
      if (res.ok) showToast("Preference memory updated.");
    });
  }

  loadMemories();
}

/* ===== Auth helpers (password visibility & submit loading) ===== */
function initAuthPage() {
  document.querySelectorAll("[data-toggle-pw]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.togglePw);
      if (!target) return;
      const isHidden = target.type === "password";
      target.type = isHidden ? "text" : "password";
      btn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
    });
  });

  document.querySelectorAll("form[data-submit-loading]").forEach((form) => {
    form.addEventListener("submit", () => {
      const btn = form.querySelector('button[type="submit"]');
      if (btn) {
        btn.disabled = true;
        btn.textContent = form.dataset.submitLoading || "Submitting…";
      }
    });
  });

  const googleBtn = document.getElementById("googleAuthBtn");
  if (googleBtn) {
    googleBtn.addEventListener("click", (e) => {
      if (googleBtn.classList.contains("is-loading")) {
        e.preventDefault();
        return;
      }
      const rememberEl = document.querySelector('input[name="remember_me"]');
      if (rememberEl) {
        const dest = new URL(googleBtn.href, window.location.origin);
        if (rememberEl.checked) {
          dest.searchParams.set("remember_me", "1");
        } else {
          dest.searchParams.delete("remember_me");
        }
        googleBtn.href = dest.pathname + dest.search;
      }
      googleBtn.classList.add("is-loading");
      googleBtn.setAttribute("aria-busy", "true");
      const label = googleBtn.querySelector(".google-btn-label");
      if (label) label.textContent = "Connecting to Google…";
    });
  }
}

/* ===== Dedicated Mood Tracker Page ===== */
function initMoodPage() {
  const calEl = document.getElementById("mtCalendar");
  const trendEl = document.getElementById("mtTrendChart");
  const histEl = document.getElementById("mtHistoryList");
  const monthLabel = document.getElementById("moodMonthLabel");
  const statusEl = document.getElementById("mtStatus");
  const form = document.getElementById("mtMoodForm");
  if (!calEl || !trendEl || !histEl) return;

  let selectedMood = "Calm";
  let trendWindow = 7;
  let logs = [];
  let viewDate = new Date();
  viewDate.setDate(1);

  const CAT_COLORS = { positive: "#789A83", steady: "#B5CCBA", strained: "#496B57", low: "#253D32" };
  function moodCat(mood) {
    const low = String(mood || "").toLowerCase();
    if (["happy", "calm", "grateful", "hopeful", "relaxed", "good"].includes(low)) return "positive";
    if (["stressed", "anxious", "overwhelmed", "frustrated", "worried"].includes(low)) return "strained";
    if (["low", "sad", "tired", "exhausted", "lonely"].includes(low)) return "low";
    return "steady";
  }

  document.querySelectorAll("#mtMoodPicker .mood-pick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedMood = btn.dataset.mood;
      document.querySelectorAll("#mtMoodPicker .mood-pick-btn").forEach((b) =>
        b.classList.toggle("selected", b === btn)
      );
    });
  });

  function renderCalendar() {
    const year = viewDate.getFullYear();
    const month = viewDate.getMonth();
    const todayIso = new Date().toISOString().slice(0, 10);
    if (monthLabel) {
      monthLabel.textContent = viewDate.toLocaleDateString(undefined, { month: "long", year: "numeric" });
    }
    const byDate = {};
    logs.forEach((l) => {
      const d = String(l.log_date || "").slice(0, 10);
      if (d && !byDate[d]) byDate[d] = l;
    });

    const firstDow = new Date(year, month, 1).getDay();
    const daysInMonth = new Date(year, month + 1, 0).getDate();
    const dows = ["S", "M", "T", "W", "T", "F", "S"].map((d) => `<div class="cal-dow">${d}</div>`).join("");
    const blanks = Array.from({ length: firstDow }, () => '<div class="cal-day empty"></div>').join("");
    const days = Array.from({ length: daysInMonth }, (_, i) => {
      const day = i + 1;
      const iso = `${year}-${String(month + 1).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
      const entry = byDate[iso];
      const cat = entry ? moodCat(entry.mood) : "";
      const classes = ["cal-day", iso === todayIso ? "today" : "", cat ? `has-${cat}` : ""].filter(Boolean).join(" ");
      return `<div class="${classes}" title="${entry ? `${iso}: ${escapeHtml(entry.mood)}` : iso}">${day}</div>`;
    }).join("");
    calEl.innerHTML = dows + blanks + days;
  }

  function renderTrend() {
    const now = new Date();
    const cats = ["positive", "steady", "strained", "low"];
    const counts = { positive: 0, steady: 0, strained: 0, low: 0 };
    const cutoff = new Date(now);
    cutoff.setDate(now.getDate() - (trendWindow - 1));
    cutoff.setHours(0, 0, 0, 0);

    logs.forEach((l) => {
      const d = new Date(String(l.log_date).slice(0, 10) + "T00:00:00");
      if (!Number.isNaN(d.getTime()) && d >= cutoff) {
        counts[moodCat(l.mood)] += 1;
      }
    });

    const maxC = Math.max(1, ...Object.values(counts));
    trendEl.innerHTML = cats
      .map(
        (cat) => `
        <div class="ea-bar-row" style="grid-template-columns:86px 1fr 48px;margin-bottom:10px">
          <span class="ea-bar-label" style="text-transform:capitalize">${cat}</span>
          <div class="ea-bar-track"><div class="ea-bar-fill" style="width:${Math.round((counts[cat] / maxC) * 100)}%;background:${CAT_COLORS[cat]}"></div></div>
          <span class="ea-bar-pct">${counts[cat]}</span>
        </div>`
      )
      .join("");
  }

  function renderHistory() {
    if (!logs.length) {
      histEl.innerHTML = '<p class="muted-sm">No mood check-ins recorded yet.</p>';
      return;
    }
    histEl.innerHTML = logs
      .map(
        (l) => `
        <div class="mood-item" data-id="${l.id}">
          <div style="display:flex;align-items:center;gap:10px">
            <span class="mood-cat-dot mood-cat-${moodCat(l.mood)}"></span>
            <div>
              <strong>${escapeHtml(l.mood)}</strong> <span class="muted-xs">· ${escapeHtml(l.log_date)}</span>
              ${l.note ? `<div class="muted-sm">${escapeHtml(l.note)}</div>` : ""}
            </div>
          </div>
          <button type="button" class="history-action-btn mt-del-btn" data-id="${l.id}" aria-label="Delete mood log">✕</button>
        </div>`
      )
      .join("");

    histEl.querySelectorAll(".mt-del-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const res = await fetch(`/api/mood-logs/${btn.dataset.id}`, { method: "DELETE" });
        if (res.ok) loadMoods();
      });
    });
  }

  async function loadMoods() {
    if (!isAuthenticated()) {
      renderCalendar();
      renderTrend();
      return;
    }
    const res = await fetch("/api/mood-logs");
    if (!res.ok) return;
    logs = (await res.json()).mood_logs || [];
    renderCalendar();
    renderTrend();
    renderHistory();
  }

  document.getElementById("calPrevBtn")?.addEventListener("click", () => {
    viewDate.setMonth(viewDate.getMonth() - 1);
    renderCalendar();
  });
  document.getElementById("calNextBtn")?.addEventListener("click", () => {
    viewDate.setMonth(viewDate.getMonth() + 1);
    renderCalendar();
  });
  document.querySelectorAll("[data-mood-window]").forEach((btn) => {
    btn.addEventListener("click", () => {
      trendWindow = Number(btn.dataset.moodWindow);
      document.querySelectorAll("[data-mood-window]").forEach((b) => b.classList.toggle("active", b === btn));
      renderTrend();
    });
  });

  form?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!isAuthenticated()) return;
    const noteEl = document.getElementById("mtMoodNote");
    const res = await fetch("/api/mood-logs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mood: selectedMood, note: noteEl ? noteEl.value.trim() : "" }),
    });
    if (res.ok) {
      if (noteEl) noteEl.value = "";
      if (statusEl) statusEl.textContent = `Logged "${selectedMood}" for today.`;
      loadMoods();
    }
  });

  loadMoods();
}

/* ===== Dedicated Journal Page ===== */
function initJournalPage() {
  const form = document.getElementById("journalPageForm");
  const titleEl = document.getElementById("jnTitle");
  const moodEl = document.getElementById("jnMood");
  const contentEl = document.getElementById("jnContent");
  const listEl = document.getElementById("jnEntriesList");
  const searchEl = document.getElementById("jnSearchInput");
  const countChip = document.getElementById("journalCountChip");
  const headingEl = document.getElementById("journalFormHeading");
  const submitBtn = document.getElementById("jnSubmitBtn");
  const cancelBtn = document.getElementById("journalCancelEditBtn");
  const statusEl = document.getElementById("jnStatus");
  if (!form || !listEl) return;

  let entries = [];
  let editingId = null;

  function resetForm() {
    editingId = null;
    if (titleEl) titleEl.value = "";
    if (moodEl) moodEl.value = "";
    if (contentEl) contentEl.value = "";
    if (headingEl) headingEl.textContent = "New Journal Entry";
    if (submitBtn) submitBtn.textContent = "Save Entry";
    if (cancelBtn) cancelBtn.classList.add("hidden");
  }

  function renderEntries() {
    const q = searchEl ? searchEl.value.trim().toLowerCase() : "";
    const filtered = q
      ? entries.filter((e) => `${e.title} ${e.content} ${e.mood || ""}`.toLowerCase().includes(q))
      : entries;

    if (countChip) countChip.textContent = `${entries.length} ${entries.length === 1 ? "entry" : "entries"}`;

    if (!filtered.length) {
      listEl.innerHTML = `<p class="muted-sm">${q ? "No matching journal entries." : "No journal entries yet."}</p>`;
      return;
    }

    listEl.innerHTML = filtered
      .map(
        (e) => `
        <article class="journal-entry-card" data-id="${e.id}">
          <div class="memory-meta-row">
            <div>
              <strong>${escapeHtml(e.title)}</strong>
              <span class="muted-xs"> · ${escapeHtml(e.entry_date)}</span>
              ${e.mood ? `<span class="chip" style="margin-left:6px">${escapeHtml(e.mood)}</span>` : ""}
            </div>
            <div class="preset-group">
              <button type="button" class="btn-ghost jn-edit-btn" data-id="${e.id}">Edit</button>
              <button type="button" class="btn-ghost jn-del-btn" data-id="${e.id}">Delete</button>
            </div>
          </div>
          <p class="journal-entry-body">${escapeHtml(e.content)}</p>
        </article>`
      )
      .join("");

    listEl.querySelectorAll(".jn-edit-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const entry = entries.find((item) => String(item.id) === btn.dataset.id);
        if (!entry) return;
        editingId = entry.id;
        if (titleEl) titleEl.value = entry.title || "";
        if (moodEl) moodEl.value = entry.mood || "";
        if (contentEl) contentEl.value = entry.content || "";
        if (headingEl) headingEl.textContent = "Edit Journal Entry";
        if (submitBtn) submitBtn.textContent = "Update Entry";
        if (cancelBtn) cancelBtn.classList.remove("hidden");
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });

    listEl.querySelectorAll(".jn-del-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!window.confirm("Delete this journal entry?")) return;
        const res = await fetch(`/api/journal/${btn.dataset.id}`, { method: "DELETE" });
        if (res.ok) loadJournal();
      });
    });
  }

  async function loadJournal() {
    if (!isAuthenticated()) return;
    const res = await fetch("/api/journal");
    if (!res.ok) return;
    entries = (await res.json()).entries || [];
    renderEntries();
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!isAuthenticated()) return;
    const payload = {
      title: titleEl ? titleEl.value.trim() : "",
      mood: moodEl ? moodEl.value : "",
      content: contentEl ? contentEl.value.trim() : "",
    };
    if (!payload.content) return;
    const url = editingId ? `/api/journal/${editingId}` : "/api/journal";
    const method = editingId ? "PATCH" : "POST";
    const res = await fetch(url, {
      method,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      if (statusEl) statusEl.textContent = editingId ? "Journal entry updated." : "Journal entry saved.";
      resetForm();
      loadJournal();
    } else {
      const errData = await res.json().catch(() => ({}));
      if (statusEl) statusEl.textContent = errData.error || "Could not save entry. Please try again.";
    }
  });

  cancelBtn?.addEventListener("click", resetForm);
  searchEl?.addEventListener("input", renderEntries);
  document.getElementById("jnAnalyzeDraftBtn")?.addEventListener("click", () => {
    window.location.href = "/analyzer";
  });

  loadJournal();
}

/* ===== Dedicated Reports Page ===== */
function renderInsightCardHtml(item, { isPreview = false } = {}) {
  const emotions = item.emotions || {};
  const concerns = item.concerns || {};
  const patterns = item.patterns || {};
  const suggestions = item.suggestions || {};
  const risk = item.risk_assessment || {};

  const mainEmo = (emotions.main || []).join(", ") || "General reflection";
  const secEmo = (emotions.secondary || []).join(", ");
  const intensity = item.estimated_intensity || "Low";
  const stressors = (concerns.stressors || []).join(", ");
  const coping = (concerns.coping_difficulties || []).join(", ");
  const provided = (suggestions.provided || []).join(", ");
  const shifts = [...(emotions.positive_shifts || []), ...(emotions.negative_shifts || [])];
  const observed = patterns.observed || [];
  const uncertain = patterns.uncertain || [];
  const reportId = item.id || "";
  const convId = item.conversation_id || "";

  const riskHtml = risk && risk.requested
    ? `
      <div class="insight-risk-box">
        <div class="insight-subhead">Optional Text-Based Risk Estimate</div>
        <p style="margin:4px 0"><strong>${escapeHtml(risk.estimate_label || "Pattern estimate")}</strong></p>
        ${(risk.evidence_notes || []).map((n) => `<p class="muted-xs" style="margin:2px 0">• ${escapeHtml(n)}</p>`).join("")}
        <p class="muted-xs" style="margin-top:6px">${escapeHtml(risk.limitations || item.limitations || "")}</p>
        <div class="preset-group" style="margin-top:8px">
          <a class="chip" href="tel:14416">Tele-MANAS: 14416</a>
          <a class="chip" href="tel:112">Emergency: 112</a>
        </div>
      </div>`
    : (reportId
      ? `<div style="margin-top:8px">
          <button type="button" class="btn-ghost btn-sm insight-add-risk-btn" data-report-id="${reportId}">
            Request Optional Text Risk Estimate
          </button>
        </div>`
      : "");

  return `
    <div class="insight-detail-card" ${reportId ? `data-report-id="${reportId}"` : ""}>
      <div class="insight-card-top">
        <div>
          <span class="chip">${isPreview ? "Fresh Analysis" : "Saved Report"}</span>
          <span class="intensity-pill intensity-${escapeHtml(intensity).toLowerCase()}" style="margin-left:6px">
            Intensity: ${escapeHtml(intensity)}
          </span>
          <span class="muted-xs" style="margin-left:8px">${escapeHtml((item.conversation_date || item.updated_at || "").slice(0, 16))}</span>
        </div>
        <div class="preset-group">
          ${convId ? `<a class="btn-ghost btn-sm" href="/chat?conv=${convId}">Open Chat</a>` : ""}
          ${reportId ? `<button type="button" class="btn-ghost btn-sm insight-del-report-btn" data-report-id="${reportId}">Delete Report</button>` : ""}
          ${convId ? `<button type="button" class="btn-ghost btn-sm insight-del-conv-btn" data-conv-id="${convId}">Delete Chat</button>` : ""}
        </div>
      </div>

      <h4 style="margin:10px 0 4px">${escapeHtml(item.conversation_title || "Conversation Reflection")}</h4>
      <p style="margin:0 0 10px">${escapeHtml(item.summary || "")}</p>

      <div class="insight-grid">
        <div class="insight-cell">
          <span class="simple-checkin-label">Emotions Detected</span>
          <div><strong>${escapeHtml(mainEmo)}</strong>${secEmo ? ` <span class="muted-xs">(also: ${escapeHtml(secEmo)})</span>` : ""}</div>
          ${emotions.trajectory ? `<div class="muted-xs" style="margin-top:4px">${escapeHtml(emotions.trajectory)}</div>` : ""}
          ${shifts.length ? `<div class="muted-xs" style="margin-top:4px">${shifts.map((s) => escapeHtml(s)).join(" ")}</div>` : ""}
        </div>
        <div class="insight-cell">
          <span class="simple-checkin-label">Themes &amp; What You Needed</span>
          <div><strong>Need:</strong> ${escapeHtml(concerns.inferred_user_need || "Supportive listening")}</div>
          ${stressors ? `<div class="muted-xs" style="margin-top:4px"><strong>Stressors:</strong> ${escapeHtml(stressors)}</div>` : ""}
          ${coping ? `<div class="muted-xs" style="margin-top:2px"><strong>Coping challenges:</strong> ${escapeHtml(coping)}</div>` : ""}
          ${provided ? `<div class="muted-xs" style="margin-top:2px"><strong>Support explored:</strong> ${escapeHtml(provided)} — ${escapeHtml(suggestions.helpfulness || "")}</div>` : ""}
        </div>
      </div>

      ${observed.length || uncertain.length ? `
        <div class="insight-grid" style="margin-top:10px">
          <div class="insight-cell">
            <span class="simple-checkin-label">Observed in These Messages</span>
            <ul class="insight-bullets">${observed.map((o) => `<li>${escapeHtml(o)}</li>`).join("")}</ul>
          </div>
          <div class="insight-cell">
            <span class="simple-checkin-label">What Cannot Be Confirmed</span>
            <ul class="insight-bullets">${uncertain.map((u) => `<li>${escapeHtml(u)}</li>`).join("")}</ul>
          </div>
        </div>` : ""}

      ${riskHtml}

      ${reportId ? `
        <div class="insight-notes-row">
          <label class="simple-checkin-label" for="notes-${reportId}">Your Private Reflection Notes</label>
          <div class="insight-notes-input-row">
            <textarea id="notes-${reportId}" class="text-input insight-notes-input" rows="2" placeholder="Add a personal note about what helped or how you felt…">${escapeHtml(item.user_notes || "")}</textarea>
            <button type="button" class="btn-ghost btn-sm insight-save-notes-btn" data-report-id="${reportId}">Save Notes</button>
          </div>
        </div>` : ""}
    </div>`;
}

function initReportsPage() {
  const listEl = document.getElementById("repList");
  const filterEl = document.getElementById("repFilterSelect");
  const convSelectEl = document.getElementById("insightConvSelect");
  const analyzeBtn = document.getElementById("analyzeConvBtn");
  const includeRiskChk = document.getElementById("insightIncludeRiskChk");
  const retainChk = document.getElementById("insightRetainDetailsChk");
  const previewEl = document.getElementById("insightPreviewCard");
  const insightsListEl = document.getElementById("insightReportsList");

  function bindInsightActions(container) {
    if (!container) return;
    container.querySelectorAll(".insight-save-notes-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const rid = btn.dataset.reportId;
        const ta = container.querySelector(`#notes-${rid}`);
        const notes = ta ? ta.value : "";
        btn.disabled = true;
        try {
          const res = await fetch(`/api/insights/reports/${rid}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ user_notes: notes }),
          });
          if (res.ok) {
            btn.textContent = "Saved ✓";
            setTimeout(() => { btn.textContent = "Save Notes"; }, 1400);
          }
        } finally {
          btn.disabled = false;
        }
      });
    });

    container.querySelectorAll(".insight-add-risk-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const rid = btn.dataset.reportId;
        btn.disabled = true;
        btn.textContent = "Generating estimate…";
        const res = await fetch(`/api/insights/reports/${rid}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ include_risk: true }),
        });
        if (res.ok) {
          await loadConversationInsights();
        } else {
          btn.disabled = false;
          btn.textContent = "Request Optional Text Risk Estimate";
        }
      });
    });

    container.querySelectorAll(".insight-del-report-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!window.confirm("Delete this saved Mental Health Insights report?")) return;
        const res = await fetch(`/api/insights/reports/${btn.dataset.reportId}`, { method: "DELETE" });
        if (res.ok) {
          if (previewEl) previewEl.classList.add("hidden");
          await loadConversationInsights();
        }
      });
    });

    container.querySelectorAll(".insight-del-conv-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!window.confirm("Delete this conversation and its messages permanently?")) return;
        const res = await fetch(`/api/conversations/${btn.dataset.convId}`, { method: "DELETE" });
        if (res.ok) {
          if (previewEl) previewEl.classList.add("hidden");
          loadConversationsList();
          await loadConversationInsights();
        }
      });
    });
  }

  async function loadConversationInsights() {
    if (!insightsListEl || !isAuthenticated()) return;
    const res = await fetch("/api/insights/conversations");
    if (!res.ok) return;
    const data = await res.json();
    const convs = data.conversations || [];
    const reports = data.reports || [];

    if (convSelectEl) {
      const urlConv = new URLSearchParams(window.location.search).get("conv");
      const currentVal = convSelectEl.value || urlConv || "";
      convSelectEl.innerHTML = '<option value="">Select a saved conversation…</option>' + convs
        .map((c) => {
          const dt = (c.updated_at || c.created_at || "").slice(0, 10);
          return `<option value="${c.id}">${escapeHtml(c.title || "Conversation")} (${c.message_count || 0} msgs · ${escapeHtml(dt)})</option>`;
        })
        .join("");
      if (currentVal && convs.some((c) => String(c.id) === String(currentVal))) {
        convSelectEl.value = String(currentVal);
      }
    }

    if (!reports.length) {
      insightsListEl.innerHTML = '<p class="muted-sm">No private conversation insight reports yet. Choose a conversation above to generate one.</p>';
      return;
    }
    insightsListEl.innerHTML = reports.map((r) => renderInsightCardHtml(r)).join("");
    bindInsightActions(insightsListEl);
  }

  analyzeBtn?.addEventListener("click", async () => {
    const cid = convSelectEl ? convSelectEl.value : "";
    if (!cid) {
      window.alert("Please select a conversation to analyze.");
      return;
    }
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing conversation…";
    try {
      const res = await fetch(`/api/insights/conversations/${cid}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          include_risk: Boolean(includeRiskChk && includeRiskChk.checked),
          retain_sensitive: retainChk ? Boolean(retainChk.checked) : true,
          save_report: true,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && (data.report || data.insight) && previewEl) {
        previewEl.innerHTML = renderInsightCardHtml(data.report || data.insight, { isPreview: true });
        previewEl.classList.remove("hidden");
        bindInsightActions(previewEl);
        await loadConversationInsights();
      }
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Generate Insights Report";
    }
  });

  if (insightsListEl) {
    loadConversationInsights();
  }

  if (!listEl) return;

  async function loadReports() {
    if (!isAuthenticated()) {
      listEl.innerHTML = '<p class="muted-sm">Sign in to view your saved analysis reports.</p>';
      return;
    }
    const kind = filterEl ? filterEl.value : "";
    const qs = kind ? `?source_type=${encodeURIComponent(kind)}` : "";
    const res = await fetch(`/api/analyses${qs}`);
    if (!res.ok) return;
    const items = (await res.json()).analyses || [];
    if (!items.length) {
      listEl.innerHTML = '<p class="muted-sm">No saved analysis reports yet.</p>';
      return;
    }
    listEl.innerHTML = items
      .map(
        (a) => `
        <div class="pd-item">
          <div style="min-width:0">
            <span class="chip" style="text-transform:uppercase;font-size:10px">${escapeHtml(a.source_type)}</span>
            <span class="muted-xs" style="margin-left:6px">${escapeHtml((a.created_at || "").slice(0, 16))}</span>
            <div style="margin-top:6px;font-weight:500">${escapeHtml(a.report || "Reflection report")}</div>
            ${a.text ? `<div class="muted-xs" style="margin-top:2px">${escapeHtml(a.text.slice(0, 140))}${a.text.length > 140 ? "…" : ""}</div>` : ""}
          </div>
          <button type="button" class="history-action-btn rep-del-btn" data-id="${a.id}" aria-label="Delete report">✕</button>
        </div>`
      )
      .join("");
    listEl.querySelectorAll(".rep-del-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!window.confirm("Delete this report?")) return;
        const del = await fetch(`/api/analyses/${btn.dataset.id}`, { method: "DELETE" });
        if (del.ok) loadReports();
      });
    });
  }

  filterEl?.addEventListener("change", loadReports);
  loadReports();
}

document.addEventListener("DOMContentLoaded", () => {
  state.settings = loadSettings();
  initThemeAndSidebar();
  if (isAuthenticated()) {
    loadConversationsList();
  }

  document.getElementById("chatSearchInput")?.addEventListener("input", renderConversationsList);

  const newChatBtn = document.getElementById("newChatBtn");
  if (newChatBtn && isAuthenticated()) {
    newChatBtn.addEventListener("click", (e) => {
      if (document.body.dataset.page === "chat") {
        e.preventDefault();
        resetChatToWelcome();
        const appShell = document.getElementById("appShell");
        if (appShell && window.innerWidth <= 960) {
          appShell.classList.remove("mobile-sidebar-open");
        }
      } else {
        window.location.href = "/chat";
      }
    });
  }

  const page = document.body.dataset.page;
  if (page === "chat") initChatPage();
  if (page === "analyzer") initAnalyzerPage();
  if (page === "personal_dashboard") initPersonalDashboardPage();
  if (page === "mood") initMoodPage();
  if (page === "journal") initJournalPage();
  if (page === "reports") initReportsPage();
  if (page === "memory") {
    initMemoryPage();
    initAdaptiveLearningPanel();
  }
  if (page === "dass") initDassPage();
  if (page === "models") initDashboardPage();
  if (page === "account") initAccountPage();
  if (page === "auth") initAuthPage();
});

function initAdaptiveLearningPanel() {
  const section = document.getElementById("adaptiveLearningSection");
  const toggleEl = document.getElementById("learningEnabledToggle");
  const metaEl = document.getElementById("learningMetaText");
  const rulesEl = document.getElementById("learnedRulesList");
  const resetBtn = document.getElementById("resetLearningBtn");
  const toastEl = document.getElementById("learningToast");
  if (!section || !isAuthenticated()) return;

  async function refresh() {
    const res = await fetch("/api/learning");
    if (!res.ok) return;
    const data = await res.json();
    const learned = data.learned || {};
    const rules = (learned.state && learned.state.active_rules) || [];
    if (toggleEl) toggleEl.checked = Boolean(learned.learning_enabled);
    if (metaEl) {
      const count = data.logged_exchanges || 0;
      const status = learned.learning_enabled ? "Learning is ON" : "Learning is OFF";
      const jobNote = data.last_job_run ? ` · Last aggregate review: ${data.last_job_run.ran_at}` : "";
      metaEl.textContent = `${status} · ${count} non-crisis exchange${count === 1 ? "" : "s"} logged${jobNote}`;
    }
    if (rulesEl) {
      rulesEl.innerHTML = rules.length
        ? rules.map((r) => `<li>${escapeHtml(r)}</li>`).join("")
        : "<li>Nothing learned yet — share preferences in chat or use thumbs up/down on replies.</li>";
    }
  }

  toggleEl?.addEventListener("change", async () => {
    const res = await fetch("/api/learning/toggle", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ learning_enabled: toggleEl.checked }),
    });
    if (res.ok && toastEl) {
      toastEl.textContent = toggleEl.checked ? "Live learning enabled." : "Live learning paused.";
      refresh();
    }
  });

  resetBtn?.addEventListener("click", async () => {
    if (!window.confirm("Delete all logged learning exchanges and reset what Serene has learned about you?")) return;
    const res = await fetch("/api/learning", { method: "DELETE" });
    if (res.ok && toastEl) {
      toastEl.textContent = "All learned data reset and deleted.";
      refresh();
    }
  });

  refresh();
}
