import {
  readPendingRequest,
  clearPendingRequest,
} from "./request-journal.mjs";
import {
  readPendingChat,
  preparePendingChat,
  clearPendingChat,
  discardPendingChat,
  isDeterministicChatRejection,
} from "./chat-journal.mjs";
import { terminal, acceptsJobUpdate } from "./job-updates.mjs";
import { renderMarkdown } from "./markdown.mjs";
import { mountSpecimen } from "./specimen.mjs";

const $ = (id) => document.getElementById(id);
const stages = {
  QUEUED: "正在准备生成…",
  PLANNING: "正在理解你的描述…",
  REFERENCE: "正在生成物件图像…",
  MULTIVIEW: "正在生成和检查不同角度…",
  IMPORTING: "正在准备构建模型…",
  RECONSTRUCTING: "正在构建 3D 模型，可能需要一些时间。",
  VALIDATING: "正在检查生成的模型…",
};
const stepByStatus = {
  QUEUED: 0,
  PLANNING: 0,
  REFERENCE: 1,
  MULTIVIEW: 2,
  IMPORTING: 3,
  RECONSTRUCTING: 3,
  VALIDATING: 4,
};
const ASSET_URL_RE = /^\/api\/graphics\/assets\/[a-f0-9]{32}\/[0-9]{2}\.png$/;

let current, events, turnEvents, pendingRequest, pendingChat;
let conversationId = null, turns = [], pendingTurn = null, chatPoll;
let submitting = false;
let restoring = false;
let specimenMounted = false;
let lastAssetRenderKey = "";
const pendingCancellations = new Set();

async function api(path, options) {
  const response = await fetch("/api/graphics" + path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(
      data.message || `请求失败（${response.status}），请稍后重试。`,
    );
    error.status = response.status;
    throw error;
  }
  return data;
}
function showError(message) {
  $("form-error").textContent = message;
  $("form-error").hidden = !message;
}
function cleanUrl() {
  window.history.replaceState(null, "", conversationId ? `?chat=${conversationId}` : location.pathname);
}
function updateControls() {
  $("prompt").readOnly = submitting || restoring || !!pendingTurn;
  $("create-button").disabled = submitting || restoring || !!pendingTurn;
  $("cancel-button").disabled = pendingCancellations.has(current?.id);
  $("create-button").textContent = submitting ? "正在发送…" : restoring ? "正在恢复…" : pendingTurn ? "正在回复…" : "发送";
  $("pending-actions").hidden = !pendingChat || submitting || restoring;
  $("new-chat-button").hidden = !turns.length && !current && !pendingChat;
}
function safeLocalUrl(value) {
  if (typeof value !== "string" || !value) return null;
  try {
    const url = new URL(value, location.origin);
    return url.protocol === "http:" &&
      ["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)
      ? url.href
      : null;
  } catch {
    return null;
  }
}
function safeAssetUrl(value) {
  return typeof value === "string" && ASSET_URL_RE.test(value) ? value : null;
}
function addLink(label, href) {
  const url = safeLocalUrl(href);
  if (!url) return;
  const link = document.createElement("a");
  link.textContent = label;
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  $("result-actions").append(link);
}
function failureMessage(job) {
  if (job.message?.includes("ZHIPU_API_KEY"))
    return "图片生成服务尚未配置。请在本地 .env 中填写 ZHIPU_API_KEY，重启服务后再试。";
  return job.message || "这次没有生成可用的 3D 模型，请调整描述后再试。";
}
function failedStepIndex(job) {
  if (job.reconstructionId || job.sessionId) return 3;
  if (job.viewsSetId || job.viewAssets?.length) return 2;
  if (job.referenceSetId || job.referenceAssets?.length) return 1;
  return 0;
}
function renderSteps(job) {
  const stepsEl = $("stage-steps");
  const hideSteps = job.status === "CONCEPT_READY" || job.status === "READY";
  stepsEl.hidden = hideSteps;
  if (hideSteps) return;
  const failed = ["FAILED", "NEEDS_REVIEW"].includes(job.status);
  const activeIndex = failed
    ? failedStepIndex(job)
    : job.status === "CANCELLED"
      ? failedStepIndex(job)
      : (stepByStatus[job.status] ?? 0);
  for (const item of stepsEl.querySelectorAll("li")) {
    const index = Number(item.dataset.step);
    if (index < activeIndex) item.dataset.stepState = "done";
    else if (index === activeIndex) item.dataset.stepState = failed ? "error" : job.status === "CANCELLED" ? "" : "active";
    else item.dataset.stepState = "";
  }
}
function renderProgressDetail(job, done, failed) {
  const detail = $("progress-detail");
  if (done || failed || job.status === "CANCELLING" || job.connectionRetry > 0) {
    detail.hidden = true;
    detail.textContent = "";
    return;
  }
  const parts = [];
  const stageText = stages[job.status];
  if (job.message && job.message !== stageText && job.message !== "等待开始") {
    parts.push(job.message);
  }
  const progress = job.reconstruction?.progress;
  if (job.status === "RECONSTRUCTING" && typeof progress === "number" && progress > 0 && progress <= 1) {
    parts.push(`进度 ${Math.round(progress * 100)}%`);
  }
  detail.textContent = parts.join(" · ");
  detail.hidden = !detail.textContent;
}
function renderAssets(job, failed) {
  const drawer = $("assets-drawer");
  const grid = $("assets-grid");
  const items = [];
  const refs = Array.isArray(job.referenceAssets) ? job.referenceAssets : [];
  const views = Array.isArray(job.viewAssets) ? job.viewAssets : [];
  refs.forEach((asset, index) => {
    const url = safeAssetUrl(asset?.url);
    if (url) items.push({ url, label: refs.length > 1 ? `参考图 ${index + 1}` : "参考图" });
  });
  views.forEach((asset, index) => {
    const url = safeAssetUrl(asset?.url);
    if (url) items.push({ url, label: `视图 ${index + 1}` });
  });
  if (!items.length) {
    drawer.hidden = true;
    drawer.open = false;
    lastAssetRenderKey = "";
    grid.replaceChildren();
    return;
  }
  drawer.hidden = false;
  $("assets-summary").textContent = views.length
    ? `查看生成的参考图与候选视图（${views.length} 张视图）`
    : "查看生成的参考图";
  const renderKey = `${job.id}:${items.map((item) => item.url).join(",")}`;
  if (renderKey !== lastAssetRenderKey) {
    lastAssetRenderKey = renderKey;
    const nodes = items.map(({ url, label }) => {
      const fig = document.createElement("figure");
      fig.className = "asset-thumb";
      const img = document.createElement("img");
      img.src = url;
      img.alt = label;
      img.loading = "lazy";
      const cap = document.createElement("figcaption");
      cap.textContent = label;
      fig.append(img, cap);
      return fig;
    });
    grid.replaceChildren(...nodes);
    if (failed) drawer.open = true;
  }
}
function render(job) {
  const prevStatus = current?.status;
  current = job;
  $("specimen").hidden = true;
  $("example-label").hidden = true;
  const done = terminal.has(job.status);
  const failed = ["FAILED", "NEEDS_REVIEW"].includes(job.status);
  const ready = job.status === "READY";
  $("progress-panel").hidden = false;
  $("progress-panel").dataset.state = ready
    ? "done"
    : failed
      ? "error"
      : done
        ? "stopped"
        : "running";
  $("progress-title").textContent = ready
    ? "3D 模型已生成"
    : failed
      ? "这次生成未完成"
      : job.status === "CANCELLED"
        ? "已取消生成"
        : job.status === "CANCELLING"
          ? "正在取消生成"
          : job.status === "CONCEPT_READY"
            ? "这个旧任务只生成了图片"
            : "正在生成 3D 模型";
  $("progress-message").textContent = ready
    ? job.viewSummary || "模型已通过产物校验。"
    : failed
      ? failureMessage(job)
      : job.status === "CONCEPT_READY"
        ? "这是此前的概念图片任务。如需 3D 模型，请在对话中提出生成要求。"
        : job.status === "CANCELLING"
          ? "正在停止后续步骤；尚未确认停止时，可再次取消。"
          : job.status === "CANCELLED"
            ? "可以继续聊天，准备好了再提出新的生成要求。"
            : job.connectionRetry > 0
              ? "进度连接暂时中断，正在恢复；无需重新生成。"
              : stages[job.status] || "正在处理，请稍候…";
  $("progress-message").hidden = false;
  renderSteps(job);
  renderProgressDetail(job, done, failed);
  const appearanceNote = $("appearance-note");
  appearanceNote.hidden = job.review?.consistent !== false;
  appearanceNote.textContent = appearanceNote.hidden
    ? ""
    : "外观一致性提示：" + (job.review.reason || "部分视图的外观可能有差异。");
  $("cancel-button").hidden = done;
  $("cancel-button").textContent =
    job.status === "CANCELLING" ? "再次取消" : "取消生成";
  renderAssets(job, failed);

  const viewerUrl = ready ? safeLocalUrl(job.result?.viewer_url) : null;
  const model = ready
    ? job.result?.files?.find((file) => file.name === "gaussians.ply")
    : null;
  $("result").hidden = !ready;
  $("viewer").hidden = !viewerUrl;
  if (viewerUrl && $("viewer").src !== viewerUrl) $("viewer").src = viewerUrl;
  if (!viewerUrl) $("viewer").removeAttribute("src");
  $("result-actions").replaceChildren();
  if (model) addLink("下载模型", model.url);
  if (viewerUrl) addLink("打开完整预览", viewerUrl);
  $("result").querySelector("p").textContent = viewerUrl
    ? "选择「环绕查看」后可拖动旋转、滚动缩放。"
    : "预览暂不可用，可下载模型查看。";
  if (done) {
    events?.close();
    $("stream-note").hidden = true;
    if (prevStatus !== job.status && turns.some((t) => t.jobId === job.id)) {
      renderConversation();
    }
  }
  updateControls();
}
function watch(id) {
  events?.close();
  const stream = new EventSource(`/api/graphics/jobs/${id}/events`);
  events = stream;
  stream.addEventListener("progress", (event) => {
    if (current?.id !== id) return;
    try {
      const job = JSON.parse(event.data);
      if (!acceptsJobUpdate(current, job, id)) return;
      $("stream-note").hidden = true;
      render(job);
    } catch {
      $("stream-note").hidden = false;
      $("stream-note").textContent =
        "进度暂时不可用，请刷新页面恢复。刷新不会重复生成。";
    }
  });
  stream.onerror = () => {
    if (current?.id === id && !terminal.has(current.status)) {
      $("stream-note").hidden = false;
      $("stream-note").textContent =
        "进度连接中断，正在重连。刷新页面也可恢复进度。";
    }
  };
}
function openJob(job) {
  if (current?.id === job.id) {
    if (acceptsJobUpdate(current, job, job.id)) render(job);
    return;
  }
  events?.close();
  render(job);
  if (!terminal.has(job.status)) watch(job.id);
}
function renderConversation() {
  const log = $("conversation");
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  const nodes = [];
  for (const turn of turns) {
    for (const [role, text] of [["user", turn.message], ["assistant", turn.assistant || "正在回复…"]]) {
      const row = document.createElement("div");
      row.className = "chat-message " + role;
      if (role === "assistant" && turn.status === "FAILED") row.classList.add("chat-error");
      const label = document.createElement("span");
      label.className = "chat-label";
      label.textContent = role === "user" ? "你" : "造物方舟";
      const body = document.createElement("div");
      body.className = "chat-body";
      if (role === "assistant" && turn.status === "COMPLETED" && turn.assistant) {
        body.append(renderMarkdown(document, text));
      } else {
        const content = document.createElement("p");
        content.textContent = text;
        body.append(content);
      }
      row.append(label, body);
      if (role === "user" && turn.capturedPreference?.value) {
        const badge = document.createElement("span");
        badge.className = "chat-preference-badge";
        badge.textContent = `已记住偏好：${turn.capturedPreference.value}`;
        row.append(badge);
      }
      nodes.push(row);
    }
  }
  if (current && terminal.has(current.status) && turns.some((t) => t.jobId === current.id)) {
    const notice = document.createElement("div");
    notice.className = "chat-job-notice";
    const ready = current.status === "READY";
    const failed = ["FAILED", "NEEDS_REVIEW"].includes(current.status);
    notice.dataset.state = ready ? "done" : failed ? "error" : "stopped";
    const title = document.createElement("strong");
    title.textContent = ready
      ? "后台 3D 生成已完成"
      : failed
        ? "后台 3D 生成未完成"
        : "后台 3D 生成已取消";
    const detail = document.createElement("span");
    detail.textContent = ready
      ? current.viewSummary || "模型已通过产物校验，可在右侧模型视窗旋转查看。"
      : failed
        ? failureMessage(current)
        : "你可以继续讨论，准备好后再发起新的生成。";
    notice.append(title, detail);
    nodes.push(notice);
  }
  log.replaceChildren(...nodes);
  log.hidden = !turns.length;
  document.querySelector(".workspace").classList.toggle("has-conversation", !!turns.length);
  if (atBottom) log.scrollTop = log.scrollHeight;
}
function stopTurnWatch() {
  turnEvents?.close();
  turnEvents = null;
  clearTimeout(chatPoll);
}
async function openConversation(cid) {
  const data = await api("/chats/" + cid);
  conversationId = cid;
  turns = data.turns;
  window.history.replaceState(null, "", `?chat=${cid}`);
  if (data.latestJob) openJob(data.latestJob);
  renderConversation();
  const waiting = turns.find((t) => !["COMPLETED", "FAILED"].includes(t.status));
  stopTurnWatch();
  pendingTurn = waiting?.id || null;
  if (waiting) watchTurn(waiting.id);
  updateControls();
}
function watchTurn(id) {
  stopTurnWatch();
  if (typeof EventSource !== "function") {
    pollTurn(id);
    return;
  }
  const stream = new EventSource(`/api/graphics/chat/turns/${id}/events`);
  turnEvents = stream;
  stream.addEventListener("turn", async (event) => {
    if (pendingTurn !== id) return;
    try {
      const turn = JSON.parse(event.data);
      if (["COMPLETED", "FAILED"].includes(turn.status)) {
        stopTurnWatch();
        await openConversation(turn.conversationId);
        showError("");
      }
    } catch {
      stopTurnWatch();
      pollTurn(id);
    }
  });
  stream.onerror = () => {
    if (pendingTurn !== id) return;
    stopTurnWatch();
    pollTurn(id);
  };
}
function pollTurn(id) {
  clearTimeout(chatPoll);
  chatPoll = setTimeout(async () => {
    if (pendingTurn !== id) return;
    try {
      const turn = await api("/chat/turns/" + id);
      if (["COMPLETED", "FAILED"].includes(turn.status)) {
        await openConversation(turn.conversationId);
        showError("");
        return;
      }
    } catch {
      showError("回复连接暂时中断，正在重连。刷新可恢复，不会重复发送。");
    }
    pollTurn(id);
  }, 800);
}
function ensureSpecimen() {
  if (!specimenMounted) {
    mountSpecimen($("vessel"));
    specimenMounted = true;
  }
}
function resetConversation() {
  if (pendingChat) {
    showError("当前有一条未确认消息，请先点击「重试原消息」或「放弃未确认消息」。");
    updateControls();
    return;
  }
  events?.close();
  events = null;
  stopTurnWatch();
  conversationId = null;
  turns = [];
  pendingTurn = null;
  current = null;
  lastAssetRenderKey = "";
  window.history.replaceState(null, "", location.pathname);
  $("progress-panel").hidden = true;
  $("result").hidden = true;
  $("viewer").removeAttribute("src");
  $("viewer").hidden = true;
  $("specimen").hidden = false;
  $("example-label").hidden = false;
  ensureSpecimen();
  renderConversation();
  showError("");
  updateControls();
  $("prompt").focus({ preventScroll: true });
}
async function loadHealth() {
  const pill = $("health-pill");
  try {
    const data = await api("/health");
    const hasChatKey = data.decision_configured === true;
    const creativeReady = data.creative?.configured === true && data.creative?.worker_running !== false;
    const webscanReady = data.webscan?.available === true && data.webscan?.brush_available === true;
    if (!hasChatKey) {
      pill.dataset.level = "error";
      pill.textContent = "需配置 API Key";
      pill.title = "未配置 ZHIPU_API_KEY，请在本地 .env 填写后重启服务";
    } else if (!creativeReady) {
      pill.dataset.level = "warn";
      pill.textContent = "生图未就绪";
      pill.title = "当前可正常聊天，但 Creative MCP 生图配置未完成";
    } else if (!webscanReady) {
      pill.dataset.level = "warn";
      pill.textContent = "仅可聊天";
      pill.title = data.webscan?.message || "未检测到本地 web-scan 或 Brush，当前仅支持聊天";
    } else {
      pill.dataset.level = "ready";
      pill.textContent = "服务就绪";
      pill.title = `文本模型：${data.decision_model || "默认"} · 本地 3D 重建可用`;
    }
    pill.hidden = false;
  } catch {
    pill.hidden = true;
  }
}
async function renderMemories() {
  const list = $("memory-list");
  list.replaceChildren();
  const loading = document.createElement("p");
  loading.className = "memory-empty";
  loading.textContent = "正在读取记忆…";
  list.append(loading);
  try {
    const items = await api("/memories?limit=30");
    list.replaceChildren();
    if (!items.length) {
      const empty = document.createElement("p");
      empty.className = "memory-empty";
      empty.textContent = "暂时没有已保存的个人偏好或历史经验。";
      list.append(empty);
      return;
    }
    for (const item of items) {
      const card = document.createElement("div");
      card.className = "memory-item";
      const meta = document.createElement("div");
      meta.className = "memory-meta";
      const kind = document.createElement("span");
      kind.className = "memory-kind";
      kind.textContent = item.kind === "preference"
        ? `个人偏好 · ${item.id.replace(/^pref:/, "")}`
        : `历史经验 · ${item.outcome || "episode"}`;
      const text = document.createElement("p");
      text.textContent = item.kind === "preference"
        ? item.value
        : (item.title ? `${item.title}：` : "") + (item.description || "").slice(0, 120);
      meta.append(kind, text);
      const del = document.createElement("button");
      del.className = "text-button";
      del.type = "button";
      del.textContent = "忘记";
      del.addEventListener("click", async () => {
        del.disabled = true;
        try {
          await api("/memories/" + encodeURIComponent(item.id), { method: "DELETE" });
          await renderMemories();
        } catch (error) {
          del.disabled = false;
          showError(error.message);
        }
      });
      card.append(meta, del);
      list.append(card);
    }
  } catch (error) {
    list.replaceChildren();
    const err = document.createElement("p");
    err.className = "memory-empty";
    err.textContent = error.message;
    list.append(err);
  }
}
function setMemoryOpen(open) {
  $("memory-panel").hidden = !open;
  $("memory-button").setAttribute("aria-expanded", String(open));
  if (open) renderMemories();
}

$("memory-button").addEventListener("click", () => setMemoryOpen($("memory-panel").hidden));
$("memory-close").addEventListener("click", () => setMemoryOpen(false));
$("new-chat-button").addEventListener("click", resetConversation);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("memory-panel").hidden) setMemoryOpen(false);
});
$("starter-chips").addEventListener("click", (event) => {
  const chip = event.target.closest("button[data-prompt]");
  if (!chip || $("prompt").readOnly) return;
  $("prompt").value = chip.dataset.prompt;
  $("prompt").setCustomValidity("");
  showError("");
  $("prompt").focus();
});
$("retry-pending-button").addEventListener("click", () => {
  if (!pendingChat || submitting || restoring || pendingTurn) return;
  try {
    const body = JSON.parse(pendingChat.body);
    $("prompt").value = body.message;
    conversationId = body.conversationId;
    $("create-form").requestSubmit();
  } catch {
    showError("未确认消息内容损坏，请点击「放弃未确认消息」后重新输入。");
  }
});
$("discard-pending-button").addEventListener("click", () => {
  if (submitting || restoring) return;
  try {
    discardPendingChat(sessionStorage);
  } catch {
    // Ignore storage unavailability while resetting in-memory state.
  }
  pendingChat = null;
  cleanUrl();
  showError("");
  updateControls();
  $("prompt").focus({ preventScroll: true });
});
$("prompt").addEventListener("input", () => {
  $("prompt").setCustomValidity("");
  showError("");
});
const macKeyboard = /Mac|iPhone|iPad/.test(navigator.platform);
$("shortcut").textContent = macKeyboard ? "⌘ + Enter" : "Ctrl + Enter";
$("prompt").addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.isComposing || event.keyCode === 229 || event.repeat) return;
  if ((event.metaKey || event.ctrlKey) && !$("create-button").disabled) {
    event.preventDefault();
    $("create-form").requestSubmit();
  }
});
$("create-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitting || restoring || pendingTurn) return;
  const message = $("prompt").value.trim();
  if (!message) {
    $("prompt").setCustomValidity("请输入消息。");
    $("prompt").reportValidity();
    return;
  }
  showError("");
  if (document.activeElement === $("create-button")) $("prompt").focus({ preventScroll: true });
  submitting = true;
  updateControls();
  const body = JSON.stringify({ message, conversationId });
  let preparedKey = null;
  try {
    pendingChat = preparePendingChat(sessionStorage, body);
    preparedKey = pendingChat.key;
    window.history.replaceState(null, "", `?chat_request=${pendingChat.key}`);
    const turn = await api("/chat", {
      method: "POST", headers: {"Content-Type": "application/json", "Idempotency-Key": pendingChat.key}, body,
    });
    // The server accepted this turn; its conversation URL can now recover it read-only.
    window.history.replaceState(null, "", `?chat=${turn.conversationId}`);
    clearPendingChat(sessionStorage, pendingChat.key);
    pendingChat = null;
    $("prompt").value = "";
    conversationId = turn.conversationId;
    pendingTurn = turn.id;
    if (!turns.some((t) => t.id === turn.id)) turns.push(turn);
    renderConversation();
    watchTurn(turn.id);
    await openConversation(turn.conversationId);
  } catch (error) {
    if (preparedKey && isDeterministicChatRejection(error.status)) {
      try {
        clearPendingChat(sessionStorage, preparedKey);
      } catch {
        // Ignore storage errors on cleanup.
      }
      pendingChat = null;
      cleanUrl();
    }
    showError(error instanceof TypeError ? "连接失败，请刷新恢复原消息或重试。" : error.message);
  } finally {
    submitting = false;
    updateControls();
  }
});
$("cancel-button").addEventListener("click", async () => {
  if (!current || terminal.has(current.status) || pendingCancellations.has(current.id)) return;
  const id = current.id;
  pendingCancellations.add(id);
  updateControls();
  showError("");
  try {
    const job = await api(`/jobs/${id}/cancel`, { method: "POST" });
    if (acceptsJobUpdate(current, job, id)) render(job);
  } catch (error) {
    if (current?.id === id && !terminal.has(current.status)) showError(error.message);
  } finally {
    pendingCancellations.delete(id);
    updateControls();
  }
});
async function restoreSubmission() {
  const query = new URLSearchParams(location.search);
  restoring = true;
  updateControls();
  try {
    pendingChat = readPendingChat(sessionStorage);
    const key = query.get("chat_request") || pendingChat?.key;
    if (key) {
      if (!/^[a-zA-Z0-9._:-]{1,160}$/.test(key)) throw new Error("消息标识无效");
      if (pendingChat?.key === key) {
        const body = JSON.parse(pendingChat.body);
        $("prompt").value = body.message;
        conversationId = body.conversationId;
      }
      const turn = await api("/chat/requests/" + key);
      clearPendingChat(sessionStorage, key);
      pendingChat = null;
      $("prompt").value = "";
      await openConversation(turn.conversationId);
      return;
    }
    const cid = query.get("chat");
    if (cid) {
      if (!/^[a-f0-9]{32}$/.test(cid)) throw new Error("对话标识无效");
      await openConversation(cid);
      return;
    }
    // Preserve old job links and unresolved pre-chat submissions without replaying them.
    pendingRequest = readPendingRequest(sessionStorage);
    const selected = query.get("job");
    const requestKey = query.get("request") || pendingRequest?.key;
    if (selected) {
      const job = await api("/jobs/" + selected);
      openJob(job);
      if (pendingRequest?.key === job.requestKey) clearPendingRequest(sessionStorage, pendingRequest.key);
    } else if (requestKey) {
      const job = await api("/requests/" + requestKey);
      window.history.replaceState(null, "", `?job=${job.id}`);
      openJob(job);
      clearPendingRequest(sessionStorage, requestKey);
    }
  } catch (error) {
    showError(error.status === 404 && pendingChat ? "上次消息尚未确认，可点击下方按钮重试原消息或放弃后重新输入。" : error.message);
  } finally {
    restoring = false;
    updateControls();
  }
}
await restoreSubmission();
loadHealth();
if (!$("specimen").hidden) ensureSpecimen();
