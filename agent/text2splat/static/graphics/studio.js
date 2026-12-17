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
  readPromptDraft,
  savePromptDraft,
  clearPromptDraft,
} from "./chat-journal.mjs";
import { terminal, acceptsJobUpdate } from "./job-updates.mjs";
import { renderMarkdown } from "./markdown.mjs";
import { mountSpecimen } from "./specimen.mjs";
import {
  formatBytes,
  artifactLabel,
  artifactDownloadFilename,
  jobStatusLabel,
  analyzeViewDiagnostics,
  buildDiagnosisPrompt,
  buildRetryPrompt,
  evaluatePromptLimit,
} from "./job-helpers.mjs";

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
let lightboxItems = [];
let lightboxIndex = 0;
let lightboxRefUrl = null;
let lightboxCompare = false;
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
  const busy = submitting || restoring || !!pendingTurn;
  $("prompt").readOnly = busy;
  $("create-button").disabled = busy;
  $("upload-reference-button").disabled = busy;
  $("upload-capture-button").disabled = busy;
  $("draft-first").disabled = busy;
  $("cancel-button").disabled = pendingCancellations.has(current?.id);
  $("create-button").textContent = submitting
    ? "正在发送…"
    : restoring
      ? "正在恢复…"
      : pendingTurn
        ? "正在回复…"
        : $("draft-first").checked
          ? "生成参考图"
          : "发送";
  $("pending-actions").hidden = !pendingChat || submitting || restoring;
  $("new-chat-button").hidden = !turns.length && !current && !pendingChat;
  updatePromptFeedback(false);
}
export function updatePromptFeedback(attemptingMore = false) {
  const promptEl = $("prompt");
  if (!promptEl) return;
  const len = promptEl.value.length;
  const info = evaluatePromptLimit(len, attemptingMore);
  const counter = $("prompt-counter");
  const hint = $("prompt-limit-hint");
  const box = promptEl.closest(".prompt-box");
  if (counter) {
    counter.textContent = info.counterText;
    counter.hidden = !info.isNearLimit;
  }
  if (hint) {
    hint.textContent = info.warningText;
    hint.hidden = !info.warningText;
  }
  if (box) {
    box.classList.toggle("limit-reached", info.isAtLimit);
  }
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
function addLink(label, href, downloadName) {
  const url = safeLocalUrl(href);
  if (!url) return;
  const link = document.createElement("a");
  link.textContent = label;
  link.href = url;
  if (downloadName) link.download = downloadName;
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
  const activeIndex = failed || job.status === "CANCELLED"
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
function renderJobPrompt(job) {
  const card = $("job-prompt-card");
  if (!job?.prompt) {
    card.hidden = true;
    return;
  }
  const tags = [];
  if (job.quality === "high") tags.push("高清精训");
  if (job.inputSource === "user_upload_video") tags.push("本地视频");
  else if (job.inputSource === "user_upload_images") tags.push("本地12图");
  else if (job.inputSource === "user_reference_upload") tags.push("上传参考图");
  else if (job.inputSource === "reused_reference") tags.push("复用参考图");
  const prefix = tags.length ? `【${tags.join(" · ")}】` : "";
  card.textContent = `${prefix}${job.prompt}`;
  card.hidden = false;
}
function renderLightbox() {
  const modal = $("asset-lightbox");
  if (!lightboxItems.length) {
    modal.hidden = true;
    return;
  }
  const item = lightboxItems[lightboxIndex];
  $("lightbox-title").textContent = `${item.label}（${lightboxIndex + 1}/${lightboxItems.length}）`;
  $("lightbox-img").src = item.url;
  $("lightbox-img").alt = item.label;
  $("lightbox-caption").textContent = item.note ? `${item.label} · ${item.note}` : item.label;
  const canCompare = !!lightboxRefUrl && !item.isReference;
  $("lightbox-compare").hidden = !canCompare;
  if (!canCompare) lightboxCompare = false;
  $("lightbox-compare").textContent = lightboxCompare ? "单图查看" : "对比参考图";
  $("lightbox-ref-pane").hidden = !lightboxCompare;
  if (lightboxCompare && lightboxRefUrl) {
    $("lightbox-ref-img").src = lightboxRefUrl;
  }
  $("lightbox-prev").disabled = lightboxIndex <= 0;
  $("lightbox-next").disabled = lightboxIndex >= lightboxItems.length - 1;
  modal.hidden = false;
}
function openLightbox(index) {
  if (!lightboxItems.length) return;
  lightboxIndex = Math.max(0, Math.min(index, lightboxItems.length - 1));
  renderLightbox();
}
function closeLightbox() {
  $("asset-lightbox").hidden = true;
}
function renderAssets(job, failed) {
  const drawer = $("assets-drawer");
  const grid = $("assets-grid");
  const items = [];
  const refs = Array.isArray(job.referenceAssets) ? job.referenceAssets : [];
  const views = Array.isArray(job.viewAssets) ? job.viewAssets : [];
  const { flagged, pairNotes } = analyzeViewDiagnostics(job);
  let refUrl = null;
  refs.forEach((asset, index) => {
    const url = safeAssetUrl(asset?.url);
    if (url) {
      if (!refUrl) refUrl = url;
      items.push({ url, label: refs.length > 1 ? `参考图 ${index + 1}` : "参考图", isReference: true, flagged: false, note: "" });
    }
  });
  views.forEach((asset, index) => {
    const url = safeAssetUrl(asset?.url);
    if (url) {
      items.push({
        url,
        label: `视图 ${index + 1}`,
        isReference: false,
        viewIndex: index,
        flagged: flagged.has(index),
        note: pairNotes.get(index) || "",
      });
    }
  });
  lightboxItems = items;
  lightboxRefUrl = refUrl;
  if (!items.length) {
    drawer.hidden = true;
    drawer.open = false;
    lastAssetRenderKey = "";
    grid.replaceChildren();
    return;
  }
  drawer.hidden = false;
  const flaggedHint = flagged.size ? ` · ${flagged.size} 张包含异常提示` : "";
  $("assets-summary").textContent = views.length
    ? `查看生成的参考图与候选视图（${views.length} 张视图${flaggedHint}，点击放大）`
    : "查看参考图（点击放大）";
  const renderKey = `${job.id}:${items.map((item) => `${item.url}|${item.flagged}|${item.note}`).join(",")}`;
  if (renderKey !== lastAssetRenderKey) {
    lastAssetRenderKey = renderKey;
    const nodes = items.map((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "asset-thumb";
      if (!item.isReference && typeof item.viewIndex === "number") {
        btn.id = `asset-thumb-view-${item.viewIndex}`;
      }
      if (item.flagged) btn.dataset.flagged = "true";
      btn.title = item.note ? `${item.label}（${item.note}）— 点击放大` : `${item.label} — 点击放大`;
      const img = document.createElement("img");
      img.src = item.url;
      img.alt = item.label;
      img.loading = "lazy";
      if (item.flagged) {
        const flag = document.createElement("span");
        flag.className = "asset-flag";
        flag.textContent = item.note?.includes("失配") ? "失配" : "异常";
        btn.append(flag);
      }
      const cap = document.createElement("span");
      cap.className = "asset-thumb-cap";
      cap.textContent = item.label;
      if (item.note) {
        const sub = document.createElement("span");
        sub.className = "asset-thumb-sub";
        sub.textContent = item.note;
        cap.append(sub);
      }
      btn.append(img, cap);
      btn.addEventListener("click", () => openLightbox(idx));
      return btn;
    });
    grid.replaceChildren(...nodes);
    if (failed || job.status === "CONCEPT_READY") drawer.open = true;
  }
}
async function triggerJobAction(path, button) {
  if (submitting || restoring || pendingTurn) return;
  submitting = true;
  if (button) button.disabled = true;
  showError("");
  updateControls();
  try {
    const job = await api(path, {
      method: "POST",
      headers: { "Idempotency-Key": crypto.randomUUID() },
    });
    if (!conversationId) window.history.replaceState(null, "", `?job=${job.id}`);
    openJob(job);
  } catch (error) {
    showError(error.message);
  } finally {
    submitting = false;
    updateControls();
  }
}
function renderJobActions(job, done, failed, ready) {
  const bar = $("job-actions");
  bar.replaceChildren();
  if (!done) {
    bar.hidden = true;
    return;
  }
  const buttons = [];
  if (job.status === "CONCEPT_READY" && job.referenceSetId) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "accent-button";
    btn.textContent = "确认参考图，继续生成 3D";
    btn.addEventListener("click", () => triggerJobAction(`/jobs/${job.id}/continue-3d`, btn));
    buttons.push(btn);
  } else if (failed && job.referenceSetId) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "accent-button";
    btn.textContent = "保留参考图，重拍 12 视图";
    btn.addEventListener("click", () => triggerJobAction(`/jobs/${job.id}/continue-3d`, btn));
    buttons.push(btn);
  }
  if (ready && job.sessionId && job.quality !== "high") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "text-button";
    btn.textContent = "高清精训（7000 步 / 1024px）";
    btn.addEventListener("click", () => triggerJobAction(`/jobs/${job.id}/refine`, btn));
    buttons.push(btn);
  }
  const retryPrompt = buildRetryPrompt(job, conversationId);
  if (failed && retryPrompt) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "text-button";
    btn.textContent = "使用原要求再试";
    btn.addEventListener("click", () => {
      $("prompt").value = retryPrompt;
      savePromptDraft(sessionStorage, conversationId, $("prompt").value);
      $("draft-first").checked = false;
      showError("");
      updateControls();
      $("prompt").focus();
    });
    buttons.push(btn);
  }
  const narrow = ready && job.result?.report?.camera_direction_coverage?.narrow_coverage === true;
  if (failed || narrow) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "text-button";
    btn.textContent = "让助手诊断并优化方案";
    btn.addEventListener("click", () => {
      $("prompt").value = buildDiagnosisPrompt(job);
      savePromptDraft(sessionStorage, conversationId, $("prompt").value);
      $("draft-first").checked = false;
      showError("");
      updateControls();
      $("prompt").focus();
    });
    buttons.push(btn);
  }
  if (buttons.length) {
    bar.append(...buttons);
    bar.hidden = false;
  } else {
    bar.hidden = true;
  }
}
function renderResultMetrics(job) {
  const bar = $("result-metrics");
  bar.replaceChildren();
  const result = job.result;
  if (!result) {
    bar.hidden = true;
    return;
  }
  const chips = [];
  if (typeof result.ply_vertex_count === "number" && result.ply_vertex_count > 0) {
    chips.push(`${result.ply_vertex_count.toLocaleString("zh-CN")} 高斯点`);
  }
  const ply = result.files?.find((file) => file.name === "gaussians.ply");
  if (ply?.bytes) chips.push(`PLY ${formatBytes(ply.bytes)}`);
  const report = result.report;
  if (report?.registered_images && report?.input_images) {
    chips.push(`COLMAP ${report.registered_images}/${report.input_images}`);
  }
  const angle = report?.camera_direction_coverage?.max_pairwise_angle_degrees;
  if (typeof angle === "number") chips.push(`最大夹角 ${angle}°`);
  chips.push(job.quality === "high" ? "高清精训 · 7000 步" : "快速预设 · 3000 步");
  for (const label of chips) {
    const chip = document.createElement("span");
    chip.className = "metric-chip";
    chip.textContent = label;
    bar.append(chip);
  }
  bar.hidden = !chips.length;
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
    ? (job.quality === "high" ? "3D 模型已生成（高清精训版）" : "3D 模型已生成")
    : failed
      ? "这次生成未完成"
      : job.status === "CANCELLED"
        ? "已取消生成"
        : job.status === "CANCELLING"
          ? "正在取消生成"
          : job.status === "CONCEPT_READY"
            ? "参考图已就绪"
            : "正在生成 3D 模型";
  $("progress-message").textContent = ready
    ? job.viewSummary || "模型已通过产物校验。"
    : failed
      ? failureMessage(job)
      : job.status === "CONCEPT_READY"
        ? "可先检查下方参考图；确认满意后点击「确认参考图，继续生成 3D」，或修改描述重画。"
        : job.status === "CANCELLING"
          ? "正在停止后续步骤；尚未确认停止时，可再次取消。"
          : job.status === "CANCELLED"
            ? "可以继续聊天，准备好了再提出新的生成要求。"
            : job.connectionRetry > 0
              ? "进度连接暂时中断，正在恢复；无需重新生成。"
              : stages[job.status] || "正在处理，请稍候…";
  $("progress-message").hidden = false;
  renderJobPrompt(job);
  renderSteps(job);
  renderProgressDetail(job, done, failed);
  const appearanceNote = $("appearance-note");
  appearanceNote.hidden = job.review?.consistent !== false;
  appearanceNote.replaceChildren();
  if (!appearanceNote.hidden) {
    const reasonText = job.review.reason || "部分视图的外观可能有差异。";
    const textSpan = document.createElement("span");
    textSpan.className = "appearance-note-text";
    textSpan.textContent = "外观一致性提示：" + reasonText;
    appearanceNote.append(textSpan);

    const { flagged: viewFlagged, anomalyRanges } = analyzeViewDiagnostics(job);
    const views = Array.isArray(job.viewAssets) ? job.viewAssets : [];
    if (anomalyRanges && anomalyRanges.length > 0) {
      const actionsSpan = document.createElement("span");
      actionsSpan.className = "appearance-note-actions";
      for (const range of anomalyRanges) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "text-button appearance-view-btn";
        btn.textContent = `查看异常画面（${range.label}）`;
        btn.title = `定位至 ${range.label}（${range.note}）`;
        btn.addEventListener("click", () => {
          const drawer = $("assets-drawer");
          if (drawer) drawer.open = true;
          const targetIndex = lightboxItems.findIndex(
            (item) => !item.isReference && item.viewIndex === range.startIndex
          );
          if (targetIndex >= 0) {
            openLightbox(targetIndex);
          } else {
            const thumb = $(`asset-thumb-view-${range.startIndex}`);
            if (thumb) {
              thumb.scrollIntoView({ behavior: "smooth", block: "nearest" });
              thumb.focus();
            }
          }
        });
        actionsSpan.append(btn);
      }
      appearanceNote.append(actionsSpan);
    } else if (viewFlagged.size > 0) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "text-button appearance-view-btn";
      btn.textContent = "查看异常画面";
      btn.addEventListener("click", () => {
        const drawer = $("assets-drawer");
        if (drawer) drawer.open = true;
        const firstIdx = [...viewFlagged].sort((a, b) => a - b)[0];
        const targetIndex = lightboxItems.findIndex(
          (item) => !item.isReference && item.viewIndex === firstIdx
        );
        if (targetIndex >= 0) {
          openLightbox(targetIndex);
        }
      });
      appearanceNote.append(btn);
    } else if (!views.length) {
      const hintSpan = document.createElement("span");
      hintSpan.className = "appearance-note-hint";
      hintSpan.textContent = "（该作品未保留候选视图文件，可按提示核对模型相应角度）";
      appearanceNote.append(hintSpan);
    }
  }
  $("cancel-button").hidden = done;
  $("cancel-button").textContent =
    job.status === "CANCELLING" ? "再次取消" : "取消生成";
  renderJobActions(job, done, failed, ready);
  renderAssets(job, failed);

  const viewerUrl = ready ? safeLocalUrl(job.result?.viewer_url) : null;
  const files = ready && Array.isArray(job.result?.files) ? job.result.files : [];
  $("result").hidden = !ready;
  renderResultMetrics(job);
  $("viewer").hidden = !viewerUrl;
  if (viewerUrl && $("viewer").src !== viewerUrl) $("viewer").src = viewerUrl;
  if (!viewerUrl) $("viewer").removeAttribute("src");
  $("result-actions").replaceChildren();
  for (const file of files) {
    if (file?.url) addLink(artifactLabel(file), file.url, artifactDownloadFilename(file, job));
  }
  if (viewerUrl) addLink("打开完整预览", viewerUrl);
  $("result").querySelector("p").textContent = viewerUrl
    ? "拖动旋转、滚动缩放；若需清理漂浮噪点或调整朝向，可下载 PLY 进 SuperSplat 精修。"
    : "预览暂不可用，可下载模型文件查看。";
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
  if (conversationId !== cid) {
    savePromptDraft(sessionStorage, conversationId, $("prompt").value);
    conversationId = cid;
    $("prompt").value = readPromptDraft(sessionStorage, cid);
  }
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
function openDrawer(name) {
  const panels = [
    ["health", "health-popover", "health-pill"],
    ["jobs", "jobs-panel", "jobs-button"],
    ["memory", "memory-panel", "memory-button"],
  ];
  for (const [id, panelId, btnId] of panels) {
    const active = id === name;
    $(panelId).hidden = !active;
    $(btnId).setAttribute("aria-expanded", String(active));
  }
  if (name === "memory") renderMemories();
  if (name === "jobs") renderJobs();
}
function resetConversation() {
  if (pendingChat) {
    showError("当前有一条未确认消息，请先点击「重试原消息」或「放弃未确认消息」。");
    updateControls();
    return;
  }
  savePromptDraft(sessionStorage, conversationId, $("prompt").value);
  openDrawer(null);
  events?.close();
  events = null;
  stopTurnWatch();
  conversationId = null;
  $("prompt").value = readPromptDraft(sessionStorage, null);
  turns = [];
  pendingTurn = null;
  current = null;
  lastAssetRenderKey = "";
  lightboxItems = [];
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
    let detail = "";
    if (!hasChatKey) {
      pill.dataset.level = "error";
      pill.textContent = "需配置 API Key";
      detail = "未配置 ZHIPU_API_KEY，请在本地 .env 填写后重启服务。即使未配置密钥，若已启动本地 web-scan，仍可直接上传 12 张实拍图或环绕视频重建 3D。";
    } else if (!creativeReady) {
      pill.dataset.level = "warn";
      pill.textContent = "生图未就绪";
      detail = "当前可正常聊天，但 Creative MCP 生图配置未完成，请检查 .env 中的生图配置并重启服务。";
    } else if (!webscanReady) {
      pill.dataset.level = "warn";
      pill.textContent = "仅可聊天";
      detail = data.webscan?.message || "未检测到本地 web-scan 或 Brush，当前可正常聊天与生成参考图，暂无法执行本地 3D 重建。";
    } else {
      pill.dataset.level = "ready";
      pill.textContent = "服务就绪";
      detail = `文本模型：${data.decision_model || "默认"} · 生图：${data.creative?.image_model || "默认"} · 本地 web-scan 与 Brush 已就绪。`;
    }
    pill.title = detail;
    $("health-detail").textContent = detail;
    pill.hidden = false;
  } catch {
    pill.hidden = true;
  }
}
async function renderJobs() {
  const list = $("jobs-list");
  list.replaceChildren();
  const loading = document.createElement("p");
  loading.className = "memory-empty";
  loading.textContent = "正在读取作品列表…";
  list.append(loading);
  try {
    const items = await api("/jobs");
    list.replaceChildren();
    if (!items.length) {
      const empty = document.createElement("p");
      empty.className = "memory-empty";
      empty.textContent = "还没有历史作品，先在左侧聊聊设计或上传参考图/视频开始创作吧。";
      list.append(empty);
      return;
    }
    for (const job of items) {
      const card = document.createElement("div");
      card.className = "job-card";
      if (current?.id === job.id) card.dataset.active = "true";
      const thumbUrl = safeAssetUrl(job.referenceAssets?.[0]?.url) || safeAssetUrl(job.viewAssets?.[0]?.url);
      if (thumbUrl) {
        const img = document.createElement("img");
        img.className = "job-card-thumb";
        img.src = thumbUrl;
        img.alt = job.spec?.title || "作品缩略图";
        img.loading = "lazy";
        card.append(img);
      } else {
        const ph = document.createElement("div");
        ph.className = "job-card-placeholder";
        ph.textContent = "3D";
        card.append(ph);
      }
      const meta = document.createElement("div");
      meta.className = "job-card-meta";
      const title = document.createElement("div");
      title.className = "job-card-title";
      title.textContent = job.spec?.title || job.prompt || "未命名作品";
      const sub = document.createElement("div");
      sub.className = "job-card-sub";
      const badge = document.createElement("span");
      badge.className = "job-badge";
      badge.textContent = jobStatusLabel(job.status);
      badge.dataset.tone = job.status === "READY"
        ? "done"
        : ["FAILED", "NEEDS_REVIEW"].includes(job.status)
          ? "error"
          : terminal.has(job.status)
            ? ""
            : "running";
      sub.append(badge);
      if (job.quality === "high") {
        const q = document.createElement("span");
        q.textContent = "高清版";
        sub.append(q);
      }
      if (job.status === "READY" && job.result?.ply_vertex_count) {
        const pts = document.createElement("span");
        pts.textContent = `${job.result.ply_vertex_count.toLocaleString("zh-CN")} 点`;
        sub.append(pts);
      }
      meta.append(title, sub);
      const actions = document.createElement("div");
      actions.className = "job-card-actions";
      const viewBtn = document.createElement("button");
      viewBtn.type = "button";
      viewBtn.className = "text-button";
      viewBtn.textContent = "查看";
      viewBtn.addEventListener("click", () => {
        window.history.replaceState(null, "", `?job=${job.id}`);
        openJob(job);
        openDrawer(null);
      });
      const remixBtn = document.createElement("button");
      remixBtn.type = "button";
      remixBtn.className = "text-button";
      remixBtn.textContent = "迭代";
      remixBtn.addEventListener("click", () => {
        $("prompt").value = job.prompt || "";
        savePromptDraft(sessionStorage, conversationId, $("prompt").value);
        showError("");
        openDrawer(null);
        $("prompt").focus();
      });
      actions.append(viewBtn, remixBtn);
      card.append(meta, actions);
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

$("health-pill").addEventListener("click", () => openDrawer($("health-popover").hidden ? "health" : null));
$("health-close").addEventListener("click", () => openDrawer(null));
$("jobs-button").addEventListener("click", () => openDrawer($("jobs-panel").hidden ? "jobs" : null));
$("jobs-close").addEventListener("click", () => openDrawer(null));
$("memory-button").addEventListener("click", () => openDrawer($("memory-panel").hidden ? "memory" : null));
$("memory-close").addEventListener("click", () => openDrawer(null));
$("new-chat-button").addEventListener("click", resetConversation);
$("draft-first").addEventListener("change", updateControls);
$("lightbox-close").addEventListener("click", closeLightbox);
$("lightbox-prev").addEventListener("click", () => openLightbox(lightboxIndex - 1));
$("lightbox-next").addEventListener("click", () => openLightbox(lightboxIndex + 1));
$("lightbox-compare").addEventListener("click", () => {
  lightboxCompare = !lightboxCompare;
  renderLightbox();
});
$("asset-lightbox").addEventListener("click", (event) => {
  if (event.target === $("asset-lightbox")) closeLightbox();
});
document.addEventListener("keydown", (event) => {
  if (!$("asset-lightbox").hidden) {
    if (event.key === "Escape") closeLightbox();
    else if (event.key === "ArrowLeft") openLightbox(lightboxIndex - 1);
    else if (event.key === "ArrowRight") openLightbox(lightboxIndex + 1);
    return;
  }
  if (event.key === "Escape") openDrawer(null);
});
$("upload-reference-button").addEventListener("click", () => {
  if ($("upload-reference-button").disabled) return;
  $("reference-file-input").value = "";
  $("reference-file-input").click();
});
$("upload-capture-button").addEventListener("click", () => {
  if ($("upload-capture-button").disabled) return;
  $("capture-file-input").value = "";
  $("capture-file-input").click();
});
$("reference-file-input").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file || submitting || restoring || pendingTurn) return;
  showError("");
  submitting = true;
  updateControls();
  try {
    const form = new FormData();
    form.append("file", file);
    form.append("prompt", $("prompt").value.trim() || file.name.replace(/\.[^.]+$/, "") || "用户上传的参考图物件");
    form.append("mode", $("draft-first").checked ? "CONCEPT" : "THREE_D");
    const job = await api("/uploads/reference", {
      method: "POST",
      headers: { "Idempotency-Key": crypto.randomUUID() },
      body: form,
    });
    if (!conversationId) window.history.replaceState(null, "", `?job=${job.id}`);
    openJob(job);
  } catch (error) {
    showError(error.message);
  } finally {
    submitting = false;
    updateControls();
  }
});
$("capture-file-input").addEventListener("change", async (event) => {
  const files = Array.from(event.target.files || []);
  if (!files.length || submitting || restoring || pendingTurn) return;
  if (files.length !== 1 && files.length !== 12) {
    showError(`已选择 ${files.length} 个文件；请选择 1 段 MP4/MOV 环绕视频，或恰好 12 张不同角度的照片。`);
    return;
  }
  showError("");
  submitting = true;
  updateControls();
  try {
    const form = new FormData();
    for (const file of files) form.append("files", file);
    form.append("prompt", $("prompt").value.trim() || "用户上传的本地实拍物件");
    form.append("quality", "fast");
    const job = await api("/uploads/capture", {
      method: "POST",
      headers: { "Idempotency-Key": crypto.randomUUID() },
      body: form,
    });
    if (!conversationId) window.history.replaceState(null, "", `?job=${job.id}`);
    openJob(job);
  } catch (error) {
    showError(error.message);
  } finally {
    submitting = false;
    updateControls();
  }
});
$("starter-chips").addEventListener("click", (event) => {
  const chip = event.target.closest("button[data-prompt]");
  if (!chip || $("prompt").readOnly) return;
  $("prompt").value = chip.dataset.prompt;
  savePromptDraft(sessionStorage, conversationId, $("prompt").value);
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
    $("draft-first").checked = false;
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
  savePromptDraft(sessionStorage, conversationId, $("prompt").value);
  $("prompt").setCustomValidity("");
  showError("");
  updatePromptFeedback(false);
});
const macKeyboard = /Mac|iPhone|iPad/.test(navigator.platform);
$("shortcut").textContent = macKeyboard ? "⌘ + Enter" : "Ctrl + Enter";
$("prompt").addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.isComposing || event.keyCode === 229 || event.repeat) {
    const isModifier = event.ctrlKey || event.metaKey || event.altKey;
    const isNavOrControl = ["Backspace", "Delete", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Tab", "Escape"].includes(event.key);
    if (!isModifier && !isNavOrControl && event.key && event.key.length === 1 && $("prompt").value.length >= 2000) {
      updatePromptFeedback(true);
    }
    return;
  }
  if ((event.metaKey || event.ctrlKey) && !$("create-button").disabled) {
    event.preventDefault();
    $("create-form").requestSubmit();
  }
});
$("prompt").addEventListener("beforeinput", (event) => {
  if (event.inputType && !event.inputType.startsWith("delete") && $("prompt").value.length >= 2000) {
    updatePromptFeedback(true);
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
  if ($("draft-first").checked) {
    if (message.length < 2) {
      $("prompt").setCustomValidity("请提供至少 2 字的物件描述。");
      $("prompt").reportValidity();
      return;
    }
    showError("");
    submitting = true;
    updateControls();
    try {
      const job = await api("/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Idempotency-Key": crypto.randomUUID() },
        body: JSON.stringify({ prompt: message, mode: "CONCEPT" }),
      });
      clearPromptDraft(sessionStorage, conversationId);
      $("prompt").value = "";
      if (!conversationId) window.history.replaceState(null, "", `?job=${job.id}`);
      openJob(job);
    } catch (error) {
      showError(error.message);
    } finally {
      submitting = false;
      updateControls();
    }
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
    clearPromptDraft(sessionStorage, conversationId);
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
    if (!pendingChat && !$("prompt").value) {
      $("prompt").value = readPromptDraft(sessionStorage, conversationId);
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
