// Pure formatting & diagnostic helpers shared by the studio UI and Node tests.

export function formatBytes(bytes) {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function artifactLabel(file) {
  const size = formatBytes(file?.bytes);
  const suffix = size ? `（${size}）` : "";
  switch (file?.name) {
    case "gaussians.ply":
      return `下载 3DGS 模型（PLY）${suffix}`;
    case "preview.splat":
      return `下载 SPLAT${suffix}`;
    case "cameras.json":
      return `相机参数${suffix}`;
    case "report.json":
      return `重建报告${suffix}`;
    default:
      return file?.name ? `${file.name}${suffix}` : "下载文件";
  }
}

export function artifactDownloadFilename(file, job) {
  const rawTitle = job?.spec?.title || job?.title || job?.prompt || "";
  const sanitized = String(rawTitle).replace(/[\\/:*?"<>|\r\n]+/g, "").trim().slice(0, 24) || "model";
  const version = job?.version != null
    ? String(job.version).padStart(2, "0")
    : job?.iteration != null
      ? String(job.iteration).padStart(2, "0")
      : typeof job?.id === "string" && job.id.length >= 6
        ? job.id.slice(0, 6)
        : "01";
  switch (file?.name) {
    case "gaussians.ply":
      return `${sanitized}-${version}.ply`;
    case "preview.splat":
      return `${sanitized}-${version}.splat`;
    case "cameras.json":
      return `${sanitized}-${version}-cameras.json`;
    case "report.json":
      return `${sanitized}-${version}-report.json`;
    default:
      return file?.name || `${sanitized}-${version}.dat`;
  }
}

export function jobStatusLabel(status) {
  const map = {
    READY: "已完成",
    CONCEPT_READY: "参考图",
    NEEDS_REVIEW: "待复核",
    FAILED: "未完成",
    CANCELLED: "已取消",
    CANCELLING: "取消中",
    QUEUED: "排队中",
    PLANNING: "规划中",
    REFERENCE: "参考图中",
    MULTIVIEW: "多视角中",
    IMPORTING: "导入中",
    RECONSTRUCTING: "重建中",
    VALIDATING: "校验中",
  };
  return map[status] || status || "未知";
}

export function analyzeViewDiagnostics(job) {
  const flagged = new Set();
  const pairNotes = new Map();
  const anomalyRanges = [];
  const overlap = Array.isArray(job?.adjacentOverlap) ? job.adjacentOverlap : [];
  if (overlap.length) {
    overlap.forEach((pair, index) => {
      if (!pair || typeof pair !== "object") return;
      const leftIdx = index;
      const rightIdx = index + 1;
      const inliers = typeof pair.inliers === "number" ? pair.inliers : null;
      if (inliers === 0) {
        flagged.add(leftIdx);
        flagged.add(rightIdx);
        pairNotes.set(leftIdx, "与下帧 0 匹配");
        if (!pairNotes.has(rightIdx)) pairNotes.set(rightIdx, "与上帧 0 匹配");
      } else if (inliers !== null) {
        pairNotes.set(leftIdx, `邻帧 ${inliers} 点`);
      }
    });
  } else if (typeof job?.message === "string") {
    const matches = job.message.matchAll(/(\d+)\s*[–-]\s*(\d+)/g);
    for (const match of matches) {
      const a = Number(match[1]) - 1;
      const b = Number(match[2]) - 1;
      if (a >= 0 && b >= 0) {
        flagged.add(a);
        flagged.add(b);
        pairNotes.set(a, "相邻失配");
        pairNotes.set(b, "相邻失配");
      }
    }
  }

  const reviewReason = job?.review?.reason;
  if (typeof reviewReason === "string" && job?.review?.consistent === false) {
    const rangeRegex = /第?\s*(\d+)(?:\s*(?:至|到|–|-)\s*(\d+))?\s*格(?:[，,:：\s]*([^，。；;\n]+))?/g;
    for (const match of reviewReason.matchAll(rangeRegex)) {
      const startGrid = parseInt(match[1], 10);
      const endGrid = match[2] ? parseInt(match[2], 10) : startGrid;
      let desc = (match[3] || "").replace(/^(?:有|存在|出现)/, "").trim();
      if (!desc) desc = "外观异常";
      const start = Math.min(startGrid, endGrid);
      const end = Math.max(startGrid, endGrid);
      anomalyRanges.push({
        startGrid: start,
        endGrid: end,
        startIndex: start - 1,
        endIndex: end - 1,
        label: start === end ? `第 ${start} 格` : `第 ${start} 至 ${end} 格`,
        note: desc,
      });
      for (let g = start; g <= end; g++) {
        const idx = g - 1;
        if (idx >= 0) {
          flagged.add(idx);
          if (!pairNotes.has(idx) || pairNotes.get(idx) === "相邻失配") {
            pairNotes.set(idx, desc);
          }
        }
      }
    }
  }

  return { flagged, pairNotes, anomalyRanges };
}

export function buildDiagnosisPrompt(job) {
  const title = job?.spec?.title || (job?.prompt || "").slice(0, 30) || "当前物件";
  if (job?.status === "READY") {
    const summary = job.viewSummary ? `（${job.viewSummary}）` : "";
    return `刚才「${title}」已生成 3D 模型${summary}，请帮我分析视角覆盖和背面细节风险，并给出下一版改写描述的建议，先不要直接生成。`;
  }
  const reasons = [];
  if (job?.message) reasons.push(job.message);
  if (job?.review?.consistent === false && job.review.reason) reasons.push(`外观提示：${job.review.reason}`);
  const detail = reasons.length ? `。系统提示：${reasons.join("；")}` : "";
  return `刚才「${title}」生成未完成${detail}。请帮我诊断原因，并给出更利于多视角一致性和 COLMAP 重建的修改方案，先讨论不要直接生成。`;
}

export function buildRetryPrompt(job, conversationId = null) {
  if (job?.prompt) return job.prompt;
  if (conversationId) return "按原要求再试一次。";
  return "";
}

export const PROMPT_MAX_LENGTH = 2000;
export const PROMPT_WARN_THRESHOLD = 1800;

export function evaluatePromptLimit(length, attemptingMore = false, limit = PROMPT_MAX_LENGTH, threshold = PROMPT_WARN_THRESHOLD) {
  const current = typeof length === "number" && Number.isFinite(length) ? Math.max(0, Math.floor(length)) : 0;
  const isNearLimit = current >= threshold;
  const isAtLimit = current >= limit;

  let counterText = "";
  if (isNearLimit) {
    counterText = `${current.toLocaleString()} / ${limit.toLocaleString()}`;
  }

  let warningText = "";
  if (isAtLimit && attemptingMore) {
    warningText = `已达到 ${limit.toLocaleString()} 字符上限，后续键入未录入，请删减内容后继续编辑。`;
  } else if (isAtLimit) {
    warningText = `已达到 ${limit.toLocaleString()} 字符上限，请删减内容后继续编辑。`;
  }

  return {
    current,
    limit,
    isNearLimit,
    isAtLimit,
    counterText,
    warningText,
  };
}

