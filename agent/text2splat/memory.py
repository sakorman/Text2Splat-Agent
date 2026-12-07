"""Local, source-attributed preferences and task episodes; no model or embeddings."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import sqlite3

from .store import now, valid_id

STOP = {"一个", "生成", "模型", "测试", "物件", "希望", "想要", "请帮", "创建", "任务", "这个",
        "记住", "我的", "偏好", "喜欢", "以后",
        "the", "a", "an", "create", "generate", "model", "please", "test", "remember", "that", "i", "prefer", "like"}
VERIFICATION_VERSION = 2


def verified_receipt(job):
    """Check saved header-check evidence, not present file availability or geometry."""
    result = job.get("result")
    if job.get("mode") != "THREE_D" or not isinstance(result, dict):
        return False
    for saved, receipt in (("reconstructionId", "job_id"), ("sessionId", "session_id")):
        try:
            identifier = valid_id(job.get(saved))
        except ValueError:
            return False
        if result.get(receipt) != identifier:
            return False
    return artifact_error(result) is None


def artifact_error(result):
    count = result.get("ply_vertex_count")
    if type(count) is not int or count <= 0:
        return "缺少 Gaussian PLY 文件结构校验结果，请检查 Web-scan MCP 版本"
    files = result.get("files")
    if not isinstance(files, list) or not all(isinstance(f, dict) for f in files):
        return "Gaussian PLY 产物清单格式无效"
    models = [f for f in files if f.get("name") == "gaussians.ply"]
    if len(models) != 1:
        return "产物清单需要唯一的 Gaussian PLY 文件"
    size, url = models[0].get("bytes"), models[0].get("url")
    if type(size) is not int or size <= 0 or not isinstance(url, str) or not url.strip():
        return "缺少有效的 Gaussian PLY 产物"
    return None


def public_job(job):
    if job is None:
        return None
    result = job.copy()
    result.pop("viewSummary", None)
    if job.get("status") == "READY":
        if not verified_receipt(job):
            result.pop("result", None)
            result.update(status="NEEDS_REVIEW", message="存档中的 3D 产物凭据不完整或不匹配，请核对重建结果。")
        elif summary := camera_summary(job["result"].get("report")):
            result["viewSummary"] = summary
    return result


def camera_summary(report):
    if not isinstance(report, dict) or report.get("pose_source") != "COLMAP":
        return None
    total, registered = report.get("input_images"), report.get("registered_images")
    if type(total) is not int or type(registered) is not int or not 0 < registered <= total:
        return None
    summary = f"已定位 {registered}/{total} 张视图。"
    coverage = report.get("camera_direction_coverage")
    if not isinstance(coverage, dict):
        return summary
    angle = coverage.get("max_pairwise_angle_degrees")
    if (coverage.get("method") != "forward_direction_pairwise_angles" or coverage.get("units") != "degrees"
            or type(coverage.get("registered_views")) is not int or coverage["registered_views"] != registered
            or registered < 2 or type(angle) not in (int, float) or not 0 <= angle <= 180):
        return summary
    summary += f"相机朝向的最大夹角为 {angle:g}°。"
    if coverage.get("narrow_coverage") is True:
        summary += "拍摄方向集中，转到其他角度时细节可能缺失。"
    return summary


def readable_item(item):
    # Older rows inferred verification from a filename alone. Keep the archive
    # intact, but do not repeat that claim until reindexing checks its source.
    if (item.get("kind") == "episode" and item.get("verification_version") != VERIFICATION_VERSION
            and (item.get("artifact_verified") or item.get("outcome") == "verified_3d")):
        return {**item, "artifact_verified": False, "outcome": "unverified_3d"}
    return item


def terms(text):
    words = set(re.findall(r"[a-z0-9]+", text.casefold()))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(run[i:i + 2] for i in range(len(run) - 1))
    return words - STOP


def clipped(value, size):
    return value[:size] if isinstance(value, str) else ""


class MemoryStore:
    def __init__(self, directory):
        self.path = Path(directory) / "memory.sqlite3"

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=1)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, kind TEXT NOT NULL, "
                       "payload TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS forgotten (id TEXT PRIMARY KEY)")
            db.execute("CREATE INDEX IF NOT EXISTS memory_kind_date ON memories(kind, updated_at DESC)")
            with db:
                yield db
        finally:
            db.close()

    def list(self, limit=50, offset=0):
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("记忆分页参数无效")
        with self.connection() as db:
            return [readable_item(json.loads(r[0])) for r in db.execute(
                "SELECT payload FROM memories ORDER BY updated_at DESC, id LIMIT ? OFFSET ?", (limit, offset))]

    def set_preference(self, key, value, *, source_job_id=None, evidence=None, source_turn_id=None):
        if not re.fullmatch(r"[a-z0-9_-]{1,64}", key):
            raise ValueError("偏好名称只能包含小写字母、数字、下划线和短横线")
        if not isinstance(value, str) or not 2 <= len(value.strip()) <= 200:
            raise ValueError("偏好内容应为 2–200 字")
        if source_job_id is not None:
            valid_id(source_job_id)
        if source_turn_id is not None:
            valid_id(source_turn_id)
        stamp, mid = now(), "pref:" + key
        item = dict(id=mid, kind="preference", value=value.strip(), source="user_explicit",
                    source_job_id=source_job_id, source_turn_id=source_turn_id, evidence=evidence, updated_at=stamp)
        with self.connection() as db:
            # An explicit new user update is allowed to restore a deleted preference.
            db.execute("DELETE FROM forgotten WHERE id=?", (mid,))
            db.execute("INSERT INTO memories VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                       "payload=excluded.payload, updated_at=excluded.updated_at",
                       (mid, "preference", json.dumps(item, ensure_ascii=False), stamp, stamp))
        return item

    def capture_explicit_preference(self, prompt, job_id=None, *, turn_id=None):
        # Auto-capture only a complete leading request. Later lines may be quoted
        # examples or code, even when they contain a syntactically valid command.
        lines = prompt.strip().splitlines()
        if not lines:
            return None
        patterns = [r"(?:请)?记住(?:我的偏好[：:]\s*|我(?:喜欢|偏好)\s*)([^。！？.!?]{2,200})[。！.!]?",
                    r"remember (?:that )?I (?:prefer|like) ([^。！？.!?]{2,200})[。！.!]?"]
        for pattern in patterns:
            match = re.fullmatch(pattern, lines[0].strip(), re.IGNORECASE)
            if match and len(match[1].strip()) >= 2:
                return self.set_preference("explicit-description", match[1], source_job_id=job_id,
                                           source_turn_id=turn_id, evidence=match[0].strip())
        return None

    def record_job(self, job):
        status = job.get("status")
        if status not in {"READY", "CONCEPT_READY", "NEEDS_REVIEW", "FAILED"}:
            return False
        # Exclude startup/configuration failures and model-only stops without generation evidence.
        if not job.get("referenceSetId") and not job.get("agentFailure"):
            return False
        jid = valid_id(job["id"])
        verified = status == "READY" and verified_receipt(job)
        if status == "READY" and not verified:
            return False
        outcome = "verified_3d" if verified else "concept_only" if status == "CONCEPT_READY" else status.lower()
        review = job.get("review") or {}
        item = dict(id="episode:" + jid, kind="episode", source="task_record", source_job_id=jid,
                    description=clipped(job.get("prompt"), 2000), mode=job.get("mode"), outcome=outcome,
                    title=clipped((job.get("spec") or {}).get("title"), 80),
                    review=clipped(review.get("reason"), 300),
                    failure=clipped((job.get("agentFailure") or {}).get("message"), 400),
                    artifact_verified=verified, verification_version=VERIFICATION_VERSION,
                    updated_at=job.get("updatedAt") or now())
        with self.connection() as db:
            cursor = db.execute("INSERT INTO memories SELECT ?,?,?,?,? "
                                "WHERE NOT EXISTS (SELECT 1 FROM forgotten WHERE id=?) "
                                "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at "
                                "WHERE json_extract(memories.payload,'$.verification_version') IS NOT ?",
                                (item["id"], "episode", json.dumps(item, ensure_ascii=False),
                                 item["updated_at"], item["updated_at"], item["id"], VERIFICATION_VERSION))
        return cursor.rowcount == 1

    def recall(self, prompt, exclude_job_id=None):
        with self.connection() as db:
            preferences = [json.loads(r[0]) for r in db.execute(
                "SELECT payload FROM memories WHERE kind='preference' ORDER BY updated_at DESC, id LIMIT 4")]
            episodes = [readable_item(json.loads(r[0])) for r in db.execute(
                "SELECT payload FROM memories WHERE kind='episode' ORDER BY updated_at DESC, id LIMIT 300")]
        query, ranked = terms(prompt), []
        for episode in episodes:
            if episode["source_job_id"] == exclude_job_id:
                continue
            words = terms(episode["description"] + " " + episode["title"])
            overlap = query & words
            if overlap:
                score = len(overlap) / math.sqrt(max(1, len(query) * len(words)))
                ranked.append((score, episode["updated_at"], episode))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        # Do not send artifact URLs, foreign task state or complete histories to the model.
        recalled = [{k: p[k] for k in ("id", "kind", "value", "source", "updated_at")} for p in preferences]
        for _, _, e in ranked[:3]:
            recalled.append({**{k: e[k] for k in ("id", "kind", "source_job_id", "outcome", "artifact_verified", "updated_at")},
                             "description": e["description"][:240], "title": e["title"],
                             "review": e["review"][:160], "failure": e["failure"][:200]})
        return recalled

    def forget(self, mid=None):
        if mid is not None and not re.fullmatch(r"(?:pref:[a-z0-9_-]{1,64}|episode:[a-f0-9]{32})", mid):
            raise ValueError("记忆 ID 无效")
        with self.connection() as db:
            if mid is None:
                db.execute("INSERT OR IGNORE INTO forgotten SELECT id FROM memories")
                count = db.execute("DELETE FROM memories").rowcount
            else:
                db.execute("INSERT OR IGNORE INTO forgotten VALUES (?)", (mid,))
                count = db.execute("DELETE FROM memories WHERE id=?", (mid,)).rowcount
        return count
