from contextlib import closing, contextmanager
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import time
import uuid

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 24_000_000
MAX_IMAGE_BYTES = 16 * 1024 * 1024
TERMINAL = {"succeeded", "failed", "cancelled", "needs_review"}


def valid_id(value: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("无效资源 ID")
    return value


def require_pixel_variation(image, label):
    if all(low == high for low, high in image.getextrema()):
        raise ValueError(f"{label}整张为纯色，缺少可见的物件细节。请重新生成。")


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.assets = root / "assets"
        self.assets.mkdir(parents=True, exist_ok=True)
        self.database = root / "mcp.sqlite3"
        with self.transaction() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, request_key TEXT UNIQUE, kind TEXT,
                    payload TEXT, state TEXT, created REAL);
                CREATE TABLE IF NOT EXISTS links (key TEXT PRIMARY KEY, value TEXT);
            """)

    def connect(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def transaction(self):
        # SQLite's context manager ends the transaction but leaves the connection open.
        with closing(self.connect()) as db, db:
            yield db

    def submit(self, key, kind, payload):
        if not isinstance(key, str) or not 1 <= len(key) <= 160:
            raise ValueError("无效请求标识")
        encoded = json.dumps(payload, sort_keys=True)
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE request_key=?", (key,)).fetchone()
            if row:
                if row["kind"] != kind or row["payload"] != encoded:
                    raise ValueError("同一请求标识不能用于不同内容")
                return json.loads(row["state"])
            active = db.execute("SELECT COUNT(*) FROM jobs WHERE json_extract(state,'$.status') IN ('queued','running')").fetchone()[0]
            if active >= 32:
                raise ValueError("生成队列已满，请稍后再试")
            jid = uuid.uuid4().hex
            state = dict(id=jid, status="queued", stage="queued", message="等待生成", assets=[])
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?)", (jid, key, kind, encoded, json.dumps(state), time.time()))
            return state

    def get(self, jid):
        with self.transaction() as db:
            row = db.execute("SELECT state FROM jobs WHERE id=?", (valid_id(jid),)).fetchone()
        if row is None:
            raise ValueError("任务不存在")
        return json.loads(row[0])

    def by_request(self, request_id):
        with self.transaction() as db:
            row = db.execute("SELECT state FROM jobs WHERE request_key=?", (request_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def update(self, jid, **fields):
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM jobs WHERE id=?", (valid_id(jid),)).fetchone()
            if row is None:
                raise ValueError("任务不存在")
            state = json.loads(row[0])
            if state["status"] in TERMINAL:
                return state
            state.update(fields)
            db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(state, ensure_ascii=False), jid))
            return state

    def recover(self):
        with self.transaction() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM jobs WHERE json_extract(state,'$.status') IN ('queued','running')")]
        for jid in ids:
            self.update(jid, status="failed", stage="interrupted", message="服务重启，生成已中断。请创建新版本；不会自动重发模型请求。")

    def claim(self):
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE json_extract(state,'$.status')='queued' ORDER BY created LIMIT 1").fetchone()
            if not row:
                return None
            state = json.loads(row["state"])
            state.update(status="running")
            db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(state), row["id"]))
            return row["id"], row["kind"], json.loads(row["payload"])

    def link(self, key, value=None):
        with self.transaction() as db:
            if value is not None:
                db.execute("INSERT OR REPLACE INTO links VALUES(?,?)", (key, json.dumps(value)))
                return value
            row = db.execute("SELECT value FROM links WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def directory(self, asset_id):
        return self.assets / valid_id(asset_id)

    def save_orbit_source(self, jid, raw, total, selected):
        directory = self.directory(jid)
        directory.mkdir(exist_ok=True)
        target = directory / "orbit.mp4"
        temp = directory / "orbit.mp4.tmp"
        try:
            temp.write_bytes(raw)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
        self.update(jid, orbit_source={
            "name": target.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
            "decoded_frames": total, "selected_indices": selected,
        })

    def manifest(self, asset_id):
        try:
            return json.loads((self.directory(asset_id) / "manifest.json").read_text())
        except FileNotFoundError:
            raise ValueError("图片集合不存在或尚未完成") from None

    def save_manifest(self, asset_id, data):
        directory = self.directory(asset_id)
        directory.mkdir(exist_ok=True)
        temp = directory / "manifest.tmp"
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        temp.replace(directory / "manifest.json")

    def read_saved_image(self, asset_id, index, asset, *, label=None):
        """Read a bounded PNG snapshot matching its saved manifest entry."""
        name = f"{index:02d}.png"
        label = label or f"第 {index + 1} 张候选视图"
        if not isinstance(asset, dict) or asset.get("name") != name:
            raise ValueError(f"{label}的清单格式错误，未开始重建")
        expected = asset.get("file_sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError(f"{label}缺少有效的文件摘要，未开始重建")
        try:
            with (self.directory(asset_id) / name).open("rb") as stream:
                raw = stream.read(MAX_IMAGE_BYTES + 1)
        except OSError:
            raise ValueError(f"{label}无法读取，未开始重建") from None
        if not raw or len(raw) > MAX_IMAGE_BYTES or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{label}与生成时保存的文件不一致，未开始重建")
        # Previously accepted PNGs can match both receipts and still be blank.
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG" or image.mode != "RGB" or max(image.size) > 2048:
                raise ValueError(f"{label}与保存的图片格式不符")
            # Older RGB PNGs may retain a transparency key. Their recorded digest
            # is tied to the original bytes, so compositing on read would invalidate it.
            if image.has_transparency_data and image.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                raise ValueError(f"{label}含有旧版未合成的透明像素，请重新生成。")
            require_pixel_variation(image, label)
        return raw

    def save_image(self, asset_id, index, raw, *, label="生成图片"):
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("图片为空或超过 16 MB")
        with Image.open(io.BytesIO(raw)) as source:
            if source.width * source.height > 24_000_000 or min(source.size) < 512:
                raise ValueError("生成图片尺寸不符合要求")
            oriented = ImageOps.exif_transpose(source)
            if source.format == "PNG" and oriented.mode in ("I;16", "I", "I;16B", "I;16L", "I;16N"):
                # Map unsigned 16-bit grayscale to 8-bit range to preserve brightness gradations.
                oriented = oriented.convert("I").point(lambda value: (value + 128) / 257)
            if oriented.has_transparency_data:
                rgba = oriented.convert("RGBA")
                image = Image.new("RGB", rgba.size, (128, 128, 128))
                image.paste(rgba, mask=rgba.getchannel("A"))
            else:
                image = oriented.convert("RGB")
            image.thumbnail((2048, 2048))
            require_pixel_variation(image, label)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            directory = self.directory(asset_id)
            directory.mkdir(exist_ok=True)
            name = f"{index:02d}.png"
            encoded = io.BytesIO()
            image.save(encoded, "PNG")
            png = encoded.getvalue()
            (directory / name).write_bytes(png)
        return dict(name=name, sha256=digest, file_sha256=hashlib.sha256(png).hexdigest(),
                    url=f"/api/graphics/assets/{asset_id}/{name}")

    def _reserve_upload(self, key: str, kind: str, payload: dict):
        encoded = json.dumps(payload, sort_keys=True)
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE request_key=?", (key,)).fetchone()
            if row:
                if row["kind"] != kind or row["payload"] != encoded:
                    raise ValueError("同一请求标识不能用于不同内容")
                return json.loads(row["state"]), False
            jid = uuid.uuid4().hex
            state = dict(id=jid, status="running", stage="upload", message="正在校验上传内容", assets=[])
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?)", (jid, key, kind, encoded, json.dumps(state), time.time()))
            return state, True

    def import_reference_upload(self, request_key: str, raw: bytes, prompt: str) -> dict:
        """Persist a validated user-uploaded reference image as a verified asset set."""
        if not isinstance(request_key, str) or not 1 <= len(request_key) <= 160:
            raise ValueError("无效请求标识")
        title = (prompt.strip() or "用户上传参考图")[:30]
        spec = {"title": title, "object_prompt": (prompt.strip() or "用户上传的静态物件")[:1800]}
        payload = {"prompt": spec["object_prompt"], "source": "user_upload"}
        job, created = self._reserve_upload("upload-ref:" + request_key, "reference", payload)
        if not created:
            if job["status"] != "succeeded":
                raise ValueError(job.get("message") or "上次上传未通过校验，请使用新的请求重试")
            return job
        jid = job["id"]
        try:
            asset = self.save_image(jid, 0, raw, label="上传参考图")
            manifest = {"kind": "reference", "spec": spec, "assets": [asset], "provider": "user_upload"}
            self.save_manifest(jid, manifest)
            return self.update(jid, status="succeeded", stage="complete", message="参考图已上传",
                               asset_set_id=jid, assets=[asset], spec=spec)
        except OSError:
            message = "无法解析上传的参考图，请提供 PNG / JPEG / WebP 图片（边长不小于 512px）"
            self.update(jid, status="failed", stage="reference", message=message)
            raise ValueError(message) from None
        except Exception as exc:
            self.update(jid, status="failed", stage="reference", message=str(exc)[:400] or "上传参考图校验未通过")
            raise

    def import_capture_upload(self, request_key: str, frames: list[bytes], prompt: str,
                              *, source_kind: str = "user_upload_images") -> dict:
        """Persist 12 validated, unique user-uploaded frames (photos or orbit video) for local reconstruction."""
        if not isinstance(request_key, str) or not 1 <= len(request_key) <= 160:
            raise ValueError("无效请求标识")
        if len(frames) != 12:
            raise ValueError("本地重建上传需要恰好 12 张视图（或包含至少 12 帧的环绕视频）")
        title = (prompt.strip() or "本地实拍物件")[:30]
        spec = {"title": title, "object_prompt": (prompt.strip() or "用户本地上传的多视角实拍物件")[:1800]}
        payload = {"prompt": spec["object_prompt"], "source": source_kind, "count": 12}
        job, created = self._reserve_upload("upload-capture:" + request_key, "multiview", payload)
        if not created:
            if job["status"] != "succeeded":
                raise ValueError(job.get("message") or "上次上传未通过校验，请使用新的请求重试")
            return job
        jid = job["id"]
        assets, seen = [], {}
        try:
            for index, raw in enumerate(frames):
                asset = self.save_image(jid, index, raw, label=f"第 {index + 1} 张上传视图")
                digest = asset["sha256"]
                if digest in seen:
                    raise ValueError(f"第 {index + 1} 张视图与第 {seen[digest] + 1} 张完全重复，请提供不同角度的画面")
                seen[digest] = index
                assets.append(asset)
            review = {"consistent": True, "reason": "用户本地上传的实拍视图", "scope": "user_upload"}
            manifest = {
                "kind": "multiview", "spec": spec, "assets": assets, "review": review,
                "provider": "user_upload", "geometry_verified": False,
                "reference_conditioned": True, "view_source": source_kind,
            }
            self.save_manifest(jid, manifest)
            return self.update(jid, status="succeeded", stage="complete", message="本地视图已校验",
                               asset_set_id=jid, assets=assets, spec=spec, review=review)
        except OSError:
            message = "无法解析上传的图片文件，请提供清晰的 PNG / JPEG / WebP 图片（边长不小于 512px）"
            self.update(jid, status="failed", stage="multiview", message=message)
            raise ValueError(message) from None
        except Exception as exc:
            self.update(jid, status="failed", stage="multiview", message=str(exc)[:400] or "上传视图校验未通过")
            raise
