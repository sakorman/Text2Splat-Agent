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
