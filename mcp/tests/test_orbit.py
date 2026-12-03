import base64
import hashlib
import io
import json
import sqlite3

import av
import httpx
import pytest
from PIL import Image

from graphics_mcp.creative import Creative
from graphics_mcp.orbit import sample_orbit
from graphics_mcp.overlap import read_pairs
from graphics_mcp.providers import Providers
from graphics_mcp.settings import Settings
from graphics_mcp.store import Store


def clip(frames=24):
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=12)
        stream.width = stream.height = 64
        for n in range(frames):
            image = Image.new("RGB", (64, 64), (n * 10,) * 3)
            frame = av.VideoFrame.from_image(image)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return buf.getvalue()


@pytest.mark.parametrize("model", ["glm-4.7-flash", "glm-5.3-flash"])
def test_ordered_views_from_one_reference_conditioned_submission(monkeypatch, tmp_path, model):
    raw = clip()
    calls = []

    def jpeg_from_url(url):
        prefix = "data:image/jpeg;base64,"
        assert url.startswith(prefix)
        return Image.open(io.BytesIO(base64.b64decode(url[len(prefix):], validate=True)))

    def respond(req):
        calls.append((req.method, req.url.path))
        if req.url.path.endswith("/chat/completions"):
            payload = json.loads(req.content)
            assert payload["model"] == model
            user = payload["messages"][-1]["content"]
            if model == "glm-5.3-flash":
                assert user[0]["type"] == "text" and "测试展品" in user[0]["text"]
                preview = jpeg_from_url(user[1]["image_url"]["url"])
                assert preview.size == (384, 192)
                assert preview.getpixel((20, 20)) == (64, 64, 64)
                assert "response_format" not in payload
            else:
                assert user == "测试展品" and payload["response_format"]["type"] == "json_object"
            return httpx.Response(200, json={
                "id": "plan", "model": model, "created": 1, "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": '{"motion":"one orbit"}'}}],
            })
        if req.method == "POST":
            payload = json.loads(req.content)
            assert payload["model"] == "cogvideox-flash" and payload["prompt"] == "one orbit"
            assert jpeg_from_url(payload["image_url"]).size == (800, 400)
            return httpx.Response(200, json={"id": "one-task"})
        return httpx.Response(200, json={"task_status": "SUCCESS", "video_result": [{"url": "https://example.test/clip"}]})

    reference = io.BytesIO()
    Image.new("RGB", (800, 400), (64, 64, 64)).save(reference, "PNG")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        p = Providers(Settings(zhipu_key="fixture", text_model=model), client)
        monkeypatch.setattr(p, "download", lambda url: raw)
        store = Store(tmp_path)
        job = store.submit("views", "multiview", {})["id"]
        creative = Creative(p.settings, store, p)
        snapshots = list(p.orbit_views({"object_prompt": "测试展品"}, reference.getvalue(), lambda: None,
                                       record_source=lambda *args: creative.record_orbit(job, *args)))
    saved = store.get(job)["orbit_source"]
    assert saved == {"name": "orbit.mp4", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                     "decoded_frames": 24, "selected_indices": [round(i * 23 / 11) for i in range(12)]}
    assert list(sample_orbit((store.directory(job) / saved["name"]).read_bytes())) == snapshots
    levels = [Image.open(io.BytesIO(s)).getpixel((32, 32))[0] for s in snapshots]
    assert len(levels) == len(set(levels)) == 12
    assert levels == sorted(levels) and levels[0] < 3 and levels[-1] > 224
    assert [method for method, _ in calls] == ["POST", "POST", "GET"]


@pytest.mark.parametrize("invalid", [b"unreadable", None])
def test_incomplete_video_cannot_create_candidate_set(invalid):
    with pytest.raises(ValueError, match="环拍"):
        list(sample_orbit(invalid if invalid is not None else clip(5),
                          record_source=lambda *_: pytest.fail("Incomplete clip was recorded")))


def test_adjacent_matching_uses_verified_pairs_and_actual_feature_counts():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE images(name TEXT, image_id INTEGER);
            CREATE TABLE keypoints(image_id INTEGER, rows INTEGER);
            CREATE TABLE two_view_geometries(pair_id INTEGER, rows INTEGER);
            INSERT INTO images VALUES ('a',4),('b',1),('c',2);
            INSERT INTO keypoints VALUES (4,60),(1,80),(2,42);
            INSERT INTO two_view_geometries VALUES (2147483651,30);
        """)
        rows = read_pairs(db, ["a", "b", "c"])
    assert [row["inliers"] for row in rows] == [30, 0]
    assert [row["matched_keypoint_fraction"] for row in rows] == [0.5, 0]
