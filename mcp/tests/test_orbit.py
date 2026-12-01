import io
import json
import sqlite3

import av
import httpx
import pytest
from PIL import Image

from graphics_mcp.orbit import sample_orbit
from graphics_mcp.overlap import read_pairs
from graphics_mcp.providers import Providers
from graphics_mcp.settings import Settings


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


def test_ordered_views_from_one_reference_conditioned_submission(monkeypatch):
    raw = clip()
    calls = []
    def respond(req):
        calls.append((req.method, req.url.path))
        if req.method == "POST":
            payload = json.loads(req.content)
            assert payload["model"] == "cogvideox-flash"
            assert payload["image_url"].startswith("data:image/jpeg;base64,")
            return httpx.Response(200, json={"id": "one-task"})
        return httpx.Response(200, json={"task_status": "SUCCESS", "video_result": [{"url": "https://example.test/clip"}]})

    reference = io.BytesIO()
    Image.new("RGB", (64, 64)).save(reference, "PNG")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        p = Providers(Settings(zhipu_key="fixture"), client)
        monkeypatch.setattr(p, "chat_json", lambda *a, **kw: {"motion": "one orbit"})
        monkeypatch.setattr(p, "download", lambda url: raw)
        snapshots = list(p.orbit_views({"object_prompt": "测试展品"}, reference.getvalue(), lambda: None))
    levels = [Image.open(io.BytesIO(s)).getpixel((32, 32))[0] for s in snapshots]
    assert len(levels) == len(set(levels)) == 12
    assert levels == sorted(levels) and levels[0] < 3 and levels[-1] > 224
    assert [method for method, _ in calls] == ["POST", "GET"]


@pytest.mark.parametrize("invalid", [b"unreadable", None])
def test_incomplete_video_cannot_create_candidate_set(invalid):
    with pytest.raises(ValueError, match="环拍"):
        list(sample_orbit(invalid if invalid is not None else clip(5)))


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
