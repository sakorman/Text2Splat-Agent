import io
import json
import time

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from text2splat.app import create_app
from text2splat.chat import chat_context
from text2splat.settings import AgentSettings
from test_workflow import FakeModel, FakeTools, REF, VIEWS, SESSION


def make_png(seed: int, *, solid: bool = False) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (512, 512), ((seed * 29) % 240, (90 + seed * 17) % 240, (140 + seed * 13) % 240))
    if not solid:
        img.paste(((seed * 53 + 40) % 250, 180, 120), (120 + (seed % 5) * 12, 110, 360, 390))
    img.save(buf, "PNG")
    return buf.getvalue()


def wait_terminal(client: TestClient, jid: str) -> dict:
    for _ in range(200):
        job = client.get(f"/api/graphics/jobs/{jid}").json()
        if job["status"] in {"READY", "CONCEPT_READY", "NEEDS_REVIEW", "FAILED", "CANCELLED"}:
            return job
        time.sleep(0.01)
    raise AssertionError(f"Job {jid} did not finish")


def test_continue_3d_reuses_reference_and_skips_reference_generation(tmp_path):
    tools = FakeTools()
    app = create_app(AgentSettings(data_dir=tmp_path, poll_interval=0.01), tools, FakeModel())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        draft = client.post("/api/graphics/jobs", json={"prompt": "一只浅青釉陶瓷小鸟", "mode": "CONCEPT"}).json()
        done_draft = wait_terminal(client, draft["id"])
        assert done_draft["status"] == "CONCEPT_READY"
        assert tools.calls["creative_generate_reference"] == 1

        continued = client.post(
            f"/api/graphics/jobs/{done_draft['id']}/continue-3d",
            headers={"Idempotency-Key": "continue-once"},
        )
        assert continued.status_code == 202
        # Same Idempotency-Key returns the same job without re-enqueuing.
        assert client.post(
            f"/api/graphics/jobs/{done_draft['id']}/continue-3d",
            headers={"Idempotency-Key": "continue-once"},
        ).json()["id"] == continued.json()["id"]

        done_3d = wait_terminal(client, continued.json()["id"])
        assert done_3d["status"] == "READY"
        assert done_3d["parentJobId"] == done_draft["id"]
        assert done_3d["referenceSetId"] == REF
        assert tools.calls["creative_generate_reference"] == 1  # Not called again!
        assert tools.calls["creative_generate_multiview"] == 1
        assert tools.calls["webscan_start_reconstruction"] == 1


def test_refine_reuses_frozen_session_and_passes_high_quality_preset(tmp_path):
    tools = FakeTools()
    app = create_app(AgentSettings(data_dir=tmp_path, poll_interval=0.01), tools, FakeModel())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        first = client.post("/api/graphics/jobs", json={"prompt": "一个哑光青瓷花瓶", "mode": "THREE_D"}).json()
        done_first = wait_terminal(client, first["id"])
        assert done_first["status"] == "READY" and done_first["sessionId"] == SESSION

        refined = client.post(
            f"/api/graphics/jobs/{done_first['id']}/refine",
            headers={"Idempotency-Key": "refine-once"},
        )
        assert refined.status_code == 202
        done_refined = wait_terminal(client, refined.json()["id"])
        assert done_refined["status"] == "READY"
        assert done_refined["quality"] == "high"
        assert done_refined["parentJobId"] == done_first["id"]
        # Reuses frozen session directly: no second reference, multiview, or import.
        assert tools.calls["creative_generate_reference"] == 1
        assert tools.calls["creative_generate_multiview"] == 1
        assert tools.calls["webscan_import_generated_views"] == 1
        assert tools.calls["webscan_start_reconstruction"] == 2
        train_calls = [args for name, args in tools.arguments if name == "webscan_start_reconstruction"]
        assert "quality" not in train_calls[0]
        assert train_calls[1]["quality"] == "high"
        assert train_calls[1]["session_id"] == SESSION


def test_upload_reference_image_concept_and_3d_and_validation(tmp_path):
    tools = FakeTools()
    app = create_app(AgentSettings(data_dir=tmp_path, poll_interval=0.01), tools, FakeModel())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        # Corrupt & solid-color uploads fail cleanly with 400.
        bad = client.post(
            "/api/graphics/uploads/reference",
            files={"file": ("bad.png", b"not-a-png", "image/png")},
            data={"prompt": "损坏测试", "mode": "CONCEPT"},
        )
        assert bad.status_code == 400
        solid = client.post(
            "/api/graphics/uploads/reference",
            files={"file": ("solid.png", make_png(1, solid=True), "image/png")},
            data={"prompt": "纯色测试", "mode": "CONCEPT"},
        )
        assert solid.status_code == 400

        # Valid CONCEPT upload returns immediate CONCEPT_READY with servable asset.
        concept = client.post(
            "/api/graphics/uploads/reference",
            files={"file": ("bird.png", make_png(2), "image/png")},
            data={"prompt": "浅青釉陶鸟", "mode": "CONCEPT"},
            headers={"Idempotency-Key": "upload-ref-concept"},
        )
        assert concept.status_code == 202
        cjob = concept.json()
        assert cjob["status"] == "CONCEPT_READY" and cjob["referenceSetId"]
        assert client.get(cjob["referenceAssets"][0]["url"]).status_code == 200
        assert tools.calls["creative_generate_reference"] == 0

        # Valid THREE_D upload skips reference generation and runs multiview -> reconstruct.
        three_d = client.post(
            "/api/graphics/uploads/reference",
            files={"file": ("vase.png", make_png(3), "image/png")},
            data={"prompt": "卷草纹花瓶", "mode": "THREE_D"},
            headers={"Idempotency-Key": "upload-ref-3d"},
        )
        assert three_d.status_code == 202
        done = wait_terminal(client, three_d.json()["id"])
        assert done["status"] == "READY"
        assert tools.calls["creative_generate_reference"] == 0
        assert tools.calls["creative_generate_multiview"] == 1
        assert tools.calls["webscan_start_reconstruction"] == 1


def test_upload_capture_12_photos_runs_offline_without_zhipu_key(tmp_path):
    tools = FakeTools()
    # Notice: NO FakeModel passed and zhipu_key="" -> tests real offline local_pipeline!
    app = create_app(AgentSettings(data_dir=tmp_path, poll_interval=0.01, zhipu_key=""), tools)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        # Wrong file count rejected with 400.
        wrong = client.post(
            "/api/graphics/uploads/capture",
            files=[("files", (f"{i:02d}.png", make_png(i), "image/png")) for i in range(3)],
            data={"prompt": "数量不足"},
        )
        assert wrong.status_code == 400

        # Duplicate frames rejected with 400.
        dup_png = make_png(7)
        dup = client.post(
            "/api/graphics/uploads/capture",
            files=[("files", (f"{i:02d}.png", dup_png if i < 2 else make_png(i + 20), "image/png")) for i in range(12)],
            data={"prompt": "重复帧测试"},
        )
        assert dup.status_code == 400 and "重复" in dup.json()["message"]

        # 12 unique photos reconstruct end-to-end with zero LLM/Creative calls!
        accepted = client.post(
            "/api/graphics/uploads/capture",
            files=[("files", (f"{i:02d}.png", make_png(i + 30), "image/png")) for i in range(12)],
            data={"prompt": "本地实拍陶壶", "quality": "fast"},
            headers={"Idempotency-Key": "upload-capture-12"},
        )
        assert accepted.status_code == 202
        done = wait_terminal(client, accepted.json()["id"])
        assert done["status"] == "READY"
        assert done["agentLoop"] == "local_pipeline"
        assert len(done["viewAssets"]) == 12
        assert tools.calls["creative_health"] == 0
        assert tools.calls["creative_generate_reference"] == 0
        assert tools.calls["creative_generate_multiview"] == 0
        assert tools.calls["webscan_import_generated_views"] == 1
        assert tools.calls["webscan_start_reconstruction"] == 1


def test_adjacent_overlap_persists_to_job_and_enters_chat_context(tmp_path):
    tools = FakeTools()
    original_call = tools.call
    overlap = [
        {"left": f"{i:02d}.png", "right": f"{i + 1:02d}.png", "inliers": 0 if i == 4 else 180}
        for i in range(11)
    ]

    async def call_with_overlap(name, args):
        result = await original_call(name, args)
        if name == "creative_get_job" and args["job_id"] == VIEWS:
            result["adjacent_overlap"] = overlap
        return result

    tools.call = call_with_overlap
    app = create_app(AgentSettings(data_dir=tmp_path, poll_interval=0.01), tools, FakeModel())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/graphics/job-helpers.mjs").status_code == 200
        assert 'rel="icon"' in client.get("/graphics/").text
        created = client.post("/api/graphics/jobs", json={"prompt": "青瓷小鸟", "mode": "THREE_D"}).json()
        done = wait_terminal(client, created["id"])
        assert done["adjacentOverlap"] == overlap
        messages, _ = chat_context({"id": "turn1", "message": "检查一下重叠度"}, [], [], done)
        facts = json.loads(messages[0].content.split("\n", 1)[1])["current_generation"]
        assert facts["missingAdjacentPairs"] == ["5-6"]
