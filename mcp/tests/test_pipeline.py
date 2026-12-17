import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path

import anyio
import httpx
from PIL import Image, PngImagePlugin
import pytest

from graphics_mcp.creative import Creative
from graphics_mcp.providers import Providers, ProviderError
from graphics_mcp.server import create_server
from graphics_mcp.settings import Settings, local_url
from graphics_mcp.store import Store
from graphics_mcp.webscan import Webscan
from test_webscan_ply import ply_fixture


def png(index=0, *, solid=False):
    buf = io.BytesIO()
    image = Image.new("RGB", (512, 512), (index * 13 % 256, 100, 170))
    if not solid:
        image.paste((110, 140, 130), (140, 100, 370, 430))
    image.save(buf, "PNG")
    return buf.getvalue()


class FakeProviders:
    def __init__(self, consistent=True):
        self.calls = 0
        self.reviews = 0
        self.consistent = consistent
        self.on_image = None

    def plan(self, prompt):
        return {"title": "测试花瓶", "object_prompt": prompt}

    def image(self, prompt, reference=None):
        self.calls += 1
        if self.on_image:
            self.on_image()
        return png(self.calls)

    def orbit_views(self, spec, reference, checkpoint, *, record_source=None):
        for _ in range(12):
            checkpoint()
            yield self.image(spec["object_prompt"], reference)

    def review(self, reference, views):
        self.reviews += 1
        assert len(views) == 12
        return {"consistent": self.consistent, "reason": "一致" if self.consistent else "结构不一致", "scope": "appearance_only"}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("WEBSCAN_REPO", str(tmp_path / "external-service"))
    settings = Settings(data_dir=tmp_path, zhipu_key="test-key", image_provider="cogview", allow_paid=False)
    store = Store(tmp_path)
    fake = FakeProviders()
    return settings, store, fake, Creative(settings, store, fake)


def completed_reference(creative, store):
    job = creative.reference("一个青瓷花瓶", "ref")
    creative.execute(*store.claim())
    assert store.get(job["id"])["status"] == "succeeded"
    return job["id"]


def test_idempotency_conflicts_and_terminal_state(setup):
    _, store, _, creative = setup
    a = creative.reference("一个花瓶", "once")
    assert creative.reference("一个花瓶", "once")["id"] == a["id"]
    with pytest.raises(ValueError, match="不同内容"):
        creative.reference("一只小鸟", "once")
    creative.cancel(a["id"])
    store.update(a["id"], status="succeeded")
    assert store.get(a["id"])["status"] == "cancelled"
    assert store.claim() is None


def test_restart_does_not_reissue_generation(setup):
    _, store, fake, creative = setup
    job = creative.reference("一个花瓶", "restart")
    store.claim()
    store.recover()
    assert store.get(job["id"])["status"] == "failed"
    assert store.claim() is None
    assert fake.calls == 0


def test_full_image_pipeline_and_review_gate(setup, monkeypatch):
    settings, store, fake, creative = setup
    ref = completed_reference(creative, store)
    expected_reference = (store.directory(ref) / "00.png").read_bytes()
    image, review = fake.image, fake.review

    def capture_image(prompt, reference):
        assert reference == expected_reference
        return image(prompt, reference)

    def capture_review(reference, views):
        assert reference == expected_reference
        return review(reference, views)

    monkeypatch.setattr(fake, "image", capture_image)
    monkeypatch.setattr(fake, "review", capture_review)
    multi = creative.multiview(ref, "multi")
    creative.execute(*store.claim())
    result = store.get(multi["id"])
    assert result["status"] == "succeeded"
    assert len(result["assets"]) == 12 and fake.calls == 13
    assert fake.reviews == 1
    manifest = store.manifest(multi["id"])
    assert manifest["reference_conditioned"] is True
    assert manifest["view_source"] == "reference_video_frames"
    assert manifest["geometry_verified"] is False
    fake.consistent = False
    warned = creative.multiview(ref, "warn")["id"]
    creative.execute(*store.claim())
    assert store.get(warned)["status"] == "succeeded"
    assert Webscan(settings, store)._reviewed_manifest(warned)["review"] == {
        "consistent": False, "reason": "结构不一致", "scope": "appearance_only"}


def test_cancel_during_image_response_never_starts_next_image(setup):
    _, store, fake, creative = setup
    ref = completed_reference(creative, store)
    job = creative.multiview(ref, "cancel")
    fake.on_image = lambda: creative.cancel(job["id"])
    creative.execute(*store.claim())
    assert fake.calls == 2
    assert store.get(job["id"])["status"] == "cancelled"


@pytest.mark.parametrize("blank_at", [0, 1, 7, 12], ids=["reference", "first-view", "middle-view", "last-view"])
def test_solid_color_stops_generation_before_review(setup, blank_at):
    _, store, fake, creative = setup
    calls = []

    def image(prompt, reference=None):
        index = len(calls)
        calls.append(index)
        return png(index, solid=index == blank_at)

    fake.image = image
    job = creative.reference("一个青瓷花瓶", "ref")
    creative.execute(*store.claim())
    if blank_at:
        job = creative.multiview(job["id"], "views")
        creative.execute(*store.claim())
    state = store.get(job["id"])
    assert state["status"] == "failed" and "纯色" in state["message"]
    assert ("参考图" if blank_at == 0 else f"第 {blank_at} 张") in state["message"]
    assert len(calls) == blank_at + 1 and fake.reviews == 0
    assert len(state["assets"]) == max(0, blank_at - 1) and "asset_set_id" not in state
    assert not (store.directory(job["id"]) / "manifest.json").exists()


@pytest.mark.parametrize("kind", ["reference", "multiview"])
def test_previously_accepted_solid_color_is_checked_before_reuse(setup, kind):
    settings, store, fake, creative = setup
    aid = completed_reference(creative, store)
    if kind == "multiview":
        aid = creative.multiview(aid, "views")["id"]
        creative.execute(*store.claim())
    # Model a pre-upgrade success. The same flat pixels and file were recorded
    # in both the manifest and the database, so integrity checks alone pass.
    manifest = store.manifest(aid)
    state = store.get(aid)
    index = len(manifest["assets"]) - 1
    raw = png(21, solid=True)
    asset = manifest["assets"][index]
    with Image.open(io.BytesIO(raw)) as image:
        asset["sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
    asset["file_sha256"] = hashlib.sha256(raw).hexdigest()
    (store.directory(aid) / asset["name"]).write_bytes(raw)
    state["assets"] = manifest["assets"]
    store.save_manifest(aid, manifest)
    with store.transaction() as db:
        db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(state), aid))

    if kind == "reference":
        job = creative.multiview(aid, "reuse")
        creative.execute(*store.claim())
        result = store.get(job["id"])
        assert result["status"] == "failed" and "纯色" in result["message"]
        assert fake.calls == 1 and fake.reviews == 0
    else:
        def unexpected(request):
            pytest.fail(f"unexpected Web-scan request: {request.method} {request.url.path}")

        with httpx.Client(base_url=settings.webscan_url, transport=httpx.MockTransport(unexpected)) as client:
            with pytest.raises(ValueError, match="第 12 张.*纯色"):
                Webscan(settings, store, client).import_views(aid)
        assert store.link("import:" + aid) is None
    assert store.get(aid) == state


def test_single_channel_one_pixel_difference_survives_the_color_check(setup):
    _, store, fake, creative = setup
    image = Image.new("RGB", (512, 512), (100, 100, 100))
    image.putpixel((256, 256), (100, 101, 100))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    fake.image = lambda prompt: buf.getvalue()
    ref = completed_reference(creative, store)
    entry = store.manifest(ref)["assets"][0]
    assert store.read_saved_image(ref, 0, entry, label="参考图") == buf.getvalue()


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "RGB"])
def test_reference_transparency_is_flattened_before_pixel_checks(setup, mode):
    _, store, fake, creative = setup
    size = (512, 512)
    if mode == "P":
        image = Image.new("P", size, 0)
        image.putpalette([20, 20, 20, 64, 64, 64, 240, 240, 240])
        image.info["transparency"] = bytes([0, 128, 255])
        middle, right = 1, 2
    elif mode == "RGB":
        image = Image.new("RGB", size, (20, 20, 20))
        image.info["transparency"] = (20, 20, 20)
        middle, right = (64, 64, 64), (240, 240, 240)
    elif mode == "LA":
        image = Image.new(mode, size, (20, 0))
        middle, right = (64, 128), (240, 255)
    else:
        image = Image.new(mode, size, (20, 20, 20, 0))
        middle, right = (64, 64, 64, 128), (240, 240, 240, 255)
    image.paste(middle, (128, 0, 256, 512))
    image.paste(right, (256, 0, 512, 512))
    stream = io.BytesIO()
    image.save(stream, "PNG")
    fake.image = lambda prompt: stream.getvalue()
    ref = completed_reference(creative, store)
    asset = store.manifest(ref)["assets"][0]
    with Image.open(io.BytesIO(store.read_saved_image(ref, 0, asset))) as saved:
        assert saved.mode == "RGB" and "transparency" not in saved.info
        assert saved.getpixel((0, 0)) == (128, 128, 128)
        assert saved.getpixel((128, 0)) == ((64,) * 3 if mode == "RGB" else (96,) * 3)
        assert saved.getpixel((256, 0)) == (240, 240, 240)


@pytest.mark.parametrize("visible_object", [False, True], ids=["empty", "duplicate"])
def test_hidden_texture_cannot_create_candidate_views(setup, visible_object):
    _, store, fake, creative = setup
    ref = completed_reference(creative, store)
    calls = []

    def candidate(prompt, reference):
        calls.append(prompt)
        image = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
        image.paste((len(calls), 255, 0, 0), (10, 10, 80, 80))
        if visible_object:
            image.paste((140, 64, 170, 255), (200, 80, 310, 430))
        buf = io.BytesIO()
        image.save(buf, "PNG")
        return buf.getvalue()

    fake.image = candidate
    job = creative.multiview(ref, "transparent-views")
    creative.execute(*store.claim())
    state = store.get(job["id"])
    if visible_object:
        assert state["status"] == "needs_review" and "重复" in state["message"]
        assert len(calls) == 2
        assert state["assets"][0]["file_sha256"] == state["assets"][1]["file_sha256"]
    else:
        assert state["status"] == "failed" and "纯色" in state["message"]
        assert len(calls) == 1
    assert fake.reviews == 0 and "asset_set_id" not in state


@pytest.mark.parametrize("key_used", [True, False])
def test_preexisting_rgb_reference_with_transparency_key(setup, key_used):
    _, store, fake, creative = setup
    ref = completed_reference(creative, store)
    path = store.directory(ref) / "00.png"
    # Recreate an old RGB PNG where Pillow carried the source color key through conversion.
    with Image.open(path) as saved:
        image = saved.copy()
    key = image.getpixel((0, 0)) if key_used else (1, 2, 3)
    image.save(path, transparency=key)
    manifest = store.manifest(ref)
    manifest["assets"][0]["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    store.save_manifest(ref, manifest)
    state = store.get(ref)
    state["assets"] = manifest["assets"]
    with store.transaction() as db:
        db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(state), ref))
    job = creative.multiview(ref, "reuse-keyed-png")
    creative.execute(*store.claim())
    result = store.get(job["id"])
    if key_used:
        assert result["status"] == "failed" and "透明像素" in result["message"]
        assert fake.calls == 1 and fake.reviews == 0
    else:
        assert result["status"] == "succeeded" and fake.calls == 13
    assert store.get(ref) == state


@pytest.mark.parametrize("fault", ["replaced", "missing", "missing_digest", "wrong_filename", "cancelled"])
def test_unverified_reference_never_starts_candidate_generation(setup, fault, monkeypatch):
    _, store, fake, creative = setup
    if fault == "cancelled":
        save = store.save_manifest

        def cancel_after_write(asset_id, manifest):
            save(asset_id, manifest)
            creative.cancel(asset_id)

        with monkeypatch.context() as patch:
            patch.setattr(store, "save_manifest", cancel_after_write)
            reference = creative.reference("一个青瓷花瓶", "ref")
            creative.execute(*store.claim())
        ref = reference["id"]
        assert store.get(ref)["status"] == "cancelled"
    else:
        ref = completed_reference(creative, store)
    multi = creative.multiview(ref, "multi")
    file = store.directory(ref) / "00.png"
    if fault == "replaced":
        file.write_bytes(png(99))
    elif fault == "missing":
        file.unlink()
    elif fault in {"missing_digest", "wrong_filename"}:
        manifest = store.manifest(ref)
        if fault == "missing_digest":
            del manifest["assets"][0]["file_sha256"]
        else:
            # Even a byte-identical file is not the saved reference record.
            file.rename(file.with_name("01.png"))
            manifest["assets"][0]["name"] = "01.png"
        store.save_manifest(ref, manifest)
    calls_before = fake.calls
    creative.execute(*store.claim())
    result = store.get(multi["id"])
    assert result["status"] == "failed" and "参考图" in result["message"]
    assert fake.calls == calls_before and fake.reviews == 0
    assert not result["assets"] and "asset_set_id" not in result


@pytest.mark.parametrize("duplicate_at", [2, 7, 12])
def test_duplicate_views_stop_generation_immediately(setup, duplicate_at):
    settings, store, fake, creative = setup
    ref = completed_reference(creative, store)
    # Different PNG bytes and metadata, but the same decoded pixels as view 1.
    encoded = io.BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("comment", "same image, different encoding")
    with Image.open(io.BytesIO(png(1))) as image:
        image.save(encoded, "PNG", pnginfo=metadata, compress_level=0)
    repeated = encoded.getvalue()
    assert repeated != png(1)
    calls = []

    def image(prompt, reference):
        calls.append(prompt)
        return repeated if len(calls) == duplicate_at else png(len(calls))

    fake.image = image
    job = creative.multiview(ref, "duplicates")
    creative.execute(*store.claim())
    assert len(calls) == duplicate_at
    assert fake.reviews == 0
    state = store.get(job["id"])
    assert state["status"] == "needs_review"
    assert f"第 {duplicate_at} 张" in state["message"]
    assert "第 1 张" in state["message"]
    assert len(state["assets"]) == duplicate_at
    assert state["assets"][0]["sha256"] == state["assets"][-1]["sha256"]
    assert all((store.directory(job["id"]) / asset["name"]).is_file() for asset in state["assets"])
    assert "asset_set_id" not in state
    assert not (store.directory(job["id"]) / "manifest.json").exists()
    with pytest.raises(ValueError, match="尚未完成"):
        Webscan(settings, store).import_views(job["id"])
    assert creative.multiview(ref, "duplicates")["id"] == job["id"]
    assert store.claim() is None


def test_missing_key_paid_opt_in_and_path_validation(setup):
    settings, store, _, _ = setup
    with pytest.raises(ValueError, match="ZHIPU_API_KEY"):
        replace(settings, zhipu_key="").check_generation()
    with pytest.raises(ValueError, match="ALLOW_PAID"):
        replace(settings, image_provider="seedream", ark_key="test").check_generation()
    with pytest.raises(ValueError):
        store.manifest("../../secret")
    with pytest.raises(ValueError):
        local_url("https://cloud.example.com")


@pytest.mark.parametrize("provider,allow_paid", [("cogview", False), ("seedream", True)])
def test_health_accepts_locally_configured_image_provider_without_probing_it(setup, provider, allow_paid):
    settings, store, fake, _ = setup
    settings = replace(settings, image_provider=provider, allow_paid=allow_paid, ark_key="ark-test-only")
    settings.check_generation()
    health = Creative(settings, store, fake).health()
    assert health["configured"] and health["configuration_error"] is None
    assert health["image_provider"] == provider and health["worker_running"] is False
    assert fake.calls == 0


def test_provider_payloads_do_not_invent_cogview_reference_support(setup):
    settings, _, _, _ = setup
    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"url": "https://images.example.org/one.png"}]})
    client = httpx.Client(transport=httpx.MockTransport(respond))
    providers = Providers(settings, client)
    providers.download = lambda url: png()
    providers.image("描述", png())
    assert requests[-1]["model"] == "cogview-3-flash"
    assert "image" not in requests[-1]
    providers = Providers(replace(settings, image_provider="seedream", allow_paid=True, ark_key="test"), client)
    providers.download = lambda url: png()
    providers.image("描述", png())
    assert requests[-1]["image"].startswith("data:image/png;base64,")
    assert requests[-1]["sequential_image_generation"] == "disabled"


def test_provider_errors_are_sanitized_and_not_retried(setup):
    settings, _, _, _ = setup
    requests = []
    def reject(request):
        requests.append(request)
        return httpx.Response(429, json={"message": "do-not-expose-secret"})
    provider = Providers(settings, httpx.Client(transport=httpx.MockTransport(reject)))
    with pytest.raises(ProviderError) as error:
        provider.image("花瓶")
    assert "secret" not in str(error.value)
    assert len(requests) == 1
    with pytest.raises(ProviderError, match="公网"):
        provider.download("https://127.0.0.1/private")


def test_text_and_vision_use_supported_output_modes(setup):
    settings, _, _, _ = setup
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert request.url.path == "/api/paas/v4/chat/completions"
        assert payload["max_tokens"] == 4096
        assert "max_completion_tokens" not in payload
        assert payload["thinking"] == {"type": "disabled"}
        if payload["model"] == "glm-4.7-flash":
            assert payload["response_format"] == {"type": "json_object"}
            result = {"title": "花瓶", "object_prompt": "青瓷花瓶"}
        else:
            assert payload["model"] == "glm-4.6v-flash"
            # The documented API allows response_format only for text models.
            if "response_format" in payload:
                return httpx.Response(400, json={"error": "unsupported response_format"})
            images = [item for item in payload["messages"][0]["content"] if item["type"] == "image_url"]
            assert len(images) == 2
            assert all(item["image_url"]["url"].startswith("data:image/jpeg;base64,") for item in images)
            result = {"consistent": True, "reason": "外观一致"}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(result, ensure_ascii=False)}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider = Providers(settings, client)
        assert provider.plan("一个青瓷花瓶")["object_prompt"] == "青瓷花瓶"
        assert provider.review(png(), [png(i + 1) for i in range(12)]) == {
            "consistent": True, "reason": "外观一致", "scope": "appearance_only"}
    assert len(requests) == 2


def test_interrupted_design_spec_never_requests_an_image(setup):
    settings, store, fake, creative = setup
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"finish_reason": "network_error", "message": {
            "role": "assistant", "content": '{"title":"花瓶","object_prompt":"青瓷花瓶"}'}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        fake.plan = Providers(settings, client).plan
        job = creative.reference("一个青瓷花瓶", "interrupted-plan")
        creative.execute(*store.claim())
    assert store.get(job["id"])["status"] == "failed"
    assert len(requests) == 1 and fake.calls == 0


def test_glm53_handles_design_and_appearance_with_configured_profile(setup):
    settings, store, _, _ = setup
    settings = replace(settings, text_model="glm-5.3-flash")
    requests = []
    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        assert body["max_tokens"] == 4096
        assert body["model"] == "glm-5.3-flash"
        assert body["thinking"] == {"type": "enabled", "clear_thinking": True}
        assert body["reasoning_effort"] == "low"
        if "response_format" in body:
            assert body["response_format"] == {"type": "json_object"}
            result = {"title": "花瓶", "object_prompt": "青瓷花瓶"}
        else:
            assert len(body["messages"][0]["content"]) == 3
            result = {"consistent": True, "reason": "一致"}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(result), "reasoning_content": "private"}}]})
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider = Providers(settings, client)
        assert provider.plan("青瓷花瓶") == {"title": "花瓶", "object_prompt": "青瓷花瓶"}
        assert provider.review(png(), [png(i + 1) for i in range(12)])["consistent"]
    health = Creative(settings, store).health()
    assert health["text_model"] == "glm-5.3-flash" and health["image_model"] == "cogview-3-flash"
    assert not health["paid_enabled"] and len(requests) == 2


def test_text_model_requires_explicit_selection_and_rejects_unknown_models(monkeypatch):
    monkeypatch.delenv("ZHIPU_TEXT_MODEL", raising=False)
    assert Settings().text_model == "glm-4.7-flash"
    monkeypatch.setenv("ZHIPU_TEXT_MODEL", "glm-5.3-flash")
    assert Settings().text_model == "glm-5.3-flash"
    monkeypatch.setenv("ZHIPU_TEXT_MODEL", "unknown-model")
    with pytest.raises(ValueError, match="ZHIPU_TEXT_MODEL"):
        Settings()


@pytest.mark.parametrize("choice", [
    {"finish_reason": "stop", "message": {"content": "do-not-expose-secret"}},
    {"finish_reason": "stop", "message": {"content": "[]"}},
    {"finish_reason": "stop", "message": {"content": None}},
    None,
    {"finish_reason": "length", "message": {"content": '{"consistent":true,"reason":"截断"}'}},
    {"finish_reason": "stop", "message": {"content": '{"consistent":"true","reason":"类型错误"}'}},
    {"finish_reason": "stop", "message": {"content": '{"consistent":true}'}},
    {"finish_reason": "sensitive", "message": {"content": '{"consistent":true,"reason":"一致"}'}},
    {"finish_reason": "network_error", "message": {"content": '{"consistent":true,"reason":"一致"}'}},
    {"message": {"content": '{"consistent":true,"reason":"一致"}'}},
], ids=["not-json", "not-object", "null-content", "null-choice", "truncated", "wrong-type", "missing-reason",
        "sensitive", "network-error", "missing-finish"])
def test_invalid_vision_review_never_publishes_reconstructable_images(setup, choice):
    settings, store, fake, creative = setup
    ref = completed_reference(creative, store)
    requests = []

    def respond(request):
        requests.append(request)
        if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
            choice["message"]["role"] = "assistant"
        return httpx.Response(200, json={"choices": [choice]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        fake.review = Providers(settings, client).review
        job = creative.multiview(ref, "invalid-review")
        creative.execute(*store.claim())
    state = store.get(job["id"])
    assert state["status"] == "failed"
    assert state["message"] in {"模型未返回完整 JSON，请创建新版本重试", "图片检查结果格式异常，未开始重建"}
    assert len(requests) == 1  # No automatic model repair/retry.
    assert fake.calls == 13 and len(state["assets"]) == 12
    assert "asset_set_id" not in state
    assert not (store.directory(job["id"]) / "manifest.json").exists()
    with pytest.raises(ValueError, match="尚未完成"):
        Webscan(settings, store).import_views(job["id"])


@pytest.mark.parametrize("failure", [429, 503, "timeout"])
def test_langchain_model_calls_never_retry_or_expose_provider_errors(setup, failure):
    settings, _, _, _ = setup
    requests = []

    def respond(request):
        requests.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("secret-provider-detail", request=request)
        return httpx.Response(failure, json={"error": {"message": "secret-provider-detail"}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ProviderError) as caught:
            Providers(settings, client).plan("一个青瓷花瓶")
    assert len(requests) == 1
    assert "secret-provider-detail" not in str(caught.value)


@pytest.mark.parametrize("fault", ["replaced", "duplicate", "corrupt", "missing", "wrong-name", "legacy-digest"])
def test_unreviewed_or_invalid_view_never_creates_capture(setup, fault):
    settings, store, _, creative = setup
    ref = completed_reference(creative, store)
    aid = creative.multiview(ref, "multi")["id"]
    creative.execute(*store.claim())
    assert store.get(aid)["status"] == "succeeded"
    directory = store.directory(aid)
    last = directory / "11.png"
    if fault == "replaced":
        last.write_bytes(png(42))
    elif fault == "duplicate":
        last.write_bytes((directory / "00.png").read_bytes())
    elif fault == "corrupt":
        last.write_bytes(last.read_bytes()[:64])
    elif fault == "missing":
        last.unlink()
    else:
        manifest = store.manifest(aid)
        if fault == "wrong-name":
            manifest["assets"][-1]["name"] = "00.png"
        else:
            del manifest["assets"][-1]["file_sha256"]
        store.save_manifest(aid, manifest)

    sid = "a" * 32
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"id": sid, "status": "capturing"})

    with httpx.Client(base_url=settings.webscan_url, transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ValueError, match="第 12 张"):
            Webscan(settings, store, client).import_views(aid)
    assert requests == [] and store.link("import:" + aid) is None


@pytest.mark.parametrize("fault", ["cancelled_after_save", "failed_after_save", "changed_negative_review",
                                   "replaced_with_new_manifest", "changed_review_on_linked_capture"])
def test_import_requires_the_committed_multiview_result(setup, monkeypatch, fault):
    settings, store, fake, creative = setup
    ref = completed_reference(creative, store)
    aid = creative.multiview(ref, "multi")["id"]
    original_save = store.save_manifest

    def interrupt_after_save(asset_id, manifest):
        original_save(asset_id, manifest)
        if fault == "cancelled_after_save":
            creative.cancel(asset_id)
        elif fault == "failed_after_save":
            raise OSError("injected failure after writing the manifest")

    fake.consistent = fault != "changed_negative_review"
    with monkeypatch.context() as patch:
        patch.setattr(store, "save_manifest", interrupt_after_save)
        creative.execute(*store.claim())

    expected_status = {"cancelled_after_save": "cancelled", "failed_after_save": "failed"}.get(fault, "succeeded")
    state = store.get(aid)
    assert state["status"] == expected_status
    manifest = store.manifest(aid)
    key = "import:" + aid
    if fault == "changed_negative_review":
        manifest["review"]["consistent"] = True
    elif fault == "replaced_with_new_manifest":
        manifest["assets"][0] = store.save_image(aid, 0, png(61))
    elif fault == "changed_review_on_linked_capture":
        store.link(key, {"session_id": "a" * 32, "complete": True})
        manifest["review"]["reason"] = "不同的审核记录"
    original_save(aid, manifest)
    prior_link = store.link(key)

    def unexpected_request(request):
        pytest.fail(f"unexpected web-scan call: {request.method} {request.url.path}")

    with httpx.Client(base_url=settings.webscan_url, transport=httpx.MockTransport(unexpected_request)) as client:
        with pytest.raises(ValueError, match="多视角|候选"):
            Webscan(settings, store, client).import_views(aid)
    assert store.get(aid) == state and store.link(key) == prior_link
    assert fake.calls == 13 and fake.reviews == 1


@pytest.mark.parametrize("fault", ["wrong-session", "foreign-frame", "missing-frame", "wrong-digest", "duplicate-order"])
def test_import_rejects_unrelated_or_incomplete_ready_capture(setup, fault):
    settings, store, _, creative = setup
    ref = completed_reference(creative, store)
    aid = creative.multiview(ref, "multi")["id"]
    creative.execute(*store.claim())
    sid = "a" * 32
    key = "import:" + aid
    store.link(key, {"session_id": sid, "complete": False})
    frames = [{"id": f"{100 + i:032x}", "session_id": sid,
               "metadata": {"source": "ai-generated", "order": i, "asset_set_id": aid,
                            "file_sha256": a["file_sha256"]}}
              for i, a in enumerate(store.manifest(aid)["assets"])]
    reported_id = sid
    if fault == "wrong-session":
        reported_id = "b" * 32
    elif fault == "foreign-frame":
        frames[-1]["metadata"]["asset_set_id"] = "b" * 32
    elif fault == "missing-frame":
        frames.pop()
    elif fault == "wrong-digest":
        frames[-1]["metadata"]["file_sha256"] = "0" * 64
    else:
        frames[-1]["metadata"] = frames[0]["metadata"].copy()

    def respond(request):
        assert request.method == "GET" and request.url.path == f"/api/sessions/{sid}"
        return httpx.Response(200, json={"id": reported_id, "kind": "photos", "status": "ready", "frames": frames})

    with httpx.Client(base_url=settings.webscan_url, transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ValueError, match="采集|视图"):
            Webscan(settings, store, client).import_views(aid)
    assert store.link(key) == {"session_id": sid, "complete": False}


@pytest.mark.parametrize("lost_reply", [None, "frames", "finalize"], ids=["normal", "lost-frame", "lost-finalize"])
def test_webscan_http_contract_and_artifact_gate(setup, lost_reply):
    settings, store, fake, creative = setup
    fake.consistent = False  # An appearance warning must survive import and real artifact checks.
    ref = completed_reference(creative, store)
    multi = creative.multiview(ref, "multi")
    aid = multi["id"]
    # Provider encodings may differ from the normalized files saved for reconstruction.
    def image_with_metadata(prompt, reference):
        raw = FakeProviders.image(fake, prompt, reference)
        info = PngImagePlugin.PngInfo()
        info.add_text("origin", "provider")
        buf = io.BytesIO()
        with Image.open(io.BytesIO(raw)) as image:
            image.save(buf, "PNG", pnginfo=info)
        return buf.getvalue()

    def review_saved_files(reference, views):
        assert views == [(store.directory(aid) / f"{i:02d}.png").read_bytes() for i in range(12)]
        return FakeProviders.review(fake, reference, views)

    fake.image = image_with_metadata
    fake.review = review_saved_files
    creative.execute(*store.claim())
    assert store.get(aid)["status"] == "succeeded"
    first_view = store.directory(aid) / "00.png"
    original_first = first_view.read_bytes()
    sid, jid = "a" * 32, "b" * 32
    requests, jobs, frames = [], [], []
    session_status = "capturing"
    has_ply = False
    ply = ply_fixture()

    def respond(request):
        nonlocal session_status
        requests.append(request)
        path = request.url.path
        if path == "/api/sessions" and request.method == "POST":
            # A later disk edit must not change the already-validated bytes sent to Web-scan.
            payload = json.loads(request.content)
            assert payload.get("import_key") == aid
            if lost_reply != "frames":
                first_view.write_bytes(png(42))
            return httpx.Response(201, json={"id": sid})
        if path == f"/api/sessions/{sid}":
            return httpx.Response(200, json={"id": sid, "kind": "photos", "status": session_status,
                                             "jobs": jobs, "frames": frames})
        if path.endswith("/frames"):
            assert b'"source": "ai-generated"' in request.content
            assert b"extrinsics" not in request.content
            if b'filename="00.png"' in request.content:
                assert original_first in request.content
            metadata = json.loads(request.content.split(b'name="metadata"\r\n\r\n', 1)[1].split(b"\r\n", 1)[0])
            fid = f"{100 + len(frames):032x}"
            frames.append({"id": fid, "session_id": sid, "metadata": metadata})
            if lost_reply == "frames" and len(frames) == 1:
                raise httpx.ReadTimeout("lost frame response", request=request)
            return httpx.Response(200, json={"id": fid, "duplicate": False})
        if path.endswith("/finalize"):
            session_status = "ready"
            if lost_reply == "finalize":
                raise httpx.ReadTimeout("lost finalize response", request=request)
            return httpx.Response(200, json={"status": "ready"})
        if path == "/api/jobs" and request.method == "POST":
            payload = json.loads(request.content)
            assert payload["backend"] == "brush" and payload["steps"] == 3000
            assert payload["evaluation_mode"] == "all"
            jobs.append({"id": jid, "session_id": sid, "status": "queued",
                         "config": {k:v for k,v in payload.items() if k != "session_id"}})
            return httpx.Response(201, json=jobs[-1])
        if path == f"/api/jobs/{jid}":
            return httpx.Response(200, json={"id": jid, "session_id": sid, "status": "succeeded"})
        if path.endswith("/artifacts"):
            return httpx.Response(200, json={"job_id": jid,
                "files": [{"name": "gaussians.ply", "bytes": len(ply)}] if has_ply else []})
        if path == f"/api/jobs/{jid}/artifacts/gaussians.ply":
            assert has_ply and request.headers["range"] == "bytes=0-16383"
            return httpx.Response(206, headers={"Content-Range": f"bytes 0-{len(ply)-1}/{len(ply)}",
                                               "Content-Length": str(len(ply))}, stream=httpx.ByteStream(ply))
        raise AssertionError(path)

    scan = Webscan(settings, store, httpx.Client(base_url=settings.webscan_url, transport=httpx.MockTransport(respond)))
    if lost_reply:
        with pytest.raises(ValueError, match="无法连接"):
            scan.import_views(aid)
        assert store.link("import:" + aid)["complete"] is False
    imported = scan.import_views(multi["id"])
    assert imported["session_id"] == sid and imported["asset_set_id"] == aid and imported["images"] == 12
    assert len([r for r in requests if r.url.path.endswith("/frames")]) == 12
    assert len([r for r in requests if r.url.path.endswith("/finalize")]) == 1
    before = len(requests)
    scan.import_views(multi["id"])
    assert [r.method for r in requests[before:]] == ["GET"]
    first = scan.start(sid, "train")
    assert scan.start(sid, "train") == first
    # A persisted intent and lost response recover the existing server-side job.
    store.link("train:train", {"session_id": sid})
    assert scan.by_request("train")["job_id"] == jid
    assert scan.start(sid, "train")["job_id"] == jid
    assert len([r for r in requests if r.url.path == "/api/jobs" and r.method == "POST"]) == 1
    with pytest.raises(ValueError, match="PLY"):
        scan.result(jid)
    has_ply = True
    result = scan.result(jid)
    assert result["job_id"] == jid and result["session_id"] == sid
    assert result["ply_vertex_count"] == 1
    assert result["viewer_url"].endswith(f"?p={sid}&j={jid}")
    assert result["files"][0]["name"] == "gaussians.ply"


def test_real_mcp_tool_schemas_and_calls(setup):
    settings, _, _, _ = setup
    async def check():
        creative, _ = create_server("creative", settings, 0)
        scan, _ = create_server("webscan", settings, 0)
        tools = await creative.list_tools()
        names = {tool.name for tool in tools}
        assert {"creative_get_job", "creative_generate_reference", "creative_get_request"} <= names
        tool = next(t for t in tools if t.name == "creative_generate_reference")
        assert set(tool.inputSchema["required"]) == {"prompt", "request_id"}
        result = await creative.call_tool("creative_health", {})
        # Real MCP SDK serialization, not a hand-written JSON-RPC imitation.
        assert "test-key" not in str(result)
        assert "cogview-3-flash" in str(result)
        assert len(await scan.list_tools()) == 7
    anyio.run(check)


@pytest.mark.parametrize("status,temporary", [(408, True), (429, True), (500, True), (502, True),
                                               (503, True), (504, True), (400, False), (401, False),
                                               (403, False), (404, False), (409, False), (422, False)])
def test_webscan_error_classification_never_replays_requests(setup, status, temporary):
    from graphics_mcp.webscan import TemporaryWebscanError
    settings, store, _, _ = setup
    requests = []
    def reject(request):
        requests.append(request)
        return httpx.Response(status, json={"message": "private-server-error"})
    scan = Webscan(settings, store, httpx.Client(base_url=settings.webscan_url, transport=httpx.MockTransport(reject)))
    # Even a retryable response to a mutation is returned once, not replayed by the adapter.
    with pytest.raises(ValueError) as error:
        scan.request("POST", "/api/jobs", json={})
    assert isinstance(error.value, TemporaryWebscanError) is temporary
    assert "private-server-error" not in str(error.value)
    assert len(requests) == 1


def test_webscan_network_failure_and_bad_json_are_distinct(setup):
    from graphics_mcp.webscan import TemporaryWebscanError
    settings, store, _, _ = setup
    def unavailable(request):
        raise httpx.ConnectError("private connection details", request=request)
    scan = Webscan(settings, store, httpx.Client(base_url=settings.webscan_url, transport=httpx.MockTransport(unavailable)))
    with pytest.raises(TemporaryWebscanError) as error:
        scan.status("a" * 32)
    assert "private" not in str(error.value)
    scan.client = httpx.Client(base_url=settings.webscan_url, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text="private invalid body")))
    with pytest.raises(ValueError) as error:
        scan.status("a" * 32)
    assert not isinstance(error.value, TemporaryWebscanError)
    assert "private" not in str(error.value)


def test_real_mcp_preserves_temporary_error_code(setup, monkeypatch):
    from graphics_mcp.webscan import TemporaryWebscanError
    settings, _, _, _ = setup
    def unavailable(*args):
        raise TemporaryWebscanError("本地重建服务暂不可用")
    monkeypatch.setattr(Webscan, "status", unavailable)
    async def check():
        app, _ = create_server("webscan", settings, 0)
        result = await app.call_tool("webscan_get_status", {"job_id": "a" * 32})
        assert "TEMPORARY_UNAVAILABLE" in str(result)
        assert "本地重建服务暂不可用" in str(result)
    anyio.run(check)


def test_disconnected_adjacent_pair_stops_before_appearance_review(setup, monkeypatch):
    _, store, fake, creative = setup
    ref = completed_reference(creative, store)
    job = creative.multiview(ref, "unmatched")
    pairs = [{"inliers": 45}, {"inliers": 0}]
    monkeypatch.setattr("graphics_mcp.creative.local_overlap", lambda folder: pairs)
    creative.execute(*store.claim())
    state = store.get(job["id"])
    assert state["status"] == "needs_review" and state["adjacent_overlap"] == pairs
    assert "2 对相邻视图中有 1 对" in state["message"] and "2–3" in state["message"]
    assert fake.reviews == 0


def test_optional_video_write_failure_allows_candidate_generation(setup, monkeypatch):
    _, store, fake, creative = setup
    ref = completed_reference(creative, store)
    jid = creative.multiview(ref, "full-disk")["id"]
    original = fake.orbit_views

    def with_source(spec, reference, checkpoint, *, record_source):
        record_source(b"test video", 12, list(range(12)))
        yield from original(spec, reference, checkpoint)

    def fail_save(*args):
        raise OSError("out of space")

    monkeypatch.setattr(fake, "orbit_views", with_source)
    monkeypatch.setattr(store, "save_orbit_source", fail_save)
    creative.execute(*store.claim())
    state = store.get(jid)
    assert state["status"] == "succeeded" and len(state["assets"]) == 12
    assert "orbit_source" not in state
