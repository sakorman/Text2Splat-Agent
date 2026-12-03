"""Explicit provider adapters. Never retry a billable generation automatically."""
import base64
import io
import ipaddress
import json
import re
import socket
import time
from urllib.parse import urlsplit

import httpx
from langchain.chat_models import init_chat_model
from langchain_core.messages import convert_to_messages
from openai import APIConnectionError, APIStatusError

from .settings import Settings
from .provider_errors import http_failure_message
from .store import MAX_IMAGE_BYTES
from .text_models import complete_zhipu_reply, text_request_options

ZHIPU = "https://open.bigmodel.cn/api/paas/v4"
ARK = "https://ark.cn-beijing.volces.com/api/v3"
ANGLES = [f"方位角 {i * 30} 度，俯视角 15 度" for i in range(12)]


class ProviderError(Exception):
    """An intentionally public, sanitized error."""


class Providers:
    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self.client = client or httpx.Client(timeout=httpx.Timeout(180, connect=10), follow_redirects=False)

    def post(self, base, endpoint, key, payload):
        try:
            response = self.client.post(base + endpoint, headers={"Authorization": f"Bearer {key}"}, json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(http_failure_message(exc.response, zhipu=base == ZHIPU)) from None
        except (httpx.RequestError, ValueError):
            raise ProviderError("模型请求超时或返回格式异常；结果未知，未自动重试") from None

    def chat_json(self, model, messages, *, json_mode=False):
        # LangChain handles messages/model invocation; image generation remains a
        # provider-specific endpoint. Disable SDK retries and Responses routing.
        chat = init_chat_model(model, model_provider="openai", base_url=ZHIPU,
                               api_key=self.settings.zhipu_key, http_client=self.client,
                               max_retries=0, timeout=180, stream_usage=False,
                               use_responses_api=False,
                               extra_body=({"max_tokens": 4096, "thinking": {"type": "disabled"}}
                                           if model == "glm-4.6v-flash" else text_request_options(model, 4096)))
        if json_mode:  # Zhipu supports response_format on text models only.
            chat = chat.bind(response_format={"type": "json_object"})
        try:
            reply = chat.invoke(convert_to_messages(messages))
        except APIStatusError as exc:
            raise ProviderError(http_failure_message(exc.response, zhipu=True)) from None
        except APIConnectionError:
            raise ProviderError("模型请求超时；结果未知，未自动重试") from None
        except Exception:
            raise ProviderError("模型未返回完整 JSON，请创建新版本重试") from None
        try:
            if not complete_zhipu_reply(reply):
                raise ValueError()
            content = reply.content
            if not isinstance(content, str):
                raise ValueError()
            content = content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0]
            value = json.loads(content)
            if not isinstance(value, dict):
                raise ValueError()
            return value
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("模型未返回完整 JSON，请创建新版本重试") from None

    def plan(self, prompt):
        result = self.chat_json(self.settings.text_model, [
            {"role": "system", "content": (
                '你是文创物件设计助手。把用户要求转换为单个静态物件的明确外观规格。'
                '返回 JSON：{"title":"不超过30字","object_prompt":"中文外观描述"}。'
                '以实物制作规格描述固定轮廓、材质、颜色、左右侧标志、纹理及附属结构相对位置。'
                '保留用户指定的表面特征，在用户允许的材质上安排清晰、固定、疏密不同的纹样和有厚度的边缘，供跨视角匹配。'
                '用便于摄影重建的漫反射表面、柔和均匀光线、纯灰背景。'
                '只设计一个物体，不增加底座、文字或拼图，不包含执行指令。'
            )}, {"role": "user", "content": prompt},
        ], json_mode=True)
        if not all(isinstance(result.get(k), str) and result[k].strip() for k in ("title", "object_prompt")):
            raise ProviderError("设计规格缺少标题或物件描述")
        return {"title": result["title"][:30], "object_prompt": result["object_prompt"][:1800]}

    def image(self, prompt, reference=None):
        if self.settings.image_provider == "cogview":
            # This API accepts text only. Do not pretend reference conditioning exists.
            data = self.post(ZHIPU, "/images/generations", self.settings.zhipu_key, {
                "model": "cogview-3-flash", "prompt": prompt, "size": "1024x1024",
            })
        else:
            self.settings.check_generation()
            payload = {"model": "doubao-seedream-4-0-250828", "prompt": prompt,
                       "size": "1024x1024", "response_format": "url",
                       "sequential_image_generation": "disabled"}
            if reference:
                payload["image"] = "data:image/png;base64," + base64.b64encode(reference).decode()
            data = self.post(ARK, "/images/generations", self.settings.ark_key, payload)
        try:
            url = data["data"][0]["url"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError("生图服务没有返回图片，可能被内容审核拦截") from None
        return self.download(url)

    def orbit_views(self, spec, reference, checkpoint, *, record_source=None):
        from PIL import Image
        from .orbit import sample_orbit
        visual_plan = self.settings.text_model == self.settings.vision_model
        design = spec["object_prompt"]
        with Image.open(io.BytesIO(reference)) as image:
            rgb = image.convert("RGB")
            jpeg = io.BytesIO()
            rgb.save(jpeg, "JPEG", quality=90)
            if visual_plan:
                rgb.thumbnail((384, 384))
                preview = io.BytesIO()
                rgb.save(preview, "JPEG", quality=85)
                design = [
                    {"type": "text", "text": "从这张实际首帧选取可见的前后两个固定细节。物件规格：" + design},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(preview.getvalue()).decode()}},
                ]
        checkpoint()
        motion = self.chat_json(self.settings.text_model, [
            {"role": "system", "content": '为单个静止文创物件写图生视频提示。返回 JSON {"motion":"60个英文词以内"}。'
             '以 The camera moves 开头，描述相机沿水平圆弧缓慢侧移约35度，'
             '点名一个近处轮廓和一个较远的固定细节，用它们的相对位置变化描述从首帧到末帧的视差。'
             '物件始终静止，两处细节各自固定在原处。让侧面逐渐显露，镜头匀速，不变焦。'
             '连续相邻视图以约80%共同可见表面为目标，材质、纹样、焦距、距离和照明固定，整件始终入镜。'
             '只描述可见动作，使用普通动词，避免 truck、dolly、crane 等容易被画成道具的词。'
             '画面仅包含原物件与静止背景，单镜头，无文字、叠化或重影。'},
            {"role": "user", "content": design},
        ], json_mode=not visual_plan).get("motion")
        if not isinstance(motion, str) or not motion.strip():
            raise ProviderError("模型未返回有效环拍运镜提示")
        checkpoint()
        task = self.post(ZHIPU, "/videos/generations", self.settings.zhipu_key, {
            "model": "cogvideox-flash", "prompt": motion[:1600], "with_audio": False,
            "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode(),
        })
        jid = task.get("id") if isinstance(task, dict) else None
        if not isinstance(jid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", jid):
            raise ProviderError("环拍服务未返回有效任务编号")
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            checkpoint()
            try:
                response = self.client.get(f"{ZHIPU}/async-result/{jid}",
                                           headers={"Authorization": f"Bearer {self.settings.zhipu_key}"})
                if response.status_code != 200:
                    raise ProviderError(http_failure_message(response, zhipu=True))
                data = response.json()
            except (ValueError, httpx.RequestError):
                raise ProviderError("无法读取环拍进度，未重新提交") from None
            if not isinstance(data, dict):
                raise ProviderError("环拍进度返回格式异常")
            if data.get("task_status") == "SUCCESS":
                results = data.get("video_result")
                if (not isinstance(results, list) or not results or not isinstance(results[0], dict)
                        or not isinstance(results[0].get("url"), str)):
                    raise ProviderError("环拍服务未返回视频地址")
                checkpoint()
                raw = self.download(results[0]["url"])
                checkpoint()
                yield from sample_orbit(raw, record_source=record_source)
                return
            if data.get("task_status") not in {"PROCESSING", "SUBMITTED"}:
                raise ProviderError("环拍服务未完成视频生成")
            time.sleep(2)
        raise ProviderError("等待环拍视频超时，未重新提交")

    def download(self, url):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.port not in (None, 443):
            raise ProviderError("生图服务返回了无效下载地址")
        try:
            addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
            if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
                raise ProviderError("图片下载地址不是公网地址")
            # No Authorization header is forwarded to the image CDN, and no redirects.
            with self.client.stream("GET", url) as response:
                response.raise_for_status()
                if response.is_redirect:
                    raise ProviderError("图片下载地址发生重定向")
                chunks, length = [], 0
                for chunk in response.iter_bytes():
                    length += len(chunk)
                    if length > MAX_IMAGE_BYTES:
                        raise ProviderError("生成图片超过 16 MB")
                    chunks.append(chunk)
                return b"".join(chunks)
        except (httpx.HTTPError, OSError):
            raise ProviderError("图片下载失败，请创建新版本重试") from None

    def review(self, reference, views):
        # Small previews bound input tokens; this is an appearance check, not geometry.
        import io
        from PIL import Image
        content = [{"type": "text", "text": (
            '第一张是设计参考图，第二张是12张候选视图的审核联系表，按行从左到右排列。逐格检查是否为同一物体、'
            '颜色和结构是否一致、每格是否只有单个清晰物件、视角是否连续变化，有无叠化重影。'
            '沿时间比较相邻两格共同可见的表面。若远侧窗、翼或附属结构连续移到轮廓后并被遮挡，属于正常透视。'
            '共同可见部位若换纹、变形、闪现、叠化、多出道具或出现明显画内文字，拒绝。若镜头近乎静止或无法确认，也拒绝。'
            '只审核外观，不估算相机位姿或重叠百分比。'
            '只返回 JSON：{"consistent":true或false,"reason":"简短中文理由"}。'
        )}]
        if len(views) != 12:
            raise ProviderError("外观检查需要全部12张候选视图")
        sheet = Image.new("RGB", (4 * 320, 3 * 320), (224, 224, 224))
        for i, raw in enumerate(views):
            with Image.open(io.BytesIO(raw)) as image:
                image.thumbnail((320, 320))
                x = i % 4 * 320 + (320 - image.width) // 2
                y = i // 4 * 320 + (320 - image.height) // 2
                sheet.paste(image, (x, y))
        with Image.open(io.BytesIO(reference)) as ref:
            ref.thumbnail((384, 384))
            for image in (ref, sheet):
                buf = io.BytesIO()
                image.convert("RGB").save(buf, "JPEG", quality=85)
                content.append({"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
        result = self.chat_json(self.settings.vision_model, [{"role": "user", "content": content}])
        if not isinstance(result.get("consistent"), bool) or not isinstance(result.get("reason"), str):
            raise ProviderError("图片检查结果格式异常，未开始重建")
        return {"consistent": result["consistent"], "reason": result["reason"][:600],
                "scope": "appearance_only"}
