import logging
import threading
from functools import partial

from .overlap import local_overlap
from .providers import ANGLES, ProviderError, Providers
from .settings import Settings
from .store import Store


class Cancelled(Exception):
    pass


class Creative:
    def __init__(self, settings: Settings, store: Store, providers=None):
        self.settings, self.store = settings, store
        self.providers = providers or Providers(settings)
        self.stop = threading.Event()
        self.thread = None

    def health(self):
        issue = self.settings.generation_config_error()
        provider = self.settings.image_provider
        models = {"cogview": "cogview-3-flash", "seedream": "doubao-seedream-4-0-250828"}
        return {"configured": issue is None, "configuration_error": issue,
                "image_provider": provider if provider in models else None,
                "worker_running": self.thread is not None and self.thread.is_alive() and not self.stop.is_set(),
                "paid_enabled": self.settings.allow_paid, "reference_conditioned": provider in models,
                "multiview_model": "cogvideox-flash" if provider == "cogview" else models.get(provider),
                "text_model": self.settings.text_model, "vision_model": self.settings.vision_model,
                "image_model": models.get(provider)}

    def reference(self, prompt, request_id):
        self.settings.check_generation()
        if not isinstance(prompt, str) or not 2 <= len(prompt.strip()) <= 2000:
            raise ValueError("请提供 2–2000 字的物件描述")
        return self.store.submit(request_id, "reference", {"prompt": prompt.strip()})

    def multiview(self, reference_id, request_id):
        self.settings.check_generation()
        manifest = self.store.manifest(reference_id)
        if manifest["kind"] != "reference":
            raise ValueError("需要已完成的参考图集合")
        return self.store.submit(request_id, "multiview", {"reference_id": reference_id})

    def checkpoint(self, jid):
        if self.stop.is_set() or self.store.get(jid)["status"] == "cancelled":
            raise Cancelled()

    def record_orbit(self, jid, raw, total, selected):
        self.checkpoint(jid)
        try:
            self.store.save_orbit_source(jid, raw, total, selected)
        except OSError:
            logging.getLogger(__name__).warning("Could not retain orbit video for offline analysis")

    def execute(self, jid, kind, payload):
        try:
            self.checkpoint(jid)
            if kind == "reference":
                self.store.update(jid, stage="planning", message="正在整理物件设计")
                spec = self.providers.plan(payload["prompt"])
                self.checkpoint(jid)
                self.store.update(jid, stage="reference", message="正在生成参考图", spec=spec)
                raw = self.providers.image(spec["object_prompt"] + "。单张完整物件摄影，三分之四前视角，物体完整入镜，画面四周留白。")
                self.checkpoint(jid)
                asset = self.store.save_image(jid, 0, raw, label="参考图")
                manifest = {"kind": kind, "spec": spec, "assets": [asset], "provider": self.settings.image_provider}
            else:
                reference_id = payload["reference_id"]
                state = self.store.get(reference_id)
                if state["status"] != "succeeded" or state.get("asset_set_id") != reference_id:
                    raise ValueError("参考图任务尚未成功，未生成候选视图")
                reference = self.store.manifest(reference_id)
                reference_assets = reference.get("assets")
                if (reference.get("kind") != "reference" or not isinstance(reference_assets, list)
                        or len(reference_assets) != 1 or reference_assets != state.get("assets")):
                    raise ValueError("参考图清单与已完成任务不一致，未生成候选视图")
                ref_raw = self.store.read_saved_image(reference_id, 0, reference_assets[0], label="参考图")
                spec = reference["spec"]
                assets, views = [], []
                seen = {}
                is_orbit = self.settings.image_provider == "cogview"
                if is_orbit:
                    stream = self.providers.orbit_views(
                        spec, ref_raw, lambda: self.checkpoint(jid),
                        record_source=partial(self.record_orbit, jid),
                    )
                for index, angle in enumerate(ANGLES):
                    self.checkpoint(jid)
                    self.store.update(jid, stage="multiview", message=f"正在生成视图 {index + 1}/12", assets=assets)
                    if is_orbit:
                        raw = next(stream)
                    else:
                        prompt = (spec["object_prompt"] + f"。拍摄同一个物件，{angle}。仅改变相机位置，保持形状、纹理、"
                              "颜色、光照不变。单张图片，不要拼图。物体完整入镜、居中、四周留白，无道具。")
                        raw = self.providers.image(prompt, ref_raw)
                    self.checkpoint(jid)
                    assets.append(self.store.save_image(jid, index, raw, label=f"第 {index + 1} 张候选视图"))
                    self.checkpoint(jid)
                    digest = assets[-1]["sha256"]
                    if digest in seen:
                        # Pixels are normalized by save_image; PNG encoding/metadata cannot hide duplicates.
                        self.store.update(jid, status="needs_review", stage="multiview", assets=assets,
                                          message=f"第 {index + 1} 张视图与第 {seen[digest] + 1} 张重复，"
                                                  "已停止后续生成，未开始重建。请调整描述后重试。")
                        return
                    seen[digest] = index
                    views.append(self.store.read_saved_image(jid, index, assets[-1]))
                    self.store.update(jid, assets=assets)
                self.checkpoint(jid)
                overlap = None
                if is_orbit:
                    self.store.update(jid, stage="multiview", message="正在匹配相邻视图的共同特征")
                    overlap = local_overlap(self.store.directory(jid))
                    self.checkpoint(jid)
                    missing = [f"{i}–{i + 1}" for i, pair in enumerate(overlap or [], start=1) if pair["inliers"] == 0]
                    if missing:
                        self.store.update(jid, status="needs_review", stage="multiview", assets=assets,
                                          adjacent_overlap=overlap,
                                          message=f"{len(overlap)} 对相邻视图中有 {len(missing)} 对缺少经几何验证的共同特征"
                                                  f"（视图编号 {', '.join(missing)}）。请重新生成。")
                        return
                self.store.update(jid, stage="review", message="正在检查物件外观一致性")
                review = self.providers.review(ref_raw, views)
                self.checkpoint(jid)
                manifest = {"kind": kind, "spec": spec, "assets": assets, "review": review,
                            "provider": self.settings.image_provider, "reference_id": payload["reference_id"],
                            "geometry_verified": False, "reference_conditioned": True, "adjacent_overlap": overlap,
                            "view_source": "reference_video_frames" if is_orbit else "reference_conditioned_images"}
            self.checkpoint(jid)
            self.store.save_manifest(jid, manifest)
            self.store.update(jid, status="succeeded", stage="complete", message="图片已生成", asset_set_id=jid,
                              assets=manifest["assets"], spec=spec, review=manifest.get("review"),
                              adjacent_overlap=manifest.get("adjacent_overlap"))
        except Cancelled:
            self.store.update(jid, status="cancelled", message="已取消，后续生成不会继续")
        except (ProviderError, ValueError) as exc:
            self.store.update(jid, status="failed", message=str(exc)[:600])
        except Exception:
            # Provider URLs, request headers and response bodies must not reach logs/UI.
            self.store.update(jid, status="failed", message="本地图片处理失败，请检查图片格式及服务配置")

    def start(self):
        self.store.recover()
        def run():
            while not self.stop.is_set():
                task = None
                try:
                    task = self.store.claim()
                    if task:
                        self.execute(*task)
                    else:
                        self.stop.wait(0.25)
                except Exception:
                    # A claim may have committed before its acknowledgement was
                    # lost. Only poll for queued work; never replay a running job.
                    logging.getLogger(__name__).warning("Image worker operation failed; continuing without replay")
                    if task:
                        try:
                            self.store.update(task[0], status="failed",
                                              message="本地生成处理未完成，请检查服务与存储；没有自动重发模型请求。")
                        except Exception:
                            logging.getLogger(__name__).warning("Could not persist image task failure; saved task retained")
                    # Back off even if the database stays unavailable; shutdown
                    # can interrupt this wait. Startup recovery still fails fast.
                    self.stop.wait(0.25)
        self.thread = threading.Thread(target=run, name="creative-worker", daemon=True)
        self.thread.start()

    def cancel(self, job_id):
        return self.store.update(job_id, status="cancelled", message="已停止后续步骤；已发送的模型请求可能仍由供应商完成")
