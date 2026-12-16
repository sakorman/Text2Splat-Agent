from copy import deepcopy
import json

from langchain_core.messages import AIMessage, HumanMessage
import pytest

from text2splat.chat import chat_context
from text2splat.context import size
from text2splat.tools import ToolFailure


def turn(index, message="讨论物件", assistant="方案二：青瓷小鸟，底座刻松针纹。", status="COMPLETED"):
    return dict(id=str(index), status=status, message=message, assistant=assistant)


def excerpts(messages):
    for message in messages:
        if "较早对话的摘录" in str(message.content):
            return json.loads(message.content.split("\n", 1)[1])["recent_earlier_turns"]
    return []


def test_complete_conversation_is_kept_when_it_fits_even_after_six_turns():
    previous = [turn(i, message=f"讨论第 {i} 个细节") for i in range(9)]
    original = deepcopy(previous)
    current = turn("current", message="继续讨论方案二，先不要生成")
    messages, stats = chat_context(current, previous, [], None)
    assert messages[1:-1] == [m for item in previous for m in (
        HumanMessage(item["message"]), AIMessage(item["assistant"]))]
    assert messages[-1].content == current["message"]
    assert stats["droppedTurns"] == 0 and not stats["compressed"]
    assert size(messages) == stats["beforeCharacters"] == stats["afterCharacters"]
    assert previous == original and not excerpts(messages)


def test_large_memory_does_not_displace_complete_chat_history():
    previous = [turn(i) for i in range(9)]
    messages, stats = chat_context(turn("current"), previous,
                                   [{"id": "pref:large", "value": "历史偏好" * 4000}], None)
    assert stats["droppedTurns"] == stats["memoryItems"] == 0
    assert messages[1].content == previous[0]["message"]
    assert len([m for m in messages if isinstance(m, AIMessage)]) == len(previous)
    assert stats["compressed"] and size(messages) <= 12000


def test_old_turn_excerpts_preserve_both_sides_and_mark_truncation():
    previous = [turn("old", "旧设计问题" * 100, "底座刻松针纹。" + "长讨论" * 1200),
                turn("recent", "改用哑光釉", "保留松针纹并使用哑光釉。")]
    messages, stats = chat_context(turn("current", "继续讨论，不要生成"), previous, [], None, budget=1800)
    records = excerpts(messages)
    assert records == [{"turn_id": "old", "status": "COMPLETED",
                        "request": previous[0]["message"][:160],
                        "assistant": previous[0]["assistant"][:240],
                        "request_truncated": True, "assistant_truncated": True}]
    assert [m.content for m in messages[-3:-1]] == [previous[-1]["message"], previous[-1]["assistant"]]
    assert stats["droppedTurns"] == stats["excerptTurns"] == 1
    assert stats["excerptSourceIds"] == ["old"] and size(messages) <= 1800
    assert json.loads(messages[0].content.split("\n", 1)[1])["history_incomplete"] is True


def test_excerpts_cannot_crowd_out_recent_complete_turns_or_current_job():
    previous = [turn(i, "旧问题" * 400, "旧回答" * 1500) for i in range(12)]
    previous.append(turn("latest", "保留此轮用户要求" * 25, "保留此轮完整方案" * 40))
    job = dict(id="a" * 32, status="MULTIVIEW", message="实验性候选视图", prompt="青瓷小鸟")
    current = turn("current", "这次先聊聊")
    messages, stats = chat_context(current, previous, [], job, budget=2300)
    assert [m.content for m in messages[-3:]] == [previous[-1]["message"], previous[-1]["assistant"], current["message"]]
    assert json.loads(messages[0].content.split("\n", 1)[1])["current_generation"] == job
    assert size(messages) <= 2300 and stats["droppedTurns"] == 12
    assert stats["excerptTurns"] < 8
    assert stats["excerptSourceIds"] == [r["turn_id"] for r in excerpts(messages)]


def test_failed_turn_excerpt_does_not_invent_a_completed_answer():
    previous = [turn("failed", "问题" * 800, "", status="FAILED")]
    messages, stats = chat_context(turn("current"), previous, [], None, budget=1200)
    record, = excerpts(messages)
    assert record["status"] == "FAILED" and record["assistant"] == ""
    assert record["request_truncated"] and not record["assistant_truncated"]
    assert stats["droppedTurns"] == 1


def test_current_message_is_never_truncated_to_fit():
    with pytest.raises(ToolFailure, match="当前消息和必要状态"):
        chat_context(turn("current", "当前要求" * 500), [], [], None, budget=1000)


def test_current_generation_includes_stage_review_and_generated_views_when_present():
    job = dict(
        id="a" * 32,
        status="NEEDS_REVIEW",
        stage="review",
        message="部分视图纹理变化",
        prompt="青瓷小鸟",
        review={"consistent": False, "reason": "第 5 张视图翅膀花纹偏移"},
        viewAssets=[{"url": f"/api/graphics/assets/{'b' * 32}/{i:02d}.png"} for i in range(12)],
    )
    messages, _ = chat_context(turn("current", "为什么失败了？"), [], [], job)
    facts = json.loads(messages[0].content.split("\n", 1)[1])["current_generation"]
    assert facts["stage"] == "review"
    assert facts["review"] == {"consistent": False, "reason": "第 5 张视图翅膀花纹偏移"}
    assert facts["generatedViews"] == 12


def test_chat_context_provides_grounded_photo_reconstruction_workflow():
    messages, _ = chat_context(turn("current", "我拍了 12 张照片，要在哪里导入重建？"), [], [], None)
    facts = json.loads(messages[0].content.split("\n", 1)[1])
    workflow = facts["photo_reconstruction_workflow"]
    assert "Web Scan" in workflow["location"]
    assert any("新建采集" in step for step in workflow["steps"])
    assert any("导入照片" in step for step in workflow["steps"])
    assert any("完成并重建" in step for step in workflow["steps"])


def test_chat_context_provides_grounded_download_formats_and_artifacts():
    # 1. Blank session facts include supported download formats
    messages, _ = chat_context(turn("current", "完成后能下载什么格式？"), [], [], None)
    root_facts = json.loads(messages[0].content.split("\n", 1)[1])
    formats = root_facts["supported_download_formats"]
    assert "Gaussian PLY" in formats["primary"]
    assert "Splat" in formats["web_view"]
    assert "GLB" in formats["unsupported_mesh_formats"]

    # 2. Completed job includes downloadable_files and ply_vertex_count
    job = dict(
        id="a" * 32,
        status="READY",
        mode="THREE_D",
        reconstructionId="b" * 32,
        sessionId="c" * 32,
        result={
            "job_id": "b" * 32,
            "session_id": "c" * 32,
            "ply_vertex_count": 20026,
            "files": [
                {"name": "gaussians.ply", "bytes": 204800, "url": "/download/gaussians.ply"},
                {"name": "preview.splat", "bytes": 102400, "url": "/download/preview.splat"},
                {"name": "cameras.json", "bytes": 1024, "url": "/download/cameras.json"},
                {"name": "report.json", "bytes": 2048, "url": "/download/report.json"},
            ],
            "viewer_url": "/viewer/index.html",
        },
        prompt="青瓷小鸟",
    )
    messages, _ = chat_context(turn("current", "这次作品可以下载什么？"), [], [], job)
    facts = json.loads(messages[0].content.split("\n", 1)[1])["current_generation"]
    assert facts["ply_vertex_count"] == 20026
    assert [f["name"] for f in facts["downloadable_files"]] == [
        "gaussians.ply", "preview.splat", "cameras.json", "report.json"
    ]


def test_chat_context_provides_available_actions_including_standalone_preview():
    # 1. READY job with viewer_url includes 「打开完整预览」
    job_ready = dict(
        id="a" * 32,
        status="READY",
        mode="THREE_D",
        reconstructionId="b" * 32,
        sessionId="c" * 32,
        result={
            "job_id": "b" * 32,
            "session_id": "c" * 32,
            "ply_vertex_count": 20026,
            "files": [{"name": "gaussians.ply", "bytes": 204800, "url": "/download/gaussians.ply"}],
            "viewer_url": "/viewer/index.html",
        },
        prompt="青瓷小鸟",
    )
    messages, _ = chat_context(turn("current", "哪里能单独打开预览？"), [], [], job_ready)
    facts = json.loads(messages[0].content.split("\n", 1)[1])
    assert any("打开完整预览" in a for a in facts["available_actions"])
    assert any("保存截图" in a for a in facts["available_actions"])

    # 2. Running job includes 「取消生成」
    job_running = dict(id="b" * 32, status="MULTIVIEW", prompt="青瓷小鸟")
    messages, _ = chat_context(turn("current", "可以取消吗？"), [], [], job_running)
    facts = json.loads(messages[0].content.split("\n", 1)[1])
    assert any("取消生成" in a for a in facts["available_actions"])


def test_chat_context_provides_multiple_generation_attempts_and_cancelled_status():
    job1 = {"id": "1" * 32, "status": "FAILED", "message": "服务繁忙，生成已中断", "prompt": "青瓷小鸟"}
    job2 = {"id": "2" * 32, "status": "CANCELLED", "message": "已取消生成", "prompt": "青瓷小鸟"}

    # 1. Querying with both jobs in history
    messages, _ = chat_context(turn("current", "只查看刚才两次生成尝试，分别简述第一次和第二次的结果"), [], [], [job1, job2])
    facts = json.loads(messages[0].content.split("\n", 1)[1])
    assert facts["current_generation"]["status"] == "CANCELLED"
    assert facts["current_generation"]["status_description"] == "已取消生成"
    attempts = facts["generation_attempts"]
    assert len(attempts) == 2
    assert attempts[0]["status"] == "FAILED" and attempts[0]["status_description"] == "生成失败"
    assert attempts[1]["status"] == "CANCELLED" and attempts[1]["status_description"] == "已取消生成"

    # 2. Querying with single cancelled job
    messages, _ = chat_context(turn("current", "最近一次生成任务现在的状态"), [], [], job2)
    single_facts = json.loads(messages[0].content.split("\n", 1)[1])
    assert single_facts["current_generation"]["status"] == "CANCELLED"
    assert single_facts["current_generation"]["status_description"] == "已取消生成"

