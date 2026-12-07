"""MCP 客户端和拍照 server 的测试：真的拉起 server 子进程走一遍 stdio。"""

import numpy as np
import sys

import numpy as np
import pytest

from conftest import PROJECT_ROOT
from voice_assistant.config import McpConfig, McpServerConfig
from voice_assistant.mcp import server_basics
from voice_assistant.mcp.client import McpError, Toolbox


def builtin() -> McpConfig:
    return McpConfig(servers={"vision": McpServerConfig()})


@pytest.fixture
def toolbox(tmp_path):
    box = Toolbox(builtin(), env={"VA_VAR_DIR": str(tmp_path)})
    yield box
    box.close()


def test_the_builtin_server_offers_a_photo_tool(toolbox):
    toolbox.start()

    assert toolbox.errors == {}
    tools = {tool["function"]["name"]: tool["function"] for tool in toolbox.tools}
    assert sorted(tools) == ["vision_see_recent", "vision_take_photo"]
    for name in tools:
        assert tools[name]["parameters"]["type"] == "object"
    assert "看" in tools["vision_take_photo"]["description"]
    assert "刚才" in tools["vision_see_recent"]["description"]  # 回看：问“刚才发生了什么”时用


def test_without_camera_permission_the_tool_says_so_instead_of_crashing(toolbox):
    # ZCode 的 shell 没有相机权限；有权限的机器上这一步返回的是图片
    toolbox.start()
    outcome = toolbox.call("vision_take_photo", {})

    assert outcome.images == []
    assert "拍不了" in outcome.text


def test_a_server_that_wont_start_is_reported_and_does_not_block_others(tmp_path):
    config = McpConfig(
        servers={
            "broken": McpServerConfig(command=sys.executable, args=["-c", "raise SystemExit(2)"]),
            "vision": McpServerConfig(),
        }
    )
    box = Toolbox(config, env={"VA_VAR_DIR": str(tmp_path)})
    try:
        box.start()
        assert "vision_take_photo" in [tool["function"]["name"] for tool in box.tools]
        assert "broken" in box.errors and "vision" not in box.errors
    finally:
        box.close()


def test_after_close_the_toolbox_is_dead(tmp_path):
    box = Toolbox(builtin(), env={"VA_VAR_DIR": str(tmp_path)})
    box.start()
    box.close()

    with pytest.raises(McpError):
        box.call("vision_take_photo", {})


def test_camera_survives_a_failed_read(monkeypatch):
    """一次读取失败只关掉重开，绝不能死锁（原来在锁里调 close()，锁不可重入，整个 server 卡死）。"""
    from voice_assistant.mcp import server_vision
    from voice_assistant.vision.camera import CameraError as CameraReadError

    class FlakyCamera:
        def __init__(self):
            self.reads = 0
            self.opened = 0

        def __enter__(self):
            self.opened += 1
            return self

        def __exit__(self, *exc_info):
            pass

        def read(self):
            self.reads += 1
            if self.reads == 1:
                raise CameraReadError("闪了一下")
            return "frame"

    flaky = FlakyCamera()
    monkeypatch.setattr(server_vision, "OpenCVCamera", lambda *args, **kwargs: flaky)
    cam = server_vision.Camera()

    with pytest.raises(CameraReadError):
        cam.read()  # 第一次读：失败
    assert cam.read() == "frame"  # 第二次读：自动重开，还能出画面（没修的话这里永久卡死）


def test_a_single_bad_frame_does_not_kill_the_camera(monkeypatch):
    import cv2 as _cv2

    from voice_assistant.vision.camera import OpenCVCamera

    class FlakyCapture:
        def __init__(self):
            self.reads = 0

        def isOpened(self):
            return True

        def set(self, *args):
            pass

        def read(self):
            self.reads += 1
            if self.reads == 2:
                return False, None  # 中间偶发一帧坏帧
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(_cv2, "VideoCapture", lambda *args, **kwargs: FlakyCapture())
    with OpenCVCamera(0) as camera:
        assert camera.read() is not None  # 坏帧跳过，照常出画面


def test_take_photo_reports_who_the_camera_sees(monkeypatch, tmp_path):
    """拍照结果带上后台识别出的身份：模型才能回答“看看我是谁”。"""
    import time

    from voice_assistant.mcp import server_vision

    class FakeCamera:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            pass

        def read(self):
            return np.zeros((120, 160, 3), dtype=np.uint8)

    monkeypatch.setattr(server_vision, "OpenCVCamera", lambda *args, **kwargs: FakeCamera())
    monkeypatch.setattr(server_vision, "_VAR_DIR", tmp_path)
    monkeypatch.setattr(server_vision, "_face_loop", False)

    blocks = server_vision.take_photo()
    assert "拍摄成功" in blocks[0].text and "识别到" not in blocks[0].text  # 没启用人脸就不提身份

    monkeypatch.setattr(server_vision, "_face_loop", True)
    server_vision.presence.update("小张", time.time() - 32)
    text = server_vision.take_photo()[0].text
    assert "当前镜头前识别到的人：小张，在场约 32 秒。" in text

    server_vision.presence.update(None, None)
    assert "没有识别到已注册的人" in server_vision.take_photo()[0].text


def test_engine_watch_demands_a_rebuild_on_constant_scores():
    from voice_assistant.mcp import server_vision
    from voice_assistant.face import NO_FACE

    watch = server_vision.EngineWatch(ticks=3, min_interval=0.0)

    assert not watch.note(0.111, recognized=False)
    assert not watch.note(0.111, recognized=False)
    assert watch.note(0.111, recognized=False)  # 有脸但分数恒定不变：引擎坏了，该重建
    assert not watch.note(0.111, recognized=False)  # 刚重建过：重新计数

    watch = server_vision.EngineWatch(ticks=3, min_interval=0.0)
    for score in (0.2, 0.18, 0.22, 0.19, 0.21, 0.2):
        assert not watch.note(score, recognized=False)  # 真人的分数每帧都有噪声，不会分毫不差

    assert not watch.note(0.9, recognized=True)  # 认出来了：健康路径
    assert not watch.note(NO_FACE, recognized=False)  # 没看到脸：也不计数


def test_an_image_tool_result_reaches_the_client():
    fake = PROJECT_ROOT / "tests" / "fake_mcp_server.py"
    config = McpConfig(servers={"fake": McpServerConfig(command=sys.executable, args=["-I", str(fake)])})
    box = Toolbox(config)
    try:
        box.start()

        assert [tool["function"]["name"] for tool in box.tools] == ["fake_get_color"]
        outcome = box.call("fake_get_color", {})
        assert outcome.text == "图片是红色方块"
        assert outcome.images[0][1] == "image/jpeg"
        assert len(outcome.images[0][0]) > 100  # 是真 jpeg，不是占位字节
    finally:
        box.close()


# ---- memory server：语义关掉时也要能记 / 查 / 删（真子进程） ----


def test_the_memory_server_stores_and_retrieves(tmp_path):
    env = {
        "VA_VAR_DIR": str(tmp_path),
        "VA_MODELS_DIR": str(tmp_path / "models"),
        "VA_MEMORY_SEMANTIC": "0",
    }
    box = Toolbox(McpConfig(servers={"memory": McpServerConfig()}), env=env)
    try:
        box.start()
        assert sorted(tool["function"]["name"] for tool in box.tools) == [
            "memory_forget",
            "memory_get_profile",
            "memory_remember",
            "memory_remove_profile",
            "memory_search_memory",
            "memory_update_profile",
        ]

        assert "已记住" in box.call("memory_remember", {"text": "周末要改简历"}).text
        assert "已记住" in box.call("memory_update_profile", {"key": "职业", "value": "开发者"}).text
        assert "职业：开发者" in box.call("memory_get_profile", {}).text

        hits = box.call("memory_search_memory", {"query": "简历"}).text
        assert "周末要改简历" in hits and "id:" in hits
        memory_id = hits.split("id: ")[1].split("）")[0]
        assert box.call("memory_forget", {"memory_id": memory_id}).text.startswith("已删除记忆")
        assert "周末要改简历" not in box.call("memory_search_memory", {"query": "简历"}).text
        assert (tmp_path / "memory" / "memories.json").exists()
    finally:
        box.close()


def test_the_memory_server_semantic_search_with_the_real_model(tmp_path):
    """真 bge 模型的语义检索：换个说法问，命中的也该是最相关那条。"""
    model_dir = PROJECT_ROOT / "models" / "text-embedding"
    if not (model_dir / "model.onnx").exists():
        pytest.skip("还没下载文本嵌入模型：uv run va models download text-embedding")
    env = {
        "VA_VAR_DIR": str(tmp_path),
        "VA_MODELS_DIR": str(PROJECT_ROOT / "models"),
        "VA_MEMORY_SEMANTIC": "1",
    }
    box = Toolbox(McpConfig(servers={"memory": McpServerConfig()}), env=env)
    try:
        box.start()
        box.call("memory_remember", {"text": "周末要改简历"})
        box.call("memory_remember", {"text": "喜欢喝美式咖啡"})
        hits = box.call("memory_search_memory", {"query": "周末的任务安排"}).text
        assert "周末要改简历" in hits.split("\n")[0]  # 最相关的一条排最前
    finally:
        box.close()


# ---- basics server：记事走真子进程，天气只测不联网的部分 ----


def test_the_basics_server_offers_its_tools(tmp_path):
    box = Toolbox(McpConfig(servers={"basics": McpServerConfig()}), env={"VA_VAR_DIR": str(tmp_path)})
    try:
        box.start()
        assert sorted(tool["function"]["name"] for tool in box.tools) == [
            "basics_add_note",
            "basics_change_volume",
            "basics_delete_note",
            "basics_get_volume",
            "basics_get_weather",
            "basics_list_notes",
            "basics_set_volume",
        ]
    finally:
        box.close()


def test_notes_go_through_a_real_server(tmp_path):
    box = Toolbox(McpConfig(servers={"basics": McpServerConfig()}), env={"VA_VAR_DIR": str(tmp_path)})
    try:
        box.start()
        assert "记下了：「改简历」" in box.call("basics_add_note", {"text": "改简历"}).text
        assert "记下了：「交电费」" in box.call("basics_add_note", {"text": "交电费"}).text
        listed = box.call("basics_list_notes", {}).text
        assert listed.index("交电费") < listed.index("改简历")  # 最新的一条是 1
        assert box.call("basics_delete_note", {"number": 1}).text == "删掉了：「交电费」（还剩 1 条）"
        after = box.call("basics_list_notes", {}).text
        assert "改简历" in after and "交电费" not in after
        assert (tmp_path / "notes.json").exists()
    finally:
        box.close()


def test_the_weather_needs_a_city(monkeypatch):
    def boom(url):
        raise AssertionError("没有城市就不该联网")

    monkeypatch.setattr(server_basics, "_fetch", boom)
    assert "默认城市" in server_basics.weather_text("")


def test_the_weather_text_formats_the_forecast(monkeypatch):
    def fake_fetch(url):
        if "geocoding" in url:
            return {"results": [{"name": "北京", "latitude": 39.9, "longitude": 116.4}]}
        return {
            "current": {
                "temperature_2m": 2.4,
                "apparent_temperature": -1.8,
                "weather_code": 3,
                "wind_speed_10m": 5.6,
                "relative_humidity_2m": 59,
            },
            "daily": {
                "time": ["2026-12-06", "2026-12-07"],
                "weather_code": [80, 71],
                "temperature_2m_max": [4.9, 1.2],
                "temperature_2m_min": [-1.1, -4.3],
                "precipitation_probability_max": [90, 60],
            },
        }

    monkeypatch.setattr(server_basics, "_fetch", fake_fetch)
    text = server_basics.weather_text("北京")
    assert "北京现在 2°C（体感 -2°C），阴，风 6 km/h，湿度 59%。" in text
    assert "今天 -1 到 5°C，小阵雨，降水概率 90%。" in text
    assert "明天 -4 到 1°C，小雪，降水概率 60%。" in text


def test_an_unknown_city_is_reported(monkeypatch):
    monkeypatch.setattr(server_basics, "_fetch", lambda url: {})
    assert "查不到城市" in server_basics.weather_text("亚特兰蒂斯")


def test_a_network_failure_is_reported(monkeypatch):
    def boom(url):
        raise OSError("断网了")

    monkeypatch.setattr(server_basics, "_fetch", boom)
    text = server_basics.weather_text("北京")
    assert "查不到「北京」的天气" in text and "断网了" in text


def test_notes_add_list_and_delete(tmp_path):
    path = tmp_path / "notes.json"
    assert server_basics.list_notes_text(path) == "还没有记过任何事。"
    server_basics.add_note_text(path, "买牛奶")
    server_basics.add_note_text(path, "交电费")
    listed = server_basics.list_notes_text(path)
    assert "1. [" in listed and listed.index("交电费") < listed.index("买牛奶")
    filtered = server_basics.list_notes_text(path, query="牛奶")
    assert "买牛奶" in filtered and "交电费" not in filtered
    assert "没有包含" in server_basics.list_notes_text(path, query="没记过的词")
    assert server_basics.delete_note_number(path, 1) == "删掉了：「交电费」（还剩 1 条）"
    assert server_basics.delete_note_number(path, 5).startswith("编号要在 1 到 1 之间")
    assert server_basics.add_note_text(path, "   ") == "要记的内容是空的。"


def test_a_corrupted_notes_file_is_treated_as_empty(tmp_path):
    path = tmp_path / "notes.json"
    path.write_text("{坏了", encoding="utf-8")

    assert server_basics.list_notes_text(path) == "还没有记过任何事。"
    server_basics.add_note_text(path, "新的")
    assert "新的" in server_basics.list_notes_text(path)


# ---- 音量：只测逻辑，不真动系统音量 ----


def test_volume_reading_parses_osascript_output(monkeypatch):
    monkeypatch.setattr(
        server_basics, "_run_osascript", lambda script: "output volume:60, input volume:50, alert volume:74, output muted:false"
    )
    assert server_basics._read_volume() == (60, False)
    assert server_basics.get_volume_text() == "系统音量 60/100"

    monkeypatch.setattr(
        server_basics, "_run_osascript", lambda script: "output volume:0, input volume:50, alert volume:74, output muted:true"
    )
    assert server_basics.get_volume_text() == "系统音量 0/100，已静音"


def test_volume_set_and_change_are_clamped_and_reported(monkeypatch):
    scripts = []
    monkeypatch.setattr(server_basics, "_run_osascript", lambda script: scripts.append(script) or "")
    monkeypatch.setattr(server_basics, "_read_volume", lambda: (40, False))

    assert server_basics.set_volume_level(60) == "音量已调到 60/100"
    assert scripts[-1] == "set volume output volume 60"
    assert server_basics.set_volume_level(150) == "音量要是 0 到 100 的整数。"
    assert server_basics.set_volume_level("50") == "音量要是 0 到 100 的整数。"

    assert server_basics.change_volume_amount(25) == "音量从 40 调到 65/100"
    monkeypatch.setattr(server_basics, "_read_volume", lambda: (90, False))
    assert server_basics.change_volume_amount(50) == "音量从 90 调到 100/100（已经到头了）"
    monkeypatch.setattr(server_basics, "_read_volume", lambda: (30, True))
    assert "静音" in server_basics.change_volume_amount(20)
    assert server_basics.change_volume_amount(0) == "变化量要是非 0 的整数：大一点用正数，小一点用负数。"


def test_volume_failures_are_reported(monkeypatch):
    def boom(script):
        raise RuntimeError("没有授权")

    monkeypatch.setattr(server_basics, "_run_osascript", boom)
    assert "读不了音量" in server_basics.get_volume_text()
    assert "调不了音量" in server_basics.set_volume_level(30)


# ---- vision server：画面缓存（帧的写入、采样、清理） ----


def test_frame_cache_samples_evenly_across_the_window(tmp_path):
    import cv2
    import time as _time

    from voice_assistant.mcp.server_vision import FrameCache

    cache = FrameCache(tmp_path / "frames", window_seconds=30, keep_seconds=70, sample_count=4, width=160)
    now = 1_000_000.0
    for i in range(30):  # 每秒一帧，共 30 秒
        frame = np.full((72, 128, 3), (i * 8) % 255, dtype=np.uint8)
        cache.add(frame, ts=now - 29 + i)

    sampled = cache.sample(now=now)

    assert len(sampled) == 4
    times = [ts for ts, _ in sampled]
    assert times == sorted(times)  # 从旧到新
    assert times[0] >= now - 30 and times[-1] <= now  # 全落在窗口里
    assert all(data[:2] == b"\xff\xd8" for _, data in sampled)  # 是真 JPEG


def test_frame_cache_prunes_frames_outside_the_keep_window(tmp_path):
    import cv2
    import time as _time

    from voice_assistant.mcp.server_vision import FrameCache

    cache = FrameCache(tmp_path / "frames", keep_seconds=70)
    now = 1_000_000.0
    cache.add(np.zeros((8, 8, 3), dtype=np.uint8), ts=now - 100)  # 远超 keep 窗口的旧帧
    cache.add(np.zeros((8, 8, 3), dtype=np.uint8), ts=now - 5)
    cache.add(np.zeros((8, 8, 3), dtype=np.uint8), ts=now - 1)  # 触发一次清理

    remaining = list((tmp_path / "frames").glob("frame-*.jpg"))
    assert len(remaining) == 2  # 100 秒前的那帧被清掉了


def test_see_recent_without_a_camera_says_so_gracefully(tmp_path):
    box = Toolbox(McpConfig(servers={"vision": McpServerConfig()}), env={"VA_VAR_DIR": str(tmp_path)})
    try:
        box.start()
        outcome = box.call("vision_see_recent", {})
        assert outcome.images == []
        assert "没有缓存画面" in outcome.text
    finally:
        box.close()
