import io

import numpy as np

from voice_assistant.audio.tone import tone
from voice_assistant.config import Config, McpConfig, McpServerConfig
from voice_assistant.mcp.client import ToolOutcome
from voice_assistant.selfcheck import check_tools, judge_frame, judge_mic_level


def test_silent_recording_fails():
    ok, reason = judge_mic_level(0.0)
    assert not ok
    assert "权限" in reason


def test_noise_floor_only_recording_fails():
    ok, reason = judge_mic_level(0.005)
    assert not ok
    assert "底噪" in reason


def test_speech_level_passes():
    assert judge_mic_level(0.2)[0]


def test_blank_frame_fails():
    assert not judge_frame(np.zeros((480, 640, 3), dtype=np.uint8))[0]


def test_normal_frame_passes():
    noise = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    assert judge_frame(noise)[0]


def test_tone_starts_and_ends_silent():
    wave = tone(0.5, 16000)
    assert wave.dtype == np.float32
    assert len(wave) == 8000
    assert wave[0] == 0
    assert wave[-1] == 0
    assert np.abs(wave).max() <= 0.5


class StubToolbox:
    def __init__(self, config, env=None):
        self.tools = [{"type": "function", "function": {"name": "vision_take_photo", "description": ""}}]

    def start(self):
        pass

    def call(self, name, arguments):
        return ToolOutcome(text="拍摄成功：1280x720。", images=[(b"x" * 2048, "image/jpeg")])

    def close(self):
        pass


def test_the_tools_check_reports_a_successful_photo(monkeypatch, tmp_path):
    from voice_assistant import selfcheck as sc

    monkeypatch.setattr(sc, "Toolbox", StubToolbox)
    config = Config(var_dir=tmp_path, mcp=McpConfig(servers={"vision": McpServerConfig()}))

    result = check_tools(config, io.StringIO())

    assert result.ok
    assert "2 KB" in result.detail and "拍摄成功" in result.detail


def test_the_tools_check_fails_when_the_photo_fails(monkeypatch, tmp_path):
    from voice_assistant import selfcheck as sc

    class NoCamera(StubToolbox):
        def call(self, name, arguments):
            return ToolOutcome(text="拍不了照片：摄像头没授权")

    monkeypatch.setattr(sc, "Toolbox", NoCamera)
    config = Config(var_dir=tmp_path, mcp=McpConfig(servers={"vision": McpServerConfig()}))

    result = check_tools(config, io.StringIO())

    assert not result.ok
    assert "拍不了" in result.detail
