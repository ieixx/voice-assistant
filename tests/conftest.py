import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
import sounddevice as sd
import soundfile as sf

from voice_assistant import cli
from voice_assistant.asr.sense_voice import SenseVoice
from voice_assistant.audio.devices import DeviceInfo
from voice_assistant.llm.client import Delta, LlmError
from voice_assistant.mcp.client import ToolCall, ToolOutcome
from voice_assistant.tts import player as player_module

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RATE = 16000


def wait_until(condition, timeout: float = 3.0) -> None:
    deadline = time.perf_counter() + timeout
    while not condition() and time.perf_counter() < deadline:
        time.sleep(0.005)
    assert condition(), "等了太久条件还没成立"


@pytest.fixture(autouse=True)
def ignore_project_env_file(monkeypatch):
    """测试不读项目目录里真正的 .env，那里可能放着真的 Key。"""
    monkeypatch.setattr(cli, "load_env_file", lambda path: None)


@pytest.fixture(autouse=True)
def restore_ctrl_c_handler():
    """被 Ctrl+C 打断的命令退出时会一直屏蔽 SIGINT；测试跑完了要恢复，别影响 pytest 和终端。"""
    previous = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, previous)


class FakeRecognizer:
    """识别结果固定的假识别器。"""

    def __init__(self, text: str = "今天天气怎么样"):
        self.text = text

    def transcribe(self, samples, sample_rate: int = 16000) -> str:
        return self.text


class _ScriptedStream:
    def __init__(self, pieces, gate: threading.Event):
        self.pieces = pieces
        self.gate = gate
        self.note = ""
        self.closed = False
        self.tool_calls = []  # 工具调用是流式拼出来的；假模型按脚本直接给

    def deltas(self):
        for index, (kind, text) in enumerate(self.pieces):
            if index == 1:
                self.gate.wait(5)  # 第一个字之后停住，直到放行或者被打断
            if self.closed:
                return
            yield Delta(kind, text)

    def close(self) -> None:
        self.closed = True
        self.gate.set()


class FakeChatModel:
    """按脚本吐字的假大模型，不联网。"""

    def __init__(self, pieces: list[tuple[str, str]], error: str | None = None):
        self.pieces = pieces
        self.error = error
        self.requests: list[list[dict]] = []
        self.tools_seen: list = []
        self.gate = threading.Event()

    def stream(self, messages: list[dict], tools=None) -> _ScriptedStream:
        self.requests.append(messages)
        self.tools_seen.append(tools)
        if self.error:
            raise LlmError(self.error)
        return _ScriptedStream(self.pieces, self.gate)

    def let_replies_finish(self) -> None:
        self.gate.set()


class FakeToolModel:
    """按脚本多轮回复的假大模型：一轮要么吐字，要么以一个 ("tool", id, 名字, 参数) 结尾表示要调工具。"""

    def __init__(self, rounds: list[list]):
        self.rounds = list(rounds)
        self.requests: list[list[dict]] = []
        self.tools_seen: list = []

    def stream(self, messages: list[dict], tools=None):
        self.requests.append(messages)
        self.tools_seen.append(tools)
        script = self.rounds.pop(0)
        calls = [piece[1:] for piece in script if piece[0] == "tool"]
        pieces = [piece for piece in script if piece[0] != "tool"]
        stream = _ScriptedStream(pieces, threading.Event())
        stream.tool_calls = [ToolCall(id=cid, name=name, arguments=arguments) for cid, name, arguments in calls]
        stream.gate.set()
        return stream


class FakeToolbox:
    """按脚本回话的假工具箱：每次调用按顺序弹出一个结果，或者抛异常。"""

    def __init__(self, outcomes: list):
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, dict]] = []
        self.closed = False
        self.tools = [{"type": "function", "function": {"name": "vision_take_photo", "description": "拍照"}}]

    def call(self, name: str, arguments: dict) -> ToolOutcome:
        self.calls.append((name, arguments))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


class FakeSpeaker:
    """记下让它说的话的假"嘴"。声音什么时候放完由测试拨动：wait() 或者 finish_playing()。"""

    def __init__(self):
        self.sentences: list[str] = []
        self.finished_replies = 0
        self.waits = 0
        self.stops = 0
        self.speaking = False

    def say(self, sentence: str) -> None:
        self.sentences.append(sentence)
        self.speaking = True

    def reply_finished(self) -> None:
        self.finished_replies += 1

    def wait(self, timeout=None) -> bool:
        self.waits += 1
        self.finish_playing()
        return True

    def finish_playing(self) -> None:
        self.speaking = False

    def stop(self) -> None:
        self.stops += 1
        self.speaking = False


class FakeSpotter:
    """按脚本"听出"唤醒词的假检测器：交进来的音频到了 detects_at 里的那个秒数，就报告一次。"""

    def __init__(self, keyword: str = "你好小贝", detects_at: list[float] | None = None):
        self.keyword = keyword
        self.detects_at = list(detects_at or [])
        self.fed = 0  # 一共交进来几块
        self.resets = 0

    def feed(self, block):
        self.fed += 1
        seconds = self.fed * 512 / RATE
        if self.detects_at and seconds >= self.detects_at[0]:
            self.detects_at.pop(0)
            return self.keyword
        return None

    def reset(self) -> None:
        self.resets += 1


class FakeOutputStream:
    """假的 sounddevice 输出流：记下回调，由测试决定设备什么时候来取多少帧。"""

    def __init__(self, samplerate, device, channels, dtype, callback, finished_callback=None):
        self.samplerate = samplerate
        self.channels = channels
        self.callback = callback
        self.finished_callback = finished_callback
        self.started = self.aborted = self.closed = self.finished = False
        self.played: list[np.ndarray] = []  # 交给设备的每一块数据

    @property
    def frames(self) -> int:
        return sum(len(block) for block in self.played)

    @property
    def data(self) -> np.ndarray:
        return np.concatenate(self.played) if self.played else np.zeros((0, self.channels), dtype=np.float32)

    def start(self):
        self.started = True

    def abort(self):
        self.aborted = True

    def close(self):
        self.closed = True

    def pull(self, frames: int) -> np.ndarray:
        """模拟设备来取 frames 帧，返回交给它的数据。"""
        outdata = np.zeros((frames, self.channels), dtype=np.float32)
        self.played.append(outdata)
        if self.finished:
            return outdata
        try:
            self.callback(outdata, frames, None, False)
        except sd.CallbackStop:  # 真实设备要把缓冲里的放完才算结束；这里当作立刻放完
            self.finished = True
            if self.finished_callback is not None:
                self.finished_callback()
        return outdata


def drain(stream: FakeOutputStream, frames: int = 480) -> np.ndarray:
    """不停地取，直到流结束；返回交给设备的全部数据。"""
    pulls = 0
    while not stream.finished and pulls < 100_000:
        stream.pull(frames)
        pulls += 1
        if not stream.played[-1].any():
            time.sleep(0.001)  # 还在等合成：让后台线程先跑
    assert stream.finished, "流一直没结束"
    return stream.data


@pytest.fixture
def fake_sounddevice(monkeypatch):
    """把播放器里的 sounddevice 换成假的，不会真的出声。返回这个假模块：.streams 是建过的输出流。"""
    fake = SimpleNamespace(
        PortAudioError=sd.PortAudioError,
        CallbackStop=sd.CallbackStop,
        check_output_settings=lambda **settings: None,
        streams=[],
    )

    def open_stream(**settings):
        fake.streams.append(FakeOutputStream(**settings))
        return fake.streams[-1]

    fake.OutputStream = open_stream
    monkeypatch.setattr(player_module, "sd", fake)
    return fake


@pytest.fixture
def realtime_sounddevice(fake_sounddevice):
    """假输出流像真设备一样，自己按实时的速度来取数据（在后台线程里）。"""
    open_stream = fake_sounddevice.OutputStream

    def open_and_pump(**settings):
        stream = open_stream(**settings)
        threading.Thread(target=pump, args=(stream,), daemon=True).start()
        return stream

    fake_sounddevice.OutputStream = open_and_pump
    return fake_sounddevice


def pump(stream: FakeOutputStream, frames: int = 240) -> None:
    """每 10 毫秒取一次，直到流被关掉。"""
    while not stream.closed:
        stream.pull(frames)
        time.sleep(0.01)


class Speech(NamedTuple):
    audio: np.ndarray
    text: str


@pytest.fixture
def fake_devices() -> list[DeviceInfo]:
    return [
        DeviceInfo(0, "Mac mini麦克风", inputs=2, outputs=0, sample_rate=48000, default_input=False),
        DeviceInfo(1, "Mac mini扬声器", inputs=0, outputs=2, sample_rate=48000, default_output=True),
        DeviceInfo(2, "OrayVirtualAudioDevice", inputs=2, outputs=2, sample_rate=48000, default_input=True),
        DeviceInfo(3, "USB Audio Device", inputs=1, outputs=2, sample_rate=48000),
    ]


@pytest.fixture(scope="session")
def synthesize_speech(tmp_path_factory):
    """synthesize(中文句子, 英文句子) -> Speech：用系统语音合成一句话并裁掉首尾静音。

    没装中文音色时改用默认音色读英文那句；没有 say（非 macOS）时跳过测试。
    """

    def synthesize(chinese: str, english: str) -> Speech:
        if shutil.which("say") is None:
            pytest.skip("需要 macOS 自带的 say 来合成测试语音")
        path = tmp_path_factory.mktemp("speech") / "say.wav"
        commands = [
            (["say", "-v", "Tingting", "-o", str(path), f"--data-format=LEI16@{RATE}", chinese], chinese),
            (["say", "-o", str(path), f"--data-format=LEI16@{RATE}", english], english),
        ]
        for command, text in commands:
            if subprocess.run(command, capture_output=True).returncode == 0:
                audio, _ = sf.read(path, dtype="float32")
                loud = np.flatnonzero(np.abs(audio) > 0.02)
                return Speech(audio[loud[0] : loud[-1] + 1], text)
        pytest.skip("say 合成失败")

    return synthesize


@pytest.fixture(scope="session")
def speech(synthesize_speech) -> Speech:
    return synthesize_speech("今天天气怎么样我们出去走走吧", "What is the weather like today my friend")


@pytest.fixture(scope="session")
def sense_voice() -> SenseVoice:
    model_dir = PROJECT_ROOT / "models" / "sense-voice"
    if not (model_dir / "model.int8.onnx").exists():
        pytest.skip("还没下载 SenseVoice 模型：uv run va models download")
    return SenseVoice(model_dir)
