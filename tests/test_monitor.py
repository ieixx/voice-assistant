import io

import numpy as np
import pytest

from voice_assistant.config import VadConfig
from voice_assistant.vad.monitor import RESUME_TAIL_SECONDS, VadMonitor, watch
from voice_assistant.vad.segmenter import Segmenter, SpeechEnded, SpeechStarted

BLOCK_SECONDS = 0.032
BLOCK = np.zeros(512, dtype=np.float32)


class AlwaysLoudVad:
    """永远说"有声"的假 VAD。"""

    def __init__(self):
        self.resets = 0

    def probability(self, block) -> float:
        return 0.9

    def reset(self) -> None:
        self.resets += 1


class FakeSource:
    """固定块数的假音频源，记得自己交出去了几块。"""

    sample_rate = 16000

    def __init__(self, count: int):
        self.count = count
        self.fed = 0

    def blocks(self):
        for _ in range(self.count):
            self.fed += 1
            yield BLOCK


def test_audio_is_dropped_while_the_assistant_is_speaking():
    source = FakeSource(80)
    vad = AlwaysLoudVad()
    segmenter = Segmenter.from_config(VadConfig(min_speech_ms=96), 16000, 512)
    events: list = []
    probabilities = []

    seconds = watch(source, vad, segmenter, events.append, on_block=lambda p, level, t: probabilities.append(p), paused=lambda: 20 < source.fed <= 40)

    tail_blocks = round(RESUME_TAIL_SECONDS * 16000 / 512)
    assert seconds == 80 * BLOCK_SECONDS  # 暂停期间计时照常走
    assert [type(event) for event in events] == [SpeechStarted, SpeechStarted, SpeechEnded]
    assert events[0].at == pytest.approx(3 * BLOCK_SECONDS)  # 暂停前：第 3 块判定开始说话
    assert events[1].at == pytest.approx((40 + tail_blocks + 3) * BLOCK_SECONDS)  # 恢复后丢掉余音，再从头判定
    assert events[2].start == pytest.approx((40 + tail_blocks) * BLOCK_SECONDS)  # 新的一段从恢复之后算起
    assert events[2].end == pytest.approx(80 * BLOCK_SECONDS)
    assert vad.resets == 1
    assert probabilities[20:40] == [0.0] * 20 and probabilities[40 : 40 + tail_blocks] == [0.0] * tail_blocks
    assert probabilities[:20] == [0.9] * 20


def test_passing_a_value_instead_of_a_function_is_an_error():
    # speaking 是个属性：写成 watch(..., paused=monitor.speaking) 传过来的是个布尔值，收音就永远停不下来
    with pytest.raises(TypeError, match="paused 要是一个函数"):
        watch(FakeSource(1), AlwaysLoudVad(), Segmenter.from_config(VadConfig(), 16000, 512), lambda event: None, paused=False)


class Terminal(io.StringIO):
    """假装是一个真终端。"""

    def isatty(self) -> bool:
        return True


def ended(speech_seconds: float = 1.0) -> SpeechEnded:
    return SpeechEnded(audio=np.zeros(16000, dtype=np.float32), start=1.2, end=2.2, speech_seconds=speech_seconds)


def test_piped_output_has_only_event_lines(tmp_path):
    out = io.StringIO()
    monitor = VadMonitor(16000, tmp_path, out)

    monitor.on_block(0.9, 0.1, 1.5)
    monitor.on_event(SpeechStarted(at=1.5))
    monitor.on_event(ended())
    monitor.finish()

    text = out.getvalue()
    assert "开始" in text
    assert "结束  这一段 1.00 秒" in text
    assert "共 1 段，语音 1.0 秒 / 监听 1.5 秒" in text
    assert "\r" not in text  # 不是终端时不画滚动状态行
    assert (tmp_path / "0001.wav").exists()


def test_in_a_terminal_events_replace_the_status_line_without_leaving_spaces():
    out = Terminal()
    monitor = VadMonitor(16000, out=out)

    monitor.on_block(0.9, 0.1, 1.5)
    monitor.on_event(SpeechStarted(at=1.5))
    monitor.finish()

    first_line = out.getvalue().split("\n")[0]
    assert "\x1b[2K" in first_line  # 先擦掉状态行再写事件
    assert first_line.endswith("开始")  # 事件行后面不拖空格
    assert "共 0 段，语音 0.0 秒 / 监听 1.5 秒 ——" in out.getvalue()


def test_after_ctrl_c_the_summary_starts_on_a_new_line():
    out = Terminal()
    monitor = VadMonitor(16000, out=out)

    monitor.on_block(0.9, 0.1, 1.5)
    monitor.finish(interrupted=True)

    assert out.getvalue().endswith("\n—— 共 0 段，语音 0.0 秒 / 监听 1.5 秒 ——\n")
