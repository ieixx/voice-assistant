"""合成和播放流水线的测试：假合成器 + 假扬声器，不出声、不加载模型。"""

import contextlib
import threading
import time

import numpy as np
import pytest

from conftest import drain, wait_until
from voice_assistant.audio.devices import DeviceInfo
from voice_assistant.tts.player import StreamPlayer
from voice_assistant.tts.speaker import Speaker

RATE = 24000
CHUNK = 0.1  # 假合成器每块出 0.1 秒
CHUNK_FRAMES = int(CHUNK * RATE)
SPEAKER = DeviceInfo(2, "AIMIC-M4-1312", inputs=0, outputs=1, sample_rate=16000, default_output=True)


def make_player() -> StreamPlayer:
    return StreamPlayer(2, RATE, devices=[SPEAKER])


def tone(seconds: float) -> np.ndarray:
    """一段不为零的信号；每一帧都"出声"，方便数帧数。"""
    return np.full(round(seconds * RATE), 0.3, dtype=np.float32)


class FakeTts:
    """每句出 3 块声音；pause 是每块之前的停顿，模拟合成速度。"""

    def __init__(self, pause: float = 0.0, error: Exception | None = None):
        self.sample_rate = RATE
        self.voice = "serena"
        self.pause = pause
        self.error = error
        self.spoken: list[str] = []

    def chunks(self, text, voice=None):
        self.spoken.append(text)
        if self.error is not None:
            raise self.error
        for _ in range(3):
            time.sleep(self.pause)
            yield tone(CHUNK)


def loud_frames(played: np.ndarray) -> int:
    return int((np.abs(played) > 0).sum())


def stream_of(fake_sounddevice, index: int = 0):
    wait_until(lambda: len(fake_sounddevice.streams) > index)  # 流是后台线程开的，要等它一下
    return fake_sounddevice.streams[index]


@contextlib.contextmanager
def pumping(stream):
    """在后台线程里按实时的速度（每 20 毫秒取一次）让"设备"来取数据。"""
    stop = threading.Event()

    def run():
        while not stop.is_set() and not stream.finished and not stream.closed:
            stream.pull(480)
            time.sleep(0.02)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield stream
    finally:
        stop.set()
        thread.join()


def test_a_reply_is_synthesized_and_played_sentence_by_sentence(fake_sounddevice):
    tts = FakeTts()
    speaker = Speaker(tts, make_player())
    assert not speaker.speaking

    speaker.say("第一句。")
    speaker.say("第二句。")
    speaker.reply_finished()

    played = drain(stream_of(fake_sounddevice))
    wait_until(lambda: not speaker.speaking)

    assert tts.spoken == ["第一句。", "第二句。"]
    assert loud_frames(played[:, 0]) == 2 * 3 * CHUNK_FRAMES  # 一块都没丢
    stream = stream_of(fake_sounddevice)
    assert stream.closed and not stream.aborted


def test_speaking_lasts_until_the_sound_has_been_played(fake_sounddevice):
    tts = FakeTts(pause=0.02)
    speaker = Speaker(tts, make_player())
    speaker.say("我这一句要放整整零点三秒。")
    speaker.reply_finished()

    with pumping(stream_of(fake_sounddevice)) as stream:
        wait_until(lambda: tts.spoken and stream.frames > 0)
        assert speaker.speaking and not speaker.wait(0)  # 文字早给完了，声音还在放：仍然算在说话
        wait_until(lambda: not speaker.speaking, timeout=5)
        assert stream.finished and loud_frames(stream.data[:, 0]) == 3 * CHUNK_FRAMES


def test_an_empty_reply_does_not_wait(fake_sounddevice):
    speaker = Speaker(FakeTts(), make_player())
    speaker.reply_finished()
    assert not speaker.speaking and speaker.wait(0)
    assert fake_sounddevice.streams == []  # 没什么可说的，扬声器都不用开


def test_stop_cuts_the_speech_and_the_next_reply_starts_clean(fake_sounddevice):
    tts = FakeTts(pause=0.03)
    speaker = Speaker(tts, make_player())
    speaker.say("这一句很长，说到一半会被打断。")
    speaker.reply_finished()
    first = stream_of(fake_sounddevice)

    with pumping(first):
        wait_until(lambda: loud_frames(first.data[:, 0]) >= 2 * CHUNK_FRAMES)  # 已经放出去两块
        speaker.stop()
        assert first.aborted and not speaker.speaking

        speaker.say("下一句。")
        speaker.reply_finished()
        second = stream_of(fake_sounddevice, 1)
        with pumping(second):
            wait_until(lambda: not speaker.speaking, timeout=5)
            assert second.finished and second.closed

    assert tts.spoken == ["这一句很长，说到一半会被打断。", "下一句。"]
    assert loud_frames(second.data[:, 0]) == 3 * CHUNK_FRAMES  # 上一句没说完的部分没有混进来


def test_a_synthesis_failure_is_reported_and_the_assistant_stops_speaking(fake_sounddevice):
    errors = []
    tts = FakeTts(error=RuntimeError("模型出错了"))
    speaker = Speaker(tts, make_player(), on_error=errors.append)

    speaker.say("这一句合成不出来。")
    speaker.reply_finished()

    wait_until(lambda: errors == ["模型出错了"])
    assert not speaker.speaking and speaker.wait(0)
    assert stream_of(fake_sounddevice).aborted
