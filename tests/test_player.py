"""流式播放的测试：假的 sounddevice，不出声。"""

import numpy as np
import pytest
import sounddevice as sd

from voice_assistant.audio.devices import DeviceInfo
from voice_assistant.tts.player import PlaybackError, StreamPlayer

RATE = 24000
SPEAKER = DeviceInfo(2, "AIMIC-M4-1312", inputs=0, outputs=1, sample_rate=16000, default_output=True)
STEREO = DeviceInfo(1, "Mac mini扬声器", inputs=0, outputs=2, sample_rate=48000)


def make_player(device: str = "AIMIC") -> StreamPlayer:
    return StreamPlayer(device, RATE, devices=[STEREO, SPEAKER])


def tone(seconds: float, level: float = 0.3) -> np.ndarray:
    """一段不为零的信号；每一帧都"出声"，方便数帧数。"""
    return np.full(round(seconds * RATE), level, dtype=np.float32)


def loud_frames(played: np.ndarray) -> int:
    return int((np.abs(played).max(axis=1) > 0).sum())


def test_plays_what_arrives_and_outputs_silence_while_waiting(fake_sounddevice):
    player = make_player()
    player.begin()
    stream = fake_sounddevice.streams[0]
    assert stream.started and (stream.samplerate, stream.channels) == (RATE, 1)  # 设备支持合成出来的采样率：直接用

    first, second = tone(0.5), tone(0.2)
    assert not np.any(stream.pull(480))  # 还没合成出来：先出静音
    player.enqueue(first)
    player.enqueue(second)
    player.end()

    assert np.array_equal(stream.pull(len(first))[:, 0], first)  # 数据原样交给设备

    rest = stream.pull(len(second) + 480)[:, 0]  # 0.2 秒的声音之后补静音，然后结束
    assert np.array_equal(rest[: len(second)], second) and not np.any(rest[len(second) :])
    assert stream.finished and player.wait(0)
    player.close()
    assert stream.closed and not stream.aborted


def test_audio_is_handed_over_across_callback_boundaries(fake_sounddevice):
    player = make_player()
    player.begin()
    ramp = np.linspace(0.1, 0.9, 12000, dtype=np.float32)  # 每一帧都不一样，顺序错了能看出来
    player.enqueue(ramp)
    player.end()

    played = np.concatenate([fake_sounddevice.streams[0].pull(733) for _ in range(20)])[:, 0]  # 设备每次取的帧数不整除块长

    assert np.array_equal(played[: len(ramp)], ramp) and not np.any(played[len(ramp) :])


def test_a_device_that_cannot_play_the_synthesized_rate_gets_resampled_audio(fake_sounddevice):
    def refuse(**settings):
        raise sd.PortAudioError("Invalid sample rate")

    fake_sounddevice.check_output_settings = refuse
    player = make_player("Mac mini")  # 48kHz 的立体声扬声器

    assert (player.rate, player.channels) == (48000, 2)
    player.begin()
    player.enqueue(tone(0.5))
    player.end()

    played = np.concatenate([fake_sounddevice.streams[0].pull(960) for _ in range(40)])

    assert np.array_equal(played[:, 0], played[:, 1])  # 单声道的声音放到两个声道上
    assert loud_frames(played) == 24000  # 0.5 秒一帧不少：重采样滤波器里压着的在 end() 时冲了出来


def test_stop_drops_what_has_not_been_played(fake_sounddevice):
    player = make_player()
    player.begin()
    player.enqueue(tone(1.0))
    stream = fake_sounddevice.streams[0]
    stream.pull(480)

    player.stop()
    player.enqueue(tone(0.1))  # 停了以后才合成出来的，不要了
    player.end()

    assert stream.aborted and stream.closed and not player.active
    assert not np.any(stream.pull(480)) and player.wait(0)


def test_a_speaker_that_cannot_be_opened_is_reported(fake_sounddevice):
    def fail(**settings):
        raise sd.PortAudioError("Device unavailable")

    fake_sounddevice.OutputStream = fail
    player = make_player()

    with pytest.raises(PlaybackError, match="打不开扬声器「AIMIC-M4-1312」"):
        player.begin()

    assert not player.active
    player.enqueue(tone(0.1))  # 之后的调用都不出错，只是没声音
    player.end()
    assert player.wait(0)


def test_waiting_before_begin_does_not_block(fake_sounddevice):
    assert make_player().wait(0)
