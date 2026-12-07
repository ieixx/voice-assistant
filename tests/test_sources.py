from itertools import islice

import numpy as np
import pytest
import soundfile as sf

from voice_assistant.audio import sources
from voice_assistant.audio.devices import DeviceInfo, DeviceResolutionError
from voice_assistant.audio.sources import AudioStalledError, BlockFramer, FileSource, MicSource, record


def sine(frequency: float, seconds: float, rate: int) -> np.ndarray:
    t = np.arange(round(seconds * rate)) / rate
    return np.sin(2 * np.pi * frequency * t).astype(np.float32)


def dominant_frequency(samples: np.ndarray, rate: int) -> float:
    return float(np.argmax(np.abs(np.fft.rfft(samples))) * rate / len(samples))


class FakePortAudioError(Exception):
    pass


class FakeStream:
    def __init__(self, owner, **kwargs):
        self.owner = owner
        self.kwargs = kwargs
        self.samplerate = kwargs["samplerate"]
        self.stopped = False

    def __enter__(self):
        # 打开时一次性把所有音频块交给回调
        for chunk in self.owner.chunks:
            self.kwargs["callback"](chunk, len(chunk), None, None)
        return self

    def __exit__(self, *exc_info):
        self.stopped = True


class FakeSoundDevice:
    PortAudioError = FakePortAudioError

    def __init__(self, chunks, refuse_channels=()):
        self.chunks = chunks
        self.refuse_channels = refuse_channels
        self.stream = None

    def InputStream(self, **kwargs):
        if kwargs["channels"] in self.refuse_channels:
            raise FakePortAudioError("Invalid number of channels")
        self.stream = FakeStream(self, **kwargs)
        return self.stream


def test_framer_cuts_fixed_blocks_and_keeps_the_remainder():
    framer = BlockFramer(16000, 16000, 4)
    assert [len(b) for b in framer.feed(np.arange(6, dtype=np.float32))] == [4]
    assert [len(b) for b in framer.feed(np.arange(6, dtype=np.float32))] == [4, 4]
    assert list(framer.feed(np.empty(0, dtype=np.float32), last=True)) == []


def test_framer_zero_pads_the_tail():
    framer = BlockFramer(16000, 16000, 4)
    assert len(list(framer.feed(np.arange(5, dtype=np.float32)))) == 1
    tail = list(framer.feed(np.empty(0, dtype=np.float32), last=True))
    assert len(tail) == 1
    np.testing.assert_array_equal(tail[0], [4, 0, 0, 0])


def test_framer_resamples():
    framer = BlockFramer(48000, 16000, 512)
    blocks = list(framer.feed(sine(1000, 1.0, 48000), last=True))  # 16000 个采样 = 31 个整块 + 128
    assert [len(b) for b in blocks] == [512] * 32
    assert np.all(blocks[-1][128:] == 0)
    assert abs(dominant_frequency(blocks[15], 16000) - 1000) < 40


def test_mic_source_requires_a_configured_device(fake_devices):
    with pytest.raises(DeviceResolutionError, match="没有配置麦克风"):
        MicSource(None, devices=fake_devices)


def test_mic_source_passes_through_at_native_rate(monkeypatch):
    fake = FakeSoundDevice([sine(440, 0.064, 16000).reshape(-1, 1)])  # 1024 采样 = 2 个块
    monkeypatch.setattr(sources, "sd", fake)

    source = MicSource(0, devices=[DeviceInfo(0, "Mic", inputs=1, outputs=0, sample_rate=16000)])
    audio = np.concatenate(list(islice(source.blocks(), 2)))

    assert fake.stream.kwargs["channels"] == 1
    assert abs(dominant_frequency(audio, 16000) - 440) < 40


def test_mic_source_falls_back_to_native_channels_and_resamples(monkeypatch):
    rate = 48000
    mono = sine(1000, 0.192, rate)  # 9216 采样 = 6 个 1536 的块
    chunks = [np.stack([mono[i * 1536 : (i + 1) * 1536], np.zeros(1536, dtype=np.float32)], axis=1) for i in range(6)]
    fake = FakeSoundDevice(chunks, refuse_channels={1})
    monkeypatch.setattr(sources, "sd", fake)

    source = MicSource("USB Mic", devices=[DeviceInfo(7, "USB Mic", inputs=2, outputs=0, sample_rate=rate)])
    blocks = source.blocks()
    taken = list(islice(blocks, 4))
    blocks.close()

    assert fake.stream.kwargs["device"] == 7
    assert fake.stream.kwargs["channels"] == 2
    assert fake.stream.kwargs["blocksize"] == 1536
    assert [len(b) for b in taken] == [512] * 4
    assert abs(dominant_frequency(np.concatenate(taken), 16000) - 1000) < 20
    assert fake.stream.stopped


def test_mic_source_reports_a_stalled_device(monkeypatch):
    monkeypatch.setattr(sources, "MIC_STALL_SECONDS", 0.05)
    monkeypatch.setattr(sources, "sd", FakeSoundDevice([]))  # 打开后一块音频都不来
    source = MicSource(0, devices=[DeviceInfo(0, "Mic", inputs=1, outputs=0, sample_rate=16000)])

    with pytest.raises(AudioStalledError, match="没有送来音频"):
        list(source.blocks())


def test_file_source_reads_fixed_blocks(tmp_path):
    path = tmp_path / "mono16k.wav"
    sf.write(path, sine(440, 0.5, 16000), 16000)  # 8000 采样 = 15 个整块 + 320
    audio = np.concatenate(list(FileSource(path).blocks()))

    assert audio.dtype == np.float32
    assert len(audio) == 8192  # 最后一块补了零
    assert np.abs(audio[:8000]).max() > 0.99
    assert np.all(audio[8000:] == 0)
    assert abs(dominant_frequency(audio[:2048], 16000) - 440) < 40


def test_file_source_resamples_and_downmixes(tmp_path):
    path = tmp_path / "stereo48k.wav"
    left = sine(1000, 0.5, 48000)
    sf.write(path, np.stack([left, np.zeros_like(left)], axis=1), 48000)
    audio = np.concatenate(list(FileSource(path).blocks()))

    assert len(audio) == 8192  # 8000 个采样 + 补零的尾块
    assert np.abs(audio[7500:8000]).max() > 0.1
    assert np.all(audio[8000:] == 0)
    assert abs(dominant_frequency(audio[:2048], 16000) - 1000) < 40


def test_record_returns_exactly_the_requested_duration(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, sine(440, 1.0, 16000), 16000)
    assert len(record(FileSource(path), 0.5)) == 8000
