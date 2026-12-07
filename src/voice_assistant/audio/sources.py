import queue
import time
from collections.abc import Iterator
from itertools import chain, islice
from math import ceil
from pathlib import Path
from typing import Protocol

import numpy as np
import soxr
import sounddevice as sd
import soundfile as sf

from voice_assistant.audio.devices import DeviceInfo, resolve_device
from voice_assistant.config import DeviceSpec

# 麦克风超过这个时间一块音频都不来，就认为设备卡住了
MIC_STALL_SECONDS = 5.0


class AudioSource(Protocol):
    """输出单声道 float32 采样，每块固定 block_size 个。"""

    sample_rate: int
    block_size: int

    def blocks(self) -> Iterator[np.ndarray]: ...


class AudioStalledError(RuntimeError):
    """音频源在超时时间内没有送来任何数据。"""


def record(source: AudioSource, seconds: float) -> np.ndarray:
    """从音频源读 seconds 秒，返回一维 float32 数组。"""
    wanted = round(seconds * source.sample_rate)
    blocks = list(islice(source.blocks(), ceil(wanted / source.block_size)))
    return np.concatenate(blocks)[:wanted] if blocks else np.empty(0, dtype=np.float32)


class BlockFramer:
    """把任意长度的输入重采样到 out_rate，再切成固定大小的块。"""

    def __init__(self, in_rate: int, out_rate: int, block_size: int):
        self.block_size = block_size
        self._resampler = soxr.ResampleStream(in_rate, out_rate, 1, dtype="float32") if in_rate != out_rate else None
        self._pending = np.empty(0, dtype=np.float32)

    def feed(self, samples: np.ndarray, last: bool = False) -> Iterator[np.ndarray]:
        """送入一段采样，产出凑满的块；last=True 时把剩余采样补零后一并产出。"""
        samples = np.asarray(samples, dtype=np.float32)
        resampled = self._resampler.resample_chunk(samples, last=last) if self._resampler else samples
        self._pending = np.concatenate((self._pending, resampled))
        while len(self._pending) >= self.block_size:
            yield self._pending[: self.block_size]
            self._pending = self._pending[self.block_size :]
        if last and len(self._pending):
            yield np.pad(self._pending, (0, self.block_size - len(self._pending)))
            self._pending = np.empty(0, dtype=np.float32)


class MicSource:
    sample_rate: int
    block_size: int

    def __init__(
        self,
        device: DeviceSpec | None,
        sample_rate: int = 16000,
        block_size: int = 512,
        devices: list[DeviceInfo] | None = None,
    ):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = resolve_device("input", device, devices)
        self._chunks: queue.Queue[np.ndarray] = queue.Queue()

    def _receive(self, indata: np.ndarray, _frames: int, _time, _status) -> None:
        self._chunks.put(indata.mean(axis=1))

    def _next_chunk(self) -> np.ndarray:
        try:
            return self._chunks.get(timeout=MIC_STALL_SECONDS)
        except queue.Empty:
            raise AudioStalledError(f"麦克风「{self.device.name}」{MIC_STALL_SECONDS:g} 秒内没有送来音频") from None

    def blocks(self) -> Iterator[np.ndarray]:
        # 用设备原生采样率打开再自己重采样：不少设备不支持直接以 16kHz 打开
        native_rate = int(self.device.sample_rate)
        stream_args = {
            "device": self.device.index,
            "channels": 1,
            "samplerate": native_rate or None,
            "dtype": "float32",
            "blocksize": max(1, round(self.block_size * (native_rate or 48000) / self.sample_rate)),
            "latency": "low",
            "callback": self._receive,
        }
        with _open_stream(stream_args, self.device.inputs) as stream:
            framer = BlockFramer(int(stream.samplerate), self.sample_rate, self.block_size)
            while True:
                for block in framer.feed(self._next_chunk()):
                    yield block


def _open_stream(args: dict, native_channels: int) -> sd.InputStream:
    try:
        return sd.InputStream(**args)
    except sd.PortAudioError:
        if native_channels == 1:
            raise
        # 有的设备只接受自己的原生通道数，那就多通道打开，在回调里混成单声道
        return sd.InputStream(**{**args, "channels": native_channels})


class FileSource:
    """wav 文件音频源；realtime=True 时按真实速度输出，可以当假麦克风用。"""

    sample_rate: int
    block_size: int

    def __init__(self, path: Path | str, sample_rate: int = 16000, block_size: int = 512, realtime: bool = False):
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.realtime = realtime

    def blocks(self) -> Iterator[np.ndarray]:
        with sf.SoundFile(str(self.path)) as audio:
            framer = BlockFramer(audio.samplerate, self.sample_rate, self.block_size)
            read_size = max(1, round(self.block_size * audio.samplerate / self.sample_rate))
            started, delivered = time.perf_counter(), 0
            # 末尾补一个空块，用来冲刷重采样器里残留的采样
            chunks = chain(audio.blocks(blocksize=read_size, dtype="float32", always_2d=True), [np.empty((0, 1), dtype=np.float32)])
            for chunk in chunks:
                for block in framer.feed(chunk.mean(axis=1), last=len(chunk) == 0):
                    if self.realtime:
                        wait = started + delivered / self.sample_rate - time.perf_counter()
                        if wait > 0:
                            time.sleep(wait)
                    delivered += len(block)
                    yield block
