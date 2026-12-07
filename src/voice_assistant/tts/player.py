"""连续播放陆续到来的音频块：开一个输出流，回调里从队列取数据。"""

import queue
import threading

import numpy as np
import soxr
import sounddevice as sd

from voice_assistant.audio.devices import DeviceInfo, resolve_device
from voice_assistant.config import DeviceSpec


class PlaybackError(RuntimeError):
    """扬声器打不开。"""


def _accepts(device: DeviceInfo, sample_rate: int) -> bool:
    try:
        sd.check_output_settings(device=device.index, channels=min(2, device.outputs), samplerate=sample_rate)
    except (sd.PortAudioError, ValueError):
        return False
    return True


def _drain(items: queue.Queue) -> None:
    while True:
        try:
            items.get_nowait()
        except queue.Empty:
            return


class StreamPlayer:
    """一条回复的音频边合成边送进来，这里负责不间断地放出来。

    队列暂时没数据时回调先输出静音，所以合成稍慢一点也不会断；
    收到结束标记后，把剩下的放完才关闭输出流。
    """

    def __init__(self, device: DeviceSpec | None, sample_rate: int, devices=None):
        self.device: DeviceInfo = resolve_device("output", device, devices)
        self.sample_rate = sample_rate
        # 设备支持合成出来的采样率就直接用，不用重采样；不支持就转成设备的默认采样率
        self.rate = sample_rate if _accepts(self.device, sample_rate) else int(self.device.sample_rate)
        self.channels = min(2, self.device.outputs)
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stream: sd.OutputStream | None = None
        self._pending: np.ndarray | None = None  # 回调取出来、还没放完的那一块
        self._resampler: soxr.ResampleStream | None = None
        self._done = threading.Event()
        self._done.set()

    @property
    def active(self) -> bool:
        return self._stream is not None

    def begin(self) -> None:
        """打开输出流，开始等音频。每条回复开头调一次。"""
        if self._stream is not None:
            return
        self._done.clear()
        self._queue = queue.Queue()
        self._pending = None
        self._resampler = (
            None if self.rate == self.sample_rate else soxr.ResampleStream(self.sample_rate, self.rate, 1, dtype="float32")
        )
        try:
            self._stream = sd.OutputStream(
                samplerate=self.rate,
                device=self.device.index,
                channels=self.channels,
                dtype="float32",
                callback=self._fill,
                finished_callback=self._finish,
            )
            self._stream.start()
        except (sd.PortAudioError, ValueError) as e:
            self._stream = None
            self._done.set()  # 别让 wait() 一直等下去
            raise PlaybackError(f"打不开扬声器「{self.device.name}」：{e}") from e

    def enqueue(self, chunk: np.ndarray) -> None:
        """送来一块单声道音频，采样率同构造时的 sample_rate。"""
        if self._stream is None:
            return  # 已经停了
        data = self._resampler.resample_chunk(chunk) if self._resampler is not None else chunk
        self._submit(data)

    def end(self) -> None:
        """这条回复的音频给完了：放完队列里的就停。"""
        if self._stream is None:
            return
        if self._resampler is not None:  # 把重采样滤波器里还压着的十几个毫秒冲出来
            self._submit(self._resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True))
        self._queue.put(None)

    def wait(self, timeout: float | None = None) -> bool:
        """等这条回复放完，或者被 stop 打断。"""
        return self._done.wait(timeout)

    def stop(self) -> None:
        """立刻停：没放的声音丢掉。"""
        stream, self._stream = self._stream, None
        if stream is not None:
            for action in (stream.abort, stream.close):  # 各自试：停不下来也要把设备关掉
                try:
                    action()
                except sd.PortAudioError:
                    pass
        self._pending = None
        _drain(self._queue)
        self._done.set()

    def close(self) -> None:
        """放完以后关掉输出流，把设备让出来。"""
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except sd.PortAudioError:
                pass

    def _submit(self, data: np.ndarray) -> None:
        data = data[:, None] if data.ndim == 1 else data  # 设备要的是 (帧数, 声道数)
        if self.channels > 1:
            data = np.repeat(data, self.channels, axis=1)
        self._queue.put(np.ascontiguousarray(data, dtype=np.float32))

    def _fill(self, outdata, frames, time_info, status) -> None:
        position = 0
        while position < frames:
            if self._pending is None or len(self._pending) == 0:
                try:
                    self._pending = self._queue.get_nowait()
                except queue.Empty:
                    break  # 还没合成出来：这一块先补静音
                if self._pending is None:
                    outdata[position:] = 0
                    raise sd.CallbackStop  # 没有更多音频了，放完缓冲里的就停
            take = min(len(self._pending), frames - position)
            outdata[position : position + take] = self._pending[:take]
            position += take
            self._pending = self._pending[take:]
        if position < frames:
            outdata[position:] = 0

    def _finish(self) -> None:
        self._done.set()
