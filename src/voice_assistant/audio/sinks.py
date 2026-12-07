from typing import Protocol

import numpy as np
import soxr
import sounddevice as sd

from voice_assistant.audio.devices import DeviceInfo, resolve_device
from voice_assistant.config import DeviceSpec


class AudioSink(Protocol):
    def play(self, samples: np.ndarray, sample_rate: int) -> None: ...


class SpeakerSink:
    def __init__(self, device: DeviceSpec | None, devices: list[DeviceInfo] | None = None):
        self.device = resolve_device("output", device, devices)

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        """阻塞播放一段单声道 float32 音频。"""
        rate = int(self.device.sample_rate) or sample_rate
        data = soxr.resample(samples, sample_rate, rate) if rate != sample_rate else samples
        channels = min(2, self.device.outputs)
        if channels > 1:
            data = np.repeat(data[:, None], channels, axis=1)
        sd.play(data, samplerate=rate, device=self.device.index, blocking=True)
