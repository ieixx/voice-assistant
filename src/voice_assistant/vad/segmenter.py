"""把逐块的有声概率变成"一次说话"的起止。

连续 min_speech 块有声算开始；段内连续 end_silence 块静音算结束；
一段最长 max_speech 块，到了就强制截断，之后还在说的话另起一段。
"""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from voice_assistant.config import VadConfig

# 结尾多留的一点静音，免得最后一个字被切掉
TAIL_SECONDS = 0.16


@dataclass(frozen=True)
class SpeechStarted:
    at: float  # 判定出"开始"的时刻，秒，相对音频流起点


@dataclass(frozen=True)
class SpeechEnded:
    audio: np.ndarray  # 这次说话的音频：开头带 pre_roll，结尾带一小段静音
    start: float
    end: float
    speech_seconds: float  # 其中真正被判为有声的时长：从第一块有声到最后一块有声


SegmentEvent = SpeechStarted | SpeechEnded


def _to_blocks(milliseconds: float, sample_rate: int, block_size: int) -> int:
    return max(1, round(milliseconds / 1000 * sample_rate / block_size))


class Segmenter:
    def __init__(
        self,
        sample_rate: int,
        block_size: int,
        threshold: float,
        min_speech: int,
        end_silence: int,
        max_speech: int,
        pre_roll: int,
    ):
        self.sample_rate = sample_rate
        self.block_seconds = block_size / sample_rate
        self.threshold = threshold
        self.min_speech = min_speech
        self.end_silence = end_silence
        self.max_speech = max_speech
        # 前滚至少要装得下判有声的那几块，否则开头的字会丢
        self.pre_roll = max(pre_roll, min_speech)
        self.tail = max(1, round(TAIL_SECONDS / self.block_seconds))
        self._recent: deque[np.ndarray] = deque(maxlen=self.pre_roll)  # 最近几块，留给下一段当开头
        self._blocks = 0  # 一共喂了多少块
        self._run = 0  # 连续有声的块数
        self._segment: list[np.ndarray] | None = None
        self._first_speech = 0  # 段内第一块有声在第几块
        self._last_speech = 0  # 段内最后一次有声是在第几块
        self._silent = 0  # 段内连续静音的块数

    @classmethod
    def from_config(cls, config: VadConfig, sample_rate: int, block_size: int) -> "Segmenter":
        def blocks(milliseconds: float) -> int:
            return _to_blocks(milliseconds, sample_rate, block_size)

        return cls(
            sample_rate,
            block_size,
            config.threshold,
            blocks(config.min_speech_ms),
            blocks(config.end_silence_ms),
            blocks(config.max_speech_ms),
            blocks(config.pre_roll_ms),
        )

    @property
    def in_speech(self) -> bool:
        return self._segment is not None

    def reset(self) -> None:
        """丢掉正在跟踪的进度，回到刚开始听的状态。"""
        self._recent.clear()
        self._run = 0
        self._segment = None

    def skip(self, count: int = 1) -> None:
        """跳过几块不处理（比如助手在说话时收到的声音），只让时间往前走，事件里的时间才准。"""
        self._blocks += count

    def feed(self, block: np.ndarray, probability: float) -> Iterator[SegmentEvent]:
        """送入一块音频和它的有声概率，产出这次触发的事件。"""
        self._blocks += 1
        loud = probability >= self.threshold
        if self._segment is None:
            yield from self._listen(block, loud)
        else:
            yield from self._hold(block, loud)

    def flush(self) -> Iterator[SegmentEvent]:
        """音频流结束时调用：还在说话中的那一段直接收尾。"""
        if self._segment is not None:
            yield self._finish()

    def _listen(self, block: np.ndarray, loud: bool) -> Iterator[SegmentEvent]:
        self._recent.append(block)
        self._run = self._run + 1 if loud else 0
        if self._run < self.min_speech:
            return
        self._segment = list(self._recent)
        self._recent.clear()
        # 最近 self._run 块就是刚开始的这段有声
        self._first_speech = len(self._segment) - self._run + 1
        self._last_speech = len(self._segment)
        self._silent = 0
        yield SpeechStarted(at=self._blocks * self.block_seconds)

    def _hold(self, block: np.ndarray, loud: bool) -> Iterator[SegmentEvent]:
        self._segment.append(block)
        if loud:
            self._last_speech = len(self._segment)
            self._silent = 0
        else:
            self._silent += 1
        # 尾部静音够久，或者说到上限了，这一段就结束
        if self._silent >= self.end_silence or len(self._segment) >= self.max_speech:
            yield self._finish()

    def _finish(self) -> SpeechEnded:
        segment = self._segment
        audio = np.concatenate(segment[: self._last_speech + self.tail])
        # 刚结束的这段的最后几块留作下一段的开头
        self._recent = deque(segment[-self.pre_roll :], maxlen=self.pre_roll)
        self._segment = None
        self._run = 0
        start = (self._blocks - len(segment)) * self.block_seconds
        speech = (self._last_speech - self._first_speech + 1) * self.block_seconds
        return SpeechEnded(audio=audio, start=start, end=start + len(audio) / self.sample_rate, speech_seconds=speech)
