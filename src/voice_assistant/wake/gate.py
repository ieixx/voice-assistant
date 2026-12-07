"""待机和醒着的切换：待机时只认唤醒词，醒着的时候说出的话才放行。"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from voice_assistant.vad.segmenter import SegmentEvent, SpeechEnded, SpeechStarted

if TYPE_CHECKING:
    from voice_assistant.vad.segmenter import Segmenter
    from voice_assistant.wake.spotter import WakeWord

# 唤醒词说完之后判定会晚零点几秒（实测中位数 340 毫秒）。这么久之内判定出来，都算刚说完的那一句把它叫醒的
LATE_WAKE_SECONDS = 1.0


class WakeGate:
    """接在 VAD 和断句的后面，决定哪些话放行给上面。

    待机时每句话都说完先留着，等唤醒词的判定下来：判定出来，这句话就放行；没判定出来，这句话就丢掉。
    所以"你好小贝，现在几点了"连着说也不会丢字。
    """

    def __init__(
        self,
        spotter: "WakeWord",
        segmenter: "Segmenter",
        awake_seconds: float = 10.0,
        on_wake: Callable[[str], None] | None = None,
        on_sleep: Callable[[], None] | None = None,
        on_interrupt: Callable[[], None] | None = None,
    ):
        self.awake = False
        self.spotter = spotter
        self._segmenter = segmenter
        self._awake_seconds = awake_seconds
        self._on_wake = on_wake
        self._on_sleep = on_sleep
        self._on_interrupt = on_interrupt  # 它说话时听到唤醒词：让上面打断自己
        self._idle_since = 0.0  # 上一次有动静的时刻，秒
        self._pending: SpeechEnded | None = None  # 待机时刚说完的一句，先留着看是不是在叫它
        self._pending_ended_at = 0.0
        self._face_name: str | None = None  # PresenceWatcher 线程写：认出的人在场的名字

    def set_face(self, name: str | None) -> None:
        """人脸那边认出/没认出人在场（另一个线程调）。在场就不用叫唤醒词。"""
        self._face_name = name

    def handle(self, block: np.ndarray, probability: float, events, now: float, busy: bool) -> list[SegmentEvent]:
        """一块音频的处理结果：要放行给上面的事件。busy 表示助手在忙（正在回答/说话），唤醒词这时是打断它。"""
        if busy:
            self._idle_since = now
            keyword = self.spotter.feed(block)  # 它说话时照常听唤醒词：听到就打断
            if keyword is not None and self._on_interrupt is not None:
                self._on_interrupt()
            return []
        events = tuple(events)  # 断句器给的是个生成器：先取出来，下面才好判断这一块有没有事件
        if self._segmenter.in_speech or events:  # 按断句的结果算"有说话"：检测偶尔跳一下的噪声不算
            self._idle_since = now
        if self.awake:
            if self._face_name is None and now - self._idle_since >= self._awake_seconds:
                self._sleep()
            return list(events)
        if self._face_name is not None:  # 认出的人在场：不用叫唤醒词
            self._wake(now, label=f"看到 {self._face_name}")
            return list(events)

        passed = []
        for event in events:
            if isinstance(event, SpeechStarted):
                self._pending = None  # 又开口说别的了：刚说完那句不是在叫它
            elif isinstance(event, SpeechEnded):
                self._pending, self._pending_ended_at = event, now
        keyword = self.spotter.feed(block)
        if keyword is not None:
            if self._pending is not None and now - self._pending_ended_at <= LATE_WAKE_SECONDS:
                passed.append(self._pending)  # 唤醒词是说完了才判定出来的：把刚说完的那句补放行
            self._wake(now, label=self.spotter.keyword)
            return passed
        if self._pending is not None and now - self._pending_ended_at > LATE_WAKE_SECONDS:
            self._pending = None  # 等这么久判定还没下来：这句话不是在叫它
        return passed

    def _wake(self, now: float, label: str) -> None:
        self.awake = True
        self._idle_since = now
        self._pending = None
        if self._on_wake is not None:
            self._on_wake(label)

    def _sleep(self) -> None:
        self.awake = False
        self._pending = None
        self.spotter.reset()
        if self._on_sleep is not None:
            self._on_sleep()
