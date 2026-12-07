"""实时查看 VAD：终端里滚动显示状态，有说话就打印起止，并把每段存成 wav。"""

import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import soundfile as sf

from voice_assistant.audio.levels import dbfs, rms
from voice_assistant.audio.sources import AudioSource
from voice_assistant.vad.segmenter import SegmentEvent, Segmenter, SpeechEnded, SpeechStarted
from voice_assistant.vad.silero import SileroVad

if TYPE_CHECKING:
    from voice_assistant.wake.gate import WakeGate

# 终端转义序列：擦掉当前行。只在真正的终端里用。
ERASE_LINE = "\r\x1b[2K"

# 助手说完以后再多丢这么久的声音，等扬声器的余音散掉
RESUME_TAIL_SECONDS = 0.3


def watch(
    source: AudioSource,
    vad: SileroVad,
    segmenter: Segmenter,
    on_event: Callable[[SegmentEvent], None],
    on_block: Callable[[float, float, float], None] | None = None,
    seconds: float | None = None,
    paused: Callable[[], bool] | None = None,
    gate: "WakeGate | None" = None,
) -> float:
    """逐块跑 VAD 和断句，直到音频源结束或处理满 seconds 秒；返回处理的音频时长（秒）。

    paused() 返回 True 的期间（助手在忙：等回答或者在说话）收到的声音直接丢掉；
    恢复时清掉 VAD 和断句的状态，再多丢一会儿余音。
    接了 gate（唤醒词）时，被叫醒之前说出的话不会送到 on_event。
    """
    if paused is not None and not callable(paused):
        raise TypeError("paused 要是一个函数，比如 lambda: monitor.speaking；传了个值过来，收音永远停不下来")
    is_paused = paused or (lambda: False)
    was_paused = False
    drop = 0  # 还要丢几块
    processed = 0
    limit = None if seconds is None else round(seconds * source.sample_rate)
    for block in source.blocks():
        processed += len(block)
        now = processed / source.sample_rate
        probability = 0.0
        if is_paused():
            was_paused = True
            segmenter.skip()
            if gate is not None:
                gate.handle(block, probability, (), now, busy=True)
        else:
            if was_paused:
                vad.reset()
                segmenter.reset()
                drop = round(RESUME_TAIL_SECONDS * source.sample_rate / len(block))
                was_paused = False
            if drop:
                drop -= 1
                segmenter.skip()
            else:
                probability = vad.probability(block)
                events = segmenter.feed(block, probability)
                if gate is not None:
                    events = gate.handle(block, probability, events, now, busy=False)
                for event in events:
                    on_event(event)
        if on_block is not None:
            on_block(probability, rms(block), now)
        if limit is not None and processed >= limit:
            break
    if gate is None or gate.awake:  # 待机时不该把最后半句放出来
        for event in segmenter.flush():
            on_event(event)
    return processed / source.sample_rate


class VadMonitor:
    """把断句事件打到终端，并把每段音频存成 wav。"""

    def __init__(self, sample_rate: int, save_dir: Path | None = None, out: TextIO | None = None):
        self.sample_rate = sample_rate
        self.save_dir = save_dir
        self.out = sys.stdout if out is None else out
        self.segments = 0
        self.audio_seconds = 0.0
        self.elapsed = 0.0
        self.show_status = True  # 是否在终端里画滚动状态行
        self._live = self.out.isatty()
        self._speaking_since: float | None = None

    @property
    def speaking(self) -> bool:
        """助手在忙。接了大模型的子类会改写：从话发出去到声音放完都是 True，这段时间收到的声音要丢掉。"""
        return False

    def on_wake(self, keyword: str) -> None:
        """被叫醒了。接了唤醒词的子类按需改写。"""

    def on_sleep(self) -> None:
        """静默够久，回到待机了。接了唤醒词的子类按需改写。"""

    def on_event(self, event: SegmentEvent) -> None:
        if isinstance(event, SpeechStarted):
            self._print(f"{event.at:8.2f}s  开始")
            self._speaking_since = event.at
            return

        self.segments += 1
        self.audio_seconds += len(event.audio) / self.sample_rate
        self._speaking_since = None
        line = self.describe(event)
        saved = self._save(event)
        self._print(line + (f"  → {saved}" if saved else ""))

    def describe(self, event: SpeechEnded) -> str:
        """一段语音结束时打印的内容；子类可以换成别的，比如识别出的文字。"""
        duration = len(event.audio) / self.sample_rate
        return f"{event.end:8.2f}s  结束  这一段 {duration:.2f} 秒"

    def _save(self, event: SpeechEnded) -> Path | None:
        if self.save_dir is None:
            return None
        self.save_dir.mkdir(parents=True, exist_ok=True)
        path = self.save_dir / f"{self.segments:04d}.wav"
        sf.write(path, event.audio, self.sample_rate, subtype="PCM_16")
        return path

    def on_block(self, probability: float, level: float, seconds: float) -> None:
        self.elapsed = seconds  # 计时始终更新；状态行只在终端里、且没被关掉时才画
        if not (self._live and self.show_status):
            return
        if self._speaking_since is None:
            state = f"静音 {seconds:6.1f} 秒"
        else:
            state = f"说话中 {seconds - self._speaking_since:5.2f} 秒"
        self.out.write(ERASE_LINE + f"有声概率 {probability:.2f}   电平 {dbfs(level):>11}   {state}")
        self.out.flush()

    def finish(self, interrupted: bool = False) -> None:
        if self._live:
            # Ctrl+C 之后终端会在状态行末尾回显 ^C，所以另起一行；正常结束则把状态行擦掉
            self.out.write("\n" if interrupted else ERASE_LINE)
        self.out.write(f"—— 共 {self.segments} 段，语音 {self.audio_seconds:.1f} 秒 / 监听 {self.elapsed:.1f} 秒 ——\n")
        self.out.flush()

    def _print(self, line: str) -> None:
        if self._live:
            self.out.write(ERASE_LINE)
        self.out.write(line + "\n")
        self.out.flush()
