"""只听唤醒词：终端里显示电平，每听到一次打印一行。调唤醒词和阈值的时候用。"""

import sys
from typing import TextIO

from voice_assistant.audio.levels import dbfs, rms
from voice_assistant.audio.sources import AudioSource
from voice_assistant.vad.monitor import ERASE_LINE
from voice_assistant.wake.spotter import WakeWord


class WakeMonitor:
    def __init__(self, spotter: WakeWord, out: TextIO | None = None):
        self.spotter = spotter
        self.out = sys.stdout if out is None else out
        self.detections = 0
        self.elapsed = 0.0
        self._live = self.out.isatty()

    def run(self, source: AudioSource, seconds: float | None = None) -> float:
        """一直听到音频源结束或处理满 seconds 秒；返回处理的音频时长（秒）。"""
        processed = 0
        limit = None if seconds is None else round(seconds * source.sample_rate)
        for block in source.blocks():
            keyword = self.spotter.feed(block)
            processed += len(block)
            self.elapsed = processed / source.sample_rate
            if keyword:
                self.detections += 1
                self._print(f"{self.elapsed:8.2f}s  唤醒：{keyword}")
            elif self._live:
                self.out.write(f"{ERASE_LINE}电平 {dbfs(rms(block)):>11}   待机：说“{self.spotter.keyword}”")
                self.out.flush()
            if limit is not None and processed >= limit:
                break
        return self.elapsed

    def finish(self, interrupted: bool = False) -> None:
        if self._live:
            # Ctrl+C 之后终端会在状态行末尾回显 ^C，所以另起一行；正常结束则把状态行擦掉
            self.out.write("\n" if interrupted else ERASE_LINE)
        self.out.write(f"—— 共唤醒 {self.detections} 次 / 监听 {self.elapsed:.1f} 秒 ——\n")
        self.out.flush()

    def _print(self, line: str) -> None:
        if self._live:
            self.out.write(ERASE_LINE)
        self.out.write(line + "\n")
        self.out.flush()
