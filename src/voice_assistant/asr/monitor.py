"""把 VAD 切出的每一段语音识别成文字。"""

import time
from pathlib import Path
from typing import TextIO

from voice_assistant.asr.sense_voice import SenseVoice
from voice_assistant.vad.monitor import VadMonitor
from voice_assistant.vad.segmenter import SpeechEnded


class AsrMonitor(VadMonitor):
    """在 VAD 监视器的基础上，每段语音结束时做一次识别，并把文字和录音对应记下来。"""

    def __init__(
        self,
        recognizer: SenseVoice,
        sample_rate: int,
        min_speech_ms: int = 250,
        save_dir: Path | None = None,
        out: TextIO | None = None,
    ):
        super().__init__(sample_rate, save_dir, out)
        self._recognizer = recognizer
        self._min_speech_seconds = min_speech_ms / 1000
        self.transcripts: list[str] = []  # 每一段识别出的文字；跳过的是空字符串
        self.recognize_seconds = 0.0
        self.last_recognize_seconds = 0.0

    def describe(self, event: SpeechEnded) -> str:
        text = self.transcribe(event)
        if text is None:
            return f"{event.end:8.2f}s  有声只有 {1000 * event.speech_seconds:.0f} 毫秒，太短，不识别"
        return f"{event.end:8.2f}s  {text or '（没识别出内容）'}   [识别 {1000 * self.last_recognize_seconds:.0f} 毫秒]"

    def transcribe(self, event: SpeechEnded) -> str | None:
        """识别这段语音并记到 transcripts 里；太短不识别的返回 None。"""
        # 模型对短促的非人声（敲击、碰撞）会编出文字，太短的不送进识别
        if event.speech_seconds < self._min_speech_seconds:
            self.transcripts.append("")
            return None
        started = time.perf_counter()
        text = self._recognizer.transcribe(event.audio, self.sample_rate)
        self.last_recognize_seconds = time.perf_counter() - started
        self.recognize_seconds += self.last_recognize_seconds
        self.transcripts.append(text)
        return text

    def _save(self, event: SpeechEnded) -> Path | None:
        path = super()._save(event)
        if path is not None:  # 文件名和识别结果记在一起，方便回头核对哪句识别错了
            with (self.save_dir / "transcripts.txt").open("a", encoding="utf-8") as log:
                log.write(f"{path.name}\t{self.transcripts[-1]}\n")
        return path
