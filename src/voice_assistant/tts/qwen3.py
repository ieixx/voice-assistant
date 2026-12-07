"""Qwen3-TTS（本地，mlx-audio）：把一句话变成 24kHz 的声音，边合成边给。"""

from collections.abc import Iterator
from contextlib import redirect_stdout
from pathlib import Path
import sys

import numpy as np

from voice_assistant.config import TtsConfig

MODEL_DIR_NAME = "qwen3-tts-0.6b"

# 模型每句开头会先生成约 0.2 秒的空白，剪到只剩这么多，出声更早
LEADING_SILENCE_SECONDS = 0.05
_ONSET_LEVEL = 0.006  # 幅度超过它算开始出声


class TtsError(RuntimeError):
    """模型没下载、音色不对，或者合成失败。"""


class QwenTts:
    def __init__(self, model_dir: Path, config: TtsConfig | None = None):
        config = config or TtsConfig()
        if not (model_dir / "model.safetensors").exists():
            raise TtsError(f"找不到语音合成模型 {model_dir}：先运行 uv run va models download {MODEL_DIR_NAME}")

        from mlx_audio.tts import load  # 延迟导入：加载 mlx 和 transformers 要好几秒

        try:
            with redirect_stdout(sys.stderr):  # 加载时它会往标准输出打印几行日志，别混进程序自己的输出
                self._model = load(str(model_dir))
        except Exception as e:
            raise TtsError(f"语音合成模型加载失败：{e}") from e
        self.sample_rate = int(self._model.sample_rate)
        self.voices: list[str] = list(self._model.get_supported_speakers())
        if config.voice not in self.voices:
            raise TtsError(f"没有音色 {config.voice!r}，可选：{'、'.join(self.voices)}")
        self.voice = config.voice
        self._language = config.language
        self._chunk_seconds = config.chunk_seconds

    def chunks(self, text: str, voice: str | None = None) -> Iterator[np.ndarray]:
        """逐块产出这句话的声音（单声道 float32，采样率 sample_rate），每块约 chunk_seconds 长。"""
        for index, result in enumerate(
            self._model.generate(
                text, voice=voice or self.voice, lang_code=self._language, stream=True, streaming_interval=self._chunk_seconds
            )
        ):
            audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
            if index == 0:
                audio = _trim_leading_silence(audio, self.sample_rate)
            if len(audio):
                yield audio

    def synthesize(self, text: str, voice: str | None = None) -> np.ndarray:
        """整句合成完再返回。"""
        chunks = list(self.chunks(text, voice))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _trim_leading_silence(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    loud = np.flatnonzero(np.abs(audio) > _ONSET_LEVEL)
    keep = int(LEADING_SILENCE_SECONDS * sample_rate)
    if len(loud) == 0 or loud[0] <= keep:
        return audio
    return audio[loud[0] - keep :]
