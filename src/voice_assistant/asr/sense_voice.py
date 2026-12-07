"""SenseVoice 离线识别（sherpa-onnx）：一整段语音进去，文字出来。

模型自带标点和数字规范化，还能顺带给出语种和情绪标签；中英日韩粤都认。
"""

from pathlib import Path

import numpy as np
import sherpa_onnx

from voice_assistant.config import AsrConfig

# models/ 下这个模型所在的目录名，和 models.MODELS 里的名字一致
MODEL_DIR_NAME = "sense-voice"


class AsrError(RuntimeError):
    """识别模型不可用。"""


class SenseVoice:
    def __init__(self, model_dir: Path, config: AsrConfig | None = None):
        config = config or AsrConfig()
        model, tokens = model_dir / "model.int8.onnx", model_dir / "tokens.txt"
        if not (model.exists() and tokens.exists()):
            raise AsrError(f"找不到 SenseVoice 模型（{model_dir}）：先运行 uv run va models download")
        try:
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model),
                tokens=str(tokens),
                num_threads=config.num_threads,
                use_itn=config.use_itn,
                language=config.language,
            )
        except (RuntimeError, OSError) as e:
            raise AsrError(f"加载不了 SenseVoice 模型：{e}") from e

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        """识别一段 16kHz 单声道语音，返回文字。"""
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate=sample_rate, waveform=np.ascontiguousarray(samples, dtype=np.float32))
        self._recognizer.decode_stream(stream)
        return clean_text(stream.result.text)


def clean_text(text: str) -> str:
    """去掉首尾空白；只有标点没有文字的当作空。"""
    text = text.strip()
    return text if any(char.isalnum() for char in text) else ""
