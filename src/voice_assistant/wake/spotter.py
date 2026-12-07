"""唤醒词检测：sherpa-onnx 的关键词检测模型，流式的，每块音频算不到 1 毫秒。"""

from pathlib import Path

import numpy as np
import sherpa_onnx

from voice_assistant.config import WakeConfig
from voice_assistant.wake.keywords import WakeError, keyword_tokens

MODEL_DIR_NAME = "kws-zipformer-zh"
SAMPLE_RATE = 16000
_ENCODER = "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
_DECODER = "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
_JOINER = "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"


class WakeWord:
    def __init__(self, model_dir: Path, config: WakeConfig | None = None):
        config = config or WakeConfig()
        names = (_ENCODER, _DECODER, _JOINER, "tokens.txt")
        if not all((model_dir / name).exists() for name in names):
            raise WakeError(f"找不到唤醒词模型 {model_dir}：先运行 uv run va models download {MODEL_DIR_NAME}")

        tokens = keyword_tokens(config.keyword)
        unknown = [token for token in tokens if token not in _vocabulary(model_dir / "tokens.txt")]
        if unknown:
            raise WakeError(f"唤醒词「{config.keyword}」里有模型不认识的音：{' '.join(unknown)}")
        self.keyword = config.keyword.strip()
        self.threshold = config.threshold
        self._write_keywords(model_dir / "keywords.txt", tokens)

        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(model_dir / "tokens.txt"),
            encoder=str(model_dir / _ENCODER),
            decoder=str(model_dir / _DECODER),
            joiner=str(model_dir / _JOINER),
            keywords_file=str(model_dir / "keywords.txt"),
            num_threads=1,
            keywords_threshold=config.threshold,
        )
        self._stream = self._spotter.create_stream()

    def feed(self, block: np.ndarray) -> str | None:
        """送进一块 16kHz 的单声道音频；判定出唤醒词时返回它，否则返回 None。

        判定不是即刻的：唤醒词说完之后还要再送进零点几秒的音频才会出结果。
        """
        self._stream.accept_waveform(SAMPLE_RATE, block)
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
        found = self._spotter.get_result(self._stream)
        if found:
            self.reset()
        return found or None

    def reset(self) -> None:
        """丢掉还没判完的上下文，重新开始听。"""
        self._stream = self._spotter.create_stream()

    def _write_keywords(self, path: Path, tokens: list[str]) -> None:
        content = f"{' '.join(tokens)} @{self.keyword.replace(' ', '')}\n"  # 关键词文件按空格分栏，名字里不能有空格
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")


def _vocabulary(path: Path) -> set[str]:
    return {line.split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
