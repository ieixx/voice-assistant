"""Qwen3-TTS 的测试：没下载模型就跳过需要模型的那几条。"""

from pathlib import Path

import numpy as np
import pytest

from voice_assistant.config import TtsConfig
from voice_assistant.tts import qwen3
from voice_assistant.tts.qwen3 import QwenTts, TtsError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LINE = "今天天气晴朗，适合出门走走。"


@pytest.fixture(scope="session")
def qwen_tts() -> QwenTts:
    model_dir = PROJECT_ROOT / "models" / qwen3.MODEL_DIR_NAME
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("还没下载 Qwen3-TTS 模型：uv run va models download qwen3-tts-0.6b")
    return QwenTts(model_dir, TtsConfig())


def test_a_missing_model_points_at_the_download_command(tmp_path):
    with pytest.raises(TtsError, match="va models download qwen3-tts-0.6b"):
        QwenTts(tmp_path)


def test_an_unknown_voice_lists_the_choices(tmp_path, monkeypatch):
    import mlx_audio.tts

    class DummyModel:
        sample_rate = 24000

        def get_supported_speakers(self):
            return ["serena", "ryan"]

    monkeypatch.setattr(mlx_audio.tts, "load", lambda path: DummyModel())
    (tmp_path / "model.safetensors").write_bytes(b"")

    with pytest.raises(TtsError, match="可选：serena、ryan"):
        QwenTts(tmp_path, TtsConfig(voice="nope"))


def test_text_becomes_speech_with_little_leading_silence(qwen_tts):
    audio = qwen_tts.synthesize(LINE)

    assert qwen_tts.sample_rate == 24000 and audio.dtype == np.float32 and audio.ndim == 1
    assert 0.5 < len(audio) / 24000 < 8 and np.abs(audio).max() > 0.05
    loud = np.flatnonzero(np.abs(audio) > 0.006)
    assert loud[0] / 24000 <= qwen3.LEADING_SILENCE_SECONDS + 0.02  # 开头的空白剪短了


def test_speech_is_delivered_in_chunks_while_being_generated(qwen_tts):
    chunks = list(qwen_tts.chunks(LINE))

    assert len(chunks) >= 2
    assert all(chunk.dtype == np.float32 and len(chunk) for chunk in chunks)
    assert sum(len(chunk) for chunk in chunks) == len(np.concatenate(chunks))


def test_generated_speech_is_intelligible(qwen_tts, sense_voice):
    """本地合成出来的声音，再让识别模型听一遍，应该能听回原来的句子。"""
    from test_asr import character_error_rate

    heard = sense_voice.transcribe(qwen_tts.synthesize(LINE))

    assert character_error_rate(LINE, heard) <= 0.15
