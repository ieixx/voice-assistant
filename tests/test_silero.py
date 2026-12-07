import numpy as np
import pytest
import soundfile as sf

from voice_assistant.audio.sources import FileSource
from voice_assistant.config import VadConfig
from voice_assistant.vad.monitor import watch
from voice_assistant.vad.segmenter import Segmenter, SpeechEnded, SpeechStarted
from voice_assistant.vad.silero import BLOCK_SIZE, SAMPLE_RATE, SileroVad

SILENCE = np.zeros(BLOCK_SIZE, dtype=np.float32)


def test_silence_and_white_noise_are_not_speech():
    vad = SileroVad()
    rng = np.random.default_rng(0)
    noise = [rng.standard_normal(BLOCK_SIZE).astype(np.float32) * 0.1 for _ in range(50)]

    assert max(vad.probability(block) for block in noise) < 0.5
    assert max(vad.probability(SILENCE) for _ in range(50)) < 0.5


def test_reset_returns_the_model_to_a_fresh_state():
    vad = SileroVad()
    rng = np.random.default_rng(1)
    for _ in range(20):
        vad.probability(rng.standard_normal(BLOCK_SIZE).astype(np.float32))

    vad.reset()

    assert vad.probability(SILENCE) == SileroVad().probability(SILENCE)


def test_block_size_is_enforced():
    with pytest.raises(ValueError, match="512"):
        SileroVad().probability(np.zeros(256, dtype=np.float32))


def run_vad(tmp_path, pieces: list[np.ndarray]) -> list:
    path = tmp_path / "clip.wav"
    sf.write(path, np.concatenate(pieces), SAMPLE_RATE)
    events: list = []
    watch(FileSource(path), SileroVad(), Segmenter.from_config(VadConfig(), SAMPLE_RATE, BLOCK_SIZE), events.append)
    return events


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * SAMPLE_RATE), dtype=np.float32)


def test_speech_is_detected_quickly_and_not_clipped(tmp_path, speech):
    onset = 1.5
    events = run_vad(tmp_path, [silence(onset), speech.audio, silence(1.5)])
    speech_end = onset + len(speech.audio) / SAMPLE_RATE

    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]
    started, ended = events
    assert 0 <= started.at - onset <= 0.2  # 200ms 内判定开始
    assert ended.start <= onset  # 开头往前留了音频，第一个字不会丢
    assert ended.end >= speech_end  # 结尾没被切


def test_a_pause_between_sentences_splits_them(tmp_path, speech):
    duration = len(speech.audio) / SAMPLE_RATE
    onsets = [0.5, 0.5 + duration + 1.2]
    events = run_vad(tmp_path, [silence(0.5), speech.audio, silence(1.2), speech.audio, silence(1.0)])

    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded, SpeechStarted, SpeechEnded]
    for onset, ended in zip(onsets, [events[1], events[3]]):
        assert ended.start <= onset  # 每一句都完整落在自己那一段里
        assert ended.end >= onset + duration
