import io

import numpy as np
import pytest

from voice_assistant.asr.monitor import AsrMonitor
from voice_assistant.asr.sense_voice import AsrError, SenseVoice, clean_text
from voice_assistant.vad.segmenter import SpeechEnded


def letters(text: str) -> str:
    return "".join(char.lower() for char in text if char.isalnum())


def character_error_rate(reference: str, hypothesis: str) -> float:
    """编辑距离除以参考长度；比较前忽略标点和大小写。"""
    reference, hypothesis = letters(reference), letters(hypothesis)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, 1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1] / len(reference)


def test_clean_text_treats_punctuation_only_as_empty():
    assert clean_text("  你好。 ") == "你好。"
    assert clean_text("。") == ""
    assert clean_text("…") == ""


def test_missing_model_points_at_the_download_command(tmp_path):
    with pytest.raises(AsrError, match="va models download"):
        SenseVoice(tmp_path)


def test_speech_is_transcribed(sense_voice, speech):
    assert character_error_rate(speech.text, sense_voice.transcribe(speech.audio)) <= 0.1


def test_numbers_and_dates_come_out_as_digits(sense_voice, synthesize_speech):
    clip = synthesize_speech("现在是2026年12月4日下午三点", "It is 3 pm on December 4th 2026")

    text = sense_voice.transcribe(clip.audio)

    assert character_error_rate(clip.text, text) <= 0.1
    assert "2026" in text


class FakeRecognizer:
    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def transcribe(self, samples, sample_rate=16000):
        self.calls += 1
        return self.text


def ended(speech_seconds: float) -> SpeechEnded:
    return SpeechEnded(audio=np.zeros(16000, dtype=np.float32), start=0.0, end=1.0, speech_seconds=speech_seconds)


def test_monitor_transcribes_each_segment_and_logs_the_text_next_to_the_recording(tmp_path):
    recognizer = FakeRecognizer("今天天气怎么样")
    out = io.StringIO()
    monitor = AsrMonitor(recognizer, 16000, save_dir=tmp_path, out=out)

    monitor.on_event(ended(1.0))

    assert recognizer.calls == 1
    assert "今天天气怎么样" in out.getvalue()
    assert (tmp_path / "transcripts.txt").read_text(encoding="utf-8") == "0001.wav\t今天天气怎么样\n"


def test_monitor_does_not_transcribe_segments_too_short_to_be_speech(tmp_path):
    recognizer = FakeRecognizer("Yeah")
    out = io.StringIO()
    monitor = AsrMonitor(recognizer, 16000, save_dir=tmp_path, out=out)

    monitor.on_event(ended(0.1))

    assert recognizer.calls == 0
    assert "太短，不识别" in out.getvalue()
    assert monitor.transcripts == [""]
