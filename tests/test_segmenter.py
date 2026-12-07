import numpy as np
import pytest

from voice_assistant.config import VadConfig
from voice_assistant.vad.segmenter import Segmenter, SpeechEnded, SpeechStarted

BLOCK_SECONDS = 0.032
BLOCK = np.zeros(512, dtype=np.float32)


def make_segmenter(**overrides) -> Segmenter:
    # 毫秒数都是 32 的整数倍，换算成块数没有歧义：3 / 16 / 469 / 9 块
    timings = dict(min_speech_ms=96, end_silence_ms=512, max_speech_ms=15008, pre_roll_ms=288)
    return Segmenter.from_config(VadConfig(**{**timings, **overrides}), 16000, 512)


def feed(segmenter: Segmenter, probabilities: list[float]) -> list:
    events = [event for p in probabilities for event in segmenter.feed(BLOCK, p)]
    return events + list(segmenter.flush())


def test_config_defaults_round_to_expected_blocks():
    segmenter = Segmenter.from_config(VadConfig(), 16000, 512)
    assert (segmenter.min_speech, segmenter.end_silence, segmenter.max_speech, segmenter.pre_roll) == (3, 16, 469, 9)


def test_silence_produces_no_events():
    assert feed(make_segmenter(), [0.0] * 100) == []


def test_brief_blip_is_ignored():
    assert feed(make_segmenter(), [0.0] * 20 + [0.9, 0.9] + [0.0] * 20) == []


def test_speech_starts_a_segment_and_silence_ends_it():
    events = feed(make_segmenter(), [0.0] * 20 + [0.9] * 3 + [0.0] * 16)

    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]
    started, ended = events
    assert started.at == pytest.approx(23 * BLOCK_SECONDS)  # 第 23 块判定开始
    assert ended.start == pytest.approx(14 * BLOCK_SECONDS)  # 开头往前带了 9 块
    assert ended.end == pytest.approx(28 * BLOCK_SECONDS)  # 最后一次有声（第 23 块）之后留 5 块
    assert ended.speech_seconds == pytest.approx(3 * BLOCK_SECONDS)
    assert len(ended.audio) == 14 * 512


def test_a_dip_below_threshold_does_not_end_the_segment():
    events = feed(make_segmenter(), [0.9] * 5 + [0.1] * 10 + [0.9] * 5 + [0.0] * 16)

    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]
    assert events[1].end == pytest.approx(25 * BLOCK_SECONDS)  # 第 20 块之后留 5 块
    assert events[1].speech_seconds == pytest.approx(20 * BLOCK_SECONDS)  # 从第 1 块有声到第 20 块


def test_segment_is_cut_at_the_maximum_length():
    segmenter = make_segmenter()
    events = [event for _ in range(600) for event in segmenter.feed(BLOCK, 0.9)]

    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded, SpeechStarted]
    assert len(events[1].audio) == 469 * 512
    assert events[2].at == pytest.approx(472 * BLOCK_SECONDS)  # 截断后还在说，3 块后重新开始
    assert segmenter.in_speech


def test_flush_ends_an_open_segment():
    segmenter = make_segmenter()
    events = [event for _ in range(10) for event in segmenter.feed(BLOCK, 0.9)]
    assert [type(e) for e in events] == [SpeechStarted]

    (ended,) = list(segmenter.flush())

    assert not segmenter.in_speech
    assert len(ended.audio) == 10 * 512
    assert ended.start == 0.0
    assert ended.end == pytest.approx(10 * BLOCK_SECONDS)


def test_reset_drops_the_segment_being_tracked():
    segmenter = make_segmenter()
    for _ in range(10):
        list(segmenter.feed(BLOCK, 0.9))
    assert segmenter.in_speech

    segmenter.reset()

    assert not segmenter.in_speech
    events = feed(segmenter, [0.9] * 3 + [0.0] * 16)  # 重新开始的一段不带上打断之前的声音
    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]
    assert events[0].at == pytest.approx(13 * BLOCK_SECONDS)  # 时间不倒退：前面喂过的 10 块还算数
    assert len(events[1].audio) == (3 + 5) * 512


def test_skipped_blocks_only_move_the_clock():
    segmenter = make_segmenter()
    segmenter.skip(100)

    events = feed(segmenter, [0.9] * 3)

    assert events[0].at == pytest.approx(103 * BLOCK_SECONDS)
