"""唤醒词的测试：拼音、待机和醒着的切换、只听唤醒词的监视器；最后几条用真的唤醒词模型（没下载就跳过）。"""

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from conftest import PROJECT_ROOT, RATE, FakeSpotter
from voice_assistant.config import VadConfig, WakeConfig
from voice_assistant.vad.monitor import watch
from voice_assistant.vad.segmenter import Segmenter, SpeechEnded, SpeechStarted
from voice_assistant.wake.gate import WakeGate
from voice_assistant.wake.keywords import WakeError, command_after_wake, keyword_tokens
from voice_assistant.wake.monitor import WakeMonitor
from voice_assistant.wake.spotter import WakeWord

BLOCK_SECONDS = 0.032
BLOCK = np.zeros(512, dtype=np.float32)


# ---- 拼音 ----


def test_a_chinese_keyword_is_spelled_the_way_the_model_expects():
    assert keyword_tokens("你好小贝") == ["n", "ǐ", "h", "ǎo", "x", "iǎo", "b", "èi"]


def test_the_spelling_matches_the_ones_shipped_with_the_model():
    # 官方关键词文件里的几条：ü 在 j q x y 后面写成 u，y w 算声母，zh ch sh 是一个声母
    official = {
        "文森特卡索": "w én s ēn t è k ǎ s uǒ",
        "周望军": "zh ōu w àng j ūn",
        "朱丽楠": "zh ū l ì n án",
        "蒋友伯": "j iǎng y ǒu b ó",
        "女儿": "n ǚ ér",
        "法国": "f ǎ g uó",
        "见面会": "j iàn m iàn h uì",
        "落实": "l uò sh í",
    }
    for word, spelling in official.items():
        assert " ".join(keyword_tokens(word)) == spelling, word


def test_the_keyword_can_be_written_as_pinyin_with_tone_numbers():
    # 多音字被读错时用这种写法
    assert keyword_tokens("ni3 hao3 xiao3 bei4") == keyword_tokens("你好小贝")


def test_a_syllable_without_an_initial_is_just_the_final():
    assert keyword_tokens("爱") == ["ài"]


@pytest.mark.parametrize("keyword", ["", "  ", "你好abc", "你好，小贝", "ni3 ha0", "xiao3 bei", "NI3 HAO3"])
def test_a_keyword_that_cannot_be_read_is_an_error(keyword):
    with pytest.raises(WakeError):
        keyword_tokens(keyword)


@pytest.mark.parametrize(
    "text, keyword, command",
    [
        ("你好小贝，现在几点了？", "你好小贝", "现在几点了？"),
        ("你好，小贝，现在几点了？", "你好小贝", "现在几点了？"),  # 识别把标点插进了唤醒词中间
        ("你好小北，现在几点了", "你好小贝", "现在几点了"),  # 写成了同音字
        ("嗯，你好小备。明天呢", "你好小贝", "明天呢"),  # 唤醒词之前说的不算
        ("明天呢你好小贝", "你好小贝", ""),  # 之后的才算：唤醒词之前的"明天呢"不算
        ("你好，小贝。", "你好小贝", ""),  # 只叫了它一声
        ("hello 你好小贝 what time", "你好小贝", "what time"),
        ("你好小贝", "ni3 hao3 xiao3 bei4", ""),  # 唤醒词用拼音写的，也能对上
        ("今天天气怎么样", "你好小贝", "今天天气怎么样"),  # 这句话没叫它
        ("你好", "你好小贝", "你好"),
        ("小贝你好", "你好小贝", "小贝你好"),  # 字都在，顺序不对
        ("你好小宝贝", "你好小贝", "你好小宝贝"),  # 多了一个字，不是它
        ("", "你好小贝", ""),
        ("你好小贝", "", "你好小贝"),
    ],
)
def test_only_what_comes_after_the_wake_word_is_the_command(text, keyword, command):
    assert command_after_wake(text, keyword) == command


# ---- 待机和醒着的切换 ----


class Rig:
    """像 watch 那样把断句和唤醒词的关卡串起来，按秒数往前走。"""

    def __init__(self, spotter, awake_seconds: float = 10.0):
        self.segmenter = Segmenter.from_config(VadConfig(), RATE, 512)
        self.woken: list[str] = []
        self.slept: list[int] = []
        self.passed: list = []  # 放行给上面的事件
        self.gate = WakeGate(spotter, self.segmenter, awake_seconds, self.woken.append, lambda: self.slept.append(1))
        self.now = 0.0

    def run(self, seconds: float, loud=False, busy=False) -> None:
        for _ in range(round(seconds / BLOCK_SECONDS)):
            self.now += BLOCK_SECONDS
            probability = 0.9 if (loud(self.now) if callable(loud) else loud) else 0.0
            if busy:
                self.segmenter.skip()
                self.passed += self.gate.handle(BLOCK, probability, (), self.now, busy=True)
            else:
                self.passed += self.gate.handle(BLOCK, probability, self.segmenter.feed(BLOCK, probability), self.now, busy=False)


def test_in_standby_nothing_reaches_the_assistant_and_every_block_is_checked_for_the_wake_word():
    spotter = FakeSpotter()
    rig = Rig(spotter)

    rig.run(1.0, loud=True)
    rig.run(1.0)

    assert rig.passed == [] and rig.woken == [] and not rig.gate.awake
    assert spotter.fed == 62  # 一块都没漏


def test_waking_in_the_middle_of_an_utterance_passes_the_whole_utterance_through():
    # "你好小贝，现在几点了"一口气说：唤醒词说完 0.3 秒后判定出来，这时这句话还没说完
    spotter = FakeSpotter(detects_at=[1.3])
    rig = Rig(spotter)

    rig.run(2.0, loud=True)
    assert rig.woken == ["你好小贝"] and rig.passed == []  # 已经醒了，这句话还没结束

    rig.run(0.6)
    assert [type(event) for event in rig.passed] == [SpeechEnded]  # 说完整句才放行，不丢字


def test_a_verdict_that_comes_after_the_utterance_ends_still_releases_it():
    spotter = FakeSpotter(detects_at=[2.3])  # 这句话 1.5 秒断句，判定 0.8 秒后才下来
    rig = Rig(spotter)

    rig.run(1.0, loud=True)
    rig.run(1.0)
    assert rig.passed == [] and rig.woken == []  # 说完了，判定还没下来：先留着

    rig.run(0.5)
    assert rig.woken == ["你好小贝"] and [type(event) for event in rig.passed] == [SpeechEnded]


def test_a_verdict_more_than_a_second_late_wakes_it_but_drops_what_was_said():
    spotter = FakeSpotter(detects_at=[2.8])
    rig = Rig(spotter)

    rig.run(1.0, loud=True)
    rig.run(2.0)

    assert rig.woken == ["你好小贝"] and rig.passed == []


def test_starting_another_utterance_before_the_verdict_discards_the_previous_one():
    spotter = FakeSpotter(detects_at=[2.3])  # 第一句 1.5 秒断句，2.3 秒才判定；其间第二句已经开口
    rig = Rig(spotter)

    rig.run(1.0, loud=True)
    rig.run(0.5)
    rig.run(1.5, loud=True)
    assert rig.woken == ["你好小贝"] and rig.passed == []  # 第一句没放行

    rig.run(1.0)
    assert [type(event) for event in rig.passed] == [SpeechEnded]  # 第二句说完了，照常放行


def test_while_awake_every_utterance_is_passed_through():
    spotter = FakeSpotter(detects_at=[0.5])
    rig = Rig(spotter)

    rig.run(1.0, loud=True)
    rig.run(1.0)
    rig.run(1.0, loud=True)
    rig.run(0.6)

    assert rig.woken == ["你好小贝"]
    assert [type(event) for event in rig.passed] == [SpeechEnded, SpeechStarted, SpeechEnded]


def test_it_goes_back_to_standby_after_the_quiet_period():
    spotter = FakeSpotter(detects_at=[0.5])
    rig = Rig(spotter, awake_seconds=10)

    rig.run(1.0, loud=True)
    rig.run(10.3)
    assert rig.slept == []  # 这句话 1.5 秒才断完，离那时还不到 10 秒：计时从说完算起，不是从叫它算起

    rig.run(0.5)
    assert rig.slept == [1] and not rig.gate.awake
    assert spotter.resets == 1  # 回到待机后从头听唤醒词

    rig.run(1.0, loud=True)
    rig.run(0.6)
    assert len(rig.passed) == 1  # 待机时说的话又不算了


def test_isolated_noise_blips_do_not_count_as_speech():
    spotter = FakeSpotter(detects_at=[0.5])
    rig = Rig(spotter, awake_seconds=10)
    rig.run(1.0, loud=True)

    rig.run(11.2, loud=lambda now: int(now / 2) != int((now - BLOCK_SECONDS) / 2))  # 每 2 秒有一块被判成有声，凑不成一句话

    assert len(rig.slept) == 1


def test_while_the_assistant_is_busy_the_clock_restarts():
    spotter = FakeSpotter(detects_at=[0.5])  # 开头叫它一声：进入醒着的状态
    rig = Rig(spotter, awake_seconds=10)
    rig.run(1.0, loud=True)
    assert rig.gate.awake

    rig.run(10.3)  # 静默到 10 秒的边缘
    rig.run(1.0, loud=True, busy=True)  # 它在忙：不回待机；它自己的声音不算说话
    assert rig.slept == []

    rig.run(1.5)
    assert rig.slept == []  # 忙碌的这 1 秒把计时清了零：要是从上一句话说完算，早就超时了
    rig.run(9.0)
    assert rig.slept == [1]  # 忙完之后静默够 10 秒：回到待机


def test_the_wake_word_while_the_assistant_is_busy_interrupts_it():
    spotter = FakeSpotter(detects_at=[0.5])  # 它说到一半时听出了唤醒词
    segmenter = Segmenter.from_config(VadConfig(), RATE, 512)
    interrupts: list = []
    gate = WakeGate(spotter, segmenter, on_interrupt=lambda: interrupts.append(1))

    now = 0.0
    for _ in range(round(1.0 / BLOCK_SECONDS)):  # 它在忙：说的话都算 busy，但唤醒词照常听
        now += BLOCK_SECONDS
        passed = gate.handle(BLOCK, 0.0, (), now, busy=True)
        assert passed == []

    assert interrupts == [1]  # 打断回调触发了一次
    assert gate.awake is False and not segmenter.in_speech  # 打断不是唤醒：状态不变，由上面决定怎么收场

    # 打断之后回到正常对话：待机唤醒照常工作
    rig = Rig(FakeSpotter(detects_at=[0.5]), awake_seconds=10)
    rig.run(1.0, loud=True)
    assert rig.woken == ["你好小贝"]


# ---- 接进监听循环 ----


class AlwaysLoudVad:
    def probability(self, block) -> float:
        return 0.9

    def reset(self) -> None:
        pass


class FakeSource:
    sample_rate = RATE

    def __init__(self, count: int):
        self.count = count

    def blocks(self):
        for _ in range(self.count):
            yield BLOCK


def test_watch_holds_everything_back_until_woken():
    segmenter = Segmenter.from_config(VadConfig(), RATE, 512)
    spotter = FakeSpotter(detects_at=[1.0])
    woken: list[str] = []
    events: list = []

    watch(FakeSource(150), AlwaysLoudVad(), segmenter, events.append, gate=WakeGate(spotter, segmenter, on_wake=woken.append))

    assert woken == ["你好小贝"]
    assert [type(event) for event in events] == [SpeechEnded]  # 一开始那句"开始"发生在醒之前，没放行；结尾那句放行了


def test_watch_does_not_release_a_half_finished_utterance_in_standby_at_the_end():
    segmenter = Segmenter.from_config(VadConfig(), RATE, 512)
    events: list = []

    watch(FakeSource(150), AlwaysLoudVad(), segmenter, events.append, gate=WakeGate(FakeSpotter(), segmenter))

    assert events == []  # 录音结束时还没叫它：正在说的这半句也不放出来


# ---- 只听唤醒词的监视器 ----


def test_wake_monitor_reports_each_detection_and_a_summary():
    out = io.StringIO()
    monitor = WakeMonitor(FakeSpotter(detects_at=[0.5, 1.5]), out)

    assert monitor.run(FakeSource(100)) == pytest.approx(100 * BLOCK_SECONDS)
    monitor.finish()

    assert out.getvalue() == "    0.51s  唤醒：你好小贝\n    1.50s  唤醒：你好小贝\n—— 共唤醒 2 次 / 监听 3.2 秒 ——\n"


def test_wake_monitor_stops_after_the_requested_seconds():
    out = io.StringIO()
    monitor = WakeMonitor(FakeSpotter(), out)

    monitor.run(FakeSource(100), seconds=1.0)
    monitor.finish(interrupted=True)

    assert out.getvalue() == "—— 共唤醒 0 次 / 监听 1.0 秒 ——\n"


# ---- 检测封装 ----


def test_a_missing_model_says_how_to_get_it(tmp_path):
    with pytest.raises(WakeError, match="uv run va models download kws-zipformer-zh"):
        WakeWord(tmp_path / "kws-zipformer-zh")


def test_a_sound_the_model_does_not_know_is_rejected(tmp_path):
    model_dir = tmp_path / "kws"
    model_dir.mkdir()
    for name in ("encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx", "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx", "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"):
        (model_dir / name).touch()
    (model_dir / "tokens.txt").write_text("n\nǐ\nh\nǎo\n<blk>\n", encoding="utf-8")  # 只认识 nǐ hǎo

    with pytest.raises(WakeError, match="模型不认识的音：x iǎo b èi"):
        WakeWord(model_dir, WakeConfig())


@pytest.fixture(scope="session")
def kws_model_dir(tmp_path_factory) -> Path:
    model_dir = PROJECT_ROOT / "models" / "kws-zipformer-zh"
    if not (model_dir / "tokens.txt").exists():
        pytest.skip("还没下载唤醒词模型：uv run va models download kws-zipformer-zh")
    copy = tmp_path_factory.mktemp("kws") / "kws-zipformer-zh"
    shutil.copytree(model_dir, copy)  # 测试要改写关键词文件，所以在副本上进行
    return copy


@pytest.fixture(scope="session")
def synthesize_wake_clip(tmp_path_factory):
    """synthesize(句子) -> 前后垫了静音的录音：检测要听到唤醒词之后的一点声音才出结果。没有 say（非 macOS）时跳过。"""
    def synthesize(text: str) -> np.ndarray:
        if shutil.which("say") is None:
            pytest.skip("需要 macOS 自带的 say 来合成测试语音")
        path = tmp_path_factory.mktemp("wake") / "say.wav"
        command = ["say", "-v", "Tingting", "-o", str(path), f"--data-format=LEI16@{RATE}", text]
        if subprocess.run(command, capture_output=True).returncode != 0:
            pytest.skip("say 合成失败")
        audio, _ = sf.read(path, dtype="float32")
        loud = np.flatnonzero(np.abs(audio) > 0.02)
        audio = audio[loud[0] : loud[-1] + 1]
        silence_before = np.zeros(int(0.5 * RATE), dtype=np.float32)
        silence_after = np.zeros(int(1.5 * RATE), dtype=np.float32)
        return np.concatenate([silence_before, audio, silence_after])

    return synthesize


def detections(wake: WakeWord, audio: np.ndarray) -> list[str]:
    blocks = audio[: len(audio) // 512 * 512].reshape(-1, 512)
    return [found for block in blocks if (found := wake.feed(block))]


def test_the_real_model_hears_the_wake_word(kws_model_dir, synthesize_wake_clip):
    wake = WakeWord(kws_model_dir, WakeConfig())

    assert (kws_model_dir / "keywords.txt").read_text(encoding="utf-8") == "n ǐ h ǎo x iǎo b èi @你好小贝\n"
    assert detections(wake, synthesize_wake_clip("你好小贝")) == ["你好小贝"]


def test_the_real_model_ignores_ordinary_speech(kws_model_dir, synthesize_wake_clip):
    wake = WakeWord(kws_model_dir, WakeConfig())

    assert detections(wake, synthesize_wake_clip("今天天气怎么样")) == []


def test_the_real_model_accepts_the_keyword_written_as_pinyin(kws_model_dir, synthesize_wake_clip):
    wake = WakeWord(kws_model_dir, WakeConfig(keyword="ni3 hao3 xiao3 bei4"))

    assert (kws_model_dir / "keywords.txt").read_text(encoding="utf-8") == "n ǐ h ǎo x iǎo b èi @ni3hao3xiao3bei4\n"
    assert detections(wake, synthesize_wake_clip("你好小贝")) == ["ni3hao3xiao3bei4"]
