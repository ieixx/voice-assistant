from pathlib import Path
import signal
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from conftest import FakeChatModel, FakeRecognizer, FakeSpotter, wait_until
from voice_assistant import cli
from voice_assistant.selfcheck import CheckResult
from voice_assistant.tts import speaker as speaker_module


def chat_config(tmp_path) -> Path:
    """独立配置：不读项目里真实的 config.yaml 和 var（那里的状态会变，比如注册过人脸）。"""
    config = tmp_path / "config.yaml"
    config.write_text(
        f"audio:\n  sample_rate: 16000\n  block_size: 512\nvar_dir: {tmp_path / 'var'}\n", encoding="utf-8"
    )
    return config


def letters(text: str) -> str:
    return "".join(char.lower() for char in text if char.isalnum())


def test_help_works(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    assert "selfcheck" in capsys.readouterr().out


def test_missing_config_file_is_an_error_not_a_crash(capsys):
    assert cli.main(["--config", "/nonexistent/config.yaml", "devices"]) == 2
    assert "读不了配置文件" in capsys.readouterr().err


def test_devices_marks_configured_and_virtual(tmp_path, capsys, monkeypatch, fake_devices):
    config = tmp_path / "config.yaml"
    config.write_text("audio:\n  input_device: USB\n", encoding="utf-8")
    monkeypatch.setattr(cli, "list_devices", lambda: fake_devices)

    assert cli.main(["--config", str(config), "devices"]) == 0

    out = capsys.readouterr().out
    assert "USB Audio Device  →" in out
    assert "OrayVirtualAudioDevice  * ⚠" in out


def test_selfcheck_exit_code_reflects_failures(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("", encoding="utf-8")
    monkeypatch.setattr(cli, "run_selfcheck", lambda cfg: [CheckResult("麦克风", True, "ok")])

    assert cli.main(["--config", str(config), "selfcheck"]) == 0

    monkeypatch.setattr(cli, "run_selfcheck", lambda cfg: [CheckResult("麦克风", True, "ok"), CheckResult("摄像头", False, "nope")])
    assert cli.main(["--config", str(config), "selfcheck"]) == 1


def test_vad_command_without_recognition_on_a_wav_file(tmp_path, capsys, speech):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)

    assert cli.main(["vad", "--wav", str(path), "--no-asr", "--no-save"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("VAD：")
    assert "开始" in out
    assert "结束" in out
    assert "共 1 段" in out


def test_vad_command_prints_recognized_text_by_default(tmp_path, capsys, speech, sense_voice):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)

    assert cli.main(["vad", "--wav", str(path), "--no-save"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("VAD + 识别：")
    assert letters(speech.text) in letters(out)


def test_asr_command_transcribes_a_wav_file(tmp_path, capsys, speech, sense_voice):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)

    assert cli.main(["asr", "--wav", str(path), "--no-save"]) == 0

    out = capsys.readouterr().out
    assert "共 1 段" in out
    assert letters(speech.text) in letters(out)


def test_chat_command_streams_a_reply_for_each_utterance(tmp_path, capsys, monkeypatch, speech, sense_voice):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)

    assert cli.main(["--config", str(chat_config(tmp_path)), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0

    out = capsys.readouterr().out
    assert letters(speech.text) in letters(out)
    assert "助手：好的。\n" in out


def fake_wake(monkeypatch, detects_at: list[float]) -> list:
    """把唤醒词检测换成假的：交进来的音频到了 detects_at 里的秒数就"听出"一次。返回建出来的假检测器。"""
    made = []

    class FakeWakeWord:
        def __init__(self, model_dir, config):
            self.keyword = config.keyword
            self.config = config
            self.spotter = FakeSpotter(config.keyword, detects_at)
            made.append(self)

        def feed(self, block):
            return self.spotter.feed(block)

        def reset(self):
            self.spotter.reset()

    monkeypatch.setattr(cli, "WakeWord", FakeWakeWord)
    return made


def test_chat_ignores_speech_until_the_wake_word_is_heard(tmp_path, capsys, monkeypatch, speech, sense_voice):
    gap = np.zeros(int(0.8 * 16000), dtype=np.float32)
    path = tmp_path / "twice.wav"
    sf.write(path, np.concatenate([speech.audio, gap, speech.audio, gap]), 16000)  # 同一句话说了两遍
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)
    second_starts_at = len(speech.audio) / 16000 + 0.8
    made = fake_wake(monkeypatch, [second_starts_at + 1.0])  # 第二句说到一半时听出了唤醒词

    assert cli.main(["--config", str(chat_config(tmp_path)), "chat", "--wav", str(path), "--no-save", "--no-tts"]) == 0

    out = capsys.readouterr().out
    assert len(model.requests) == 1 and out.count("你：") == 1  # 第一句是待机时说的：没理
    assert "唤醒词 你好小贝" in out and "唤醒后 10 秒没说话就回到待机" in out
    assert "唤醒（你好小贝）" in out and "助手：好的。\n" in out
    assert made[0].keyword == "你好小贝"


def test_chat_can_run_without_a_wake_word(tmp_path, capsys, monkeypatch, speech, sense_voice):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)

    def unexpected(*args, **kwargs):
        raise AssertionError("--no-wake 时不该加载唤醒词模型")

    monkeypatch.setattr(cli, "WakeWord", unexpected)

    assert cli.main(["--config", str(chat_config(tmp_path)), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0

    out = capsys.readouterr().out
    assert "唤醒" not in out and "助手：好的。\n" in out


def test_a_missing_wake_model_says_how_to_get_it(tmp_path, capsys, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(f'models_dir: {tmp_path / "models"}\n', encoding="utf-8")
    monkeypatch.setattr(cli, "ChatModel", lambda config: None)
    monkeypatch.setattr(cli, "SenseVoice", lambda *args: FakeRecognizer())

    assert cli.main(["--config", str(config), "wake"]) == 2
    assert "va models download kws-zipformer-zh" in capsys.readouterr().err

    assert cli.main(["--config", str(config), "chat", "--wav", "x.wav", "--no-tts"]) == 2  # 对话默认也要唤醒词
    assert "va models download kws-zipformer-zh" in capsys.readouterr().err


def test_the_wake_word_interrupts_the_assistant_mid_answer(tmp_path, capsys, monkeypatch, speech, sense_voice):
    gap = np.zeros(int(3.0 * 16000), dtype=np.float32)
    path = tmp_path / "twice.wav"
    sf.write(path, np.concatenate([speech.audio, gap, speech.audio, gap]), 16000)  # 第一句 → 长静音 → 第二句
    model = FakeChatModel([("answer", "好的。"), ("answer", "。")])  # 第一条回复打出第一个字后停住
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)
    fake_wake(monkeypatch, [4.0, 5.5])  # 第一次判定放行第一句；第二次落在它回答期间：打断
    seen = threading.Event()
    original = cli.ChatMonitor.interrupt

    def traced(self):
        seen.set()
        original(self)

    monkeypatch.setattr(cli.ChatMonitor, "interrupt", traced)

    def release_the_model():
        wait_until(seen.is_set())  # 打断发生了
        model.let_replies_finish()  # 被丢弃的请求自己跑完

    threading.Thread(target=release_the_model, daemon=True).start()

    assert cli.main(["--config", str(chat_config(tmp_path)), "chat", "--wav", str(path), "--no-save", "--no-tts"]) == 0

    out = capsys.readouterr().out
    assert seen.is_set() and "（唤醒打断）" in out
    assert len(model.requests) == 2  # 打断后第二句照常回答
    assert out.count("你：") == 2


def test_wake_command_reports_what_it_hears(tmp_path, capsys, monkeypatch, speech):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    fake_wake(monkeypatch, [0.5])

    assert cli.main(["wake", "--wav", str(path)]) == 0

    out = capsys.readouterr().out
    assert out.startswith("唤醒词「你好小贝」：")
    assert "唤醒：你好小贝" in out and "共唤醒 1 次" in out


def test_wake_command_takes_the_keyword_and_threshold_from_the_command_line(tmp_path, capsys, monkeypatch, speech):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    made = fake_wake(monkeypatch, [0.5])

    assert cli.main(["wake", "--wav", str(path), "--keyword", "ni3 hao3 xiao3 bei4", "--threshold", "0.4"]) == 0

    assert made[0].keyword == "ni3 hao3 xiao3 bei4" and made[0].config.threshold == 0.4
    assert "唤醒词「ni3 hao3 xiao3 bei4」" in capsys.readouterr().out


def test_ctrl_c_during_the_wake_command_exits_cleanly(tmp_path, capsys, monkeypatch, speech):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    fake_wake(monkeypatch, [])

    def interrupted(self, source, seconds=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.WakeMonitor, "run", interrupted)

    assert cli.main(["wake", "--wav", str(path)]) == 130

    assert "—— 共唤醒 0 次" in capsys.readouterr().out


def fake_tools(monkeypatch, tools=None, errors=None):
    """把 MCP 工具箱换成假的：tools 给模型的工具清单，errors 记连不上的 server。返回建出来的实例。"""
    made = []

    class StubToolbox:
        def __init__(self, config, env=None):
            self.tools = tools if tools is not None else []
            self.errors = errors or {}
            self.env = env
            self.closed = False
            made.append(self)

        def start(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(cli, "Toolbox", StubToolbox)
    return made


def test_chat_connects_the_tools_and_tells_the_user(tmp_path, capsys, monkeypatch, speech, sense_voice):
    config = tmp_path / "config.yaml"
    config.write_text("audio:\n  sample_rate: 16000\n  block_size: 512\nmcp:\n  servers:\n    vision: {}\n", encoding="utf-8")
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)
    made = fake_tools(monkeypatch, tools=[{"type": "function", "function": {"name": "vision_take_photo", "description": ""}}])

    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0

    out = capsys.readouterr().out
    assert "已连接工具：take_photo。" in out and "助手：好的。\n" in out
    assert made[0].closed  # 结束时把 server 关掉
    assert made[0].env["VA_CAMERA_INDEX"] == "0"


def test_chat_continues_without_tools_when_they_cannot_connect(tmp_path, capsys, monkeypatch, speech, sense_voice):
    config = tmp_path / "config.yaml"
    config.write_text("audio:\n  sample_rate: 16000\n  block_size: 512\nmcp:\n  servers:\n    vision: {}\n", encoding="utf-8")
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)
    fake_tools(monkeypatch, errors={"vision": "连不上"})

    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0

    out = capsys.readouterr().out
    assert "工具不可用：vision：连不上" in out and "助手：好的。\n" in out


def test_chat_without_an_mcp_section_never_connects_tools(tmp_path, capsys, monkeypatch, speech, sense_voice):
    config = tmp_path / "config.yaml"
    config.write_text("audio:\n  sample_rate: 16000\n  block_size: 512\n", encoding="utf-8")
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)

    def unexpected(*args, **kwargs):
        raise AssertionError("没配工具就不该连")

    monkeypatch.setattr(cli, "Toolbox", unexpected)

    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0
    assert "MCP" not in capsys.readouterr().out


def test_chat_wires_the_memory_view_according_to_the_config(tmp_path, capsys, monkeypatch, speech, sense_voice):
    config = chat_config(tmp_path)
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)
    made = []

    class StubMemoryView:
        def __init__(self, root, presence_path):
            self.root = root
            made.append(self)

        def current_person(self):
            return "李威"

        def context_text(self):
            return "[长期记忆]\n对话对象：李威"

    monkeypatch.setattr(cli, "MemoryView", StubMemoryView)

    # 默认开启：视图被装配并传给对话监视器
    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0
    assert len(made) == 1

    # 关掉：不再装配
    config.write_text(
        f"audio:\n  sample_rate: 16000\n  block_size: 512\nvar_dir: {tmp_path / 'var'}\nmemory:\n  enabled: false\n",
        encoding="utf-8",
    )
    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0
    assert len(made) == 1  # 还是只有最开始那一个


def test_chat_without_an_enrolled_face_keeps_ordinary_behavior(tmp_path, capsys, monkeypatch, speech, sense_voice):
    config = chat_config(tmp_path)
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)

    def unexpected(*args, **kwargs):
        raise AssertionError("没注册人脸就不该启动在场监视")

    monkeypatch.setattr(cli, "PresenceWatcher", unexpected)

    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0
    assert "主动打招呼" not in capsys.readouterr().out


def test_chat_with_an_enrolled_face_starts_the_presence_watcher(tmp_path, capsys, monkeypatch, speech, sense_voice):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"audio:\n  sample_rate: 16000\n  block_size: 512\nvar_dir: {tmp_path / 'var'}\nface:\n  name: 小江\n",
        encoding="utf-8",
    )
    (tmp_path / "var" / "face").mkdir(parents=True)
    (tmp_path / "var" / "face" / "known.json").write_text('[]', encoding="utf-8")  # 注册过（内容是假的，watcher 只看文件在不在）
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)
    made = []

    class StubWatcher:
        def __init__(self, presence, cooldown_seconds=120):
            self.presence = presence
            self.bound = None
            self.started = False
            made.append(self)

        def bind(self, gate, monitor):
            self.bound = (gate, monitor)

        def start(self):
            self.started = True

        def stop(self):
            pass

    monkeypatch.setattr(cli, "PresenceWatcher", StubWatcher)

    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0

    out = capsys.readouterr().out
    assert "主动打招呼" in out and "助手：好的。\n" in out
    (watcher,) = made
    assert watcher.started and watcher.presence == tmp_path / "var" / "presence.json"
    gate, monitor = watcher.bound
    assert gate is None and monitor is not None  # --no-wake 时没有唤醒门，但打招呼照常接上


def test_chat_command_without_an_api_key_says_where_to_put_it(tmp_path, capsys, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text('llm:\n  api_key: ""\n', encoding="utf-8")
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)

    assert cli.main(["--config", str(config), "chat", "--wav", "x.wav"]) == 2

    assert "ZHIPU_API_KEY" in capsys.readouterr().err


def test_speech_heard_while_the_assistant_is_answering_is_discarded(tmp_path, capsys, monkeypatch, synthesize_speech, sense_voice):
    clip = synthesize_speech("今天天气怎么样", "What is the weather like today")
    gap = np.zeros(int(0.6 * 16000), dtype=np.float32)
    path = tmp_path / "two.wav"
    sf.write(path, np.concatenate([clip.audio, gap, clip.audio, gap]), 16000)  # 同一句话说了两遍
    model = FakeChatModel([("answer", "好的。"), ("answer", "。")])  # 回复打出第一个字之后停住：模型"还在回答"

    def let_the_model_finish():
        wait_until(lambda: len(model.requests) == 1)
        time.sleep(0.3)  # 这期间录音里的第二句话到了，但助手还在回答：丢掉
        model.let_replies_finish()

    threading.Thread(target=let_the_model_finish, daemon=True).start()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)

    assert cli.main(["--config", str(chat_config(tmp_path)), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0

    out = capsys.readouterr().out
    assert len(model.requests) == 1 and out.count("你：") == 1  # 第二句没有发给模型
    assert "助手：好的。。\n" in out
    assert "它回答完之前说的话不作数" in out  # 启动时就把这个规则告诉用户


class FakeTts:
    """假的语音合成：不加载模型，每句出 0.1 秒的信号。"""

    sample_rate = 24000
    voices = ["serena", "ryan"]
    created: list["FakeTts"] = []

    def __init__(self, model_dir, config=None):
        self.voice = config.voice
        self.calls: list[tuple[str, str | None]] = []
        FakeTts.created.append(self)

    def chunks(self, text: str, voice: str | None = None):
        self.calls.append((text, voice))
        yield np.full(2400, 0.3, dtype=np.float32)

    def synthesize(self, text: str, voice: str | None = None) -> np.ndarray:
        return np.concatenate(list(self.chunks(text, voice)))


@pytest.fixture
def fake_tts(monkeypatch) -> list[FakeTts]:
    monkeypatch.setattr(cli.qwen3, "QwenTts", FakeTts)
    FakeTts.created = []
    return FakeTts.created


def test_chat_command_speaks_the_reply_by_default(tmp_path, capsys, monkeypatch, speech, sense_voice, fake_tts, realtime_sounddevice, fake_devices):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    # 真的播放器和合成流水线，只把声卡换成假的：设备用 48kHz 的立体声扬声器
    config = tmp_path / "config.yaml"
    config.write_text(
        f'audio:\n  output_device: "Mac mini"\nmodels_dir: {Path(__file__).resolve().parents[1] / "models"}\n', encoding="utf-8"
    )
    model = FakeChatModel([("answer", "好的，我记住了。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)
    monkeypatch.setattr(cli, "list_devices", lambda: fake_devices)

    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--voice", "ryan", "--no-wake"]) == 0

    (stream,) = realtime_sounddevice.streams
    assert stream.started and stream.closed and not stream.aborted  # 说了，说完把扬声器让出来
    assert (stream.samplerate, stream.channels) == (24000, 2)
    assert np.count_nonzero(stream.data[:, 0]) == 2400  # 合成出来的那一块声音完整地放了出来
    assert fake_tts[0].voice == "ryan" and fake_tts[0].calls == [("好的，我记住了。", None)]
    out = capsys.readouterr().out
    assert "音色 ryan" in out and "助手：好的，我记住了。\n" in out


def test_ctrl_c_while_the_last_reply_is_being_spoken_exits_cleanly(tmp_path, capsys, monkeypatch, speech, sense_voice, fake_tts, realtime_sounddevice, fake_devices):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    config = tmp_path / "config.yaml"
    config.write_text(
        f'audio:\n  output_device: "Mac mini"\nmodels_dir: {Path(__file__).resolve().parents[1] / "models"}\n', encoding="utf-8"
    )
    model = FakeChatModel([("answer", "好的，我记住了。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)
    monkeypatch.setattr(cli, "list_devices", lambda: fake_devices)

    def press_ctrl_c(self, timeout=None):
        wait_until(lambda: realtime_sounddevice.streams and realtime_sounddevice.streams[0].frames > 0)  # 等它开口
        raise KeyboardInterrupt

    monkeypatch.setattr(speaker_module.Speaker, "wait", press_ctrl_c)  # 等最后一条回复说完的时候按了 Ctrl+C

    assert cli.main(["--config", str(config), "chat", "--wav", str(path), "--no-save", "--no-wake"]) == 130

    out = capsys.readouterr().out
    assert "助手：好的，我记住了。\n" in out and "—— 共 1 段" in out
    (stream,) = realtime_sounddevice.streams
    assert stream.aborted and stream.closed  # 声音停了，扬声器关了
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN  # 收尾期间再按 Ctrl+C 也不会打断退出


def test_ctrl_c_is_ignored_only_while_wrapping_up(tmp_path, capsys, monkeypatch, speech, sense_voice):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)

    assert cli.main(["--config", str(chat_config(tmp_path)), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0

    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # 正常结束时恢复原样


def test_chat_command_can_stay_text_only(tmp_path, monkeypatch, speech, sense_voice):
    path = tmp_path / "clip.wav"
    sf.write(path, speech.audio, 16000)
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monkeypatch.setattr(cli, "ChatModel", lambda config: model)

    def no_tts(*args, **kwargs):
        raise AssertionError("--no-tts 时不该加载语音合成")

    monkeypatch.setattr(cli.qwen3, "QwenTts", no_tts)

    assert cli.main(["--config", str(chat_config(tmp_path)), "chat", "--wav", str(path), "--no-save", "--no-tts", "--no-wake"]) == 0


def test_tts_command_writes_a_wav(tmp_path, capsys, fake_tts):
    out = tmp_path / "hello.wav"

    assert cli.main(["tts", "你好", "--voice", "ryan", "--out", str(out)]) == 0

    audio, rate = sf.read(out, dtype="float32")
    assert rate == 24000 and np.allclose(audio, 0.3, atol=1e-3)  # 存成 16 位，有一点量化误差
    assert fake_tts[0].calls == [("你好", None)]
    assert "已存到" in capsys.readouterr().out


def test_tts_command_writes_a_sample_for_every_voice(tmp_path, capsys, fake_tts):
    config = tmp_path / "config.yaml"
    config.write_text(f"var_dir: {tmp_path / 'var'}\nmodels_dir: {tmp_path / 'models'}\n", encoding="utf-8")

    assert cli.main(["--config", str(config), "tts", "--voices"]) == 0

    for voice in ("serena", "ryan"):
        assert (tmp_path / "var" / "voices" / f"{voice}.wav").exists()
    (tts,) = fake_tts
    assert [voice for _, voice in tts.calls] == ["serena", "ryan"] and len({text for text, _ in tts.calls}) == 1
    assert "serena" in capsys.readouterr().out


def test_tts_command_needs_text_or_the_voices_flag(capsys, fake_tts):
    assert cli.main(["tts"]) == 2

    assert "没说要念什么" in capsys.readouterr().err


def test_a_missing_tts_model_says_how_to_get_it(tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text(f"models_dir: {tmp_path / 'models'}\n", encoding="utf-8")

    assert cli.main(["--config", str(config), "tts", "你好"]) == 2

    assert "va models download qwen3-tts-0.6b" in capsys.readouterr().err
