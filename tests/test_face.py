"""人脸识别的测试：注册数据的存取、presence 文件、在场的三个动作（免唤醒/打招呼/恢复）。

识别和注册本身要真人和摄像头，是使用者验收的部分；这里测能自动验证的逻辑。
"""

import time
from pathlib import Path

import numpy as np
import pytest

from conftest import PROJECT_ROOT, FakeSpotter, wait_until
from voice_assistant.face import (
    NO_FACE,
    FaceError,
    FaceRecognizer,
    KnownFaces,
    PresenceWatcher,
    read_presence,
    write_presence,
)
from voice_assistant.vad.segmenter import SpeechEnded, SpeechStarted

# ---- 注册数据 ----


def test_known_faces_round_trip(tmp_path):
    faces = KnownFaces(tmp_path / "face" / "known.json")

    assert faces.load() == {}  # 没注册过
    faces.save({"小江": [0.1, 0.2], "小王": [0.3, 0.4]})
    assert faces.load() == {"小江": [0.1, 0.2], "小王": [0.3, 0.4]}

    (tmp_path / "face" / "known.json").write_text("{坏了", encoding="utf-8")
    assert faces.load() == {}  # 文件坏了当没注册过


def test_presence_file_read_and_staleness(tmp_path):
    path = tmp_path / "presence.json"
    write_presence(path, "小江", 1000.0)
    assert read_presence(path, stale_seconds=60) == "小江"

    write_presence(path, None, 1000.0)
    assert read_presence(path, stale_seconds=60) is None

    assert read_presence(path, stale_seconds=0.1) is None  # 一更新就过期：识别那一侧死了当没人
    assert read_presence(tmp_path / "nope.json") is None  # 没文件也当没人
# ---- 在场的三个动作 ----


class FakeGate:
    def __init__(self):
        self.names = []

    def set_face(self, name):
        self.names.append(name)


class FakeMonitor:
    def __init__(self):
        self.speaking = False
        self.greeted = []

    def greet(self, name):
        self.greeted.append(name)


def make_watcher(tmp_path, **options):
    path = tmp_path / "presence.json"
    gate, monitor = FakeGate(), FakeMonitor()
    watcher = PresenceWatcher(path, interval=0.05, **options)
    watcher.bind(gate, monitor)
    return path, gate, monitor, watcher


def test_the_watcher_greets_once_and_keeps_the_gate_awake(tmp_path):
    path, gate, monitor, watcher = make_watcher(tmp_path, cooldown_seconds=0)
    write_presence(path, "小江", time.time())
    watcher.start()
    try:
        wait_until(lambda: monitor.greeted == ["小江"])
        assert gate.names == ["小江"]  # 免唤醒

        time.sleep(0.2)
        assert len(monitor.greeted) == 1  # 还在场：不打第二声

        write_presence(path, None, time.time())
        wait_until(lambda: gate.names == ["小江", None])  # 人走了：恢复要唤醒词

        write_presence(path, "小江", time.time())
        wait_until(lambda: len(monitor.greeted) == 2)  # 又出现了：再打一声
    finally:
        watcher.stop()


def test_the_greeting_waits_for_the_session_to_end(tmp_path):
    path, gate, monitor, watcher = make_watcher(tmp_path, cooldown_seconds=0)
    monitor.speaking = True  # 它正在回答
    write_presence(path, "小江", time.time())
    watcher.start()
    try:
        wait_until(lambda: gate.names == ["小江"])  # 免唤醒不受忙碌影响

        time.sleep(0.2)
        assert monitor.greeted == []  # 忙着呢：不打招呼

        monitor.speaking = False  # 会话结束
        wait_until(lambda: monitor.greeted == ["小江"])
    finally:
        watcher.stop()


def test_a_stale_presence_file_counts_as_nobody(tmp_path):
    path, gate, monitor, watcher = make_watcher(tmp_path)
    write_presence(path, "小江", time.time())
    path.write_text('{"name": "小江", "updated": 0}', encoding="utf-8")  # 再也没更新的旧文件
    watcher.start()
    try:
        time.sleep(0.2)
        assert gate.names == [] and monitor.greeted == []  # 识别那一侧死了：当没人
    finally:
        watcher.stop()


# ---- 免唤醒接进唤醒门 ----


def test_a_recognized_face_wakes_without_the_keyword():
    from test_wake import Rig

    rig = Rig(FakeSpotter())
    rig.gate.set_face("小江")

    rig.run(1.0, loud=True)
    rig.run(0.6)

    assert rig.woken == ["看到 小江"] and rig.gate.awake  # 没说唤醒词也醒了
    assert [type(event) for event in rig.passed] == [SpeechStarted, SpeechEnded]  # 一开始就醒着：事件照常放行


def test_while_the_face_is_present_it_does_not_go_back_to_standby():
    from test_wake import Rig

    rig = Rig(FakeSpotter(), awake_seconds=10)
    rig.gate.set_face("小江")

    rig.run(1.0, loud=True)
    rig.run(12.0)
    assert rig.slept == [] and rig.gate.awake  # 人在场：静默再久也不回待机

    rig.gate.set_face(None)
    rig.run(11.0)
    assert rig.slept == [1]  # 人走了：静默够久就回待机


def test_face_models_missing_says_how_to_get_them(tmp_path):
    with pytest.raises(FaceError, match="uv run va models download face"):
        FaceRecognizer(tmp_path / "face")


def test_identify_without_known_faces_or_without_a_face_finds_nobody():
    try:
        recognizer = FaceRecognizer(PROJECT_ROOT / "models" / "face", var_dir=Path("/nonexistent"))
    except Exception:
        pytest.skip("人脸模型还没下载：uv run va models download face")
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert recognizer.detect_largest(blank) is None
    assert recognizer.identify(blank) == (None, NO_FACE)  # 空白画面：没脸
