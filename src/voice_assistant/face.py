"""人脸识别：OpenCV YuNet 检测 + SFace 提特征，特征只存本地，不上传。

注册（va face enroll）把每个人的特征存进 var/face/known.json；
vision server 在后台对着摄像头每秒认一次，把"谁在场"写进 var/presence.json；
主进程读它：认出你 → 不用叫唤醒词、主动打一声招呼。
"""

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR_NAME = "face"
DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"
DEFAULT_THRESHOLD = 0.363  # OpenCV 官方推荐的余弦相似度阈值：再高容易认不出自己，再低容易认错人
# 检测前把画面短边缩到这个宽度：1280x720 全尺寸检测慢好几倍，认人不需要高清
DETECT_WIDTH = 320
ENROLL_FRAMES = 12
NO_FACE = -1.0  # 没检测到脸时的相似度（识别分数最低也就是 -1）


class FaceError(RuntimeError):
    """人脸模型没下载、没抓到脸、注册失败。"""


def known_path(var_dir: Path) -> Path:
    return var_dir / "face" / "known.json"


def presence_path(var_dir: Path) -> Path:
    return var_dir / "presence.json"


def write_presence(path: Path, name: str | None, since: float | None) -> None:
    """记录"谁在场"。since 是这个人从什么时候起一直在场。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"name": name, "since": since, "updated": time.time()}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def read_presence(path: Path, stale_seconds: float = 6.0) -> str | None:
    """读"谁在场"；文件太旧（识别那一侧死了）、不存在或坏了都当没人。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if time.time() - data.get("updated", 0) > stale_seconds:
        return None
    return data.get("name") or None


class KnownFaces:
    """已注册的人：名字 → 平均特征。文件坏了或不存在就当没注册过。"""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict[str, list[float]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, list):
            return {}
        return {entry["name"]: entry["embedding"] for entry in data if isinstance(entry, dict) and "name" in entry and "embedding" in entry}

    def save(self, faces: dict[str, list[float]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [{"name": name, "embedding": embedding} for name, embedding in faces.items()]
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class FaceRecognizer:
    def __init__(self, model_dir: Path, threshold: float = DEFAULT_THRESHOLD, var_dir: Path | None = None):
        detector_path = model_dir / DETECTOR_FILE
        recognizer_path = model_dir / RECOGNIZER_FILE
        if not detector_path.exists() or not recognizer_path.exists():
            raise FaceError(f"找不到人脸模型 {model_dir}：先运行 uv run va models download {MODEL_DIR_NAME}")
        self.threshold = threshold
        self._known = KnownFaces(known_path(var_dir)) if var_dir is not None else None
        self._lock = threading.Lock()  # OpenCV 的这两个对象不是线程安全的：后台识别和 take_photo 可能同时用
        self._detector = cv2.FaceDetectorYN.create(str(detector_path), "", (DETECT_WIDTH, DETECT_WIDTH), score_threshold=0.6)
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")

    def detect_largest(self, frame: np.ndarray) -> np.ndarray | None:
        """画面里最大的那张脸的框（原图坐标，x/y/w/h）；没有就 None。"""
        height, width = frame.shape[:2]
        scale = min(1.0, DETECT_WIDTH / min(height, width))
        small = cv2.resize(frame, (round(width * scale), round(height * scale))) if scale < 1 else frame
        with self._lock:
            self._detector.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self._detector.detect(small)
        if faces is None or len(faces) == 0:
            return None
        box = max(faces, key=lambda face: face[2] * face[3])[:4]
        return box / scale

    def embedding(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray:
        """一张脸的特征向量（框用原图坐标）。"""
        with self._lock:
            aligned = self._recognizer.alignCrop(frame, box)
            return self._recognizer.feature(aligned).flatten()

    def identify(self, frame: np.ndarray) -> tuple[str | None, float]:
        """认画面里的人：(名字, 相似度)。没注册人、没看到脸、都不够像，都是 (None, 分数)。"""
        known = self._known.load() if self._known is not None else {}
        box = self.detect_largest(frame)
        if box is None or not known:
            return None, NO_FACE
        feature = self.embedding(frame, box)
        best_name, best_score = None, NO_FACE
        for name, saved in known.items():
            score = float(self._recognizer.match(feature.reshape(1, -1), np.asarray(saved, dtype=np.float32).reshape(1, -1), cv2.FaceRecognizerSF_FR_COSINE))
            if score > best_score:
                best_name, best_score = name, score
        if best_score < self.threshold:
            return None, best_score
        return best_name, best_score

    def enroll(self, name: str, camera, frames: int = ENROLL_FRAMES) -> int:
        """对着摄像头抓若干帧注册一个人（同名的覆盖）；返回实际用掉的帧数。"""
        collected: list[np.ndarray] = []
        attempts = 0
        while len(collected) < frames and attempts < frames * 4:
            attempts += 1
            frame = camera.read()
            box = self.detect_largest(frame)
            if box is None:
                time.sleep(0.15)
                continue
            collected.append(self.embedding(frame, box))
            time.sleep(0.15)
        if len(collected) < 3:
            raise FaceError("没抓到几张脸：靠近一点、正对摄像头，光线太暗也不行")
        if self._known is None:
            raise FaceError("这个识别器没配 var 目录，存不了注册数据")
        faces = self._known.load()
        faces[name] = np.mean(collected, axis=0).tolist()
        self._known.save(faces)
        return len(collected)

    def watch(self, camera, seconds: float | None = None, out=None) -> None:
        """实时识别并显示（va face who）：状态变了打印一行，终端里另有滚动状态。"""
        import sys

        from voice_assistant.vad.monitor import ERASE_LINE

        out = sys.stdout if out is None else out
        live = out.isatty()
        deadline = None if seconds is None else time.monotonic() + seconds
        current: str | None = None
        while deadline is None or time.monotonic() < deadline:
            started = time.monotonic()
            try:
                name, score = self.identify(camera.read())
            except Exception:
                name, score = None, NO_FACE
            state = name if name else ("陌生人" if score > NO_FACE else "没看到脸")
            if state != current:
                current = state
                if live:
                    out.write(ERASE_LINE)
                out.write(f"{time.strftime('%H:%M:%S')}  {'认出：' + name if name else state}\n")
            elif live:
                out.write(ERASE_LINE + f"在看：{state}")
            out.flush()
            rest = 1.0 - (time.monotonic() - started)
            if rest > 0:
                time.sleep(rest)
        if live:
            out.write(ERASE_LINE)
        out.flush()


class PresenceWatcher(threading.Thread):
    """每秒看一眼 presence 文件，把"谁在场"变成三个动作：

    认出 → 告诉唤醒门（这个人不用叫唤醒词）；刚看到 / 会话刚结束且不忙 → 打一声招呼；
    人走了 → 告诉唤醒门回到要唤醒词的状态。
    """

    def __init__(self, path: Path, cooldown_seconds: float = 120.0, stale_seconds: float = 6.0, interval: float = 1.0):
        super().__init__(daemon=True, name="presence")
        self._path = path
        self._cooldown = cooldown_seconds
        self._stale = stale_seconds
        self._interval = interval
        self.gate = None  # voice_assistant.wake.gate.WakeGate，bind() 里接上
        self.monitor = None  # voice_assistant.llm.chat.ChatMonitor
        self.greetings = 0
        self._stop = threading.Event()
        self._name: str | None = None
        self._greeted = False  # 这个人这次在场期间打过招呼了吗
        self._last_greet = 0.0

    def bind(self, gate, monitor) -> None:
        self.gate = gate
        self.monitor = monitor

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                name = read_presence(self._path, stale_seconds=self._stale)
            except (OSError, json.JSONDecodeError):
                name = None  # 没文件、文件坏了：当没人
            if name != self._name:
                self._name = name
                self._greeted = False  # 新的一次"在场"：可以再打招呼了
                if self.gate is not None:
                    self.gate.set_face(name)
            if (
                name is not None
                and self.monitor is not None
                and not self._greeted
                and time.time() - self._last_greet >= self._cooldown
                and not self.monitor.speaking  # 它在忙就不打招呼：会话结束后下一秒轮询自然补上
            ):
                self._greeted = True
                self._last_greet = time.time()
                self.greetings += 1
                self.monitor.greet(name)
