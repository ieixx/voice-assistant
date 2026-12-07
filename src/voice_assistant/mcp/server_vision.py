"""拍照工具的 MCP server：摄像头保持开着，随时拍当前画面，同时存一份到 var/capture-latest.jpg。

注册了人脸（var/face/known.json 存在）时，后台每秒认一次画面里的人，
把"谁在场"写进 var/presence.json，主进程据此免唤醒、主动打招呼。
只走 stdio：stdout 是 MCP 协议专用，日志和报错都往 stderr 写。
"""

import base64
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent

from voice_assistant.face import MODEL_DIR_NAME, NO_FACE, FaceRecognizer, write_presence
from voice_assistant.vision.camera import CameraError, OpenCVCamera

_VAR_DIR = Path(os.environ.get("VA_VAR_DIR", "var"))
_MODELS_DIR = Path(os.environ.get("VA_MODELS_DIR", "models"))
_INDEX = int(os.environ.get("VA_CAMERA_INDEX", "0"))
_WIDTH = int(os.environ.get("VA_CAMERA_WIDTH", "1280"))
_HEIGHT = int(os.environ.get("VA_CAMERA_HEIGHT", "720"))
_THRESHOLD = float(os.environ.get("VA_FACE_THRESHOLD", "0.363"))
_JPEG_QUALITY = 85

mcp = MCPServer("vision")


class Camera:
    """保持打开的摄像头；读失败了就关掉，下次调用重新开（授权弹窗点了允许之后就通了）。

    后台识别和 take_photo 可能同时要读：加锁排队。
    """

    def __init__(self):
        self._camera: OpenCVCamera | None = None
        self._lock = threading.Lock()

    def read(self):
        with self._lock:
            if self._camera is None:
                self._camera = OpenCVCamera(_INDEX, _WIDTH, _HEIGHT).__enter__()
            try:
                return self._camera.read()
            except CameraError:
                self._close_locked()  # 注意：read 自己拿着锁，close() 不能再进来拿同一把（不可重入，会死锁）
                raise

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._camera is not None:
            self._camera.__exit__(None, None, None)
            self._camera = None


camera = Camera()


class PresenceState:
    """后台人脸识别的最新结果（谁在场、从什么时候起），take_photo 顺手带给模型。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._name: str | None = None
        self._since: float | None = None

    def update(self, name: str | None, since: float | None) -> None:
        with self._lock:
            self._name, self._since = name, since

    def text(self) -> str:
        with self._lock:
            name, since = self._name, self._since
        if name is None:
            return "当前镜头前没有识别到已注册的人。"
        there = f"，在场约 {round(time.time() - since)} 秒" if since is not None else ""
        return f"当前镜头前识别到的人：{name}{there}。"


presence = PresenceState()
_face_loop = False  # 注册过人脸、后台识别在跑时为 True：take_photo 的结果才带身份


class EngineWatch:
    """OpenCV 5.1 的新 DNN 引擎偶发坏掉：特征变成恒定的垃圾值，识别分数恒定且过低，进程里再也不恢复。

    对策：连续几秒"检测到脸但分数一模一样"就判定坏了，重建识别器（重新加载模型约半秒，循环里无感）。
    健康状态里真人的分数每帧都随噪声变化，不可能连续几次分毫不差。
    """

    def __init__(self, ticks: int = 6, min_interval: float = 30.0):
        self._ticks = ticks
        self._min_interval = min_interval
        self._scores: list[float] = []
        self._last_rebuild = 0.0

    def note(self, score: float, recognized: bool) -> bool:
        """每秒记一次；返回 True 表示该重建识别器了。"""
        if recognized or score == NO_FACE:  # 认出来了 / 没看到脸：都是健康路径，重新计数
            self._scores.clear()
            return False
        self._scores.append(score)
        if len(self._scores) > self._ticks:
            self._scores.pop(0)
        if len(self._scores) == self._ticks and len(set(self._scores)) == 1 and time.time() - self._last_rebuild >= self._min_interval:
            self._scores.clear()
            self._last_rebuild = time.time()
            return True
        return False


@mcp.tool()
def take_photo() -> list:
    """拍一张摄像头看到的当前画面。用户想让你“看”“看看”“认一下”眼前的东西时调用。"""
    try:
        frame = camera.read()
    except CameraError as e:
        return [TextContent(type="text", text=f"拍不了照片：{e}")]
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    if not ok:
        return [TextContent(type="text", text="拍到了，但存不成图片。")]
    latest = _VAR_DIR / "capture-latest.jpg"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_bytes(buffer.tobytes())
    height, width = frame.shape[:2]
    text = f"拍摄成功：{width}x{height}，{time.strftime('%H:%M:%S')}。已存到 {latest}。"
    if _face_loop:
        text += presence.text()
    return [
        TextContent(type="text", text=text),
        ImageContent(type="image", data=base64.b64encode(buffer.tobytes()).decode(), mimeType="image/jpeg"),
    ]


def _warm_up() -> None:
    """启动时就开摄像头：授权提示早点弹出来，拍的时候不用等它曝光稳定。"""
    try:
        camera.read()
        print(f"摄像头 #{_INDEX} 已就绪", file=sys.stderr, flush=True)
    except CameraError as e:
        print(f"摄像头现在还打不开（{e}），拍照时会再试", file=sys.stderr, flush=True)


def _presence_loop() -> None:
    """每秒认一次画面里的人，把"谁在场"写进 presence 文件；没注册过人脸就不跑。"""
    global _face_loop
    if not (_VAR_DIR / "face" / "known.json").exists():
        print("没注册过人脸（var/face/known.json 不存在），不启用在场检测", file=sys.stderr, flush=True)
        return
    try:
        recognizer = FaceRecognizer(_MODELS_DIR / MODEL_DIR_NAME, threshold=_THRESHOLD, var_dir=_VAR_DIR)
    except Exception as e:
        print(f"人脸识别启动不了：{e}", file=sys.stderr, flush=True)
        return
    _face_loop = True
    print("人脸识别已启动：每秒认一次，谁在场写到 var/presence.json", file=sys.stderr, flush=True)
    engine_watch = EngineWatch()
    last_frame: np.ndarray | None = None  # 上一帧：分数恒定时用来分辨"画面冻结"还是"引擎坏了"
    since = None
    while True:
        name = None
        score = NO_FACE
        frame: np.ndarray | None = None
        try:
            frame = camera.read()
            name, score = recognizer.identify(frame)
        except Exception as e:
            print(f"识别这一帧失败了：{e}", file=sys.stderr, flush=True)
        if name and since is None:
            since = time.time()
        if not name:
            since = None
        if engine_watch.note(score, recognized=bool(name)) and frame is not None:
            frozen = last_frame is not None and np.array_equal(last_frame, frame)
            cv2.imwrite(str(_VAR_DIR / "face-suspect.jpg"), frame)  # 留一帧现场，出问题时能回看拍到的是什么
            if frozen:
                print("画面冻结了（连续相同的帧）：重开摄像头。多半是另一个程序占着摄像头，或者取流卡住了", file=sys.stderr, flush=True)
                camera.close()
            else:
                print("识别分数恒定不变、画面在变，像是引擎坏了：重建识别器", file=sys.stderr, flush=True)
                recognizer = FaceRecognizer(_MODELS_DIR / MODEL_DIR_NAME, threshold=_THRESHOLD, var_dir=_VAR_DIR)
        if frame is not None:
            last_frame = frame
        try:
            write_presence(_VAR_DIR / "presence.json", name, since)
        except OSError as e:
            print(f"presence 文件写不了：{e}", file=sys.stderr, flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    _warm_up()
    threading.Thread(target=_presence_loop, name="face", daemon=True).start()
    mcp.run("stdio")
