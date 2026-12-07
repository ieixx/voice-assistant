"""视觉相关的 MCP server：拍照、回看最近 30 秒的画面，摄像头保持开着。

注册了人脸（var/face/known.json 存在）时，后台每秒还会认一次画面里的人，
把"谁在场"写进 var/presence.json，主进程据此免唤醒、主动打招呼；
每秒取到的帧同时进画面缓存（var/frames/，磁盘，窗口外自动清理），供回看。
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


class FrameCache:
    """最近画面的磁盘缓存：每秒一帧 JPEG（缩小到指定宽度），窗口外的自动清理。

    落盘在 var/frames/（文件名带毫秒时间戳），测试和回看都方便；后续改成纯内存态，
    只需要把 add/sample 的落盘换掉，接口不变。
    """

    def __init__(self, root: Path, window_seconds: float = 30.0, keep_seconds: float = 70.0,
                 sample_count: int = 6, width: int = 640, quality: int = 80):
        self.root = Path(root)
        self.window_seconds = window_seconds
        self._keep_seconds = keep_seconds
        self._sample_count = sample_count
        self._width = width
        self._quality = quality

    def add(self, frame: np.ndarray, ts: float | None = None) -> Path:
        """存一帧（自动缩小），返回落盘路径；顺手清理窗口外的旧帧。"""
        ts = time.time() if ts is None else ts
        height, width = frame.shape[:2]
        scale = min(1.0, self._width / width)
        if scale < 1:
            frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if not ok:
            raise ValueError("帧存不成 JPEG")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"frame-{int(ts * 1000):013d}.jpg"
        path.write_bytes(buffer.tobytes())
        self._prune(ts)
        return path

    def sample(self, now: float | None = None) -> list[tuple[float, bytes]]:
        """按时间均匀取窗口内的几帧（JPEG 字节，从旧到新）。缓存空了返回空列表。"""
        now = time.time() if now is None else now
        items = self._frames(now)
        if len(items) <= self._sample_count:
            chosen = items
        else:
            positions = [round(i * (len(items) - 1) / (self._sample_count - 1)) for i in range(self._sample_count)]
            chosen = [items[i] for i in positions]
        return [(ts, path.read_bytes()) for ts, path in chosen]

    def _frames(self, now: float) -> list[tuple[float, Path]]:
        cutoff = now - self.window_seconds - 5  # 稍微放宽边界，采样后天然落在窗口里
        items = []
        for path in self.root.glob("frame-*.jpg"):
            ts = int(path.stem.split("-")[1]) / 1000
            if ts < cutoff or ts > now + 1:
                continue
            items.append((ts, path))
        items.sort()
        return items

    def _prune(self, now: float) -> None:
        cutoff_ms = int((now - self._keep_seconds) * 1000)
        for path in self.root.glob("frame-*.jpg"):
            if int(path.stem.split("-")[1]) < cutoff_ms:
                path.unlink(missing_ok=True)


frame_cache = FrameCache(_VAR_DIR / "frames")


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


@mcp.tool()
def see_recent() -> list:
    """回看最近 30 秒摄像头看到了什么：多帧画面（从旧到新），能理解动作和变化。

    用户问"刚才发生了什么""我在做什么""这半分钟里有什么情况"这类关于过去一小段时间的问题时调用。
    只想看"现在"这一瞬间就用 take_photo。
    """
    sampled = frame_cache.sample()
    if not sampled:
        return [TextContent(type="text", text="最近 30 秒没有缓存画面：摄像头可能还没就绪，或者刚启动不久。")]
    stamps = " → ".join(time.strftime("%H:%M:%S", time.localtime(ts)) for ts, _ in sampled)
    blocks = [
        TextContent(type="text", text=f"这是摄像头最近 30 秒里均匀抽出的 {len(sampled)} 帧（时间从旧到新）：{stamps}。"),
    ]
    for _ts, jpeg in sampled:
        blocks.append(ImageContent(type="image", data=base64.b64encode(jpeg).decode(), mimeType="image/jpeg"))
    return blocks


def _warm_up() -> None:
    """启动时就开摄像头：授权提示早点弹出来，拍的时候不用等它曝光稳定。"""
    try:
        camera.read()
        print(f"摄像头 #{_INDEX} 已就绪", file=sys.stderr, flush=True)
    except CameraError as e:
        print(f"摄像头现在还打不开（{e}），拍照时会再试", file=sys.stderr, flush=True)


def _frame_loop() -> None:
    """每秒取一帧：进画面缓存（所有人可用）；注册了人脸才做识别和在场检测。"""
    global _face_loop
    recognizer = None
    if (_VAR_DIR / "face" / "known.json").exists():
        try:
            recognizer = FaceRecognizer(_MODELS_DIR / MODEL_DIR_NAME, threshold=_THRESHOLD, var_dir=_VAR_DIR)
        except Exception as e:
            print(f"人脸识别启动不了（{e}），只保留画面缓存", file=sys.stderr, flush=True)
    if recognizer is not None:
        _face_loop = True
        print("人脸识别已启动：每秒认一次，谁在场写到 var/presence.json", file=sys.stderr, flush=True)
    else:
        print("画面缓存已启动：每秒一帧进 var/frames/（没注册人脸，不启用在场检测）", file=sys.stderr, flush=True)
    engine_watch = EngineWatch() if recognizer is not None else None
    last_frame: np.ndarray | None = None  # 上一帧：分数恒定时用来分辨"画面冻结"还是"引擎坏了"
    since = None
    while True:
        name = None
        score = NO_FACE
        frame: np.ndarray | None = None
        try:
            frame = camera.read()
            frame_cache.add(frame)
            if recognizer is not None:
                name, score = recognizer.identify(frame)
        except Exception as e:
            print(f"这一帧处理失败了：{e}", file=sys.stderr, flush=True)
        if name and since is None:
            since = time.time()
        if not name:
            since = None
        if recognizer is not None and engine_watch.note(score, recognized=bool(name)) and frame is not None:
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
        if recognizer is not None:
            try:
                write_presence(_VAR_DIR / "presence.json", name, since)
            except OSError as e:
                print(f"presence 文件写不了：{e}", file=sys.stderr, flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    _warm_up()
    threading.Thread(target=_frame_loop, name="frames", daemon=True).start()
    mcp.run("stdio")
