import cv2
import numpy as np

# 刚打开时曝光和白平衡还没稳定，前几帧丢掉
WARMUP_FRAMES = 5

_PERMISSION_HINT = "如果系统弹出了授权提示请点允许；权限在 系统设置 → 隐私与安全性 → 摄像头"


class CameraError(RuntimeError):
    """摄像头打不开或读不到画面。"""


class OpenCVCamera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self.index = index
        self.width = width
        self.height = height
        self._capture: cv2.VideoCapture | None = None

    def __enter__(self) -> "OpenCVCamera":
        capture = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not capture.isOpened():
            capture.release()
            raise CameraError(f"打不开摄像头 #{self.index}。{_PERMISSION_HINT}")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._capture = capture
        return self

    def __exit__(self, *exc_info) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def read(self) -> np.ndarray:
        """返回一帧 BGR 图像。偶发的一两帧坏帧跳过不管，连续失败才算摄像头坏了。"""
        if self._capture is None:
            raise CameraError("摄像头还没打开，需要用 with 语句")
        frame = None
        for _ in range(WARMUP_FRAMES + 3):
            ok, frame = self._capture.read()
            if ok:
                return frame
        raise CameraError(f"摄像头 #{self.index} 读不到画面。{_PERMISSION_HINT}")
