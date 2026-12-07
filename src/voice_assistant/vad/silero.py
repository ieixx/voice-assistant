"""Silero VAD（v6，ONNX）的流式封装：每次喂 512 个采样（16kHz 下 32ms），返回有声概率。"""

import importlib.util
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
BLOCK_SIZE = 512
# 模型每块前面还要带上上一块的最后 64 个采样
CONTEXT_SIZE = 64
STATE_SHAPE = (2, 1, 128)


class VadError(RuntimeError):
    """VAD 模型不可用。"""


def model_path() -> Path:
    """silero-vad 包自带的模型文件。

    用 find_spec 定位而不是 import，因为那个包一导入就会连带导入 torch（要好几秒）。
    """
    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise VadError("没装 silero-vad：先运行 uv sync")
    return Path(spec.submodule_search_locations[0]) / "data" / "silero_vad.onnx"


class SileroVad:
    def __init__(self):
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(str(model_path()), options, providers=["CPUExecutionProvider"])
        except (ort.Fail, OSError) as e:
            raise VadError(f"加载不了 Silero VAD 模型：{e}") from e
        self.reset()

    def reset(self) -> None:
        """音频流断了以后调用：丢掉上一段留下的记忆。"""
        self._state = np.zeros(STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SIZE), dtype=np.float32)

    def probability(self, block: np.ndarray) -> float:
        """返回这一块是有声的概率（0 到 1）。"""
        if len(block) != BLOCK_SIZE:
            raise ValueError(f"Silero VAD 每次要 {BLOCK_SIZE} 个采样，收到 {len(block)} 个")
        x = np.concatenate((self._context, np.asarray(block, dtype=np.float32)[None]), axis=1)
        output, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)}
        )
        self._context = x[:, -CONTEXT_SIZE:]
        return float(output[0, 0])
