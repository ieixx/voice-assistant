"""音量相关的几个小工具。"""

from math import log10

import numpy as np


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0


def dbfs(level: float) -> str:
    """把线性幅度写成 dBFS；0 写成 -inf。"""
    return "-inf dBFS" if level == 0 else f"{20 * log10(level):.1f} dBFS"
