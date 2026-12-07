import numpy as np

FADE_SECONDS = 0.01


def tone(seconds: float, sample_rate: int, frequency: float = 440.0, amplitude: float = 0.5) -> np.ndarray:
    """带淡入淡出的正弦波，避免扬声器爆音。"""
    t = np.arange(round(seconds * sample_rate)) / sample_rate
    fade = np.linspace(0.0, 1.0, max(1, round(FADE_SECONDS * sample_rate)))
    envelope = np.ones_like(t)
    envelope[: len(fade)] = fade
    envelope[-len(fade) :] = fade[::-1]
    return (amplitude * envelope * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
