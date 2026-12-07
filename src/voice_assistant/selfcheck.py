import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np
import sounddevice as sd
import soundfile as sf

from voice_assistant.audio.devices import DeviceResolutionError
from voice_assistant.audio.levels import dbfs
from voice_assistant.audio.sinks import SpeakerSink
from voice_assistant.audio.sources import AudioStalledError, MicSource, record
from voice_assistant.audio.tone import tone
from voice_assistant.config import Config
from voice_assistant.mcp.client import Toolbox, env_for, failure_text
from voice_assistant.vision.camera import CameraError, OpenCVCamera

# 峰值低于这个值基本只有底噪（约 -30 dBFS）
MIN_SPEECH_PEAK = 0.03
# 灰度标准差低于这个值说明画面几乎是纯色
MIN_FRAME_STD = 5.0


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def judge_mic_level(peak: float) -> tuple[bool, str]:
    if peak == 0:
        return False, "录到的全是 0：多半是没有授予麦克风权限，或者选错了设备"
    if peak < MIN_SPEECH_PEAK:
        return False, f"音量太低（峰值 {dbfs(peak)}），可能只录到底噪；请对着麦克风说话再试"
    return True, ""


def judge_frame(frame: np.ndarray) -> tuple[bool, str]:
    gray_std = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).std())
    if gray_std < MIN_FRAME_STD:
        return False, f"画面几乎是纯色（灰度标准差 {gray_std:.1f}），镜头可能被挡住"
    return True, ""


def _artifact_path(cfg: Config, name: str) -> Path:
    path = cfg.var_dir / "selfcheck" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def check_microphone(cfg: Config, log: TextIO) -> CheckResult:
    try:
        source = MicSource(cfg.audio.input_device, cfg.audio.sample_rate, cfg.audio.block_size)
    except DeviceResolutionError as e:
        return CheckResult("麦克风", False, str(e))

    seconds = cfg.selfcheck.record_seconds
    print(f"麦克风：从「{source.device.name}」录音 {seconds:g} 秒，请对着它说话…", file=log, flush=True)
    started = time.perf_counter()
    try:
        audio = record(source, seconds)
    except sd.PortAudioError as e:
        return CheckResult("麦克风", False, f"打不开「{source.device.name}」：{e}")
    except AudioStalledError as e:
        return CheckResult("麦克风", False, str(e))
    elapsed = time.perf_counter() - started

    path = _artifact_path(cfg, "mic_test.wav")
    sf.write(path, audio, cfg.audio.sample_rate)
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    ok, reason = judge_mic_level(peak)
    detail = f"「{source.device.name}」峰值 {dbfs(peak)}，用时 {elapsed:.1f} 秒，录音存到 {path}"
    return CheckResult("麦克风", ok, detail if ok else f"{detail}。{reason}")


def check_speaker(cfg: Config, log: TextIO) -> CheckResult:
    try:
        sink = SpeakerSink(cfg.audio.output_device)
    except DeviceResolutionError as e:
        return CheckResult("扬声器", False, str(e))

    seconds = cfg.selfcheck.tone_seconds
    print(f"扬声器：在「{sink.device.name}」上播放 {seconds:g} 秒测试音…", file=log, flush=True)
    try:
        sink.play(tone(seconds, cfg.audio.sample_rate), cfg.audio.sample_rate)
    except sd.PortAudioError as e:
        return CheckResult("扬声器", False, f"打不开「{sink.device.name}」：{e}")
    return CheckResult("扬声器", True, f"「{sink.device.name}」已播放测试音，请确认你听到了")


def check_camera(cfg: Config, log: TextIO) -> CheckResult:
    camera_cfg = cfg.camera
    print(f"摄像头：#{camera_cfg.index} 抓一帧…", file=log, flush=True)
    try:
        with OpenCVCamera(camera_cfg.index, camera_cfg.width, camera_cfg.height) as camera:
            frame = camera.read()
    except CameraError as e:
        return CheckResult("摄像头", False, str(e))

    path = _artifact_path(cfg, "frame.jpg")
    cv2.imwrite(str(path), frame)
    height, width = frame.shape[:2]
    detail = f"#{camera_cfg.index} {width}x{height}，截图存到 {path}"
    ok, reason = judge_frame(frame)
    return CheckResult("摄像头", ok, detail if ok else f"{detail}。{reason}")


def check_tools(cfg: Config, log: TextIO) -> CheckResult:
    names = "、".join(cfg.mcp.servers)
    print(f"工具（MCP）：连接 {names}，拍一张测试照…", file=log, flush=True)
    toolbox = Toolbox(cfg.mcp, env_for(cfg))
    try:
        toolbox.start()
        if not toolbox.tools:
            return CheckResult("工具（MCP）", False, failure_text(toolbox))
        photo = next((tool["function"]["name"] for tool in toolbox.tools if tool["function"]["name"].endswith("take_photo")), None)
        if photo is None:
            available = "、".join(sorted(tool["function"]["name"] for tool in toolbox.tools))
            return CheckResult("工具（MCP）", False, f"连上了，但没有拍照工具，只有：{available}")
        outcome = toolbox.call(photo, {})
        if not outcome.images:
            return CheckResult("工具（MCP）", False, outcome.text)
        return CheckResult("工具（MCP）", True, f"{len(toolbox.tools)} 个工具；照片 {len(outcome.images[0][0]) // 1024} KB。{outcome.text}")
    finally:
        toolbox.close()


def run(cfg: Config, log: TextIO | None = None) -> list[CheckResult]:
    log = sys.stdout if log is None else log
    checks = [check_microphone, check_speaker, check_camera]
    if cfg.mcp.servers:
        checks.append(check_tools)
    results = []
    for check in checks:
        result = check(cfg, log)
        results.append(result)
        print(f"  {'通过' if result.ok else '失败'}：{result.detail}\n", file=log, flush=True)

    failed = [r.name for r in results if not r.ok]
    summary = f"{len(results) - len(failed)}/{len(results)} 通过"
    print(f"自检结果：{summary}" + (f"，未通过：{'、'.join(failed)}" if failed else ""), file=log, flush=True)
    return results
