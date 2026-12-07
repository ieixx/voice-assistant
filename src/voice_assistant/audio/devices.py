from dataclasses import dataclass
from typing import Literal

import sounddevice as sd

from voice_assistant.config import DeviceSpec

DeviceKind = Literal["input", "output"]

# 远程桌面和虚拟声卡软件建的设备，收不到房间里的真实声音
VIRTUAL_NAME_HINTS = ("oray", "nomachine", "parse", "virtual", "blackhole", "loopback", "soundflower", "aggregate")

_LABELS = {"input": "麦克风", "output": "扬声器"}


class DeviceResolutionError(ValueError):
    """设备没有配置、找不到，或者匹配到多个。"""


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    inputs: int
    outputs: int
    sample_rate: float
    default_input: bool = False
    default_output: bool = False

    @property
    def is_virtual(self) -> bool:
        lowered = self.name.casefold()
        return any(hint in lowered for hint in VIRTUAL_NAME_HINTS)


def list_devices() -> list[DeviceInfo]:
    def default_index(kind: DeviceKind) -> int | None:
        try:
            return int(sd.query_devices(kind=kind)["index"])
        except (ValueError, sd.PortAudioError):  # 没有这一类设备
            return None

    default_input, default_output = default_index("input"), default_index("output")
    return [
        DeviceInfo(
            index=int(d["index"]),
            name=str(d["name"]).strip(),
            inputs=int(d["max_input_channels"]),
            outputs=int(d["max_output_channels"]),
            sample_rate=float(d["default_samplerate"]),
            default_input=d["index"] == default_input,
            default_output=d["index"] == default_output,
        )
        for d in sd.query_devices()
    ]


def describe(device: DeviceInfo) -> str:
    return f"[{device.index}] {device.name}"


def resolve_device(kind: DeviceKind, spec: DeviceSpec | None, devices: list[DeviceInfo] | None = None) -> DeviceInfo:
    """把配置里的设备名或序号对应到具体设备；没配置、找不到或有歧义都报错。"""
    if devices is None:
        devices = list_devices()
    label = _LABELS[kind]
    channels = "inputs" if kind == "input" else "outputs"
    usable = [d for d in devices if getattr(d, channels) > 0]

    if spec is None:
        raise DeviceResolutionError(
            f"没有配置{label}：先运行 `uv run va devices` 查看设备，"
            f"再把名字或序号填到 config.yaml 的 audio.{kind}_device"
        )

    if isinstance(spec, int) and not isinstance(spec, bool):
        found = next((d for d in devices if d.index == spec), None)
        if found is None or getattr(found, channels) == 0:
            direction = "输入" if kind == "input" else "输出"
            raise DeviceResolutionError(f"{label}设备序号 {spec} 不可用：不存在，或者没有{direction}通道")
        return found

    # 先按完整名称匹配，再按子串匹配；子串必须唯一
    key = str(spec).strip().casefold()
    matches = [d for d in usable if d.name.casefold() == key] or [d for d in usable if key in d.name.casefold()]
    if len({d.name for d in matches}) > 1:
        raise DeviceResolutionError(
            f"{label}设备 {spec!r} 有歧义，匹配到多个：{', '.join(describe(d) for d in matches)}"
        )
    if not matches:
        listing = "\n".join(f"  {describe(d)}" for d in usable) or "  （没有）"
        raise DeviceResolutionError(f"找不到{label}设备 {spec!r}。可用的{label}：\n{listing}")
    return matches[0]
