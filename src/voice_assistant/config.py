import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

# 设备名（完整名称或能唯一匹配的子串）或设备序号
DeviceSpec = str | int


class ConfigError(ValueError):
    """配置文件读不了或内容不合法。"""


class AudioConfig(BaseModel):
    sample_rate: int = 16000
    block_size: int = 512  # 32ms @ 16kHz
    # 不填就不用：这台机器不能依赖系统默认设备
    input_device: DeviceSpec | None = None
    output_device: DeviceSpec | None = None


class CameraConfig(BaseModel):
    index: int = 0
    width: int = 1280
    height: int = 720


class SelfcheckConfig(BaseModel):
    record_seconds: float = 3.0
    tone_seconds: float = 2.0


class VadConfig(BaseModel):
    threshold: float = Field(0.5, ge=0.0, le=1.0)  # 有声概率达到多少算有声
    min_speech_ms: int = Field(100, gt=0)  # 连续有声多久才算开始说话
    end_silence_ms: int = Field(500, gt=0)  # 尾部静音多久才算说完
    max_speech_ms: int = Field(15000, gt=0)  # 一段最长多少，到了就强制截断
    pre_roll_ms: int = Field(300, gt=0)  # 开头往前多留多少音频，免得第一个字被切掉


class AsrConfig(BaseModel):
    language: str = "auto"  # auto / zh / en / ja / ko / yue
    num_threads: int = Field(2, gt=0)  # 识别用几个 CPU 线程
    use_itn: bool = True  # 把"一百二十三"写成"123"这类规范化
    # 一段里真正有声的时长不到这个数就不识别：敲桌子这类短促的声音会被模型编成文字
    min_speech_ms: int = Field(250, ge=0)


class LlmConfig(BaseModel):
    # 留空则读环境变量 ZHIPU_API_KEY
    api_key: str = ""
    model: str = "glm-5-turbo"
    base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    # 开着思考回答更周全，但首字更慢。GLM-5.4 / 5.3 系列不支持关闭：关了也会被自动改成最低档思考
    thinking: bool = False
    # 思考深度，GLM-5.2 及以上才有效；留空用服务端默认
    reasoning_effort: Literal["", "low", "high", "max"] = ""
    history_turns: int = Field(5, ge=1)  # 记住最近几轮对话
    system_prompt: str = ""  # 留空用内置的
    timeout_seconds: float = Field(60, gt=0)


class TtsConfig(BaseModel):
    # 音色。uv run va tts --voices 会把每个音色的试听样本存到 var/voices/
    voice: str = "serena"
    language: str = "chinese"  # 中文里夹英文也能读
    # 每合成满多少秒声音就先送去播放：越小开口越快，太小了合成稍有波动声音就会断续
    chunk_seconds: float = Field(0.5, gt=0)


class WakeConfig(BaseModel):
    # 唤醒词，要用普通话。写成汉字（你好小贝），或者带声调数字的拼音（ni3 hao3 xiao3 bei4）：多音字被读错时用后者
    keyword: str = "你好小贝"
    # 触发阈值，0 到 1：越小越容易唤醒，也越容易被发音相同的词唤醒
    threshold: float = Field(0.25, ge=0.0, le=1.0)
    # 唤醒之后多久没有说话就回到待机
    awake_seconds: float = Field(10, gt=0)


class McpServerConfig(BaseModel):
    # 留空 = 用当前 Python 解释器跑内置的拍照 server（voice_assistant.mcp_server）
    command: str = ""
    args: list[str] = []


class McpConfig(BaseModel):
    # 工具 server：名字 → 启动方式。对话时模型看到工具清单，自己决定什么时候调
    servers: dict[str, McpServerConfig] = {}


class ToolsConfig(BaseModel):
    # 查天气的默认城市（比如 北京）；留空就每次说城市名
    city: str = ""


class MemoryConfig(BaseModel):
    enabled: bool = True  # 关掉就没有长期记忆和画像
    # 关掉不下载嵌入模型（约 100MB），记忆检索退化为"关键词 + 时间"
    semantic: bool = True


class FaceConfig(BaseModel):
    enabled: bool = True  # 关掉就不免唤醒、不打招呼（拍照和工具不受影响）
    # 注册时默认的名字（va face enroll --name 也行）
    name: str = ""
    # 认出你时主动说的话，{name} 会被替换成人名
    greeting: str = "你好呀{name}，欢迎回家。"
    # 两次打招呼的最小间隔（分钟）；在场的这段只打一次，离开再回来才打第二次
    cooldown_minutes: float = Field(2, gt=0)
    # 识别阈值（相似度 0-1）：认不出你就调小，把别人认成你就调大
    threshold: float = Field(0.363, ge=0.0, le=1.0)


class Config(BaseModel):
    audio: AudioConfig = Field(default_factory=AudioConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    selfcheck: SelfcheckConfig = Field(default_factory=SelfcheckConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    wake: WakeConfig = Field(default_factory=WakeConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    face: FaceConfig = Field(default_factory=FaceConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    var_dir: Path = Path("var")
    models_dir: Path = Path("models")

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        """path 为 None 时全部用默认值；文件读不了或有误时直接报错，不悄悄回退。"""
        if path is None:
            return cls()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as e:
            raise ConfigError(f"读不了配置文件 {path}：{e}") from e
        if not isinstance(data, dict):
            raise ConfigError(f"配置文件 {path} 的顶层应该是一个映射")
        try:
            return cls.model_validate(data)
        except ValidationError as e:
            raise ConfigError(f"配置文件 {path} 有误：\n{e}") from e


def find_config_path(explicit: Path | None = None) -> Path | None:
    """--config 指定的路径 > $VA_CONFIG > 当前目录的 config.yaml。"""
    if explicit is not None:
        return explicit
    if os.environ.get("VA_CONFIG"):
        return Path(os.environ["VA_CONFIG"])
    in_cwd = Path("config.yaml")
    return in_cwd if in_cwd.exists() else None


def load_env_file(path: Path) -> None:
    """把 .env 里的 KEY=VALUE 读进环境变量；已经设置过的环境变量不覆盖。

    密钥放 .env 而不是 config.yaml：.env 在 .gitignore 里，不会被提交。
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
