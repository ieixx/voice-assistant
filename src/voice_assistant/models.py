"""模型文件的下载和定位。"""

import http.client
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

# SenseVoice：sherpa-onnx 用的中英日韩粤离线识别模型（int8 量化）。
_SENSE_VOICE = (
    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main",
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main",
)

# Qwen3-TTS 0.6B：本地语音合成，自带预设音色。一共约 2.5GB，其中 speech_tokenizer 是语音编解码器。
_QWEN3_TTS = (
    "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/resolve/main",
    "https://hf-mirror.com/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/resolve/main",
)

# 唤醒词模型：sherpa-onnx 的关键词检测，3.3M 参数的 zipformer，建模单位是拼音的声母和韵母。
# 只有 ModelScope 能按单个文件下（GitHub 上是整包的 tar.bz2）；int8 版一共约 5MB。
_KWS = ("https://www.modelscope.cn/models/pkufool/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/resolve/master",)

# 人脸：OpenCV 官方模型库 opencv_zoo。YuNet 检测人脸位置，SFace 提特征（float 版约 37MB）。
# 注意：模型文件是 git-lfs 存的，要走 github.com/raw（会跳到真正的文件），raw.githubusercontent.com 只给指针。
_FACE = ("https://github.com/opencv/opencv_zoo/raw/main",)

# 文本嵌入：bge-small-zh-v1.5（BAAI，约 90MB），长期记忆的语义检索用。
# 官方仓库只有 PyTorch 权重，ONNX 用 Xenova 的 transformers.js 导出。
_TEXT_EMBEDDING = (
    "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/main",
    "https://hf-mirror.com/Xenova/bge-small-zh-v1.5/resolve/main",
)

# 目录名 → {文件名: 下载地址（按顺序尝试）}
MODELS: dict[str, dict[str, tuple[str, ...]]] = {
    "sense-voice": {name: tuple(f"{base}/{name}" for base in _SENSE_VOICE) for name in ("model.int8.onnx", "tokens.txt")},
    "face": {
        "face_detection_yunet_2023mar.onnx": (f"{_FACE[0]}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",),
        "face_recognition_sface_2021dec.onnx": (f"{_FACE[0]}/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",),
    },
    "text-embedding": {
        "model.onnx": tuple(f"{base}/onnx/model.onnx" for base in _TEXT_EMBEDDING),
        "tokenizer.json": tuple(f"{base}/tokenizer.json" for base in _TEXT_EMBEDDING),
    },
    "kws-zipformer-zh": {
        name: tuple(f"{base}/{name}" for base in _KWS)
        for name in (
            "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
            "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
            "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
            "tokens.txt",
        )
    },
    "qwen3-tts-0.6b": {
        name: tuple(f"{base}/{name}" for base in _QWEN3_TTS)
        for name in (
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "speech_tokenizer/config.json",
            "speech_tokenizer/configuration.json",
            "speech_tokenizer/model.safetensors",
            "speech_tokenizer/preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
        )
    },
}

Download = Callable[[str], None]


class ModelDownloadError(RuntimeError):
    """模型下载失败。"""


def download(name: str, models_dir: Path, write: Download = print) -> list[Path]:
    """下载一个模型的全部文件，已经下过的跳过；返回这些文件的路径。"""
    target = models_dir / name
    target.mkdir(parents=True, exist_ok=True)
    return [_fetch(urls, target / filename, write) for filename, urls in MODELS[name].items()]


def _fetch(urls: Sequence[str], dest: Path, write: Download) -> Path:
    if dest.exists():
        write(f"{dest.name}：已存在，跳过\n")
        return dest

    # 先写到 .part，下完再改名，中断的下载不会被当成完整的文件
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    failures = []
    for url in urls:
        write(f"{dest.name}：从 {_host(url)} 下载\n")
        try:
            _download_to(url, part, dest.name, write)
        except (OSError, http.client.HTTPException) as e:
            failures.append(f"{_host(url)}：{e}")
            continue
        part.replace(dest)
        return dest
    part.unlink(missing_ok=True)
    raise ModelDownloadError(f"{dest.name} 下载失败：\n" + "\n".join(failures))


def _download_to(url: str, part: Path, label: str, write: Download) -> None:
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            progress = f"  {label}  {_size(done)}" + (f" / {_size(total)}" if total else "")
            write(f"\r{progress}")
        write("\n")
        if total and done != total:  # 连接断开时 urllib 会安静地提前结束：校验完整性，缺一块都算失败
            raise OSError(f"下载不完整（{done} / {total} 字节），连接被中断了")


def _size(count: int) -> str:
    return f"{count / 1e6:.1f} MB" if count < 10_000_000 else f"{count / 1e6:.0f} MB"  # 小文件带上小数，不然几兆的模型显示成 0 MB


def _host(url: str) -> str:
    return url.split("/", 3)[2]
