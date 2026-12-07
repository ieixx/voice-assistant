import argparse
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import sounddevice as sd
import soundfile as sf

from voice_assistant import models
from voice_assistant.asr.monitor import AsrMonitor
from voice_assistant.asr.sense_voice import MODEL_DIR_NAME, AsrError, SenseVoice
from voice_assistant.audio.devices import DeviceResolutionError, list_devices, resolve_device
from voice_assistant.audio.sinks import SpeakerSink
from voice_assistant.audio.sources import AudioSource, AudioStalledError, FileSource, MicSource, record
from voice_assistant.config import Config, ConfigError, find_config_path, load_env_file
from voice_assistant.face import (
    MODEL_DIR_NAME as FACE_MODEL_DIR_NAME,
    FaceError,
    FaceRecognizer,
    PresenceWatcher,
    presence_path,
)
from voice_assistant.llm.chat import ChatMonitor
from voice_assistant.llm.client import ChatModel, LlmError
from voice_assistant.llm.dialogue import Dialogue
from voice_assistant.mcp.client import Toolbox, env_for, failure_text
from voice_assistant.memory import MemoryView
from voice_assistant.selfcheck import run as run_selfcheck
from voice_assistant.tts import qwen3
from voice_assistant.tts.player import PlaybackError, StreamPlayer
from voice_assistant.tts.speaker import Speaker
from voice_assistant.vad.monitor import VadMonitor, watch
from voice_assistant.vad.segmenter import Segmenter
from voice_assistant.vad.silero import BLOCK_SIZE, SAMPLE_RATE, SileroVad, VadError
from voice_assistant.vision.camera import CameraError, OpenCVCamera
from voice_assistant.wake.gate import WakeGate
from voice_assistant.wake.keywords import WakeError
from voice_assistant.wake.monitor import WakeMonitor
from voice_assistant.wake.spotter import MODEL_DIR_NAME as WAKE_MODEL_DIR_NAME, WakeWord


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="va", description="多模态语音助手")
    parser.add_argument("--config", type=Path, help="配置文件；默认依次找 $VA_CONFIG 和当前目录的 config.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="列出音频设备")
    commands.add_parser("selfcheck", help="自检麦克风、扬声器、摄像头")
    record_cmd = commands.add_parser("record", help="用配置的麦克风录一段 wav")
    record_cmd.add_argument("--seconds", type=float, default=3.0)
    record_cmd.add_argument("--out", type=Path, help="默认存到 var_dir/recordings/<时间>.wav")
    play_cmd = commands.add_parser("play", help="用配置的扬声器播放 wav")
    play_cmd.add_argument("wav", type=Path)
    capture_cmd = commands.add_parser("capture", help="从摄像头抓一帧存成 jpg")
    capture_cmd.add_argument("--index", type=int, help="摄像头序号，默认用配置里的 camera.index")
    capture_cmd.add_argument("--out", type=Path, help="默认存到 var_dir/capture.jpg")

    # vad 和 asr 都是"边听边处理"，共用这几个选项
    listening = argparse.ArgumentParser(add_help=False)
    listening.add_argument("--wav", type=Path, help="不用麦克风，离线处理这个 wav 文件")
    listening.add_argument("--seconds", type=float, help="处理多少秒后自动结束")
    listening.add_argument("--no-save", action="store_true", help="不把每一段语音存成 wav")
    vad_cmd = commands.add_parser("vad", parents=[listening], help="边听边显示：每次说话的起止和识别出的文字")
    vad_cmd.add_argument("--no-asr", action="store_true", help="只看起止，不识别文字")
    commands.add_parser("asr", parents=[listening], help="和 vad 一样（保留的旧名字）")
    chat_cmd = commands.add_parser("chat", parents=[listening], help="语音对话：说唤醒词叫它，再说要它做的事")
    chat_cmd.add_argument("--no-tts", action="store_true", help="只打印文字，不说话")
    chat_cmd.add_argument("--no-wake", action="store_true", help="不用唤醒词，说什么都听")
    chat_cmd.add_argument("--voice", help="这次用的音色；默认用配置里的 tts.voice")

    wake_cmd = commands.add_parser("wake", help="只听唤醒词：每听到一次打印一行（调唤醒词和阈值时用）")
    wake_cmd.add_argument("--wav", type=Path, help="不用麦克风，离线检查这个 wav 里有没有唤醒词")
    wake_cmd.add_argument("--seconds", type=float, help="听多少秒后自动结束")
    wake_cmd.add_argument("--keyword", help="这次用的唤醒词；默认用配置里的 wake.keyword")
    wake_cmd.add_argument("--threshold", type=float, help="这次的触发阈值；默认用配置里的 wake.threshold")

    face_cmd = commands.add_parser("face", help="人脸识别：注册（enroll）和实时测试（who）")
    face_commands = face_cmd.add_subparsers(dest="face_command", required=True)
    face_enroll = face_commands.add_parser("enroll", help="对着摄像头注册一张脸（抓十来帧）")
    face_enroll.add_argument("--name", help="注册的名字；默认用配置里的 face.name")
    face_who = face_commands.add_parser("who", help="实时显示认出了谁（调阈值时用）")
    face_who.add_argument("--seconds", type=float, help="看多少秒后自动结束")

    tts_cmd = commands.add_parser("tts", help="把一句话说出来，或者生成各个音色的试听样本")
    tts_cmd.add_argument("text", nargs="?", help="要说的文字")
    tts_cmd.add_argument("--voice", help="音色；默认用配置里的 tts.voice")
    tts_cmd.add_argument("--out", type=Path, help="不播放，把合成的声音存成 wav")
    tts_cmd.add_argument("--voices", action="store_true", help="每个音色各念一句，存到 var/voices/，挑好听的")

    models_cmd = commands.add_parser("models", help="管理模型文件")
    models_commands = models_cmd.add_subparsers(dest="models_command", required=True)
    download_cmd = models_commands.add_parser("download", help="下载还不在本地的模型")
    download_cmd.add_argument("names", nargs="*", help="模型名，默认下载全部；可选：" + "、".join(models.MODELS))
    return parser


def cmd_devices(args: argparse.Namespace, cfg: Config) -> None:
    devices = list_devices()
    selected = set()
    for kind, spec in (("input", cfg.audio.input_device), ("output", cfg.audio.output_device)):
        try:
            selected.add(resolve_device(kind, spec, devices).index)
        except DeviceResolutionError:
            pass

    print("音频设备（* 系统默认，→ 配置已选，⚠ 疑似虚拟声卡）")
    for device in devices:
        flags = []
        if device.default_input or device.default_output:
            flags.append("*")
        if device.index in selected:
            flags.append("→")
        if device.is_virtual:
            flags.append("⚠")
        suffix = f"  {' '.join(flags)}" if flags else ""
        print(
            f"  [{device.index}] 输入 {device.inputs}  输出 {device.outputs}"
            f"  {device.sample_rate:g} Hz  {device.name}{suffix}"
        )


def cmd_record(args: argparse.Namespace, cfg: Config) -> None:
    source = MicSource(cfg.audio.input_device, cfg.audio.sample_rate, cfg.audio.block_size)
    print(f"从「{source.device.name}」录音 {args.seconds:g} 秒…", flush=True)
    audio = record(source, args.seconds)
    out = args.out or cfg.var_dir / "recordings" / f"{time.strftime('%Y%m%d-%H%M%S')}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, audio, cfg.audio.sample_rate)
    print(f"已存到 {out}")


def cmd_play(args: argparse.Namespace, cfg: Config) -> None:
    audio, sample_rate = sf.read(args.wav, dtype="float32", always_2d=True)
    sink = SpeakerSink(cfg.audio.output_device)
    print(f"用「{sink.device.name}」播放 {args.wav}…", flush=True)
    sink.play(audio.mean(axis=1), sample_rate)


def cmd_capture(args: argparse.Namespace, cfg: Config) -> None:
    index = cfg.camera.index if args.index is None else args.index
    with OpenCVCamera(index, cfg.camera.width, cfg.camera.height) as camera:
        frame = camera.read()
    out = args.out or cfg.var_dir / "capture.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    height, width = frame.shape[:2]
    print(f"摄像头 #{index}：{width}x{height}，已存到 {out}")


def _open_source(wav: Path | None, cfg: Config) -> tuple[AudioSource, str]:
    """按配置选音频源：给了 wav 就离线读文件，否则用麦克风。返回音频源和它的名字。"""
    audio = cfg.audio
    if (audio.sample_rate, audio.block_size) != (SAMPLE_RATE, BLOCK_SIZE):
        raise VadError(
            f"这些模型需要 {SAMPLE_RATE} Hz、每块 {BLOCK_SIZE} 个采样的音频，"
            f"配置里是 {audio.sample_rate} Hz、每块 {audio.block_size} 个"
        )
    if wav:
        return FileSource(wav, audio.sample_rate, audio.block_size), str(wav)
    source = MicSource(audio.input_device, audio.sample_rate, audio.block_size)
    return source, source.device.name


def _listen(
    args: argparse.Namespace,
    cfg: Config,
    kind: str,
    make_monitor: Callable[[int, Path | None], VadMonitor],
    live_status: bool = True,
    title: str | None = None,
    note: str = "",
    wake: WakeWord | None = None,
    face: PresenceWatcher | None = None,
) -> int:
    """vad / asr / chat 共用的流程：选音频源，逐块跑 VAD 和断句，事件交给监视器。"""
    source, name = _open_source(args.wav, cfg)

    save_dir = None if args.no_save else cfg.var_dir / kind / time.strftime("%Y%m%d-%H%M%S")
    monitor = make_monitor(source.sample_rate, save_dir)
    # 对话时回复是多行流式输出的，滚动状态行会把它冲乱，所以关掉
    monitor.show_status = live_status
    title = title or ("VAD + 识别" if isinstance(monitor, AsrMonitor) else "VAD")
    print(f"{title}：{name}，静音 {cfg.vad.end_silence_ms} 毫秒断句。{note}Ctrl+C 结束。", flush=True)
    segmenter = Segmenter.from_config(cfg.vad, source.sample_rate, source.block_size)
    gate = None if wake is None else WakeGate(
        wake,
        segmenter,
        cfg.wake.awake_seconds,
        monitor.on_wake,
        monitor.on_sleep,
        getattr(monitor, "interrupt", None),  # 只有对话监视器能被打断
    )
    if face is not None:
        face.bind(gate, monitor)
        face.start()

    def listen() -> None:
        # 助手在忙时监视器的 speaking 为 True，watch 会把那段时间收到的声音丢掉。
        # 最后的 finish() 会等离线文件里最后一条回复说完，所以也可能在这里被 Ctrl+C 打断
        watch(source, SileroVad(), segmenter, monitor.on_event, monitor.on_block, args.seconds, paused=lambda: monitor.speaking, gate=gate)
        monitor.finish()

    try:
        return _run_until_ctrl_c(listen, lambda: monitor.finish(interrupted=True))
    finally:
        if face is not None:
            face.stop()


def _run_until_ctrl_c(action: Callable[[], None], on_interrupt: Callable[[], None]) -> int:
    """跑 action；中途按了 Ctrl+C 就改成调 on_interrupt 收尾，返回 130。"""
    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        signal.signal(signal.SIGINT, _interrupt_once)
    try:
        action()
    except KeyboardInterrupt:
        on_interrupt()
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # 快退出了：之后的 Ctrl+C 不去打断解释器自己的收尾
        return 130
    if in_main_thread:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    return 0


def _interrupt_once(signum, frame):
    """Ctrl+C 只生效一次。收尾要一秒钟左右，这期间再来一次中断会把它打断：
    经 uv run 启动时，子进程可能连收两次（终端发给整个进程组，uv 还会再转发一次）。
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


def cmd_vad(args: argparse.Namespace, cfg: Config) -> int:
    if args.no_asr:
        return _listen(args, cfg, "vad", VadMonitor)
    return _listen_with_asr(args, cfg, "vad")


def cmd_asr(args: argparse.Namespace, cfg: Config) -> int:
    return _listen_with_asr(args, cfg, "asr")


def _listen_with_asr(args: argparse.Namespace, cfg: Config, kind: str) -> int:
    recognizer = SenseVoice(cfg.models_dir / MODEL_DIR_NAME, cfg.asr)
    return _listen(
        args, cfg, kind, lambda sample_rate, save_dir: AsrMonitor(recognizer, sample_rate, cfg.asr.min_speech_ms, save_dir)
    )


def cmd_chat(args: argparse.Namespace, cfg: Config) -> int:
    model = ChatModel(cfg.llm)  # 先确认 API Key 配好了，再去加载模型、开麦克风
    recognizer = SenseVoice(cfg.models_dir / MODEL_DIR_NAME, cfg.asr)
    dialogue = Dialogue(cfg.llm.system_prompt, cfg.llm.history_turns)

    speaker = None
    voice = ""
    if not args.no_tts:
        tts = _load_tts(cfg, args.voice)
        speaker = Speaker(tts, StreamPlayer(cfg.audio.output_device, tts.sample_rate), on_error=_report_speech_error)
        voice = f"，音色 {tts.voice}"

    wake = None
    if not args.no_wake:
        wake = WakeWord(cfg.models_dir / WAKE_MODEL_DIR_NAME, cfg.wake)

    # 人脸注册过才启用：免唤醒 + 主动打招呼。关了开关或没注册就一切照旧
    watcher = None
    face_note = ""
    if cfg.face.enabled and known_face_file(cfg).exists():
        watcher = PresenceWatcher(presence_path(cfg.var_dir), cooldown_seconds=cfg.face.cooldown_minutes * 60)
        face_note = f"认出你（{cfg.face.name or '注册过的人'}）就主动打招呼，说话也不用叫唤醒词。"

    tools, tool_note = _connect_tools(cfg)

    # 长期记忆：按在场的人区分，每轮注入画像和最近记忆
    memory = MemoryView(Path(cfg.var_dir) / "memory", presence_path(cfg.var_dir)) if cfg.memory.enabled else None

    def make_monitor(sample_rate: int, save_dir: Path | None) -> ChatMonitor:
        return ChatMonitor(
            recognizer,
            model,
            dialogue,
            sample_rate,
            cfg.asr.min_speech_ms,
            save_dir,
            speaker,
            None if wake is None else wake.keyword,
            tools,
            cfg.face.greeting if watcher is not None else None,
            memory,
        )

    # 先不做插话打断：从话发给大模型起，到它说完，这期间说的话不要了，喊「你好小贝」可以打断它
    note = f"唤醒后 {cfg.wake.awake_seconds:g} 秒没说话就回到待机。" if wake is not None else ""
    interrupt_note = "它说话时喊「你好小贝」可以打断它。" if wake is not None else ""
    tail = "它回答完之前说的话不作数（唤醒词除外）。" if wake is not None else "它回答完之前说的话不作数。"
    try:
        return _listen(
            args,
            cfg,
            "chat",
            make_monitor,
            live_status=False,
            title=f"对话（模型 {cfg.llm.model}{voice}{f'，唤醒词 {wake.keyword}' if wake is not None else ''}）",
            note=note + face_note + tool_note + interrupt_note + tail,
            wake=wake,
            face=watcher,
        )
    finally:
        if tools is not None:
            tools.close()


def known_face_file(cfg: Config) -> Path:
    from voice_assistant.face import known_path

    return known_path(cfg.var_dir)


def cmd_face(args: argparse.Namespace, cfg: Config) -> int:
    if args.face_command == "enroll":
        name = args.name or cfg.face.name
        if not name:
            raise FaceError("没说要注册谁：--name 名字，或者把名字填到 config.yaml 的 face.name")
        recognizer = FaceRecognizer(cfg.models_dir / FACE_MODEL_DIR_NAME, threshold=cfg.face.threshold, var_dir=cfg.var_dir)
        print(f"注册「{name}」：请正对摄像头，离 0.5 到 1 米，保持几秒…", flush=True)
        with OpenCVCamera(cfg.camera.index, cfg.camera.width, cfg.camera.height) as camera:
            used = recognizer.enroll(name, camera)
        print(f"已注册「{name}」（用了 {used} 帧）。特征存在 {known_face_file(cfg)}，不会上传。", flush=True)
        return 0

    recognizer = FaceRecognizer(cfg.models_dir / FACE_MODEL_DIR_NAME, threshold=cfg.face.threshold, var_dir=cfg.var_dir)

    def watch() -> None:
        with OpenCVCamera(cfg.camera.index, cfg.camera.width, cfg.camera.height) as camera:
            recognizer.watch(camera, seconds=args.seconds)

    print("实时识别：认出的人会显示名字。Ctrl+C 结束。", flush=True)
    return _run_until_ctrl_c(watch, lambda: print(""))


def _connect_tools(cfg: Config) -> tuple[Toolbox | None, str]:
    """按配置连 MCP 工具 server。连不上就当没有工具，继续纯文字对话，不挡路。"""
    if not cfg.mcp.servers:
        return None, ""
    print("正在连接工具（MCP）…", flush=True)
    toolbox = Toolbox(cfg.mcp, env_for(cfg))
    toolbox.start()
    if not toolbox.tools:
        toolbox.close()
        print(f"（工具不可用：{failure_text(toolbox)}。继续不带工具的对话）", flush=True)
        return None, ""
    names = "、".join(sorted(tool["function"]["name"].split("_", 1)[1] for tool in toolbox.tools))
    return toolbox, f"已连接工具：{names}。"


def cmd_wake(args: argparse.Namespace, cfg: Config) -> int:
    config = cfg.wake.model_copy(update={key: value for key, value in (("keyword", args.keyword), ("threshold", args.threshold)) if value is not None})
    spotter = WakeWord(cfg.models_dir / WAKE_MODEL_DIR_NAME, config)
    source, name = _open_source(args.wav, cfg)
    monitor = WakeMonitor(spotter)
    print(f"唤醒词「{spotter.keyword}」：{name}。Ctrl+C 结束。", flush=True)

    def listen() -> None:
        monitor.run(source, args.seconds)
        monitor.finish()

    return _run_until_ctrl_c(listen, lambda: monitor.finish(interrupted=True))


def _load_tts(cfg: Config, voice: str | None) -> qwen3.QwenTts:
    print("正在加载语音合成模型（要几秒）…", flush=True)
    config = cfg.tts if voice is None else cfg.tts.model_copy(update={"voice": voice})
    return qwen3.QwenTts(cfg.models_dir / qwen3.MODEL_DIR_NAME, config)


def _report_speech_error(message: str) -> None:
    print(f"\n（语音出错：{message}）", flush=True)


def cmd_tts(args: argparse.Namespace, cfg: Config) -> int:
    tts = _load_tts(cfg, args.voice)
    if args.voices:
        return _write_voice_samples(tts, cfg.var_dir / "voices")
    if args.text is None:
        raise qwen3.TtsError("没说要念什么：va tts 你好；想挑音色用 va tts --voices")
    if args.out:
        audio = tts.synthesize(args.text)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.out, audio, tts.sample_rate, subtype="PCM_16")
        print(f"{len(audio) / tts.sample_rate:.1f} 秒的声音，已存到 {args.out}")
        return 0

    speaker = Speaker(tts, StreamPlayer(cfg.audio.output_device, tts.sample_rate), on_error=_report_speech_error)
    speaker.say(args.text)
    speaker.reply_finished()
    speaker.wait()
    return 0


def _write_voice_samples(tts: qwen3.QwenTts, directory: Path) -> int:
    line = "你好，我是你的语音助手，有什么可以帮你的吗？"
    directory.mkdir(parents=True, exist_ok=True)
    print(f"每个音色念同一句「{line}」，存到 {directory}/")
    for voice in tts.voices:
        audio = tts.synthesize(line, voice)
        sf.write(directory / f"{voice}.wav", audio, tts.sample_rate, subtype="PCM_16")
        print(f"  {voice:<10} {len(audio) / tts.sample_rate:.1f} 秒")
    print("听完挑一个，把名字填到 config.yaml 的 tts.voice")
    return 0


def cmd_selfcheck(args: argparse.Namespace, cfg: Config) -> int:
    results = run_selfcheck(cfg)
    return 0 if all(result.ok for result in results) else 1


def cmd_models(args: argparse.Namespace, cfg: Config) -> int:
    for name in args.names or models.MODELS:
        for path in models.download(name, cfg.models_dir, _write):
            print(f"  ✓ {path}")
    return 0


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


COMMANDS: dict[str, Callable[[argparse.Namespace, Config], int | None]] = {
    "devices": cmd_devices,
    "selfcheck": cmd_selfcheck,
    "record": cmd_record,
    "play": cmd_play,
    "capture": cmd_capture,
    "vad": cmd_vad,
    "asr": cmd_asr,
    "chat": cmd_chat,
    "wake": cmd_wake,
    "face": cmd_face,
    "tts": cmd_tts,
    "models": cmd_models,
}

# 这些是"环境没配好"一类的错误：打印出来就行，不用堆栈
_SETUP_ERRORS = (
    ConfigError,
    DeviceResolutionError,
    CameraError,
    AudioStalledError,
    VadError,
    AsrError,
    LlmError,
    qwen3.TtsError,
    PlaybackError,
    WakeError,
    FaceError,
    models.ModelDownloadError,
    sd.PortAudioError,
    sf.SoundFileError,
)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        load_env_file(Path(".env"))
        cfg = Config.load(find_config_path(args.config))
        return COMMANDS[args.command](args, cfg) or 0
    except KeyboardInterrupt:
        return 130
    except _SETUP_ERRORS as e:
        print(f"错误：{e}", file=sys.stderr)
        return 2
