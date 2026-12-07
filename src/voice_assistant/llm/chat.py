"""语音对话：每说完一句，把识别出的文字发给大模型，回复边收边打印（接了语音合成就边收边说）。

接了工具（MCP）时，模型可以决定先调用工具（比如拍照），把结果给它，再让它回答。
"""

import base64
import json
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, TextIO

from voice_assistant.asr.monitor import AsrMonitor
from voice_assistant.llm.client import ChatModel, LlmError
from voice_assistant.llm.dialogue import Dialogue
from voice_assistant.tts.sentences import SentenceSplitter
from voice_assistant.tts.speaker import Speaker
from voice_assistant.vad.segmenter import SegmentEvent, SpeechEnded, SpeechStarted
from voice_assistant.wake.keywords import command_after_wake

if TYPE_CHECKING:
    from voice_assistant.memory import MemoryView
    from voice_assistant.mcp.client import Toolbox

# 最多连着调几轮工具；防的是模型陷入"调工具"出不来，正常一轮就够了
TOOL_ROUNDS = 3
# 一次回复最多带给模型的图片数：回看工具一次就出 6 帧，多个工具时按此截断
MAX_TOOL_IMAGES = 6

# 模型思考超过这么久还没开始回答，就在屏幕上提示一下
THINKING_NOTICE_SECONDS = 1.0
# 只叫了它一声、没说要做什么时，应这一句。不经过大模型，快
ACKNOWLEDGEMENT = "我在。"


class _Reply:
    """在后台线程里向模型要回复，边收边写到终端。

    只有两种结局：等它结束（settle），或者进程退出时放弃它（abandon）。
    没有"打断"：关掉正在进行的请求叫不醒正在等它的那个线程（macOS 上要等到读超时），主线程会一直卡着。
    模型要调工具时一轮不会出文字：调完（最多 TOOL_ROUNDS 轮）再要一次，直到它给出正文。
    """

    def __init__(
        self,
        model: ChatModel,
        messages: list[dict],
        write: Callable[[str], None],
        speaker: Speaker | None = None,
        tools: "Toolbox | None" = None,
    ):
        self.text: list[str] = []
        self.error: str | None = None
        self._abandoned = False
        self._model = model
        self._messages = messages
        self._write = write
        self._speaker = speaker
        self._tools = tools
        self._sentences = SentenceSplitter() if speaker is not None else None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def settle(self) -> str:
        """等它结束，返回生成的回复。"""
        self._done.wait()
        return "".join(self.text)

    def abandon(self) -> None:
        """进程要退出了：让它别再往屏幕上写。不去碰它正在等的那次请求，进程结束它跟着就没了。"""
        self._abandoned = True

    def _run(self) -> None:
        try:
            messages = list(self._messages)
            for round in range(TOOL_ROUNDS + 1):
                use_tools = self._tools.tools if round < TOOL_ROUNDS and self._tools is not None else None
                stream = self._model.stream(messages, tools=use_tools)
                if self._abandoned:
                    return
                if round == 0 and stream.note:
                    self._write(f"（{stream.note}）")
                thinking_since: float | None = None
                noticed = False
                pieces: list[str] = []
                for kind, text in stream.deltas():
                    if self._abandoned:
                        return
                    if kind == "reasoning":
                        thinking_since = thinking_since or time.perf_counter()
                        if not noticed and time.perf_counter() - thinking_since > THINKING_NOTICE_SECONDS:
                            self._write("（思考中…）")
                            noticed = True
                        continue
                    self._write(" " if noticed else "")
                    noticed = False
                    pieces.append(text)
                    self.text.append(text)
                    self._write(text)
                    if self._speaker is not None:  # 凑够一句就先送去说，后面的边收边说
                        for sentence in self._sentences.feed(text):
                            self._speaker.say(sentence)
                if not stream.tool_calls:
                    return  # 正文出完了
                # 要调工具：把调用记下，替它执行，结果发回去再要一次
                messages.append(
                    {
                        "role": "assistant",
                        "content": "".join(pieces) or None,
                        "tool_calls": [
                            {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments or "{}"}}
                            for call in stream.tool_calls
                        ],
                    }
                )
                images: list[tuple[bytes, str]] = []
                for call in stream.tool_calls:
                    self._write(f"（调用 {call.name}…）")
                    try:
                        outcome = self._tools.call(call.name, _arguments_of(call))
                    except Exception as e:
                        messages.append({"role": "tool", "tool_call_id": call.id, "content": f"工具执行失败：{e}"})
                        continue
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": outcome.text})
                    images += outcome.images
                if images:
                    messages.append(_images_message(images[:MAX_TOOL_IMAGES]))
        except LlmError as e:
            if not self._abandoned:
                self.error = str(e)
        except Exception:
            if not self._abandoned:
                self.error = "连接中断了"
        finally:
            if self._speaker is not None and not self._abandoned:
                for sentence in self._sentences.flush():
                    self._speaker.say(sentence)
                self._speaker.reply_finished()
            self._done.set()


def _arguments_of(call) -> dict:
    try:
        arguments = json.loads(call.arguments or "{}")
    except json.JSONDecodeError:
        return {}  # 参数格式坏了就让工具自己去抱怨
    return arguments if isinstance(arguments, dict) else {}


def _images_message(images: list[tuple[bytes, str]]) -> dict:
    """把工具返回的画面按验证过的格式发给模型：多张图加一句话（从旧到新）。"""
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}
        for data, mime in images
    ]
    count = len(images)
    order = "（从旧到新）" if count > 1 else ""
    content.append({"type": "text", "text": f"这是工具返回的 {count} 张画面{order}，请结合它们回答用户的问题。"})
    return {"role": "user", "content": content}


class ChatMonitor(AsrMonitor):
    """说完一句 → 识别 → 发给大模型 → 回复边收边打印，接了语音合成（speaker）就同时说出来。

    回复在后台线程里输出。从话发给大模型起，到它的声音放完，speaking 都是 True，
    收音的那一侧据此把这段时间的声音丢掉：用户这时说的话听不到。先不做插话打断。
    接了唤醒词（wake_word）时，每句话里唤醒词之前的部分不算，只把后面的拿去问大模型。
    接了工具（tools）时，模型可以自己决定调用（比如先拍照再回答），工具轮次的经过只上屏，不进语音。
    认出了人脸（greeting）时，主动打一声招呼，不经大模型。
    接了长期记忆（memory）时，每轮注入说话人的画像和最近记忆。
    """

    def __init__(
        self,
        recognizer,
        model: ChatModel,
        dialogue: Dialogue,
        sample_rate: int,
        min_speech_ms: int = 250,
        save_dir=None,
        speaker: Speaker | None = None,
        wake_word: str | None = None,
        tools: "Toolbox | None" = None,
        greeting: str | None = None,
        memory: "MemoryView | None" = None,
        out: TextIO | None = None,
    ):
        super().__init__(recognizer, sample_rate, min_speech_ms, save_dir, out)
        self._model = model
        self._dialogue = dialogue
        self._speaker = speaker
        self._wake_word = wake_word
        self._tools = tools
        self._greeting = greeting  # 招呼语的模板，{name} 会被替换成人名
        self._memory = memory  # 长期记忆的只读视图：每轮注入说话人的画像和最近记忆
        self._reply: _Reply | None = None
        self._reply_line_open = False  # 回复的文字后面还没换行：它要到下一句话才收尾

    @property
    def speaking(self) -> bool:
        """助手在忙：在等大模型回答，或者在说话。"""
        reply = self._reply
        return (reply is not None and not reply.done) or (self._speaker is not None and self._speaker.speaking)

    def on_wake(self, keyword: str) -> None:
        self._end_reply_line()
        self._write(f"{self.elapsed:8.2f}s  唤醒（{keyword}）\n")

    def on_sleep(self) -> None:
        self._end_reply_line()
        self._write(f"{self.elapsed:8.2f}s  回到待机\n")

    def greet(self, name: str) -> None:
        """认出人了，主动打一声招呼。不经大模型；它在忙时 PresenceWatcher 不会调这个。"""
        greeting = self._greeting.replace("{name}", name)
        self._end_reply_line()
        self._write(f"{self.elapsed:8.2f}s  助手：{greeting}\n")
        if self._speaker is not None:
            self._speaker.say(greeting)
            self._speaker.reply_finished()

    def interrupt(self) -> None:
        """唤醒词打断：立刻闭嘴、应一声"我在"、恢复收音。

        还在生成的回复直接丢掉（不取消那条请求——硬关会把等它的线程卡死，让它自己跑完自己消失）；
        已经生成完、只剩声音在放的，文字照常记进历史。
        """
        reply = self._reply
        done = reply is not None and reply.done
        if self._speaker is not None:
            self._speaker.stop()  # 立刻闭嘴
        if done:
            self._settle_reply()  # 声音已被上面停掉，这里立即返回；文字照常记进历史
            self._write(f"{self.elapsed:8.2f}s  （被唤醒打断，剩下没说）\n")
        else:
            self._end_reply_line()
            self._write(f"{self.elapsed:8.2f}s  （唤醒打断）\n")
            if reply is not None:
                self._dialogue.answer(None)  # 这轮作废，不记进历史
            self._abandon_reply()
        self._write(f"{self.elapsed:8.2f}s  助手：{ACKNOWLEDGEMENT}\n")
        if self._speaker is not None:
            self._speaker.say(ACKNOWLEDGEMENT)  # 应一声：打断生效了，我在听
            self._speaker.reply_finished()

    def _end_reply_line(self) -> None:
        """上一条回复的文字后面还没换行（要到下一句话才收尾）：先换行，别把这一行接在回复后面。"""
        if self._reply_line_open:
            self._reply_line_open = False
            self._write("\n")

    def on_event(self, event: SegmentEvent) -> None:
        if isinstance(event, SpeechStarted):
            return  # 对话时不打印"开始"，免得把正在输出的回复冲断
        self._settle_reply()
        super().on_event(event)  # 识别、打印"你：……"、存档
        text = self.transcripts[-1]
        if not text:
            return
        command = command_after_wake(text, self._wake_word) if self._wake_word else text
        if command:
            context = self._memory.context_text() if self._memory is not None else None
            self._start_reply(command, context)
        else:
            self._acknowledge_wake()

    def describe(self, event: SpeechEnded) -> str:
        text = self.transcribe(event)
        if text is None:
            return f"{event.end:8.2f}s  （有声只有 {1000 * event.speech_seconds:.0f} 毫秒，太短，不识别）"
        return f"{event.end:8.2f}s  你：{text or '（没识别出内容）'}"

    def finish(self, interrupted: bool = False) -> None:
        if interrupted:
            self._abandon_reply()
        else:
            self._settle_reply()
        super().finish(interrupted)

    def _start_reply(self, text: str, context: str | None = None) -> None:
        self._write(f"{self.elapsed:8.2f}s  助手：")
        self._reply_line_open = True
        self._reply = _Reply(self._model, self._dialogue.ask(text, context=context), self._write, self._speaker, self._tools)
        self._reply.start()

    def _acknowledge_wake(self) -> None:
        """只叫了它一声：应一声，不劳烦大模型，也不记进对话历史。"""
        self._write(f"{self.elapsed:8.2f}s  助手：{ACKNOWLEDGEMENT}\n")
        if self._speaker is not None:
            self._speaker.say(ACKNOWLEDGEMENT)
            self._speaker.reply_finished()

    def _settle_reply(self) -> None:
        """等正在进行的那条回复结束（文字和声音都放完），记进对话历史。"""
        reply = self._reply  # 收完尾才清掉：等待途中被 Ctrl+C 打断的话，还能接着放弃它
        if reply is None:
            return
        text = reply.settle()
        self._reply = None
        self._dialogue.answer(None if reply.error else text)
        if self._reply_line_open and text:  # 回到待机时已经换过行的，不再换
            self._write("\n")
        self._reply_line_open = False
        if reply.error:
            self._write(f"（回复出错：{reply.error}）\n")
        elif not text:
            self._write("（没有回复内容）\n")
        if self._speaker is not None:
            self._speaker.wait()  # 等它把这条回复说完再往下走。放在最后：这途中被打断也不留尾巴

    def _abandon_reply(self) -> None:
        """要退出了（Ctrl+C）：停掉声音，不等大模型那条线程。"""
        if self._speaker is not None:
            self._speaker.stop()
        reply, self._reply = self._reply, None
        self._reply_line_open = False
        if reply is not None:
            reply.abandon()

    def _write(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()
