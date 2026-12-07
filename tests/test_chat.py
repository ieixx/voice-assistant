"""语音对话的测试：假识别器 + 假大模型，不联网。"""

import io
import threading
import time

import numpy as np
import pytest

from conftest import FakeChatModel, FakeRecognizer, FakeSpeaker, FakeToolbox, FakeToolModel, wait_until
from voice_assistant.llm import chat
from voice_assistant.llm.chat import ChatMonitor
from voice_assistant.llm.dialogue import Dialogue
from voice_assistant.mcp.client import McpError, ToolOutcome
from voice_assistant.vad.segmenter import SpeechEnded, SpeechStarted


def ended(speech_seconds: float = 1.0) -> SpeechEnded:
    return SpeechEnded(audio=np.zeros(16000, dtype=np.float32), start=1.0, end=2.0, speech_seconds=speech_seconds)


def make_chat(model: FakeChatModel, out=None, **options):
    out = out if out is not None else io.StringIO()
    monitor = ChatMonitor(FakeRecognizer(), model, Dialogue(), 16000, out=out, **options)
    return monitor, out


def test_each_utterance_is_sent_and_the_reply_streams_out():
    out = io.StringIO()
    model = FakeChatModel([("answer", "今天"), ("answer", "晴。")])
    model.let_replies_finish()
    monitor, _ = make_chat(model, out)

    monitor.on_block(0.9, 0.1, 12.5)
    monitor.on_event(SpeechStarted(at=12.6))
    monitor.on_event(ended())
    monitor.finish()

    text = out.getvalue()
    assert "你：今天天气怎么样\n" in text
    assert "   12.50s  助手：今天晴。\n" in text  # 时间戳取自最近处理的音频位置
    assert "\x1b[2K" not in text
    assert "开始" not in text  # 对话时不打印"开始"，免得冲断正在输出的回复
    assert model.requests[0][-1] == {"role": "user", "content": "今天天气怎么样"}


def test_only_what_is_said_after_the_wake_word_is_sent_to_the_model():
    model = FakeChatModel([("answer", "九点。")])
    model.let_replies_finish()
    monitor = ChatMonitor(FakeRecognizer("你好，小贝，现在几点了？"), model, Dialogue(), 16000, out=io.StringIO(), wake_word="你好小贝")

    monitor.on_event(ended())
    monitor.finish()

    assert model.requests[0][-1] == {"role": "user", "content": "现在几点了？"}  # 识别结果里夹了标点，照样对得上


def test_just_calling_its_name_gets_a_quick_reply_without_asking_the_model():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "不该被调用")])
    out = io.StringIO()
    monitor = ChatMonitor(FakeRecognizer("你好，小北。"), model, Dialogue(), 16000, out=out, speaker=speaker, wake_word="你好小贝")

    monitor.on_wake("你好小贝")
    monitor.on_event(ended())
    assert monitor.speaking  # 这一声还在放：麦克风那边继续丢掉收到的声音
    speaker.finish_playing()
    assert not monitor.speaking
    monitor.on_sleep()
    monitor.finish()

    text = out.getvalue()
    assert model.requests == []
    assert "唤醒（你好小贝）\n" in text and "助手：我在。\n" in text and "回到待机\n" in text
    assert speaker.sentences == ["我在。"] and speaker.finished_replies == 1
    assert [m["content"] for m in monitor._dialogue.ask("还有吗", now="t")][1:] == ["还有吗"]  # 这一声不记进对话历史


def test_the_model_can_take_a_photo_before_answering():
    model = FakeToolModel(
        [[("tool", "c1", "vision_take_photo", '{"detail": "near"}')], [("answer", "图里是"), ("answer", "红色的。")]]
    )
    toolbox = FakeToolbox([ToolOutcome(text="拍摄成功：1280x720。", images=[(b"jpeg-bytes", "image/jpeg")])])
    speaker = FakeSpeaker()
    out = io.StringIO()
    monitor = ChatMonitor(FakeRecognizer(), model, Dialogue(), 16000, out=out, speaker=speaker, tools=toolbox)

    monitor.on_event(ended())
    monitor.finish()

    assert toolbox.calls == [("vision_take_photo", {"detail": "near"})]
    assert len(model.requests) == 2
    assert model.tools_seen[0] == toolbox.tools and model.tools_seen[1] == toolbox.tools  # 第 2 轮还带着工具清单：模型可以接着用
    second = model.requests[1]
    assert second[2]["role"] == "assistant" and second[2]["tool_calls"][0]["function"]["name"] == "vision_take_photo"
    assert second[3] == {"role": "tool", "tool_call_id": "c1", "content": "拍摄成功：1280x720。"}
    image_parts = [part for part in second[4]["content"] if part["type"] == "image_url"]
    assert len(image_parts) == 1 and image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "请结合它们回答" in second[4]["content"][-1]["text"]
    assert speaker.sentences == ["图里是红色的。"]  # 工具轮次不出声，只有最后的正文说
    assert "（调用 vision_take_photo…）" in out.getvalue() and "图里是红色的。\n" in out.getvalue()


def test_when_the_tool_fails_the_model_is_told_and_still_answers():
    model = FakeToolModel([[("tool", "c1", "vision_take_photo", "{}")], [("answer", "我看不到，摄像头没开。")]])
    toolbox = FakeToolbox([McpError("没有叫 vision_take_photo 的工具")])
    monitor, out = make_chat(model, tools=toolbox)

    monitor.on_event(ended())
    monitor.finish()

    assert model.requests[1][3] == {"role": "tool", "tool_call_id": "c1", "content": "工具执行失败：没有叫 vision_take_photo 的工具"}
    assert "（调用 vision_take_photo…）我看不到，摄像头没开。\n" in out.getvalue()


def test_the_tool_loop_is_capped_so_the_model_cannot_spin_forever():
    tool_round = [("tool", "c1", "vision_take_photo", "{}")]
    model = FakeToolModel([tool_round, tool_round, tool_round, [("answer", "只能这样了。")]])
    toolbox = FakeToolbox([ToolOutcome(text="拍摄成功。"), ToolOutcome(text="拍摄成功。"), ToolOutcome(text="拍摄成功。")])
    monitor, out = make_chat(model, tools=toolbox)

    monitor.on_event(ended())
    monitor.finish()

    assert len(model.requests) == 4
    assert model.tools_seen == [toolbox.tools, toolbox.tools, toolbox.tools, None]  # 最后一轮不给工具：必须给出文字
    assert out.getvalue().count("（调用 vision_take_photo…）") == 3
    assert "只能这样了。\n" in out.getvalue()


def test_wake_word_interrupt_stops_the_speech_and_drops_the_turn():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "第一句。"), ("answer", "还没说完的话。")])  # 门没开：还在生成
    monitor, out = make_chat(model, speaker=speaker)

    monitor.on_event(ended())  # 第一句说完就送去合成了；第二个字之后停住
    wait_until(lambda: speaker.speaking)
    assert monitor.speaking

    started = time.perf_counter()
    monitor.interrupt()  # 唤醒词打断
    assert time.perf_counter() - started < 0.5  # 不等大模型：立刻恢复收音
    assert speaker.stops >= 1  # 长回答的声音停了
    assert "（唤醒打断）\n" in out.getvalue()

    speaker.finish_playing()  # 应的那声“我在。”放完
    assert not monitor.speaking
    assert speaker.sentences[-1] == "我在。"  # 应一声：打断生效了、在听

    model.let_replies_finish()  # 被丢的那条请求自己跑完自己消失
    time.sleep(0.05)
    assert "还没说完的话" not in out.getvalue()  # 废弃的回复不再往屏幕上写
    assert "助手：我在。\n" in out.getvalue()

    assert [m["content"] for m in monitor._dialogue.ask("下一句", now="t")][1:] == ["下一句"]  # 作废的这轮不记进历史
    monitor.finish()


def test_wake_word_interrupt_while_only_the_sound_is_playing_keeps_the_text():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "回答完毕。")])
    model.let_replies_finish()
    monitor, out = make_chat(model, speaker=speaker)

    monitor.on_event(ended())
    wait_until(lambda: speaker.finished_replies == 1)  # 文字已经说完，只剩声音在放

    monitor.interrupt()

    assert speaker.stops >= 1
    speaker.finish_playing()
    assert not monitor.speaking
    assert "（被唤醒打断，剩下没说）\n" in out.getvalue()
    assert speaker.sentences[-1] == "我在。"
    history = [m["content"] for m in monitor._dialogue.ask("下一句", now="t")][1:]
    assert history == ["今天天气怎么样", "回答完毕。", "下一句"]  # 文字照常记进历史
    monitor.finish()


def test_wake_word_interrupt_with_no_reply_just_stops_the_sound():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "不该被调用")])
    monitor, out = make_chat(model, speaker=speaker, greeting="你好呀{name}")
    monitor.greet("小江")  # 只有打招呼的声音在放

    monitor.interrupt()

    assert speaker.stops >= 1
    speaker.finish_playing()
    assert not monitor.speaking
    assert "（唤醒打断）\n" in out.getvalue() and speaker.sentences == ["你好呀小江", "我在。"]
    monitor.finish()


def test_lines_printed_while_a_reply_is_still_open_start_on_their_own_line():
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monitor, out = make_chat(model)

    monitor.on_event(ended())
    wait_until(lambda: monitor._reply.done)  # 回复的文字写完了，但这一行要到下一句话才收尾
    monitor.on_sleep()
    monitor.on_wake("你好小贝")
    monitor.finish()

    assert "助手：好的。\n" in out.getvalue() and "  回到待机\n" in out.getvalue() and "  唤醒（你好小贝）\n" in out.getvalue()
    assert "\n\n" not in out.getvalue()  # 回复后面的换行只补一次，不多出空行


def test_without_a_speaker_calling_its_name_only_prints_the_reply():
    model = FakeChatModel([("answer", "不该被调用")])
    monitor, out = make_chat(model, wake_word="你好小贝")
    monitor._recognizer = FakeRecognizer("你好小贝")

    monitor.on_event(ended())
    monitor.finish()

    assert "助手：我在。\n" in out.getvalue() and model.requests == []
    assert not monitor.speaking  # 没有声音要放：麦克风不用丢


class FakeMemoryView:
    def current_person(self) -> str:
        return "李威"

    def context_text(self) -> str:
        return "[长期记忆]\n对话对象：李威"


def test_memory_context_is_injected_into_the_system_prompt():
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monitor = ChatMonitor(FakeRecognizer(), model, Dialogue(), 16000, out=io.StringIO(), memory=FakeMemoryView())

    monitor.on_event(ended())
    monitor.finish()

    system = model.requests[0][0]
    assert system["role"] == "system" and system["content"].startswith("你是一个语音助手")
    assert "[长期记忆]\n对话对象：李威" in system["content"]


def test_a_multi_image_tool_result_reaches_the_model_in_order():
    toolbox = FakeToolbox(
        [ToolOutcome(text="最近 2 帧（从旧到新）。", images=[(b"old-jpeg", "image/jpeg"), (b"new-jpeg", "image/jpeg")])]
    )
    model = FakeToolModel([[("tool", "c1", "vision_see_recent", "{}")], [("answer", "你在挥手。")]])
    monitor, out = make_chat(model, tools=toolbox)

    monitor.on_event(ended())
    monitor.finish()

    assert toolbox.calls == [("vision_see_recent", {})]
    content = model.requests[1][4]["content"]
    image_urls = [part["image_url"]["url"] for part in content if part["type"] == "image_url"]
    assert image_urls == ["data:image/jpeg;base64,b2xkLWpwZWc=", "data:image/jpeg;base64,bmV3LWpwZWc="]  # 从旧到新
    assert "2 张画面（从旧到新）" in content[-1]["text"]
    assert "你在挥手。" in out.getvalue()


def test_tool_images_are_capped_so_the_payload_cannot_explode():
    images = [(bytes([i]), "image/jpeg") for i in range(10)]
    model = FakeToolModel([[("tool", "c1", "vision_see_recent", "{}")], [("answer", "看到了。")]])
    toolbox = FakeToolbox([ToolOutcome(text="10 帧。", images=images)])
    monitor, out = make_chat(model, tools=toolbox)

    monitor.on_event(ended())
    monitor.finish()

    content = model.requests[1][4]["content"]
    assert len([part for part in content if part["type"] == "image_url"]) == 6  # 截到上限
    assert "看到了。" in out.getvalue()


def test_greeting_speaks_without_asking_the_model():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "不该被调用")])
    monitor, out = make_chat(model, speaker=speaker, greeting="你好呀{name}，欢迎回家。")

    monitor.greet("小江")

    assert speaker.sentences == ["你好呀小江，欢迎回家。"] and model.requests == []  # 不经大模型
    assert "助手：你好呀小江，欢迎回家。\n" in out.getvalue()


def test_a_new_utterance_waits_for_the_reply_and_never_interrupts_it():
    out = io.StringIO()
    model = FakeChatModel([("answer", "第一部"), ("answer", "分")])
    monitor, _ = make_chat(model, out)

    monitor.on_event(ended())  # 第一句：回复打出第一个字后停住（假模型的门还没开）
    wait_until(lambda: "第一部" in out.getvalue())
    settled = threading.Event()
    threading.Thread(target=lambda: (monitor.on_event(ended()), settled.set()), daemon=True).start()
    time.sleep(0.05)
    assert not settled.is_set()  # 第二句在等上一条回复，不会去打断它：打断会把主线程卡住
    model.let_replies_finish()
    wait_until(settled.is_set)
    monitor.finish()

    text = out.getvalue()
    assert "（被打断）" not in text
    assert text.count("你：今天天气怎么样") == 2
    assert text.count("助手：第一部分\n") == 2
    assert {"role": "assistant", "content": "第一部分"} in model.requests[1]  # 上一条的完整回复记进了历史


def test_short_noise_is_not_sent_to_the_model():
    model = FakeChatModel([("answer", "不该被调用")])
    monitor, out = make_chat(model)

    monitor.on_event(ended(speech_seconds=0.1))
    monitor.finish()

    assert model.requests == []
    assert "太短，不识别" in out.getvalue()
    assert not monitor.speaking  # 没有回答要等：麦克风照常收音


def test_a_failing_request_is_reported_and_the_turn_is_dropped():
    model = FakeChatModel([], error="调用大模型失败：Invalid API key")
    monitor, out = make_chat(model)

    monitor.on_event(ended())
    monitor.finish()

    assert "助手：（回复出错：调用大模型失败：Invalid API key）\n" in out.getvalue()
    # 出错的这一轮不进历史，免得下一轮只剩一句没有回复的用户消息
    assert [m["content"] for m in monitor._dialogue.ask("还有吗", now="t")][1:] == ["还有吗"]
    assert not monitor.speaking


def test_reasoning_is_not_printed_as_part_of_the_answer(monkeypatch):
    monkeypatch.setattr(chat, "THINKING_NOTICE_SECONDS", 0)  # 一开始思考就提示
    out = io.StringIO()
    model = FakeChatModel([("reasoning", "让我想想"), ("answer", "答案")])
    monitor, _ = make_chat(model, out)

    monitor.on_event(ended())
    model.let_replies_finish()
    monitor.finish()

    assert "让我想想" not in out.getvalue()  # 思考过程不显示
    assert "助手：（思考中…） 答案\n" in out.getvalue()


def test_the_mic_is_dropped_as_soon_as_the_question_is_sent():
    model = FakeChatModel([("answer", "好的。"), ("answer", "。")])  # 门没开：模型还没回完
    monitor, _ = make_chat(model)

    assert not monitor.speaking
    monitor.on_event(ended())
    assert monitor.speaking  # 话刚发给大模型：从这一刻起，收到的声音就不要了
    model.let_replies_finish()
    wait_until(lambda: not monitor.speaking)


def test_the_reply_is_spoken_sentence_by_sentence():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "今天天气晴朗，"), ("answer", "适合出门。"), ("answer", "记得带伞")])
    model.let_replies_finish()
    monitor, _ = make_chat(model, speaker=speaker)

    monitor.on_event(ended())
    monitor.finish()

    assert speaker.sentences == ["今天天气晴朗，适合出门。", "记得带伞"]  # 最后那半句没有句号，也说了
    assert speaker.finished_replies == 1
    assert speaker.stops == 0


def test_speaking_lasts_until_the_sound_is_done():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monitor, _ = make_chat(model, speaker=speaker)

    assert not monitor.speaking
    monitor.on_event(ended())
    wait_until(lambda: speaker.finished_replies == 1)  # 文字已经全部交给合成了
    assert monitor.speaking  # 声音还在放：麦克风那边继续丢掉收到的声音
    speaker.finish_playing()
    assert not monitor.speaking


def test_the_next_turn_waits_for_the_sound():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "好的。"), ("answer", "再见。")])
    monitor, out = make_chat(model, speaker=speaker)

    monitor.on_event(ended())
    model.let_replies_finish()
    wait_until(lambda: speaker.finished_replies == 1)
    monitor.on_event(ended())  # 上一条的文字说完了，声音还在放：等它放完再回答这一句
    monitor.finish()

    assert speaker.waits == 2  # 两条回复各等了一次
    assert speaker.sentences == ["好的。", "再见。"] * 2  # 假模型每轮都按同一份脚本回答
    assert out.getvalue().count("助手：") == 2


def test_ctrl_c_stops_the_speech_without_interrupting_the_model():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "这是一句话。"), ("answer", "后面的")])
    monitor, out = make_chat(model, speaker=speaker)

    monitor.on_event(ended())  # 回复说出第一句之后停住（假模型的门还没开）
    wait_until(lambda: speaker.speaking)
    reply = monitor._reply
    started = time.perf_counter()
    monitor.finish(interrupted=True)  # Ctrl+C

    assert time.perf_counter() - started < 0.5
    assert speaker.stops >= 1 and not monitor.speaking
    assert reply._thread.is_alive()  # 没有去打断它：它还在等模型，进程退出时跟着一起没
    model.let_replies_finish()
    wait_until(lambda: reply.done)
    assert "被打断" not in out.getvalue()  # 退出时不留下"被打断"的尾巴
    assert speaker.stops == 1  # 它退出时也没有再多停一次声音


def test_ctrl_c_while_the_model_is_still_thinking_does_not_wait_for_it():
    model = FakeChatModel([("answer", "还没想好"), ("answer", "呢")])  # 门没开：模型还在回答
    monitor, out = make_chat(model)
    monitor.on_event(ended())
    wait_until(lambda: "还没想好" in out.getvalue())

    started = time.perf_counter()
    monitor.finish(interrupted=True)

    assert time.perf_counter() - started < 0.5
    assert not monitor.speaking and "—— 共 1 段" in out.getvalue()


def test_ctrl_c_while_waiting_for_the_sound_stops_it_and_wraps_up():
    speaker = FakeSpeaker()
    model = FakeChatModel([("answer", "好的。")])
    model.let_replies_finish()
    monitor, out = make_chat(model, speaker=speaker)
    monitor.on_event(ended())
    wait_until(lambda: speaker.finished_replies == 1)  # 文字已经说完，正在等声音放完

    def press_ctrl_c(timeout=None):
        raise KeyboardInterrupt

    speaker.wait = press_ctrl_c
    with pytest.raises(KeyboardInterrupt):
        monitor.finish()
    monitor.finish(interrupted=True)

    assert speaker.stops >= 1 and not monitor.speaking
    assert "助手：好的。\n" in out.getvalue()  # 回复这一行已经收尾了
    assert "—— 共 1 段" in out.getvalue()
