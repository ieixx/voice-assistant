"""对话历史：系统提示 + 最近几轮，每轮是"用户一句 + 助手一句"。"""

from collections import deque
from datetime import datetime

_WEEKDAYS = "一二三四五六日"

DEFAULT_SYSTEM_PROMPT = (
    "你是一个语音助手，通过语音和用户交流。"
    "默认用中文回答；回答要口语化、直接，默认只说 1 到 3 句话，用户明确要求详细解释时才说更长。"
    "不要使用表情符号。"
)


def now_text() -> str:
    now = datetime.now()
    return f"{now:%Y-%m-%d %H:%M} 星期{_WEEKDAYS[now.weekday()]}"


class Dialogue:
    def __init__(self, system_prompt: str = DEFAULT_SYSTEM_PROMPT, max_turns: int = 5):
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._turns: deque[list[dict]] = deque(maxlen=max_turns)
        self._pending: dict | None = None  # 用户刚说的那句，等助手回复

    def ask(self, text: str, now: str | None = None, context: str | None = None) -> list[dict]:
        """记下用户这句话，返回要发给模型的完整消息。context 是本轮要注入的记忆上下文。"""
        self._pending = {"role": "user", "content": text}
        system = f"{self._system_prompt}\n现在的时间是：{now if now is not None else now_text()}。"
        if context:
            system += f"\n{context}"
        return [{"role": "system", "content": system}, *(message for turn in self._turns for message in turn), self._pending]

    def answer(self, text: str | None) -> None:
        """记下助手对上一句的回复；传 None 表示这轮没成功，整轮丢掉。"""
        if text is not None and self._pending is not None:
            self._turns.append([self._pending, {"role": "assistant", "content": text}])
        self._pending = None
