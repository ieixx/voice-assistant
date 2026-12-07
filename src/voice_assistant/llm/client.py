"""智谱 GLM 的对话接口（OpenAI 兼容）。"""

import os
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import openai
from openai import OpenAI

from voice_assistant.config import LlmConfig
from voice_assistant.mcp.client import ToolCall

API_KEY_ENV = "ZHIPU_API_KEY"


class LlmError(RuntimeError):
    """大模型调用不了。"""


class Delta(NamedTuple):
    kind: str  # "answer" 是回复正文，"reasoning" 是思考过程
    text: str


class ReplyStream:
    """一次流式回复：deltas() 逐段取内容，close() 提前终止。

    模型要调工具时，tool_calls 在流式里是分片送来的，收完这一轮才拼得完整。
    """

    def __init__(self, raw, note: str = ""):
        self._raw = raw
        self.note = note  # 需要让用户知道的情况，比如"这个模型不支持关闭思考"
        self.tool_calls: list[ToolCall] = []  # deltas() 取完之后才看

    def deltas(self) -> Iterator[Delta]:
        slots: dict[int, dict] = {}
        try:
            for chunk in self._raw:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                for part in getattr(delta, "tool_calls", None) or []:
                    slot = slots.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                    slot["id"] += part.id or ""
                    if part.function and part.function.name:
                        slot["name"] += part.function.name
                    if part.function and part.function.arguments:
                        slot["arguments"] += part.function.arguments
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    yield Delta("reasoning", reasoning)
                elif delta.content:
                    yield Delta("answer", delta.content)
        except openai.OpenAIError as e:
            raise LlmError(f"读取回复时出错了：{e}") from e
        finally:
            self.tool_calls = [
                ToolCall(id=slot["id"], name=slot["name"], arguments=slot["arguments"]) for _, slot in sorted(slots.items())
            ]

    def close(self) -> None:
        self._raw.close()


class ChatModel:
    def __init__(self, config: LlmConfig):
        api_key = os.environ.get(API_KEY_ENV, "").strip() or config.api_key.strip()
        if not api_key:
            raise LlmError(
                "没有配置大模型的 API Key：在 config.yaml 的 llm.api_key 里填写，或者设置环境变量 ZHIPU_API_KEY"
            )
        self._config = config
        self._client = OpenAI(api_key=api_key, base_url=config.base_url, timeout=config.timeout_seconds)
        self._thinking_cannot_be_disabled = False  # 发现这个模型不支持关闭思考之后记住

    def stream(self, messages: Sequence[dict], tools: list[dict] | None = None) -> ReplyStream:
        """发起一次流式回复；给了 tools 模型可以决定调用哪个。之后用 deltas() 取内容。"""
        request: dict = {
            "model": self._config.model,
            "messages": list(messages),
            "stream": True,
            "extra_body": self._thinking_request(),
        }
        if tools:
            request["tools"] = tools
        note = ""
        try:
            raw = self._client.chat.completions.create(**request)
        except openai.OpenAIError as e:
            if not _mentions_thinking(e):
                raise LlmError(f"调用大模型失败：{e}") from e
            # 这个模型不支持关闭思考（GLM-5.4 / 5.3 系列都这样），改成最低档思考重来
            self._thinking_cannot_be_disabled = True
            request["extra_body"] = self._thinking_request()
            try:
                raw = self._client.chat.completions.create(**request)
            except openai.OpenAIError as retry_error:
                raise LlmError(f"调用大模型失败：{retry_error}") from retry_error
            note = "这个模型不支持关闭思考，已改用最低档思考"
        return ReplyStream(raw, note)

    def _thinking_request(self) -> dict:
        """请求里和思考有关的参数。"""
        config = self._config
        if not config.thinking and not self._thinking_cannot_be_disabled:
            return {"thinking": {"type": "disabled"}}
        effort = config.reasoning_effort or ("low" if self._thinking_cannot_be_disabled else "")
        request = {"thinking": {"type": "enabled"}}
        if effort:
            request["reasoning_effort"] = effort
        return request


def _mentions_thinking(error: Exception) -> bool:
    message = str(error).lower()
    return "thinking" in message or "思考" in message
