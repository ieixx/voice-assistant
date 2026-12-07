"""大模型客户端的测试：用假的 OpenAI 客户端，不联网。"""

from types import SimpleNamespace

import openai
import pytest

from voice_assistant.config import LlmConfig
from voice_assistant.llm import client
from voice_assistant.llm.client import ChatModel, Delta, LlmError


def chunk(content=None, reasoning=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, reasoning_content=reasoning))])


class RequestFailure(openai.OpenAIError):
    pass


class FakeRawStream:
    def __init__(self, *chunks, fail_midway: bool = False):
        self.chunks = list(chunks)
        self.fail_midway = fail_midway
        self.closed = False

    def __iter__(self):
        for index, item in enumerate(self.chunks):
            if index == 1 and self.fail_midway:
                raise RequestFailure("connection reset")
            yield item

    def close(self):
        self.closed = True


class FakeCompletions:
    def __init__(self):
        self.requests: list[dict] = []
        self.fail_thinking_once = False
        self.fail_always: str | None = None
        self.fail_midway = False

    def create(self, **request):
        self.requests.append(request)
        if self.fail_always:
            raise RequestFailure(self.fail_always)
        if "extra_body" in request and self.fail_thinking_once:
            self.fail_thinking_once = False
            raise RequestFailure("this model does not support thinking type disabled")
        return FakeRawStream(chunk(reasoning="想一想"), chunk(content="你"), chunk(content="好"), fail_midway=self.fail_midway)


class FakeOpenAI:
    last = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.chat = SimpleNamespace(completions=FakeCompletions())
        FakeOpenAI.last = self


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.delenv(client.API_KEY_ENV, raising=False)
    FakeOpenAI.last = None
    monkeypatch.setattr(client, "OpenAI", FakeOpenAI)


def completions() -> FakeCompletions:
    """最近一次创建的假客户端收到的请求记录。"""
    return FakeOpenAI.last.chat.completions


def test_api_key_comes_from_the_environment_first(monkeypatch):
    with pytest.raises(LlmError, match="ZHIPU_API_KEY"):
        ChatModel(LlmConfig())

    ChatModel(LlmConfig(api_key="from-config"))
    assert FakeOpenAI.last.kwargs["api_key"] == "from-config"

    monkeypatch.setenv(client.API_KEY_ENV, "  from-env  ")
    ChatModel(LlmConfig(api_key="from-config"))
    assert FakeOpenAI.last.kwargs["api_key"] == "from-env"  # 环境变量优先，首尾空白去掉
    assert FakeOpenAI.last.kwargs["base_url"] == "https://open.bigmodel.cn/api/paas/v4"


def test_stream_separates_the_answer_from_the_reasoning():
    model = ChatModel(LlmConfig(api_key="k"))

    stream = model.stream([{"role": "user", "content": "你好"}])

    assert list(stream.deltas()) == [Delta("reasoning", "想一想"), Delta("answer", "你"), Delta("answer", "好")]
    request = completions().requests[0]
    assert request["model"] == "glm-5-turbo"
    assert request["stream"] is True
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}


def test_thinking_is_left_on_when_configured():
    ChatModel(LlmConfig(api_key="k", thinking=True)).stream([])

    assert completions().requests[0]["extra_body"] == {"thinking": {"type": "enabled"}}  # 没指定深度就不传


def test_reasoning_effort_is_sent_when_configured():
    ChatModel(LlmConfig(api_key="k", thinking=True, reasoning_effort="high")).stream([])

    assert completions().requests[0]["extra_body"] == {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}


def test_a_model_that_cannot_disable_thinking_is_retried_with_light_thinking():
    model = ChatModel(LlmConfig(api_key="k"))
    completions().fail_thinking_once = True

    stream = model.stream([])

    assert "已改用最低档思考" in stream.note
    model.stream([])  # 之后知道这个模型不支持，不再先发一次注定失败的请求
    assert [request["extra_body"] for request in completions().requests] == [
        {"thinking": {"type": "disabled"}},
        {"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
        {"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
    ]


def test_a_configured_effort_is_kept_when_thinking_cannot_be_disabled():
    model = ChatModel(LlmConfig(api_key="k", reasoning_effort="high"))
    completions().fail_thinking_once = True

    model.stream([])

    assert completions().requests[1]["extra_body"] == {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}


def test_other_request_failures_are_reported():
    model = ChatModel(LlmConfig(api_key="k"))
    completions().fail_always = "Invalid API key"

    with pytest.raises(LlmError, match="Invalid API key"):
        model.stream([])


def test_errors_while_reading_the_stream_are_reported():
    model = ChatModel(LlmConfig(api_key="k"))
    completions().fail_midway = True

    with pytest.raises(LlmError, match="读取回复时出错了"):
        list(model.stream([]).deltas())
