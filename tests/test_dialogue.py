from voice_assistant.llm.dialogue import DEFAULT_SYSTEM_PROMPT, Dialogue, now_text


def contents(messages: list[dict]) -> list[str]:
    return [message["content"] for message in messages]


def test_history_keeps_only_the_last_turns():
    dialogue = Dialogue(max_turns=2)
    for i in range(3):
        dialogue.ask(f"问题{i}", now="t0")
        dialogue.answer(f"回答{i}")

    messages = dialogue.ask("新问题", now="t1")

    assert contents(messages) == [messages[0]["content"], "问题1", "回答1", "问题2", "回答2", "新问题"]


def test_turns_are_sent_as_user_and_assistant_messages_in_order():
    dialogue = Dialogue()
    dialogue.ask("你好", now="t")
    dialogue.answer("你好，有什么可以帮你？")

    messages = dialogue.ask("几点了", now="t")

    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]


def test_a_turn_that_never_got_an_answer_is_dropped():
    dialogue = Dialogue()
    dialogue.ask("出错了的一轮", now="t")
    dialogue.answer(None)

    assert contents(dialogue.ask("下一句", now="t"))[1:] == ["下一句"]


def test_system_message_has_the_prompt_and_the_current_time():
    system = Dialogue().ask("几点了")[0]

    assert system["role"] == "system"
    assert system["content"].startswith(DEFAULT_SYSTEM_PROMPT)
    assert f"现在的时间是：{now_text()}。" in system["content"]


def test_system_prompt_can_be_overridden():
    assert Dialogue("你是一只猫娘。").ask("喵", now="t")[0]["content"].startswith("你是一只猫娘。")


def test_ask_injects_the_memory_context_into_the_system_message():
    messages = Dialogue().ask("明天呢", now="t", context="[长期记忆]\n对话对象：李威")

    assert messages[0]["content"].startswith(DEFAULT_SYSTEM_PROMPT)
    assert "[长期记忆]\n对话对象：李威" in messages[0]["content"]


def test_ask_without_context_has_no_memory_block():
    messages = Dialogue().ask("明天呢", now="t")

    assert "[长期记忆]" not in messages[0]["content"]
