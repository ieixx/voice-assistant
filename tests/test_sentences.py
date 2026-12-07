"""按句切分的测试：大模型的回复是流式到来的，要尽早凑出可以念的句子。"""

from voice_assistant.tts.sentences import SentenceSplitter, clean_for_speech


def split(text: str, max_chars: int = 18) -> list[str]:
    splitter = SentenceSplitter(max_chars)
    return list(splitter.feed(text)) + list(splitter.flush())


def test_sentences_end_at_full_stops():
    assert split("今天天气晴朗。适合出门！是吗？好的；嗯\n") == ["今天天气晴朗。", "适合出门！", "是吗？", "好的；", "嗯"]


def test_long_sentences_are_cut_at_a_comma_once_enough_text_has_arrived():
    assert split("今天天气晴朗，适合出门走走，记得带上水，中午太阳会比较晒。") == [
        "今天天气晴朗，适合出门走走，记得带上水，",
        "中午太阳会比较晒。",
    ]
    # 短句子不拆：逗号来得早就不算长
    assert split("今天天气晴朗，适合出门走走。") == ["今天天气晴朗，适合出门走走。"]


def test_splitting_does_not_depend_on_how_the_text_arrives():
    text = "**要点**：第一，声音要快；第二，要听得清。\n1. 先测延迟\n2. 再挑音色\n"

    one_by_one = []
    splitter = SentenceSplitter()
    for char in text:
        one_by_one += list(splitter.feed(char))
    one_by_one += list(splitter.flush())

    assert one_by_one == split(text) == ["要点：第一，声音要快；", "第二，要听得清。", "先测延迟", "再挑音色"]


def test_numbers_are_not_split():
    assert split("圆周率是 3.14，大约 1,000 人。") == ["圆周率是 3.14，大约 1,000 人。"]
    assert split("现在用的是 2.0") == ["现在用的是 2.0"]  # 没有句号，最后一起给


def test_the_remainder_is_spoken_when_the_text_ends():
    assert split("好的，没有句号") == ["好的，没有句号"]


def test_a_sentence_without_any_punctuation_is_cut_hard():
    text = "这是一句完全没有任何标点符号的特别长的话" * 2  # 40 个字
    pieces = split(text)
    assert len(pieces) == 2 and len(pieces[0]) == 18


def test_nothing_speakable_means_no_sentence():
    assert split("。\n\n……") == []
    assert clean_for_speech("- [ ] ") == ""


def test_markdown_is_not_spoken():
    assert clean_for_speech("## **标题**\n\n- `代码` 和 *强调*") == "标题代码和强调"
    assert clean_for_speech("Hello, **world**!") == "Hello, world!"  # 英文之间的空格留着
    assert clean_for_speech("你好，  世界。") == "你好，世界。"  # 中文字之间不留空隙
