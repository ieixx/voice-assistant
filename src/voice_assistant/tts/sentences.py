"""把流式到来的文字切成一句一句，好让语音合成尽早开口。"""

import re
from collections.abc import Iterator

# 读到这些符号，一句话就算完整了
_ENDINGS = "。！？；!?;\n"
# 句子太长时，在这些停顿处先切一刀
_PAUSES = "，,、：:"

# 不念出来的东西：Markdown 符号、列表序号
_MARKS = re.compile(r"[*`#]+")
_LIST_MARKER = re.compile(r"(?m)^\s*(?:[-•·]\s+|\*\s+|\d+[.、)]\s+)")
# 中文和中文标点之间夹的空白（模型有时会在 markdown 两侧留下）
CJK = r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]"
_CJK_GAP = re.compile(rf"(?<={CJK})\s+(?={CJK})")
_WHITESPACE = re.compile(r"\s+")
_SPEAKABLE = re.compile(r"\w")


def clean_for_speech(text: str) -> str:
    """去掉不念的东西，压掉多余的空白；没什么可念的就返回空串。"""
    text = _MARKS.sub("", _LIST_MARKER.sub("", text))
    text = _CJK_GAP.sub("", text)
    text = _WHITESPACE.sub(" ", text).strip()
    return text if _SPEAKABLE.search(text) else ""


def _inside_number(text: str, index: int) -> bool:
    """第 index 个字符是不是数字的一部分：千位分隔的逗号。后面的数字还没到时先当作是，等下一批文字。"""
    before = text[index - 1 : index]
    after = text[index + 1 : index + 2]
    return before.isdigit() and (after.isdigit() or after == "")


class SentenceSplitter:
    """喂进陆续到来的文字，它吐出已经完整、可以直接念的句子。"""

    def __init__(self, max_chars: int = 18):
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, text: str) -> Iterator[str]:
        self._buffer += text
        while (sentence := self._take()) is not None:
            if sentence:
                yield sentence

    def flush(self) -> Iterator[str]:
        """文字给完了：剩下的半句没有句号，也当成一句。"""
        rest, self._buffer = clean_for_speech(self._buffer), ""
        if rest:
            yield rest

    def _take(self) -> str | None:
        """取走缓冲区开头第一句完整的；还不完整就返回 None。"""
        buffer = self._buffer
        cut = None
        for index, char in enumerate(buffer):
            # 数字后面的点是小数点、"2.0" 的版本号或者列表序号，都不是句号
            if char in _ENDINGS and not (char == "." and buffer[index - 1 : index].isdigit()):
                cut = index + 1
                break
            if char in _PAUSES and index + 1 >= self.max_chars and not _inside_number(buffer, index):
                cut = index + 1  # 到这个逗号已经够长了，先说这一段
                break
        if cut is None and len(buffer) >= 2 * self.max_chars:
            cut = self.max_chars  # 这么长一个标点都没有：硬切
        if cut is None:
            return None
        sentence, self._buffer = buffer[:cut], buffer[cut:]
        return clean_for_speech(sentence)
