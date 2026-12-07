"""把唤醒词写成模型认得的样子：声母加带声调的韵母，比如 你好小贝 → n ǐ h ǎo x iǎo b èi。"""

import re

from pypinyin import Style, lazy_pinyin
from pypinyin.contrib.tone_convert import to_normal, to_tone


class WakeError(ValueError):
    """唤醒词写不了，或者模型不认识。"""


_HAN = re.compile(r"[\u4e00-\u9fff]+")
_PINYIN = re.compile(r"[a-z]+[1-5]")
_PUNCTUATION = "，,、。.!！?？：:；;… "
# 声母。zh ch sh 排在最前面：拆的时候长的先算
_INITIALS = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w")


def keyword_tokens(keyword: str) -> list[str]:
    """把唤醒词拆成模型用的声母和韵母。唤醒词可以写成汉字，也可以写成带声调数字的拼音（多音字被读错时用）。"""
    keyword = keyword.strip()
    if not keyword:
        raise WakeError("唤醒词不能为空")
    if _HAN.search(keyword):
        text = keyword.replace(" ", "")
        if not _HAN.fullmatch(text):
            raise WakeError(f"唤醒词「{keyword}」里有汉字以外的字符：只能写汉字，或者写带声调数字的拼音（比如 ni3 hao3）")
        return _from_hanzi(text)
    return _from_pinyin(keyword)


def command_after_wake(text: str, keyword: str) -> str:
    """一句话里唤醒词之前的不算，之后的才是要它做的事；这句话里没叫它就原样返回。

    按读音找，不看标点、声调和具体的字：识别结果常常和唤醒词对不上字，比如"你好，小贝"（中间加了标点）、"小北"（同音字）。
    """
    key = keyword.replace(" ", "")
    wanted = _readings(key) if key else []
    spoken = [(index, syllable) for index, char in enumerate(text) for syllable in _readings(char)]
    if not wanted or len(wanted) > len(spoken):
        return text
    # 从后往前找：取最后一次叫它的地方
    for start in range(len(spoken) - len(wanted), -1, -1):
        window = spoken[start : start + len(wanted)]
        if [syllable for _, syllable in window] == wanted:
            return text[window[-1][0] + 1 :].lstrip(_PUNCTUATION)
    return text


def _readings(text: str) -> list[str]:
    """汉字：每个字一个不带声调的读音。带声调数字的拼音：每个音节去掉声调。别的字符不算。"""
    if not _HAN.search(text):
        return [to_normal(syllable) for syllable in _PINYIN.findall(text)]
    return [
        syllable
        for char in text
        if _HAN.fullmatch(char)
        for syllable in lazy_pinyin(char, style=Style.NORMAL)
        if syllable != char
    ]


def _from_hanzi(text: str) -> list[str]:
    # strict=False 才是模型的写法：j q x y 后面的 ü 写成 u，y w 算声母。和官方词表逐条对过，16 条全部一致
    initials = lazy_pinyin(text, style=Style.INITIALS, strict=False)
    finals = lazy_pinyin(text, style=Style.FINALS_TONE, strict=False)
    tokens = []
    for char, initial, final in zip(text, initials, finals):
        if not initial and not final:
            raise WakeError(f"唤醒词里的「{char}」转不成拼音")
        tokens += [initial, final]
    return [token for token in tokens if token]


def _from_pinyin(text: str) -> list[str]:
    tokens = []
    for syllable in text.split():
        if not _PINYIN.fullmatch(syllable):
            raise WakeError(f"拼音「{syllable}」看不懂：要写成小写字母加声调数字，比如 bei4")
        marked = to_tone(syllable)
        initial = next((candidate for candidate in _INITIALS if marked.startswith(candidate)), "")
        tokens += [initial, marked[len(initial) :]]
    return [token for token in tokens if token]
