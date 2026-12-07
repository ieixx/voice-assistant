"""把句子变成声音：一个线程负责合成，输出流负责播放，所以能边合成边放。"""

import queue
import threading
from collections.abc import Callable

from voice_assistant.tts.player import StreamPlayer


class Speaker:
    """回复的文字一句一句送进来，合成后排进播放队列。

    speaking 从开始合成一直到最后一点声音放完都是 True：这段时间麦克风听到的是助手自己，要丢掉。
    """

    def __init__(self, tts, player: StreamPlayer, on_error: Callable[[str], None] | None = None):
        self._tts = tts
        self._player = player
        self._on_error = on_error
        self._sentences: queue.Queue[tuple[int, str | None]] = queue.Queue()
        self._epoch = 0  # stop() 时加一，之前排队的句子就都作废了
        self._idle = threading.Event()
        self._idle.set()
        self._settled = threading.Event()  # 合成线程正闲着，手里没有在处理的句子
        self._settled.set()
        self._thread = threading.Thread(target=self._run, name="tts", daemon=True)
        self._thread.start()

    @property
    def speaking(self) -> bool:
        return not self._idle.is_set()

    def say(self, sentence: str) -> None:
        """送来一句完整的文字；立刻返回，合成和播放在后台进行。"""
        self._idle.clear()
        self._sentences.put((self._epoch, sentence))

    def reply_finished(self) -> None:
        """这条回复的文字给完了：剩下的放完以后才算说完。"""
        if self.speaking:
            self._sentences.put((self._epoch, None))

    def wait(self, timeout: float | None = None) -> bool:
        """等这条回复说完。"""
        return self._idle.wait(timeout)

    def stop(self) -> None:
        """立刻闭嘴：没合成的句子作废，没放完的声音丢掉。回来之后不会再有声音。"""
        self._epoch += 1
        _drain(self._sentences)
        self._player.stop()
        self._idle.set()
        # 正在合成的那一块可能还要几百毫秒，等它收尾（它回来发现轮次已经作废，会把自己开的流关掉）
        self._settled.wait(timeout=2)

    def _run(self) -> None:
        while True:
            self._settled.set()
            try:
                epoch, sentence = self._sentences.get()
                self._settled.clear()
                if sentence is None:
                    self._player.end()
                    self._player.wait()
                    self._player.close()
                    self._idle.set()
                elif epoch == self._epoch:
                    if not self._player.active:
                        self._player.begin()
                    for chunk in self._tts.chunks(sentence):
                        if epoch != self._epoch:
                            break
                        self._player.enqueue(chunk)
                    if epoch != self._epoch:
                        self._player.stop()
            except Exception as e:  # 合成或播放出错：报出来，别让这条回复一直占着"在说话"的状态
                self._player.stop()
                self._idle.set()
                if self._on_error is not None:
                    self._on_error(str(e))


def _drain(items: queue.Queue) -> None:
    while True:
        try:
            items.get_nowait()
        except queue.Empty:
            return
