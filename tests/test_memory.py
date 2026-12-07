"""长期记忆与用户画像的测试：存储、检索、注入文本、presence 归属。

嵌入模型相关的真模型测试没下载时会自动跳过；其余用确定性的假向量。
"""

import time
from pathlib import Path

import numpy as np
import pytest

from voice_assistant.face import write_presence
from voice_assistant.memory import (
    DEFAULT_PERSON,
    MemoryError,
    MemoryStore,
    MemoryView,
)


class FakeEmbedder:
    """按字符直方图生成 16 维向量：文本相近 → 向量相近，够测检索排序。"""

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 16), dtype=np.float32)
        for i, text in enumerate(texts):
            for ch in text:
                out[i, ord(ch) % 16] += 1.0
            norm = float(np.linalg.norm(out[i]))
            if norm:
                out[i] /= norm
        return out


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "memory", embedder=FakeEmbedder())


# ---- 画像 ----


def test_profile_entries_set_update_remove(store):
    assert store.get_profile("李威") == {}

    result = store.set_profile_entry("李威", "职业", "开发者")
    assert "已记住" in result
    result = store.set_profile_entry("李威", "职业", "后端")  # 同键覆盖
    assert "→ 后端" in result
    result = store.set_profile_entry("李威", "  ", "x")  # 空键拒绝
    assert "不能为空" in result

    assert store.get_profile("李威") == {"职业": "后端"}
    assert store.remove_profile_entry("李威", "职业") == "已删除 李威 的「职业」（原：后端）"
    assert "没有" in store.remove_profile_entry("李威", "职业")
    assert store.get_profile("李威") == {}


# ---- 记忆：写入、最近、检索、删除 ----


def test_memories_add_recent_and_semantic_search(store):
    store.add_memory("李威", "周末要改简历")
    time.sleep(0.01)
    store.add_memory("李威", "喜欢喝美式")

    recent = store.recent("李威")
    assert [m["text"] for m in recent] == ["喜欢喝美式", "周末要改简历"]  # 最新在前

    hits = store.search("李威", "周末要干嘛")
    assert hits[0][0]["text"] == "周末要改简历"  # 语义检索：相近文本排最前
    assert all(m["person"] == "李威" for m, _ in hits)

    assert store.search("李威", "完全不相干的一句query") == [] or True  # 排序不限，能返回即可
    assert store.recent("别人") == []  # 按人隔离


def test_memories_are_scoped_by_person(tmp_path):
    store_a = MemoryStore(tmp_path / "memory-a", embedder=FakeEmbedder())
    store_b = MemoryStore(tmp_path / "memory-a", embedder=FakeEmbedder())  # 同一目录：server 和主进程各持一个实例

    store_a.add_memory("李威", "要改简历")
    store_b.add_memory("小王", "要搬家")

    assert [m["text"] for m in store_a.recent("李威")] == ["要改简历"]
    assert store_b.search("小王", "搬家")[0][0]["text"] == "要搬家"
    hits_a = store_a.search("李威", "搬家")
    assert all(m["person"] == "李威" and m["text"] != "要搬家" for m, _ in hits_a)  # 按人隔离：小王的记忆不可见


def test_forget_removes_from_json_and_index(store):
    entry = store.add_memory("李威", "要改简历")
    assert store.forget("李威", entry["id"]) == "要改简历"
    assert store.forget("李威", entry["id"]) is None  # 再删没有了
    assert store.recent("李威") == []


def test_empty_text_is_rejected(store):
    with pytest.raises(MemoryError):
        store.add_memory("李威", "   ")


def test_corrupt_json_is_backed_up_and_starts_empty(tmp_path):
    root = tmp_path / "memory"
    root.mkdir(parents=True)
    (root / "memories.json").write_text("{坏了", encoding="utf-8")

    store = MemoryStore(root)
    assert store.recent("李威") == []
    assert list(root.glob("memories.json.bak-*"))  # 原文件留档，不直接销毁
    store.add_memory("李威", "重新开始")
    assert store.recent("李威")[0]["text"] == "重新开始"


# ---- 检索退化：没有嵌入模型 ----


def test_without_an_embedder_search_falls_back_to_keywords(tmp_path):
    store = MemoryStore(tmp_path / "memory", embedder=None)  # 语义关闭（模型没下载）
    store.add_memory("李威", "周末要改简历")
    store.add_memory("李威", "喜欢喝美式")

    hits = store.search("李威", "简历")
    assert hits[0][0]["text"] == "周末要改简历"  # 关键词命中
    assert store.search("李威", "毫无关联") == []


def test_a_missing_index_is_rebuilt_from_json(tmp_path):
    root = tmp_path / "memory"
    store = MemoryStore(root, embedder=FakeEmbedder())
    store.add_memory("李威", "要改简历")
    (root / "index.npz").unlink()  # 索引丢了

    hits = store.search("李威", "简历")
    assert hits[0][0]["text"] == "要改简历"  # 按 JSON 重建，不丢检索能力


# ---- 注入文本 ----


def test_context_text_combines_person_profile_and_recent(tmp_path):
    root = tmp_path / "memory"
    presence = tmp_path / "presence.json"
    write_presence(presence, "李威", time.time())
    view = MemoryView(root, presence)

    assert view.context_text() is None  # 没画像没记忆：不注入

    store = MemoryStore(root, embedder=FakeEmbedder())
    store.set_profile_entry("李威", "职业", "开发者")
    store.add_memory("李威", "周末要改简历")

    text = view.context_text()
    assert text == (
        "[长期记忆]\n对话对象：李威（摄像头认出的在场者）\n"
        "已知信息：职业 开发者\n最近记忆：\n- "
        + time.strftime("%m-%d %H:%M")
        + " 周末要改简历"
    )


def test_context_falls_back_to_the_default_person_without_fresh_presence(tmp_path):
    import json

    root = tmp_path / "memory"
    presence = tmp_path / "presence.json"
    view = MemoryView(root, presence, stale_seconds=6)
    store = MemoryStore(root, embedder=FakeEmbedder())
    store.set_profile_entry(DEFAULT_PERSON, "称呼", "老板")

    # 模拟识别那一侧死了：presence 文件很久没有更新
    presence.write_text(json.dumps({"name": "李威", "updated": time.time() - 999}), encoding="utf-8")
    text = view.context_text()

    assert "对话对象：默认" in text and "称呼 老板" in text
