"""长期记忆与用户画像：JSON 是事实来源，向量只做检索索引。

写入只发生在 memory MCP server（模型通过工具写，原子落盘，进程内加锁）；
主进程只读——每轮对话注入"当前对话的人 + 画像 + 最近记忆"，不加载向量模型。
向量化可缺省：没下载嵌入模型时照常存取，检索退化为"关键词 + 时间"。
"""

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_DIR_NAME = "text-embedding"
EMBEDDING_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
DEFAULT_PERSON = "默认"  # 在场识别不出时，记忆和画像都归到这个名字下
MEMORIES_LIMIT = 500  # 记忆条数上限：满了淘汰最旧的
SEARCH_TOP_K = 5
RECENT_INJECT = 3  # 每轮自动注入最近几条记忆
RECENCY_DAYS = 30.0  # 这么新的记忆给时间加分，更老的只按相似度排
RECENCY_BOOST = 0.1


class MemoryError(RuntimeError):
    """记忆模型没下载、内容为空等。"""


class Embedder(Protocol):
    """文本 → 归一化向量。"""

    def embed(self, texts: list[str]) -> np.ndarray: ...


class BgeEmbedder:
    """bge-small-zh-v1.5 的 ONNX 推理：CLS 池化 + 归一化。会话懒加载，只建一次。"""

    def __init__(self, model_dir: Path):
        self._dir = Path(model_dir)
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None

    def _ensure(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            model_path = self._dir / EMBEDDING_FILE
            tokenizer_path = self._dir / TOKENIZER_FILE
            if not model_path.exists() or not tokenizer_path.exists():
                raise MemoryError(f"找不到文本嵌入模型 {self._dir}：先运行 uv run va models download {MODEL_DIR_NAME}")
            import onnxruntime
            import tokenizers

            self._tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
            self._tokenizer.enable_truncation(max_length=512)
            self._tokenizer.enable_padding()  # 按批内最长补齐，attention_mask 自动生成
            self._session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self._input_names = {item.name for item in self._session.get_inputs()}

    def embed(self, texts: list[str]) -> np.ndarray:
        self._ensure()
        encoded = self._tokenizer.encode_batch(texts)
        ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
        mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        feed = {name: value for name, value in feed.items() if name in self._input_names}
        with self._lock:
            output = self._session.run(None, feed)[0]  # [n, 序列长, 隐层]
        embedding = output[:, 0]  # bge 用 CLS 向量
        norm = np.linalg.norm(embedding, axis=1, keepdims=True)
        return (embedding / np.clip(norm, 1e-12, None)).astype(np.float32)


def make_embedder(model_dir: Path, semantic: bool = True) -> Embedder | None:
    """按配置造嵌入器；关了语义检索或模型没下载时返回 None（检索退化，不影响存取）。"""
    if not semantic:
        return None
    model_path = Path(model_dir) / EMBEDDING_FILE
    tokenizer_path = Path(model_dir) / TOKENIZER_FILE
    if not model_path.exists() or not tokenizer_path.exists():
        return None
    return BgeEmbedder(Path(model_dir))


class MemoryStore:
    """长期记忆与画像的存储。写入方（server）持锁 + 原子替换；只读方随便读。"""

    def __init__(self, root: Path, embedder: Embedder | None = None):
        self._root = Path(root)
        self._embedder = embedder
        self._lock = threading.Lock()
        self._profiles_path = self._root / "profiles.json"
        self._memories_path = self._root / "memories.json"
        self._index_path = self._root / "index.npz"

    # ---- 画像：条目化的稳定事实，每轮全文注入 ----

    def get_profile(self, person: str) -> dict[str, str]:
        return dict(self._load_profiles().get(person, {}).get("entries", {}))

    def set_profile_entry(self, person: str, key: str, value: str) -> str:
        """设置一条画像条目，返回给人看的确认文字。"""
        key, value = key.strip(), value.strip()
        if not key or not value:
            return "画像的条目和内容都不能为空。"
        with self._lock:
            data = self._load_profiles()
            profile = data.setdefault(person, {"entries": {}, "updated": ""})
            replaced = profile["entries"].get(key)
            profile["entries"][key] = value
            profile["updated"] = datetime.now().isoformat(timespec="seconds")
            self._save_profiles(data)
        if replaced is not None:
            return f"已更新 {person} 的「{key}」：{replaced} → {value}"
        return f"已记住 {person} 的「{key}」：{value}"

    def remove_profile_entry(self, person: str, key: str) -> str:
        with self._lock:
            data = self._load_profiles()
            profile = data.get(person)
            if profile is None or key not in profile["entries"]:
                return f"{person} 的画像里没有「{key}」这一条。"
            removed = profile["entries"].pop(key)
            profile["updated"] = datetime.now().isoformat(timespec="seconds")
            self._save_profiles(data)
        return f"已删除 {person} 的「{key}」（原：{removed}）"

    # ---- 长期记忆：谁、何时、什么事 ----

    def add_memory(self, person: str, text: str) -> dict:
        text = text.strip()
        if not text:
            raise MemoryError("要记的内容是空的")
        entry = {
            "id": f"m-{datetime.now():%Y%m%d-%H%M%S}-{os.urandom(2).hex()}",
            "person": person,
            "text": text,
            "time": datetime.now().isoformat(timespec="microseconds"),
        }
        with self._lock:
            items = self._load_memories()
            items.append(entry)
            if len(items) > MEMORIES_LIMIT:  # 满了淘汰最旧的
                items = items[-MEMORIES_LIMIT:]
            self._save_memories(items)
            if self._embedder is not None:
                index = self._load_index()
                index[entry["id"]] = self._embedder.embed([text])[0]
                self._save_index(index)
        return entry

    def recent(self, person: str, n: int = RECENT_INJECT) -> list[dict]:
        items = [m for m in self._load_memories() if m["person"] == person]
        items.sort(key=lambda m: m["time"], reverse=True)
        return items[:n]

    def forget(self, person: str, memory_id: str) -> str | None:
        with self._lock:
            items = self._load_memories()
            hit = next((m for m in items if m["id"] == memory_id and m["person"] == person), None)
            if hit is None:
                return None
            self._save_memories([m for m in items if m["id"] != memory_id])
            index = self._load_index()
            index.pop(memory_id, None)
            self._save_index(index)
        return hit["text"]

    def search(self, person: str, query: str, top_k: int = SEARCH_TOP_K) -> list[tuple[dict, float]]:
        """检索这个人的记忆，最相关的在前。没嵌入模型时退化为关键词 + 时间。"""
        query = query.strip()
        items = [m for m in self._load_memories() if m["person"] == person]
        if not items or not query:
            return []
        if self._embedder is None:
            return self._keyword_search(items, query, top_k)
        index = self._load_index()
        missing = [m for m in items if m["id"] not in index]
        if missing:  # 之前语义关闭时存的、或索引丢了：补算向量
            vectors = self._embedder.embed([m["text"] for m in missing])
            for m, vector in zip(missing, vectors):
                index[m["id"]] = vector
            self._save_index(index)
        query_vector = self._embedder.embed([query])[0]
        scored = []
        for m in items:
            vector = index.get(m["id"])
            if vector is None:
                continue
            score = float(np.dot(query_vector, vector)) + RECENCY_BOOST * max(0.0, 1.0 - self._age_days(m["time"]) / RECENCY_DAYS)
            scored.append((m, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def _keyword_search(self, items: list[dict], query: str, top_k: int) -> list[tuple[dict, float]]:
        words = [w for w in query.split() if w] + ([query] if len(query) <= 8 else [])
        scored = []
        for m in items:
            score = sum(1 for w in words if w in m["text"])
            if score:
                scored.append((m, float(score)))
        scored.sort(key=lambda pair: (pair[1], pair[0]["time"]), reverse=True)
        return scored[:top_k]

    @staticmethod
    def _age_days(time_str: str) -> float:
        try:
            age = datetime.now() - datetime.fromisoformat(time_str)
        except ValueError:
            return RECENCY_DAYS
        return max(0.0, age.total_seconds() / 86400)

    # ---- 底层：读带备份、写带原子替换 ----

    def _load_profiles(self) -> dict[str, dict]:
        data = self._load_json(self._profiles_path)
        return data if isinstance(data, dict) else {}

    def _save_profiles(self, data: dict) -> None:
        self._save_json(self._profiles_path, data)

    def _load_memories(self) -> list[dict]:
        data = self._load_json(self._memories_path)
        return data if isinstance(data, list) else []

    def _save_memories(self, items: list[dict]) -> None:
        self._save_json(self._memories_path, items)

    def _load_json(self, path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as e:
            backup = path.with_name(path.name + f".bak-{int(time.time())}")
            try:
                path.rename(backup)
                print(f"[memory] {path.name} 读不出来（{e}），已留档到 {backup.name}，从头开始", flush=True)
            except OSError:
                pass
            return None

    def _save_json(self, path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    # ---- 向量索引：id → 向量。丢了可以按 JSON 重建，不算丢数据 ----

    def _load_index(self) -> dict[str, np.ndarray]:
        try:
            data = np.load(self._index_path)
            return {str(i): v for i, v in zip(data["ids"], data["vectors"])}
        except (OSError, ValueError, KeyError):
            return {}

    def _save_index(self, mapping: dict[str, np.ndarray]) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        ids = list(mapping)
        vectors = np.stack([np.asarray(mapping[i], dtype=np.float32).ravel() for i in ids]) if ids else np.zeros((0, 1), dtype=np.float32)
        np.savez(self._index_path, ids=np.array(ids), vectors=vectors)


class MemoryView:
    """主进程的只读记忆视图：每轮对话取说话人 + 拼注入文本（不加载向量模型）。"""

    def __init__(self, root: Path, presence_path: Path, stale_seconds: float = 6.0):
        self._store = MemoryStore(root)
        self._presence_path = Path(presence_path)
        self._stale = stale_seconds

    def current_person(self) -> str:
        """现在在和谁对话：摄像头认出的在场者；认不出就归到「默认」。"""
        from voice_assistant.face import read_presence

        return read_presence(self._presence_path, stale_seconds=self._stale) or DEFAULT_PERSON

    def context_text(self) -> str | None:
        """这轮对话要注入系统提示的记忆上下文；没有画像也没有记忆时返回 None。"""
        person = self.current_person()
        profile = self._store.get_profile(person)
        recent = self._store.recent(person, RECENT_INJECT)
        if not profile and not recent:
            return None
        lines = ["[长期记忆]"]
        lines.append(f"对话对象：{person}（摄像头认出的在场者）")
        if profile:
            lines.append("已知信息：" + "；".join(f"{key} {value}" for key, value in profile.items()))
        if recent:
            lines.append("最近记忆：")
            lines += [f"- {m['time'][5:16].replace('T', ' ')} {m['text']}" for m in recent]
        return "\n".join(lines)
