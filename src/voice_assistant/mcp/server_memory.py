"""长期记忆与用户画像的 MCP server：模型通过工具存取 var/memory/。

当前说话人从 presence.json 读（人脸那边每秒更新），认不出就归到「默认」。
只走 stdio：stdout 是 MCP 协议专用，日志和报错都往 stderr 写。
"""

import os
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent

from voice_assistant.face import read_presence
from voice_assistant.memory import MemoryStore, make_embedder

_VAR_DIR = Path(os.environ.get("VA_VAR_DIR", "var"))
_MODELS_DIR = Path(os.environ.get("VA_MODELS_DIR", "models"))
_SEMANTIC = os.environ.get("VA_MEMORY_SEMANTIC", "1") not in ("0", "false", "False")

mcp = MCPServer("memory")

_embedder = make_embedder(_MODELS_DIR / "text-embedding", semantic=_SEMANTIC)
store = MemoryStore(_VAR_DIR / "memory", embedder=_embedder)


def _speaker() -> str:
    return read_presence(_VAR_DIR / "presence.json", stale_seconds=6.0) or "默认"


@mcp.tool()
def remember(text: str) -> str:
    """长期记住一条信息：用户的偏好、计划、重要的事实。

    用户说"记住…"，或透露长期有效的个人信息（职业、在学什么、喜欢/讨厌什么）时调用。
    """
    entry = store.add_memory(_speaker(), text)
    stamp = entry["time"][5:16].replace("T", " ")
    return f"已记住（{entry['person']}，{stamp}）：{text}"


@mcp.tool()
def search_memory(query: str) -> str:
    """检索当前对话者的长期记忆。用户提到过去的事、用"上次 / 之前 / 我说过的"这类含糊指代时调用。"""
    hits = store.search(_speaker(), query)
    if not hits:
        return "没有找到相关的长期记忆。"
    return "\n".join(f"- [{m['time'][5:16].replace('T', ' ')}] {m['text']}（id: {m['id']}）" for m, _score in hits)


@mcp.tool()
def forget(memory_id: str) -> str:
    """删除一条长期记忆，id 来自 search_memory 的返回。用户明确要求删除或更正某条记忆时调用。"""
    removed = store.forget(_speaker(), memory_id)
    if removed is None:
        return f"没有找到 id 为 {memory_id} 的记忆：先用 search_memory 查一下。"
    return f"已删除记忆：{removed}"


@mcp.tool()
def update_profile(key: str, value: str) -> str:
    """更新当前对话者的画像条目：稳定的个人信息（称呼、职业、在学什么、偏好等）。

    用户纠正或透露这类信息时调用，比如"我在学日语""别叫我全名"。
    """
    return store.set_profile_entry(_speaker(), key, value)


@mcp.tool()
def remove_profile(key: str) -> str:
    """删除画像里的一个条目。用户说"别再记我的职业了"这类话时调用。"""
    return store.remove_profile_entry(_speaker(), key)


@mcp.tool()
def get_profile() -> str:
    """看当前对话者的完整画像条目。需要确认记过什么的时候调用。"""
    person = _speaker()
    profile = store.get_profile(person)
    if not profile:
        return f"{person} 的画像还是空的。"
    return "\n".join(f"- {key}：{value}" for key, value in profile.items())


if __name__ == "__main__":
    mode = "语义检索开" if _embedder is not None else "语义检索关（模型未下载或已关闭）"
    print(f"记忆服务就绪（{mode}）", file=sys.stderr, flush=True)
    mcp.run("stdio")
