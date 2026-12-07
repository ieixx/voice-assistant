"""MCP 客户端：拉起工具 server（stdio），把工具清单转成大模型要的格式，替模型执行调用。

MCP 的接口是异步的，对话这边是同步的多线程，所以在这里单开一个线程跑事件循环，
对外的 Toolbox 是同步接口。server 起不来或连不上都不挡路：记下原因，照常继续。
"""

import asyncio
import base64
import sys
import threading
from typing import NamedTuple

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import ImageContent, TextContent

from voice_assistant.config import McpConfig, McpServerConfig

# 一次工具调用最多等多久；拍照这种本地工具正常一两秒
CALL_TIMEOUT_SECONDS = 30.0
CONNECT_TIMEOUT_SECONDS = 15.0


class McpError(RuntimeError):
    """工具调不了。"""


class ToolCall(NamedTuple):
    id: str
    name: str
    arguments: str  # JSON 字符串，原样从模型那里收来的


class ToolOutcome(NamedTuple):
    """一次工具调用的结果：文字给模型看，image 不为空时是工具返回的图片（jpeg/png 原始字节）。"""

    text: str
    image: bytes | None = None
    image_mime: str = "image/jpeg"


class Toolbox:
    """对话可用的全部工具：名字带 server 前缀（vision_take_photo），避免不同 server 撞名。"""

    def __init__(self, config: McpConfig, env: dict[str, str] | None = None):
        self._specs = {name: _server_params(name, server, env) for name, server in config.servers.items()}
        self._schemas: dict[str, dict] = {}  # 工具全名（带 server 前缀）→ 描述和参数的 JSON Schema
        self._sessions: dict[str, tuple[ClientSession, str]] = {}  # 工具全名 → 会话和 server 端的原始名字
        self._tasks: dict[str, asyncio.Task] = {}
        self.errors: dict[str, str] = {}  # server 名 → 起不来/连不上的原因
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = asyncio.Event()

    def start(self) -> None:
        """连接所有 server，拿工具清单。哪些成了看 tools，哪些没成看 errors。"""
        if not self._specs:
            return
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, name="mcp", daemon=True).start()
        self._run(self._connect_all(), CONNECT_TIMEOUT_SECONDS + len(self._specs) * 5)

    @property
    def tools(self) -> list[dict]:
        """给大模型的 tools 参数：MCP 的 JSON Schema 直接能用。"""
        return [
            {
                "type": "function",
                "function": {"name": name, "description": schema["description"], "parameters": schema["parameters"]},
            }
            for name, schema in self._schemas.items()
        ]

    def call(self, name: str, arguments: dict) -> ToolOutcome:
        """执行一次工具调用。工具自己报错也包装成文字结果，让模型知道失败原因。"""
        if self._loop is None or name not in self._schemas or not self._loop.is_running():
            raise McpError(f"没有叫 {name} 的工具")
        session, raw_name = self._sessions[name]
        future = asyncio.run_coroutine_threadsafe(session.call_tool(raw_name, arguments), self._loop)
        try:
            result = future.result(CALL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            future.cancel()
            raise McpError(f"等了 {CALL_TIMEOUT_SECONDS:g} 秒还没有结果") from None
        except Exception as e:
            raise McpError(str(e)) from e
        if result.is_error:
            return ToolOutcome(text="工具执行失败：" + _text_of(result))
        return _outcome_of(result)

    def close(self) -> None:
        """退出上下文，让 server 子进程跟着退出；最多等 10 秒。"""
        if self._loop is None:
            return

        async def shutdown() -> None:
            self._closed.set()
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)

        try:
            asyncio.run_coroutine_threadsafe(shutdown(), self._loop).result(10)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)

    # ---- 事件循环线程里跑的部分 ----

    def _run(self, coroutine, timeout: float) -> None:
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            future.result(timeout)
        except Exception:
            pass  # 每台 server 自己的错误已经记在 errors 里了

    async def _connect_all(self) -> None:
        for name, params in self._specs.items():
            await self._connect_one(name, params)

    async def _connect_one(self, name: str, params: StdioServerParameters) -> None:
        """等 server 完成登记；连不上、中途挂了、超时都记进 errors，不拖累别的 server。"""
        ready = asyncio.Event()
        self._tasks[name] = asyncio.create_task(self._keep_server(name, params, ready))
        registered = asyncio.create_task(ready.wait())
        done, _ = await asyncio.wait({self._tasks[name], registered}, timeout=CONNECT_TIMEOUT_SECONDS, return_when=asyncio.FIRST_COMPLETED)
        registered.cancel()
        if ready.is_set():
            return
        if self._tasks[name] in done:  # 任务先结束说明压根没连上：把它的异常记下来
            try:
                await self._tasks[name]
            except Exception as e:
                self.errors[name] = _error_text(e)
            self.errors.setdefault(name, "server 提前退出了")
            return
        self.errors[name] = f"连了 {CONNECT_TIMEOUT_SECONDS:g} 秒没连上"
        self._tasks[name].cancel()

    async def _keep_server(self, name: str, params: StdioServerParameters, ready: asyncio.Event) -> None:
        """连一个 server、登记它的工具，然后挂在上下文里等 close——退出上下文子进程才会跟着退出。"""
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listing = await session.list_tools()
                for tool in listing.tools:
                    full_name = f"{name}_{tool.name}"
                    self._schemas[full_name] = {
                        "description": tool.description or "",
                        "parameters": tool.input_schema or {"type": "object", "properties": {}},
                    }
                    self._sessions[full_name] = (session, tool.name)
                ready.set()
                await self._closed.wait()


def _error_text(error: Exception) -> str:
    """anyio 的并发错误包在 ExceptionGroup 里：拆到底下的真实原因。"""
    if isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
        return _error_text(error.exceptions[0])
    return str(error)


def _server_params(name: str, server: McpServerConfig, extra_env: dict[str, str] | None) -> StdioServerParameters:
    if server.command:
        command, args = server.command, list(server.args)
    else:
        # 内置 server：按 server 名字找模块，vision → voice_assistant.mcp.server_vision
        command, args = sys.executable, ["-I", "-m", f"voice_assistant.mcp.server_{name}"]
    return StdioServerParameters(command=command, args=args, env=dict(extra_env or {}))


def env_for(cfg) -> dict[str, str]:
    """给 server 子进程的变量：它要知道照片和记事存哪、摄像头是哪个、默认城市、人脸阈值。"""
    return {
        "VA_VAR_DIR": str(cfg.var_dir),
        "VA_MODELS_DIR": str(cfg.models_dir),
        "VA_CAMERA_INDEX": str(cfg.camera.index),
        "VA_CAMERA_WIDTH": str(cfg.camera.width),
        "VA_CAMERA_HEIGHT": str(cfg.camera.height),
        "VA_CITY": cfg.tools.city,
        "VA_FACE_THRESHOLD": str(cfg.face.threshold),
        "VA_MEMORY_SEMANTIC": "1" if cfg.memory.semantic else "0",
    }


def failure_text(toolbox: "Toolbox") -> str:
    return "；".join(f"{name}：{error}" for name, error in toolbox.errors.items()) or "没有任何工具"


def _text_of(result) -> str:
    return "\n".join(item.text for item in result.content if isinstance(item, TextContent)).strip()


def _outcome_of(result) -> ToolOutcome:
    text = "\n".join(item.text for item in result.content if isinstance(item, TextContent)).strip()
    image = next((item for item in result.content if isinstance(item, ImageContent)), None)
    if image is None:
        return ToolOutcome(text=text)
    return ToolOutcome(text=text, image=base64.b64decode(image.data), image_mime=image.mime_type)
