"""测试用的 MCP server：不碰摄像头，返回一张程序生成的图片，用来验证图片能走完整条链路。"""

import base64

from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent

mcp = MCPServer("fake")


@mcp.tool()
def get_color() -> list:
    """返回一张红色方块的图片。"""
    try:
        import cv2
        import numpy as np

        image = np.full((24, 32, 3), (60, 60, 230), dtype=np.uint8)  # 红色（BGR）
        ok, buffer = cv2.imencode(".jpg", image)
        data = buffer.tobytes()
    except ImportError:
        data = b"FAKE-JPEG"
    return [
        TextContent(type="text", text="图片是红色方块"),
        ImageContent(type="image", data=base64.b64encode(data).decode(), mimeType="image/jpeg"),
    ]


if __name__ == "__main__":
    mcp.run("stdio")
