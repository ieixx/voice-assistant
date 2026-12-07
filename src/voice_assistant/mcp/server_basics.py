"""日常工具的 MCP server：查天气（Open-Meteo，免费无 Key）、本地记事（var/notes.json）、系统音量。

只走 stdio：stdout 是 MCP 协议专用，日志和报错都往 stderr 写。
工具执行出错都包装成文字结果，让模型转告用户，而不是让对话崩掉。
"""

import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent

VAR_DIR = Path(os.environ.get("VA_VAR_DIR", "var"))
DEFAULT_CITY = os.environ.get("VA_CITY", "").strip()
NOTES_PATH = VAR_DIR / "notes.json"
NOTES_LIMIT = 50
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FETCH_TIMEOUT = 10

# WMO 天气码 → 中文（https://open-meteo.com 文档里的 weather code 表）
WEATHER_CODES = {
    0: "晴", 1: "基本晴", 2: "局部多云", 3: "阴",
    45: "有雾", 48: "雾凇",
    51: "毛毛雨", 53: "毛毛雨", 55: "浓毛毛雨", 56: "冻毛毛雨", 57: "浓冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨", 85: "小阵雪", 86: "大阵雪",
    95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "强雷阵雨伴冰雹",
}

mcp = MCPServer("basics")


def _weather_text(code: int) -> str:
    return WEATHER_CODES.get(code, f"天气码 {code}")


# 优先直连（这台机器的系统代理会让 Open-Meteo 慢好几倍），直连失败再退回系统代理
_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _fetch(url: str) -> dict:
    try:
        with _direct.open(url, timeout=FETCH_TIMEOUT) as response:
            return json.loads(response.read().decode())
    except OSError:
        with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT) as response:
            return json.loads(response.read().decode())


@mcp.tool()
def get_weather(city: str = "") -> str:
    """查询天气：现在的气温、体感、风、湿度，今天和明天的温度范围、天气、降水概率。

    用户问天气、冷不冷、热不热、下不下雨、要不要带伞、穿什么的时候调用。city 留空查默认城市；用户问别处就说城市名。
    """
    return weather_text(city or DEFAULT_CITY)


def weather_text(city: str) -> str:
    """查一次天气并写成一段话；拆出来是为了测试时不真联网。"""
    if not city:
        return "还没设置默认城市：在 config.yaml 的 tools.city 里填一个（比如 北京），或者告诉我城市名。"
    try:
        found = _fetch(f"{GEOCODE_URL}?name={quote(city)}&count=1&language=zh&format=json").get("results")
    except Exception as e:
        return f"查不到「{city}」的天气：{e}"
    if not found:
        return f"查不到城市「{city}」，换个说法试试（比如 北京、上海、杭州）。"
    place = found[0]
    name = place.get("name", city)
    fields = "current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m"
    daily = "daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
    try:
        data = _fetch(
            f"{FORECAST_URL}?latitude={place['latitude']}&longitude={place['longitude']}&{fields}&{daily}&timezone=auto&forecast_days=2"
        )
    except Exception as e:
        return f"查到了 {name}，但拿预报失败了：{e}"
    current, week = data["current"], data["daily"]
    parts = [
        f"{name}现在 {round(current['temperature_2m'])}°C（体感 {round(current['apparent_temperature'])}°C），"
        f"{_weather_text(current['weather_code'])}，风 {round(current['wind_speed_10m'])} km/h，湿度 {current['relative_humidity_2m']}%。"
    ]
    for index in range(min(2, len(week["time"]))):
        label = "今天" if index == 0 else "明天"
        parts.append(
            f"{label} {round(week['temperature_2m_min'][index])} 到 {round(week['temperature_2m_max'][index])}°C，"
            f"{_weather_text(week['weather_code'][index])}，降水概率 {week['precipitation_probability_max'][index]}%。"
        )
    return "".join(parts)


# ---- 记事：一个 json 文件，一条一行内容 + 时间 ----

_notes_lock = threading.Lock()


@mcp.tool()
def add_note(text: str) -> str:
    """记一条备忘。用户说“记一下”“帮我记住”“记个事”时调用。"""
    return add_note_text(NOTES_PATH, text)


@mcp.tool()
def list_notes(query: str = "") -> str:
    """看记过的事，最新的在最前面。用户问“我记了什么”“之前让我记的事”时调用；query 是筛选关键词。"""
    return list_notes_text(NOTES_PATH, query)


@mcp.tool()
def delete_note(number: int) -> str:
    """删一条记事，编号来自 list_notes 的列表（最新的那条是 1）。用户说“删掉第几条”时调用。"""
    return delete_note_number(NOTES_PATH, number)


def _load_notes(path: Path) -> list:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []  # 文件坏了就当没记过，别让一条坏文件毁掉整个工具
    return data if isinstance(data, list) else []


def _save_notes(path: Path, notes: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notes, ensure_ascii=False), encoding="utf-8")


def add_note_text(path: Path, text: str) -> str:
    text = text.strip()
    if not text:
        return "要记的内容是空的。"
    with _notes_lock:
        notes = _load_notes(path)
        notes.append({"text": text, "time": time.strftime("%Y-%m-%d %H:%M")})
        _save_notes(path, notes)
    return f"记下了：「{text}」（共 {len(notes)} 条）"


def list_notes_text(path: Path, query: str = "") -> str:
    with _notes_lock:
        notes = _load_notes(path)
    if not notes:
        return "还没有记过任何事。"
    numbered = [(index + 1, note) for index, note in enumerate(reversed(notes)) if query in note.get("text", "")]
    if not numbered:
        return f"没有包含「{query}」的记事。"
    lines = [f"{number}. [{note['time']}] {note['text']}" for number, note in numbered[:NOTES_LIMIT]]
    shown = f"，只显示最近 {NOTES_LIMIT} 条" if len(notes) > NOTES_LIMIT else ""
    return "\n".join(lines) + f"\n（共 {len(notes)} 条{shown}）"


def delete_note_number(path: Path, number: int) -> str:
    with _notes_lock:
        notes = _load_notes(path)
        if not isinstance(number, int) or not 1 <= number <= len(notes):
            return f"编号要在 1 到 {len(notes)} 之间，先用 list_notes 看一下现在的列表。"
        removed = notes.pop(len(notes) - number)  # 列表最新在最前：编号 1 是最后一条
        _save_notes(path, notes)
    return f"删掉了：「{removed['text']}」（还剩 {len(notes)} 条）"


# ---- 音量：osascript 直接调系统音量（0 到 100），不需要额外授权 ----

OSASCRIPT_TIMEOUT = 5


def _run_osascript(script: str) -> str:
    result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=OSASCRIPT_TIMEOUT)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "osascript 执行失败")
    return result.stdout.strip()


def _read_volume() -> tuple[int, bool]:
    settings = _run_osascript("get volume settings")  # 形如 output volume:60, input volume:50, alert volume:74, output muted:false
    values = {}
    for part in settings.split(","):
        key, _, value = part.partition(":")
        values[key.strip()] = value.strip()
    return int(values["output volume"]), values["output muted"] == "true"


@mcp.tool()
def get_volume() -> str:
    """看当前系统音量（0 到 100，含是否静音）。用户问“现在声音多大”“音量是多少”时调用。"""
    return get_volume_text()


@mcp.tool()
def set_volume(level: int) -> str:
    """把系统音量调到 0 到 100 的某个值。用户说“调到 50”“声音调到最大”“静音”（0）时调用。"""
    return set_volume_level(level)


@mcp.tool()
def change_volume(delta: int) -> str:
    """在当前音量上增减。用户说“声音大点”“小声点”“再大一点”时调用：大一点用正数（比如 20），小一点用负数。"""
    return change_volume_amount(delta)


def get_volume_text() -> str:
    try:
        volume, muted = _read_volume()
    except Exception as e:
        return f"读不了音量：{e}"
    return f"系统音量 {volume}/100" + ("，已静音" if muted else "")


def set_volume_level(level) -> str:
    if not isinstance(level, int) or isinstance(level, bool) or not 0 <= level <= 100:
        return "音量要是 0 到 100 的整数。"
    try:
        _run_osascript(f"set volume output volume {level}")
    except Exception as e:
        return f"调不了音量：{e}"
    return f"音量已调到 {level}/100"


def change_volume_amount(delta) -> str:
    if not isinstance(delta, int) or isinstance(delta, bool) or delta == 0:
        return "变化量要是非 0 的整数：大一点用正数，小一点用负数。"
    try:
        current, muted = _read_volume()
        target = max(0, min(100, current + delta))
        _run_osascript(f"set volume output volume {target}")
    except Exception as e:
        return f"调不了音量：{e}"
    tail = "（已经到头了）" if target != current + delta else ""
    if muted and delta > 0:
        return f"音量从 {current} 调到 {target}/100。注意：现在是静音状态，要出声得先取消静音。{tail}"
    return f"音量从 {current} 调到 {target}/100{tail}"


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
