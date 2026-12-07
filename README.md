# voice-assistant

一个跑在 Apple Silicon Mac 和 NVIDIA Jetson 上的多模态语音助手：**离线唤醒词 → 语音识别 → 大模型（可调用工具）→ 本地语音合成**，外加摄像头人脸识别——认出你就不必叫唤醒词，还会主动跟你打招呼。唤醒、识别、人脸全部在本机离线运行，只有对话文本会发给你配置的大模型服务。

> A multimodal voice assistant for Apple Silicon Macs and NVIDIA Jetson: offline wake word + ASR + LLM (with MCP tool calling) + local TTS + face recognition. Wake word, ASR and face recognition all run locally.

## 效果

```
你：你好小贝，现在几点了？          ← 唤醒词 + 问题一句话说完
助手：现在是晚上九点二十。

你：明天呢                          ← 同一段对话里继续追问，不用再叫它
助手：明天是12月6号，星期日。

你：看看我是谁                      ← 摄像头拍照 + 人脸识别
助手：你是小张呀，我就不客气了。

（它说到一半）你：你好小贝          ← 喊唤醒词随时打断
助手：我在。                        ← 立刻闭嘴，听你说下一句

你：我喜欢喝美式，别给我推荐拿铁
助手：好，记住了，以后只给你推荐美式。

（第二天重新打开）你：我喜欢喝什么咖啡？
助手：你喜欢美式咖啡，而且说过别给你推荐拿铁哦。   ← 长期记忆，跨重启

你：看看我刚才在按什么顺序做步骤                   ← 回看最近 30 秒的多帧画面
助手：屏幕上从步骤一到步骤六依次显示 STEP 1 到 STEP 6，没有跳步或乱序。
```

## 功能

- **离线唤醒词**（sherpa-onnx 关键词检测，3.3M 参数）：不联网、待机零占用，唤醒词和阈值可配
- **语音识别**（SenseVoice，离线）：中英日韩粤，边听边断句
- **大模型对话**（智谱 GLM，OpenAI 兼容接口）：流式输出，边生成边说；零余额可用的 `glm-5.3-flash` 就够用
- **工具调用（MCP）**：模型自己决定什么时候用——拍照看"现在"（人脸识别顺带认人）、回看"刚才这半分钟"、查天气、记事、调音量；按 MCP 规范扩展新工具
- **人脸识别**（OpenCV YuNet + SFace，本地）：认出注册过的人 → 说话免唤醒词、主动打招呼；特征只存本地
- **本地语音合成**（Qwen3-TTS 0.6B，mlx-audio）：9 个音色，按句切分流式播放，开口约 0.45 秒
- **唤醒词打断**：它说到一半，喊"你好小贝"立刻闭嘴听你说
- **长期记忆与用户画像**：按人存本地（谁、何时、说过什么）——偏好、计划跨重启还记得；语义检索（本地 bge 向量模型）让"我上次说的那个事"也能命中
- **回看最近 30 秒**：摄像头每秒缓存一帧，"刚才发生了什么""我在做什么动作"这类问题，它回看多帧画面理解顺序和变化

## 架构

![voice-assistant 架构图](docs/architecture.svg)

## 环境要求

- **已验证的硬件**：Mac mini（Apple M4，16GB）和 NVIDIA Jetson，均已完整跑通
- 麦克风、扬声器、摄像头；Apple Silicon 上语音合成依赖 mlx（macOS）
- [uv](https://docs.astral.sh/uv/)（Python 版本由它管理，项目用 3.12）
- 智谱 API Key（[注册地址](https://open.bigmodel.cn/)，`glm-5.3-flash` 模型不要求预充值）

## 快速开始

```bash
git clone https://github.com/ieixx/voice-assistant.git
cd voice-assistant
uv sync                             # 安装依赖并创建虚拟环境
```

配置 API Key（不会进 git）：

```bash
echo 'ZHIPU_API_KEY=你的Key' > .env
```

选择音频设备（本项目不使用系统默认设备）：

```bash
uv run va devices                   # 列出设备
# 把输入/输出设备名填进 config.yaml 的 audio.input_device / audio.output_device
```

下载模型（共约 2.6GB：语音合成 2.5GB + 识别 + 唤醒词 + 人脸）：

```bash
uv run va models download
```

自检（麦克风 / 扬声器 / 摄像头 / 工具），第一次会弹 macOS 授权提示：

```bash
uv run va selfcheck
```

（可选）注册人脸，之后说话免唤醒词、见面打招呼：

```bash
uv run va face enroll --name 你的名字
```

运行：

```bash
uv run va chat
```

## 命令

| 命令 | 作用 |
|---|---|
| `uv run va chat` | 语音对话（唤醒词 + 打断 + 人脸 + 工具） |
| `uv run va chat --no-wake` | 不用唤醒词，说什么都听 |
| `uv run va chat --no-tts` | 只打印文字，不出声（调试） |
| `uv run va wake` | 只听唤醒词，每听到一次打印一行（调参用） |
| `uv run va face enroll / who` | 注册人脸 / 实时测识别 |
| `uv run va vad` `asr` | 边听边看断句 / 识别效果 |
| `uv run va tts 你好` `tts --voices` | 合成一句 / 生成各音色试听 |
| `uv run va devices` `selfcheck` `record` `play` `capture` | 设备与自检工具 |
| `uv run va models download` | 下载模型 |

## 配置

都在 `config.yaml`，每项带中文注释，常用的几项：

| 配置 | 说明 |
|---|---|
| `audio.input_device / output_device` | 麦克风 / 扬声器设备名（必填） |
| `llm.model` | 大模型；默认 `glm-5.3-flash`，零余额可用 |
| `tts.voice` | 音色：serena / vivian / uncle_fu / ryan / aiden / ono_anna / sohee / eric / dylan |
| `wake.keyword` | 唤醒词，写汉字或带声调数字的拼音；建议 3~5 字、平时不常说的普通话词 |
| `face.greeting` | 认出你时主动说的话，`{name}` 会被替换 |
| `tools.city` | 查天气的默认城市 |
| `memory.enabled / memory.semantic` | 长期记忆开关 / 语义检索开关（关掉退化为关键词+时间，不下载约 100MB 的嵌入模型） |

VAD 断句、识别、打断阈值等也都在里面，见注释。

## 外设

本项目**不使用系统默认设备**：麦克风、扬声器都要在 `config.yaml` 里显式指定——系统默认设备会随插拔变化，带麦克风的显示器/集线器也容易被认错。

| 外设 | 要求 | 配置 |
|---|---|---|
| 麦克风 | 任何系统可见的输入设备；USB 麦克风阵列效果最好 | `audio.input_device`：完整设备名、能唯一匹配的子串或序号 |
| 扬声器 | 任何输出设备 | `audio.output_device`：同上 |
| 摄像头 | 普通 UVC 摄像头 | `camera.index`；有多个时用 `uv run va capture --index N` 确认哪个是哪个 |

- 开发时验证过的外设：**AIMIC-M4 Pro USB 麦克风阵列**（拾音 + 放音）、Mac mini 内置扬声器、外接 UVC 摄像头。
- `uv run va devices` 查看设备清单，`→` 标记的是当前配置选中的设备。
- 第一次使用麦克风 / 摄像头会弹 macOS 授权提示，点允许；权限在 系统设置 → 隐私与安全性。

## 更换唤醒词

唤醒词在 `config.yaml` 的 `wake.keyword` 里改，直接写汉字（比如 `你好小红`），重启 `uv run va chat` 生效。挑词建议：

- 3 到 5 个字、普通话、平时不常说的词组（人名、昵称都合适）；
- 避开日常对话高频的短句——"你好"两个字太容易被聊到；
- 它自己的回复里也尽量别出现完整唤醒词（否则可能自己打断自己，见打断机制）。

多音字被读错时，改写成带声调数字的拼音，逐字指定读音（空格分隔）：

```yaml
wake:
  keyword: ni3 hao3 xiao3 hong2   # 你好小红
```

改完不用急着开整场对话，先单独验证：

```bash
uv run va wake                              # 对它说十次新唤醒词，每次都该打印一行
uv run va wake --threshold 0.15             # 认不出就调小；被别的词误唤醒就调大（默认 0.25）
uv run va wake --keyword 'ni3 hao3 xiao3 hong2'   # 不改配置，临时换个词试
```

注意：识别按读音匹配，同音字也会唤醒（"小蕾 / 小磊"都算同一个词）；这是有意设计——识别模型常把字写错，按读音匹配才稳。关键词文件在启动时自动生成，代码不需要改。

## 添加自己的工具

工具按 MCP（Model Context Protocol）规范挂载，`src/voice_assistant/mcp/` 里每个 `server_<名字>.py` 是一个内置 server，`config.yaml` 的 `mcp.servers` 登记一行即接入；外部 server 填 `command` 也能接。模型看到工具清单后自己决定什么时候调用（最多连调 3 轮）。加一个新工具就是写一个带 docstring 的函数：

```python
@mcp.tool()
def get_weather(city: str = "") -> str:
    """查询天气。用户问天气、要不要带伞时调用。"""
    ...
```

## 已知限制

- 人脸识别钉了 OpenCV 4.x（5.1 的新推理引擎有识别间歇性失效的 bug）
- 唤醒词只认普通话，同音近音词会误唤醒（如"小贝/小杯/小备"）
- 它说话时你的话会被丢掉（麦克风会听到扬声器）——喊唤醒词可以打断，但彻底解决要做回声消除，暂未做
- 人脸识别不是生物级安全认证：光线差、角度偏会认不出（退回要唤醒词），阈值太松可能认错人
- 打断时那条大模型请求不会真正取消，只是结果被丢弃（会多花一点 token）

## 计划

**对话智能**

- [ ] 声纹识别：知道"谁在说话"，配合人脸把对话和记忆按人区分
- [x] 按人的长期记忆：称呼、偏好、待办，跨会话的个人画像（2026-12 完成，声纹上来后自动按说话人归位）
- [ ] 本地大模型：接 Ollama / MLX-LM，断网也能对话
- [ ] 联网搜索：新闻、时效性问题（MCP 工具）

**主动能力**

- [ ] 定时主动播报：每天早上自动报天气和日程（通用"主动开口"通知通道）
- [ ] 日历 / 提醒事项：接 macOS EventKit
- [ ] 看家模式：检测到画面变化主动告知

**工具生态**

- [ ] 智能家居：Home Assistant / MQTT，灯、空调、窗帘
- [ ] 个人知识库 RAG：本地 PDF / 笔记问答
- [ ] 屏幕理解：截屏 + 视觉模型

**平台**

- [ ] Linux / Windows 适配
- [ ] 多房间节点：语音前端分布在各房间，大脑集中在一台机器
- [ ] 回声消除：彻底解决"它说话时插话被丢掉"

同款产品已经在 NVIDIA Jetson 上运行，跨平台适配会以这些平台的实际部署经验为准。

## 测试

```bash
uv run pytest          # 222 项；人脸/语音相关的真模型测试没下模型时会自动跳过
```

## 致谢

模型来自 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)、[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)、[Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)、[OpenCV Zoo](https://github.com/opencv/opencv_zoo)（各自遵循其原始许可，下载使用即表示同意）。智谱 GLM 由 [bigmodel.cn](https://open.bigmodel.cn/) 提供。

## 许可证

[MIT](LICENSE)
