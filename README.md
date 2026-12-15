# 七海千秋 · 唱歌（nanami_cover）

**v0.9.8 · 一键 SVC 翻唱、音乐缓存管理与点歌台播放控制**

适用于 2.6.0 及以上版本的 [Shinsekai（新世界）](https://github.com/RachelForster/Shinsekai)。

### 供其他插件调用

同一宿主 Python 进程中的插件可在翻唱插件启用并完成初始化后取得客户端。请保留同一个客户端查询任务，宿主重新加载插件后需重新获取。

```python
from plugins.nanami_cover import get_client

client = get_client()
task_id = client.submit_cover("歌曲名", singer="角色名", source="bilibili")
# 稍后在后台查询进度，避免阻塞界面
status = client.get_status(task_id)
if status["state"] == "done":
    audio_format, audio_bytes = client.get_result(task_id)
```

- 音源支持 `bilibili` 和 `youtube`，省略时沿用设置。仅接受搜索词，使用本地音源的用户需要显式指定网络音源。省略角色时使用默认演唱者。
- 默认只生成或复用缓存，任务仍显示在点歌台。传入 `deliver=True` 可沿用原有播放和聊天通知。
- `get_status` 返回 `state`（queued / running / done / failed / cancelled）、`stage` 和 `progress`（0 到 1）。`cancel_cover(task_id)` 仅在仍排队时返回 True 并取消。
- 任务仅在当前客户端和队列保留期内可查。`list_covers()` 列出共享缓存中的 id、title 和 singer，可将缓存 id 交给 `get_result` 读取完整音频。请在后台按需读取，避免重复加载。
- 插件不可用或任务未成功时会抛出 RuntimeError，未知或过期的 ID 会抛出 KeyError。输入无效或缓存失效时请处理 ValueError 和 OSError。

在 Shinsekai 里说「唱一首 千本樱」，或者在「翻唱控制台」点一下「开始翻唱」，插件就会分离原曲人声、去混响，用你选的音色翻唱，再把成品送进内置播放器。默认引擎是 **Seed-VC 44.1 kHz 零样本 SVC**，准备一段 **6–12 秒的干净参考干声**就能换声，无需训练模型。

## 快速开始

### 1. 安装插件

把仓库文件放到 `<Shinsekai 安装目录>/plugins/nanami_cover/`，确保该目录下直接有 `plugin.json`。手动安装时，在 `data/config/plugins.yaml` 中添加以下条目，然后重启 Shinsekai。

```yaml
- entry: plugins.nanami_cover.plugin:NanamiCoverPlugin
  enabled: true
```

一键配置使用 **Windows + NVIDIA CUDA**，需要可用的 NVIDIA 驱动。安装盘建议预留至少 **10 GB**，供下载、解压和模型存放。如果安装在 C 盘，剩余空间低于 **12 GB** 时，一键配置会停止并提示迁移。

### 2. 一键配置 SVC 翻唱环境

打开 **「唱歌与 SVC 设置」**，点击页面顶部的 **「一键配置 SVC 翻唱环境」**。页面会检查显卡、磁盘、运行环境、Seed-VC 基础权重、分离与去混响模型，以及默认参考干声。

- 先检查本地已有资源，包括可复用的 GPT-SoVITS 兼容文件，再下载缺少的项目。
- 从魔搭下载便携运行环境和五组 Seed-VC 权重，并补齐分离与去混响模型。便携环境包含 Python 3.11、CUDA 版 PyTorch、audio-separator、Seed-VC 和 FFmpeg，自动解压到 `data/models/nanami_cover/`。[魔搭 SVC 资源包](https://modelscope.cn/models/Roche233/nanami-cover-svc)
- 在「模型下载队列」查看进度、速度和预计剩余时间。支持多线程下载、SHA-256 校验、取消、继续下载和失败重试。
- 检测到可用的角色语音目录时，会尝试自动生成约 9 秒的默认参考干声。

### 3. 选音色，点第一首歌

如果页面提示缺少参考干声，前往 **「换声引擎与音色」** 选择已有参考音色，或选一个角色语音目录后点击 **「一键合成参考干声」**。尽量选没有背景音乐、伴唱和明显混响的人声。

环境就绪后，打开 **「翻唱控制台」**，输入歌名、B 站 BV 号或链接，保留 **「SVC 免训练」**，确认参考干声后点击 **「开始翻唱」**。本地文件使用绝对路径，如 `<盘符>:/music/song.wav`，音频直链使用「本地文件 / 直链」渠道。也可以直接在聊天里说「唱一首 恋爱循环」或「来首 群青」。

## 翻唱过程

```text
音源 → 人声分离 → 去混响 → 音高处理 → SVC 换声 → 混音
```

- **音高与混音**。默认根据原曲人声选择移调幅度，点歌时可选「保持原调」，也可以在聊天里说「原调」。SVC 混音会按伴奏有效响度匹配主唱，并用软限幅减少削波。配置了可用的三轨和声模型时，默认把原曲伴唱直接混回成品。
- **进度与播放**。控制台展示六步合成进度、排队任务和播放记录，支持取消排队、重试失败曲目和切歌。成品默认进入内置播放器，保存在安装目录的 `data/music_cover/`。
- **实时歌词与多人点歌**。播放时在对话框实时瞬切显示极简两行歌词，单句超时或间奏时自动消失并还原原对话；对话活跃时自动让位并临时切到立绘旁气泡，可在「唱歌设置」开关。多人对话时支持直接点名指定角色演唱（如「让爱尔奎特唱恋爱循环」），自动匹配对应角色音色与歌词署名。
- **换音色重唱**。在控制台选择另一条「SVC 参考干声」再提交即可。勾选「忽略缓存强制重做」会跳过成品缓存。音源和分离参数一致时，仍可复用人声分离与去混响结果。

## 音乐缓存与点歌台

- **「音乐缓存」**显示总占用、成品、工程中间文件和干声缓存体积，硬链接按实际占用去重统计。可搜索、排序，把成品推送到「点歌台」播放，或按单曲及批量清理工程中间文件、删除缓存。正在使用的缓存受保护，干声缓存可单独清理。
- **保留策略与成品格式**。默认仅保留成品及其 `manifest.json` 和歌词文件，也可选择保留完整工程。成品默认输出为 WAV，可切换为 FLAC 或 MP3（320 kbps）。
- **「点歌台」**支持暂停、继续和拖动进度条定位。

## 性能实测

测试设备为 **RTX 4070 Laptop 8 GB**，曲目长约 **205 秒**，测试时关闭了 TensorRT。

| 项目 | 实测结果 |
| --- | ---: |
| 分离与去混响（`sep_overlap=2`，使用约 900 MB 的去混响模型） | 约 80 秒，原配置约 211 秒 |
| Seed-VC 换声 | 约 57 秒 |
| 复用分离缓存后换音色重唱 | 约 60 秒完成 |

耗时会随音源、模型、显卡和缓存命中情况变化。

## 使用 RVC 模型

已有 RVC 模型的用户可以在「翻唱控制台」按曲切换到 **「RVC 模型」**，也可以在设置中将 RVC 设为默认引擎。将 `.pth` 和 `.index` 放到流水线安装目录的 `data/models/rvc/`，然后在设置中选中它们。RVC 需要含 `rvc-python` 的运行环境，可在「运行环境」中配置。

## 常见问题

| 遇到的问题 | 怎么处理 |
| --- | --- |
| SVC 未就绪 | 在「唱歌与 SVC 设置」查看六项检查，或在控制台点击「自检 SVC」，按页面显示补齐运行环境、模型或参考干声。 |
| 下载中断 | 在「模型下载队列」点击「继续下载」或「重试」，下载器会尽量复用已有断点。 |
| 成品混入其他人的声音 | 尝试更干净的参考干声。如果原曲伴唱明显，可在「纯净干音与分离」检查和声模型和处理方式。 |

## 可选 TensorRT 加速

在 Windows x64 上配置好 SVC 环境后，可在「唱歌与 SVC 设置」的 **TensorRT GPU 加速**卡片中一键安装。插件从 ModelScope 的 `Roche233/trt_accel` 下载并校验运行库和 ONNX 文件，再按显卡显存构建人声/伴奏分离与去混响引擎。卡片也提供停用、启用和重建引擎操作。

RTX 30/40 系列（Ampere / Ada）可一键安装。RTX 50 系列（Blackwell，`sm_120+`）默认使用 PyTorch。配置 CUDA 12.8 或更新的 CUDA 12 SVC 环境及 NVIDIA R570+ 驱动后，可在设置中点击「检查适配状态」。当 CUDA 12.8 运行库可下载时，点击「尝试 50 系实验加速」即可安装并构建引擎。50 系真机仍待验证。

实验引擎构建或校验失败时会继续使用 PyTorch。TensorRT 推理失败时会尝试 ONNX CUDA，若仍无法运行，则自动回退到 audio-separator 的 PyTorch 路径。反馈测试结果时请附上对应组件目录中的 `build.log`，以及构建成功后生成的 `ready.json`，其中记录了显卡、驱动、运行库版本、构建耗时与引擎大小。

## 素材与许可

请使用你有权处理的音源、参考干声和换声模型，并遵守各第三方组件与模型的许可。[免责声明](DISCLAIMER.md)

## 依赖体积、硬件与外部行为说明

- **硬件**：翻唱流水线建议 NVIDIA GPU（实测 8 GB 显存可运行）；常驻推理进程会占用约 1~3 GB 显存，宿主退出时会被回收。无 GPU 时速度会明显变慢。
- **下载体积**：分离/去混响/换声模型与运行环境合计数 GB（含 torch），由「一键配置 SVC 环境」按需下载到流水线安装目录与 HuggingFace 缓存，不进入插件仓库。插件本体依赖只有 `pygame`。
- **可选 TensorRT 加速包**会显示预计下载量。运行库、ONNX 模型和本机构建的引擎保存在流水线安装目录的 `data/models/nanami_cover/trt/`。 [ModelScope · Roche233/trt_accel](https://modelscope.cn/models/Roche233/trt_accel)
- **网络访问**：默认通过 B 站公开接口搜索并取流（不需要登录 Cookie）；模型从 HuggingFace 等源下载；开启「实时显示歌词」时按需访问网易云音乐、酷狗音乐、LRCLIB 公开歌词接口（无需登录，可在设置中关闭），优先读取本地同名 `.lrc`/`.srt`/`.vtt` 歌词文件。
- **外部命令**：以子进程调用 ffmpeg、yt-dlp、audio-separator、rvc-python 及插件自带的推理 worker；在 Windows 上会用 PowerShell 查询并清理**本插件自己遗留的**推理进程（命令行含 `nanami_cover` 的），不触碰宿主进程。
- **注意力封装**：`svc_worker.py` 在推理 worker 子进程内通过普通 Python 函数优化 Seed-VC 非因果全上下文场景的 SDPA 注意力掩码。API 变化时回退到原版注意力。
- **鉴权 token**：插件不读取也不保存宿主的鉴权 token。
- **运行时文件**：设置与缓存写入宿主数据目录 `data/nanami_cover/`；歌词缓存写入成品同目录的 `.lyrics.json`；`web/queue.json`、`web/downloads.json`、`web/runtime.json` 是供页面（iframe）轮询的运行时快照，已被 `.gitignore` 忽略。
