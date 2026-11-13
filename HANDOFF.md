# 交接文档 · 七海千秋 · 唱歌（nanami_cover）

> 写给接手的人：这份文档只讲**现在是怎么跑的、为什么这么设计、坏了怎么查**。
> 版本 `0.5.0`；仓库 <https://github.com/Roche114514/nanami_cover>；
> 这份文件对应的提交是 `3a4d4c9`。

---

## 1. 一句话定位

在**对话里**点歌：她对主人说一句「好，我去找谱子」，后台跑
`B站下载 → 人声分离 → 去混响 → RVC 换声 → 混音`，成品进**插件内置的播放器**，
点歌台页面能看到「现在播放 / 待播放 / 合成中 / 排队中 / 播放记录 / 合成失败」。

重活（torch / audio-separator / rvc）**不在宿主进程里跑**，交给另一套装好依赖的安装
（默认就是 `F:\shinsekai`）。插件本体只有标准库 + pygame。

---

## 2. 安装位置与身份

| 项 | 值 |
| --- | --- |
| 插件目录 | `<install>/plugins/nanami_cover/` |
| plugin id | `community.nanami.cover` |
| entry | `plugins.nanami_cover.plugin:NanamiCoverPlugin` |
| 最低宿主版本 | 2.6.0 |
| 前端页面 | `cover_queue`（点歌台，`web/index.html`）、`cover_settings`（唱歌设置，React 渲染的 schema） |
| 聊天工具条 | 「切歌」按钮（contribution id `cover_skip`） |
| LLM 工具 | `sing_cover`、`skip_song` |

---

## 3. 模块地图

| 文件 | 行数 | 职责 | 改这里要注意 |
| --- | --- | --- | --- |
| `plugin.py` | ~1350 | 接线：钩子、工具、页面、设置页、交付、播放器客户端、跨进程控制 | 所有 `register_*` 都在 `initialize()`；`_on_init_chat` 负责清场 |
| `cover.py` | ~690 | 设置读写（`SettingsStore`）、流水线启动（`CoverRunner`）、解释器与安装探测 | 设置**按行改 yaml**，别换成 `yaml.safe_dump`（会冲掉注释） |
| `runner.py` | ~1290 | 跑在**重活解释器**里：B站搜索/下载、分离、去混响、换声、混音、音高 | 不允许 import 宿主模块；只认 stdin 的 JSON + stdout 的 JSON 行 |
| `sep_runner.py` | ~130 | 把 audio-separator 的调用隔离成子进程（分离 / 去混响 / 只下载模型） | 名字里有 `vocals` 的**文件名**不能用来判断 stem，见 §6 |
| `player.py` | ~460 | 内置播放器：列表、当前曲、进度、暂停、切歌、音量 | 五条硬规则写在文件头，改之前先读 |
| `queue.py` | ~275 | 做歌队列（FIFO）+ `web/queue.json` 快照 | 快照是页面唯一数据源，字段别乱改 |
| `cache.py` | ~140 | 成品缓存（按 query/BV + 参数签名） | 签名里带模型和 `index_rate`，改设置就失效重做 |
| `web/index.html` | ~500 | 点歌台页面（纯前端，1 秒轮询 `queue.json`） | 不依赖宿主 React，只读一个 JSON |
| `settings.yaml` | 78 | 默认设置 + 注释说明 | 留空 = 用默认；注释是说明书，别删 |

---

## 4. 一次点歌的完整路径

```
主人：「唱一首千本樱」
  │
  ├─ plugin._on_before_chat → _pick_song()（只认**最新一条**用户消息）
  │     └─ 命中 → _submit() → 缓存命中？直接 _deliver；否则进 CoverQueue
  │
  ├─ 队列 worker → CoverRunner.start()
  │     └─ 起子进程：<runner_python> runner.py --app-root <app_root>
  │            stdin: 一坨 JSON（query/source/模型/音高/…）
  │
  ├─ runner.py（重活进程）
  │     ① B站搜索（buvid3 握手，不用 cookie）→ 三道闸门（live/DJ/纯伴奏）
  │     ② 下载：playurl 多候选 + 测速 + 慢流中断
  │     ③ 分离：sep_runner.py --mode separate（Roformer）
  │     ④ 去混响：sep_runner.py --mode dereverb（Roformer）
  │     ⑤ 音高：estimate_median_f0 → plan_pitch（带内不动）
  │     ⑥ 换声：rvc_runner.py（XC5.pth + XC5.index，index_rate 0.3）
  │     ⑦ 混音：ffmpeg amix normalize=0
  │     stdout 每行 JSON：{"type":"log"|"done"|"error", ...}
  │
  ├─ plugin._deliver(job)
  │     ├─ 成品复制到 <install>/data/music_cover/
  │     ├─ player.enqueue(path, title)   ← 进内置播放器
  │     └─ 发一句台词（不带音频，避免和播放器抢）
  │
  └─ 页面：player 状态每秒写进 queue.json → 浏览器渲染
```

**播放**：`player.py` 用 pygame 的一条专用声道，同一时刻只有一首；
放完/切歌 → 下一首；进度来自声道的真实位置。

---

## 5. 关键设计决定（以及为什么不能改回去）

| 决定 | 理由 |
| --- | --- |
| 重活在**子进程**里跑，用另一套安装的解释器 | 宿主的 runtime 没有 torch；而且模型崩了不能连累聊天进程 |
| **不用**宿主的语音通道放歌 | 语音通道有 300 秒上限，她一说话就会把歌顶掉（实测"放一半突然停"） |
| **不用** `PresentationMessage(name="bgm")` | 那类消息**会写进聊天历史**，刷新/重连被重放 ⇒ 三首歌互相插播 |
| 用**循环音效指令**（`effect.loop.start/stop`）失败后，最终选**插件内置 pygame 播放器** | 音效通道要按 key 停，但播放状态还得自己维护；播放器把状态收进一个对象更省心 |
| 切歌走**控制文件**（`data/nanami_cover/control/skip.request`） | 页面动作在 bridge 进程执行，播放器在聊天进程，两个进程没有共享内存 |
| 进度由插件每秒写进 `queue.json`，页面再补差 | 只在"状态变化"时写快照会卡在 0（实测） |
| 设置里模型**留空 = 用默认 Roformer** | 曾经"空串 = 退回旧 UVR"，导致点歌质量突然变差 |
| 音高**偏高最多降 2 半音** | 原来按目标拉到 −10，副歌高音全被压扁 |
| 分离/去混响前面加**重活互斥锁** | 两个 913 MB 模型同时抢 8 GB 显存，两边都慢十几倍 |

---

## 6. 踩过的坑（排障时先看这张表）

| 现象 | 真因 | 现已如何避免 |
| --- | --- | --- |
| 日志停在「分离人声/伴奏（audio-separator）」后什么都没有 | Roformer 在同进程跑，913 MB + 宿主模型把 8 GB 显存挤爆，进程无声消失 | 推理一律子进程；起模型前报显存；超时会杀掉 |
| 子进程把 wav 写出来了，父进程还在等 | audio-separator 用 tqdm 往 stderr 刷进度，只读 stdout ⇒ 64 KB 管道灌满死锁 | `stderr=STDOUT` + 丢掉进度条噪音 |
| 界面一直显示「取音源」 | 阶段映射表里没有 audio-separator 的新日志关键词 | 补齐关键词（分离/去混响/推理中/显存预检/仍在跑） |
| 点一下切歌就卡死整个对话 | `PlaybackQueue` 持锁时调回调，回调里又 `snapshot()` 取同一把锁（普通 Lock） | 锁改 `RLock`；回调一律在锁外调用 |
| 歌合成完却没入播放队列 | `if self._playback is None: return` 静默吞掉（`initialize` 中途出过异常） | `_ensure_playback()` 懒建 + 告警 |
| 三首歌互相插播 | `bgm` 消息进了聊天历史并被重放 | 不再用 bgm 消息；改用播放器 |
| 点切歌只是刷新界面 | 动作在 bridge 进程跑，那里没有歌，`skip()` 直接返回 False | 控制文件通道（§5） |
| 进度条卡 0 | 只在状态变化时写快照 | 每秒写一次 + 页面补差 |
| 高音被压得很低 | 音高按目标 300 Hz 拉，511 Hz 的歌算出来 −10 半音 | 偏高只降 2 半音 |
| 点到纯伴奏 | 只有 live/DJ 两道闸门 | 加第三道纯伴奏闸门 |
| 设置里模型留空 → 质量变差 | 空串被解释成"退回旧 UVR" | 留空 = 默认 Roformer；旧模型必须显式选 |
| 「已下载」全变「需下载」 | 判断的是插件自己目录，模型在流水线安装里 | 去问 `resolve_runner()` 实际用的那套安装 |
| 点歌提示"上一首还在做" | `runner.py` 漏 `import threading` 崩过一次，`_busy` 没复位 | 补导入 + 回归用例 `case_imports` |
| `NameError: name 'time'` | 顺手改导入时把 `import time` 删了 | 同上，回归用例盯着 |
| 分离出来的"人声"其实是伴奏 | 用"文件名里有没有 vocals"判断 stem，而**模型名**里就有 vocals | 解析括号里的 stem 名并精确匹配（`vocals` / `other`） |
| 去混响取到了混响轨 | `"vocals" in name` 命中了 `(reverb)` | 要求名字里有 `noreverb` |
| 切歌 403 | 页面读到的 `runtime.json` 里是自测写的假 token | 自测改写到临时目录；token 从环境变量或 bridge 命令行取 |

---

## 7. 配置项（`settings.yaml`，都在「唱歌设置」页里能改）

| 键 | 含义 | 默认 |
| --- | --- | --- |
| `enabled` | 总开关 | `true` |
| `character_name` | 用谁的口音说话 | 七海千秋 |
| `app_root` | 流水线那套安装 | 留空＝自动探测 |
| `runner_python` | 跑流水的解释器 | 留空＝`<app_root>/runtime/python.exe` |
| `source` / `pick_index` | 默认来源 / 搜到第几个 | bilibili / 0 |
| `skip_uvr` / `skip_rvc` / `skip_deecho` | 三道处理各自的开关 | 全 `false` |
| `separator_model` | 分离模型 | `vocals_mel_band_roformer.ckpt` |
| `dereverb_model` | 去混响模型 | `dereverb_mel_band_roformer_less_aggressive…ckpt` |
| `model_dir` | 模型目录（留空跟 `app_root` 走） | 空 |
| `rvc_model` / `rvc_index` / `rvc_index_rate` | 换声模型 / 索引 / 音色贴合度 | XC5 / XC5 / 0.3 |
| `pitch_mode` / `pitch_target_hz` / `pitch_max_shift` / `pitch_max_down` / `pitch_max_up` | 音高策略 | auto / 300 / 24 / 2 / 5 |
| `vocal_gain` | 混音时人声增益 | 1.3 |
| `cache` / `timeout` | 复用做过的歌 / 单首上限（秒） | `true` / 900 |
| `deliver_audio` | 做完要不要放出来 | `true` |
| `player_volume` / `player_autoplay` | 播放器音量 / 做完自动播放 | 0.9 / `true` |
| `done_speech` | 做完那句话（`{title}` 占位） | 「唱好了……《{title}》。你听着。」 |

---

## 8. 坏了怎么查

**先看日志关键字**（`logs/main.log`）：

```
搜索「X」用时 0.5s
跳过（纯伴奏）：…
跳过（live/DJ 版）：…
显存预检：显存空闲 7068 MB
仍在推理（已 60s）…
仍在跑（rvc_runner.py，已 30s）…
源人声中位 330 Hz 落在舒适带 170–450 Hz 内 → 不移调
耗时明细：找音源 0.4s｜下载 6.2s｜分离 31.0s｜去混响 22.4s｜换声 21.8s｜混音 1.1s｜合计 83s
播放《歌名》（214s）／放完《歌名》
另一个重任务在跑，等它结束…
```

**现成的诊断工具**（都在 `tools/nanami/`）：

| 脚本 | 用途 |
| --- | --- |
| `cover_probe.py` | 宿主接线自检（插件是否加载、页面是否注册、点歌是否被识别） |
| `vram_doctor.py [--sample 20]` | 显存体检：谁在占、占多少，边点歌边采样 |
| `cover_skip_probe.py` | 从"页面视角"验切歌路由（cookie / 无凭证 / `?token=` 三种） |
| `cover_audit_trigger.py` | 拿真实聊天记录回放，看哪些话没被识别成点歌 |

**测试**（八套，改完必须跑）：

```bash
./runtime/python.exe tools/nanami/cover_selftest.py      # 触发词、闸门、模型标签、下载动作、导入齐全
./runtime/python.exe tools/nanami/cover_pitch_test.py    # 音高策略（含"高音不被压"回归）
./runtime/python.exe tools/nanami/cover_player_test.py   # 播放器状态机（暂停/切歌/不回退）
./runtime/python.exe tools/nanami/cover_queue_test.py    # 做歌队列与快照
./runtime/python.exe tools/nanami/cover_cache_test.py    # 缓存键与失效
./runtime/python.exe tools/nanami/cover_lock_test.py     # 重活互斥锁
./runtime/python.exe tools/nanami/cover_delivery_test.py # 交付：进播放器、台词不带音频、自愈
./runtime/python.exe tools/nanami/cover_page_test.py     # 页面渲染（node 跑一遍页面里的 JS）
```

---

## 9. 已知限制 / 下一步可以做的

1. **页面上的按钮只有「切歌」**。暂停/继续、音量只能在设置页改——页面是静态 HTML，调宿主写接口需要 token（已用 `web/runtime.json` 解决），扩展起来不难。
2. **播放器只有一条声道**，没有淡入淡出/交叉渐变；切歌是硬切。
3. **进度靠秒级刷新 + 前端补差**，误差在 1 秒内；真正的高精度需要前端 `<audio>` 自己做时钟。
4. **模型下载只走 audio-separator 的名字**（它能自动下），自备模型仍要手动放进 `data/models/rvc/`。
5. **缓存不做过期清理**，只有条目上限 60，超出淘汰最旧的。
6. **多安装共存**时靠 `app_root`/`runner_python` 指路；自动探测按"同级目录里有 `live/music_cover_pipeline.py`"判断，回收站之类会被过滤掉，但不排除误判——真出问题就显式写 `app_root`。

---

## 10. 交接给你的第一小时

1. 跑一遍 `cover_probe.py`：确认接线是好的（`RESULT: PASS`）。
2. 打开「唱歌设置」：确认分离/去混响都显示 `✓`；有 `⬇` 就点「下载选中的模型」。
3. 说一句「唱一首恋爱循环」：看日志走完 `搜索 → 分离 → 去混响 → 换声 → 混音 → 播放`。
4. 点一次「切歌」：应该立刻换下一首（若失败，横幅会写明 401/403）。
5. 改任何东西之前，先把八套测试跑一遍当基线；改完再跑一遍。

---

## 11. 外部依赖与许可

- **模型不进仓库**：MelBand Roformer（分离 913 MB）、Roformer De-Reverb（913 MB）、3_HP-Vocal-UVR（127 MB），
  以及自备的 RVC 模型（`XC5.pth` + `.index`）。许可见 [DISCLAIMER.md](../plugins/nanami_cover/DISCLAIMER.md)。
- **B 站音频**：仅供个人本地听，别再分发。搜索/下载走官方公开接口，不需要登录 cookie。
- **Python 依赖**：插件本体只要 `pygame`（`requirements.txt`）。torch / audio-separator / rvc-python
  由"流水线那套安装"提供，跟宿主版本保持一致。
