# 交接文档 - 七海千秋翻唱插件（nanami_cover）

> 写给接手的人：这份文档只讲**现在是怎么跑的、为什么这么设计、坏了怎么查、下一步做什么**。
> 代码里程碑：`2026-11-29`（Zero-Shot SVC + 免 TRT 提速 + 高速下载升级；`plugin.json` 当前仍标 `0.8.1`，待统一发版升版本号）；仓库 <https://github.com/Roche114514/nanami_cover>。

## 0. 当前状态速览（2026-11-29）

| 项 | 现状 |
| --- | --- |
| 默认换声引擎 | **Zero-Shot SVC（Seed-VC 44.1 kHz）+ RVC 双引擎**；默认 `conversion_engine: svc`（免训练，~9s 参考干声即用），原 RVC（`.pth/.index`）与固定增益混音完整保留 |
| 端到端链路 | 音源获取（B站/本地/直链）→ 分离缓存检查（`stem_cache.py`）→ 单进程串联分离/和声/去混响（`sep_runner.py --mode pipeline`）→ 干声电平归一与音高策略 → Seed-VC（独立 CUDA 子进程）或 RVC 换声 → Active RMS 响度匹配 + 软限幅混音 → 内置播放器交付 |
| 整首耗时（RTX 4070 Laptop 8 GB，205s 实测） | 免 TRT + `sep_overlap=2`：分离+去混响从 **210.6s 降至 80.2s（2.63× 提速，即使仍用 900 MB Mel-Roformer）**；Seed-VC 约 **57s**；换音色/调参数重跑（哪怕勾选 `bypass_cache`）命中分离缓存仅 **0.074s**，整首约 **~60s** |
| 音质修复成果 | ① 参考干声 `-21 dBFS` 校准 + BigVGAN v2 / RMVPE 强制 FP32 + `steps=30 / cfg=0.55`：20s 副歌 `>=0.95` 削波样点 **2,910 → 0（-100%）**，`>0.25` 跳变 **-95.4%**；② 句尾气音防电音（`gate_breathy_f0` + 关闭全局 `register_anchor`）：句尾误倍频 **30 → 0** |
| 前端页面 | 双页面均已重构：`web/index.html`（直达点歌表单、6 步流水线状态条、参考音色切换、排队取消/失败重试）与 `web/settings.html`（分类标签、引擎卡片、一键参考干声合成、500ms 实时模型下载队列） |
| 模型下载与一键配置 | `downloads.py` 支持 **8 线程 HTTP Range + 断点续传 + SHA-256 + 250ms `web/downloads.json` + 自定义后处理解压**；audio-separator 全部 10 个模型（含 `Roche233/dereverb-bs-roformer-anvuew-sdr-22-5050`）均已 100% 走 ModelScope 国内直连（10–12 MB/s）；新增 `svc_setup.py` 对接 `Roche233/nanami-cover-svc`（2.70 GB 绿色便携运行时含 Python 3.11/CUDA/audio-separator/Seed-VC/FFmpeg + 2.32 GB 5 组基础权重），设置页顶部提供 6 项体检与「一键配置 SVC 翻唱环境」主按钮 |
| 显存与磁盘安全 | 8 GB 显存安全：分离/去混响与 Seed-VC 串行独立子进程执行（分离峰值 ~5.4 GB，Seed-VC 峰值 ~2.26 GB）；**注意 C 盘仅剩 ~3.7 GB**，所有模型、缓存与临时产物一律放 F 盘 |
| 虚拟歌姬（SVS） | DiffSinger / SoulX-Singer 探索已按主人要求**暂缓搁置**（`tmp/vsinger_test/` 保留未动），聚焦翻唱自然度更高的零样本 SVC |
| TensorRT | 仍为**非必选/默认关闭**（免 TRT 优化已覆盖主要提速需求）；8 GB 历史调研与重建设计留档在 **§11** |
| 当前验证状态 | 全部 16 个 `.py` 通过 `py_compile`；`web/index.html` 与 `web/settings.html` 通过 JS 语法检查；SVC GPU 冒烟、整条 runner 冒烟、音质 A/B、免 TRT 基准、ModelScope 实网下载均已实测通过 |

> **历史基线留档（0.8.1）**：旧版纯 RVC + Duality 三轨链路（一首 4 分钟歌 ~93s：三轨分离 45s / 去混响 26s / RVC 换声 19s / 混音 0.2s）仍可通过切换 `conversion_engine: rvc` 与对应 `harmony_mode` 完整使用。

---

## 1. 一句话定位

在**对话里**或**点歌台网页**点歌：她说一句「好，我去找谱子」，后台跑
`音源获取 → 分离与和声处理（支持 20 歌 LRU 缓存）→ 去混响 → 音高与干声准备 → Seed-VC 零样本换声（或 RVC 换声）→ 响度匹配混音`，成品进**插件内置的播放器**，
点歌台页面实时展示「现在播放 / 待播放 / 合成中（6 步进度）/ 排队中 / 播放记录 / 合成失败」。

重活（torch / audio-separator / Seed-VC / rvc）**不在宿主进程里跑**，由独立 Python 环境执行；
插件本体只依赖标准库 + `pygame` + `requests`。

---

## 2. 安装位置与身份

| 项 | 值 |
| --- | --- |
| 插件目录 | `<install>/plugins/nanami_cover/` |
| plugin id | `community.nanami.cover` |
| entry | `plugins.nanami_cover.plugin:NanamiCoverPlugin` |
| 最低宿主版本 | 2.6.0 |
| 前端页面 | `cover_queue`（翻唱控制台，`web/index.html`）、`cover_settings`（唱歌与 SVC 设置，`web/settings.html`） |
| 设置页分组（7 组） | `models`（模型状态）、`engine`（换声引擎与音色）、`stage`（纯净干音与分离）、`voice`（音高与混音）、`source`（音源）、`delivery`（交付与播放）、`runtime`（运行环境） |
| 注册动作（11 个） | `download_model`、`refresh_models`、`cancel_download`、`clear_downloads`、`probe_svc`、`svc_setup_status`、`setup_svc_env`、`build_svc_ref`、`submit_cover`、`cancel_cover`、`skip_cover` |
| 前端数据快照 | `web/queue.json`（队列与播放状态，含 `engine`/`voice_label`）、`web/downloads.json`（250ms 原子写入下载队列）、`web/runtime.json`（bridge token 与运行态） |
| 聊天工具条 | 「切歌」按钮（contribution id `cover_skip`） |
| LLM 工具 | `sing_cover`、`skip_song` |

**设置页为什么是插件自己的 HTML**：

宿主那套 schema 页面把"保存 + 所有动作按钮"统一塞在**底部一条固定栏**里，位置改不动；
而 schema 里也没有"按钮"和"实时下载队列"这类组件。所以 `cover_settings` 同时注册了
`FrontendPageContribution`（iframe，`web/settings.html`）和 `FrontendConfigContribution`
（同 id、同 kind）——前者让宿主渲染 iframe，后者继续提供 `schema` / `values` / `actions`，
宿主会把它们并进同一个页面 payload 里给 iframe 用。字段仍然集中在 `_settings_schema()` 一处维护。

```
iframe(web/index.html & web/settings.html)
  ├─ GET  /api/plugins/community.nanami.cover/ui                       ← schema + values
  ├─ POST /api/plugins/community.nanami.cover/ui/cover_settings/config ← 保存设置
  ├─ POST /api/plugins/community.nanami.cover/ui/cover_settings/actions/<action>
  │       返回统一封包：{ message, result: <Python动作返回值>, page }
  ├─ GET  ./queue.json      ← index.html 1 秒轮询（含 6 步进度、engine、voice_label）
  └─ GET  ./downloads.json  ← settings.html 500ms 轮询（实时百分比、MB/s、ETA、镜像源、线程数）
```

token 直接从 iframe 的 `src`（宿主会拼 `shinsekai_bridge_token=`）或同目录 `runtime.json` 取；
"写"接口没有 token 会 403。

**模型管理与高速下载链路（2026-11-29 升级）**：

```
「下载模型」按钮（支持工具栏批量下 & 各模型下拉旁单颗行内下载）
  └─ POST .../actions/download_model
        ├─ 立即在 bridge 进程起后台线程并 ~31ms 非阻塞返回（不再卡住 UI 8 秒等 tqdm）
        ├─ downloads.py 直接做 8 线程 HTTP Range 并发下载（256 KiB 缓冲 + .part/.part.meta 续传）
        │    源优先级：ModelScope 国内 CDN 直连（trust_env=False）→ HF/GitHub 多镜像池 → 官方直链
        │    若某镜像 10s 均速 <150 KB/s（单流 6s <300 KB/s），自动熔断切下一个镜像
        ├─ 每 250ms 原子刷新 web/downloads.json（含 status / percent / speed_bps / eta_sec / host / connections）
        └─ 完成前做 SHA-256 校验与 HTML 误下拦截，完成后清理 .part 与 .nanami-partial 记号

settings.html 顶部「模型下载队列」面板
  ├─ 每 500ms 拉取 ./downloads.json 渲染流光进度条、MB/s、ETA、镜像源与线程胶囊
  ├─ 支持单任务「取消」（94-171ms 断 socket）/「继续」/「重试」及「清除已完成」
  └─ 任意任务完成时自动静默刷新模型就绪状态，同时保留用户尚未点击保存的草稿改动
```

> 按钮动作与下载线程均运行在 **frontend bridge 进程**内；`web/downloads.json` 作为磁盘快照供前端轮询读取，聊天进程点歌不受影响。

---

## 3. 模块地图

| 文件 | 行数 | 职责 | 改这里要注意 |
| --- | --- | --- | --- |
| `plugin.py` | 1541 | 接线：钩子、工具、页面、7 组设置 schema、9 个动作、交付、播放器客户端、跨进程控制 | 所有 `register_*` 在 `initialize()`；动作返回值由宿主包在 `response.result`；`_build_svc_ref` 需透传前端自定义 `ref_name` |
| `cover.py` | 893 | 设置读写（`SettingsStore`）、流水线启动（`CoverRunner`）、解释器/SVC 环境探测、常驻 worker 客户端 | 设置**按行改 yaml**，别换成 `yaml.safe_dump`（会冲掉注释）；新增配置项要同步 `CoverSettings` dataclass |
| `runner.py` | 2097 | 重活主控（`--serve` 常驻 / `--app-root` 一次性）：B站搜索/下载、分离缓存查询、串联分离/去混响、音高、SVC/RVC 换声、响度匹配混音 | 不允许 import 宿主模块；`DEREVERB/SEPARATOR_CATALOG` 首位现为轻量 BS-Roformer；阶段结束要卸显存 |
| `svc.py` | 341 | Seed-VC 宿主侧轻量管理器：自动发现 F 盘 `svc_python`/`svc_repo`/`svc_cache_dir`、旧 venv 便携 Python 3.11 兜底恢复、参考干声扫描与一键合成（去静音+拼 ~9s+归一 `-1 dBFS`）、子进程调度 | 绝不在宿主进程 import torch；探测失败要给出清晰环境诊断信息 |
| `svc_worker.py` | 550 | 独立 44.1 kHz CUDA Seed-VC 推理 worker：SDPA 注意力、FP16 DiT CFM + TF32、FP32 BigVGAN v2、FP32 RMVPE、双轨伴唱 F0 压制、句尾气音 F0 门控（`gate_breathy_f0`）、静音岛跳过 | 严禁把 BigVGAN/RMVPE 降回 FP16；参考音频进 `ref_mel` 前必须校准到 `-21 dBFS`（峰值 `<=0.55`）；严禁恢复全局 `register_anchor` |
| `svc_audio.py` | 83 | 44.1 kHz 音频 I/O、静音裁剪、Active RMS 响度匹配与软限幅（`knee=0.80`, `ceiling=0.95`） | 保持与原曲严格逐样本对齐（帧数不变） |
| `stem_cache.py` | 96 | 按源音频指纹 + 分离/和声/去混响/`sep_overlap` 参数建键的 20 条 LRU 分离产物缓存（`<work_dir>/_stem_cache/`） | 即使 `bypass_cache=True`（跳过成品缓存）仍应复用，实现换音色/调参数 ~60s 快速迭代 |
| `sep_runner.py` | 264 | audio-separator 子进程执行器：新增 `--mode pipeline` 单进程顺序跑分离 → 清显存 → 可选和声 → 清显存 → 去混响，支持 `sep_overlap`（2/4/8） | 名字里带 `vocals` 的文件名不能用来判 stem，仍需精确解析括号 stem 名 |
| `downloads.py` | 1249 | 8 线程 HTTP Range 并发下载器、ModelScope 国内 CDN 直连表（`_MODELSCOPE_FILES`，17 项，覆盖全部 10 个模型）、`start_custom()` 自定义多文件与解压后处理、慢源熔断、SHA-256 校验、250ms `web/downloads.json` 发布 | 国内主机强制 `trust_env=False` 绕开代理；对 `.yaml/.yml/.json` 小文件跳过 `Range: bytes=0-0`；大文件预分配空间前先推送 `source_host` |
| `svc_setup.py` | 485 | 零基础一键配置 SVC 翻唱环境调度器：对接 `Roche233/nanami-cover-svc`（优先拉取远程 `manifest.json`、离线回退内建精确校验表）、6 项一键体检、安全解压 + 原子替换 `svc_venv`/`seed-vc` + 自动合成默认 9 秒参考干声 | 配套打包脚本在 `tools/nanami/pack_svc_bundle.py`；严禁写 C 盘（C 盘剩余 <12 GB 自动阻断提示） |
| `duality.py` | 239 | 三轨分离（主唱/伴唱/伴奏）ONNX 推理端：11 秒分块 + STFT/iSTFT + CUDA EP | 必须在 worker 启动早期挂 `ort-gpu` 到 `sys.path` 最前，否则掉回 CPU |
| `dereverb_trt.py` / `roformer_trt.py` / `sep_trt.py` | 81 / 105 / 106 | 可选的 TRT 推理包装（默认不启用） | 普通用户无需安装 TRT，日常走免 TRT PyTorch 提速路径 |
| `player.py` | 373 | 内置 pygame 播放器：播放列表、进度、暂停、切歌、音量 | 五条硬规则写在文件头，改之前先读 |
| `queue.py` | 257 | 做歌队列（FIFO）+ `web/queue.json` 快照（新增 `engine`/`voice_label` 与排队取消支持） | 快照是 `web/index.html` 唯一队列数据源 |
| `cache.py` | 118 | 成品缓存（按 query/BV + 引擎/音色/参数签名，上限 60 条） | 参数或参考音色变化自动失效重做 |
| `web/index.html` | 1028 | 翻唱控制台：直达点歌表单、SVC/RVC 切换、6 步状态条、Seed-VC 自检、排队取消、失败重试、切歌 | 15s 轮询设置时不可覆盖用户手选的 `svc_ref_audio`（已通过 `refTouched` + `refOptionsSig` 保护） |
| `web/settings.html` | 1385 | 唱歌与 SVC 设置工作台：分类标签、引擎卡片、一键参考干声合成、500ms 实时下载队列、行内单模型下载 | `refSourceDir` 独立于表单 `dirty()` 状态；禁止引入中点符 `·` 作分隔符 |
| `settings.yaml` | 95 | 默认设置 + 注释说明书 | 留空 = 自动探测或默认；注释即文档，别删 |

---

## 4. 一次点歌的完整路径

```
主人（对话「唱一首…」或 web/index.html 直达点歌表单）
  │
  ├─ plugin._on_before_chat / _submit_cover → _submit()
  │     └─ 成品缓存命中（cache.py，且未勾选 bypass_cache）？直接 _deliver；否则进 CoverQueue
  │
  ├─ 队列 worker → CoverRunner.start()
  │     └─ 投喂给 runner.py（常驻 --serve 或按配置启动；注意宿主 runtime 无 torch，
  │        自动解析到带 torch 的运行环境，当前联调机为 F:\shinsekai-2.6.0\tmp\svc_test\...）
  │
  ├─ runner.py 流水线（6 步实时回写 queue.json）
  │     ① 音源获取：B 站搜索（三道闸门：live/DJ/纯伴奏）+ 多节点下载（复用已有 source.wav），或本地文件/直链
  │     ② 分离缓存检查（stem_cache.py）：
  │        按 source 指纹 + separator/karaoke/dereverb/harmony_mode/sep_overlap 查 <work_dir>/_stem_cache/
  │        命中 → 直接跳过 ③④（实测 0.074s，换音色/调参极快！）
  │     ③ 分离 + 和声 + 去混响（单子进程 sep_runner.py --mode pipeline，按 sep_overlap=2/4/8）：
  │        - harmony_mode=keep（默认）或 triple：按 karaoke_model（duality_mix / duality_vocals / Karaoke Roformer）
  │          拆出 主唱（lead）/ 伴唱（backing）/ 伴奏（instrumental）；keep 保留原曲伴唱不进换声直接混回
  │        - harmony_mode=off：仅两轨分离（默认 vocals_mel_band_roformer.ckpt）
  │        - 去混响：只跑主唱轨（默认 dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt，195 MB）
  │        - 阶段间 del + gc.collect() + empty_cache()，产出写入 stem_cache
  │     ④ 音高规划：estimate_median_f0 → plan_pitch（自动模式落舒适带 170-450 Hz 不移调，偏高最多降 2 半音）
  │     ⑤ 换声（二选一，默认 svc）：
  │        [A] Seed-VC 零样本换声（默认，独立子进程 svc_worker.py，44.1 kHz CUDA）：
  │            1. 预处理参考干声：校准至 -21 dBFS Active RMS、峰值 <= 0.55，防解码器饱和破音
  │            2. FP32 RMVPE 提取源/参考 F0 + 双轨伴唱 F0 压制 + gate_breathy_f0 句尾气音防电音 + clean_f0 强音骤降修复
  │            3. 静音岛跳过（保留前奏轻声气音，避免静音段生成杂音）
  │            4. Whisper-small 提取语义 + CAMPPlus 提取说话人向量 + FP16 DiT CFM（默认 30 步 / cfg 0.55，SDPA 优化）
  │            5. FP32 BigVGAN v2 声码器合成 + 0.95 上限保护，输出与源干声严格同帧数的 44.1 kHz wav
  │        [B] RVC 换声（conversion_engine=rvc）：
  │            干声电平归一 → rvc_python（.pth + .index，index_rate 0.3）→ 跑完卸模型
  │     ⑥ 混音与交付：
  │        - svc_mix_mode=auto_loudness（默认）：svc_audio.py 按伴奏 Active RMS 自动匹配人声响度 + 软限幅（knee=0.80, ceiling=0.95），
  │          叠回原曲伴唱（keep 模式）与伴奏输出 44.1 kHz 立体声 final_mix.wav
  │        - fixed_gain：沿用 ffmpeg amix normalize=0 固定增益混音
  │
  ├─ plugin._deliver(job)
  │     ├─ 成品写入成品缓存（cache.py）并复制到 <install>/data/music_cover/
  │     ├─ player.enqueue(path, title) ← 进内置 pygame 播放器
  │     └─ 发完成台词（不带音频，避免和播放器抢通道）
  │
  └─ 页面：每秒写 queue.json → web/index.html 渲染；每 250ms 写 downloads.json → web/settings.html 渲染
```

**播放**：`player.py` 用 pygame 的一条专用声道，同一时刻只有一首；
放完/切歌 → 下一首；进度来自声道的真实位置。

---

## 5. 关键设计决定（以及为什么不能改回去）

| 决定 | 理由 |
| --- | --- |
| 重活在**另一个进程**里跑，用另一套安装的解释器 | 宿主的 runtime 没有 torch；而且模型崩了不能连累聊天进程 |
| 那个进程**常驻**（`runner.py --serve`），一首接一首，不再每首歌重起 | 每首歌要过 3～4 次"解释器 + import + CUDA context"（热盘下每次 5～7 秒），常驻之后每次只剩一次。实测同一首 4:22 的歌：**一次性 139～151 秒 → 常驻 111～116 秒**（省 25～40 秒，17～27%） |
| 阶段模型跑完就卸（`del` + `gc.collect()` + `empty_cache()`） | 8GB 卡上三个模型同时驻留会互相拖死（当年试过"融合模式"：42 秒的活变成 85 秒）。省的是 import 和显存**真占用**；只 `empty_cache()` 不够——库里有循环引用，模型会一直"已分配"（实测每阶段留 886 MB） |
| 请求带 `id`、输出也带 `id` | 常驻进程会同时有"预热线程的日志""上一首的尾巴"，靠 id 才不会混进当前这一首 |
| 超时 / 显存爆了就**杀整个 worker** | 进程内推理只能整进程杀（线程杀不掉）。OOM 之后 CUDA 上下文不一定还干净，`_is_oom()` 命中就直接 `os._exit(3)`，让插件重起一个 |
| 想回到老样子：`NANAMI_COVER_ISOLATE=1` | 分进程那套仍然完整保留（`sep_runner.py` / `rvc_runner.py` 没删），A/B 对比或某个安装上跑不通时用 |
| 分离/去混响**不用** `capture_output`，用 `Popen` 逐行流式读 | 以前 tqdm 被整段吞掉，"进度看日志"其实日志里什么都没有 |
| **不用**宿主的语音通道放歌 | 语音通道有 300 秒上限，她一说话就会把歌顶掉（实测"放一半突然停"） |
| **不用** `PresentationMessage(name="bgm")` | 那类消息**会写进聊天历史**，刷新/重连被重放 ⇒ 三首歌互相插播 |
| 用**循环音效指令**（`effect.loop.start/stop`）失败后，最终选**插件内置 pygame 播放器** | 音效通道要按 key 停，但播放状态还得自己维护；播放器把状态收进一个对象更省心 |
| 切歌走**控制文件**（`data/nanami_cover/control/skip.request`） | 页面动作在 bridge 进程执行，播放器在聊天进程，两个进程没有共享内存 |
| 进度由插件每秒写进 `queue.json`，页面再补差 | 只在"状态变化"时写快照会卡在 0（实测） |
| 设置里模型**留空 = 用默认 Roformer** | 曾经"空串 = 退回旧 UVR"，导致点歌质量突然变差 |
| 音高**偏高最多降 2 半音** | 原来按目标拉到 −10，副歌高音全被压扁 |
| 分离/去混响前面加**重活互斥锁** | 两个 913 MB 模型同时抢 8 GB 显存，两边都慢十几倍 |
| 下载进度**流式**读子进程输出（`Popen` + 逐行解析 tqdm），不再 `capture_output` | 以前 tqdm 被整段吞掉，"进度看日志"其实日志里什么都没有；现在按钮立刻能回真实百分比 |
| 模型状态**在重建页面时现算**（`load_values` 里原地刷新 schema），并给一个「刷新模型状态」按钮 | 宿主只会因为"页面重读"才更新 schema；以前 ⬇→✓ 得重开插件（= 重启应用） |
| 下载前写 `.nanami-partial` 记号、开下前先删半截文件 | audio-separator 直接写最终文件名、且"文件在就跳过下载"，断了会留下一个永远加载失败的文件 |
| 设置页那颗「下载选中的模型」会**等第一条进度样本**（≤8s）才回话 | 不等人就只能说"已开始"，用户看不出到底有没有下；等到了就能说"34%（311/913 MB）" |
| 设置页改成**插件自带的 HTML**（iframe），schema 仍然用宿主这套 | 宿主把"保存 + 动作"全塞在底部固定栏、且 schema 没有按钮字段——只有自己的页面才能把保存放右上角、两颗模型按钮放进「处理步骤」 |
| 设置页**自己写一份 2 秒轮询**，只更新「模型状态」那一栏 | 宿主不会因为"下载进度变了"重新拉页面；轮询要**避开输入框**（脏了/正在打字就只刷状态） |
| 目录里的模型名一律用 **audio-separator 认的文件名** | 曾经的简称（`UVR-De-Reverb`）既下不了也推理不了，而错误只在日志里一闪而过 |
| 分离/去混响跑 **fp16 autocast + TF32**（权重仍 fp32） | 同一首 4:22 的歌：三轨分离 45.4s + 去混响 26.2s + 换声 19.2s + 混音 0.2s ≈ **93s**（老链路 64s）。
老链路对照，同一首 4:22 的歌实测：分离 **41.2→23.9s**、去混响 **26.6→17.9s**（合计 67.8→41.8s）；产出与 fp32 的相关系数 0.999999、差异 RMS 0.02~0.03%（最大样点差 0.0005 ≈ −66 dBFS）。想按 fp32 跑：`NANAMI_COVER_FP32=1` |
| 阶段产出要**验大小和 RIFF 头** | audio-separator 写文件失败只 log 不抛（磁盘满 → 0 字节 wav），一路流到换声才炸 |
| **不开** `cudnn.benchmark`（只在分离那一步临时开） | 它是进程级开关；换声那步形状每首都不一样，一开就 autotune 到死（实测换声 33s → 53s） |
| 默认转向 **Zero-Shot SVC（Seed-VC）**，暂缓虚拟歌姬（SVS） | SVS（DiffSinger/SoulX-Singer）需要精细曲谱与韵律调教，翻唱自然度与表现力明显不如保留原唱情感起伏的零样本 SVC；同时保留 RVC 双引擎切换 |
| Seed-VC **必须**在独立子进程（`svc_worker.py`）跑 | 与分离阶段物理隔离 CUDA 上下文，跑完即彻底释放显存（实测峰值仅 2.26 GB），且支持兼容 F 盘便携 Python 3.11 环境 |
| 参考干声入模前校准到 **`-21 dBFS`（峰值 ≤0.55）** + **BigVGAN/RMVPE 强制 FP32** | 响亮/明亮参考音色会把 Seed-VC 声码器推入饱和削波产生严重电音；仅保留 DiT CFM 为 FP16、声码器与基频提取保持 FP32，实测 `>=0.95` 削波 2,910 → 0 且几乎无速度损失 |
| **句尾气音保护**：禁用 `clean_f0` 全局 `register_anchor`，增加 `gate_breathy_f0` | 全局 `0.85 * p75` 锚点会把正常低音与气音尾音错误倍频成金属电音；改为 RMVPE 阈值 `0.08` + 弱音量低置信度置零 + 强音骤降 `>= 6.5 ST` 才修，句尾误倍频 30 → 0 |
| **免 TRT 提速组合**：`sep_overlap=2` + 单子进程 `--mode pipeline` + `stem_cache.py` | 普通用户安装 TensorRT 成本过高且 8 GB 卡易踩兼容坑；免 TRT 方案零门槛，实测全曲分离+去混响从 210.6s 降到 80.2s（2.63×），换音色/调参数二跑命中缓存仅 0.074s |
| 下载器改走 **8 线程 HTTP Range + ModelScope 国内直连（`trust_env=False`）** | 原先调用 `sep_runner` 解析 tqdm 存在 8s 阻塞、无实时网速/ETA 且单线程极慢；本地代理（如 `127.0.0.1:10808`）反而把国内源与 HF 镜像拖慢到 10-20 KB/s，对 `modelscope.cn` 强制直连 + 多镜像慢源自动切源后实测可达 9.2-12+ MB/s |

---

## 6. 踩过的坑（排障时先看这张表）

| 现象 | 真因 | 现已如何避免 |
| --- | --- | --- |
| 「所有音源都拿不到（8 个）：HTTPError: 567」 | 两个原因叠在一起：① B 站 CDN 会偶发 567（风控）且对匿名流量限速到 60~200 KB/s；② 我们的下载器**判定太急**——只给 6 秒热身、低于 90 KB/s 就换节点，把"前几秒慢但能爬起来"的好节点全判死了（实测同一节点下一轮 520 KB/s） | 热身 6→15 秒、下限 90→20 KB/s、单节点 240 秒总时限；567/5xx 等 2 秒重试一次；另外**同一首歌以前下过就直接复用** `<work_root>/<BV>_*/download/source.wav`，根本不再碰 CDN |
| `Model file dereverb_bs_roformer_... not found in supported model files` | audio-separator 的模型名单写死在它自己的 models.json 里，新模型（anvuew 的 BS-Roformer 去混响）不在名单里 | runner 里 `register_extra_models()` 运行时补名单（只补本地确实存在的文件） |
| 三轨分离在 worker 里跑出 418s（单独跑只要 45s） | audio-separator 初始化时就 import 了 onnxruntime（CPU/DirectML 那份），之后再往 `sys.path` 插 GPU 版也没用 | `prefer_onnxruntime_gpu(root)` 在 worker 启动、任何重活 import 之前就插路径；日志会打印 `CUDAExecutionProvider` |
| 换声后人声偏小 | 三轨分离的主唱电平只有老链路一半 | 去混响后按「0.59 × 伴奏 RMS」归一化（峰值 ≤0.95） |
| 一首歌跑完显存还挂着 2.3 GB，整首峰值顶到 7.4 GB | `del sep` 之后模型并没真释放：audio-separator / rvc-python 内部有**循环引用**（Separator ↔ model_instance 之类），引用计数归不了零，模型一直是"已分配"状态——实测每个阶段结束还挂 **886 MB**，`torch.cuda.empty_cache()` 只能清缓存池、对这种"还被引用着"的一块也拿不回来 | `_free_gpu()` 里先 `gc.collect()` 再 `empty_cache()`：每阶段结束 886 MB → **8 MB**；整首峰值 7.4 GB → **6.5 GB**；每首结束残留 2.3 GB → **1.2 GB**（剩的是 worker 的 CUDA context，正常） |
| 把分离模型整个 `.half()` → `mat1 and mat2 must have the same dtype, but got Float and Half` | 模型的 forward 里自己做 STFT，窗函数是 fp32，混着半精度权重就冲了 | 用 `torch.autocast("cuda", float16)` 只包前向，权重留 fp32 |
| `overlap` 调小反而更慢 | 这条 Roformer 路径把 `overlap` 当**秒**用（`step = min(overlap*sr, chunk_size)`），不是"倍数"；调小＝步进更小＝块更多 | 想要快就别动它；`lean` 模式靠"块更小"省显存，代价是块数变多 |
| 换声报 `av.error.InvalidDataError: Invalid data found when processing input` | 上游 wav 是 **0 字节**：audio-separator 写文件失败时只 `logger.error`（`[Errno 28] No space left on device`）**不抛异常**，照样返回"成功" | 每个阶段跑完 `_check_stems()` 验大小和 RIFF 头，不合格当场报错 → 走原来的兜底（退回 UVR / 跳过去混响） |
| 一首歌要等两三分钟，其中一大截是"白等" | 每首歌要过 4 次"解释器 + import + CUDA context"（runner 自己、分离、去混响、换声各一次） | 重活进程常驻（`--serve`），import 只付一次；模型仍阶段间卸载。实测 139～151s → 111～116s |
| 常驻进程的日志串到别的歌里 | 预热线程、上一首的尾巴都往同一个 stdout 写 | 每条输出带 `id`；插件只收本任务 id 的行 |
| 常驻进程卡住，主线程一直等 | 只读 stdout 的 `readline()` 会一直阻塞到有输出 | 专用读线程 + 队列，主线程按 deadline 取（`queue.get(timeout=…)`） |
| 常驻进程的 stderr 没人读 → 卡死 | audio-separator 的 tqdm 刷 stderr，管道灌满子进程就卡在 write 上 | 起一个 stderr 抽干线程，过滤掉进度条噪音 |
| 显存爆一次之后下一首也一直失败 | 进程内推理崩过，CUDA 上下文不一定还干净 | `_is_oom()` 命中就 `os._exit(3)`，插件下一首自动重起 worker |
| 日志停在「分离人声/伴奏（audio-separator）」后什么都没有 | Roformer 在同进程跑，913 MB + 宿主模型把 8 GB 显存挤爆，进程无声消失 | 起模型前报显存 + 阶段间卸模型；真崩了插件能看到进程退出并报错 |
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
| 点了「下载模型」不知道有没有下 | 下载子进程的输出被 `capture_output=True` 整段吞掉（tqdm 刷在 stderr 上） | `downloads.py` 用 `Popen` 逐行流式读、解析百分比；按钮等第一条样本再回话 |
| 「⬇ 变 ✓」看起来非得重启 | 标签是"读页面时才算"的，而设置页不轮询、也没有"再读一次"的按钮，下完之后界面上没有任何东西会变 | 保留 `_settings_values` 里的原地刷新（`cached[:] = fresh`），再加「刷新模型状态」按钮；动作返回的页面本身也会重建 |
| 模型下过了却用不了 | audio-separator 直接写最终文件名，断了留下半截；下次它"文件在就跳过下载" | 下载前写 `.nanami-partial` 记号，再下时先删半截文件；带记号的一律按"没下完"处理 |
| 下载失败但日志里没有原因 | `sep_runner.py` 的下载分支用了没导入的 `traceback`（NameError 把 error 行也吞了） | 补上模块级 `import traceback`；失败原因现在进状态文案，不只进日志 |
| 下到 99% 又跳回 4% | 主文件下完，audio-separator 接着抓一个几 KB 的 yaml，那条 tqdm 把 total 覆盖了 | `_apply` 只认"更大的 total"，百分比只增不减 |
| 设置页的按钮改不到位置 | 宿主的 schema 页面把保存/动作统一放在底部固定栏，schema 里也没有按钮字段 | 设置页改成插件自带 HTML（iframe）；宿主仍提供 schema/values/actions |
| 选「UVR-De-Reverb」这类模型下不了 | 目录里写的是简称，audio-separator 只认文件名（`UVR-De-Reverb-aufr33-jarredou.pth`） | 目录的 value 统一改成真实文件名（下载和推理都靠它对上） |
| Seed-VC 翻唱 `BV1S1mHYBEDR` 出现明显电音/破音（`15,040` 样点 `>=0.95`，`200,568` 次 `>0.25` 跳变） | `Archetype` 等响亮明亮参考干声 Active RMS 达 `-8.2 dB`，进入 `ref_mel` 与 FP16 BigVGAN 后大面积过载削波 | `svc_worker.py` 在送入 `ref_mel` 前将参考干声校准至 `-21 dBFS`（峰值 ≤0.55）、输出限幅 `0.95`，BigVGAN 与 RMVPE 切回 FP32，默认参数改为 `steps=30 / cfg=0.55`（实测 `>=0.95` 削波 2,910 → 0，跳变 -95.4%） |
| 整首基本自然，但**句尾带气音处仍冒出电音** | 逐帧 RMVPE 分析证实两处元凶：① `clean_f0` 全局 `register_anchor`（`0.85 * p75`）把低音与尾音盲目倍频（如 230 Hz → 461 Hz）；② `thred=0.03` 与无门控 `smooth_f0_glitches` 把 `conf=0.01-0.04` 气音桥接成 350 Hz 金属抖动 | 引入 `frame_rel_db`、`gate_breathy_f0`（`thred=0.08`，`rel_db<-16 dB` 且 `conf<0.22` 或 `rel_db<-24 dB` 且 `conf<0.38` 置零，清 1-2 帧毛刺），限定 `smooth_f0_glitches` 仅作用于强元音，并关闭全局 `register_anchor` 仅修强音 `>=6.5 ST` 骤降（句尾误倍频 30 → 0） |
| 翻唱一首歌要 4-5 分钟（`274.4s`），远慢于早期 RVC | 耗时剖析显示 77%（`210.6s`）耗在两个独立子进程的 PyTorch 分离（`107s`）+ 900 MB Mel-Roformer 去混响（`103.6s`），且两者都硬编码 `overlap=8`；Seed-VC 实际只占 `57.4s` | 新增 `sep_overlap`（默认 `2`）、单子进程 `sep_runner.py --mode pipeline`、轻量 BS-Roformer 去混响（195 MB）与 `stem_cache.py` 20 条 LRU 分离缓存（冷跑 210.6s → 80.2s，缓存命中 0.074s） |
| 模型下载进度条卡顿、且速度仅 `11 KB/s`（预计 15 小时） | ① 旧下载走子进程 tqdm 文本解析 + 同步等 8s；② 用户本机系统代理（`127.0.0.1:10808`）把 `hf-mirror.com` / `gh-proxy.com` 限速到 10-20 KB/s | 改为直接 8 线程 HTTP Range + 250ms 写 `web/downloads.json` + 500ms 前端轮询；新增 ModelScope 国内 CDN 直连（`trust_env=False` 绕开代理）+ 多镜像慢源自动切源（实测跃升至 9.2-12+ MB/s） |
| ModelScope 下载小 `.yaml` 配置文件校验失败或只下到 1 字节 | ModelScope Git HTTP 接口对小文件收到 `Range: bytes=0-0` 探测请求时返回 HTTP 200 但仅 1 字节，导致误判文件大小 | `downloads.py` 对 `.yaml` / `.yml` / `.json` 等小配置文件跳过 Range 探测，直接走流式下载 + SHA-256 校验 |
| `tmp/svc_test/venv/Scripts/python.exe` 在某些时刻报找不到 C 盘基础 Python | 旧 venv 的 `pyvenv.cfg` 指向不存在的 C 盘路径 | `svc.py::resolve_svc_python` 自动回退到 `tmp/svc_test/cache/tmp/python311_v2/python.exe` 并注入 `PYTHONPATH=tmp/svc_test/venv/Lib/site-packages` |
| 点歌台 `web/index.html` 每 15 秒轮询把手动选好的 SVC 参考音色重置回默认 | `syncSettings()` 重建下拉选项时未记录用户主动修改状态 | 引入 `runtime.refTouched`、`runtime.selectedRef`、`refOptionsSig`，下拉聚焦时跳过重建，切换时同步触发 `runSvcProbe(true)` |
| 设置页选择参考音频目录会误触发「未保存改动」提示，或自定义参考名未生效 | `refSourceDir` 曾混入 `state.draft`；`plugin.py::_build_svc_ref` 曾忽略前端传来的 `ref_name` | 将 `state.refSourceDir` 与 `state.draft` 解耦；`_build_svc_ref` 透传 `name=custom_name` 给 `svc.build_reference_audio` |
| 联调开发注：Windows 下 `cospan send` 单独执行立即退出，或 `cospan-dsh` 报 `unknown option '--permission-mode'` | Windows Job Object 会在命令退出时终止分离进程；本地 `dsh` CLI 不支持全局配置注入的 `--permission-mode` | 派单 `codex` 时在同一条后台命令中串联 `cospan send` 与 `cospan wait <id>`；需派单优先使用 `cospan-codex` |

---

## 7. 配置项（`settings.yaml`，都在「唱歌与 SVC 设置」页里能改）

| 键 | 含义 | 默认 |
| --- | --- | --- |
| `enabled` | 总开关 | `true` |
| `character_name` | 用谁的身份唱 | 七海千秋 |
| `app_root` / `runner_python` | 重活流水线安装目录与解释器 | 留空 = 自动探测 |
| `svc_python` / `svc_repo` / `svc_cache_dir` | Seed-VC 独立解释器、仓库路径与 F 盘缓存目录 | 留空 = 自动探测 F 盘现有环境 |
| `conversion_engine` | 换声引擎：`svc`（零样本 Seed-VC）或 `rvc`（训练模型） | `svc` |
| `svc_ref_audio` | Seed-VC 参考干声路径（留空自动选七海 9 秒参考干声） | 空 |
| `svc_steps` / `svc_cfg_rate` / `svc_f0_clean` | Seed-VC 扩散步数（10-50）/ 引导强度（0-1.5）/ 音高净化与句尾气音保护 | `30` / `0.55` / `true` |
| `svc_mix_mode` | 混音响度模式：`auto_loudness`（伴奏有效响度匹配）或 `fixed_gain`（固定增益） | `auto_loudness` |
| `source` / `pick_index` | 默认音源（`bilibili` / `local` / `youtube`）与搜索序号 | `bilibili` / `0` |
| `skip_uvr` / `skip_rvc` / `skip_deecho` | 分离 / 换声 / 去混响三道开关 | 全 `false` |
| `separator_model` | 两轨分离模型（`harmony_mode=off` 或需要完整人声时使用） | `vocals_mel_band_roformer.ckpt` |
| `sep_overlap` | 分离/去混响速度档位：`2`（快速，免 TRT 推荐）/ `4`（均衡）/ `8`（精细） | `2` |
| `harmony_mode` | 和声处理：`keep`（三轨保留原曲伴唱直接混回，默认）/ `triple`（三轨丢弃伴唱）/ `off`（老两轨链路） | `keep` |
| `karaoke_model` | 主唱/伴唱拆解方式：`duality_mix` / `duality_vocals` / Karaoke Roformer `.ckpt` | `duality_mix` |
| `dereverb_model` | 去混响模型（195 MB BS-Roformer SDR 22.5 为默认） | `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` |
| `model_dir` | 分离/去混响模型缓存目录（留空跟 `app_root/data/models/uvr_models` 走） | 空 |
| `rvc_model` / `rvc_index` / `rvc_index_rate` | RVC 换声模型 / 索引 / 贴合度（仅 `conversion_engine=rvc` 使用） | `XC5.pth` / `XC5.index` / `0.3` |
| `pitch_mode` / `pitch_target_hz` / `pitch_max_shift` | 音高策略（`auto` / `off` / 具体半音数）与舒适带配置 | `auto` / `300` / `24` |
| `vocal_gain` | 自动匹配微调倍率（0.6-1.6）或固定增益混音倍率 | `1.3` |
| `cache` / `timeout` | 成品缓存开关 / 单首超时上限（秒） | `true` / `900` |
| `deliver_audio` / `play_channel` / `done_speech` | 交付开关 / 通道（`effect` / `voice`）/ 完成台词 | `true` / `effect` / 「唱好了……《{title}》。你听着。」 |

> 注意：用户本机运行中的 `F:\shinsekai-2.6.0\data\nanami_cover\settings.yaml` 独立于插件默认模板，改动插件默认值不会粗暴覆盖用户已保存的线上配置。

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

**下载相关的日志**分两处：点歌（聊天进程）写 `logs/main.log`；
设置页动作和下载进度跑在 **bridge 进程**里，写 `logs/frontend-bridge/<时间戳>.jsonl`：

```
nanami_cover: 开始下载模型 vocals_mel_band_roformer.ckpt → …\uvr_models
nanami_cover: 下载 vocals_mel_band_roformer.ckpt：34%（311 MB/913 MB）
nanami_cover: 模型下好了 vocals_mel_band_roformer.ckpt（913 MB，用时 132s）
nanami_cover: 模型下载失败 …（原因会同时进设置页的「模型状态」那一栏）
```

**现成的诊断工具**（都在 `tools/nanami/`）：

| 脚本 | 用途 |
| --- | --- |
| `cover_probe.py` | 宿主接线自检（插件是否加载、页面是否注册、点歌是否被识别） |
| `vram_doctor.py [--sample 20]` | 显存体检：谁在占、占多少，边点歌边采样 |
| `cover_skip_probe.py` | 从"页面视角"验切歌路由（cookie / 无凭证 / `?token=` 三种） |
| `cover_audit_trigger.py` | 拿真实聊天记录回放，看哪些话没被识别成点歌 |
| `cover_settings_shot.py` | 用 headless Chrome/Edge 给「唱歌设置」页拍一张 `tmp/settings-preview.png`，肉眼验布局 |
| `cover_duality_probe.py --input … [--clip 30] [--overlap 0.25]` | 单独跑三轨分离：量速度、确认 provider、把 `lead/backing/instrumental` 拆出来听；接缝有咔哒就调 `--overlap`。**要用流水线那个解释器跑** |
| `cover_rvc_profile.py --runner-python … --input … --model …` | 量换声这一步：冷启动子进程 vs 常驻稳态、hubert / net_g / f0 各占多少（决定要不要上 ONNX/TensorRT） |
| `cover_pipeline_bench.py --runner-python … --app-root … --source …` | 整条流水线 A/B：一次性（分进程）vs 常驻 worker 第一首/第二首，输出总墙钟 + 各阶段明细（改前存一份、改后跑一份就知道省了多少） |
| `cover_roformer_check.py --runner-python … --mix … --vocals …` | 分离/去混响的**质量门**：同一份音频跑 fp32 和 fp16，比墙钟也比波形（相关系数 / 差异 RMS），顺带验证 fp16 有没有把音质弄坏 |

**测试**（十套，改完必须跑）：

```bash
./runtime/python.exe tools/nanami/cover_selftest.py              # 触发词、闸门、模型状态、下载进度、导入齐全
./runtime/python.exe tools/nanami/cover_pitch_test.py            # 音高策略（含"高音不被压"回归）
./runtime/python.exe tools/nanami/cover_player_test.py           # 播放器状态机（暂停/切歌/不回退）
./runtime/python.exe tools/nanami/cover_queue_test.py            # 做歌队列与快照
./runtime/python.exe tools/nanami/cover_cache_test.py            # 缓存键与失效
./runtime/python.exe tools/nanami/cover_lock_test.py             # 重活互斥锁
./runtime/python.exe tools/nanami/cover_delivery_test.py         # 交付：进播放器、台词不带音频、自愈
./runtime/python.exe tools/nanami/cover_page_test.py             # 点歌台页面渲染（node 跑页面里的 JS）
./runtime/python.exe tools/nanami/cover_settings_page_test.py    # 设置页渲染 + 按钮位置 + 保存/动作请求
./runtime/python.exe tools/nanami/cover_settings_host_test.py    # 宿主侧：iframe 页面的 schema/values/保存/动作
```

`cover_selftest` 里和模型/进程相关的几组用例，坏了先看它们：

| 用例 | 盯的是什么 |
| --- | --- |
| `case_protocol` | 常驻协议：ready / 带 id 的输出 / **第二首复用同一个进程**、日志不串 |
| `case_download_action` | 已下好的不重复起、缺的才起下载 |
| `case_model_status` | ✓/⬇ 与真实文件对得上；`⬇ 46%` 能进下拉；带记号算"没下完"；「刷新模型状态」返回最新状态 |
| `case_download_stream` | 用一个假 sep_runner 刷 tqdm，验进度真的流出来、收尾成 done、记号清掉、小文件不回退进度 |
| `case_download_timeout` | 卡死不吐字节时看门狗会杀掉它，状态变"失败"、记号留着等重下 |

那两个 `cover_settings_*_test.py` 是 0.8.1 时加的：一个用 DOM 桩跑页面 JS，另一个借宿主 `frontend_bridge_core.plugin_ui` 验 iframe 页面读写。注意其中部分断言仍面向 0.8.1 旧按钮与 tqdm 下载接口，后续改造完需同步更新用例。

**2026-11-29 里程碑实测验收记录（已全部通过）**：

| 验证项 | 方法 / 产物路径 | 关键结果 |
| --- | --- | --- |
| 语法与编译检查 | `F:\shinsekai-2.6.0\runtime\python.exe -m py_compile plugins/nanami_cover/*.py` + 前端 JS 语法校验 | 全部 16 个 `.py` 与 `web/index.html`、`web/settings.html` 零报错 |
| Seed-VC 环境探测 | `svc_worker.py --probe` | `torch 2.5.1+cu124`、`cuda: true`、`seed_vc: true`、`NVIDIA GeForce RTX 4070 Laptop GPU` |
| SVC 单步 GPU 冒烟 | `tmp/nanami_cover_backend_verify/smoke_plugin_svc.wav` | 47.0s，双轨伴唱压制生效，精确 `352,800` 样点 @ 44.1 kHz，峰值保留显存 `2,264 MiB` |
| 全链路 Runner 冒烟 | `tmp/nanami_cover_backend_verify/pipeline/.../final_mix.wav` | 46.8s，Roformer 分离 + 去混响 + Seed-VC + Active RMS 响度匹配立体声（`-16 dBFS`，精确 `352,800` 帧） |
| 电音/削波修复 A/B | `BV1S1mHYBEDR` 副歌 20s（`88.575-108.575s`），`tmp/nanami_cover_backend_verify/ab_metrics.json` | `>=0.95` 削波 `2,910 → 0`（-100%）；`>=0.90` `9,638 → 71`（-99.3%）；`>0.25` 跳变 `30,195 → 1,388`（-95.4%）；`4-14 kHz` 占比 `4.36% → 3.03%` |
| 句尾气音 F0 防电音 | `BV1S1mHYBEDR` 前 90s RMVPE 逐帧对比 + 合成副歌掉八度回归 | 句尾误倍频 `30（总计 74）→ 0`，超低置信度有声帧 `23 → 8`；真掉八度（392→196→392 Hz）仍正确修回 392 Hz |
| 免 TRT 速度基准 | 整首 205.2s `BV1S1mHYBEDR`，`tmp/nanami_cover_speed_verify/benchmark-results.json` | 冷跑 `sep_overlap=2`（仍用 900 MB Mel-Roformer 去混响）：`210.6s → 80.22s`（**2.63× 加速**，峰值显存 `5,424 MiB`，精确 `9,048,615` 帧）；二跑即使 `bypass_cache=True` 命中 `stem_cache` 仅 **`0.0736s`** |
| ModelScope 多线程实网下载 | 实网下载 `model_bs_roformer_ep_317_sdr_12.9755.ckpt` 与 `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` + `.yaml` | 速度达 **`9.2-12+ MB/s`**（去混响 195 MB 实测 **18.62s / 11.91 MB/s**），8 线程并发正常，SHA-256 校验通过 |
| 零基础一键 SVC 资产包与实网验收 | `tools/nanami/pack_svc_bundle.py` 隔离验包 + `Roche233/nanami-cover-svc` 实网全量校验 | 2.70 GB 绿色运行时包（39,700 文件，含便携 Python 3.11 / PyTorch CUDA 12.4 / audio-separator / Seed-VC / 静态 `ffmpeg 8.1.1`）纯 `zipfile` 69.7s 隔离解压且 `svc_worker --probe` 全绿；魔搭 10/10 资产 Range 206 与字节数全部匹配；`campplus` 实网 **2.80s / 11.29 MB/s** 命中 `cached_snapshot`；运行时包 8 线程实测 **9.81 MB/s** 且毫秒级取消保留断点 |

---

## 9. 已知限制与下一阶段路线图

### 9.1 下一阶段优先事项（可直接接手）

1. **零基础新机真机试跑验收（可选）**：
   - 魔搭仓 `Roche233/nanami-cover-svc` 与 `Roche233/dereverb-bs-roformer-anvuew-sdr-22-5050` 均已实网验通；可在空目录或另一台干净 Windows 机器上点击设置页「一键配置 SVC 翻唱环境」走完一次全自动部署并试唱一首。
2. **强和声曲目主唱隔离与新手和声策略**：
   - 待后续处理和声模型时，对比 Duality 三轨 vs 纯 PyTorch 的 `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`（已在魔搭满速下载，免 `ort-gpu` 572 MB 依赖），决定零基础默认和声模型。
3. **旧测试脚本同步与发版整理**：
   - 更新 `tools/nanami/cover_*_test.py` 以覆盖 SVC、11 个前端动作、`svc_setup.py`、8 线程 `downloads.json` 与 `stem_cache.py`；
   - 发版前同步升 `plugin.json` 版本号（如 `0.9.0`）并更新 `README.md`；确认不再需要回溯数据时可清理 `tmp/svc_bundle_upload/`、`tmp/nanami-cover-svc/`、`tmp/nanami_cover_*_verify/`。

### 9.2 已知架构限制（长期项）

1. **播放控制偏轻量**：点歌台已有直达点歌、排队取消、失败重试、切歌；播放器暂停/继续与音量精细控制仍在设置页，播放器为单声道硬切（无交叉淡入淡出），进度依赖秒级 `queue.json` + 前端补差。
2. **进程内推理只能整进程杀**：常驻 worker 卡死或 OOM 时需整进程退出重启；如需按阶段精确隔离可设置 `NANAMI_COVER_ISOLATE=1`（但每首歌会多付子进程启动开销）。
3. **TensorRT 仍非默认项**：8 GB 显卡完整调研与重建步骤留档在 **§11**；换 12-16 GB 以上显卡再评估启用。
4. **Duality 三轨分离限制**：ONNX 图写死 11 秒块（T=1100，25% 重叠），仅支持 CPU/CUDA（不支持 DML），且需提前挂 `ort-gpu`。
5. **缓存策略**：成品缓存上限 60 条（`cache.py`），分离缓存上限 20 条（`stem_cache.py`），均为 LRU 淘汰，不做按天过期清理。
6. **下载器进程归属**：下载任务运行在 bridge 进程内，bridge 重启后内存中任务表重置，未完文件会保留 `.part`/`.part.meta` 与 `.nanami-partial`，用户点「继续/重下」可从断点恢复。

---

## 10. 交接给你的第一小时

1. 跑 `F:\shinsekai-2.6.0\runtime\python.exe -m py_compile plugins/nanami_cover/*.py` 与 `svc_worker.py --probe`，确认语法干净、CUDA 与 Seed-VC 就绪。
2. 打开「唱歌与 SVC 设置」（`web/settings.html`）：
   - 点一次「检查 Seed-VC」确认 GPU / 5 组基础权重状态；
   - 检查默认参考干声，或用「一键合成参考干声」从角色音频目录生成一条 9 秒参考干声；
   - 随便选一个未下载的 Roformer 模型点单颗下载按钮，确认顶部「模型下载队列」在 500ms 内实时刷出百分比、MB/s（ModelScope 源应为数 MB/s）、ETA，并可正常取消/恢复。
3. 打开「翻唱控制台」（`web/index.html`）：
   - 在直达点歌表单输入 B 站 BV 或本地音频，选择 `SVC` 与参考干声提交；
   - 观察 6 步流水线状态条依次走完 `音源 → 分离 → 去混响 → 音高 → 换声 → 混音`，并在完成后自动入队播放；
   - 勾选 `bypass_cache` 换另一条参考干声重跑同一首歌，确认日志显示命中 `stem_cache`（分离+去混响 <1s），整首约 1 分钟完成。
4. 试听成品重点关注两点：① 副歌高潮无削波破音；② 句尾气音自然收尾无金属电音。
5. 切记硬盘红线：**`C:` 空间紧张（仅剩 ~3.7 GB）**，任何新增模型、临时 wav、HF/ModelScope 缓存务必落在 `F:`。

---

## 11. TensorRT 优化架构（代码已下线，设计留档）

> 状态：**0.8.0 起代码被删除**（`trt_roformer.py` / `cover_trt_build.py` / 引擎文件 / `tensorrt` 包都清了）。
> 这一节把当时的设计、实测数字、失败点、复兴步骤全留下来——换台大显存的卡，可以照这个重建。

### 11.1 一句话结论

**能编、能跑、快 2~3 倍，但在这台机器（8 GB + TRT 10.x）上拿不到"既快又准"的引擎：**
fp16 引擎快（202 ms/块）但数值错（mask 平均误差 5.8%、23% 元素偏差 >0.01，听感是"某几段人声没了"）；
fp32 引擎数值完美（0.05%）但要 5.7 GB workspace，建出来之后**运行 48 秒/块**（比 PyTorch 慢 20 倍）。

### 11.2 架构（三层，可照抄）

**第一层：可导出核心 `RoformerCore`** —— 只把 STFT 之后那一段交给 TRT

```
输入 bands : [b, T, F_band*2]      ← 调用方先做 torch.stft + freq_indices gather
  band_split → [b, T, F_band, dim]
  for time_tf, freq_tf in layers:      # 时间/频率注意力交替
      rearrange "b t f d -> b f t d" → pack → tf → unpack → 还原
  masks = stack([fn(x) for fn in mask_estimators], dim=1)   # 每个 stem 一个 MLP
输出 masks : [b, n, F_band, T, 2]

调用方（torch）负责：STFT → gather → core → scatter_add_ → 乘回频谱 → ISTFT
```

为什么这么切：实测 **STFT + ISTFT 只占 0.1%**，而它们在 forward 里（TRT 接不了）、
`scatter_add_` 用运行期索引也接不了；把它们留在 torch 只花 0.1% 的时间，却让导出变得干净。
拆得对不对的判据：用 `RoformerCore` 顶掉原模型 forward 的中段，**整段输出最大样点差 0**（逐位一致）。

**第二层：引擎构建（离线，与运行解耦）**

```
engine_path = <model_dir>/trt/<模型名>.<块长>.<精度>.engine
meta.json    = {tensorrt: "10.13.3.9", model, chunk, frames, bands, precision, built_at, gpu}
engine_usable(engine, chunk) = 文件在 && meta.tensorrt == 本机 trt.__version__ && meta.chunk == chunk
```

- 键里必须带**块长**（Roformer 的 T 由 `dim_t` 决定：vocals 485100、去混响 352800/448000）和**精度**；
- `meta.tensorrt` 是**硬门禁**：TRT 版本一变，引擎直接忽略并回退 PyTorch（否则会算出垃圾）；
- 构建要在**只 import tensorrt 的干净进程**里跑：TRT 的 builder 会按最坏情况预留 workspace
  （实测某个 tactic 要 5.67 GB），和 torch 的显存池挤在一起时连 1 KB 都申请不到；
  干净进程里 7 GB workspace + 16.6 分钟能编出一个 876 MB 的 fp32 引擎。

**第三层：运行时接线（可回退）**

```python
def make_trt_forward(net, runner):
    def forward(mix, target=None):
        stft_real = torch.view_as_real(torch.stft(...))          # torch
        bands = core_input(stft_real, net.freq_indices)          # torch
        masks = runner(bands)                                    # ← TensorRT
        masks = masks.to(stft_real.dtype)
        summed = zeros_like(...).scatter_add_(2, indices, masks)  # torch
        weighted = expanded * (summed / denom.clamp(min=1e-8))   # torch
        return torch.istft(...)                                  # torch
    return forward
```

三条硬性要求（都是踩坑踩出来的）：

1. **必须用 `torch.cuda.current_stream()`**，不要自建 stream。自建 stream 时 TRT 读输入和
   torch 写输入之间没有同步，表现为"某一段人声缺失"（实测 60s 窗口 corr 0.673、RMS 掉 40%）。
2. **`runner.__call__` 用 `execute_async_v3` + `set_tensor_address`**，输入输出都自己 allocate
   （`masks = torch.empty(ctx.get_tensor_shape("masks"))`），别用老的 `execute_v2`。
3. **用完必须 `close()`**：`net.forward = 闭包` 会形成 net→闭包→net 的循环引用，
   而 TensorRT 的显存**不在 torch 分配器里**（`empty_cache()` 管不到），不还回去会把换声挤到
   共享显存上——实测换声 21s → **219s**。`close()` 要做：还原 forward、丢 engine/context、
   `gc.collect()`、`empty_cache()`。

### 11.3 实测数字（同一首 4:22 的歌，RTX 4070 Laptop 8 GB）

| 配置 | 数值（vs PyTorch） | 每块 11s | 备注 |
| --- | --- | ---: | --- |
| PyTorch fp32 | 基准 | ~3400 ms | |
| PyTorch fp16 autocast | 最大差 0.0036（0.08%） | ~1144 ms | 现在是线上用的这档 |
| **TRT fp16 引擎（裸 ONNX）** | 平均误差 **5.8%**，坏元素 **23%** | **202 ms（5.67×）** | 快但声音坏 |
| TRT fp32 引擎（干净进程建） | 最大差 0.013（**0.05%**） | **48463 ms** | 准但废 |
| Torch-TensorRT 混合精度 @256 帧 | 1.13%，坏元素 0.00% | 59 ms（7.14×） | 尺寸不对，生产要 1101 帧 |
| Torch-TensorRT @1101 帧 | — | — | 建不起来（见 11.4） |
| 拆件：band_split | 0.016% | 3.0 ms（2.33×） | |
| 拆件：mask_estimators | 0.035% | 40.9 ms（1.34×） | |
| 拆件合计 | — | 61 ms / 730 ms | 只占 8% 的时间，不值得 |

整首折算（若一切顺利）：分离 23.9 → 10.9s、去混响 18.2 → 8.7s，一首歌省约 20 秒。

### 11.4 三个死结（每个都有复现证据）

1. **ForeignNode / Myelin 融合**：`{ForeignNode[addmm…[SHUFFLE]-[aten_ops._reshape_copy]]}`
   → `Could not find any implementation`。上游同类问题：
   [pytorch/TensorRT#3307](https://github.com/pytorch/TensorRT/issues/3307)、
   [#4381](https://github.com/pytorch/TensorRT/issues/4381)（官方绕法是 `torch_executed_ops`，
   但 2.7.0 上会触发 `cannot pickle 'PyCapsule'`）、
   [#4897](https://github.com/pytorch/TensorRT/pull/4897)（TRT 11.x 还在修这类）。
2. **builder workspace**：某些 fp32 tactic 要 5.67 GB，8 GB 卡给不出来就退化；
   报错是那句很误导人的 `Requested size was 1024 bytes`（不是"卡满了"，是预留失败）。
3. **fp16 数值**：真实频谱峰值 300+，整条链算在 fp16 里（PyTorch autocast 会把归一化/softmax 留 fp32），
   注意力 softmax 溢出 → mask 坏 → 分离结果缺段。

### 11.5 换到大卡之后怎么重启（步骤清单）

1. 装 TRT（**版本必须和 torch-tensorrt 对齐**，差一个 minor 就会 `No module named 'tensorrt.plugin'`；
   Windows wheel 里这个子模块本来就没打包，可以用
   `sys.modules["tensorrt.plugin"] = importlib.import_module("tensorrt_bindings.plugin")` 兜住）。
2. 复建 `trt_roformer.py`：`RoformerCore` / `core_input` / `export_onnx` / `build_engine(mixed=…)` /
   `TrtRunner` / `make_trt_forward` / `install_trt_forward` / `engine_path` / `engine_usable`。
3. 导出用 `torch.onnx.export(..., dynamo=False, opset=17, do_constant_folding=True)`，
   导出前把 `Attend.flash` 全关（SDPA + `sdp_kernel` 上下文导不进去，数学上等价）。
4. 建引擎：干净进程 + `workspace 6~7 GB`；fp16 先建，能用再试 fp32。
5. **两道门必须过**（缺一不可）：
   - 数值门：真实音频块上 `mask` 平均相对误差 < 0.5%，且 **>0.01 的元素占比 ≈ 0**；
   - 速度门：≥2× PyTorch fp16，且**整首**跑完不崩。
6. 接线后跑整首 A/B（10 秒窗口比 RMS + 相关系数，脚本见 §8），**任何一段 corr < 0.95 就不要开**。
7. 开关留在环境变量后面（`NANAMI_COVER_TRT=1`），默认关：数值这种问题一旦漏过去，
   用户听到的是"人声没了"，比慢 20 秒严重得多。

### 11.6 更省事的新路：onnxruntime 的 `TensorrtExecutionProvider`

duality 那一步本来就是 ONNX，而 ORT GPU 包里带 `TensorrtExecutionProvider`：

```python
sess = ort.InferenceSession(onnx, providers=[
    ("TensorrtExecutionProvider", {"trt_fp16_enable": True,
                                   "trt_engine_cache_enable": True,
                                   "trt_engine_cache_path": "<cache>",
                                   "trt_max_workspace_size": 2 << 30}),
    "CUDAExecutionProvider", "CPUExecutionProvider"])
```

它和我们手搓引擎最大的区别：**支持逐节点回退**（TRT 不认识的算子自动交回 CUDA/CPU），
正好绕开 §11.4 的第 1 条。**前置条件**：TensorRT 的 DLL 在 PATH 里（现在为了清理已经卸掉了，
所以 TRT EP 会报 `Please install TensorRT libraries` 并退回 CPU：14.5 s/块）。
要试的话：装回 `tensorrt-cu12` → 给 `duality.py` 加一个 provider 开关 → 同一首歌对比
45 s（CUDA EP）和 TRT EP 的耗时 + 波形一致性，不行就回退。

---

## 12. 外部依赖与许可

- **模型不进仓库**。当前链路用到的两类外部权重：
  - **分离 / 和声 / 去混响权重**（位于 `<app_root>/data/models/uvr_models/` 与 `nanami_cover/`）：
    - `nanami_cover/duality/duality_kara2_student_core_t1100.onnx`（+ `.onnx.data`，230 MB）—— `musetric/mel-band-roformer-duality-kara2-student` ONNX 导出，Apache-2.0；
    - `uvr_models/dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt`（195 MB）+ `.yaml` —— `anvuew/dereverb_bs_roformer`，GPL-3.0；
    - `nanami_cover/ort-gpu/`（572 MB）—— `onnxruntime-gpu` 独立目录，MIT；
    - 其余目录模型（MelBand Roformer、BS-Roformer 317、Karaoke Roformer、MelBand Dereverb、MDX23C、VR DeEcho/DeReverb 等共 15 个文件）已接入 ModelScope 国内镜像 `OhMyDearAI/audio-separator-models`（阿里云 CDN 直连），可在设置页直接多线程下载。
  - **Seed-VC 零样本换声权重**（合计 ~2.2 GB，当前缓存于 F 盘 `svc_cache_dir`）：
    - `Plachta/Seed-VC`（`DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth` + 配置，GPL-3.0）；
    - `nvidia/bigvgan_v2_44khz_128band_512x`（MIT）；
    - `openai/whisper-small`（MIT）；
    - `lj1995/VoiceConversionWebUI/rmvpe.pt`；
    - `funasr/campplus`（`campplus_cn_common.bin`）。
  - **RVC 备选权重**：自备 `.pth` + `.index`（放置于 `<app_root>/data/models/rvc/`）。总许可见 [DISCLAIMER.md](./DISCLAIMER.md)。
- **试过但没用的和声模型**（别再浪费下载时间）：`UVR-BVE-4B`（只在 2~8% 上动、还误伤一段）、
  `Chorus_Male_Female_BS_Roformer`（分男女声，不是主唱/伴唱，会把声线弄怪）、
  MedleyVox（唯一真能做"主唱 vs 其他歌手"，但是另一套推理栈，4.6 GB 一键包，未接）。
- **B 站音频**：仅供个人本地听，别再分发。搜索/下载走官方公开接口，不需要登录 cookie。
- **Python 依赖与运行环境**：
  - 插件本体仅需 `pygame`、`requests` 与标准库（宿主 `runtime/python.exe` 不含 `torch`）；
  - 分离/去混响/RVC/Seed-VC 均运行在 F 盘独立 CUDA Python 环境中（当前联调机自动解析 `tmp/svc_test/`，正式发布目标目录为 `data/models/nanami_cover/svc_venv`）。
- **磁盘空间红线**：当前开发机 `C:` 仅剩约 3.7 GB，`F:` 余量充足（~89 GB）；严禁把模型、HF/ModelScope 缓存或大音频写入 `C:`。
