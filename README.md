# 七海千秋 · 唱歌

在 Shinsekai 里**对话点歌**：她说一句「好，我去找谱子」，后台跑完 UVR 分离 + RVC 换声 + 混音，
再把成品当她的语音推回聊天。

## 它不重复造轮子

流水线是宿主自带的（`live/music_cover_pipeline.py`：搜索/下载 → UVR → RVC → 混音），
这个插件只补两件事：**对话入口** 和 **把声音递回聊天**。

```
你：唱一首《千本樱》吧
  ├─ before_chat：识别出歌名 → 起后台任务 → 往提示词塞一句「你已经答应了」
  │                （这一轮她只应一声，不会假装自己立刻唱完了）
  ├─ 子进程：<runner_python> runner.py --app-root <装了流水线的那个安装>
  │            cm = ConfigManager() → run_pipeline(...)   ← UVR / RVC / 混音都在那边跑
  └─ 完成：emit 一条 PresentationMessage，audio_path = final_mix.wav
           → 前端把它当"她的语音"播放
```

## 它编排的其实是那两个已经跑通的脚本

宿主 `live/music_cover_pipeline.py` 里的 `_separate_audio_separator()` / `run_rvc_with_rvc_python()`
盯的是老版库 API（缺 `load_model()` 之类），实测直接调会炸：

```
ValueError: Initialization failed or model not loaded.
```

而这个安装里有作者自己写好、跑通过的入口，插件直接**编排**它们：

| 步骤 | 调谁 |
| --- | --- |
| 下载（远程音源） | `yt-dlp -x --audio-format wav` |
| 分离人声/伴奏 | `<app_root>/live/uvr_runner.py --model 3_HP-Vocal-UVR.pth` |
| 换声 | `<app_root>/live/rvc_runner.py --model data/models/rvc/XC5.pth --index ... --device cuda:0` |
| 混音 | `ffmpeg amix` |

顺带修了宿主的一个坑：**B 站搜索 412**。它直接捅 `x/web-interface/search/type` 被风控挡；
实测只要先访问一次首页拿到 `buvid3`，再带浏览器 UA + Referer，**不需要登录 cookie** 就能搜。
插件在 runner 里替换掉这一步，宿主文件一行没动。

## 为什么用子进程

2.6.0 的 runtime 里没有 `torch` / `audio-separator` / `rvc-python`（实测），
而聊天进程塞一套 6–8 GB 的依赖既慢又容易把聊天拖死。子进程还顺便做到了"崩了不影响聊天"。
所以插件需要知道**哪个解释器能跑流水线**：

| 设置 | 含义 |
| --- | --- |
| `app_root` | 装了 `live/music_cover_pipeline.py` 的那个安装目录（默认 `F:/shinsekai`） |
| `runner_python` | 那个安装的解释器；留空 = `<app_root>/runtime/python.exe` |

留空 `app_root` 时会自动探测：环境变量 `SHINSEKAI_COVER_APP_ROOT` → 本插件所在项目的同级目录。

## 安装

放到 `plugins/nanami_cover/`，然后在 `data/config/plugins.yaml` 加一行：

```yaml
- entry: plugins.nanami_cover.plugin:NanamiCoverPlugin
  enabled: true
```

重启应用。**不需要 pip 依赖**（插件本体只用标准库）。

## 配置（`<数据目录>/nanami_cover/settings.yaml`，热加载）

见插件目录里那份 `settings.yaml`，关键几项：`character_name`、`source`、`skip_rvc`、
`timeout`、`deliver_audio`、`done_speech`。

## 点歌"没反应"的三个已知原因（都修了）

| 症状 | 原因 | 现状 |
| --- | --- | --- |
| 过一会儿再点**同一首**毫无反应 | 去重写成了"同一首整个会话只认一次" | 改成 **20 秒防抖**（只有同一首还在队里、或 20 秒内重复才忽略） |
| 说「再唱一遍 X」「唱 X」没反应 | 正则需要"唱 + 量词"（一首/首/个） | 补上 `再唱一遍/唱一遍/唱一次/唱一下/唱唱看/来一段`，以及光秃秃的「唱 X」（带疑问口径的仍拒绝） |
| 说了点歌，连日志都没有 | 那一轮根本没走到 hook（比如插件刚重载前） | 现在 `_pick_song` 会往回看最近 3 条用户消息，避免被别的插件追加的消息挡住 |

审计脚本（读真实聊天记录，只读不写）：

```bash
./runtime/python.exe tools/nanami/cover_audit_trigger.py --limit 4
```

## 两种触发方式

1. **直接说**：「唱一首 X」「给我来首 X」「点一首 X」——不需要模型支持工具调用；
2. **让模型决定**：注册了工具 `sing_cover(query, source, pick_index, skip_rvc)`，
   模型想唱就会调（`group="character"`，低风险）。

## 搜到的不能是 live 版（这条比后期处理重要）

原项目的旧版管线里有两张黑名单，现在的文件里被删了，这里按原样搬回来了：

```python
_LIVE_BLOCKLIST = ["live", "ライブ", "现场", "演唱会", "音乐", "音楽", "festival", "concert",
                   "live at", "live in", "live ver", "公演", "実況", "实况", "生配信", "生放送"]
_DJ_BLOCKLIST   = ["dj", "remix", "混音", "电音", "重低音", "夜店", "蹦迪", "舞曲", "慢摇",
                   "变速版", "加快", "mashup", "bootleg", "extended mix", ...]
return _filter_non_dj(_filter_non_live(items))     # 全被剔光就退回原列表
```

为什么重要：搜「恋爱循环」时，排在前面的往往是**演唱会现场版**——观众声、掌声、大混响都在里面，
分离出来再换声就是"发闷、发哑、带噪声"。实测过滤掉两条现场版后，第一条变成
`[1080P超清] 恋爱循环 - 千石抚子(NCOP&NCED)`，是录音室音源。

## 换声模型与音高

默认用作者自己训练的 **XC5**（`data/models/rvc/XC5.pth` + `XC5.index`），在 `settings.yaml` 里可改：

```yaml
rvc_model: data/models/rvc/XC5.pth
rvc_index: data/models/rvc/XC5.index
```

**不再提供移调设置**。之前试过 `-12`（把初音那种 790Hz 的旋律降八度），确实能把 f0 压到 210Hz、
不再"嘶哑地叫"，但那是拿模型音域去迁就源曲，副作用是整首歌都低了一个八度。
换用 XC5 之后，f0 分布（超 500Hz 帧占比 4.4%）本身就在合理区间，不需要再动音高。

## 换声参数：跟原项目逐项对齐

插件的 runner 不再用 `rvc_runner.py` 的脚本默认值，而是读原项目配置（`music_cover_rvc_*`），
只有模型 / 索引 / 增益这几项可以由插件设置覆盖。

| 参数 | 原项目 | 插件 | 说明 |
| --- | --- | --- | --- |
| `model` | `HanazawaKana_v2.pth` | **`XC5.pth`** | 作者自己训练的模型（v2 / 48k，架构相同） |
| `index` | `HanazawaKana_v2.index` | **`XC5.index`** | |
| `index_rate` | **0.3** | **0.3** | 音色贴合度；脚本默认是 0.75，差 2.5 倍——这是"听着怪"的另一半原因 |
| `f0_method` | rmvpe | rmvpe | |
| `pitch` | 0.0 | 0.0 | 不动音高 |
| `filter_radius` | 3 | 3 | |
| `resample_sr` | 0 | 0 | |
| `rms_mix_rate` | 0.25 | 0.25 | |
| `protect` | 0.33 | 0.33 | |
| `version` | v2 | v2 | |

### 每一步用的模型（全部来自 `data/models/`）

| 步 | 模型 / 工具 |
| --- | --- |
| 下载 | 不需要模型（B 站 `playurl` 接口 + CDN 多源重试） |
| 分离人声/伴奏 | `uvr_models/3_HP-Vocal-UVR.pth` |
| 去混响 | `uvr_deecho/VR-DeEchoAggressive.pth` |
| 换声 | `rvc/XC5.pth` + `rvc/XC5.index` |
| 混音 | ffmpeg（`normalize=0`，人声 1.3） |

## 取音源慢的原因：选中了慢速 CDN 节点

B 站 `playurl` 会给 12 个左右的候选 URL（`baseUrl` + 多个 `backupUrl`），落在不同 CDN 上。
原来按"码率从高到低"直接取第一个——**那个能连上的节点，实测只有 60–80 KB/s**，8 MB 要 136 秒：

| 日志时间 | 下载 |
| --- | --- |
| 12:42:14 | 8282 KB，耗 **99s** |
| 12:49:21 | 6351 KB，耗 **136s** |
| 13:04:28 | 7411 KB，耗 **131s** |
| 13:11:08 | 7103 KB，耗 **1s** |

同一首歌，快慢能差 100 倍——所以不是"网络整体慢"，是**挑节点挑错了**。

现在的做法：

1. 对前 3~5 个**不同 host** 各取 128 KB 测速（host 去重，同一台机器的 baseUrl/backupUrl 差不多）；
2. 按实测速度排序，从最快的开始下；
3. 下载过程中监控速度，**6 秒后如果低于 90 KB/s 就主动放弃换下一个**（不再陪着慢节点耗）；
4. 每 2 MB 打一行进度（含当前速度），慢的时候日志里看得见；
5. 搜索会话进程内复用（`buvid3` 只握手一次），搜索实测 0.3s。

实测（同一台机器，改完之后）：

```
测速 xy144x123x31x41xy.mcdn.bilivideo.cn:8082：91 KB/s      ← 原来会选中这种
测速 cn-zjjh-ct-04-06.bilivideo.com：662 KB/s
下载第 1/11 个音源（cn-zjjh-ct-04-06.bilivideo.com，测速 662 KB/s）
已下载 2 MB（7835 KB/s）
已下载 6 MB（10284 KB/s）
```

## 成品落在"当前程序"里

工作目录由插件用**绝对路径**传给 runner：

```
<插件所在安装>/data/music_cover/<BV号或歌名>_<时间戳>/
```

为什么不能靠宿主的 `music_cover_work_dir`：那是相对路径（`./data/music_cover`），
而 runner 的 cwd 在"跑流水线的那个安装"里，结果成品会写到**那边**去（实测发生过）。
宿主的 `config.project_root` 同理不可靠——子进程里解析出来可能是另一个安装。

## 去伴奏（人声分离）：也可以换模型

**默认已经是 MelBand Roformer Vocals（Kimberley Jensen）**——主人 A/B 听过之后的判定：
"非常干净，旧模型比不了一点"。想退回老模型，把 `separator_model` 显式写成 `""` 即可。

audio-separator 里同一件事的 SOTA 是 Roformer 族，**公布的人声 SDR** 差得不少：

| 模型 | 人声 SDR | 体积 |
| --- | --- | --- |
| `vocals_mel_band_roformer.ckpt`（MelBand Roformer Vocals, Kimberley Jensen） | **12.60** | ~913 MB |
| `melband_roformer_big_beta4.ckpt`（Big Beta 4 FT, unwa） | 12.52 | 大 |
| `model_bs_roformer_ep_317_sdr_12.9755.ckpt`（BS-Roformer, Viperx） | 12.10 | 中 |
| `htdemucs_ft`（Demucs v4） | 10.79 | 中 |
| `3_HP-Vocal-UVR.pth`（旧默认 VR） | 无公布值，同代 VR 约 8–9 | 小 |

设置项：`separator_model`（默认 `vocals_mel_band_roformer.ckpt`；写 `""` ＝退回 `uvr_runner.py` 的 3_HP）。

同一首 90 秒录音室源实测：

| | 人声 RMS | 伴奏 RMS | 人声与伴奏相关 |
| --- | --- | --- | --- |
| VR 3_HP-Vocal-UVR | 0.0285 | 0.0585 | +0.056 |
| MelBand Roformer | **0.0305** | 0.0588 | **+0.018** |

人声更实一点、两边串音更少（相关 +0.056 → +0.018）。听感自己判断：
`tmp/sep_ab/` 里放了两个模型的人声/伴奏四份。

## 去混响：可以换模型（默认那个压得狠）

`live/deecho_runner.py` 写死了 FoxJoy 的 **VR-DeEcho-Aggressive**——它压得狠，
副作用是人声被削薄、发金属味（"失真太多"多半是这一步）。插件现在支持换成 audio-separator
里的去混响模型（`dereverb_model`，设置页下拉，留空＝原来的 FoxJoy）：

| 模型 | 体积 | 说明 |
| --- | --- | --- |
| `dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt` | ~913 MB | **MelBand Roformer 温和版**（anvuew），SDR 18.8，推荐试 |
| `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` | ~913 MB | Roformer 标准版（更狠一点） |
| `MDX23C-De-Reverb` | 小 | MDX23C（aufr33），速度快、没那么细 |
| `UVR-De-Reverb` / `UVR-DeEcho-DeReverb` | 小 | VR 架构，比 aggressive 温和 |
| 留空 | — | 不走去混响（`skip_deecho` 时） |

**默认已经是 Roformer 温和版**（`dereverb_model` 的出厂值就是它）——主人 A/B 听过之后的判定：
FoxJoy 那个 aggressive 削得太狠，Roformer 温和版明显更像"去掉混响、留住人声"。

同一个 25 秒人声的客观测量（25s 片段，越接近原始越"保真"）：

| | 对数谱距离 | 能量变化 | 谱平坦度（金属/沙沙味） | 突变帧 |
| --- | --- | --- | --- | --- |
| FoxJoy Aggressive | 5.41 dB | −0.87 dB | 0.0057 | 1.0% |
| Roformer 温和版 | 6.93 dB | −0.99 dB | 0.0380 | 1.9% |

数字只能当参考——**哪个听着不"削"，要耳朵定**。所以插件把开关留给你：
想更干净就关掉这一步（`skip_deecho: true`，录音室音源常常根本不需要去混响）。

> 踩过的两个坑：audio-separator 返回的是**文件名**不是路径（要拼 out_dir）；
> 而且 reverb/noreverb 两个 stem 都含 "Vocals" 字样，只能靠 `noreverb` 判别——
> 早先拿 "vocals" 兜底，结果把**带混响**的那轨当成干声用了。

## 音高：舒适带内不动，要动就连伴奏一起动

**这里踩过两个坑，都很致命：**

1. ~~一律拉到 220/280 Hz~~：XC5 是拿花泽香菜的歌训的，170–450 Hz 本来就是她的舒适区。
   一律往下拉 = 本来唱得好好的歌被压闷，听着就是"太低了"。
2. ~~只移人声、不移伴奏~~：人声降 5 个半音、伴奏还在原调，**和声直接崩**——
   表现就是"突然跑调"（长音和副歌最明显）。参数怎么调都救不回来。

现在的规则：

```
源人声中位落在 170–450 Hz → 不移调（原调最自然，零损失）
超出舒适带（初音 700+ / 男声 140）→ 移到 300 Hz，并且伴奏同步移调（rubberband，时长不变）
```

实测（90 秒录音室源，人声与伴奏的移调量必须一致）：

| 参数 | 原人声 | 换声后 | 伴奏 | 结论 |
| --- | --- | --- | --- | --- |
| `pitch=0` | 324 Hz | 321 Hz | 原调 | 同调 ✅ |
| `pitch=-5` | 324 Hz | 235 Hz（−5.4 半音） | −5 半音（chroma 口径 5 ≡ −5） | 同调 ✅ |

设置项：

```yaml
pitch_mode: auto        # auto 舒适带判定｜off 不动｜数字 手动
pitch_target_hz: 300    # 只有超出舒适带时才用
pitch_max_shift: 24
```

## 播放也要排队（不然两首会叠在一起）

宿主把 `PresentationMessage` 直接交给前端播放器，**不会等上一条播完**。
所以连续点两首时会出现：第二首静默起播、两首同时结束。插件这边自己排：

```
做完一首 → 等宿主播放空闲（playback_controller.is_active()）
        → emit 这一条 → 等它真的播完（时长兜底）→ 再放下一条
```

- 能看到宿主的播放状态时：等 `is_active()` 变回 False 才继续；
- 看不到时（前端没回报）：按音频时长自己等（用 `wave` 读帧数，不装额外依赖）；
- 等上一条时**也包含别的插件**的对话语音，所以她在说话时不会突然开始唱歌。

**点歌 ≠ 切歌**：有歌正在放的时候再点一首，新歌只是进队列，绝不会把正在唱的那首顶掉。
两层等待缺一不可——`_play_until`（自己记的"这首要放到几点"，即使拿不到宿主播放状态也不会提前推）
+ `_wait_playback_idle`（宿主的真实播放状态）。

## 唱过的歌直接放（缓存）

点同一首歌第二次不再重跑流水线——直接把她之前唱的那份推进聊天。

| 键 | 用途 |
| --- | --- |
| `query:<音源>:<规范化歌名>` | 同一句话再点一次 |
| `bvid:<BV 号>` | 换成 BV 号 / 链接 / 另一种写法也能认出同一首 |

索引落在 `data/nanami_cover/cache.json`（跟插件目录无关，升级插件不丢；上限 60 条，超了淘汰最旧的）。

**加了一层参数签名**：`rvc_model | rvc_index | index_rate | vocal_gain | 去混响 | 换声 | 音源`。
任何一项变了，签名就变 → 缓存失效、重新生成——否则你换了模型却听到旧嗓子的成品。
成品文件被删掉也不会命中（它先确认文件还在）。

设置里 `cache: true` 可关。

命中时台词里的歌名用**缓存里记的原标题**（比如「【4K】千本桜原版MV」），不是 `BV1wp411o733` 这种编号；
正常跑的时候也是从 B 站日志里抓《书名号》里的原名，页面和台词都用它。

实测（真宿主里）：

```
提交: accepted=True | note=《恋爱循环》唱过，直接放给你听 | 用时 0.00s
交付记录: [('.../final_mix.wav', '恋爱循环')]
队列最近一条: [('恋爱循环', 'done', '缓存命中')]
```

## 实测过的（2026-11-13）

| 场景 | 结果 |
| --- | --- |
| 本地文件 → 分离 → 换声 → 混音 | ✅ 8 秒测试音，成品 1.4 MB |
| B 站 BV 号 → 下载 → 分离 → 混音（跳过换声） | ✅ BV1sM4y1V7x1，2.98 MB 音频流 |
| B 站 BV 号 → 下载 → 分离 → **换声** → 混音 | ✅ 4 分 04 秒，成品 43 MB（HanazawaKana_v2，cuda:0） |
| 插件自身的子进程管道（`CoverRunner.start`） | ✅ 日志 10 行、成品路径解析正确 |

还没验的那一环：**把成品当"她的语音"推进聊天**——那需要一个开着的应用会话（`emit_presentation_message` → 前端播放），
长音频（4 分钟）能否完整播完也要在这次实测里看。

## 失败的时候

| 情况 | 表现 |
| --- | --- |
| 找不到能跑流水线的解释器 | 日志写明；点歌不会开始（不会假装在唱） |
| 那个解释器缺 torch/UVR/RVC | 启动时自检会 warning；点歌失败时推一条系统消息说明 |
| 跑超时 / 子进程崩 | 同上；成品目录仍留在 `data/music_cover/` 里可手工续跑 |
| 完成但成品不存在 | 不推语音消息，只写日志 |

## 已知边界

- **一次只跑一首**（省显存，也免得用户分不清哪首是哪首）；
- 长音频（3 分钟）在聊天里能否完整播完，需要真机验一次；
- 音源合法性：请只处理你有权使用的内容；
- B 站下载走的是 `playurl` 接口（不是 yt-dlp，yt-dlp 现在对视频页也 412）；某些 CDN 从国内部分线路连不上，
  runner 会按 `baseUrl` + `backupUrl` 依次重试（一次实测里 12 个候选都试过）；
- 成品会**复制一份**到当前宿主的 `data/music_cover/` 再交付——项目外的绝对路径前端要额外审批，容易播不出来。
