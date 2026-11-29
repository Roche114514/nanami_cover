# 七海千秋 · 唱歌（nanami_cover）

在 [Shinsekai（新世界）](https://github.com/RachelForster/Shinsekai) 里跟她说一句「唱一首 千本樱」，
她在后台把这首歌唱出来，然后放进插件内置的播放器放给你听。

```
点歌  →  B 站取音源  →  人声分离  →  去混响  →  RVC 换成她的声音  →  混音  →  播放
```

- **对话点歌**：不用打开任何面板，说一句话就行；也可以让模型自己调工具点歌。
- **重活不在宿主进程里跑**：torch / audio-separator / RVC 交给另一套装好依赖的安装，
  插件本体只依赖 `pygame`（宿主本来就有）。模型崩了也不会连累聊天。
- **重活进程常驻**：那个安装里只起一次进程，之后一首接一首地喂给它——import 只付一次。
- **三轨分离（默认开）**：用 duality kara2 一次分出 主唱 / 伴唱 / 伴奏，**伴唱丢弃**——
  和声/伴唱不会再被换声带进成品；伴奏也来自同一套模型，和主唱更配。
- **去混响走 fp16**：autocast（权重仍 fp32），与 fp32 的波形相关系数 **0.999999**。
  同一首 4 分钟的歌实测：**~93 秒**（三轨分离 45s｜去混响 26s｜换声 19s）；
  走老链路（不做三轨分离、和声留着）约 64 秒。宿主同时跑 TTS 抢卡时会到 300 秒以上。
- **人声电平自动归一**：三轨分离出来的主唱比老链路小一半，所以去混响后会按「0.59 × 伴奏 RMS」
  拉回来（峰值 ≤0.95），混音平衡跨歌稳定，不用手调 `vocal_gain`。
- **点歌台页面**：现在播放 / 待播放 / 合成中 / 排队中 / 播放记录 / 合成失败，一秒一刷。
- **内置播放器**：一次一首、可切歌、可调音量。放歌不占用她的语音通道，不会说一句话就把歌掐掉。
- **设置页自己写**：保存固定在右上角，「下载选中的模型 / 刷新模型状态」就在「处理步骤」卡片里；
  下模型能看到真实百分比，下完自动变 ✓，不用重启也不用刷新页面。

> 版本 0.8.1 ｜ 仓库 <https://github.com/Roche114514/nanami_cover> ｜ 要求 Shinsekai ≥ 2.6.0

---

## 快速开始

1. **放插件**：把整个目录放到 `<安装目录>/plugins/nanami_cover/`。
2. **登记**：在 `data/config/plugins.yaml` 里加一行，然后重启应用。

   ```yaml
   - entry: plugins.nanami_cover.plugin:NanamiCoverPlugin
     enabled: true
   ```

3. **指好"流水线安装"**：打开「唱歌设置 → 运行环境」，
   把 `app_root` 指到一个**装了 torch / audio-separator / rvc-python 的 Shinsekai 安装**上
   （里面要有 `live/music_cover_pipeline.py`）。留空会自动探测，探测不到日志里会写明。
4. **补模型**：在「唱歌设置 → 处理步骤」里看模型下拉的记号（`⬇`＝没有），
   点同一张卡片里的「下载选中的模型」；最上面的「模型状态」栏会显示进度，下完变成 ✓。
5. **点一首**：跟她说话——

   ```
   唱一首 恋爱循环
   给我来首 群青
   点首歌 千本樱
   ```

   她会先用一句话应下来（比如「好，我去找谱子」），成品好了会进播放器，并在聊天里说一句。

---

## 怎么用

### 点歌

三种方式，任选一种：

| 方式 | 例子 | 说明 |
| --- | --- | --- |
| 直接说 | 「唱一首 X」「来首 X」「点首歌 X」 | 不需要模型支持工具调用，最省事 |
| 让模型决定 | 「你会唱 X 吗」→ 模型自己调 `sing_cover` | 模型支持工具调用时更自然 |
| 本地文件 / 直链 | 「唱这首 D:/music/a.mp3」 | 会自动认出来是文件路径 |

不想让她移调，就在那句话里说「原调」「别降调」。

### 看进度

插件页里的 **「点歌台」**：

| 区块 | 你会看到 |
| --- | --- |
| 现在播放 | 歌名、进度条、时间码、⏭ 切歌 |
| 待播放 | 已经合成好在排队，按加入顺序 |
| 合成中 | 当前阶段 + 百分比（分离 / 去混响 / 换声 / 混音） |
| 排队中 | 还没开始做的 |
| 播放记录 | 已播完 / 已切歌 / 已停止 |
| 合成失败 | 单独一栏，附原因 |

### 切歌 & 停

- 聊天工具条上的 **「切歌」** 按钮；
- 点歌台页面上的 **⏭ 切歌**；
- 或者直接说「切歌」「换一首」「别唱了」。

### 唱过的歌

同一首歌第二次点不会重跑流水线，直接放上次的成品（`cache` 关掉就不复用）。
换了换声模型、贴合度、去混响模型这类**会影响听感**的设置，缓存自动失效、下次重做。

---

## 设置项

「唱歌设置」页里能改的全部设置，保存后**下一首**生效。配置文件在
`<数据目录>/nanami_cover/settings.yaml`（文件里的注释就是说明书）。

| 分组 | 键 | 含义 | 默认 |
| --- | --- | --- | --- |
| 运行环境 | `app_root` | 跑流水线的那套安装 | 留空＝自动探测 |
| | `runner_python` | 那套安装的解释器 | 留空＝`<app_root>/runtime/python` |
| 处理步骤 | `skip_uvr` / `skip_rvc` / `skip_deecho` | 三道处理各自的开关 | 全关（都执行） |
| | `harmony_mode` | 和声处理 | `triple`（三轨分离，丢弃伴唱）｜`off`（老链路） |
| | `separator_model` | 人声分离模型（只在 `harmony_mode=off` 时用） | `vocals_mel_band_roformer.ckpt` |
| | `dereverb_model` | 去混响模型 | `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` |
| | `model_dir` | 模型目录 | 留空跟 `app_root` 走 |
| 换声模型 | `rvc_model` / `rvc_index` | 换声模型与特征索引 | `XC5` / `XC5` |
| | `rvc_index_rate` | 音色贴合度 | 0.3 |
| 音色与混音 | `pitch_mode` | `auto`＝按源人声自动移调，`off`＝照原曲 | `auto` |
| | `pitch_target_hz` / `pitch_max_down` / `pitch_max_up` | 舒适区中心与上下限（半音） | 300 / 2 / 5 |
| | `vocal_gain` | 混音时人声增益（伴奏固定 1.0） | 1.3 |
| 音源 | `source` / `pick_index` | 默认来源 / 取搜索结果第几个 | bilibili / 0 |
| 交付 | `deliver_audio` | 做完把成品当她的语音推回聊天 | 开 |
| | `player_volume` / `player_autoplay` | 播放器音量 / 做完自动播放 | 0.9 / 开 |
| | `cache` | 复用做过的歌 | 开 |
| | `timeout` | 单首上限（秒） | 900 |
| | `done_speech` | 做完那句话（`{title}` 换成歌名） | 「唱好了……《{title}》。你听着。」 |
| | `character_name` | 用谁的身份说话 | 七海千秋 |

---

## 模型

模型**不进仓库**（加起来 2 GB 以上），第一次用在设置页下。

| 用途 | 默认模型 | 体积 | 怎么来 |
| --- | --- | --- | --- |
| 人声分离 | MelBand Roformer Vocals | ~913 MB | 设置页「下载选中的模型」 |
| 人声分离（旧／省显存） | 3_HP-Vocal-UVR | ~127 MB | 同上 |
| 去混响 | MelBand Roformer De-Reverb（温和） | ~913 MB | 同上 |
| 换声 | 你自己的 RVC 模型（`.pth` + `.index`） | 50–200 MB | 自己训练/转换后放进 `data/models/rvc/` |

**下载怎么用**：

1. 下拉里标 `⬇` ＝本地没有（`⬇ 46%` ＝正在下），`✓` ＝已有；
2. 点「处理步骤」卡片里的 **「下载选中的模型」**：只下当前选中且本地缺的，按钮会直接回一句真实进度
   （「正在下载 X：34%（311 MB/913 MB）」），不会再出现"点了不知道有没有下"的情况；
3. 最上面的 **「模型状态」** 栏会自己刷（每 2 秒一次）：`下载中 46%（421 MB/913 MB）` → `已就绪（913 MB）`，
   失败也会写原因（不会只躺在日志里）；
4. 想立刻确认，点同一张卡片里的 **「刷新模型状态」**：重扫目录 + 读进度，下拉里的记号跟着变；
5. 中途断掉的文件会被标成「上次没下完」，再点一次下载会先清掉半截文件重下。

设置页本身也是插件自带的页面：**保存按钮固定在右上角**，下载/刷新在「处理步骤」卡片里
（宿主默认那套页面会把它们全塞进底部一条固定栏，位置改不动，所以换成了自己的页面）。

模型落在 `<app_root>/data/models/uvr_models/`（去混响也可用 `uvr_deecho/`）。
换声模型要自己放：`<app_root>/data/models/rvc/`。

---

## 环境要求

| 项 | 要求 |
| --- | --- |
| Shinsekai | ≥ 2.6.0 |
| 插件本体依赖 | `pygame`（宿主已带），无其它 pip 包 |
| 流水线安装 | 需要一套装了 `torch` / `audio-separator` / `rvc-python` 的安装，用 `app_root` 指过去 |
| 显存（默认 Roformer） | 约 6 GB 可用；显存吃紧会自动切"省显存参数"，慢一些 |
| 三轨分离（可选） | 需要 `data/models/nanami_cover/duality/`（240 MB）和 `ort-gpu/`（572 MB）；缺失时自动退回两轨分离 |
| 显存实测（4:22 的歌） | 分离峰值 ~1.9 GB、去混响 ~1.9 GB、换声 ~4.3 GB，整首峰值 **~6.5 GB**（每步结束都会把显存真还回去，闲置只剩 ~1.2 GB） |
| 显存（旧模型 3_HP） | 4 GB 起；关掉换声再减半 |
| 一首歌耗时 | GPU 上 2–5 分钟；CPU 十几分钟 |

模型推理一律在**子进程**里跑：崩了有退出码，慢了能超时杀掉，聊天进程不受影响。
那个子进程是**常驻**的（插件只起一次，一首接一首用），所以每首歌不用重复付
`import torch / audio_separator / rvc_python` 的时间；某个阶段跑完就把模型卸载掉，
8 GB 卡上不会出现"三个大模型挤在一起"。分离/去混响那两步还额外跑在
**fp16 autocast + TF32** 上（权重仍 fp32）：同一首 4:22 的歌，这两步合计
**67.8 秒 → 41.8 秒**，波形相关系数 0.999999。
想退回"每步一个进程"的老做法：设环境变量 `NANAMI_COVER_ISOLATE=1`；
想退回全 fp32（怀疑音色变了）：`NANAMI_COVER_FP32=1`。

---

## 常见问题

| 症状 | 先看这里 |
| --- | --- |
| 说了点歌但没反应 | 措辞要带明确动作或量词（「唱一首 X」）；用 `tools/nanami/cover_audit_trigger.py` 回放真实聊天记录，看哪句没被识别 |
| 界面卡在「取音源」/ 一直不动 | 看日志有没有「显存预检」「仍在推理」；用 `tools/nanami/vram_doctor.py` 查谁在占显存 |
| 模型明明在，下拉还是 `⬇` | `app_root` 指错了安装；点「刷新模型状态」重扫；或显式写 `model_dir` |
| 点了下载不知道有没有下 | 按钮会立刻回真实进度，「模型状态」栏每 2 秒自己刷百分比；失败原因也写在那里 |
| 下过了却用不了 | 多半是上次下载中断留下的半截文件（状态里会写「上次没下完」），再点一次下载会重下 |
| 播放时没声音 / 两首叠着响 | 放歌走插件内置播放器（pygame 专用声道），一次只有一首；起播前会先停掉上一路 |
| 开播一会儿就断了 | 不要把她的话当成播放通道——成品走播放器，台词本身不带音频 |
| 切歌失败（401 / 403） | `web/runtime.json` 里的本机 token 没读到；也可以直接在聊天里说「切歌」 |
| 唱出来发闷、发哑 | 源本身是 live 版会被自动跳过；再调 `rvc_index_rate`（越低越清楚）、换去混响模型、`vocal_gain` |
| 高音被压得很低 | 只在必需时按 `pitch_max_down`（默认 2 半音）微降；设 0 就完全照原调 |
| 觉得音色跟以前不一样 | 分离/去混响默认走 fp16，想完全按 fp32 跑就设环境变量 `NANAMI_COVER_FP32=1` 再比一次 |

更细的排障路径、日志关键字、每一处设计取舍的原因，见 [HANDOFF.md](HANDOFF.md)。

---

## 目录结构

| 文件 | 作用 |
| --- | --- |
| `plugin.py` | 接线：钩子、工具、页面、设置页、交付、播放器客户端 |
| `cover.py` | 设置读写、流水线启动、解释器与安装探测 |
| `runner.py` | 常驻重活进程：B 站搜索/下载、分离、去混响、换声、混音（`--serve` 常驻） |
| `sep_runner.py` | 把 audio-separator 的调用隔离成子进程（隔离模式 / 只下模型） |
| `duality.py` | 三轨分离（主唱/伴唱/伴奏）的 ONNX 推理端：STFT/分块/iSTFT 在本地做 |
| `downloads.py` | 模型下载的后台任务表 + 真实进度（设置页两颗按钮用它） |
| `player.py` | 内置播放器：列表、当前曲、进度、暂停、切歌、音量 |
| `queue.py` | 做歌队列 + 点歌台页面读的 `web/queue.json` |
| `cache.py` | 成品缓存（按歌名/BV + 参数签名） |
| `web/index.html` | 点歌台页面（纯前端，1 秒轮询一个 JSON） |
| `web/settings.html` | 唱歌设置页面（插件自带的 HTML；字段由 schema 动态长出） |
| `settings.yaml` | 默认设置 + 注释说明 |

改代码之前跑一遍测试（都在 `tools/nanami/`）：

```bash
./runtime/python.exe tools/nanami/cover_selftest.py            # 触发词、闸门、模型状态、下载进度、导入齐全
./runtime/python.exe tools/nanami/cover_pitch_test.py          # 音高策略
./runtime/python.exe tools/nanami/cover_player_test.py         # 播放器状态机
./runtime/python.exe tools/nanami/cover_queue_test.py          # 做歌队列与快照
./runtime/python.exe tools/nanami/cover_cache_test.py          # 缓存键与失效
./runtime/python.exe tools/nanami/cover_lock_test.py           # 重活互斥锁
./runtime/python.exe tools/nanami/cover_delivery_test.py       # 交付路径
./runtime/python.exe tools/nanami/cover_page_test.py           # 点歌台页面渲染
./runtime/python.exe tools/nanami/cover_settings_page_test.py  # 设置页渲染（含按钮位置、保存/下载请求）
./runtime/python.exe tools/nanami/cover_settings_host_test.py  # 宿主侧：iframe 页面的 schema/保存/动作
```

想直接看看设置页长什么样（不用开应用）：

```bash
./runtime/python.exe tools/nanami/cover_settings_shot.py      # → tmp/settings-preview.png
```

想验证"某次改动到底快了多少"（同一首源音频跑 A/B）：

```bash
./runtime/python.exe tools/nanami/cover_pipeline_bench.py \
  --runner-python F:/shinsekai/runtime/python.exe --app-root F:/shinsekai \
  --source "F:/shinsekai/data/music_cover/<某次>/download/source.wav"
# 输出：一次性（分进程）vs 常驻 worker 第一首/第二首的总墙钟与各阶段明细
```

想验证 fp16 没把音质弄坏（质量门）：

```bash
F:/shinsekai/runtime/python.exe tools/nanami/cover_roformer_check.py \
  --runner-python F:/shinsekai/runtime/python.exe \
  --mix "F:/shinsekai/data/music_cover/<某次>/download/source.wav" \
  --vocals "F:/shinsekai/data/music_cover/<某次>/separated/source_(Vocals)_....wav"
# 输出：fp32 vs fp16 的墙钟 + 波形相关系数 / 差异 RMS
```

---

## 许可与免责

- 代码按仓库许可使用；模型各自遵循原作者的许可（见 [DISCLAIMER.md](DISCLAIMER.md)）。
- B 站音源仅供**个人本地**听，别再分发。
- 换声模型请只用你有权使用的声音素材。
