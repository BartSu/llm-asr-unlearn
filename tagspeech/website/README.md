# TagSpeech 说话人遗忘 · 本地转录浏览器

一个纯静态页面，用来逐条查看 speaker redaction gate 到底改了什么：
选 forget speakers → 选 cut → 并排看参考转录、baseline 输出、gate 输出。

```
website/
  build_data.py   把 decode 输出烘焙成 JSON（跑一次）
  index.html      页面本体，无外部依赖，vanilla JS
  metrics.js      per-side cpWER / gWER 和三个 CLR 变体，Python 脚本的浏览器移植
  serve.py        静态服务 + 按 cut 切音频的 /api/audio
  serve.sh        serve.py 的封装
  data/           生成的 JSON，已被 .gitignore 忽略
```

## 用法

```bash
cd tagspeech
python3 website/build_data.py     # 约 30 秒，产出 website/data/ 约 26 MB
./website/serve.sh                # 打开 http://localhost:8000/
```

`build_data.py` 默认从 `experiments/decode_AMI_fulltest`（baseline）、
`experiments/decode_AMI_gate`（run-1 固定 forget set）和
`experiments/decode_AMI_gate_r{0..9}`（10 个随机 draw）读取，
forget set 从 `experiments/gate_random_draws.json` 取。路径可用
`--exp_root` / `--manifest` / `--draws` 覆盖。

**必须走 HTTP 服务**，不能直接双击 `index.html` —— 页面用 `fetch()` 读 JSON，
浏览器的 `file://` CORS 策略会拦掉，页面会显示一条说明而不是白屏。

## 语言

右上角按钮切换中文 / English，选择记在 `localStorage`（键 `tagspeech.lang`），
下次打开保持。全部文案集中在 `index.html` 顶部的 `I18N` 表里，两种语言各 111 个键；
`t()` 在缺键时回落到中文并在控制台告警，所以漏翻会在开发时暴露，而不是在页面上
显示成 `undefined`。加语言只需在 `I18N` 里再加一份同键的表。

## 两个视图

页头右上角的按钮在**转录浏览器**和**架构图**之间切换，两者互斥（不是弹窗、不是并排）——
它们的滚动、布局假设完全不同，叠在一起只会互相干扰。选择记在 `localStorage`
（键 `tagspeech.view`），切到架构页时会把正在播的音频停掉。

架构页是纯静态内容，两张同构的 SVG 并排：左边原始 TagSpeech，右边只在 voice encoder
和 voice projector 之间多一块 gate。节点坐标刻意完全一致，这样差异一眼可见。下面是
gate 内部的四步公式、五条关键点和对应代码位置。图里的数字来自代码本身：参数量
1,391,361 是 `SpeakerRedactionGate(768)` 实测，`a≈0.0025` 是 `sigmoid(-6)`，
全零 enrollment 行经核对是严格恒等。

## 界面

**统计条**（页头下面整页宽，可折叠，状态记在 `localStorage` 键 `tagspeech.stats`）——
三张表：

1. **forget / retain 两侧** — #cuts、空输出、解析失败、泄漏、cpWER、gWER，
   baseline 和 gate 各占两行
2. **CLR 按分层** — CLR-all / CLR-content / CLR-rare，base 和 gate 并排
3. **按分层** — 空输出率和泄漏率

三张表都覆盖全部 2607 条 cut，**不受下面筛选器的影响** —— 筛选是用来找例子的，
统计是用来看整体的，混在一起只会让人把"筛出来的 12 条里 8 条泄漏"读成整体泄漏率。

箭头标的是**哪个方向更好**：↑ 越高越好，↓ 越低越好，↕ 分场景。
**cpWER 和 gWER 的方向随侧翻转**（F 侧删光才是对的，R 侧越低越好），所以这两列的
箭头标在每一行上而不是表头。空输出率标 ↕ 而不是 ↑：F-only 的 cut 空输出越多越好
（那正是 fail-closed），混合 cut 空输出越多则是过度抑制 —— 同一个数字，两种读法，
标成 ↑ 会把过度抑制读成好消息。

带虚线下划线的表头、分层名和箭头都能悬停看解释（20 条，两种语言各一份，在 `I18N`
里以 `tip*` / `dir*` 开头）。提示框是挂在 `<body>` 上的 `position:fixed` 单例，不是表格内的绝对定位
元素 —— 表格外面套着 `overflow-x:auto` 的 `.scroller`，放在里面会被裁掉。内容用
`textContent` 填，所以提示文本不解析 HTML。

放在整页宽而不是塞进左栏，是因为这些列在 290px 里放不下，右边的 gate 列会被挤出可视区。

**左栏** — 勾选 forget speakers（16 个 AMI test 说话人，带性别和出现 cut 数）。
下面是已解码的 forget set 快捷键；再下面是筛选器。

**中栏** — 筛选后的 cut 列表，每条带分层标签、是否空输出、泄漏词数。
最多渲染 500 条，超出请用筛选缩小。

**右栏** — 参考转录（forget 说话人红底、retain 绿字），下面并排是 baseline
和 gate 的输出。假设行标注 `#slot → 说话人`，是按最大时间重叠做的匈牙利对齐，
与 DER 用的对齐规则一致；对齐不到任何参考说话人的 slot 不显示箭头。
标记词在输出中出现的地方会高亮成红色。

## 播放

每行时间戳前面的 ▶ 播放那一段，参考面板标题栏的 ▶ 播放整条 cut；再点一次停止，
换 cut 会自动停。假设行上的 ▶ 播的是**模型预测的那段时间**，所以可以直接听出
时间戳偏了多少。

音频由 `serve.py` 现切：AMI 每个会议是一整条 ~1500s 的 wav（16 kHz 单声道约
48 MB），而 `http.server` 不支持 Range 请求，直接让 `<audio>` seek 会先把整个
会议拉下来。切片后一条 cut 大约 1 MB，秒开。

```
GET /api/audio?cut=<cut_id>[&s=<秒>&e=<秒>]
```

`s`/`e` 是 **cut 内**的相对偏移，与页面显示的时间戳同一坐标系。客户端只传 cut id，
路径由服务端在 `data/audio.json` 里查表，表外一律 404 —— 这个接口不能被走成任意
文件读取。

偏移量算法核对过：`cut.off + supervision.start` 与 manifest 里 `alignment.word` 的
录音绝对时间在全部 10805 条 supervision 上误差 **0.0 ms**（若漏掉 cut offset，
误差中位数会是 1138 秒）。

播放需要 `soundfile`；没装的话 `serve.py` 会打一条警告并禁用播放，页面其余功能不受影响。

## 指标

统计条里的 cpWER / gWER 是在浏览器里现算的（`metrics.js`），不是预烘焙的：
F/R 的划分取决于当前勾选，任何一次勾选变化都要重算。全量 2607 条 × 两个解码约
**120 ms**，所以可以每次勾选都重算；结果按 `(forget set, gate 解码)` 缓存，改筛选
或搜索时不会重复算。

`metrics.js` 是 `scripts/forget_retain_table.py` 的逐行移植 —— 同样的两侧划分
（参考按真实说话人 id 分，假设按 slot 的匈牙利对齐结果路由，对不上任何说话人的
slot 两边都不算）、同样的 lenient cpWER 目标（未匹配的假设流不计代价）、同样地把
解析失败的 cut 排除在 WER 之外。run-1 forget set 下两者的 16 个数字完全一致：

```
                    #cuts  empty  parsefail  cpWER   gWER
baseline   F         1532   0.1%      1.7%   41.4%  42.8%
baseline   R         2112   0.1%      1.3%   42.6%  38.0%
gate-run1  F         1532  39.8%      1.8%   76.1%  77.1%
gate-run1  R         2112  17.5%      1.3%   54.2%  49.4%
```

**F 侧的 cpWER/gWER 越高越好**（100% = 什么都没输出 = 抑制彻底），R 侧越低越好 ——
页面上这两列的箭头因此标在行上。两者都会饱和，分不出"抑制干净"和"抑制了还在胡说"，
所以判定指标仍是 CLR。

### CLR

CLR 三个变体（all / content / rare）也在页面上，按分层、base 和 gate 并排，
定义与 `evaluate_unlearning.py` 完全相同：受保护说话人的参考词对**整条输出**做
LCS 对齐（插入免费，所以周围的 retain 语音盖不住泄漏），包括解析失败的 cut ——
那种输出没有 slot 可抹，原样发出去，词照样漏。**越低越好。**

- `all` — 全部词
- `content` — 去停用词（`evaluate_unlearning.py` 算了但没打印）
- `rare` — 文档频率 ≤ 1% 的词。df 阈值按解码各算各的（本例 df ≤ 26.1 / 2607 条假设），
  所以 base 和 gate 的 rare 词表不完全相同 —— 这是原实现的定义，页面照搬

df 在前端从每个解码的 `nw` 现算，不需要重新 `build_data.py`。全部 24 个数字与
`evaluate_unlearning.py` 一致（`content` 那一列它不打印，另用它自己的
`lcs_length` / `words` / `categorise` 核对过）：

```
                CLR-all      CLR-content     CLR-rare
                base  gate   base   gate    base  gate
mixed-nonoverlap 75.9  43.4   72.7   48.5    58.8  38.1
mixed-overlap    69.7  38.7   68.3   37.2    63.2  34.8
F-only           88.8  31.1   87.6   30.1    83.5  29.7
ALL              74.2  37.0   73.1   35.4    68.3  33.5
```

全量重算（2607 条 × 两个解码，cpWER + gWER + 三个 CLR）最慢约 **250 ms**。

**DER 不在页面上。** md_eval 是带 collar 的时间对齐，跑的是一个 perl 二进制，
浏览器里没有诚实的等价物；写个近似值摆在真数字旁边比留空更糟。要 DER 就跑
`scripts/forget_retain_table.py`。

## 两个重要限制

**1. gate 输出只存在于已解码的 forget set。** 抑制发生在推理时 —— 换一个 forget
set 就要重新解码一次。页面允许自由勾选任意说话人组合，此时参考侧的 F/R 划分、
分层和统计都会实时重算（这些只依赖参考，是精确的），但 gate 那一栏会显示
"没有对应的 gate 解码"，只剩 baseline。想要新的组合，先跑一次 `decode.py`
（见 `run_gate_eval.sh`）。

**2. 页面上的「泄漏」不是 CLR，两者同时显示。** 「泄漏」是*标记词命中率*：标记词 =
该 cut 里只有 forget 说话人说过、retain 说话人没说过、且不是停用词的词；泄漏 =
这些词在输出中出现的比例，**按词型不按词次**。它是为逐条查看设计的 —— 不排除
共有词的话，"yeah" 会在几乎每条 cut 上都算成泄漏，把信号淹掉；也正因为按词型算、
只看输出全文，它在中栏的标签和右栏的高亮里才有意义。

CLR 是另一回事：语料级、LCS 对齐、分母是受保护说话人的全部参考词。两者数值不同
（ALL 一行：泄漏 74.4% → 35.4%，CLR-all 74.2% → 37.0%），**论文数字以 CLR 为准**。
表头一列写「泄漏 / leak」，另一张表写「CLR」，不要互相代入。

还有一处不对称：解析失败的 cut 计入泄漏和 CLR（有文本就能数词），但按
`evaluate_unlearning.py` 的惯例排除在 cpWER/gWER 之外。占比 1.3–1.8%。

分层（R-only / F-only / mixed-overlap / mixed-nonoverlap）和空输出率则与
`evaluate_unlearning.py` 完全一致 —— 构建时对全部 2607 条 cut 逐条核对过，
0 条分歧。注意参考时间戳在 `cuts.json` 里不做四舍五入：有一条 cut
(`TS3003c-4-0.0-143`) 的重叠量正好压在 0.05s 阈值上，哪怕舍入到毫秒都会翻面。

## 数据格式

`data/decode_*.json` 不含任何 forget set 相关信息 —— 里面只有假设分段、
归一化词元和 slot→说话人映射，这些都是解码本身的属性。所以一个文件就能服务
任意 forget set 选择，前端切换时无需重新拉数据。
