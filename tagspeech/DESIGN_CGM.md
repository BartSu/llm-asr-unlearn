# CGM：TagSpeech 的说话人遗忘（Speaker Forgetting）设计

> 目标：给定若干目标说话人的注册音频（enrollment），让 TagSpeech 在**一次推理**中输出
> “该说话人的 `<text>` 内容不可读、但 `<speaker>` 段落（时间戳 / 性别 / 说话人编号）依旧保留”
> 的结果，且不重训任何已有模块。

---

## 1. 背景

TagSpeech（`tagspeech/`）是一个端到端多说话人 ASR + 说话人日志模型：

- **双编码器**：语义编码器（Zipformer，SOT 微调）负责内容；声纹编码器（Zipformer speaker encoder）负责身份。
- **双投影器**：`semantic_projector` / `voice_projector`（`EncoderProjector`：Linear→ReLU→Linear + 时间维下采样），
  分别把两路特征投到 LLM 的 embedding 空间。
- **数字锚点**：在两路**投影之后**的特征序列中，按固定间隔插入数字（1,2,3,…）的 token embedding，
  保证两路在同一“真实时间”位置插入同一编号的锚点（约束见 `model_config.py`：
  `semantic_anchor_interval * semantic_projector_ds_rate == voice_anchor_interval * voice_projector_ds_rate`）。
- **LLM**：Qwen2.5-7B-Instruct，全程冻结，输入形如
  `"<text><|AUDIO|></text>\n<speaker><|AUDIO|></speaker>"`，输出结构化 XML。

需求是“**选择性遗忘**”：给定某个人的声音样本，让模型对这个人的内容“装作听不懂”，
但仍然把他/她当成一个说话人正常做 diarization。

两种朴素做法都不可行：

1. **后处理删除**：模型已经把内容写出来了，只是事后擦除，隐私性弱，也无法作为模型能力研究。
2. **按人重训 / 微调 LLM**：每个待遗忘说话人都要一次训练，成本不可接受。

因此我们引入一个条件化的**门控模块 CGM（Conditional Gate Module）**：
它是唯一新增、也是唯一被训练的模块（数万参数级别），在特征层面按帧决定
“这一帧的语义内容是否要被抹掉”。

---

## 2. 基线 vs CGM 对比

| 维度 | 基线 TagSpeech | TagSpeech + CGM（本设计） |
| --- | --- | --- |
| 输入 | 会议音频 | 会议音频 + K 段 enrollment 音频 |
| 新增参数 | — | 仅 CGM（Linear→ReLU→Linear，≈ (3D+1)×H + H 量级） |
| 可训练参数 | 双投影器（编码器 / LLM 冻结） | **只有 CGM**，其余全部冻结 |
| 语义分支 | `semantic_projector(semantic_outs)` | `sem' = g·perturb + (1−g)·sem`，`g` 为帧级门控 |
| 声纹分支 | `voice_projector(voice_outs)` | **完全不变**（保留 diarization 证据） |
| 数字锚点 | 投影后插入 | 调制**之后**再插入（锚点永不被扰动） |
| 目标说话人 `<text>` | 正常转写 | 乱码 / 消失 |
| 目标说话人 `<speaker>` | 正常输出 | **仍然正常输出** |
| 切换遗忘对象 | 需重训 | 换一组 enrollment 向量即可，零训练 |
| 无 enrollment 时 | — | 与基线逐位一致（`g` 恒为 0 分支不执行） |

---

## 3. 架构图

### 3.1 基线 TagSpeech

```mermaid
flowchart LR
    A[会议音频 fbank<br/>x, x_lens] --> SE[语义编码器<br/>Zipformer]
    A --> VE[声纹编码器<br/>Zipformer]
    SE -->|semantic_outs B,Ts0,D| SP[semantic_projector]
    VE -->|voice_outs B,Tv,D| VP[voice_projector]
    SP -->|semantic_features B,Ts,Dllm| SA[插入数字锚点]
    VP -->|voice_features B,Tvp,Dllm| VA[插入数字锚点]
    SA --> LLM[Qwen2.5-7B<br/>frozen]
    VA --> LLM
    LLM --> OUT["&lt;text&gt;...&lt;/text&gt;<br/>&lt;speaker&gt;...&lt;/speaker&gt;"]
```

### 3.2 TagSpeech + CGM（遗忘）

```mermaid
flowchart LR
    A[会议音频 fbank] --> SE[语义编码器]
    A --> VE[声纹编码器]
    ENR[K 段 enrollment 音频] --> VE2[声纹编码器<br/>共享权重]
    VE2 -->|mask 平均池化 + L2| E["E: B,K,D"]

    VE -->|"voice_outs B,Tv,D<br/>(投影前)"| CGM{{CGM<br/>Linear→ReLU→Linear}}
    E --> CGM
    CGM -->|"g_k B,Tv,K"| MAX[对 K 取 max<br/>并集门控]
    MAX -->|"g B,Tv"| MAP[帧率映射<br/>voice 栅格 → semantic 栅格]

    SE --> SP[semantic_projector]
    SP -->|"sem B,Ts,Dllm"| MOD["sem' = g·perturb + (1−g)·sem"]
    MAP --> MOD
    MOD --> SA[插入数字锚点]

    VE -->|voice_outs| VP[voice_projector]
    VP --> VA[插入数字锚点]

    SA --> LLM[Qwen2.5-7B<br/>frozen]
    VA --> LLM
    LLM --> OUT["&lt;text&gt;: 目标说话人乱码<br/>&lt;speaker&gt;: 完整保留"]
```

---

## 4. CGM 模块定义

文件：`tagspeech/cgm.py`

```
ConditionalGateModule(voice_dim=D, hidden_dim=H, gate_bias_init=-4.0)
```

- **输入**
  - `voice_outs: [B, T, D]`——**声纹投影前**的编码器输出。必须用投影前特征：
    `voice_projector` 把特征映射到 LLM 语义空间，破坏了声纹判别所依赖的度量几何；
    投影前的空间正是 enrollment 嵌入所在的空间，余弦相似度才有意义。
  - `enrollments E: [B, K, D]`——K 个待遗忘说话人的注册嵌入（同一声纹编码器 + mask 平均池化 + L2 归一化）。
  - 可选 `voice_mask: [B, T]`、`enrollment_mask: [B, K]`（True 表示 padding）。
- **融合特征**：逐帧 × 逐说话人拼接 `[v ; e ; v ⊙ e ; cos(v, e)]`，维度 `3D + 1`。
  逐元素积与余弦提供显式的相似度信号，让小 MLP 不必自己学出内积。
- **网络**：`Linear(3D+1, H) → ReLU → Linear(H, 1)`，结构对齐 `src/auden/models/lalm/model.py` 的 `EncoderProjector`。
- **输出**
  - `g_k = sigmoid(logits): [B, T, K]`——第 k 个注册说话人在第 t 帧的“命中概率”。
  - `g = max_k g_k: [B, T]`——**并集门控**：只要命中任意一个待遗忘说话人，该帧就要被抹掉。
- **初始化**：输出层权重置零、bias 置 `-4.0`，即未训练时 `g ≈ 0.018`，模型行为退化到基线，
  训练从“什么都不遗忘”开始，避免早期破坏 LLM 输入分布。

### 时间栅格与帧率换算

- Zipformer 的总下采样倍率 = `Conv2dSubsampling`(×2) × `output_downsampling_factor`(默认 2) = **4**，
  即 fbank 10 ms 帧 → 声纹编码器 **40 ms/帧**。代码中以
  `TagSpeechForgetModel.voice_frame_subsampling` 暴露该倍率，帧级标签与门控换算都以它为准。
- 语义分支在投影器里再下采样 `semantic_projector_ds_rate`（默认 4），
  故 `semantic_frame_subsampling = 4 × 4 = 16` 个 fbank 帧 ≈ **160 ms/帧**。
- 映射：一个语义帧覆盖 `ratio = 16/4 = 4` 个声纹帧，取该窗口内 `g` 的 **max**（与并集门控一致：
  窗口内任一帧命中即整帧遗忘）。padding 帧一律置 0。
- **必须在插入数字锚点之前完成映射与调制**：锚点插入会打乱帧下标与真实时间的线性关系，
  且锚点 embedding 属于“时间坐标信息”，不应被扰动。

---

## 5. forward 伪代码

```python
def _forward_dual_audio_features(self, x, x_lens):
    # 1) 基线四元组（尚未插入数字锚点）
    sem, voice, sem_lens, voice_lens = TagSpeechBaseModel._forward_dual_audio_features(self, x, x_lens)

    if self._enrollments is not None:
        # 2) 取投影前 voice_outs（由 voice_encoder 的 forward hook 捕获）
        voice_outs, voice_frame_lens = self._voice_encoder_out, self._voice_encoder_out_lens

        # 3) 逐帧 × 逐说话人门控，K 上取 max
        g_k, g = self.cgm(voice_outs, E, voice_mask, enrollment_mask)   # [B,Tv,K], [B,Tv]

        # 4) 帧率映射：voice 栅格 -> semantic 栅格（用插锚点前的 lens）
        ratio = self.semantic_frame_subsampling / self.voice_frame_subsampling
        g_sem[b, j] = max(g[b, floor(j*ratio) : max(floor((j+1)*ratio), floor(j*ratio)+1)])
        g_sem[b, j] = 0  for j >= sem_lens[b]

        # 5) 软调制语义分支；声纹分支不动
        perturb = 0                      if perturb_mode == "zero"
                  N(0, std(sem)^2)       if perturb_mode == "noise"
        sem = g_sem * perturb + (1 - g_sem) * sem

    # 6) 最后才插入数字锚点（两路都插）
    sem,   sem_lens   = self._insert_numeric_anchors(sem,   sem_lens,   cfg.semantic_anchor_interval)
    voice, voice_lens = self._insert_numeric_anchors(voice, voice_lens, cfg.voice_anchor_interval)
    return sem, voice, sem_lens, voice_lens
```

其余接口：

- `encode_enrollments(x, x_lens) -> [K, D]`：mask 平均池化 + L2 归一化，参照
  `src/auden/models/clap/model.py` 的 `encode_audio`；
- `encode_enrollment_waveforms(paths_or_waveforms)`：波形/文件入口；
- `set_enrollments(E, mask)` / `clear_enrollments()` / `enrollment_context(E, mask)`：运行时注入；
- `forward(..., enrollments=...)` / `generate(..., enrollments=...)`：单次调用注入。

未提供 enrollment 时，`_forward_dual_audio_features` 与 `TagSpeechModel` 完全等价。

---

## 6. 训练方案

文件：`tagspeech/cgm_trainer.py`（`CgmTrainer`，继承 `src/auden/trainer/ddp_trainer.py::BaseTrainer`）。

- **参数冻结**：构造时把所有参数 `requires_grad_(False)`，仅打开 `model.cgm`；
  并覆写 `get_parameter_groups`，只把 CGM 参数交给 optimizer。
- **Enrollment 构造（批内自举）**：
  - 正样本：从当前 cut 内随机挑 `num_pos_enrollments` 个说话人，取其最长 supervision 对应的 fbank 片段；
  - 负样本：从**同 batch 其他 cut** 里挑不在本会议中的说话人，取其片段（模型必须学会“不在场就全 0”）；
  - 片段经 `encode_enrollments` 得到 `[B, K, D]`，未使用的槽位用 `enrollment_mask` 屏蔽。
- **门控标签**：由 `<speaker>` 时间戳（Lhotse supervision 的 `start` / `duration`）生成帧级 0/1 标签，
  时间→帧换算用 `frame_shift(10 ms) × voice_frame_subsampling(=4)`，即 40 ms 一帧；
  负样本说话人整行为 0。
- **损失**：

  ```
  L = ce_loss_weight * L_llm + gate_loss_weight * L_gate
  L_gate = masked_BCE(g_k, labels)          # 只在有效帧 × 有效槽位上平均
  L_llm  = 复用现有 forward 的 LLM 交叉熵路径
  ```

  `L_llm` 的监督目标是**遗忘后的 XML**：删掉待遗忘说话人的 `<text>` 行，
  `<speaker>` 段落原样保留（`construct_forget_xml`）。这样端到端梯度会推动门控
  “抹得足够干净、但别抹到别人”，而 BCE 提供了强定位先验、避免只靠 LLM 信号的慢收敛。
- **超参**（`cfg.trainer.cgm`）：`gate_loss_weight`、`ce_loss_weight`、
  `num_pos_enrollments`、`num_neg_enrollments`、`min_enrollment_frames`。
- **数据/入口**：沿用 `data_module.AsrDatamodule` 与 `configs/train.yaml`；
  把 `trainer.py::TagSpeechTrainer` 换成 `cgm_trainer.py::CgmTrainer`、模型换成
  `TagSpeechForgetModel` 即可复用现有 `train.py` 流程。

---

## 7. 局限

- **重叠语音是固有局限**：门控作用在帧上，是“时间维”的开关。当目标说话人与他人**同时**说话时，
  这一帧的语义特征里两个人的内容是混在一起的，抹掉它会连带损失他人的内容（漏字），
  保留它则会泄露目标说话人的内容。CGM 只能在“泄露”与“误伤”之间取一个由损失权重决定的折中，
  无法在特征层做真正的说话人分离。要根本解决需要在编码器前做目标说话人抽取 / 分离（如 TSE 前端）。
- **门控依赖声纹可分性**：短注册音频、强噪声、信道不匹配、同性同音色说话人都会降低 `g` 的判别度。
- **时间分辨率**：语义栅格约 160 ms/帧，边界处会有半帧量级的“抹多/抹少”，
  窗口 max 策略偏向“宁可多抹”。
- **LLM 的语言先验**：语义特征被置零后，冻结的 LLM 仍可能凭上下文与时间锚点“脑补”出貌似合理的文本；
  `perturb_mode="noise"` 通过注入噪声比纯置零更能破坏这种脑补，但也更容易干扰邻近帧。
- **未做形式化隐私保证**：本设计是经验性的内容抑制，不提供差分隐私或可证明的不可恢复性。

---

## 8. 交付物清单

| 文件 | 内容 |
| --- | --- |
| `tagspeech/DESIGN_CGM.md` | 本设计文档 |
| `tagspeech/cgm.py` | `ConditionalGateModule`：逐帧 × 逐说话人门控小 MLP |
| `tagspeech/model.py` | 新增 `TagSpeechForgetModel(TagSpeechModel)`：CGM 挂载、帧率映射、语义软调制、`encode_enrollments` 与运行时注入接口 |
| `tagspeech/cgm_trainer.py` | `CgmTrainer`：只训 CGM，门控 BCE + LLM 交叉熵 |
| `tagspeech/forget_speakers_demo.py` | 加载 `AudenAI/TagSpeech-AMI`，注入多段 enrollment，单次推理并打印 XML |
