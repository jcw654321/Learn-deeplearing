# 11 · 从零实现 GPT 小语言模型

> 课程项目 3：**Build Your Own Small Language Model**
> 只用 PyTorch 的基础张量算子，从零实现一个 GPT-2 风格的语言模型，并完成
> 预训练、文本生成、下游微调与自注意力性能优化。
> **全程不依赖 `transformers` 等高层库。**

---

## 1. 作业要求对照

### 基本要求

| 要求 | 实现位置 | 说明 |
| --- | --- | --- |
| 只使用基础张量库（PyTorch） | 全部代码 | 无任何 `transformers` / `huggingface` 依赖 |
| 实现 Transformer 块 | [`src/model.py`](src/model.py) 的 `Block`、`MLP` | pre-LN + 残差 + FFN |
| **自注意力机制** | [`src/attention.py`](src/attention.py) | 从矩阵乘 + softmax 手写，含因果掩码 |
| **前馈网络 FFN** | `MLP`（`d → 4d → d`，GELU） | GPT-2 结构 |
| **完整预训练循环** | [`src/trainer.py`](src/trainer.py)、[`预训练.py`](预训练.py) | 前向 → 交叉熵损失 → 反向 → 梯度裁剪 → 参数更新 |
| 损失随训练下降 | [`images/`](images) 中的损失曲线 | 见下方实验结果 |
| **文本生成** | [`src/generate.py`](src/generate.py)、[`文本生成.py`](文本生成.py) | 贪心 / 温度 / Top-k / Top-p + KV Cache |

### 额外要求

| 要求 | 实现位置 | 说明 |
| --- | --- | --- |
| **完整 GPT-2 架构** | `src/model.py` | 多头注意力、多层堆叠、LayerNorm、位置编码、权重共享、GPT-2 初始化 |
| **微调下游任务** | [`微调.py`](微调.py) | 预训练 → 代码补全微调，前后对比 + 遗忘检验 |
| **自注意力性能优化** | [`src/attention.py`](src/attention.py)、[`注意力性能对比.py`](注意力性能对比.py) | 在线 softmax（手写 Flash 思路）、SDPA 融合内核、KV Cache、GQA/MQA |

---

## 2. 目录结构

```
11_GPT语言模型/
├── 数据准备.py            # 构建语料 + 字符级词表
├── 预训练.py              # 预训练入口（完整训练循环）
├── 微调.py                # 下游微调（代码补全）+ 前后对比
├── 文本生成.py            # 加载权重生成文本，可对比 KV Cache 加速
├── 注意力性能对比.py       # 自注意力优化对比实验（速度 / 内存 / 缓存 / GQA）
├── 一键运行.py            # 一键复现全部流程
├── src/
│   ├── config.py          # 模型与训练超参数
│   ├── tokenizer.py       # 字符级分词器
│   ├── data.py            # 语料清洗、切分、批采样
│   ├── attention.py       # 4 种自注意力实现 + 因果掩码 + KV Cache
│   ├── model.py           # 完整 GPT-2（LayerNorm / GELU / Block / GPT）
│   ├── generate.py        # 采样策略与增量解码
│   ├── trainer.py         # 训练循环（预训练/微调共用）
│   ├── benchmark.py       # 性能对比实验的实现
│   └── utils.py           # 种子、设备、日志、绘图、内存统计
├── tests/自检测试.py       # 19 项核心自检（形状/因果性/缓存一致性/对拍/过拟合）
├── docs/
│   ├── 实验报告.md                      # 实验报告（原理、实现、结果、分析）
│   └── Project3_Proposal_EN_lyrics.pptx # 第 6 周选题提案（最终版）：英文 9 页 / 5 分钟，以「歌词生成」为核心
├── data/                  # 语料与词表（体积大，已 gitignore）
├── model/                 # 训练好的权重（已 gitignore）
├── logs/                  # 训练日志 csv / 生成样例 / 对比报告
└── images/                # 损失曲线与性能对比图
```

---

## 3. 快速开始

```bash
cd 12_GPT语言模型

# 0) 核心自检（约 10 秒，不需要训练）
python tests/自检测试.py

# 1) 一键复现：数据准备 → 预训练 → 微调 → 性能对比（CPU 约 30~40 分钟）
python 一键运行.py

# 也可以分步运行 ------------------------------------------------------
python 数据准备.py                  # 构建 pretrain.txt / finetune_code.txt / tokenizer.json
python 预训练.py --steps 1000       # 预训练
python 微调.py --steps 400          # 代码补全微调
python 注意力性能对比.py --T 64,128,256,512

# 改进版预训练（扩充语料 + 加强正则化，解决小语料过拟合，见实验报告 5.2.2）
python 预训练.py --out-name pretrain_v2 --steps 300 --dropout 0.2 --weight-decay 0.2 \
                 --lr 2e-3 --min-lr 2e-4
# 断点续训 / 继续预训练（从 v2 权重继续训练到 600 步）
python 预训练.py --resume model/pretrain_v2.pt --out-name pretrain_v3 --steps 300 --dropout 0.2 --weight-decay 0.2 --lr 2e-3 --min-lr 2e-4
python 文本生成.py --ckpt model/pretrain_v3.pt --prompt "想要和你" --tokens 120

# 2) 用训练好的权重生成文本
python 文本生成.py --prompt "想要和你" --tokens 150
python 文本生成.py --ckpt model/finetune_code.pt --prompt "def train():" --tokens 120
python 文本生成.py --prompt "深度学习" --greedy --compare-cache   # 对比 KV Cache 加速
```

训练完成后 `model/` 下会有这些权重（`model/` 已 gitignore，只保留在本地）：

| 权重文件 | 说明 |
| --- | --- |
| `pretrain.pt` / `pretrain_best.pt` | 主实验：167k 字符语料训练 1000 步（及验证损失最优检查点） |
| `pretrain_v2.pt` / `pretrain_v2_best.pt` | 改进实验：232k 字符语料 + 更强正则化，训练 300 步 |
| `pretrain_v3.pt` | 在 v2 基础上续训到 600 步，**生成效果最好**，推荐用于演示 |
| `finetune_code.pt` / `finetune_code_best.pt` | 代码补全微调后的模型 |

---

## 4. 模型架构

```
        token id (B, T)
              │
        ┌─────▼──────────────┐
        │  词嵌入 Embedding   │  (vocab=2783 → 256)
        │  + 位置编码         │  可学习绝对位置编码（GPT-2 做法，可切换正弦编码）
        └─────┬──────────────┘
              │  × 6 层 Transformer Block
        ┌─────▼──────────────────────────────────────┐
        │  LayerNorm → 因果多头自注意力 → 残差        │
        │  LayerNorm → FFN(d→4d→d, GELU) → 残差      │
        └─────┬──────────────────────────────────────┘
              │
        LayerNorm → LM Head（与词嵌入共享权重）→ logits (B, T, 2778)
```

与 GPT-2 对齐的实现细节：

- **pre-LN** 结构 + 输出前再做一个 LayerNorm；
- **多头自注意力**：`q/k/v` 独立线性投影，`1/√d_head` 缩放，上三角掩码保证因果性；
- **FFN**：`4×` 扩维 + GELU（tanh 近似，GPT-2 原文）；
- **Dropout 0.1**；
- **权重初始化** `N(0, 0.02)`，残差分支输出层再除以 `√(2·n_layer)`；
- **权重共享**（词嵌入 ↔ 输出层），LayerNorm 与 Linear 均带偏置。

| 预设 | 层数 | d_model | 头数 | 上下文 | 参数量（词表 2783 时实测） |
| --- | --- | --- | --- | --- | --- |
| `tiny` | 2 | 128 | 4 | 64 | 0.76M |
| **`small`（本项目默认）** | 6 | 256 | 8 | 128 | **5.48M** |
| `medium` | 8 | 384 | 8 | 192 | 15.34M |
| `gpt2_124m`（结构核对用） | 12 | 768 | 12 | 1024 | ≈124M（词表 50257） |

`GPTConfig.gpt2_124m()` 可以搭出与 GPT-2 完全一致的结构并核对参数量
（`python tests/自检测试.py --gpt2`），本项目不加载官方权重，全程从零训练。

---

## 5. 数据

不依赖任何外部下载，全部使用本机已有的本地语料：

| 用途 | 来源 | 规模 |
| --- | --- | --- |
| 预训练 | 深度学习讲义 Markdown（章节讲义 5 篇 + 课堂笔记 6 篇，共 11 篇） | 169,068 字符 |
| 预训练 | 周杰伦歌词语料（复用 `09_RNN/案例_生成杰伦歌词/data`） | 62,962 字符 |
| 微调 | 本仓库 `01`~`10` 章的全部 Python 源码（29 个文件） | 45,522 字符 |

合计预训练语料 **232,031 字符**（≈23.2 万字符），字符级词表 **2783**（覆盖率 100%）。
分词器在“预训练语料 ∪ 微调语料”上构建，因此代码里的符号也都在词表内。
`data/meta.json` 里记录了每条语料的具体来源文件与统计信息。

> 附：主实验（`pretrain.pt`）使用较早的 167,196 字符语料训练 1000 步，
> 结果与过拟合分析见 [`docs/实验报告.md`](docs/实验报告.md) 5.2 节；
> 扩充语料后的改进实验（`pretrain_v2.pt`）验证损失不再反弹。

---

## 6. 性能优化：自注意力的四种实现

`src/attention.py` 中四种实现数学等价（对拍误差 < 1e-6），但代价差别很大：

| 实现 | 复杂度（时间/内存） | 特点 |
| --- | --- | --- |
| `loop_attention` 逐元素循环 | O(T²) / O(T²) | 最直观、最慢，仅用于教学对拍 |
| `naive_attention` 批量矩阵乘 | O(T²) / **O(T²)** | 显式生成 (B,H,T,T) 注意力矩阵 |
| `online_softmax_attention` 在线 softmax | O(T²) / **O(T·chunk)** | 手写 FlashAttention 的分块 + running max/sum 算法 |
| `sdpa_attention` | O(T²) / O(T) | PyTorch 融合算子（flash / mem-efficient 内核） |
| **KV Cache 增量解码** | 每步 O(T) 而非 O(T²) | 生成时复用历史 K/V，自回归解码显著加速 |
| **GQA / MQA** | 缓存缩小 k 倍 | K/V 头数少于 Q 头数，压缩 KV Cache |

具体实测数据见 [`docs/实验报告.md`](docs/实验报告.md) 与 `images/` 下的对比图。

---

## 7. 自检测试

```bash
python tests/自检测试.py
```

覆盖 19 项检查：分词器往返、前向形状、权重共享、手写 LayerNorm 统计性质、
反向传播梯度、**因果性**（改动未来 token 不影响过去输出）、
**KV Cache 与整段前向的一致性**、四种注意力实现两两对拍、采样策略、
小样本过拟合（验证训练循环确实让损失下降）。

---

## 8. 复现环境

- Python 3.14（Windows），CPU 版 PyTorch 2.13；
- 依赖：`torch`、`numpy`、`matplotlib`（绘图）；**无需 transformers**；
- 固定随机种子（`--seed`，默认 1337），同一配置多次运行结果基本一致；
- 无 GPU：默认 `small` 配置在 CPU 上约 1~2 秒/步（batch 32 × 128 token，
  实测吞吐 1200~3300 token/s，取决于机器负载）。

## 9. 参考

- Vaswani et al., *Attention Is All You Need*, 2017.
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019.
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022.
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models*, 2023.
