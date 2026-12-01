import json
import os
import random
from collections import Counter

import jieba
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
LYRICS_PATH = os.path.join(DATA_DIR, "lyrics")
VOCAB_PATH = os.path.join(DATA_DIR, "vocab.json")

PAD_TOKEN = " "
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [UNK_TOKEN, PAD_TOKEN]

# 字符级(True) / 词级(False)。改了它必须重跑 pretrain 和 finetune:
# 词表内容、embedding 尺寸、窗口语义全变, 旧 ckpt 一律不能用。
CHAR_LEVEL = True


def tokenize(line):
    """统一切分入口, 全项目只走这一处, 保证 pretrain/finetune/generate 完全一致。

    字符级: 逐字切并丢弃空白。必须丢 —— PAD_TOKEN 就是空格,
            行内的空格(英文/数字之间的分隔)会被当成"句子结束",
            训练时就在句子中间插换行。
    词级:  jieba 分词(原逻辑)。
    """
    return [ch for ch in line if not ch.isspace()]



def set_char_level(flag):
    """从 ckpt 恢复切分方式。finetune/generate 加载模型后必须调用,
    否则会用当前的全局默认值去编码, 和训练时不一致, 输入全是错的 id。"""
    global CHAR_LEVEL
    CHAR_LEVEL = bool(flag)


def read_lines(path):
    """逐行读取并 strip。

    原实现直接遍历 open(), 行尾的 \\n 会被 jieba 切成一个独立 token 混进词表。
    """
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line

def build_vocab(files=None, min_freq=1, max_vocab=None, protect=None):
    """在整个语料上统计词频建词表, 返回 (vocab, word_to_idx)。

    protect: 额外文件列表, 其中的词豁免 min_freq（低频也参与排序）。
             注意豁免的只是"频率门槛", 不是"长度上限":
             词表总长度严格 <= max_vocab(含 UNK/PAD), 保护词同样要和普通词按词频竞争。
             否则 max_vocab 形同虚设 —— 之前就是被 extras 全量追加撑成了 29413。
             想少出 <unk> 请调大 max_vocab, 而不是靠 protect 硬塞。
    """
    if files is None:
        files = [LYRICS_PATH]

    counter = Counter()
    for path in files:
        for line in read_lines(path):
            counter.update(tokenize(line))

    protected = set()
    for path in (protect or []):
        for line in read_lines(path):
            protected.update(tokenize(line))

    # most_common() 已经按词频降序, 所以直接切片就是取频率最高的前 N 个
    words = [w for w, cnt in counter.most_common()
             if (cnt >= min_freq or w in protected)
             and w not in SPECIAL_TOKENS and w.strip()]
    if max_vocab:
        words = words[:max(0, max_vocab - len(SPECIAL_TOKENS))]

    vocab = SPECIAL_TOKENS + words
    return vocab, {w: i for i, w in enumerate(vocab)}


def encode_lines(path, word_to_idx):
    """每行 -> 一条 id 序列, 行尾追加 PAD 作为句子结束符"""
    unk_id = word_to_idx[UNK_TOKEN]
    pad_id = word_to_idx[PAD_TOKEN]
    lines = []
    for line in read_lines(path):
        ids = [word_to_idx.get(w, unk_id) for w in tokenize(line)]
        ids.append(pad_id)
        lines.append(ids)
    return lines


def encode_corpus(path, word_to_idx):
    """每行 -> 平铺的 id 列表(跨行连续)"""
    return [i for line in encode_lines(path, word_to_idx) for i in line]


def split_blocks(lines, val_ratio=0.05, block_lines=200, seed=1337):
    """按"连续若干行"为块随机切分验证集。

    不按末尾 5% 顺序切: 语料按歌曲排列, 末尾 5% 是另外几首歌,
    分布和训练集不同, 验证损失会虚高甚至一路向上。
    """
    rng = random.Random(seed)
    blocks = [lines[i:i + block_lines] for i in range(0, len(lines), block_lines)]
    if len(blocks) <= 1:
        return lines, []

    n_val = max(1, min(len(blocks) - 1, round(len(blocks) * val_ratio)))
    val_idx = set(rng.sample(range(len(blocks)), n_val))
    train_lines, val_lines = [], []
    for i, block in enumerate(blocks):
        (val_lines if i in val_idx else train_lines).extend(block)
    return train_lines, val_lines


def save_vocab(vocab, path=VOCAB_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    return path


def load_vocab(path=VOCAB_PATH):
    with open(path, encoding="utf-8") as f:
        vocab = json.load(f)
    return vocab, {w: i for i, w in enumerate(vocab)}


def causal_mask(q_len, k_len, device="cpu"):
    """因果(下三角)掩码, 形状 (1, q_len, k_len), 1=可见 0=屏蔽。"""
    return torch.tril(torch.ones(q_len, k_len, device=device)).unsqueeze(0)


class TextDataset(torch.utils.data.Dataset):
    """滑窗切样本: window 个连续词 -> 右移一位的 window 个词。

    lines 可传 list[int](整段平铺) 或 list[list[int]](按行), 窗口在整段内滑动。
    """

    def __init__(self, lines, window=64, stride=32):
        if lines and isinstance(lines[0], (list, tuple)):
            lines = [i for seq in lines for i in seq]

        self.inputs, self.labels = [], []
        for start in range(0, len(lines) - window - 1, max(stride, 1)):
            self.inputs.append(lines[start:start + window])
            self.labels.append(lines[start + 1:start + window + 1])

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return torch.tensor(self.inputs[idx]), torch.tensor(self.labels[idx])


LyricsDataset = TextDataset   # 兼容旧名字
