import os

import torch
import jieba


DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "jaychou_lyrics.txt")


# 构建词表
def build_vocab():
    unique_words, all_words = [], []
    #获取所有不重复的词
    for line in open(DATA_PATH, encoding="utf-8"):
        words = jieba.lcut(line)
        all_words.append(words)
        for word in words:
            if word not in unique_words:
                unique_words.append(word)

    # 空格作句子结束符，数据里没有空格时补一个
    if " " not in unique_words:
        unique_words.append(" ")
    word_count = len(unique_words)
    #构建词到索引的映射
    word_to_idx = {word: idx for idx, word in enumerate(unique_words)}

    #将所有行歌词中的词转换为索引
    corpus_idx = []
    for words in all_words:
        corpus_idx.extend(word_to_idx[w] for w in words)
        corpus_idx.append(word_to_idx[" "])   # 添加句子结束标志
    return unique_words, word_to_idx, word_count, corpus_idx


def causal_mask(q_len, k_len, device="cpu"):
    """因果(下三角)掩码, 形状 (1, q_len, k_len), 1=可见 0=屏蔽。

    q_len != k_len 用于解码器 cross-attention: query 是解码器长度, key 是编码器长度。
    效果: 位置 i 只能看到 key 中 j <= i 的部分, 保证不偷看未来。
    """
    return torch.tril(torch.ones(q_len, k_len, device=device)).unsqueeze(0)


class LyricsDataset(torch.utils.data.Dataset):
    """滑窗切样本: 输入 window 个连续词, 标签是整体右移一位的 window 个词"""

    def __init__(self, corpus_idx, window=64, stride=32):
        self.inputs, self.labels = [], []
        for start in range(0, len(corpus_idx) - window - 1, stride):
            self.inputs.append(corpus_idx[start:start + window])
            self.labels.append(corpus_idx[start + 1:start + window + 1])

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return torch.tensor(self.inputs[idx]), torch.tensor(self.labels[idx])
