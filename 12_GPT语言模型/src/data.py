"""语料读取、清洗、切分与批采样。"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------- 语料清洗
_IMG_MD = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_TAG = re.compile(r"<[^>]{1,80}>")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def clean_markdown(text: str) -> str:
    """把 Markdown 讲义清洗成更接近自然语言的纯文本。

    去掉图片链接 / HTML 标签 / 标题井号，但保留代码块（代码也是要学的文本）。
    """
    text = _IMG_MD.sub("", text)
    text = _HTML_TAG.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    return text


def normalize_text(text: str) -> str:
    """统一换行与空白，保证语料干净一致。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def read_corpus(paths, cleaner=None) -> str:
    """按顺序读取多个文本文件并拼接为一个长字符串（缺失文件自动跳过）。"""
    chunks = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        chunks.append(cleaner(text) if cleaner else text)
    return normalize_text("\n\n".join(chunks))


# -------------------------------------------------------------------- 数据切分
def split_ids(ids: list[int], val_ratio: float = 0.1) -> tuple[list[int], list[int]]:
    """按顺序切分训练集 / 验证集（不随机打乱，保持文本连续性）。"""
    n_val = max(1, int(len(ids) * val_ratio))
    return ids[:-n_val], ids[-n_val:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device,
              generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """随机采样一批 (输入, 目标)。

    x: (batch, block_size)  连续的字符 id
    y: (batch, block_size)  右移一位，即每个位置要预测的“下一个字符”
    """
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"语料太短（{len(data)} 个 token），切不出长度 {block_size} 的样本")
    ix = torch.randint(max_start, (batch_size,), generator=generator)
    x = torch.stack([data[i: i + block_size] for i in ix])
    y = torch.stack([data[i + 1: i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


class LMDataset(Dataset):
    """把整篇语料按固定长度切成互不重叠的样本（DataLoader 版，便于 epoch 语义）。"""

    def __init__(self, ids: list[int], block_size: int) -> None:
        self.ids = ids
        self.block_size = block_size
        self.n = max(0, (len(ids) - 1) // block_size)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        start = idx * self.block_size
        x = self.ids[start: start + self.block_size]
        y = self.ids[start + 1: start + 1 + self.block_size]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def make_loader(ids: list[int], block_size: int, batch_size: int, shuffle: bool = True,
                seed: int = 1337, num_workers: int = 0) -> DataLoader:
    """构造 DataLoader（训练脚本默认可选择使用）。"""
    ds = LMDataset(ids, block_size)
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=num_workers)


def corpus_stats(text: str) -> dict:
    """语料统计信息，写入 meta.json 便于写报告。"""
    lines = text.count("\n")
    return {"chars": len(text), "lines": lines, "avg_line_len": round(len(text) / max(lines, 1), 2)}
