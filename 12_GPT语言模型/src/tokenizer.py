"""字符级分词器（从零实现，不依赖任何分词库）。"""

from __future__ import annotations

import collections
import json
from pathlib import Path


class CharTokenizer:
    """字符 ↔ 整数 id 的双向映射。

    中文语料用字符级建模通常优于词级：词表小（几千）、不存在 OOV
    问题，“预测下一个字符”的目标也更容易观察。

    特殊 token：<unk> 表示语料中未出现过的字符（只在编码时可能用到）。
    """

    UNK = "<unk>"

    def __init__(self, stoi: dict[str, int], itos: list[str] | None = None) -> None:
        self.stoi = dict(stoi)
        if itos is None:
            itos = [""] * len(stoi)
            for ch, idx in stoi.items():
                itos[idx] = ch
        self.itos = list(itos)
        self._unk_id = self.stoi[self.UNK]

    # ------------------------------------------------------------------ 构建
    @classmethod
    def train(cls, texts: "str | list[str]", min_freq: int = 1, verbose: bool = False) -> "CharTokenizer":
        """统计字符频次并构建词表，频次低于 min_freq 的字符归入 <unk>。"""
        if isinstance(texts, str):
            texts = [texts]
        counter: collections.Counter = collections.Counter()
        for t in texts:
            counter.update(t)

        chars = sorted(c for c, n in counter.items() if n >= min_freq)
        itos = [cls.UNK] + chars          # <unk> 固定在 0 号位，便于调试
        stoi = {c: i for i, c in enumerate(itos)}
        if verbose:
            total = sum(counter.values())
            kept = sum(n for c, n in counter.items() if n >= min_freq)
            print(f"[分词器] 语料 {total:,} 字符，词表 {len(itos)} 个（覆盖率 {kept / max(total, 1):.4%}）")
        return cls(stoi, itos)

    # ------------------------------------------------------------------ 编解码
    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        """字符串 → id 列表。"""
        unk = self._unk_id
        return [self.stoi.get(ch, unk) for ch in text]

    def decode(self, ids) -> str:
        """id 列表 → 字符串（忽略 <unk>）。"""
        unk = self._unk_id
        return "".join(self.itos[int(i)] for i in ids if int(i) != unk)

    # ------------------------------------------------------------- 存取 / 描述
    def state_dict(self) -> dict:
        return {"type": "char", "itos": self.itos}

    @classmethod
    def from_state_dict(cls, state: dict) -> "CharTokenizer":
        itos = list(state["itos"])
        return cls({c: i for i, c in enumerate(itos)}, itos)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.state_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        return cls.from_state_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return f"CharTokenizer(vocab_size={self.vocab_size})"
