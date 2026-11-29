"""从 HuggingFace（镜像）流式拉中文长文本，落成本地 txt。

只取前 --chars 个字符就停，不会把整个数据集拖下来。

用法:
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    python hf_to_txt.py --dataset zxbsmk/webnovel_cn --chars 3000000 --out data/pretrain/novel.txt
    python hf_to_txt.py --dataset pleisto/wikipedia-cn-20230720-filtered --chars 2000000 --out data/pretrain/wiki.txt
"""

import argparse
import os

from datasets import load_dataset

# 常见文本字段名，按优先级探测
PREFER_KEYS = ("text", "content", "raw_content", "completion", "output", "story", "completion")


def pick_key(example):
    """从一条样本里找出真正装正文的那个字段。"""
    for k in PREFER_KEYS:
        v = example.get(k)
        if isinstance(v, str) and len(v.strip()) > 50:
            return k
    best, best_len = None, 0
    for k, v in example.items():
        if isinstance(v, str) and len(v) > best_len:
            best, best_len = k, len(v)
    return best


def main():
    parser = argparse.ArgumentParser(description="HF 流式抽中文长文本 -> txt")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default=None, help="如 wikipedia 的 20220301.zh")
    parser.add_argument("--split", default="train")
    parser.add_argument("--key", default=None, help="文本字段名，留空自动探测")
    parser.add_argument("--chars", type=int, default=2_000_000, help="累计字符上限")
    parser.add_argument("--min-len", type=int, default=20,
                        help="丢弃长度小于该值的行; 抓诗歌/短句语料时调到 5")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    total, rows, key = 0, 0, args.key
    with open(args.out, "w", encoding="utf-8") as f:
        for item in ds:
            if key is None:
                key = pick_key(item)
                if key is None:
                    continue
                print(f"自动选用字段: {key}")
            text = str(item.get(key) or "").strip()
            if len(text) < 20:
                continue
            for line in text.splitlines():
                line = " ".join(line.split())
                if len(line) >= args.min_len:
                    f.write(line + "\n")
                    total += len(line) + 1
                    rows += 1
            if total >= args.chars:
                break

    print(f"{args.out}: {rows:,} 行, {total:,} 字符")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
