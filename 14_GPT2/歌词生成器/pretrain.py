"""阶段一: 在大语料上做预训练, 产出 model/gpt2_pretrain.pth

用法:
    python pretrain.py                                   # 默认读 data/pretrain/*.txt
    python pretrain.py --corpus D:/corpus/lyrics --epochs 3
"""

import argparse
import glob
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")                   # 无界面后端: 后台跑训练也能存图, 不会卡在弹窗
import matplotlib.pyplot as plt         # noqa: E402

import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data_process import (CHAR_LEVEL, DATA_DIR, LYRICS_PATH, TextDataset, build_vocab,
                          encode_lines, save_vocab, split_blocks)
from gpt2 import GPT
from trainer import build_optimizer, fit, make_scheduler

MODEL_DIR = os.path.join(HERE, "model")
LOGS_DIR = os.path.join(HERE, "logs")
IMAGES_DIR = os.path.join(HERE, "images")
PRETRAIN_DIR = os.path.join(DATA_DIR, "pretrain")
LYRICS_DIR = os.path.join(DATA_DIR, "lyrics")       # 多歌手歌词目录

MODEL_KWARGS = dict(N=10, d_model=256, head=8, d_ff=1024, max_len=256, dropout=0.1)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False          # 正常显示负号
plt.rcParams["figure.dpi"] = 120


#搜集传入路径下所有文件
def collect_files(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.txt"))))
        elif os.path.isfile(p):
            files.append(p)
    return files


def lyric_files():
    """data/lyrics 下所有歌手歌词。LYRICS_PATH 是目录, 原来那个 isfile 判断必然是 False。"""
    files = sorted(glob.glob(os.path.join(LYRICS_DIR, "*.txt")))
    if os.path.isfile(LYRICS_PATH):                 # 兼容老的单文件歌词
        files.append(LYRICS_PATH)
    return files


def take_blocks(lines, ratio, block_lines=200, seed=0):
    """按块随机抽 ratio 比例的行, 块内顺序不变。

    语料按歌曲顺序排列, 直接取前 20% 只会拿到最早那几首歌, 分布会偏,
    所以先切成 block_lines 的块再随机抽块(粒度较粗, 实际比例会有浮动, 属正常)。
    """
    if ratio <= 0:
        return []
    if ratio >= 1.0:
        return list(lines)
    blocks = [lines[i:i + block_lines] for i in range(0, len(lines), block_lines)]
    if len(blocks) <= 1:                            # 太短, 退化成按行截断
        return list(lines[:max(1, int(len(lines) * ratio))])
    k = max(1, round(len(blocks) * ratio))
    picked = sorted(random.Random(seed).sample(range(len(blocks)), min(k, len(blocks))))
    return [l for i in picked for l in blocks[i]]


def plot_history(history, save_path, best_epoch=0, title="预训练损失曲线"):
    """把 fit() 返回的 history 画成曲线并存盘, 同时把 val 最低点标出来。

    形状判读:
      Train 降 + Val 降        -> 正常收敛
      Train 降 + Val 触底回升  -> 过拟合(降低 lr / 加正则 / 加数据)
      Train 和 Val 都不动      -> 学习率太小或数据有问题
      Val 一直明显高于 Train   -> train/eval 差异(dropout/label smoothing) 或分布不同
    """
    train = history.get("train") or []
    val = history.get("val") or []
    if not train:
        print("  [绘图] 没有训练记录, 跳过")
        return None

    epochs = list(range(1, len(train) + 1))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(epochs, train, marker="o", ms=3.5, lw=1.8, label="Train")
    ax.plot(epochs, val, marker="s", ms=3.5, lw=1.8, label="Val")
    if 1 <= best_epoch <= len(val):
        ax.scatter([best_epoch], [val[best_epoch - 1]], s=110, marker="*",
                   color="#C44E52", zorder=5,
                   label=f"最佳 Epoch {best_epoch} ({val[best_epoch - 1]:.4f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("交叉熵损失")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    print(f"损失曲线: {save_path}")
    return save_path


def main():
    parser = argparse.ArgumentParser(description="GPT2 歌词生成器 - 阶段一: 预训练")
    parser.add_argument("--corpus", nargs="+", default=[PRETRAIN_DIR], help="语料文件或目录")
    parser.add_argument("--min-freq", type=int, default=3, help="词频低于该值归入 <unk>")
    parser.add_argument("--max-vocab", type=int, default=6000, help="词表上限(含特殊符号)")
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--corpus-ratio", type=float, default=1.0,
                        help="预训练语料(novel/poetry)只用多少比例, 小于 1 用于快速试验")
    parser.add_argument("--lyrics-ratio", type=float, default=0.2,
                        help="歌词只有这一部分进预训练, 其余留给微调阶段")
    parser.add_argument("--lyrics-val-ratio", type=float, default=0.1,
                        help="歌词里为微调预留的验证块比例(预训练绝不使用), "
                             "必须与 finetune.py 的 --val-ratio 保持一致")
    args = parser.parse_args()

    files = collect_files(args.corpus)
    if not files:
        print(f"没有找到预训练语料, 请把 *.txt 放到 {PRETRAIN_DIR}, 或用 --corpus 指定")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    print("device:", device)

    # 词表只在预训练语料上建一次, 微调和生成阶段都复用它
    # 歌词既要进词表(protect), 也要出现在 counter 里, 否则 only-in-lyrics 的词仍会丢
    lyric_corpus = lyric_files()
    train_corpus = list(dict.fromkeys(files + lyric_corpus))

    vocab, word_to_idx = build_vocab(train_corpus, min_freq=args.min_freq,
                                     max_vocab=args.max_vocab, protect=lyric_corpus or None)
    save_vocab(vocab)
    print(f"预训练语料 {len(files)} 个文件, 歌词 {len(lyric_corpus)} 个文件, "
          f"词表 {len(vocab)}/{args.max_vocab}")

    train_lines, val_lines = [], []
    for f in files:                                  # 验证集只从预训练语料里切
        tr, va = split_blocks(encode_lines(f, word_to_idx), args.val_ratio, seed=args.seed)
        val_lines.extend(va)
        train_lines.extend(take_blocks(tr, args.corpus_ratio, seed=args.seed))

    # 歌词只放一小部分进预训练, 分两步:
    #   ① 先用与 finetune.py 相同的 (lyrics_val_ratio, seed) 切出验证块, 直接丢弃 ——
    #      这批块预训练绝不碰, 微调时的 val 才是真正没见过的文本。
    #   ② 剩下的训练块里再随机抽 --lyrics-ratio(默认 20%) 进预训练, 其余留给微调阶段。
    lyric_used = []
    for f in lyric_corpus:
        tr, _ = split_blocks(encode_lines(f, word_to_idx), args.lyrics_val_ratio, seed=args.seed)
        lyric_used.extend(take_blocks(tr, args.lyrics_ratio, seed=args.seed + 1))
    train_lines.extend(lyric_used)

    print(f"训练集: 预训练语料 {sum(len(l) for l in train_lines) - sum(len(l) for l in lyric_used):,} token"
          f" + 歌词 {sum(len(l) for l in lyric_used):,} token"
          f"（歌词仅用 {args.lyrics_ratio:.0%}, 另留 {args.lyrics_val_ratio:.0%} 给微调验证）")

    train_ds = TextDataset(train_lines, args.window, args.stride)
    val_ds = TextDataset(val_lines, args.window, args.stride)
    print(f"训练样本 {len(train_ds)},  验证样本 {len(val_ds)}")
    if not len(train_ds) or not len(val_ds):
        print("样本数不足(语料太短或 window 太大), 请调小 --window")
        return 1

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    model = GPT(vocab_size=len(vocab), **MODEL_KWARGS).to(device)
    print(f"模型参数量: {model.num_params() / 1e6:.2f}M")

    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    scheduler = make_scheduler(optimizer, args.epochs * max(len(train_loader), 1), args.warmup_steps)

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, "gpt2_pretrain.pth_sdpa")
    best_val, best_epoch, history = fit(
        model, train_loader, val_loader, optimizer, scheduler, device, args.epochs,
        tag="预训练", patience=args.patience, save_path=save_path,
        ckpt_extra={"vocab": vocab, "model_kwargs": MODEL_KWARGS, "stage": "pretrain",
                    "char_level": CHAR_LEVEL,
                    "lyrics_ratio": args.lyrics_ratio,
                    "lyrics_val_ratio": args.lyrics_val_ratio,
                    "split_seed": args.seed})

    print(f"预训练结束: 最佳验证损失 {best_val:.4f} (Epoch {best_epoch})")
    print(f"权重: {save_path}")

    plot_history(history, os.path.join(IMAGES_DIR, "pretrain_损失曲线_sdpa.png"),
                 best_epoch, title=f"预训练损失曲线（词表 {len(vocab)}）")
    os.makedirs(LOGS_DIR, exist_ok=True)
    with open(os.path.join(LOGS_DIR, "pretrain_history_sdpa.json"), "w", encoding="utf-8") as f:
        json.dump({"train": history["train"], "val": history["val"],
                   "best_epoch": best_epoch, "best_val": best_val,
                   "vocab_size": len(vocab), "args": vars(args)},
                  f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
