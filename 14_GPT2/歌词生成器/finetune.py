"""阶段二: 用预训练权重在歌词集上继续训练, 产出 model/gpt2_lyrics.pth

用法:
    python finetune.py                       # 默认读 data/lyrics 下所有 txt
    python finetune.py --corpus data/lyrics  # 显式指定目录
    python finetune.py --corpus data/lyrics/林俊杰.txt data/lyrics/陈奕迅.txt
    python finetune.py --lr 5e-5 --epochs 10
    python finetune.py --freeze-layers 2     # 只训后两层, 数据极少时用

要点: 微调学习率要比预训练小一个量级, 否则会冲掉预训练学到的语言先验。
"""

import argparse
import glob
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data_process import (DATA_DIR, LYRICS_PATH, UNK_TOKEN, TextDataset,
                          encode_corpus, encode_lines, set_char_level, split_blocks)
from gpt2 import GPT
from pretrain import IMAGES_DIR, LOGS_DIR, plot_history
from trainer import build_optimizer, evaluate, fit, make_scheduler

MODEL_DIR = os.path.join(HERE, "model")
PRETRAIN_CKPT = os.path.join(MODEL_DIR, "gpt2_pretrain.pth")
LYRICS_CKPT = os.path.join(MODEL_DIR, "gpt2_lyrics.pth")
PRETRAIN_DIR = os.path.join(DATA_DIR, "pretrain")
LYRICS_DIR = os.path.join(DATA_DIR, "lyrics")        # 多歌手歌词目录
TEXT_SUFFIXES = (".txt", ".md")


def collect_lyric_files(paths):
    """--corpus 展开成实际文件列表: 目录 -> 下面所有 txt, 文件 -> 原样保留。"""
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.txt"))))
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"  [跳过] 路径不存在: {p}")
    return list(dict.fromkeys(os.path.abspath(f) for f in files))


def oov_report(files, word_to_idx):
    """打印每个歌词文件里 <unk> 的占比。

    词表是预训练阶段建的, 新爬的歌手歌词里常有不认识的词;
    占比超过 5% 说明该重跑 pretrain.py 重建词表(并把歌词目录加进 protect)。
    """
    unk_id = word_to_idx[UNK_TOKEN]
    total = unk = 0
    for f in files:
        ids = [i for line in encode_lines(f, word_to_idx) for i in line]
        k = sum(1 for i in ids if i == unk_id)
        total += len(ids)
        unk += k
        print(f"  {os.path.basename(f):<20} {len(ids):>8,} token   <unk> {k / max(len(ids), 1):6.2%}")
    rate = unk / max(total, 1)
    print(f"  {'合计':<18} {total:>8,} token   <unk> {rate:6.2%}"
          + ("   ⚠ 偏高, 建议重跑 pretrain.py 重建词表" if rate > 0.05 else ""))
    return rate


def load_pretrained(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    vocab = ckpt["vocab"]
    model_kwargs = ckpt["model_kwargs"]
    model = GPT(vocab_size=len(vocab), **model_kwargs)
    model.load_state_dict(ckpt["model"])
    return model.to(device), vocab, model_kwargs, ckpt


def make_forget_loader(word_to_idx, window, batch):
    """从预训练语料抽一段做验证集, 用来观察灾难性遗忘"""
    files = sorted(glob.glob(os.path.join(PRETRAIN_DIR, "*.txt")))
    if not files:
        return None
    ids = []
    for f in files:
        ids.extend(encode_corpus(f, word_to_idx))
    ds = TextDataset(ids, window, window)
    if not len(ds):
        return None
    return DataLoader(ds, batch_size=batch, shuffle=False)


def main():
    parser = argparse.ArgumentParser(description="GPT2 歌词生成器 - 阶段二: 微调")
    parser.add_argument("--corpus", nargs="+",
                        default=[LYRICS_DIR] if os.path.isdir(LYRICS_DIR) else [LYRICS_PATH],
                        help="歌词语料: 目录或文件, 可给多个 (默认 data/lyrics 下所有 txt)")
    parser.add_argument("--ckpt", default=PRETRAIN_CKPT)
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-3,
                        help="验证损失要改善这么多才算有效轮次, 防止追噪声")
    parser.add_argument("--label-smoothing", type=float, default=0.05,
                        help="训练用标签平滑, 0 关闭")
    parser.add_argument("--freeze-layers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if not os.path.isfile(args.ckpt):
        print(f"找不到预训练权重 {args.ckpt}, 请先运行: python pretrain.py")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    print("device:", device)

    model, vocab, model_kwargs, pre_ckpt = load_pretrained(args.ckpt, device)
    set_char_level(pre_ckpt.get("char_level", False))       # ★ 必须紧跟 load_pretrained
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    print(f"载入 {os.path.basename(args.ckpt)}: 词表 {len(vocab)}, "
          f"{'字符级' if pre_ckpt.get('char_level') else '词级'}, "
          f"预训练最佳验证损失 {pre_ckpt.get('val_loss', float('nan')):.4f}")

    if args.window > model_kwargs["max_len"]:
        print(f"window({args.window}) 超过 max_len({model_kwargs['max_len']})")
        return 1

    files = collect_lyric_files(args.corpus)
    if not files and os.path.isfile(LYRICS_PATH):
        print(f"提示: {args.corpus} 下没找到歌词, 回退到 {LYRICS_PATH}")
        files = [LYRICS_PATH]
    if not files:
        print("没有找到任何歌词文件, 请检查 --corpus")
        return 1

    print(f"歌词语料 {len(files)} 个文件:")
    oov_report(files, word_to_idx)

    # 每个文件单独切验证集: 直接整段拼接再切, 会把某个歌手整首歌切进验证集
    train_lines, val_lines = [], []
    for f in files:
        tr, va = split_blocks(encode_lines(f, word_to_idx), args.val_ratio, seed=args.seed)
        train_lines.extend(tr)
        val_lines.extend(va)

    train_ds = TextDataset(train_lines, args.window, args.stride)
    val_ds = TextDataset(val_lines, args.window, args.stride)
    print(f"训练样本 {len(train_ds)},  验证样本 {len(val_ds)}")
    if not len(train_ds) or not len(val_ds):
        print("样本数不足, 请调小 --window")
        return 1

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    if args.freeze_layers > 0:
        for layer in list(model.decoder.layers)[:args.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
        # 注意不要冻结 model.embed: 它和 generator.linear 共享权重, 冻了输出层也训不动
        print(f"冻结前 {args.freeze_layers} 层")

    forget_loader = make_forget_loader(word_to_idx, args.window, args.batch)
    before_lyrics = evaluate(model, val_loader, device)
    before_forget = evaluate(model, forget_loader, device) if forget_loader else None
    print(f"[微调前] 歌词验证损失 {before_lyrics:.4f}"
          + (f" | 预训练验证损失 {before_forget:.4f}" if before_forget else ""))

    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    scheduler = make_scheduler(optimizer, args.epochs * max(len(train_loader), 1), args.warmup_steps)

    best_val, best_epoch, history = fit(
        model, train_loader, val_loader, optimizer, scheduler, device, args.epochs,
        tag="微调", patience=args.patience, save_path=LYRICS_CKPT,
        min_delta=args.min_delta, label_smoothing=args.label_smoothing,
        ckpt_extra={"vocab": vocab, "model_kwargs": model_kwargs,
                    "stage": "finetune", "pretrain_ckpt": os.path.basename(args.ckpt),
                    "char_level": pre_ckpt.get("char_level", False)})

    # 用最佳权重做最终汇报(此时内存里的模型是最后一轮)
    model.load_state_dict(torch.load(LYRICS_CKPT, map_location=device, weights_only=False)["model"])
    after_lyrics = evaluate(model, val_loader, device)
    after_forget = evaluate(model, forget_loader, device) if forget_loader else None

    print("=" * 60)
    print(f"歌词验证损失 : {before_lyrics:.4f} -> {after_lyrics:.4f}"
          f"  (Epoch {best_epoch}, 变化 {after_lyrics - before_lyrics:+.4f})")
    if after_forget is not None:
        print(f"预训练验证损失: {before_forget:.4f} -> {after_forget:.4f}"
              f"  (变化 {after_forget - before_forget:+.4f}, 正得越多说明遗忘越重)")
    print(f"权重: {LYRICS_CKPT}   (generate.py 直接可用)")

    curve_path = os.path.join(IMAGES_DIR, "finetune_损失曲线.png")
    plot_history(history, curve_path, best_epoch,
                 title=f"微调损失曲线（词表 {len(vocab)}, 标签平滑 {args.label_smoothing:g}）")
    os.makedirs(LOGS_DIR, exist_ok=True)
    with open(os.path.join(LOGS_DIR, "finetune_history.json"), "w", encoding="utf-8") as f:
        json.dump({"train": history["train"], "val": history["val"],
                   "best_epoch": best_epoch, "best_val": best_val,
                   "before_lyrics": before_lyrics, "after_lyrics": after_lyrics,
                   "before_forget": before_forget, "after_forget": after_forget,
                   "vocab_size": len(vocab), "args": vars(args)},
                  f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
