import os
import sys
import time

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data_process import LYRICS_PATH, TextDataset, build_vocab, encode_corpus
from gpt2 import GPT

MODEL_DIR = os.path.join(HERE, "model")

WINDOW = 64          # 每条样本的序列长度
STRIDE = 32          # 滑窗步长, 越小样本越多
BATCH_SIZE = 64
EPOCHS = 100
LR = 5e-4
WEIGHT_DECAY = 0.1   # 只作用于 Linear/Embedding 权重
GRAD_CLIP = 1.0
VAL_RATIO = 0.05     # 按语料顺序切出末尾 5% 做验证集

# 生成脚本会从 checkpoint 里读这份超参来重建模型, 保证两边完全一致
MODEL_KWARGS = dict(N=4, d_model=256, head=4, d_ff=1024, max_len=256, dropout=0.1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total += loss.item()
        n += 1
    return total / max(n, 1)


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # 数据准备: 词表 -> 滑窗切样本 -> 分批打乱
    unique_words, word_to_idx = build_vocab()
    corpus_idx = encode_corpus(LYRICS_PATH, word_to_idx)
    print(f"词表大小: {len(unique_words)},  语料 token 数: {len(corpus_idx)}")

    # 按语料位置切分, 避免滑窗重叠导致的验证集泄漏
    split = int(len(corpus_idx) * (1 - VAL_RATIO))
    train_ds = TextDataset(corpus_idx[:split], WINDOW, STRIDE)
    val_ds = TextDataset(corpus_idx[split:], WINDOW, STRIDE)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    print(f"训练样本数: {len(train_ds)},  验证样本数: {len(val_ds)},  "
          f"每轮批数: {len(train_loader)}")

    # 模型: GPT 内部已经包含 词嵌入 + 位置编码 + N 层 Block + LayerNorm + 输出层
    model = GPT(vocab_size=len(unique_words), **MODEL_KWARGS).to(device)
    print(f"模型参数量: {model.num_params() / 1e6:.2f}M")

    # AdamW + 分组权重衰减: 只有维度 >= 2 的权重做衰减, LayerNorm/bias 不衰减
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=LR)

    best_val = float("inf")
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, "gpt2_lyrics.pth")

    for epoch in range(EPOCHS):
        model.train()
        start, loss_total, step = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)                       # GPT.forward 内部已算交叉熵
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            loss_total += loss.item()
            step += 1

        val_loss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch + 1:>3}/{EPOCHS}  Loss {loss_total / step:.4f}  "
              f"Val {val_loss:.4f}  用时 {time.time() - start:.1f}s")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(),
                        "vocab": unique_words,
                        "model_kwargs": MODEL_KWARGS,
                        "epoch": epoch + 1,
                        "val_loss": val_loss}, save_path)
            print(f"  已保存最佳模型: {save_path}")

    print(f"训练结束, 最佳验证损失 {best_val:.4f}")
    print(f"模型已保存: {save_path}")


if __name__ == "__main__":
    train()
