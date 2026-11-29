import os
import time

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from data_process import LyricsDataset, build_vocab, causal_mask
from transformer import make_model


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")

WINDOW = 64        # 每条样本的序列长度
STRIDE = 32        # 滑窗步长, 越小样本越多
BATCH_SIZE = 64
EPOCHS = 100
LR = 5e-4

# 生成脚本会从 checkpoint 里读这份超参来重建模型, 保证两边完全一致
MODEL_KWARGS = dict(N=2, d_model=256, head=4, d_ff=1024, max_len=512)


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # 数据准备: 词表 -> 滑窗切样本 -> 分批打乱
    unique_words, word_to_idx, word_count, corpus_idx = build_vocab()
    print(f"词表大小: {len(unique_words)},  语料 token 数: {len(corpus_idx)}")

    dataset = LyricsDataset(corpus_idx, WINDOW, STRIDE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    print(f"训练样本数: {len(dataset)},  每轮批数: {len(dataloader)}")

    model = make_model(vocab_size=len(unique_words), **MODEL_KWARGS).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    criterion = nn.CrossEntropyLoss()              # 输出是 logits, 内部自带 log_softmax
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        start, loss_total, step = time.time(), 0.0, 0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            # 编码器和解码器都用因果掩码: 每个位置只能看到自己和之前的词
            mask = causal_mask(x.size(1), x.size(1), device)
            optimizer.zero_grad()
            logits = model(x, x, mask, mask)        # (B, T, vocab)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 梯度裁剪, 防爆炸
            optimizer.step()
            loss_total += loss.item()
            step += 1
        print(f"Epoch {epoch + 1:>3}/{EPOCHS}  Loss {loss_total / step:.4f}  "
              f"用时 {time.time() - start:.1f}s")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, "transformer_lyrics.pth")
    torch.save({"model": model.state_dict(),
                "vocab": unique_words,
                "model_kwargs": MODEL_KWARGS}, save_path)
    print(f"模型已保存: {save_path}")


if __name__ == "__main__":
    train()
