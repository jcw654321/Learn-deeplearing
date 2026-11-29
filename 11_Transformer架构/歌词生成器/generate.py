import os

import jieba
import torch

from data_process import causal_mask
from transformer import make_model


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model", "transformer_lyrics.pth")


def load_model(path=MODEL_PATH, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = make_model(vocab_size=len(ckpt["vocab"]), **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["vocab"]


@torch.no_grad()
def generate(model, vocab, prompt="娘子", max_new=60, temperature=0.9, top_k=20,
             greedy=False, device="cpu"):
    """自回归续写: 编码器只对 prompt 算一次, 之后只在解码器里接新词"""
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    idx_to_word = {i: w for i, w in enumerate(vocab)}
    max_len = model.target_embed[1].max_len          # 位置编码表的长度

    # 1) 编码 prompt（词表外的词退化成空格）
    ids = [word_to_idx.get(w, word_to_idx[" "]) for w in jieba.lcut(prompt)]
    src = torch.tensor([ids], dtype=torch.long, device=device)
    memory = model.encode(src, causal_mask(src.size(1), src.size(1), device))

    # 2) 解码器从 prompt 开始逐词续写
    dec = src
    new_ids = []
    for _ in range(max_new):
        dec_in = dec[:, -max_len:]                   # 超长时截断, 防位置编码越界
        # cross-attention 掩码: query=解码器长度, key=编码器长度
        mem_mask = causal_mask(dec_in.size(1), src.size(1), device)
        out = model.decode(dec_in, memory, mem_mask,
                           causal_mask(dec_in.size(1), dec_in.size(1), device))
        logits = model.generator(out[:, -1, :])      # 只取最后一个位置: (1, vocab)

        if greedy or temperature <= 0:
            next_id = int(logits.argmax(dim=-1))
        else:
            logits = logits / max(temperature, 1e-6)
            if top_k and top_k < logits.size(-1):
                threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            next_id = int(torch.multinomial(torch.softmax(logits, dim=-1), 1))

        new_ids.append(next_id)
        dec = torch.cat([dec, torch.tensor([[next_id]], device=device)], dim=1)

    return prompt + "".join(idx_to_word[i] for i in new_ids)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = load_model(device=device)

    print("=" * 60)
    print("【贪心解码】(最保守, 容易陷入重复)")
    print(generate(model, vocab, "想要有", max_new=40, greedy=True, device=device))

    for i in range(3):
        print("=" * 60)
        print(f"【温度采样 top-k  第 {i + 1} 次】(每次不同)")
        print(generate(model, vocab, "娘子", max_new=60,
                       temperature=0.9, top_k=20, device=device))

    print("=" * 60)
    print("【低温采样】(更贴近原词, 多样性低)")
    print(generate(model, vocab, "一步两步三步四步", max_new=50,
                   temperature=0.6, top_k=10, device=device))
