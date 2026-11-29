import os
import re
import sys

import jieba
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gpt2 import GPT
from data_process import PAD_TOKEN, UNK_TOKEN

MODEL_PATH = os.path.join(HERE, "model", "gpt2_lyrics.pth")


# 生成时必须禁用: <unk> 一旦被采样出来, 后面会连锁塌成一整片 <unk>
BAN_TOKENS = (UNK_TOKEN,)
REPEAT_WINDOW = 32          # 重复惩罚只看最近多少个 token
MIN_LINE_TOKENS = 2         # 一行至少要这么多个词才允许换行, 否则会出现"你"这种单字行


def load_model(path=MODEL_PATH, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT(vocab_size=len(ckpt["vocab"]), **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["vocab"]


def decode(ids, idx_to_word, pad_id):
    """PAD 在训练时是行结束符, 解码时还原成换行, 让输出一行一句"""
    buf = [("\n" if i == pad_id else idx_to_word.get(i, "")) for i in ids]
    return re.sub(r"\n{2,}", "\n", "".join(buf)).strip()


@torch.no_grad()
def generate(model, vocab, prompt="娘子", max_new=100, temperature=0.8, top_k=20,
             top_p=0.9, repetition_penalty=1.2, greedy=False, device="cpu"):
    """自回归续写: 每步把整段序列喂进去, 只取最后一个位置的 logits

    与原版的区别:
      1. <unk> 的 logit 置 -inf, 永远不会被采到（乱码的最大来源）
      2. repetition_penalty 压制刚出现过的词, 打断"无限复读"
      3. top-k + top-p 双重截断, 温度默认降到 0.8
      4. PAD 解码成换行, 而不是一堆空格
    """
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    idx_to_word = {i: w for i, w in enumerate(vocab)}
    max_len = model.max_len

    unk_id = word_to_idx.get(UNK_TOKEN, 0)
    pad_id = word_to_idx.get(PAD_TOKEN, 0)
    ban_ids = [word_to_idx[t] for t in BAN_TOKENS if t in word_to_idx]

    # 词表外的词退化成 <unk>
    ids = [word_to_idx.get(w, unk_id) for w in jieba.lcut(prompt)]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    new_ids, recent = [], list(ids)
    line_len = 0                                     # 当前行已生成的词数
    for _ in range(max_new):
        logits, _ = model(idx[:, -max_len:])         # 超长时截断, 防位置编码越界
        logits = logits[:, -1, :].clone()            # 只取最后一个位置: (1, vocab)

        for b in ban_ids:                            # ① 屏蔽 <unk>
            logits[:, b] = float("-inf")

        if line_len < MIN_LINE_TOKENS:               # ② 行太短, 禁止换行
            logits[0, pad_id] = float("-inf")

        if repetition_penalty and repetition_penalty > 1.0:      # ③ 重复惩罚
            ctx = torch.tensor(sorted(set(recent[-REPEAT_WINDOW:])), device=device)
            v = logits[0, ctx]
            logits[0, ctx] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)

        if greedy or temperature <= 0:
            next_id = int(logits.argmax(dim=-1))
        else:
            logits = logits / max(temperature, 1e-6)
            if top_k and top_k < logits.size(-1):                # ④ top-k
                threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            if top_p and 0 < top_p < 1.0:                        # ⑤ top-p
                sp, si = torch.sort(probs, descending=True)
                drop = torch.cumsum(sp, dim=-1) > top_p
                drop[..., 1:] = drop[..., :-1].clone()
                drop[..., 0] = False                             # 至少留一个候选
                probs = torch.zeros_like(probs).scatter_(-1, si, sp.masked_fill(drop, 0.0))
            next_id = int(torch.multinomial(probs, 1))

        new_ids.append(next_id)
        recent.append(next_id)
        line_len = 0 if next_id == pad_id else line_len + 1
        idx = torch.cat([idx, torch.tensor([[next_id]], device=device)], dim=1)

    return prompt.rstrip() + "\n" + decode(new_ids, idx_to_word, pad_id)   # ④ prompt 后换行


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = load_model(device=device)
    print(f"词表 {len(vocab)}, 设备 {device}")

    for i, temp in enumerate((0.7, 0.85, 0.85), 1):
        print("=" * 60)
        print(f"【温度 {temp} / top-k 40 / top-p 0.9 / rep 1.15  第 {i} 次】")
        print(generate(model, vocab, "故事的小黄花",
                       max_new=80, temperature=temp, top_k=40, repetition_penalty=1.2,
                       device=device))
