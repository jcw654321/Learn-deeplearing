import os
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gpt2 import GPT
from data_process import PAD_TOKEN, UNK_TOKEN, set_char_level, tokenize

MODEL_PATH = os.path.join(HERE, "model", "gpt2_lyrics.pth")


# 生成时必须禁用: <unk> 一旦被采样出来, 后面会连锁塌成一整片 <unk>
BAN_TOKENS = (UNK_TOKEN,)
REPEAT_WINDOW = 32          # 重复惩罚只看最近多少个 token
# 下面三个是"字符级"的口径, 词级时把 MIN 改回 2、MAX 设成 10**9 即可
MIN_LINE_TOKENS = 5         # 一行至少 5 个字才允许换行 —— 否则出现"爱着""牛肉"这种 2 字行
MAX_LINE_TOKENS = 13        # 超过 13 个字强制换行 —— 否则出现 16 字的长句
NO_REPEAT_NGRAM = 4         # 禁止 4-gram 重演。字符级必须按 n-gram 去重:
                            #   按单字惩罚 → "我/的/不"被压制 → 逼出"牛肉""圈了"
                            #   完全不惩罚   → "我不想太多"整段复读
                            # 4 是折中: 3 会误伤"我不想"这种正常搭配, 5 拦不住 5 字复读


def _banned_by_ngram(ids, n):
    """返回会让最近 (n-1) 个 token 构成重复 n-gram 的候选 token 集合。"""
    if n <= 1 or len(ids) < n:
        return set()
    prefix = tuple(ids[-(n - 1):])
    banned = set()
    for i in range(len(ids) - n + 1):
        if tuple(ids[i:i + n - 1]) == prefix:
            banned.add(ids[i + n - 1])
    return banned


def load_model(path=MODEL_PATH, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    set_char_level(ckpt.get("char_level", False))          # ★ 切分方式跟着 ckpt 走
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
             top_p=0.95, repetition_penalty=1.1, greedy=False, device="cpu",
             use_cache=False):
    """自回归续写: 每步把整段序列喂进去, 只取最后一个位置的 logits

    与原版的区别:
      1. <unk> 的 logit 置 -inf, 永远不会被采到（乱码的最大来源）
      2. repetition_penalty 压制刚出现过的词, 打断"无限复读"
      3. top-k + top-p 双重截断, 温度默认降到 0.8
      4. PAD 解码成换行, 而不是一堆空格
      5. use_cache=True 时只在首步预填充整段, 之后每步只喂最后 1 个 token,
         K/V 从缓存续用, 计算量从 O(T^2) 降到 O(T)
    """
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    idx_to_word = {i: w for i, w in enumerate(vocab)}
    max_len = model.max_len

    unk_id = word_to_idx.get(UNK_TOKEN, 0)
    pad_id = word_to_idx.get(PAD_TOKEN, 0)
    ban_ids = [word_to_idx[t] for t in BAN_TOKENS if t in word_to_idx]

    # 训练时每行末尾都有 PAD；保留提示词的行边界并将最后一行也标记为结束。
    ids = []
    for line in prompt.splitlines():
        if line.strip():
            ids.extend(word_to_idx.get(w, unk_id) for w in tokenize(line))
            ids.append(pad_id)
    if not ids:
        ids = [pad_id]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    new_ids, recent = [], list(ids)
    line_len = 0                                     # 当前行已生成的词数
    kv = None                                        # 每层缓存的 (k, v), 只有 use_cache 时才用
    for _ in range(max_new):
        if use_cache:
            # 首步喂整段 prompt 做预填充; 之后每步只喂最后 1 个 token, 位置接着 past_len 走
            past_len = idx.size(1) - 1 if kv is not None else 0
            if past_len + 1 > max_len:               # 位置编码到头, 提前收工
                break
            step = idx[:, -1:] if kv is not None else idx
            logits, _, kv = model(step, past_len=past_len, past_key_values=kv, use_cache=True)
        else:
            logits, _ = model(idx[:, -max_len:])     # 超长时截断, 防位置编码越界
        logits = logits[:, -1, :].clone()            # 只取最后一个位置: (1, vocab)

        for b in ban_ids:                            # ① 屏蔽 <unk>
            logits[:, b] = float("-inf")

        for b in _banned_by_ngram(recent, NO_REPEAT_NGRAM):   # ② 禁止 n-gram 重演
            logits[0, b] = float("-inf")

        if line_len < MIN_LINE_TOKENS:               # ③ 行太短, 禁止换行
            logits[0, pad_id] = float("-inf")

        if repetition_penalty and repetition_penalty > 1.0:      # ④ 轻量重复惩罚
            ctx = torch.tensor(sorted(set(recent[-REPEAT_WINDOW:])), device=device)
            v = logits[0, ctx]
            logits[0, ctx] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)

        if line_len >= MAX_LINE_TOKENS:              # ⑤ 行太长, 强制换行
            next_id = pad_id
        else:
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


def _bench(fn, device, repeat=3):
    """计时: 先跑一次预热, 再取 repeat 次平均。CUDA 必须 synchronize, 否则测到的是排队时间。"""
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat


def compare_speed(model, vocab, prompt, device, max_new=120):
    """先验证 cache 与全量前向等价, 再比速度 —— 顺序不能反, 否则快了但错了也看不出来。"""
    kw = dict(prompt=prompt, max_new=max_new, device=device)
    a = generate(model, vocab, greedy=True, use_cache=False, **kw)
    b = generate(model, vocab, greedy=True, use_cache=True, **kw)
    print(f"一致性与否: {'✓ 逐 token 完全相同' if a == b else '✗ 不一致, cache 实现有问题'}")

    # 计时用采样模式(更接近实际用法); max_new 已在 kw 里, 这里不能重复给
    sample = dict(temperature=0.95, top_k=40, repetition_penalty=1.05)
    t_no = _bench(lambda: generate(model, vocab, use_cache=False, **sample, **kw), device)
    t_kv = _bench(lambda: generate(model, vocab, use_cache=True, **sample, **kw), device)
    print(f"无 cache : {t_no * 1000:8.1f} ms")
    print(f"KV cache : {t_kv * 1000:8.1f} ms    加速 {t_no / max(t_kv, 1e-9):.2f}x")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = load_model(device=device)
    print(f"词表 {len(vocab)}, 设备 {device}, 参数量 {model.num_params() / 1e6:.2f}M")

    prompt = "你问我爱你有多深"
    print("=" * 60)
    compare_speed(model, vocab, prompt, device, max_new=120)

    print("=" * 60)
    for i, temp in enumerate((0.9, 0.95, 1), 1):
        print(f"【温度 {temp} / top-k 40 / top-p 0.9 / rep 1.05  第 {i} 次】")
        print(generate(model, vocab, prompt, max_new=120, temperature=temp, top_k=40,
                       repetition_penalty=1.05, device=device, use_cache=True))
