"""核心实现的单元自检（不需要训练好的权重，几十秒内跑完）。

覆盖：
    1. 分词器编解码往返
    2. 模型前向形状 / 参数量统计
    3. 损失计算与反向传播
    4. 因果性：未来 token 不影响过去位置的输出
    5. KV Cache 增量解码与整段前向的一致性
    6. 四种注意力实现的数值一致性（对拍）
    7. 采样策略（贪心 / Top-k / Top-p）的行为
    8. 小样本过拟合：验证训练循环真的能让损失下降
    9. （可选 --gpt2）完整 GPT-2 (124M) 结构的参数量核对

运行：python tests/自检测试.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attention import KVCache, attention_flops, kv_cache_bytes  # noqa: E402
from src.benchmark import check_causal_property, check_equivalence, check_loop_equivalence  # noqa: E402
from src.config import GPTConfig, TrainConfig  # noqa: E402
from src.data import get_batch  # noqa: E402
from src.generate import generate, sample_next_token, top_k_filter, top_p_filter  # noqa: E402
from src.model import GPT, LayerNorm  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402
from src.trainer import Paths, Trainer  # noqa: E402
from src.utils import set_seed  # noqa: E402

PASS, FAIL = "✅ 通过", "❌ 失败"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"{PASS if ok else FAIL}  {name}  {detail}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpt2", action="store_true", help="额外核对完整 GPT-2 (124M) 结构参数量")
    parser.add_argument("--workdir", default=None, help="临时输出目录（默认用系统临时目录）")
    args = parser.parse_args()

    set_seed(0)
    print("=" * 78)
    print("GPT 从零实现 —— 核心自检")
    print("=" * 78)

    # ---------------------------------------------------------------- 1. 分词器
    text = "深度学习,让机器学会表示。abc123"
    tok = CharTokenizer.train(text)
    ids = tok.encode(text)
    check("1. 分词器：编解码往返一致", tok.decode(ids) == text,
          f"词表 {tok.vocab_size}，长度 {len(ids)}")
    check("1. 分词器：未登录字符映射到 <unk>", tok.encode("★") == [tok.stoi[CharTokenizer.UNK]])

    # ------------------------------------------------------------ 2. 模型前向
    cfg = GPTConfig.tiny().with_overrides(vocab_size=64, attn_impl="sdpa")
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(x, x)
    check("2. 前向形状正确", logits.shape == (3, 16, cfg.vocab_size) and loss is not None,
          f"logits{tuple(logits.shape)} loss={loss.item():.4f}")
    check("2. 参数量统计 > 0", model.num_params() > 0, f"{model.num_params() / 1e6:.2f}M")
    check("2. 权重共享生效", model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr())
    ln = LayerNorm(8)
    y = ln(torch.randn(4, 8) * 10)
    check("2. 手写 LayerNorm 输出均值≈0、方差≈1",
          abs(y.mean().item()) < 1e-5 and abs(y.var(unbiased=False).item() - 1) < 1e-3)

    # ------------------------------------------------------- 3. 反向传播
    model.zero_grad(set_to_none=True)
    _, loss = model(x, x)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    nonzero = sum(1 for g in grads if g.abs().sum().item() > 0)
    check("3. 反向传播产生梯度", len(grads) > 0 and nonzero == len(grads),
          f"{nonzero}/{len(grads)} 个参数张量有非零梯度")

    # ------------------------------------------------------------ 4. 因果性
    model.eval()
    with torch.no_grad():
        a = torch.randint(0, cfg.vocab_size, (2, 20))
        b = a.clone()
        b[:, 12:] = torch.randint(0, cfg.vocab_size, b[:, 12:].shape)
        la, _ = model(a)
        lb, _ = model(b)
        diff = (la[:, :12] - lb[:, :12]).abs().max().item()
    check("4. 因果性：改动未来 token 不影响过去输出", diff < 1e-6, f"最大差异 {diff:.2e}")
    check("4. 因果性：注意力层面同样成立", check_causal_property() < 1e-6,
          f"{check_causal_property():.2e}")

    # -------------------------------------------------------- 5. KV Cache
    with torch.no_grad():
        seq = torch.randint(0, cfg.vocab_size, (1, 24))
        full,_ = model(seq)
        cache = KVCache(model.n_layer, 1, cfg.n_kv, cfg.head_dim, seq.device)
        pre, _ = model(seq[:, :10], cache=cache)
        inc, _ = model(seq[:, 10:], cache=cache)
        cached = torch.cat([pre, inc], dim=1)
        err = (full - cached).abs().max().item()
    check("5. KV Cache 增量解码与整段前向一致", err < 1e-4, f"最大差异 {err:.2e}")
    check("5. 缓存长度记录正确", cache.length == 24, f"length={cache.length}")

    # ------------------------------------------------- 6. 注意力实现对拍
    eq = check_equivalence(T=64)
    check("6. 在线 softmax ≈ 朴素实现", eq["online_softmax_vs_naive"] < 1e-5,
          f"{eq['online_softmax_vs_naive']:.2e}")
    check("6. SDPA ≈ 朴素实现", eq["sdpa_vs_naive"] < 1e-5, f"{eq['sdpa_vs_naive']:.2e}")
    loop_err = check_loop_equivalence()
    check("6. 逐元素循环版 ≈ 批量实现", loop_err < 1e-5, f"{loop_err:.2e}")

    # ------------------------------------------------------------ 7. 采样
    logits = torch.tensor([[[0.0, 5.0, 1.0, 2.0, 3.0]]])
    greedy = sample_next_token(logits[0], greedy=True).item()
    check("7. 贪心采样取最大 logit", greedy == 1, f"取到 id={greedy}")
    k_filtered = top_k_filter(logits[0].clone(), 2)
    check("7. Top-k 只保留 k 个候选", torch.isfinite(k_filtered).sum().item() == 2)
    # logits=[10,0,0,0,-10]：第一个 token 概率已超 0.99，p=0.5 时只应保留 1 个候选
    p_filtered = top_p_filter(torch.tensor([[10.0, 0.0, 0.0, 0.0, -10.0]]), 0.5)
    check("7. Top-p 累计概率到阈值即截断", torch.isfinite(p_filtered).sum().item() == 1)
    small = GPT(GPTConfig.tiny().with_overrides(vocab_size=32, dropout=0.0))
    out, stats = generate(small, torch.tensor([[1, 2, 3]]), 5, greedy=True)
    check("7. 生成函数返回正确的长度", out.shape == (1, 8), f"stats={stats['new_tokens']} 新 token")

    # ------------------------------------------------- 8. 小样本过拟合
    corpus = "深度学习模型通过反向传播不断调整参数从而让损失下降。" * 8
    tok2 = CharTokenizer.train(corpus)
    data = torch.tensor(tok2.encode(corpus), dtype=torch.long)
    over_cfg = GPTConfig.tiny().with_overrides(vocab_size=tok2.vocab_size, block_size=32, dropout=0.0)
    over_model = GPT(over_cfg)
    tcfg = TrainConfig(out_name="_selftest_overfit", lr=5e-3, min_lr=5e-3, warmup_iters=5,
                       max_iters=60, batch_size=8, eval_interval=30, eval_iters=3, log_interval=30,
                       seed=1)
    paths = Paths(args.workdir) if args.workdir else Paths(Path(__import__("tempfile").gettempdir()) / "gpt_selftest")
    trainer = Trainer(over_model, tcfg, data[: len(data) // 2].tolist(), data[len(data) // 2:].tolist(),
                      paths=paths, tokenizer=tok2, tag="自检-过拟合")
    history = trainer.train()
    first = min(l for _, l in history.train[:2])
    last = history.val[-1][1]
    check("8. 训练循环能让损失下降", last < first, f"{first:.3f} → {last:.3f}")

    # ------------------------------------------------- 9. GPT-2 结构（可选）
    if args.gpt2:
        gpt2_cfg = GPTConfig.gpt2_124m()
        gpt2 = GPT(gpt2_cfg)
        n = gpt2.num_params()
        # GPT-2 论文：117M 非嵌入参数 / 124M 总参数；weight tying 会省掉一份词表
        check("9. 完整 GPT-2 结构参数量约 124M", 100e6 < n < 130e6, f"{n / 1e6:.1f}M 参数")
        del gpt2

    # ------------------------------------------------------------ 理论值核对
    flops = attention_flops(batch=1, n_head=8, seq_len=128, head_dim=32)
    cache_b = kv_cache_bytes(1, 6, 8, 32, 128)
    print(f"\n参考：T=128、8 头、head_dim=32 时注意力前向 ≈ {flops / 1e6:.1f} MFLOPs；"
          f"KV Cache ≈ {cache_b / 1024:.1f} KB")

    n_fail = sum(1 for _, ok, _ in results if not ok)
    print("=" * 78)
    print(f"共 {len(results)} 项检查，失败 {n_fail} 项")
    print("=" * 78)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
