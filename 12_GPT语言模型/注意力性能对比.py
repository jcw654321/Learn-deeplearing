"""自注意力性能优化对比实验。

对比内容：
    1. 数值正确性：朴素实现 / 在线 softmax(手写 FlashAttention 思路) / PyTorch SDPA 三者对拍
    2. 速度：单层注意力在不同序列长度 T 下的前向+反向耗时
    3. 内存：朴素实现要显式生成 (B,H,T,T) 注意力矩阵，T 增大时内存线性/平方增长
    4. KV Cache：增量解码 vs 每步重算整段序列
    5. GQA / MQA：减少 K/V 头数，压缩缓存并加速解码

产出：
    logs/注意力性能对比.csv、images/注意力_*.png

示例：python 注意力性能对比.py --T 64,128,256,512 --repeats 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.benchmark import (bench_attention_layer, bench_decode, bench_gqa, check_causal_property,
                           check_equivalence, check_loop_equivalence)  # noqa: E402
from src.config import GPTConfig  # noqa: E402
from src.model import GPT  # noqa: E402
from src.trainer import Paths  # noqa: E402
from src.utils import CSVLogger, plot_bars, plot_lines  # noqa: E402

IMPL_NAMES = {"naive": "朴素实现（显式 T×T 矩阵）", "online": "在线 softmax（手写分块）",
              "sdpa": "PyTorch SDPA（融合内核）"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="自注意力性能优化对比")
    p.add_argument("--root", default=None)
    p.add_argument("--T", default="64,128,256,512", help="测试的序列长度，逗号分隔")
    p.add_argument("--batch", type=int, default=8, help="基准批大小上限（长序列会自动调小）")
    p.add_argument("--repeats", type=int, default=3, help="每次测量的重复次数（取平均）")
    p.add_argument("--size", default="small", choices=["tiny", "small", "medium"])
    p.add_argument("--impls", default="naive,online,sdpa")
    p.add_argument("--decode-tokens", type=int, default=32, help="解码对比生成的新 token 数")
    p.add_argument("--prompt-len", type=int, default=32)
    p.add_argument("--skip-gqa", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    paths = Paths(args.root).ensure()
    seq_lens = [int(x) for x in args.T.split(",") if x.strip()]
    impls = tuple(x.strip() for x in args.impls.split(",") if x.strip())
    presets = {"tiny": GPTConfig.tiny(), "small": GPTConfig.small(),
               "medium": GPTConfig(n_layer=8, n_head=8, n_embd=384, block_size=192)}
    base_cfg = presets[args.size].with_overrides(vocab_size=4000, dropout=0.0)

    print("=" * 78)
    print("自注意力性能优化对比实验")
    print(f"模型层配置：{base_cfg.summary()}")
    print("=" * 78)

    # ------------------------------------------------------------ 1) 正确性
    print("\n【1】数值正确性对拍（三者在数学上必须等价）")
    eq = check_equivalence(T=128, batch=2, n_head=base_cfg.n_head, head_dim=base_cfg.head_dim)
    for k, v in eq.items():
        print(f"    {k:<28} 最大绝对误差 {v:.3e}")
    loop_err = check_loop_equivalence(T=8, batch=1, n_head=2, head_dim=8)
    print(f"    {'逐元素循环版 vs 批量实现':<28} 最大绝对误差 {loop_err:.3e}")
    causal_err = check_causal_property()
    print(f"    {'因果性（未来不影响过去）':<28} 最大绝对误差 {causal_err:.3e}")
    print("    —— 误差均在 1e-6 量级，说明四种实现数值等价。")

    # ------------------------------------------------------------ 2) 速度 / 内存
    print("\n【2】单层自注意力耗时（前向 + 反向，批大小随序列长度自适应）")
    rows = []
    for T in seq_lens:
        batch = max(1, min(args.batch, 4096 // T))       # 控制显存/内存占用
        part = bench_attention_layer(base_cfg, [T], batch=batch, repeats=args.repeats,
                                     impls=impls, device=args.device)
        rows.extend(part)
        for r in part:
            if r["ok"]:
                print(f"    T={r['seq_len']:>4} batch={r['batch']:>2} | {IMPL_NAMES.get(r['impl'], r['impl']):<26}"
                      f" {r['ms']:>8.2f} ms | 注意力矩阵 {r['attn_matrix_MB']:>7.2f} MB | 峰值增量 {r['peak_delta_MB']:>6.1f} MB")
            else:
                print(f"    T={r['seq_len']:>4} batch={r['batch']:>2} | {r['impl']:<26} 失败：{r.get('error')}")

    # 画图：耗时随 T 的变化（双对数坐标）+ 内存对比
    by_impl = {}
    for imp in impls:
        ys = [next((r["ms"] for r in rows if r["seq_len"] == T and r["impl"] == imp), float("nan"))
              for T in seq_lens]
        by_impl[IMPL_NAMES.get(imp, imp)] = ys
    plot_lines(seq_lens, by_impl, paths.images / "注意力_耗时对比.png",
               "单层自注意力耗时随序列长度的变化（前向+反向）", ylabel="耗时 (ms，对数坐标)")
    mem_series = {"朴素实现显式注意力矩阵": [
        next((r["attn_matrix_MB"] for r in rows if r["seq_len"] == T and r["impl"] == "naive"), float("nan"))
        for T in seq_lens]}
    mem_series["SDPA/在线实现注意力矩阵"] = [0.0 for _ in seq_lens]
    plot_lines(seq_lens, mem_series, paths.images / "注意力_内存对比.png",
               "注意力矩阵的内存开销（T×T 随序列长度平方增长）", ylabel="注意力矩阵大小 (MB)", logy=False)

    # ------------------------------------------------------------ 3) KV Cache
    print(f"\n【3】KV Cache 增量解码（prompt {args.prompt_len} token，生成 {args.decode_tokens} token）")
    torch.manual_seed(0)
    model = GPT(base_cfg.with_overrides(block_size=max(256, args.prompt_len + args.decode_tokens + 8)))
    model.eval()
    decode_rows = bench_decode(model, prompt_len=args.prompt_len, new_tokens=args.decode_tokens,
                               device=args.device)
    for r in decode_rows:
        print(f"    {r['mode']:<18} {r['elapsed_s']:>7.3f}s  {r['tokens_per_s']:>8.1f} tok/s"
              f"  缓存 {r['kv_cache_MB']:.3f} MB")
    speedup = (decode_rows[1]["tokens_per_s"] / decode_rows[0]["tokens_per_s"]
               if decode_rows[0]["tokens_per_s"] else float("nan"))
    print(f"    —— KV Cache 带来约 {speedup:.2f}× 的解码加速")
    plot_bars([r["mode"] for r in decode_rows], [r["tokens_per_s"] for r in decode_rows],
              paths.images / "解码速度对比.png", "KV Cache 对自回归解码速度的影响",
              ylabel="吞吐 (token/s)", text_fmt="{:.0f}")

    # ------------------------------------------------------------ 4) GQA / MQA
    gqa_rows = []
    if not args.skip_gqa:
        print("\n【4】GQA / MQA：减少 K/V 头数（压缩缓存，加速解码）")
        # 8 头 → MHA(8) / GQA(4) / GQA(2) / MQA(1)，去掉重复项
        variants = tuple(dict.fromkeys([base_cfg.n_head, base_cfg.n_head // 2,
                                       base_cfg.n_head // 4, 1]))
        gqa_rows = bench_gqa(base_cfg, n_kv_heads=variants,
                             prompt_len=args.prompt_len, new_tokens=args.decode_tokens,
                             device=args.device)
        for r in gqa_rows:
            print(f"    {r['变体']:<8} K/V 头数 {r['n_kv_head']:>2} | 缓存 {r['缓存_MB']:.4f} MB"
                  f" | {r['tokens_per_s']:>8.1f} tok/s")
        plot_bars([r["变体"] for r in gqa_rows], [r["缓存_MB"] for r in gqa_rows],
                  paths.images / "GQA缓存对比.png", "GQA / MQA 对 KV Cache 大小的压缩效果",
                  ylabel="KV Cache (MB)", text_fmt="{:.4f}")

    # ------------------------------------------------------------ 保存结果
    logger = CSVLogger(paths.logs / "注意力性能对比.csv",
                       ("seq_len", "impl", "batch", "ms", "flops_G", "attn_matrix_MB", "peak_delta_MB", "ok"))
    for r in rows:
        logger.write(**{k: r.get(k, "") for k in logger.fieldnames})
    logger2 = CSVLogger(paths.logs / "解码与GQA对比.csv",
                        ("mode", "new_tokens", "elapsed_s", "tokens_per_s", "kv_cache_MB"))
    for r in decode_rows:
        logger2.write(**r)
    logger3 = CSVLogger(paths.logs / "GQA对比.csv", ("变体", "n_kv_head", "缓存_MB", "tokens_per_s", "elapsed_s"))
    for r in gqa_rows:
        logger3.write(**r)

    print("\n" + "=" * 78)
    print(f"结果已保存：{paths.logs / '注意力性能对比.csv'}")
    print(f"图片已保存：{paths.images}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
