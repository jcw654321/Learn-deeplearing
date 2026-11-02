"""用训练好的 GPT 权重生成文本。

示例：
    python 文本生成.py --prompt "想要和你" --tokens 120
    python 文本生成.py --ckpt model/finetune_code.pt --prompt "def train():" --tokens 100
    python 文本生成.py --prompt "深度学习" --greedy --compare-cache   # 对比 KV Cache 加速
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.generate import generate, generate_text  # noqa: E402
from src.model import GPT  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402
from src.trainer import Paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT 文本生成")
    p.add_argument("--root", default=None)
    p.add_argument("--ckpt", default=None, help="权重路径（默认优先用 finetune_code.pt）")
    p.add_argument("--prompt", default="想要和你", help="提示词")
    p.add_argument("--tokens", type=int, default=120, help="生成 token 数")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--greedy", action="store_true", help="贪心解码（结果确定）")
    p.add_argument("--samples", type=int, default=1, help="生成几条样例")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-cache", action="store_true", help="关闭 KV Cache（每步重算整段）")
    p.add_argument("--compare-cache", action="store_true", help="对比两种解码方式的速度")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def pick_ckpt(paths: Paths, given: str | None) -> Path:
    if given:
        return Path(given)
    for name in ("finetune_lyrics.pt", "finetune_code.pt", "pretrain_v3.pt", "pretrain.pt"):
        if (paths.model / name).exists():
            return paths.model / name
    raise FileNotFoundError(f"{paths.model} 下没有找到任何权重，请先训练")


def main() -> int:
    args = parse_args()
    paths = Paths(args.root).ensure()
    ckpt = pick_ckpt(paths, args.ckpt)
    model, extra = GPT.load(ckpt, map_location=args.device)
    model.eval()
    tokenizer = (CharTokenizer.from_state_dict(extra["tokenizer"]) if extra.get("tokenizer")
                 else CharTokenizer.load(paths.data / "tokenizer.json"))

    print("=" * 70)
    print(f"权重：{ckpt}（{model.cfg.summary()}）")
    print(f"参数量：{model.num_params() / 1e6:.2f}M，词表：{tokenizer.vocab_size}")
    print("=" * 70)

    for i in range(args.samples):
        seed = None if args.seed is None else args.seed + i
        text, stats = generate_text(model, tokenizer, args.prompt, args.tokens,
                                    temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                                    greedy=args.greedy, repetition_penalty=args.repetition_penalty,
                                    seed=seed, use_cache=not args.no_cache)
        print(f"\n【提示词】{args.prompt}")
        print(f"【生成 {i + 1}】{text}")
        print(f"   （{stats['new_tokens']} token，{stats['elapsed_s']:.2f}s，"
              f"{stats['tokens_per_s']:.1f} tok/s，KV Cache {stats['kv_cache_bytes'] / 1024:.1f} KB）")

    if args.compare_cache:
        device = next(model.parameters()).device
        idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
        print("\n" + "-" * 70)
        print("KV Cache 加速对比（贪心解码，结果完全相同）")
        for use_cache in (False, True):
            generate(model, idx, 4, greedy=True, use_cache=use_cache)       # 预热
            out_a, stats = generate(model, idx, args.tokens, greedy=True, use_cache=use_cache)
            tag = "有 KV Cache" if use_cache else "无 KV Cache"
            print(f"  {tag}：{stats['elapsed_s']:.2f}s，{stats['tokens_per_s']:.1f} tok/s")
            if use_cache:
                print(f"  两条路径生成的 token 完全一致：{torch.equal(out_a, out_b)}")
            out_b = out_a
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
