"""在小型中文文本语料上从头预训练 GPT。

完整走一遍：前向传播 → 计算交叉熵损失 → 反向传播 → 参数更新 → 记录损失曲线。

示例：
    python 预训练.py                                  # 默认 small 配置，1500 步
    python 预训练.py --steps 3000 --attn sdpa
    python 预训练.py --size tiny --steps 50 --root %TEMP%\\gpt_smoke   # 冒烟测试
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import GPTConfig, TrainConfig  # noqa: E402
from src.data import read_corpus, split_ids  # noqa: E402
from src.generate import demo_samples  # noqa: E402
from src.model import GPT  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402
from src.trainer import Paths, Trainer  # noqa: E402
from src.utils import format_duration, human_int, save_json, save_text  # noqa: E402

PROMPTS = ["想要", "我们的", "如果能", "深度学习", "\n"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT 预训练")
    p.add_argument("--root", default=None, help="项目根目录（默认本章目录）")
    p.add_argument("--size", default="small", choices=["tiny", "small", "medium"], help="模型规模预设")
    p.add_argument("--steps", type=int, default=1500, help="训练步数")
    p.add_argument("--batch", type=int, default=32, help="批大小")
    p.add_argument("--block", type=int, default=128, help="上下文长度")
    p.add_argument("--n-layer", type=int, default=None, help="覆盖层数")
    p.add_argument("--n-embd", type=int, default=None, help="覆盖隐藏维度")
    p.add_argument("--n-head", type=int, default=None, help="覆盖注意力头数")
    p.add_argument("--dropout", type=float, default=None, help="覆盖 dropout")
    p.add_argument("--lr", type=float, default=3e-3, help="最大学习率")
    p.add_argument("--min-lr", type=float, default=3e-4, help="最小学习率")
    p.add_argument("--warmup", type=int, default=100, help="学习率预热步数")
    p.add_argument("--weight-decay", type=float, default=0.1, help="权重衰减（只作用于权重矩阵）")
    p.add_argument("--attn", default="sdpa", choices=["naive", "online", "sdpa"], help="注意力实现")
    p.add_argument("--pos-emb", default="learned", choices=["learned", "sinusoidal"], help="位置编码方式")
    p.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例")
    p.add_argument("--eval-interval", type=int, default=50, help="评估间隔")
    p.add_argument("--eval-iters", type=int, default=20, help="每次评估采样多少批")
    p.add_argument("--log-interval", type=int, default=10, help="每多少步打印一次日志")
    p.add_argument("--sample-interval", type=int, default=0, help="训练中打印样例的间隔（0=只在结束时）")
    p.add_argument("--sample-tokens", type=int, default=60, help="样例生成长度")
    p.add_argument("--out-name", default="pretrain", help="权重/日志文件名前缀")
    p.add_argument("--resume", default=None,
                   help="从已有权重继续训练（断点续训/继续预训练），如 --resume model/pretrain_v2.pt")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0, help="限制 PyTorch 线程数（0=自动）")
    return p.parse_args()


def build_config(args: argparse.Namespace, vocab_size: int) -> GPTConfig:
    presets = {"tiny": GPTConfig.tiny(), "small": GPTConfig.small(),
               "medium": GPTConfig(n_layer=8, n_head=8, n_embd=384, block_size=192, dropout=0.1)}
    cfg = presets[args.size]
    return cfg.with_overrides(
        vocab_size=vocab_size, block_size=args.block, attn_impl=args.attn, pos_emb=args.pos_emb,
        n_layer=args.n_layer, n_embd=args.n_embd, n_head=args.n_head, dropout=args.dropout,
    )


def main() -> int:
    args = parse_args()
    paths = Paths(args.root).ensure()

    # ---------------------------------------------------------------- 数据
    corpus_path = paths.data / "pretrain.txt"
    if not corpus_path.exists():
        print(f"找不到 {corpus_path}，请先运行：python 数据准备.py")
        return 1
    text = read_corpus([corpus_path])
    tokenizer = CharTokenizer.load(paths.data / "tokenizer.json")
    ids = tokenizer.encode(text)
    train_ids, val_ids = split_ids(ids, args.val_ratio)
    print(f"[数据] 语料 {len(text):,} 字符 → {len(ids):,} token；"
          f"训练 {len(train_ids):,} / 验证 {len(val_ids):,}；词表 {tokenizer.vocab_size}")

    # ---------------------------------------------------------------- 模型
    start_step = 0
    if args.resume:
        model, extra = GPT.load(args.resume)
        cfg = model.cfg
        start_step = int(extra.get("step") or 0)
        print(f"[续训] 载入 {args.resume}（已训练 {start_step} 步，"
              f"历史最佳验证损失 {extra.get('best_val_loss', float('nan')):.4f}）")
    else:
        cfg = build_config(args, tokenizer.vocab_size)
        model = GPT(cfg)
    print(model.summary())

    tcfg = TrainConfig(
        out_name=args.out_name, lr=args.lr, min_lr=args.min_lr, warmup_iters=args.warmup,
        max_iters=start_step + args.steps, batch_size=args.batch, eval_interval=args.eval_interval,
        eval_iters=args.eval_iters, log_interval=args.log_interval, weight_decay=args.weight_decay,
        seed=args.seed, device=args.device, num_threads=args.threads,
    )

    # 训练中（可选）和训练后各生成一批样例，直观观察从“乱码”到“像歌词/像讲义”
    sample_path = paths.logs / f"{args.out_name}_生成样例.txt"

    def on_eval(trainer: Trainer, step: int) -> None:
        if not args.sample_interval or step % args.sample_interval:
            return
        text_out = demo_samples(trainer.model, tokenizer, PROMPTS[:2], max_new_tokens=args.sample_tokens,
                                samples_per_prompt=1, temperature=0.8, top_k=40)
        print(f"--- step {step} 生成样例 ---\n{text_out}")

    trainer = Trainer(model, tcfg, train_ids, val_ids, paths=paths, tokenizer=tokenizer, tag="预训练")
    history = trainer.train(sample_callback=on_eval, start_step=start_step)

    # ---------------------------------------------------------------- 收尾
    plot_path = trainer.plot(f"预训练损失曲线（{args.size}，{args.steps} 步）")
    samples = demo_samples(model.to("cpu"), tokenizer, PROMPTS, max_new_tokens=args.sample_tokens,
                           samples_per_prompt=2, temperature=0.8, top_k=40, top_p=0.95)
    header = (f"模型：{cfg.summary()}\n参数量：{model.num_params() / 1e6:.2f}M\n"
              f"训练：{args.steps} 步 / batch {args.batch} / block {args.block} / 最大学习率 {args.lr}\n"
              f"结果：{trainer.summary_line()}\n" + "-" * 70 + "\n")
    save_text(header + samples, sample_path)
    save_json({
        "model_config": cfg.to_dict(),
        "train_config": tcfg.to_dict(),
        "history": {"train": history.train, "val": history.val,
                    "best_val": history.best_val, "best_step": history.best_step,
                    "elapsed_s": history.total_elapsed, "tokens_per_sec": history.tokens_per_sec},
        "params": model.num_params(),
        "tokens_seen": history.total_tokens,
    }, paths.logs / f"{args.out_name}_history.json")

    print("\n" + "=" * 70)
    print(trainer.summary_line())
    print(f"损失曲线：{plot_path}")
    print(f"生成样例：{sample_path}")
    print(f"权重文件：{paths.model / (args.out_name + '.pt')}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
