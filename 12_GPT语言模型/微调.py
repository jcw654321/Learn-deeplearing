"""在预训练模型上做下游任务微调，本项目支持两个任务：

    --task lyrics  歌词生成（默认，作业要求里的 poetry generation）
    --task code    Python 代码补全

流程：
    1. 载入预训练权重（默认自动选最新的预训练权重）
    2. 用下游语料继续训练
    3. 对比微调前后在「下游验证集」与「预训练验证集」上的损失
       —— 前者下降说明学到了下游能力，后者变化不大说明没有明显灾难性遗忘
    4. 用同一组提示词生成结果，直观对比微调前后的差异

示例：
    python 微调.py --task lyrics --steps 400 --lr 1e-3
    python 微调.py --task code   --steps 400 --lr 1e-3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import GPTConfig, TrainConfig  # noqa: E402
from src.data import get_batch, read_corpus, split_ids  # noqa: E402
from src.generate import demo_samples  # noqa: E402
from src.model import GPT  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402
from src.trainer import Paths, Trainer  # noqa: E402
from src.utils import save_json, save_text  # noqa: E402

# 两个下游任务的配置：语料文件、提示词、输出名前缀
TASK_CONFIG = {
    "lyrics": {
        "title": "歌词生成",
        "corpus_file": "lyrics.txt",
        "corpus_label": "歌词语料",
        "out_name": "finetune_lyrics",
        "prompts": ["想要", "我们的", "如果有一天", "窗外的", "爱你"],
    },
    "code": {
        "title": "Python 代码补全",
        "corpus_file": "finetune_code.txt",
        "corpus_label": "代码语料",
        "out_name": "finetune_code",
        "prompts": ["import torch\n", "def train():\n", "class RNN(nn.Module):\n",
                    "optimizer = optim.Adam(", "for epoch in range(20):\n"],
    },
}


def pick_ckpt(paths: Paths, given: str | None) -> Path:
    """选基座权重：命令行优先，否则用最新的预训练权重。"""
    if given:
        return Path(given)
    for name in ("pretrain_v3.pt", "pretrain_v2.pt", "pretrain.pt"):
        if (paths.model / name).exists():
            return paths.model / name
    return paths.model / "pretrain.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT 下游微调（歌词生成 / 代码补全）")
    p.add_argument("--task", default="lyrics", choices=sorted(TASK_CONFIG), help="下游任务")
    p.add_argument("--root", default=None)
    p.add_argument("--ckpt", default=None, help="基座权重（默认自动选择最新的预训练权重）")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-3, help="微调学习率（一般比预训练小）")
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--attn", default=None, choices=[None, "naive", "online", "sdpa"], help="覆盖注意力实现")
    p.add_argument("--sample-tokens", type=int, default=80)
    p.add_argument("--out-name", default=None, help="输出名前缀（默认按任务命名）")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def eval_on(model: GPT, ids: list[int], block_size: int, batch: int = 8, iters: int = 20,
            device="cpu", seed: int = 0) -> float:
    """在任意一段 token 序列上估计平均交叉熵损失。"""
    model.eval()
    data = torch.tensor(ids, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, block_size, batch, device, gen)
        _, loss = model(x, y)
        losses.append(loss.item())
    return sum(losses) / len(losses)


def main() -> int:
    args = parse_args()
    paths = Paths(args.root).ensure()
    task = TASK_CONFIG[args.task]
    out_name = args.out_name or task["out_name"]
    ckpt_path = pick_ckpt(paths, args.ckpt)
    if not ckpt_path.exists():
        print(f"找不到预训练权重 {ckpt_path}，请先运行：python 预训练.py")
        return 1

    # ---------------------------------------------------------------- 载入
    model, extra = GPT.load(ckpt_path)
    cfg: GPTConfig = model.cfg
    if args.attn:
        cfg = cfg.with_overrides(attn_impl=args.attn)
        model = GPT(cfg)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"])
    tokenizer = (CharTokenizer.from_state_dict(extra["tokenizer"]) if extra.get("tokenizer")
                 else CharTokenizer.load(paths.data / "tokenizer.json"))
    print(f"[载入] {ckpt_path.name}：{cfg.summary()}")
    print(f"       预训练最佳验证损失 {extra.get('best_val_loss', float('nan')):.4f}（step {extra.get('step')}）")

    # ---------------------------------------------------------------- 数据
    corpus_path = paths.data / task["corpus_file"]
    if not corpus_path.exists():
        print(f"找不到 {corpus_path}，请先运行：python 数据准备.py")
        return 1
    task_text = read_corpus([corpus_path])
    pretrain_text = read_corpus([paths.data / "pretrain.txt"])
    task_ids = tokenizer.encode(task_text)
    pre_ids = tokenizer.encode(pretrain_text)
    task_train, task_val = split_ids(task_ids, args.val_ratio)
    _, pre_val = split_ids(pre_ids, args.val_ratio)
    print(f"[数据] {task['corpus_label']} {len(task_ids):,} token"
          f"（训练 {len(task_train):,} / 验证 {len(task_val):,}）；"
          f"预训练验证集 {len(pre_val):,} token（用于观察遗忘）")

    # ---------------------------------------------------- 微调前的基线 + 样例
    device = "cuda" if torch.cuda.is_available() and args.device == "auto" else (
        args.device if args.device != "auto" else "cpu")
    model = model.to(device)
    before = {
        "task_val": eval_on(model, task_val, cfg.block_size, device=device),
        "pretrain_val": eval_on(model, pre_val, cfg.block_size, device=device),
    }
    before_text = demo_samples(model, tokenizer, task["prompts"], max_new_tokens=args.sample_tokens,
                               samples_per_prompt=1, temperature=0.7, top_k=40, seed=7)
    print(f"[微调前] {task['corpus_label']}验证损失 {before['task_val']:.4f}"
          f" | 预训练验证损失 {before['pretrain_val']:.4f}")

    # ---------------------------------------------------------------- 微调
    tcfg = TrainConfig(out_name=out_name, lr=args.lr, min_lr=args.min_lr, warmup_iters=args.warmup,
                       max_iters=args.steps, batch_size=args.batch, eval_interval=args.eval_interval,
                       seed=args.seed, device=args.device, num_threads=args.threads)
    trainer = Trainer(model, tcfg, task_train, task_val, paths=paths, tokenizer=tokenizer, tag="微调")
    history = trainer.train()

    # ------------------------------------------------------------ 微调后评估
    after = {
        "task_val": eval_on(model, task_val, cfg.block_size, device=device),
        "pretrain_val": eval_on(model, pre_val, cfg.block_size, device=device),
    }
    after_text = demo_samples(model.to("cpu"), tokenizer, task["prompts"], max_new_tokens=args.sample_tokens,
                              samples_per_prompt=1, temperature=0.7, top_k=40, seed=7)

    # ---------------------------------------------------------------- 产出
    plot_path = trainer.plot(f"{task['title']}微调损失曲线（{args.steps} 步）")
    report = [
        f"微调任务：{task['title']}（语料 = {task['corpus_label']} {len(task_ids):,} token）",
        f"基座：{ckpt_path.name}（{cfg.summary()}）",
        f"学习率 {args.lr}，{args.steps} 步，batch {args.batch}",
        "=" * 70,
        f"{task['corpus_label']}验证损失：{before['task_val']:.4f} → {after['task_val']:.4f}"
        f"（下降 {before['task_val'] - after['task_val']:.4f}）",
        f"预训练验证损失：{before['pretrain_val']:.4f} → {after['pretrain_val']:.4f}"
        f"（变化 {after['pretrain_val'] - before['pretrain_val']:+.4f}）",
        "=" * 70,
        "\n>>> 微调前：\n" + before_text,
        "\n>>> 微调后：\n" + after_text,
    ]
    save_text("\n".join(report), paths.logs / f"{out_name}_对比报告.txt")
    save_json({
        "before": before, "after": after,
        "history": {"train": history.train, "val": history.val, "best_val": history.best_val},
        "finetune_config": tcfg.to_dict(),
    }, paths.logs / f"{out_name}_history.json")

    print("\n".join(report))
    print(f"\n损失曲线：{plot_path}")
    print(f"权重文件：{paths.model / (out_name + '.pt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
