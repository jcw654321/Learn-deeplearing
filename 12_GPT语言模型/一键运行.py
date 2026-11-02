"""一键复现整个项目：数据准备 → 预训练 → 微调 → 注意力性能对比。

用法：
    python 一键运行.py                       # 完整跑一遍（CPU 上约 20~30 分钟）
    python 一键运行.py --stages data,pretrain
    python 一键运行.py --pretrain-steps 300  # 快速跑一个短版本

每一步都是独立子进程，因此可以随时中断、单独重跑某个脚本。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPT 小语言模型 —— 一键复现")
    p.add_argument("--stages", default="data,pretrain,finetune,bench",
                   help="要执行的阶段，逗号分隔：data,pretrain,finetune,bench")
    p.add_argument("--pretrain-steps", type=int, default=1000)
    p.add_argument("--finetune-steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--finetune-batch", type=int, default=24)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--size", default="small", choices=["tiny", "small", "medium"])
    p.add_argument("--attn", default="sdpa", choices=["naive", "online", "sdpa"])
    p.add_argument("--bench-T", default="64,128,256,512")
    p.add_argument("--bench-repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    commands = {
        "data": [sys.executable, "数据准备.py"],
        "pretrain": [sys.executable, "预训练.py", "--size", args.size, "--attn", args.attn,
                     "--steps", str(args.pretrain_steps), "--batch", str(args.batch),
                     "--block", str(args.block), "--seed", str(args.seed),
                     "--sample-interval", str(max(200, args.pretrain_steps // 4))],
        "finetune": [sys.executable, "微调.py", "--steps", str(args.finetune_steps),
                     "--batch", str(args.finetune_batch)],
        "bench": [sys.executable, "注意力性能对比.py", "--size", args.size,
                  "--T", args.bench_T, "--repeats", str(args.bench_repeats)],
    }
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               MPLCONFIGDIR=str(Path(tempfile.gettempdir()) / "gpt_mplconfig"))

    started = time.time()
    for name in stages:
        if name not in commands:
            print(f"跳过未知阶段：{name}")
            continue
        print("\n" + "#" * 78)
        print(f"# 阶段：{name}")
        print("#" * 78, flush=True)
        t0 = time.time()
        result = subprocess.run(commands[name], cwd=HERE, env=env)
        print(f"\n# 阶段 {name} 结束，返回码 {result.returncode}，用时 {time.time() - t0:.1f}s", flush=True)
        if result.returncode != 0:
            print("× 该阶段失败，已停止后续阶段。")
            return result.returncode
    print("\n" + "=" * 78)
    print(f"全部阶段完成，总用时 {(time.time() - started) / 60:.1f} 分钟")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
