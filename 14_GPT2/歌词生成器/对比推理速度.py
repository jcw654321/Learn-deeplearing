"""KV cache 推理速度对比 —— 完全排除采样、惩罚、n-gram 禁令、解码。

生成循环里只有 model(...) 一次调用, token 用随机数预先写进固定 buffer,
因此测到的就是纯模型前向时间, 不受任何生成策略干扰。

用法:
    python 对比推理速度.py                      # 默认 cuda, 扫 batch 1/8/32/64 + CPU 对照 + 出图
    python 对比推理速度.py --device cpu          # 只测 CPU
    python 对比推理速度.py --max-new 240 --repeat 5
"""

import argparse
import os
import sys
import time

import matplotlib.pyplot as plt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from generate import load_model

IMAGES_DIR = os.path.join(HERE, "images")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120


@torch.no_grad()
def bench(model, device, prompt_len=8, max_new=120, use_cache=False, batch=1, repeat=3):
    """模拟自回归生成的前向部分, 每次调用生成 max_new 个 token 的耗时。

    无 cache: 第 i 步喂 prompt_len + i 个 token, 整段重算
    有 cache: 首步预填充 prompt_len 个, 之后每步只喂 1 个
    """
    vocab_size = model.vocab_size
    seq = prompt_len + max_new
    assert seq <= model.max_len, f"prompt_len + max_new = {seq} 超过 max_len={model.max_len}"

    tokens = torch.randint(1, vocab_size, (batch, seq), device=device)

    def run():
        kv = None
        for i in range(max_new):
            if use_cache:
                if i == 0:
                    _, _, kv = model(tokens[:, :prompt_len], use_cache=True)
                else:
                    _, _, kv = model(tokens[:, prompt_len + i - 1:prompt_len + i],
                                     past_len=prompt_len + i - 1,
                                     past_key_values=kv, use_cache=True)
            else:
                model(tokens[:, :prompt_len + i])

    run()                                   # 预热: 首次前向含显存分配与 kernel 首次编译
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        run()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat


def report(model, device, prompt_len, max_new, repeat, batch, results):
    t_no = bench(model, device, prompt_len, max_new, False, batch, repeat)
    t_kv = bench(model, device, prompt_len, max_new, True, batch, repeat)
    speedup = t_no / max(t_kv, 1e-9)
    print(f"  {device:<4} batch={batch:>3}  无 cache {t_no * 1000:9.1f} ms ({t_no / max_new * 1000:5.2f} ms/步)"
          f" | KV cache {t_kv * 1000:8.1f} ms ({t_kv / max_new * 1000:5.2f} ms/步)"
          f" | 加速 {speedup:5.2f}x")
    results.append(dict(device=device, batch=batch, max_new=max_new,
                        t_no=t_no, t_kv=t_kv, speedup=speedup))
    return speedup


def plot_results(results, save_path):
    """分组柱状图: 每个 batch 两根柱(无 cache / KV cache), 组上方标加速比。"""
    panels = []
    for dev, name in (("cuda", "GPU"), ("cpu", "CPU")):
        data = [r for r in results if r["device"] == dev]
        if data:
            panels.append((data, f"{name}（每步前向耗时, {data[0]['max_new']} 步）"))
    if not panels:
        return None

    fig, axes = plt.subplots(1, len(panels), figsize=(5.9 * len(panels), 4.4))
    if len(panels) == 1:
        axes = [axes]

    for ax, (data, title) in zip(axes, panels):
        xs = list(range(len(data)))
        w = 0.36
        no = [r["t_no"] / r["max_new"] * 1000 for r in data]
        kv = [r["t_kv"] / r["max_new"] * 1000 for r in data]
        ax.bar([x - w / 2 for x in xs], no, w, label="无 cache", color="#C44E52")
        ax.bar([x + w / 2 for x in xs], kv, w, label="KV cache", color="#4C72B0")

        top = max(max(no), max(kv))
        for x, a, b, r in zip(xs, no, kv, data):
            ax.text(x - w / 2, a + top * 0.015, f"{a:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.text(x + w / 2, b + top * 0.015, f"{b:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.text(x, top * 1.16, f"{r['speedup']:.2f}×", ha="center", fontsize=10,
                    color="#2F6B3A", fontweight="bold")

        ax.set_xticks(xs)
        ax.set_xticklabels([f"batch {r['batch']}" for r in data])
        ax.set_ylim(0, top * 1.30)
        ax.set_xlabel("批大小")
        ax.set_ylabel("每步前向耗时 (ms)")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    print(f"\n对比图: {save_path}")
    return save_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--cpu-max-new", type=int, default=40, help="CPU 只跑这么多步, 否则太慢")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    model, vocab = load_model(device=args.device)
    print(f"设备 {args.device}, 词表 {len(vocab)}, 参数 {model.num_params() / 1e6:.2f}M, "
          f"max_len {model.max_len}")
    print(f"配置: prompt_len={args.prompt_len}, max_new={args.max_new}, repeat={args.repeat}")
    print("-" * 100)
    print("① 纯模型前向 (无采样/惩罚)")

    results = []
    batches = (1, 8, 32, 64) if args.device == "cuda" else (1,)
    for b in batches:
        try:
            report(model, args.device, args.prompt_len, args.max_new, args.repeat, b, results)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  {args.device:<4} batch={b:>3}  显存不足, 跳过")

    if args.device == "cuda":
        print("-" * 100)
        print(f"② CPU 对照 (max_new={args.cpu_max_new}, 没有 CUDA kernel launch 开销)")
        print("   batch=64 的无 cache 大约要十几秒, 属正常, 别以为卡死")
        model_cpu, _ = load_model(device="cpu")
        for b in (1, 8, 32, 64):
            report(model_cpu, "cpu", args.prompt_len, args.cpu_max_new, 1, b, results)

    print("=" * 96)
    print(f"{'dev':<6}{'batch':>6}{'steps':>7}{'no-cache':>12}{'kv-cache':>12}{'speedup':>10}")
    print(f"{'':<6}{'':>6}{'':>7}{'ms/step':>12}{'ms/step':>12}{'':>10}")
    for r in results:
        print(f"{r['device']:<6}{r['batch']:>6}{r['max_new']:>7}"
              f"{r['t_no'] / r['max_new'] * 1000:>12.2f}"
              f"{r['t_kv'] / r['max_new'] * 1000:>12.2f}"
              f"{r['speedup']:>9.2f}x")

    plot_results(results, os.path.join(IMAGES_DIR, "推理速度对比.png"))


if __name__ == "__main__":
    main()
