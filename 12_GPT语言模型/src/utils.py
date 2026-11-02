"""通用工具：随机种子、设备选择、日志、计时、内存统计与绘图。"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面后端，避免弹窗
import matplotlib.pyplot as plt  # noqa: E402

import torch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号
plt.rcParams["figure.dpi"] = 120


# ---------------------------------------------------------------------- 基础工具
def set_seed(seed: int) -> None:
    """固定所有随机源，保证实验可复现。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str = "auto") -> torch.device:
    """根据配置选择运行设备。"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def human_int(n: float) -> str:
    """把大数字格式化为 1.23M / 456K 这样便于阅读的形式。"""
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f}{unit}"
    return f"{n:.0f}"


def format_duration(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{int(m)}分{s:.0f}秒"
    h, m = divmod(m, 60)
    return f"{int(h)}小时{int(m)}分"


def count_params(model: torch.nn.Module, non_embedding: bool = False) -> int:
    """统计参数量；non_embedding=True 时排除位置编码（GPT-2 论文的习惯）。"""
    n = sum(p.numel() for p in model.parameters())
    if non_embedding and hasattr(model, "pos_emb") and isinstance(model.pos_emb, torch.nn.Embedding):
        n -= model.pos_emb.weight.numel()
    return n


# 内存统计：Windows 上用 GetProcessMemoryInfo 读取进程工作集。
# 注意两个坑：
#   1. ctypes 默认把返回值当 32 位整数，而 GetCurrentProcess 返回 64 位伪句柄 -1，
#      必须显式声明 restype，否则会得到 ERROR_INVALID_HANDLE；
#   2. 结构体类型只能定义一次（放在模块层），否则每次调用重新定义会导致
#      argtypes 类型不匹配（ctypes ArgumentError）。
try:
    import ctypes
    import ctypes.wintypes as _wt

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", _wt.DWORD),
            ("PageFaultCount", _wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                                            ctypes.c_uint32]
    _psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    _MEM_AVAILABLE = True
except Exception:  # 非 Windows 或缺少 psapi
    _MEM_AVAILABLE = False


def _read_memory_counters():
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    handle = _kernel32.GetCurrentProcess()
    if not _psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return None
    return counters


def rss_mb() -> float:
    """当前进程的工作集（MB），Windows 之外返回 nan。"""
    if not _MEM_AVAILABLE:
        return float("nan")
    counters = _read_memory_counters()
    return float("nan") if counters is None else counters.WorkingSetSize / 1024 ** 2


def peak_rss_mb() -> float:
    """当前进程的**峰值**工作集（MB）。

    峰值只能单调上升，因此“操作后的峰值 - 操作前的峰值”可以反映该操作的
    额外内存需求（矩阵乘法中间结果、注意力矩阵等）。
    """
    if not _MEM_AVAILABLE:
        return float("nan")
    counters = _read_memory_counters()
    return float("nan") if counters is None else counters.PeakWorkingSetSize / 1024 ** 2


class Timer:
    """上下文管理器：with Timer() as t: ... 之后 t.elapsed 即为秒数。"""

    def __enter__(self):
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        return False


@dataclass
class CSVLogger:
    """把训练指标逐行写入 csv，便于画曲线和写入报告。"""

    path: str | Path
    fieldnames: tuple[str, ...]

    def write(self, **row) -> None:
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.fieldnames))
            if new_file:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in self.fieldnames})


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_text(text: str, path: str | Path) -> None:
    Path(path).write_text(text, encoding="utf-8")


# -------------------------------------------------------------------------- 绘图
def plot_loss_curves(series: dict[str, list[tuple[int, float]]], path: str | Path, title: str,
                     xlabel: str = "训练步数", ylabel: str = "交叉熵损失") -> None:
    """画多条损失曲线：series = {曲线名: [(step, loss), ...]}。"""
    plt.figure(figsize=(7.2, 4.2))
    for name, points in series.items():
        if not points:
            continue
        xs, ys = zip(*points)
        plt.plot(xs, ys, label=name, linewidth=1.8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def plot_lines(xs, series: dict[str, list[float]], path: str | Path, title: str,
               xlabel: str = "序列长度 T", ylabel: str = "耗时 (ms)", logx: bool = True,
               logy: bool = True) -> None:
    plt.figure(figsize=(7.2, 4.2))
    for name, ys in series.items():
        plt.plot(xs, ys, marker="o", label=name, linewidth=1.8)
    if logx:
        plt.xscale("log", base=2)
    if logy:
        plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3, which="both")
    plt.legend()
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def plot_bars(labels: list[str], values: list[float], path: str | Path, title: str,
              ylabel: str, text_fmt: str = "{:.2f}") -> None:
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    plt.figure(figsize=(7.2, 4.2))
    bars = plt.bar(labels, values, color=colors[: len(labels)])
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), text_fmt.format(v),
                 ha="center", va="bottom", fontsize=9)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def cosine_lr(step: int, *, lr: float, min_lr: float, warmup: int, max_iters: int) -> float:
    """余弦退火 + 线性预热（GPT-2 / nanoGPT 常用策略）。"""
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= max_iters:
        return min_lr
    ratio = (step - warmup) / max(1, max_iters - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))  # 1 → 0
    return min_lr + coeff * (lr - min_lr)
