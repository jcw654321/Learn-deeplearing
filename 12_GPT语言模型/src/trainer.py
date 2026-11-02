"""预训练 / 微调共用的训练循环。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .config import GPTConfig, TrainConfig
from .data import get_batch
from .model import GPT
from .utils import (CSVLogger, cosine_lr, format_duration, peak_rss_mb, plot_loss_curves,
                    resolve_device, set_seed)


class Paths:
    """项目内各类文件的默认位置（可用命令行参数覆盖）。"""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
        self.data = self.root / "data"
        self.model = self.root / "model"
        self.logs = self.root / "logs"
        self.images = self.root / "images"
        self.docs = self.root / "docs"

    def ensure(self) -> "Paths":
        for p in (self.data, self.model, self.logs, self.images, self.docs):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class TrainHistory:
    """训练过程记录，便于画曲线和写报告。"""

    train: list = field(default_factory=list)
    val: list = field(default_factory=list)
    best_val: float = float("inf")
    best_step: int = 0
    total_elapsed: float = 0.0
    total_tokens: int = 0

    @property
    def tokens_per_sec(self) -> float:
        return self.total_tokens / self.total_elapsed if self.total_elapsed > 0 else float("nan")


class Trainer:
    """把模型、数据、优化器、日志与评估打包在一起的训练器。

    预训练与微调只是数据不同、初始权重不同（微调从预训练权重续训），
    训练循环本身完全复用这里的实现。
    """

    def __init__(self, model: GPT, tcfg: TrainConfig, train_ids: list[int], val_ids: list[int],
                 paths: Paths | None = None, tokenizer=None, tag: str = "train") -> None:
        self.paths = (paths or Paths()).ensure()
        self.tcfg = tcfg
        self.tag = tag
        self.tokenizer = tokenizer
        self.device = resolve_device(tcfg.device)
        if tcfg.num_threads and self.device.type == "cpu":
            torch.set_num_threads(tcfg.num_threads)
        set_seed(tcfg.seed)

        self.model = model.to(self.device)
        self.model_cfg: GPTConfig = model.cfg
        self.train_ids = train_ids
        self.val_ids = val_ids
        self.train_data = torch.tensor(train_ids, dtype=torch.long)
        self.val_data = torch.tensor(val_ids, dtype=torch.long)

        self.optimizer = model.configure_optimizers(
            weight_decay=tcfg.weight_decay, lr=tcfg.lr,
            betas=(tcfg.beta1, tcfg.beta2), device_type=self.device.type)
        self.gen = torch.Generator().manual_seed(tcfg.seed)
        self.history = TrainHistory()
        self.logger = CSVLogger(self.paths.logs / f"{tcfg.out_name}_log.csv",
                                ("step", "lr", "train_loss", "val_loss", "elapsed_s", "tokens_per_sec"))

    # ------------------------------------------------------------------ 数据
    def _batch(self, split: str):
        data = self.train_data if split == "train" else self.val_data
        return get_batch(data, self.model_cfg.block_size, self.tcfg.batch_size, self.device, self.gen)

    @torch.no_grad()
    def estimate_loss(self, iters: int | None = None) -> dict:
        """在训练/验证集上各采样若干批，取平均损失。"""
        self.model.eval()
        iters = iters or self.tcfg.eval_iters
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(iters)
            for i in range(iters):
                x, y = self._batch(split)
                _, loss = self.model(x, y)
                losses[i] = loss.item()
            out[split] = losses.mean().item()
        self.model.train()
        return out

    # ------------------------------------------------------------------ 训练
    def train(self, *, sample_callback=None, start_step: int = 0) -> TrainHistory:
        """训练循环：前向 → 损失 → 反向 → 梯度裁剪 → 参数更新。"""
        tcfg = self.tcfg
        self.model.train()
        start_time = time.perf_counter()
        running_loss, running_count = 0.0, 0

        # 训练开始前先评估一次，作为“起点”（微调时可对比微调前的水平）
        initial = self.estimate_loss(min(tcfg.eval_iters, 10))
        print(f"[{self.tag}] 初始：train_loss={initial['train']:.4f}  val_loss={initial['val']:.4f}")
        self.history.train.append((start_step, initial["train"]))
        self.history.val.append((start_step, initial["val"]))
        self.logger.write(step=start_step, lr=tcfg.lr, train_loss=f"{initial['train']:.4f}",
                          val_loss=f"{initial['val']:.4f}", elapsed_s=0.0, tokens_per_sec=0.0)

        for step in range(start_step, tcfg.max_iters):
            lr = cosine_lr(step, lr=tcfg.lr, min_lr=tcfg.min_lr, warmup=tcfg.warmup_iters,
                           max_iters=tcfg.max_iters)
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(tcfg.grad_accum):
                x, y = self._batch("train")
                _, loss = self.model(x, y)
                (loss / tcfg.grad_accum).backward()
                step_loss += loss.item() / tcfg.grad_accum
            if tcfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), tcfg.grad_clip)
            self.optimizer.step()

            running_loss += step_loss
            running_count += 1
            self.history.total_tokens += tcfg.batch_size * self.model_cfg.block_size * tcfg.grad_accum

            if (step + 1) % tcfg.log_interval == 0 or step == start_step:
                elapsed = time.perf_counter() - start_time
                tps = self.history.total_tokens / max(elapsed, 1e-9)
                print(f"[{self.tag}] step {step + 1:>5}/{tcfg.max_iters} | loss {running_loss / running_count:.4f}"
                      f" | lr {lr:.2e} | {tps:,.0f} tok/s | {format_duration(elapsed)} | 内存 {peak_rss_mb():.0f}MB")
                running_loss, running_count = 0.0, 0

            if (step + 1) % tcfg.eval_interval == 0 or step + 1 == tcfg.max_iters:
                metrics = self.estimate_loss()
                self.history.train.append((step + 1, metrics["train"]))
                self.history.val.append((step + 1, metrics["val"]))
                elapsed = time.perf_counter() - start_time
                self.logger.write(step=step + 1, lr=f"{lr:.6f}", train_loss=f"{metrics['train']:.4f}",
                                  val_loss=f"{metrics['val']:.4f}", elapsed_s=f"{elapsed:.1f}",
                                  tokens_per_sec=f"{self.history.total_tokens / max(elapsed, 1e-9):.0f}")
                if metrics["val"] < self.history.best_val:
                    self.history.best_val = metrics["val"]
                    self.history.best_step = step + 1
                    self.save_checkpoint(f"{tcfg.out_name}_best.pt", step=step + 1)
                print(f"[{self.tag}] >> 评估 @ {step + 1}: train {metrics['train']:.4f} | val {metrics['val']:.4f}"
                      f" | 最佳 val {self.history.best_val:.4f} @ step {self.history.best_step}")
                if sample_callback is not None:
                    sample_callback(self, step + 1)

        self.history.total_elapsed = time.perf_counter() - start_time
        self.save_checkpoint(f"{tcfg.out_name}.pt", step=tcfg.max_iters)
        return self.history

    # ------------------------------------------------------------------ 保存
    def save_checkpoint(self, filename: str, step: int | None = None) -> Path:
        """保存权重：模型结构 + 权重 + 训练配置 + 分词器（方便单文件复现）。"""
        path = self.paths.model / filename
        extra = {
            "step": step,
            "best_val_loss": self.history.best_val,
            "model_config": self.model_cfg.to_dict(),
            "train_config": self.tcfg.to_dict(),
            "tokenizer": self.tokenizer.state_dict() if self.tokenizer is not None else None,
        }
        payload = {
            "format": "gpt-from-scratch-v1",
            "model_config": self.model_cfg.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "extra": extra,
        }
        torch.save(payload, path)
        return path

    # ------------------------------------------------------------------ 收尾
    def plot(self, title: str, path: str | Path | None = None) -> Path:
        path = Path(path) if path is not None else self.paths.images / f"{self.tcfg.out_name}_损失曲线.png"
        plot_loss_curves({"训练集损失": self.history.train, "验证集损失": self.history.val}, path, title)
        return path

    def summary_line(self) -> str:
        h = self.history
        return (f"共 {self.tcfg.max_iters} 步，耗时 {format_duration(h.total_elapsed)}，"
                f"吞吐 {h.tokens_per_sec:,.0f} tok/s，最佳验证损失 {h.best_val:.4f} (step {h.best_step})")
