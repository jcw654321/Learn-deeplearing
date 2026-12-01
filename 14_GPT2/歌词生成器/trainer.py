import math
import time

import torch
from torch import nn, optim
from torch.nn import functional as F


@torch.no_grad()
def evaluate(model, loader, device):
    """按 token 加权平均, 最后一个不满的 batch 不会被过度加权"""
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total += loss.item() * y.numel()
        n += y.numel()
    return total / max(n, 1)


def build_optimizer(model, lr, weight_decay):
    """AdamW + 分组权重衰减: 只衰减 dim>=2 的权重, LayerNorm/bias 不衰减"""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                        {"params": no_decay, "weight_decay": 0.0}],
                       lr=lr, betas=(0.9, 0.95))


def make_scheduler(optimizer, total_steps, warmup_steps, min_lr_ratio=0.1):
    """线性 warmup + cosine 衰减(按 step)"""
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def fit(model, train_loader, val_loader, optimizer, scheduler, device, epochs, tag="训练",
        grad_clip=1.0, patience=None, save_path=None, ckpt_extra=None,
        min_delta=0.0, label_smoothing=0.0):
    """通用训练循环: 每轮评估 + 保存最佳 + 早停。返回 (best_val, best_epoch, history)

    min_delta: 要改善这么多才算"最佳轮次", 防止 0.0001 的验证波动重置早停计数器。
    label_smoothing: >0 时训练用标签平滑(评估仍是纯 CE), 小数据微调最便宜的正则;
                     开了之后 Train 会虚高, 不要和 Val 直接比大小。
    """
    best_val, best_epoch, bad = float("inf"), 0, 0
    history = {"train": [], "val": []}

    for epoch in range(1, epochs + 1):
        model.train()
        start, loss_sum, step = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if label_smoothing > 0:
                logits, _ = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                       label_smoothing=label_smoothing)
            else:
                _, loss = model(x, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
            step += 1

        train_loss = loss_sum / max(step, 1)
        val_loss = evaluate(model, val_loader, device)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"[{tag}] Epoch {epoch:>3}/{epochs}  Train {train_loss:.4f}  Val {val_loss:.4f}  "
              f"lr {optimizer.param_groups[0]['lr']:.2e}  用时 {time.time() - start:.1f}s")

        if val_loss < best_val - min_delta:
            best_val, best_epoch, bad = val_loss, epoch, 0
            if save_path:
                payload = {"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss}
                payload.update(ckpt_extra or {})
                torch.save(payload, save_path)
                print(f"  已保存最佳模型: {save_path}")
        else:
            bad += 1
            if patience and bad >= patience:
                print(f"  验证损失连续 {bad} 轮未改善, 早停 (最佳 Epoch {best_epoch})")
                break

    return best_val, best_epoch, history
