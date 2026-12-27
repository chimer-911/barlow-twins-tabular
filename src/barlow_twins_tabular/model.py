"""Residual MLP encoder, Barlow Twins pretraining loop, and frozen linear-probe evaluator."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from barlow_twins_tabular.augment import TabularAugmenter
from barlow_twins_tabular.loss import BarlowTwinsLoss, effective_rank


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class BarlowTwinsModel(nn.Module):
    """Tabular encoder + projector trained with Barlow Twins redundancy-reduction loss."""

    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 64,
        proj_dim: int = 128,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[_ResBlock(embed_dim) for _ in range(num_blocks)])
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim, bias=False),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return backbone representation `h` (used for downstream tasks / linear probing)."""
        return self.blocks(self.input_proj(x))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z1 = self.projector(self.encode(x1))
        z2 = self.projector(self.encode(x2))
        return z1, z2


def train_barlow_twins(
    x_unlabeled: torch.Tensor,
    embed_dim: int = 64,
    proj_dim: int = 128,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 3e-3,
    lambd: float = 5e-3,
    corruption_rate: float = 0.20,
    jitter_std: float = 0.08,
    seed: int = 42,
) -> tuple[BarlowTwinsModel, dict[str, Any]]:
    """Pretrain BarlowTwinsModel strictly without labels."""
    torch.manual_seed(seed)
    device = x_unlabeled.device
    model = BarlowTwinsModel(in_dim=x_unlabeled.shape[1], embed_dim=embed_dim, proj_dim=proj_dim).to(device)
    criterion = BarlowTwinsLoss(lambd=lambd)
    augmenter = TabularAugmenter(corruption_rate=corruption_rate, jitter_std=jitter_std)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n = x_unlabeled.shape[0]
    t0 = time.perf_counter()
    init_loss, final_loss = 0.0, 0.0
    final_inv, final_red = 0.0, 0.0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        ep_losses = []
        ep_inv = []
        ep_red = []
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 4:
                continue
            xb = x_unlabeled[idx]
            v1, v2 = augmenter(xb)
            opt.zero_grad()
            z1, z2 = model(v1, v2)
            out = criterion(z1, z2)
            out["loss"].backward()
            opt.step()
            ep_losses.append(float(out["loss"].item()))
            ep_inv.append(float(out["invariance_loss"].item()))
            ep_red.append(float(out["redundancy_loss"].item()))
        sched.step()
        mean_l = sum(ep_losses) / max(len(ep_losses), 1)
        if ep == 1:
            init_loss = mean_l
        final_loss = mean_l
        final_inv = sum(ep_inv) / max(len(ep_inv), 1)
        final_red = sum(ep_red) / max(len(ep_red), 1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    model.eval()
    with torch.no_grad():
        emb = model.encode(x_unlabeled)
        eff_rank = effective_rank(emb)

    stats = {
        "device": str(device),
        "epochs": epochs,
        "train_time_ms": train_ms,
        "initial_loss": round(init_loss, 4),
        "final_loss": round(final_loss, 4),
        "loss_reduction_pct": round((1.0 - final_loss / max(init_loss, 1e-6)) * 100.0, 2),
        "final_invariance_loss": round(final_inv, 4),
        "final_redundancy_loss": round(final_red, 4),
        "embedding_dim": embed_dim,
        "embedding_effective_rank": round(eff_rank, 2),
    }
    return model, stats


def evaluate_linear_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    steps: int = 250,
    lr: float = 0.05,
    seed: int = 42,
) -> float:
    """Train a simple L2-regularized linear classifier on frozen features and return test accuracy."""
    torch.manual_seed(seed)
    probe = nn.Linear(x_train.shape[1], num_classes).to(x_train.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(probe(x_train), y_train)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (probe(x_test).argmax(dim=-1) == y_test).float().mean().item()
    return round(float(acc), 4)
