"""Barlow Twins cross-correlation loss (Zbontar et al., ICML 2021) and collapse diagnostics."""

from __future__ import annotations

import torch
import torch.nn as nn


class BarlowTwinsLoss(nn.Module):
    """Redundancy-reduction self-supervised objective pushing cross-correlation C -> I.

        L_BT = sum_i (1 - C_ii)^2 + lambd * sum_{i != j} C_ij^2

    where C = (Z1_norm^T Z2_norm) / N is the empirical cross-correlation matrix across a batch
    of N normalized projected embeddings.
    """

    def __init__(self, lambd: float = 5e-3, eps: float = 1e-6) -> None:
        super().__init__()
        self.lambd = lambd
        self.eps = eps

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> dict[str, torch.Tensor]:
        if z1.shape != z2.shape or z1.ndim != 2:
            raise ValueError(f"Expected matching 2D tensors (N, D), got {z1.shape} and {z2.shape}")
        n = z1.shape[0]
        if n < 2:
            raise ValueError("Batch size must be >= 2 for cross-correlation normalization")

        # Standardize each feature dimension across the batch (zero mean, unit variance)
        z1_n = (z1 - z1.mean(dim=0, keepdim=True)) / (z1.std(dim=0, unbiased=False, keepdim=True) + self.eps)
        z2_n = (z2 - z2.mean(dim=0, keepdim=True)) / (z2.std(dim=0, unbiased=False, keepdim=True) + self.eps)

        c = (z1_n.T @ z2_n) / float(n)
        on_diag = torch.diagonal(c).add(-1.0).pow(2).sum()
        off_mask = ~torch.eye(c.shape[0], dtype=torch.bool, device=c.device)
        off_diag = c[off_mask].pow(2).sum()
        loss = on_diag + self.lambd * off_diag

        return {
            "loss": loss,
            "invariance_loss": on_diag,
            "redundancy_loss": off_diag,
            "cross_correlation": c,
        }


@torch.no_grad()
def effective_rank(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy & Vetterli (2007) spectral effective rank exp(H(sigma)) to detect dimensional collapse.

    An embedding matrix of width D that collapses to a rank-1 constant has effective_rank ~ 1.0;
    an isotropic full-rank representation approaches D.
    """
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered)
    p = s / (s.sum() + eps)
    entropy = -(p * torch.log(p + eps)).sum()
    return float(torch.exp(entropy).item())
