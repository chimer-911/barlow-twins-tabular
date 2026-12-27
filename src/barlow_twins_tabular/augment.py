"""Tabular self-supervised view augmentations (SCARF marginal corruption + Gaussian jitter)."""

from __future__ import annotations

import torch


class TabularAugmenter:
    """Create two correlated augmented views of a tabular minibatch.

    Combines SCARF-style marginal feature corruption (Bahri et al., ICLR 2022) — replacing a
    random subset of entries with values sampled from the empirical marginal distribution of
    each column in the batch — with mild additive Gaussian jitter.
    """

    def __init__(self, corruption_rate: float = 0.25, jitter_std: float = 0.08) -> None:
        if not (0.0 <= corruption_rate < 1.0):
            raise ValueError(f"corruption_rate must be in [0, 1), got {corruption_rate}")
        self.corruption_rate = corruption_rate
        self.jitter_std = jitter_std

    def _corrupt_once(self, x: torch.Tensor) -> torch.Tensor:
        n, d = x.shape
        out = x.clone()
        if self.corruption_rate > 0.0 and n > 1:
            mask = torch.rand((n, d), device=x.device) < self.corruption_rate
            # Sample independent row indices per (row, col) from empirical column marginals
            rand_rows = torch.randint(0, n, (n, d), device=x.device)
            col_idx = torch.arange(d, device=x.device).unsqueeze(0).expand(n, d)
            marginal_draws = x[rand_rows, col_idx]
            out = torch.where(mask, marginal_draws, out)
        if self.jitter_std > 0.0:
            col_std = x.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
            out = out + torch.randn_like(out) * (self.jitter_std * col_std)
        return out

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._corrupt_once(x), self._corrupt_once(x)
