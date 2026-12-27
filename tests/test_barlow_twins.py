from __future__ import annotations

import torch

from barlow_twins_tabular import (
    BarlowTwinsLoss,
    TabularAugmenter,
    effective_rank,
    evaluate_linear_probe,
    train_barlow_twins,
)
from barlow_twins_tabular.benchmark import make_nonlinear_tabular_dataset


def test_barlow_twins_loss_zero_on_identity_orthonormal_features() -> None:
    # Construct exact zero-mean orthonormal columns across batch -> cross-correlation C = I -> loss == 0
    q, _ = torch.linalg.qr(torch.randn(64, 8))
    q = q - q.mean(dim=0, keepdim=True)
    # Re-orthogonalize centered matrix via SVD right-singular/left-singular basis
    u, _, _ = torch.linalg.svd(q, full_matrices=False)
    criterion = BarlowTwinsLoss(lambd=5e-3, eps=1e-9)
    out = criterion(u, u)
    assert out["loss"].item() < 1e-4
    assert out["invariance_loss"].item() < 1e-4
    assert out["redundancy_loss"].item() < 1e-4


def test_effective_rank_detects_collapse() -> None:
    torch.manual_seed(0)
    # Rank-1 collapsed embeddings
    base = torch.randn(100, 1)
    collapsed = base.repeat(1, 16)
    assert effective_rank(collapsed) < 1.05

    # Full-rank isotropic embeddings
    iso = torch.randn(400, 16)
    assert effective_rank(iso) > 13.0


def test_tabular_augmenter_shapes_and_diversity() -> None:
    torch.manual_seed(1)
    x = torch.randn(64, 12)
    aug = TabularAugmenter(corruption_rate=0.3, jitter_std=0.05)
    v1, v2 = aug(x)
    assert v1.shape == x.shape and v2.shape == x.shape
    assert not torch.allclose(v1, v2)


def test_pretraining_reduces_loss_and_avoids_collapse() -> None:
    x, y = make_nonlinear_tabular_dataset(n_samples=600, n_features=16, n_classes=4, seed=7)
    model, stats = train_barlow_twins(x[:450], embed_dim=32, proj_dim=64, epochs=35, batch_size=128, seed=7)

    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["embedding_effective_rank"] > 8.0

    model.eval()
    with torch.no_grad():
        h_tr = model.encode(x[:120])
        h_te = model.encode(x[450:])
    acc = evaluate_linear_probe(h_tr, y[:120], h_te, y[450:], num_classes=4, steps=120)
    assert acc > 0.45
