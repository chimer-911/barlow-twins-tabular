"""CLI benchmark: Self-supervised Barlow Twins pretraining + low-label linear probe."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import torch

from barlow_twins_tabular.loss import effective_rank
from barlow_twins_tabular.model import evaluate_linear_probe, train_barlow_twins


def make_nonlinear_tabular_dataset(
    n_samples: int = 2_400,
    n_features: int = 24,
    n_classes: int = 4,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a non-linear multi-cluster tabular manifold with correlated nuisance columns.

    Linear separation on raw inputs is weak because class membership depends on concentric
    radial shells and pairwise quadratic interactions embedded in noisy correlated columns.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n_samples)
    z = np.zeros((n_samples, 4), dtype=np.float32)

    for i in range(n_samples):
        c = int(y[i])
        angle = rng.uniform(0.0, 2.0 * np.pi)
        radius = 1.0 + 1.35 * c + rng.normal(0.0, 0.22)
        z[i, 0] = radius * np.cos(angle)
        z[i, 1] = radius * np.sin(angle)
        z[i, 2] = (1.0 if c % 2 == 0 else -1.0) * (0.8 + 0.3 * np.sin(2.0 * angle)) + rng.normal(0.0, 0.25)
        z[i, 3] = np.cos(angle + 0.5 * c) + rng.normal(0.0, 0.25)

    # Project 4 latent factors into n_features correlated columns + noise
    proj = rng.normal(0.0, 0.8, size=(4, n_features)).astype(np.float32)
    x = z @ proj + rng.normal(0.0, 0.35, size=(n_samples, n_features)).astype(np.float32)
    # Standardize features
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)

    dev = torch.device(device)
    return torch.tensor(x, dtype=torch.float32, device=dev), torch.tensor(y, dtype=torch.long, device=dev)


def run_benchmark(epochs: int = 120, label_fraction: float = 0.10, prefer_cuda: bool = True) -> dict[str, Any]:
    device = torch.device("cuda:0") if (prefer_cuda and torch.cuda.is_available()) else torch.device("cpu")
    x, y = make_nonlinear_tabular_dataset(n_samples=2_400, n_features=24, n_classes=4, seed=42, device=device)

    n_train = 1_800
    x_tr, y_tr = x[:n_train], y[:n_train]
    x_te, y_te = x[n_train:], y[n_train:]

    # Low-label supervised subset (only label_fraction of training labels are revealed to the linear probe!)
    n_labeled = max(20, int(n_train * label_fraction))
    x_lab, y_lab = x_tr[:n_labeled], y_tr[:n_labeled]

    # Pretrain Barlow Twins on ALL unlabeled x_tr
    model, ssl_stats = train_barlow_twins(x_tr, embed_dim=64, proj_dim=128, epochs=epochs, seed=42)

    model.eval()
    with torch.no_grad():
        h_lab = model.encode(x_lab)
        h_te = model.encode(x_te)
        raw_rank = round(effective_rank(x_tr), 2)

    raw_probe_acc = evaluate_linear_probe(x_lab, y_lab, x_te, y_te, num_classes=4)
    bt_probe_acc = evaluate_linear_probe(h_lab, y_lab, h_te, y_te, num_classes=4)

    return {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "unlabeled_pretrain_rows": n_train,
        "labeled_probe_rows": n_labeled,
        "label_fraction": label_fraction,
        "raw_input_effective_rank": raw_rank,
        "ssl_pretraining": ssl_stats,
        "linear_probe_raw_features_acc": raw_probe_acc,
        "linear_probe_barlow_twins_acc": bt_probe_acc,
        "linear_probe_gain": round(bt_probe_acc - raw_probe_acc, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Barlow Twins SSL on non-linear tabular data.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--label-fraction", type=float, default=0.10)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(epochs=args.epochs, label_fraction=args.label_fraction, prefer_cuda=not args.cpu), indent=2))


if __name__ == "__main__":
    main()
