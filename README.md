# barlow-twins-tabular

Self-supervised **Barlow Twins** representation learning for tabular data implemented from scratch in pure PyTorch, combining **SCARF-style marginal feature corruption**, exact redundancy-reduction cross-correlation loss, **Roy–Vetterli spectral effective rank** collapse diagnostics, and a frozen linear-probe evaluator.

Based on Zbontar et al., [*Barlow Twins: Self-Supervised Learning via Redundancy Reduction*](https://arxiv.org/abs/2103.03230) (ICML 2021) and Bahri et al., [*SCARF: Self-Supervised Contrastive Learning using Random Feature Corruption*](https://arxiv.org/abs/2106.15147) (ICLR 2022).

## Core Objective

Given two augmented views $`(\tilde{x}^{(1)}, \tilde{x}^{(2)})`$ of each unlabeled tabular minibatch, standardized projected embeddings $`(Z_1, Z_2)`$ produce an empirical cross-correlation matrix $`C = \frac{1}{N} Z_1^\top Z_2`$. The Barlow Twins loss pushes $`C`$ toward the identity matrix without requiring negative pairs or momentum encoders:

```math
\mathcal{L}_{\text{BT}} = \underbrace{\sum_i (1 - C_{ii})^2}_{\text{invariance}} + \lambda \underbrace{\sum_{i \neq j} C_{ij}^2}_{\text{redundancy reduction}}
```

To detect dimensional collapse directly, `effective_rank(H)` computes the spectral entropy rank $`\exp(H(\sigma))`$ of the centered embedding matrix singular values.

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
import torch
from barlow_twins_tabular import train_barlow_twins, evaluate_linear_probe

model, stats = train_barlow_twins(x_unlabeled, embed_dim=64, proj_dim=128, epochs=120)
print(stats["embedding_effective_rank"])

with torch.no_grad():
    h_train = model.encode(x_labeled)
    h_test = model.encode(x_test)

acc = evaluate_linear_probe(h_train, y_labeled, h_test, y_test, num_classes=4)
```

Run the low-label linear-probe benchmark CLI:

```bash
bt-bench --epochs 120 --label-fraction 0.10
```

## Verified Benchmark (`RTX 5070 Laptop GPU`, 10% Label Regime)

Non-linear 4-class concentric manifold projected into `24` noisy correlated features (`1,800` unlabeled rows for SSL pretraining; only `180` labeled rows for frozen linear probing):

| Metric | Value |
|---|---:|
| SSL Loss (`120` epochs, `8.2 s`) | `26.5267 → 9.8106` (`-63.02%`) |
| Raw Input Effective Rank | `9.79` |
| Learned Embedding Effective Rank (`dim=64`) | `16.39` (no collapse) |
| Linear Probe Accuracy — Raw Features (10% labels) | `52.00%` |
| Linear Probe Accuracy — Frozen Barlow Twins (10% labels) | **`97.50%`** (**`+45.50%`**) |

## Testing

```bash
pytest -v
```

Verifies exact zero loss on orthonormal identical features, collapse detection via `effective_rank`, SCARF view diversity, and end-to-end pretraining + linear-probe quality.

## License

MIT
