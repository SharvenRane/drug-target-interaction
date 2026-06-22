"""A small neural network for drug target interaction prediction.

The model takes a drug fingerprint and a protein descriptor, embeds each into a
shared space with its own small encoder, then fuses them and predicts a binding
logit. Training minimizes binary cross entropy against the synthetic interaction
labels. The sigmoid of the logit is an estimate of binding probability and is
expected to correlate with the ground truth affinity.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn


class DTIModel(nn.Module):
    def __init__(self, n_bits: int, n_desc: int, hidden: int = 64, embed: int = 32):
        super().__init__()
        self.drug_encoder = nn.Sequential(
            nn.Linear(n_bits, hidden),
            nn.ReLU(),
            nn.Linear(hidden, embed),
        )
        self.prot_encoder = nn.Sequential(
            nn.Linear(n_desc, hidden),
            nn.ReLU(),
            nn.Linear(hidden, embed),
        )
        # Fuse concatenation plus elementwise product of the two embeddings.
        self.head = nn.Sequential(
            nn.Linear(embed * 3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, fp: torch.Tensor, desc: torch.Tensor) -> torch.Tensor:
        d = self.drug_encoder(fp)
        p = self.prot_encoder(desc)
        fused = torch.cat([d, p, d * p], dim=1)
        return self.head(fused).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, fp: torch.Tensor, desc: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.sigmoid(self.forward(fp, desc))


@dataclass
class TrainResult:
    model: DTIModel
    losses: list[float]


def _to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def train_model(
    fingerprints: np.ndarray,
    descriptors: np.ndarray,
    labels: np.ndarray,
    n_epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1e-3,
    hidden: int = 64,
    embed: int = 32,
    seed: int = 0,
    device: str = "cpu",
) -> TrainResult:
    """Train a DTIModel with full batch shuffled minibatches and Adam."""
    torch.manual_seed(seed)
    dev = torch.device(device)

    n, n_bits = fingerprints.shape
    n_desc = descriptors.shape[1]

    model = DTIModel(n_bits=n_bits, n_desc=n_desc, hidden=hidden, embed=embed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    fp = _to_tensor(fingerprints, dev)
    desc = _to_tensor(descriptors, dev)
    y = _to_tensor(labels, dev)

    gen = torch.Generator().manual_seed(seed)
    losses: list[float] = []

    for _ in range(n_epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = model(fp[idx], desc[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        losses.append(epoch_loss / max(n_batches, 1))

    return TrainResult(model=model, losses=losses)
