"""Paired sequence autoencoders (DeepGDel, Section III)."""

import torch
from torch import nn
from torch.nn import functional as F


class EncoderDecoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n, 32, padding_idx=0)
        self.encoder = nn.LSTM(32, 64, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.h0 = nn.Linear(64, 64)
        self.c0 = nn.Linear(64, 64)
        self.decoder = nn.LSTM(64, 64, batch_first=True)
        self.out = nn.Linear(64, n)

    def encode(self, x):
        h = self.norm(self.encoder(self.embedding(x))[0])
        valid = x.ne(0).unsqueeze(-1)
        return (h * valid).sum(1) / valid.sum(1)

    def forward(self, x):
        z = self.encode(x)
        init = (self.h0(z)[None], self.c0(z)[None])
        sequence = z[:, None].expand(-1, x.size(1), -1).contiguous()
        h, _ = self.decoder(sequence, init)
        ce = F.cross_entropy(
            self.out(h).transpose(1, 2), x, ignore_index=0, reduction="none"
        )
        return z, (ce.sum(1) / x.ne(0).sum(1)).mean()


class PairedModel(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.g = EncoderDecoder(len(spec["genes"]["tokens"]) + 1)
        self.m = EncoderDecoder(len(spec["metabolites"]["tokens"]) + 1)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, g, m, y):
        a, rg = self.g(g)
        b, rm = self.m(m)
        logits = self.head(a * b).squeeze(-1)
        return F.binary_cross_entropy_with_logits(logits, y, reduction="sum") + rg + rm

    def grid(self, genes, targets):
        # Bound the intermediate tensor for large target lists.
        device = next(self.parameters()).device
        a = genes.to(device)[None]
        return torch.cat(
            [
                self.head(a * b.to(device)[:, None]).squeeze(-1).cpu()
                for b in targets.split(32)
            ]
        )
