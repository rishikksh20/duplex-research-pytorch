"""Small causal controller. Speech specialists are never registered as children."""

import torch
from torch import nn

from core.policy.actions import VOCABULARY


class DuplexPolicy(nn.Module):
    def __init__(self, input_dim, hidden_size=256, layers=2, value_head=False):
        super().__init__()
        if (
            not 1 <= input_dim <= 4096
            or not 4 <= hidden_size <= 1024
            or not 1 <= layers <= 4
            or not isinstance(value_head, bool)
        ):
            raise ValueError("Invalid bounded controller architecture")
        self.architecture = {
            "input_dim": input_dim,
            "hidden_size": hidden_size,
            "layers": layers,
            "value_head": value_head,
        }
        self.input = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_size), nn.LayerNorm(hidden_size), nn.GELU()
        )
        self.rnn = nn.GRU(hidden_size, hidden_size, layers, batch_first=True)
        self.heads = nn.ModuleList(nn.Linear(hidden_size, len(head)) for head in VOCABULARY)
        self.value = nn.Linear(hidden_size, 1) if value_head else None

    def forward(self, x, present, hidden=None):
        z = self.input(torch.cat((x, present.to(x.dtype)), dim=-1))
        z, hidden = self.rnn(z, hidden)
        return (
            [head(z) for head in self.heads],
            (self.value(z).squeeze(-1) if self.value is not None else None),
            hidden,
        )
