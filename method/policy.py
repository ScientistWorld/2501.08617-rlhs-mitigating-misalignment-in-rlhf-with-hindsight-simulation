"""Small recommendation policy used for scaled RLHS preference optimization."""

from __future__ import annotations

import torch
from torch import nn


class RecommendationPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 96, num_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)
