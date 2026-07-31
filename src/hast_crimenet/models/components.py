from __future__ import annotations

import torch
from torch import nn


class ResidualMLP(nn.Module):
    def __init__(self, dimension: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.net = nn.Sequential(
            nn.Linear(dimension, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dimension),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class SourceSpecificAdapter(nn.Module):
    def __init__(self, num_sources: int, dimension: int, bottleneck: int, dropout: float) -> None:
        super().__init__()
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dimension),
                    nn.Linear(dimension, bottleneck),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(bottleneck, dimension),
                )
                for _ in range(num_sources)
            ]
        )

    def forward(self, x: torch.Tensor, source_id: torch.Tensor) -> torch.Tensor:
        output = x.clone()
        for index, adapter in enumerate(self.adapters):
            mask = source_id == index
            if mask.any():
                output[mask] = x[mask] + adapter(x[mask])
        return output


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        layers: int,
        heads: int,
        dropout: float,
        max_length: int,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, max_length, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, values: torch.Tensor, missing_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([values, missing_mask], dim=-1)
        x = self.input_projection(x) + self.position[:, : x.shape[1]]
        states = self.encoder(x)
        return self.norm(states.mean(dim=1)), states


class SpatialEncoder(nn.Module):
    def __init__(
        self,
        num_units: int,
        d_model: int,
        hidden_dim: int,
        dropout: float,
        adjacency: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_units, d_model)
        self.net = ResidualMLP(d_model, hidden_dim, dropout)
        if adjacency is None:
            adjacency = torch.eye(num_units)
        adjacency = adjacency.float()
        degree = adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
        self.register_buffer("adjacency", adjacency / degree, persistent=False)

    def forward(self, unit_id: torch.Tensor) -> torch.Tensor:
        table = self.adjacency @ self.embedding.weight
        return self.net(table[unit_id])


class ContextEncoder(nn.Module):
    def __init__(self, input_dim: int, d_model: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        effective_input = max(1, 2 * input_dim)
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(effective_input, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.input_dim == 0:
            x = torch.zeros((context.shape[0], 1), device=context.device, dtype=context.dtype)
        else:
            x = torch.cat([context, mask], dim=-1)
        return self.net(x)


class GatedFusion(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(4 * d_model + 1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )

    def forward(
        self,
        temporal: torch.Tensor,
        spatial: torch.Tensor,
        context: torch.Tensor,
        source_embedding: torch.Tensor,
        missing_ratio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate_input = torch.cat(
            [temporal, spatial, context, source_embedding, missing_ratio.unsqueeze(-1)], dim=-1
        )
        gates = torch.softmax(self.gate(gate_input), dim=-1)
        branches = torch.stack([temporal, spatial, context], dim=1)
        fused = (branches * gates.unsqueeze(-1)).sum(dim=1)
        return fused, gates
