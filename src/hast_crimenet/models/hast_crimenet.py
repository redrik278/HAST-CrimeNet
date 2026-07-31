from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .components import ContextEncoder, GatedFusion, SourceSpecificAdapter, SpatialEncoder, TemporalEncoder


@dataclass
class HASTOutput:
    logits: torch.Tensor
    representation: torch.Tensor
    gates: torch.Tensor
    temporal_states: torch.Tensor


class HASTCrimeNet(nn.Module):
    """Heterogeneity-Aware Spatiotemporal Crime Network."""

    def __init__(
        self,
        num_units: int,
        num_crimes: int,
        num_sources: int,
        context_dim: int,
        sequence_length: int,
        d_model: int = 128,
        temporal_layers: int = 3,
        spatial_layers: int = 2,
        attention_heads: int = 4,
        hidden_dim: int = 256,
        adapter_bottleneck: int = 32,
        dropout: float = 0.15,
        use_source_adapter: bool = True,
        use_temporal_encoder: bool = True,
        use_spatial_encoder: bool = True,
        use_context_encoder: bool = True,
        use_gated_fusion: bool = True,
        use_time_encoding: bool = True,
        adjacency: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_source_adapter = use_source_adapter
        self.use_temporal_encoder = use_temporal_encoder
        self.use_spatial_encoder = use_spatial_encoder
        self.use_context_encoder = use_context_encoder
        self.use_gated_fusion = use_gated_fusion
        self.use_time_encoding = use_time_encoding

        self.crime_embedding = nn.Embedding(num_crimes, d_model)
        self.source_embedding = nn.Embedding(num_sources, d_model)
        self.month_projection = nn.Linear(2, d_model)
        self.base_norm = nn.LayerNorm(d_model)
        self.adapter = SourceSpecificAdapter(
            num_sources=num_sources,
            dimension=d_model,
            bottleneck=adapter_bottleneck,
            dropout=dropout,
        )
        self.temporal = TemporalEncoder(
            input_dim=2,
            d_model=d_model,
            layers=temporal_layers,
            heads=attention_heads,
            dropout=dropout,
            max_length=sequence_length,
        )
        self.spatial = SpatialEncoder(
            num_units=num_units,
            d_model=d_model,
            hidden_dim=hidden_dim,
            dropout=dropout,
            adjacency=adjacency,
        )
        self.context = ContextEncoder(
            input_dim=context_dim,
            d_model=d_model,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.fusion = GatedFusion(d_model=d_model, dropout=dropout)
        self.mean_fusion = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )
        self.null_temporal = nn.Parameter(torch.zeros(d_model))
        self.null_spatial = nn.Parameter(torch.zeros(d_model))
        self.null_context = nn.Parameter(torch.zeros(d_model))

    def forward(self, batch: dict[str, torch.Tensor]) -> HASTOutput:
        crime = self.crime_embedding(batch["crime_id"])
        source = self.source_embedding(batch["source_id"])
        month = self.month_projection(batch["month"]) if self.use_time_encoding else torch.zeros_like(source)
        base = self.base_norm(crime + source + month)
        if self.use_source_adapter:
            base = self.adapter(base, batch["source_id"])

        if self.use_temporal_encoder:
            temporal, temporal_states = self.temporal(batch["temporal"], batch["temporal_mask"])
        else:
            temporal = self.null_temporal.unsqueeze(0).expand(base.shape[0], -1)
            temporal_states = temporal.unsqueeze(1).expand(-1, batch["temporal"].shape[1], -1)

        spatial = self.spatial(batch["unit_id"]) if self.use_spatial_encoder else self.null_spatial.unsqueeze(0).expand_as(base)
        context = self.context(batch["context"], batch["context_mask"]) if self.use_context_encoder else self.null_context.unsqueeze(0).expand_as(base)
        temporal = temporal + base
        spatial = spatial + base
        context = context + base

        missing_ratio = torch.cat(
            [batch["temporal_mask"].flatten(1), batch["context_mask"].flatten(1)], dim=1
        ).mean(dim=1)
        if self.use_gated_fusion:
            fused, gates = self.fusion(temporal, spatial, context, source, missing_ratio)
        else:
            fused = self.mean_fusion(torch.cat([temporal, spatial, context], dim=-1))
            gates = torch.full((base.shape[0], 3), 1 / 3, device=base.device, dtype=base.dtype)
        logits = self.classifier(fused)
        return HASTOutput(logits=logits, representation=fused, gates=gates, temporal_states=temporal_states)
