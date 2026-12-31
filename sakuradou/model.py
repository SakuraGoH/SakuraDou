"""Transformer Actor-Critics: three card-play roles plus one shared bidding actor."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig
from .features import (
    BID_ACTION_COUNT,
    BID_GLOBAL_FEATURES,
    BID_RANK_FEATURES,
    GLOBAL_FEATURES,
    RANK_FEATURES,
    RANKS,
)


class TransformerCritic(nn.Module):
    """Transformer over 15 rank tokens plus one global context token.

    Inputs:
      rank_features:   [B, 15, rank_feature_count]
      global_features: [B, global_feature_count]
    Outputs:
      q:               [B, action_count]
      v:               [B] auxiliary state value
    """

    def __init__(
        self,
        config: ModelConfig,
        rank_feature_count: int,
        global_feature_count: int,
        action_count: int,
    ):
        super().__init__()
        if config.d_model % config.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if action_count <= 0:
            raise ValueError("action_count must be positive")
        self.rank_projection = nn.Linear(rank_feature_count, config.d_model)
        self.rank_embedding = nn.Embedding(RANKS, config.d_model)
        self.global_projection = nn.Linear(global_feature_count, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=config.layers, enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(config.d_model)
        self.q_head = nn.Linear(config.d_model * 2, action_count)
        self.value_head = nn.Linear(config.d_model, 1)
        self.prob_head = nn.Linear(config.d_model, 1)

    def forward(
        self, rank_features: torch.Tensor, global_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rank_tokens = self.rank_projection(rank_features) + self.rank_embedding(
            torch.arange(RANKS, device=rank_features.device)
        ).unsqueeze(0)
        global_token = self.global_projection(global_features).unsqueeze(1)
        sequence = torch.cat([global_token, rank_tokens], dim=1)
        encoded = self.output_norm(self.encoder(sequence))
        pooled = torch.cat([encoded[:, 0], encoded[:, 1:].mean(dim=1)], dim=1)
        cls = encoded[:, 0]
        return (
            self.q_head(pooled),
            self.value_head(cls).squeeze(-1),
            self.prob_head(cls).squeeze(-1),
        )


class ActorCritic(TransformerCritic):
    """Card-play actor for one role (landlord, landlord_down, landlord_up)."""

    def __init__(self, config: ModelConfig, action_count: int):
        super().__init__(
            config,
            RANK_FEATURES,
            GLOBAL_FEATURES,
            action_count,
        )


class BidActorCritic(TransformerCritic):
    """Seat-symmetric shared bidding actor (PASS/CALL/ROB/1/2/3 points)."""

    def __init__(self, config: ModelConfig):
        super().__init__(
            config,
            BID_RANK_FEATURES,
            BID_GLOBAL_FEATURES,
            BID_ACTION_COUNT,
        )


class MultiActorCritic(nn.Module):
    """Play actors (three roles) plus the shared bidding actor."""

    def __init__(self, config: ModelConfig, action_count: int):
        super().__init__()
        self.model_config = config
        self.action_count = action_count
        self.actors = nn.ModuleList(
            [ActorCritic(config, action_count) for _ in range(3)]
        )
        self.bid_actor = BidActorCritic(config)

    def forward(
        self,
        rank_features: torch.Tensor,
        global_features: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = rank_features.shape[0]
        q_all = rank_features.new_zeros((batch, self.action_count))
        v_all = rank_features.new_zeros((batch,))
        for position, actor in enumerate(self.actors):
            indices = (positions == position).nonzero(as_tuple=False).squeeze(1)
            if indices.numel() == 0:
                continue
            q_group, v_group, _win_logits = actor(
                rank_features.index_select(0, indices),
                global_features.index_select(0, indices),
            )
            q_all = q_all.index_copy(0, indices, q_group)
            v_all = v_all.index_copy(0, indices, v_group)
        return q_all, v_all

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
