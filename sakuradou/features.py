"""Vectorised Torch encoding of C++ *.sds records.

The C++ encoder in cpp/src/features.cpp and this file must produce identical
rank/global feature tensors. tests/test_features.py checks parity against the
compiled engine's `dump-features` command.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

RANKS = 15
PLAYERS = 3
RANK_FEATURES = 19
GLOBAL_FEATURES = 28
RECORD_BYTES = 96
BID_RECORD_BYTES = 64
BID_RANK_FEATURES = 5
BID_GLOBAL_FEATURES = 32
BID_ACTION_COUNT = 6


def encode_record_batch(raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode raw uint8 records [B, 96] into (rank [B,15,19], global [B,28]).

    Rank tokens are computed relative to the acting player: own-hand count,
    last move, publicly played cards, and public bottom cards. The raw record
    contains all three hands for bookkeeping, but opponents' per-rank hand
    composition is never placed in the network input.
    """
    if raw.dim() != 2 or raw.shape[1] != RECORD_BYTES:
        raise ValueError(f"expected raw records shaped [B,{RECORD_BYTES}], got {tuple(raw.shape)}")
    device = raw.device
    raw_int = raw.to(dtype=torch.long)
    batch = raw_int.shape[0]

    hands = raw_int[:, 0:45].reshape(batch, PLAYERS, RANKS).clamp(0, 4)
    last_raw = raw_int[:, 45:60].clamp(0, 4)
    bottom = raw_int[:, 60:75].clamp(0, 3)
    current = raw_int[:, 75].clamp(0, 2)
    last_player = raw_int[:, 76]
    active = last_player != 255
    active_column = active.unsqueeze(1)

    # An inactive last move is normalised to PASS regardless of stale bytes.
    last = last_raw * active_column
    last_type = torch.where(active, raw_int[:, 77].clamp(0, 14), torch.zeros_like(current))
    last_len = torch.where(active, raw_int[:, 78].clamp(0, 12), torch.zeros_like(current))
    last_main = torch.where(active, raw_int[:, 79].clamp(0, 14), torch.zeros_like(current))
    bombs = raw_int[:, 80].clamp(0, 8)

    batch_indices = torch.arange(batch, device=device)
    own_hand = hands[batch_indices, current]  # [B, 15]
    own_hand_one_hot = F.one_hot(own_hand, num_classes=5).to(dtype=torch.float32)
    last_oh = F.one_hot(last, num_classes=5).to(dtype=torch.float32)

    deck_counts = torch.tensor(
        [4] * 13 + [1, 1], device=device, dtype=torch.long
    )
    played = (deck_counts - hands.sum(dim=1) - last).clamp(0, 4)
    played_oh = F.one_hot(played, num_classes=5).to(dtype=torch.float32)
    bottom_oh = F.one_hot(bottom, num_classes=4).to(dtype=torch.float32)

    rank_features = torch.cat(
        [own_hand_one_hot, last_oh, played_oh, bottom_oh], dim=-1
    )

    current_one_hot = F.one_hot(current, num_classes=3).to(dtype=torch.float32)
    last_player_index = torch.where(
        active, last_player + 1, torch.zeros_like(last_player)
    )
    last_player_one_hot = F.one_hot(last_player_index, num_classes=4).to(
        dtype=torch.float32
    )
    last_type_one_hot = F.one_hot(last_type, num_classes=15).to(dtype=torch.float32)
    scalars = torch.cat(
        [
            (last_len.to(torch.float32) / 12.0).unsqueeze(1),
            (last_main.to(torch.float32) / 14.0).unsqueeze(1),
            (bombs.to(torch.float32) / 8.0).unsqueeze(1),
            hands.sum(dim=2).clamp(0, 20).to(torch.float32) / 20.0,
        ],
        dim=1,
    )
    global_features = torch.cat(
        [current_one_hot, last_player_one_hot, last_type_one_hot, scalars],
        dim=1,
    )
    return rank_features.float(), global_features.float()


def decode_training_fields(
    raw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (action id, result {-1,+1}, position) from raw records [B,96]."""
    if raw.dim() != 2 or raw.shape[1] != RECORD_BYTES:
        raise ValueError(f"expected raw records shaped [B,{RECORD_BYTES}]")
    raw_int = raw.to(dtype=torch.long)
    action = raw_int[:, 82] + (raw_int[:, 83] << 8)
    result_byte = raw_int[:, 85]
    result = torch.where(result_byte >= 128, result_byte - 256, result_byte).to(
        torch.float32
    )
    position = raw_int[:, 84]
    return action, result, position


def encode_bid_batch(raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode raw 64-byte bid records [B,64] into (rank [B,15,5], global [B,32]).

    Only the acting seat's 17-card hand is present in the rank tokens. All
    auction context is stored relative to that seat (self/next/previous), so a
    single shared bidding network is seat-symmetric.
    """
    if raw.dim() != 2 or raw.shape[1] != BID_RECORD_BYTES:
        raise ValueError(
            f"expected bid records shaped [B,{BID_RECORD_BYTES}], got {tuple(raw.shape)}"
        )
    raw_int = raw.to(dtype=torch.long)
    hand = raw_int[:, 0:15].clamp(0, 4)
    mode = raw_int[:, 15].clamp(0, 1)
    phase = raw_int[:, 16].clamp(0, 2)
    highest_score = raw_int[:, 17].clamp(0, 3)
    provisional_rel = raw_int[:, 18].clamp(0, 3)
    caller_rel = raw_int[:, 19].clamp(0, 3)
    call_passed_rel = raw_int[:, 20]
    rob_done_rel = raw_int[:, 21]
    actions_taken = raw_int[:, 22].clamp(0, 6)
    robs = raw_int[:, 23].clamp(0, 2)

    rank_features = F.one_hot(hand, num_classes=BID_RANK_FEATURES).to(
        dtype=torch.float32
    )
    context = torch.cat(
        [
            F.one_hot(mode, num_classes=2).to(dtype=torch.float32),
            F.one_hot(phase, num_classes=3).to(dtype=torch.float32),
            F.one_hot(highest_score, num_classes=4).to(dtype=torch.float32),
            F.one_hot(provisional_rel, num_classes=4).to(dtype=torch.float32),
            F.one_hot(caller_rel, num_classes=4).to(dtype=torch.float32),
            torch.stack(
                [((call_passed_rel >> bit) & 1).to(torch.float32) for bit in range(3)],
                dim=1,
            ),
            torch.stack(
                [((rob_done_rel >> bit) & 1).to(torch.float32) for bit in range(3)],
                dim=1,
            ),
            (actions_taken.to(torch.float32) / 6.0).unsqueeze(1),
            (robs.to(torch.float32) / 2.0).unsqueeze(1),
            (highest_score.to(torch.float32) / 3.0).unsqueeze(1),
            torch.zeros((raw_int.shape[0], 6), dtype=torch.float32, device=raw.device),
        ],
        dim=1,
    )
    return rank_features.float(), context.float()


def decode_bid_fields(
    raw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (bid action id, result {-1,+1}, acting seat) from bid records."""
    if raw.dim() != 2 or raw.shape[1] != BID_RECORD_BYTES:
        raise ValueError(f"expected bid records shaped [B,{BID_RECORD_BYTES}]")
    raw_int = raw.to(dtype=torch.long)
    action = raw_int[:, 24]
    seat = raw_int[:, 25]
    result_byte = raw_int[:, 26]
    result = torch.where(result_byte >= 128, result_byte - 256, result_byte).to(
        torch.float32
    )
    return action, result, seat
