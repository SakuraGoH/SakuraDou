"""Shared fixtures for SakuraDou unit and pipeline tests."""

from __future__ import annotations

import configparser
import json
import shutil
import struct
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "build" / "cpp" / "sakuradou_engine"
ACTION_TABLE = ROOT / "build" / "action_table.bin"


def build_record(
    *,
    hands: list[list[int]] | None = None,
    last: list[int] | None = None,
    bottom: list[int] | None = None,
    current: int = 0,
    last_player: int = 255,
    last_type: int = 0,
    last_len: int = 0,
    last_main: int = 0,
    bombs: int = 0,
    action: int = 0,
    position: int | None = None,
    result: int = 1,
    multiplier: int = 1,
    game_id: int = 0,
) -> bytes:
    if hands is None:
        hands = [[0] * 15 for _ in range(3)]
    if last is None:
        last = [0] * 15
    if bottom is None:
        bottom = [0] * 15
    if position is None:
        position = current
    out = bytearray(96)
    pos = 0
    for player in range(3):
        for rank in range(15):
            out[pos] = hands[player][rank]
            pos += 1
    for values in (last, bottom):
        for rank in range(15):
            out[pos] = values[rank]
            pos += 1
    out[75] = current
    out[76] = last_player
    out[77] = last_type
    out[78] = last_len
    out[79] = last_main
    out[80] = bombs
    struct.pack_into("<H", out, 82, action)
    out[84] = position
    out[85] = result & 0xFF
    out[86] = multiplier
    struct.pack_into("<Q", out, 88, game_id)
    return bytes(out)


def build_bid_record(
    *,
    hand: list[int] | None = None,
    mode: int = 0,
    phase: int = 0,
    highest_score: int = 0,
    provisional_rel: int = 0,
    caller_rel: int = 0,
    call_passed_rel: int = 0,
    rob_done_rel: int = 0,
    actions_taken: int = 0,
    robs: int = 0,
    action: int = 1,
    seat: int = 0,
    result: int = 1,
    multiplier: int = 1,
    game_id: int = 0,
) -> bytes:
    if hand is None:
        hand = [0] * 15
    out = bytearray(64)
    for rank in range(15):
        out[rank] = hand[rank]
    out[15] = mode
    out[16] = phase
    out[17] = highest_score
    out[18] = provisional_rel
    out[19] = caller_rel
    out[20] = call_passed_rel
    out[21] = rob_done_rel
    out[22] = actions_taken
    out[23] = robs
    out[24] = action
    out[25] = seat
    out[26] = result & 0xFF
    out[27] = multiplier
    struct.pack_into("<Q", out, 32, game_id)
    return bytes(out)


def bid_records(count: int, start: int = 0) -> list[bytes]:
    return [
        build_bid_record(
            hand=[1 if rank == (start + index) % 15 else 0 for rank in range(15)],
            action=1 + (index % 2),
            seat=index % 3,
            result=1 if index % 2 == 0 else -1,
            phase=index % 2,
            game_id=start + index,
        )
        for index in range(count)
    ]


def write_round(
    base: Path,
    round_number: int,
    records: Iterable[bytes],
    *,
    shards: int = 1,
    bid_records_override: Iterable[bytes] | None = None,
    bid_shards: int = 1,
    games: int | None = None,
    samples_per_game: int | None = None,
    manifest_extra: dict[str, Any] | None = None,
) -> Path:
    records = list(records)
    if not records:
        raise ValueError("write_round requires at least one record")
    for record in records:
        if len(record) != 96:
            raise ValueError("records must be 96 bytes")
    directory = base / f"round-{round_number:04d}"
    directory.mkdir(parents=True, exist_ok=False)
    shard_count = max(1, min(shards, len(records)))
    base_size, extra = divmod(len(records), shard_count)
    offset = 0
    entries: list[dict[str, Any]] = []
    for index in range(shard_count):
        count = base_size + (1 if index < extra else 0)
        chunk = records[offset : offset + count]
        offset += count
        name = f"test-shard-{index:05d}.sds"
        (directory / name).write_bytes(b"".join(chunk))
        if samples_per_game:
            shard_games = max(1, count // samples_per_game)
        else:
            shard_games = count
        entries.append({"file": name, "samples": count, "games": shard_games})
    total_games = games if games is not None else sum(
        entry["games"] for entry in entries
    )
    # Card games are counted first so bid shards can carry the same number of
    # games. By default one bid decision per game is synthesized for fixtures.
    if records:
        default_bid_games = total_games
    if bid_records_override is None:
        bid_data = [
            build_bid_record(action=1, seat=i % 3, game_id=i)
            for i in range(default_bid_games)
        ]
    else:
        bid_data = list(bid_records_override)
        if not bid_data:
            raise ValueError("bid_records_override must not be empty")
    bid_shard_count = max(1, min(bid_shards, len(bid_data)))
    bid_base, bid_extra = divmod(len(bid_data), bid_shard_count)
    bid_entries: list[dict[str, Any]] = []
    bid_offset = 0
    remaining_games = total_games
    remaining_bid_shards = bid_shard_count
    for index in range(bid_shard_count):
        count = bid_base + (1 if index < bid_extra else 0)
        chunk = bid_data[bid_offset : bid_offset + count]
        bid_offset += count
        name = f"test-bid-{index:05d}.bds"
        (directory / name).write_bytes(b"".join(chunk))
        if remaining_bid_shards == 1:
            shard_games = remaining_games
        else:
            shard_games = max(
                1,
                min(
                    remaining_games - (remaining_bid_shards - 1),
                    round(remaining_games / remaining_bid_shards),
                ),
            )
        remaining_games -= shard_games
        remaining_bid_shards -= 1
        bid_entries.append({"file": name, "samples": count, "games": shard_games})
    if sum(entry["games"] for entry in bid_entries) != total_games:
        raise AssertionError("fixture bid game distribution failed")
    manifest = {
        "format": "sakuradou-round-v2",
        "round": round_number,
        "games": total_games,
        "samples": len(records),
        "bid_samples": len(bid_data),
        "decision_samples_per_game": len(records) / total_games,
        "bid_samples_per_game": len(bid_data) / total_games,
        "workers": 1,
        "shards": entries,
        "bid_shards": bid_entries,
        "search": {"depth": 1, "top_k": 2, "search_weight": 0.5, "epsilon": 0.0},
        "bidding_mode": "call_rob",
        "seed_base": round_number,
        "seed_stride": 1000,
        "best_bundle_round": 0,
        "action_table_sha256": "test",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def make_tiny_config_dir(
    destination: Path, artifacts_root: Path, bidding_mode: str = "call_rob"
) -> Path:
    """Create an inexpensive, CPU-only config set that exercises every feature."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    artifacts_root = Path(artifacts_root)
    overrides: dict[str, dict[str, dict[str, str]]] = {
        "selfplay.cfg": {
            "paths": {
                "best_weights": str(artifacts_root / "weights/best/current"),
                "data_current": str(artifacts_root / "data/current"),
                "replays": str(artifacts_root / "replays"),
                "logs": str(artifacts_root / "logs/selfplay"),
                "action_table": str(ACTION_TABLE),
            },
            "selfplay": {
                "games_per_round": "6",
                "workers": "2",
                "games_per_shard": "3",
                "seed": "111",
                "seed_stride": "1000",
                "threads_per_worker": "1",
            },
            "search": {
                "depth": "1",
                "top_k": "2",
                "search_weight": "0.5",
                "epsilon": "0.05",
            },
            "bidding": {"mode": bidding_mode},
        },
        "train.cfg": {
            "paths": {
                "best_weights": str(artifacts_root / "weights/best/current"),
                "test_weights": str(artifacts_root / "weights/test/current"),
                "ckpt": str(artifacts_root / "ckpt"),
                "data_current": str(artifacts_root / "data/current"),
                "data_shuffled": str(artifacts_root / "data/shuffled"),
                "logs": str(artifacts_root / "logs/train"),
                "state": str(artifacts_root / "state"),
                "cycle_logs": str(artifacts_root / "logs/cycle"),
                "action_table": str(ACTION_TABLE),
            },
            "data_window": {
                "rounds": "1",
                "shuffled_rounds": "1",
                "max_samples": "0",
                "shuffle_seed": "777",
            },
            "model": {
                "d_model": "16",
                "nhead": "2",
                "layers": "1",
                "dim_feedforward": "32",
                "dropout": "0.0",
            },
            "train": {
                "seed": "222",
                "device": "cpu",
                "batch_size": "32",
                "epochs": "1",
                "max_steps": "2",
                "grad_accum_steps": "1",
                "learning_rate": "0.001",
                "min_lr_ratio": "0.1",
                "warmup_steps": "1",
                "weight_decay": "0.0001",
                "grad_clip_norm": "5.0",
                "value_loss_coef": "0.1",
                "prob_loss_coef": "1.0",
                "huber_beta": "1.0",
                "amp": "false",
                "amp_dtype": "bfloat16",
                "num_workers": "0",
                "pin_memory": "false",
                "log_interval": "1",
            },
            "bid_train": {
                "epochs": "1",
                "batch_size": "16",
                "max_steps": "1",
                "learning_rate": "0.001",
                "min_lr_ratio": "0.1",
                "warmup_steps": "1",
                "log_interval": "1",
            },
        },
        "gate.cfg": {
            "paths": {
                "best_weights": str(artifacts_root / "weights/best/current"),
                "test_weights": str(artifacts_root / "weights/test/current"),
                "rejected_weights": str(artifacts_root / "weights/rejected"),
                "logs": str(artifacts_root / "logs/gate"),
                "action_table": str(ACTION_TABLE),
            },
            "gate": {
                "games": "6",
                "workers": "1",
                "threads_per_worker": "1",
                "seed": "333",
                "seed_stride": "1000",
                "win_threshold": "0.0",
            },
            "search": {"depth": "1", "top_k": "2", "search_weight": "0.5"},
            "bidding": {"mode": bidding_mode},
        },
    }
    for name, sections in overrides.items():
        parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
        parser.read(ROOT / "config" / name, encoding="utf-8")
        for section, values in sections.items():
            for key, value in values.items():
                if not parser.has_option(section, key):
                    raise AssertionError(f"test override target missing: {name} [{section}] {key}")
                parser.set(section, key, value)
        with (destination / name).open("w", encoding="utf-8") as handle:
            parser.write(handle)
    return destination


def copy_config_dir_with_overrides(
    source: Path, destination: Path, replacements: dict[str, dict[str, str]]
) -> Path:
    destination = Path(destination)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    for name, values in replacements.items():
        parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
        parser.read(destination / name, encoding="utf-8")
        for dotted, value in values.items():
            section, key = dotted.split(".", 1)
            parser.set(section, key, value)
        with (destination / name).open("w", encoding="utf-8") as handle:
            parser.write(handle)
    return destination
