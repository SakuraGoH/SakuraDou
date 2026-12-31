"""Action table, round manifests, deterministic shuffling, and sliding window."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import GateConfig, TrainConfig
from .features import BID_RECORD_BYTES, RECORD_BYTES
from .utils import (
    atomic_write_json,
    ensure_dir,
    now_iso,
    read_json,
    safe_rmtree,
)

ACTION_TABLE_MAGIC = b"SDSA1\x00\x00\x00"
ACTION_TABLE_VERSION = 1
ACTION_TABLE_WIDTH = 15
ACTION_TABLE_HEADER = struct.Struct("<8sIIII")
EXPECTED_ACTION_COUNT = 26143

ROUND_MANIFEST_FORMAT = "sakuradou-round-v2"
SHUFFLED_MANIFEST_FORMAT = "sakuradou-shuffled-v2"
CONFIG_FILES = ("selfplay.cfg", "train.cfg", "gate.cfg")


@dataclass(frozen=True)
class ActionTableFile:
    path: Path
    count: int
    sha256: str
    byte_size: int


def round_name(round_number: int) -> str:
    return f"round-{round_number:04d}"


def round_number_from_name(name: str) -> int | None:
    match = re.fullmatch(r"round-(\d+)", name)
    return int(match.group(1)) if match else None


def round_dir(base: Path, round_number: int) -> Path:
    return Path(base) / round_name(round_number)


def round_seed(base_seed: int, round_number: int, stride: int) -> int:
    value = base_seed + round_number * stride
    if value >= 2**64:
        raise ValueError("round seed exceeds uint64; reduce seed or round count")
    return value


def load_action_table(path: Path) -> ActionTableFile:
    path = Path(path)
    data = path.read_bytes()
    if len(data) < ACTION_TABLE_HEADER.size:
        raise ValueError(f"action table is too short: {path}")
    magic, version, count, width, reserved = ACTION_TABLE_HEADER.unpack_from(data, 0)
    if (
        magic != ACTION_TABLE_MAGIC
        or version != ACTION_TABLE_VERSION
        or width != ACTION_TABLE_WIDTH
        or reserved != 0
        or count == 0
    ):
        raise ValueError(f"unsupported action table header: {path}")
    expected_size = ACTION_TABLE_HEADER.size + count * width
    if len(data) != expected_size:
        raise ValueError(
            f"action table size mismatch: {len(data)} != {expected_size} ({path})"
        )
    return ActionTableFile(
        path=path, count=count, sha256=hashlib.sha256(data).hexdigest(), byte_size=len(data)
    )


def ensure_action_table(root: Path, path: Path, logger: Any = None) -> ActionTableFile:
    """Validate the action table, rebuilding it through the engine if absent."""
    path = Path(path)
    try:
        return load_action_table(path)
    except (OSError, ValueError) as first_error:
        engine = Path(root) / "build" / "cpp" / "sakuradou_engine"
        if not engine.is_file():
            raise RuntimeError(
                f"action table {path} is unusable and engine {engine} is missing; "
                "run scripts/build_cpp.sh first"
            ) from first_error
        ensure_dir(path.parent)
        completed = subprocess.run(
            [str(engine), "action-table", "--output", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        for line in completed.stdout.splitlines():
            if logger is not None:
                logger.info("[action-table] %s", line)
            else:
                print(line)
        if completed.returncode != 0:
            raise RuntimeError(
                f"failed to regenerate action table (exit {completed.returncode})"
            ) from first_error
        return load_action_table(path)


def _validate_shards(
    directory: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    key: str,
    record_bytes: int,
) -> tuple[int, int]:
    shards = manifest.get(key)
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"{manifest_path}: {key} list is empty")
    total_samples = 0
    total_games = 0
    for shard in shards:
        if not isinstance(shard, dict):
            raise ValueError(f"{manifest_path}: malformed {key} entry")
        filename = shard.get("file")
        samples = shard.get("samples")
        games = shard.get("games")
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not isinstance(samples, int)
            or not isinstance(games, int)
            or samples <= 0
            or games <= 0
        ):
            raise ValueError(f"{manifest_path}: malformed {key} entry")
        shard_path = directory / filename
        expected_size = samples * record_bytes
        if not shard_path.is_file() or shard_path.stat().st_size != expected_size:
            raise ValueError(
                f"{shard_path}: expected {expected_size} bytes for {samples} records"
            )
        total_samples += samples
        total_games += games
    return total_samples, total_games


def validate_round_dir(directory: Path, expected_round: int | None = None) -> dict[str, Any]:
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing round manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("format") != ROUND_MANIFEST_FORMAT:
        raise ValueError(f"{manifest_path}: unsupported round manifest")
    round_number = manifest.get("round")
    if not isinstance(round_number, int) or round_number < 1:
        raise ValueError(f"{manifest_path}: invalid round number")
    if expected_round is not None and round_number != expected_round:
        raise ValueError(
            f"{manifest_path}: manifest round {round_number} != expected {expected_round}"
        )
    total_samples, total_games = _validate_shards(
        directory, manifest_path, manifest, "shards", RECORD_BYTES
    )
    bid_samples, bid_games = _validate_shards(
        directory, manifest_path, manifest, "bid_shards", BID_RECORD_BYTES
    )
    if bid_games != total_games:
        raise ValueError(
            f"{manifest_path}: bid shard game count {bid_games} != card games {total_games}"
        )
    if (
        manifest.get("samples") != total_samples
        or manifest.get("games") != total_games
        or manifest.get("bid_samples") != bid_samples
    ):
        raise ValueError(f"{manifest_path}: aggregate counts do not match shards")
    return manifest


def is_valid_round_dir(directory: Path, expected_round: int | None = None) -> bool:
    try:
        validate_round_dir(directory, expected_round)
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def collect_round_shards(
    data_current: Path, rounds: Sequence[int]
) -> tuple[list[np.memmap], int, dict[int, dict[str, Any]]]:
    arrays: list[np.memmap] = []
    manifests: dict[int, dict[str, Any]] = {}
    total = 0
    for round_number in rounds:
        directory = round_dir(data_current, round_number)
        manifest = validate_round_dir(directory, round_number)
        manifests[round_number] = manifest
        for shard in manifest["shards"]:
            path = directory / shard["file"]
            count = int(shard["samples"])
            arrays.append(
                np.memmap(path, dtype=np.uint8, mode="r", shape=(count, RECORD_BYTES))
            )
            total += count
    return arrays, total, manifests


def collect_round_bid_shards(
    data_current: Path, rounds: Sequence[int]
) -> tuple[list[np.memmap], int]:
    arrays: list[np.memmap] = []
    total = 0
    for round_number in rounds:
        directory = round_dir(data_current, round_number)
        manifest = validate_round_dir(directory, round_number)
        for shard in manifest["bid_shards"]:
            path = directory / shard["file"]
            count = int(shard["samples"])
            arrays.append(
                np.memmap(
                    path, dtype=np.uint8, mode="r", shape=(count, BID_RECORD_BYTES)
                )
            )
            total += count
    return arrays, total


def validate_replay_archive(
    directory: Path, expected_round: int | None = None
) -> dict[str, Any]:
    """Validate one permanent replay collection file for a training round."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing replay archive manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("format") != "sakuradou-replays-v2":
        raise ValueError(f"{manifest_path}: unsupported replay archive format")
    round_number = manifest.get("round")
    if not isinstance(round_number, int) or round_number < 1:
        raise ValueError(f"{manifest_path}: invalid replay round")
    if expected_round is not None and round_number != expected_round:
        raise ValueError(f"{manifest_path}: replay round mismatch")
    filename = manifest.get("file")
    games = manifest.get("games")
    lines = manifest.get("lines")
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or not filename.endswith(".jsonl")
        or not isinstance(games, int)
        or not isinstance(lines, int)
        or games <= 0
        or lines != games
    ):
        raise ValueError(f"{manifest_path}: malformed replay collection entry")
    path = directory / filename
    if not path.is_file():
        raise ValueError(f"missing replay collection file: {path}")
    files = {entry.name for entry in directory.iterdir() if entry.is_file()}
    if files != {"manifest.json", filename}:
        raise ValueError(
            f"{directory}: replay archive must contain exactly manifest.json and "
            f"one collection file {filename}; found {sorted(files)}"
        )
    with path.open("rb") as handle:
        line_count = sum(1 for _ in handle)
    if line_count != lines:
        raise ValueError(f"{path}: line count {line_count} != manifest {lines}")
    if manifest.get("games") != line_count:
        raise ValueError(f"{manifest_path}: replay game total mismatch")
    return manifest


def _shuffle_and_write(
    output_dir: Path,
    filename: str,
    records: np.ndarray,
    indices: np.ndarray,
    record_bytes: int,
) -> tuple[Path, str, int]:
    final_path = output_dir / filename
    temporary_path = output_dir / f"{filename}.tmp"
    count = int(len(indices))
    digest = hashlib.sha256()
    try:
        with temporary_path.open("wb") as handle:
            chunk = 262_144
            for start in range(0, count, chunk):
                selected = indices[start : start + chunk]
                block = records[selected].tobytes()
                handle.write(block)
                digest.update(block)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, final_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    if final_path.stat().st_size != count * record_bytes:
        raise RuntimeError(f"shuffled data has an unexpected size: {final_path}")
    return final_path, digest.hexdigest(), count


def prepare_shuffled(
    train_cfg: TrainConfig,
    round_number: int,
    logger: Any,
) -> dict[str, Any]:
    """Build this round's shuffled snapshot from the active sliding window."""
    first_round = max(1, round_number - train_cfg.window_rounds + 1)
    source_rounds = list(range(first_round, round_number + 1))
    missing = [
        round_number_
        for round_number_ in source_rounds
        if not is_valid_round_dir(
            round_dir(train_cfg.data_current, round_number_), round_number_
        )
    ]
    if missing:
        raise FileNotFoundError(
            f"data window is incomplete: missing/invalid raw rounds {missing} "
            f"under {train_cfg.data_current}"
        )

    arrays, total, manifests = collect_round_shards(train_cfg.data_current, source_rounds)
    bid_arrays, total_bids = collect_round_bid_shards(
        train_cfg.data_current, source_rounds
    )
    if total <= 0:
        raise ValueError("data window contains zero samples")
    if total_bids <= 0:
        raise ValueError("data window contains zero bid samples")
    records = np.empty((total, RECORD_BYTES), dtype=np.uint8)
    offset = 0
    for array in arrays:
        end = offset + array.shape[0]
        records[offset:end] = array
        offset = end
    bid_records = np.empty((total_bids, BID_RECORD_BYTES), dtype=np.uint8)
    offset = 0
    for array in bid_arrays:
        end = offset + array.shape[0]
        bid_records[offset:end] = array
        offset = end

    seed = train_cfg.shuffle_seed + round_number
    rng = np.random.default_rng(seed)
    if train_cfg.max_samples > 0 and total > train_cfg.max_samples:
        indices = rng.choice(total, size=train_cfg.max_samples, replace=False)
    else:
        indices = rng.permutation(total)
    output_samples = int(len(indices))
    bid_indices = rng.permutation(total_bids)
    output_bids = int(len(bid_indices))

    output_dir = round_dir(train_cfg.data_shuffled, round_number)
    ensure_dir(output_dir)
    train_file = "train.sds"
    _, card_sha256, output_samples = _shuffle_and_write(
        output_dir, train_file, records, indices, RECORD_BYTES
    )
    bid_train_file = "train.bds"
    _, bid_sha256, output_bids = _shuffle_and_write(
        output_dir, bid_train_file, bid_records, bid_indices, BID_RECORD_BYTES
    )

    manifest = {
        "format": SHUFFLED_MANIFEST_FORMAT,
        "round": round_number,
        "source_rounds": source_rounds,
        "source_samples": {
            str(number): int(manifest["samples"])
            for number, manifest in manifests.items()
        },
        "source_bid_samples": {
            str(number): int(manifest["bid_samples"])
            for number, manifest in manifests.items()
        },
        "total_source_samples": total,
        "total_source_bid_samples": total_bids,
        "samples": output_samples,
        "bid_samples": output_bids,
        "max_samples": train_cfg.max_samples,
        "seed": seed,
        "train_file": train_file,
        "bid_train_file": bid_train_file,
        "sha256": card_sha256,
        "bid_sha256": bid_sha256,
        "record_bytes": RECORD_BYTES,
        "bid_record_bytes": BID_RECORD_BYTES,
        "created_at": now_iso(),
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    logger.info(
        "shuffled | round=%s | sources=%s | card_samples=%d | bid_samples=%d | "
        "total_source_samples=%d | total_source_bid_samples=%d | seed=%d | "
        "card_sha256=%s | bid_sha256=%s",
        round_name(round_number),
        source_rounds,
        output_samples,
        output_bids,
        total,
        total_bids,
        seed,
        manifest["sha256"][:16],
        manifest["bid_sha256"][:16],
    )
    return manifest


def prune_data_window(
    train_cfg: TrainConfig, round_number: int, logger: Any
) -> dict[str, list[int]]:
    """Keep only the configured trailing rounds in raw and shuffled directories."""
    minimum_kept_round = round_number - train_cfg.window_rounds + 1
    removed_raw: list[int] = []
    removed_shuffled: list[int] = []
    if train_cfg.data_current.is_dir():
        for child in sorted(train_cfg.data_current.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            number = round_number_from_name(child.name)
            if number is not None and number < minimum_kept_round:
                safe_rmtree(child, train_cfg.data_current)
                removed_raw.append(number)
    minimum_shuffled_round = round_number - train_cfg.shuffled_rounds + 1
    if train_cfg.data_shuffled.is_dir():
        for child in sorted(train_cfg.data_shuffled.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            number = round_number_from_name(child.name)
            if number is not None and number < minimum_shuffled_round:
                safe_rmtree(child, train_cfg.data_shuffled)
                removed_shuffled.append(number)
    for number in removed_raw:
        logger.info("window | evicted raw data %s", round_name(number))
    for number in removed_shuffled:
        logger.info("window | evicted shuffled data %s", round_name(number))
    logger.info(
        "window | round=%s | raw_rounds_kept=[%d..%d] | shuffled_rounds_kept=[%d..%d]",
        round_name(round_number),
        max(1, minimum_kept_round),
        round_number,
        max(1, minimum_shuffled_round),
        round_number,
    )
    return {"raw": removed_raw, "shuffled": removed_shuffled}


def create_config_snapshot(config_dir: Path, snapshot_dir: Path) -> None:
    """Atomically copy the three master cfgs for one round."""
    config_dir = Path(config_dir)
    snapshot_dir = Path(snapshot_dir)
    if snapshot_dir.exists():
        raise FileExistsError(f"config snapshot already exists: {snapshot_dir}")
    ensure_dir(snapshot_dir.parent)
    temporary = snapshot_dir.parent / f".{snapshot_dir.name}.tmp"
    safe_rmtree(temporary, snapshot_dir.parent)
    temporary.mkdir(parents=True)
    try:
        for name in CONFIG_FILES:
            source = config_dir / name
            if not source.is_file():
                raise FileNotFoundError(f"missing master config: {source}")
            shutil.copy2(source, temporary / name)
        os.replace(temporary, snapshot_dir)
    except BaseException:
        safe_rmtree(temporary, snapshot_dir.parent)
        raise


def gate_result_path(gate_cfg: GateConfig, round_number: int) -> Path:
    return Path(gate_cfg.logs) / f"{round_name(round_number)}.json"
