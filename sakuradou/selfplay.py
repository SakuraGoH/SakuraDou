"""Self-play stage: launch C++ search workers and assemble one raw data round."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from .checkpoint import read_bundle_manifest
from .config import SelfplayConfig
from .logging_utils import (
    SELFPLAY_PROGRESS_INTERVAL,
    format_selfplay_progress,
    log_exception,
    setup_logger,
)
from .process import WorkerSpec, run_workers, worker_environment
from .storage import (
    ROUND_MANIFEST_FORMAT,
    is_valid_round_dir,
    load_action_table,
    round_dir,
    round_name,
    round_seed,
    validate_round_dir,
    validate_replay_archive,
)
from .utils import atomic_write_json, ensure_dir, now_iso, read_json, safe_rmtree


def _engine(root: Path) -> Path:
    engine = Path(root) / "build" / "cpp" / "sakuradou_engine"
    if not engine.is_file():
        raise FileNotFoundError(
            f"C++ engine not found at {engine}; run scripts/build_cpp.sh first"
        )
    return engine


def _worker_split(total: int, workers: int) -> list[tuple[int, int]]:
    base, extra = divmod(total, workers)
    result: list[tuple[int, int]] = []
    offset = 0
    for worker in range(workers):
        count = base + (1 if worker < extra else 0)
        result.append((offset, count))
        offset += count
    return result


def run_selfplay(cfg: SelfplayConfig, round_number: int, root: Path) -> dict[str, Any]:
    logger = setup_logger(
        "selfplay",
        cfg.logs / f"{round_name(round_number)}.log",
        append=True,
    )
    staging: Path | None = None
    final_dir = round_dir(cfg.data_current, round_number)
    try:
        engine = _engine(root)
        action_table = load_action_table(cfg.action_table)
        read_bundle_manifest(cfg.best_weights, action_table.count)
        if is_valid_round_dir(final_dir, round_number):
            logger.info("already complete, skipping self-play | %s", final_dir)
            return validate_round_dir(final_dir, round_number)

        ensure_dir(cfg.data_current)
        staging = cfg.data_current / f".staging-{round_name(round_number)}"
        safe_rmtree(staging, cfg.data_current)
        staging.mkdir(parents=True)

        # Create the one shared replay collection for this training round now,
        # so workers can stream completed game lines to it while they run.
        ensure_dir(cfg.replays_dir)
        replay_final = round_dir(cfg.replays_dir, round_number)
        if replay_final.exists():
            safe_rmtree(replay_final, cfg.replays_dir)
        ensure_dir(replay_final)
        replay_file = replay_final / "replays.jsonl"
        replay_file.write_bytes(b"")

        round_seed_value = round_seed(cfg.seed, round_number, cfg.seed_stride)
        if round_number >= 2**32:
            raise ValueError("round number is too large for 64-bit game ids")
        logger.info(
            "starting self-play | round=%s | games=%d | workers=%d | "
            "games_per_shard=%d | best=%s | search=%s | bidding=%s",
            round_name(round_number),
            cfg.games_per_round,
            cfg.workers,
            cfg.games_per_shard,
            cfg.best_weights,
            cfg.search.__dict__,
            cfg.bidding.__dict__,
        )

        specs: list[WorkerSpec] = []
        for worker_index, (offset, count) in enumerate(
            _worker_split(cfg.games_per_round, cfg.workers)
        ):
            label = f"selfplay-{worker_index:02d}"
            prefix = f"worker-{worker_index:02d}"
            game_id_base = (round_number << 32) + offset
            specs.append(
                WorkerSpec(
                    label=label,
                    argv=[
                        str(engine),
                        "selfplay",
                        "--weights",
                        str(cfg.best_weights / "inference"),
                        "--out",
                        str(staging),
                        "--replay-file",
                        str(replay_file),
                        "--games",
                        str(count),
                        "--seed-base",
                        str(round_seed_value + offset),
                        "--game-id-base",
                        str(game_id_base),
                        "--shard-prefix",
                        prefix,
                        "--round-number",
                        str(round_number),
                        "--games-per-shard",
                        str(cfg.games_per_shard),
                        "--action-table",
                        str(cfg.action_table),
                        "--depth",
                        str(cfg.search.depth),
                        "--top-k",
                        str(cfg.search.top_k),
                        "--search-weight",
                        repr(cfg.search.search_weight),
                        "--epsilon",
                        repr(cfg.search.epsilon),
                        "--mode",
                        cfg.bidding.mode,
                        "--bid-epsilon",
                        repr(cfg.bidding.epsilon),
                        "--threads",
                        str(cfg.threads_per_worker),
                    ],
                )
            )
        progress_lock = threading.Lock()
        completed_games = 0

        def on_line(label: str, line: str) -> bool:
            nonlocal completed_games
            if line.startswith("GAME "):
                with progress_lock:
                    completed_games += 1
                    completed = completed_games
                if completed % SELFPLAY_PROGRESS_INTERVAL == 0:
                    logger.info(
                        "%s", format_selfplay_progress(completed, cfg.games_per_round)
                    )
                return False
            if line.startswith("SUMMARY "):
                return False
            return True

        run_workers(
            specs,
            worker_environment(cfg.threads_per_worker),
            logger,
            on_line=on_line,
        )

        shards: list[dict[str, Any]] = []
        bid_shards: list[dict[str, Any]] = []
        samples_total = 0
        bid_samples_total = 0
        games_total = 0
        bid_games_total = 0
        sidecars = sorted(staging.glob("*.json"))
        for sidecar in sidecars:
            metadata = read_json(sidecar)
            sidecar_format = metadata.get("format")
            if sidecar_format not in {"sds-v1", "bds-v1"}:
                raise ValueError(f"unexpected shard sidecar format: {sidecar}")
            expected_record_bytes = 96 if sidecar_format == "sds-v1" else 64
            if metadata.get("record_bytes") != expected_record_bytes:
                raise ValueError(f"unexpected record size in {sidecar}")
            filename = metadata.get("shard_file")
            shard_samples = metadata.get("num_samples")
            shard_games = metadata.get("num_games")
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or not isinstance(shard_samples, int)
                or not isinstance(shard_games, int)
                or shard_samples <= 0
                or shard_games <= 0
            ):
                raise ValueError(f"malformed shard sidecar: {sidecar}")
            data_path = staging / filename
            expected_size = shard_samples * expected_record_bytes
            if not data_path.is_file() or data_path.stat().st_size != expected_size:
                raise ValueError(
                    f"shard {data_path} has wrong size; expected {expected_size} bytes"
                )
            entry = {"file": filename, "samples": shard_samples, "games": shard_games}
            if sidecar_format == "sds-v1":
                shards.append(entry)
                samples_total += shard_samples
                games_total += shard_games
            else:
                if metadata.get("bidding_mode") != cfg.bidding.mode:
                    raise ValueError(
                        f"bid sidecar mode mismatch in {sidecar}: "
                        f"{metadata.get('bidding_mode')} != {cfg.bidding.mode}"
                    )
                bid_shards.append(entry)
                bid_samples_total += shard_samples
                bid_games_total += shard_games
        if not sidecars:
            raise RuntimeError("self-play produced no shards")
        if not shards or not bid_shards:
            raise RuntimeError("self-play must produce card and bid shards")
        if games_total != cfg.games_per_round:
            raise RuntimeError(
                f"self-play game count mismatch: {games_total} != {cfg.games_per_round}"
            )
        if samples_total <= 0:
            raise RuntimeError("self-play produced no decision records")
        if bid_games_total != cfg.games_per_round:
            raise RuntimeError(
                f"self-play bid game count mismatch: {bid_games_total} "
                f"!= {cfg.games_per_round}"
            )
        if bid_samples_total <= 0:
            raise RuntimeError("self-play produced no bidding records")

        # The shared streaming replay file is now complete. Add its manifest so
        # readers can treat the collection as finished; do not finalize the raw
        # training-data round until every line and every data shard is verified.
        with replay_file.open("rb") as handle:
            replay_lines = sum(1 for _ in handle)
        if replay_lines != cfg.games_per_round:
            raise RuntimeError(
                f"streamed replay line count {replay_lines} != {cfg.games_per_round}"
            )
        replay_manifest = {
            "format": "sakuradou-replays-v2",
            "round": round_number,
            "games": replay_lines,
            "file": "replays.jsonl",
            "lines": replay_lines,
            "workers": cfg.workers,
            "streamed": True,
            "bidding_mode": cfg.bidding.mode,
            "created_at": now_iso(),
        }
        atomic_write_json(replay_final / "manifest.json", replay_manifest)
        validate_replay_archive(replay_final, round_number)

        manifest = {
            "format": ROUND_MANIFEST_FORMAT,
            "round": round_number,
            "games": games_total,
            "samples": samples_total,
            "bid_samples": bid_samples_total,
            "decision_samples_per_game": samples_total / games_total,
            "bid_samples_per_game": bid_samples_total / games_total,
            "workers": cfg.workers,
            "shards": shards,
            "bid_shards": bid_shards,
            "replay_archive": str(replay_final),
            "replay_games": replay_lines,
            "search": cfg.search.__dict__,
            "bidding_mode": cfg.bidding.mode,
            "seed_base": round_seed_value,
            "seed_stride": cfg.seed_stride,
            "best_bundle_round": read_bundle_manifest(
                cfg.best_weights, action_table.count
            )["round"],
            "action_table_sha256": action_table.sha256,
            "created_at": now_iso(),
        }
        atomic_write_json(staging / "manifest.json", manifest)
        validate_round_dir(staging, round_number)

        # The final directory is either absent or an incomplete leftover (a valid
        # one was handled above). Replace it only after the staging round is whole.
        if final_dir.exists():
            safe_rmtree(final_dir, cfg.data_current)
        os.replace(staging, final_dir)
        staging = None
        logger.info(
            "self-play complete | round=%s | games=%d | samples=%d | bid_samples=%d | "
            "shards=%d | replay_games=%d | data=%s | replays=%s",
            round_name(round_number),
            games_total,
            samples_total,
            bid_samples_total,
            len(shards),
            replay_lines,
            final_dir,
            replay_final,
        )
        return manifest
    except BaseException:
        log_exception(logger, prefix="self-play failed")
        if staging is not None and staging.exists():
            try:
                safe_rmtree(staging, cfg.data_current)
            except Exception:
                pass
        raise
