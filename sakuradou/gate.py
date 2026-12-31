"""Gate stage: candidate vs current best, with seat-balanced paired deals."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

from .checkpoint import read_bundle_manifest
from .config import GateConfig
from .logging_utils import (
    format_gate_progress,
    format_gate_score,
    log_exception,
    setup_logger,
)
from .process import WorkerSpec, run_workers, worker_environment
from .storage import (
    gate_result_path,
    load_action_table,
    round_dir,
    round_name,
    round_seed,
)
from .utils import atomic_write_json, ensure_dir, now_iso, safe_rmtree


def _engine(root: Path) -> Path:
    engine = Path(root) / "build" / "cpp" / "sakuradou_engine"
    if not engine.is_file():
        raise FileNotFoundError(
            f"C++ engine not found at {engine}; run scripts/build_cpp.sh first"
        )
    return engine


def recover_best_weights(cfg: GateConfig, logger: logging.Logger) -> None:
    """Repair the only interruption window in atomic best-weight promotion."""
    best = Path(cfg.best_weights)
    old = best.parent / ".old"
    if not best.exists() and old.exists():
        logger.warning("recovering previous best weights from %s", old)
        os.replace(old, best)
    elif best.exists() and old.exists():
        logger.warning("removing stale previous-best directory %s", old)
        safe_rmtree(old, best.parent)


def _split(total: int, workers: int) -> list[tuple[int, int]]:
    base, extra = divmod(total, workers)
    result: list[tuple[int, int]] = []
    offset = 0
    for worker in range(workers):
        count = base + (1 if worker < extra else 0)
        result.append((offset, count))
        offset += count
    return result


def run_gate(cfg: GateConfig, round_number: int, root: Path) -> dict[str, Any]:
    logger = setup_logger(
        "gate", cfg.logs / f"{round_name(round_number)}.log", append=True
    )
    try:
        engine = _engine(root)
        action_table = load_action_table(cfg.action_table)
        best_manifest = read_bundle_manifest(cfg.best_weights, action_table.count)
        candidate_manifest = read_bundle_manifest(cfg.test_weights, action_table.count)
        blocks = cfg.games // 3
        seed_base = round_seed(cfg.seed, round_number, cfg.seed_stride)
        logger.info(
            "starting gate | round=%s | games=%d (%d paired deals x 3 seats) | "
            "candidate_bundle_round=%s | best_bundle_round=%s | "
            "threshold=%.6f | search=%s | bidding=%s",
            round_name(round_number),
            cfg.games,
            blocks,
            candidate_manifest["round"],
            best_manifest["round"],
            cfg.win_threshold,
            cfg.search.__dict__,
            cfg.bidding.__dict__,
        )

        specs: list[WorkerSpec] = []
        for worker_index, (block_start, block_count) in enumerate(
            _split(blocks, cfg.workers)
        ):
            specs.append(
                WorkerSpec(
                    label=f"gate-{worker_index:02d}",
                    argv=[
                        str(engine),
                        "gate",
                        "--best",
                        str(cfg.best_weights / "inference"),
                        "--candidate",
                        str(cfg.test_weights / "inference"),
                        "--games",
                        str(block_count * 3),
                        "--seed-base",
                        str(seed_base + block_start),
                        "--block-start",
                        str(block_start),
                        "--action-table",
                        str(cfg.action_table),
                        "--depth",
                        str(cfg.search.depth),
                        "--top-k",
                        str(cfg.search.top_k),
                        "--search-weight",
                        repr(cfg.search.search_weight),
                        "--mode",
                        cfg.bidding.mode,
                        "--bid-epsilon",
                        repr(cfg.bidding.epsilon),
                        "--threads",
                        str(cfg.threads_per_worker),
                    ],
                )
            )

        stats_lock = threading.Lock()
        stats: dict[str, Any] = {
            "games": 0,
            "wins": 0,
            "seat_games": [0, 0, 0],
            "seat_wins": [0, 0, 0],
        }

        def on_line(label: str, line: str) -> bool:
            nonlocal stats
            if not line.startswith("GAME "):
                return False if line.startswith("SUMMARY ") else True
            payload = json.loads(line[5:])
            seat = payload.get("candidate_seat")
            win = payload.get("candidate_win")
            if seat not in (0, 1, 2) or not isinstance(win, bool):
                raise ValueError(f"invalid gate GAME payload from {label}")
            with stats_lock:
                stats["games"] += 1
                stats["seat_games"][seat] += 1
                if win:
                    stats["wins"] += 1
                    stats["seat_wins"][seat] += 1
                logger.info(
                    "%s",
                    format_gate_progress(stats["games"], cfg.games, win),
                )
            return False

        run_workers(
            specs,
            worker_environment(cfg.threads_per_worker),
            logger,
            on_line=on_line,
        )
        with stats_lock:
            games = int(stats["games"])
            wins = int(stats["wins"])
            seat_games = list(stats["seat_games"])
            seat_wins = list(stats["seat_wins"])
        if games != cfg.games:
            raise RuntimeError(f"gate game count mismatch: {games} != {cfg.games}")
        if seat_games != [blocks, blocks, blocks]:
            raise RuntimeError(
                f"gate seat balancing mismatch: {seat_games} vs {[blocks, blocks, blocks]}"
            )
        if wins != sum(seat_wins):
            raise RuntimeError("gate win aggregation mismatch")

        win_rate = wins / games
        passed = win_rate >= cfg.win_threshold - 1e-12
        seat_rates = [seat_wins[i] / seat_games[i] for i in range(3)]
        result = {
            "format": "sakuradou-gate-v2",
            "round": round_number,
            "games": games,
            "candidate_wins": wins,
            "candidate_win_rate": win_rate,
            "threshold": cfg.win_threshold,
            "passed": passed,
            "seat_names": ["seat0", "seat1", "seat2"],
            "seat_games": seat_games,
            "seat_wins": seat_wins,
            "seat_win_rates": seat_rates,
            "bidding_mode": cfg.bidding.mode,
            "search": {
                "depth": cfg.search.depth,
                "top_k": cfg.search.top_k,
                "search_weight": cfg.search.search_weight,
                "epsilon": 0.0,
            },
            "seed_base": seed_base,
            "best_bundle_round": best_manifest["round"],
            "candidate_bundle_round": candidate_manifest["round"],
            "action_table_sha256": action_table.sha256,
            "created_at": now_iso(),
        }
        # This JSON is also the recovery marker that lets a restarted cycle know
        # the gate already completed before routing the test weights.
        atomic_write_json(gate_result_path(cfg, round_number), result)
        logger.info("%s", format_gate_score(wins, games, cfg.win_threshold, passed))
        return result
    except BaseException:
        log_exception(logger, prefix="gate failed")
        raise


def route_after_gate(
    cfg: GateConfig,
    round_number: int,
    result: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """Promote an accepted candidate or move a rejected candidate aside."""
    best = Path(cfg.best_weights)
    pending = Path(cfg.test_weights)
    recover_best_weights(cfg, logger)
    if not pending.exists():
        raise FileNotFoundError(f"test weights missing during routing: {pending}")
    if result.get("round") != round_number:
        raise ValueError("gate result belongs to a different round")
    if bool(result.get("passed")):
        if not best.exists():
            raise FileNotFoundError(f"current best weights missing: {best}")
        old = best.parent / ".old"
        if old.exists():
            raise FileExistsError(f"stale previous-best directory exists: {old}")
        os.replace(best, old)
        try:
            os.replace(pending, best)
        except BaseException:
            if not best.exists() and old.exists():
                os.replace(old, best)
            raise
        if old.exists():
            safe_rmtree(old, best.parent)
        logger.info(
            "weights promoted | round=%s | best=%s | test weights cleared",
            round_name(round_number),
            best,
        )
    else:
        rejected_root = Path(cfg.rejected_weights)
        ensure_dir(rejected_root)
        target = round_dir(rejected_root, round_number)
        if target.exists():
            raise FileExistsError(f"rejected weights directory already exists: {target}")
        os.replace(pending, target)
        logger.info(
            "weights rejected | round=%s | archived=%s | best unchanged=%s",
            round_name(round_number),
            target,
            best,
        )
