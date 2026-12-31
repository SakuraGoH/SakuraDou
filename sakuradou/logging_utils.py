"""Timestamped stage loggers. Every emitted line starts with a local timestamp."""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

SELFPLAY_PROGRESS_INTERVAL = 100


def format_selfplay_progress(completed: int, total: int) -> str:
    return f"已完成局数 {completed}/{total}"


def format_gate_progress(completed: int, total: int, candidate_win: bool) -> str:
    winner = "测试权重" if candidate_win else "最佳权重"
    return f"已完成局数 {completed}/{total} | 本轮胜者权重: {winner}"


def format_gate_score(
    candidate_wins: int, games: int, threshold: float, passed: bool
) -> str:
    best_wins = games - candidate_wins
    candidate_rate = candidate_wins / games
    best_rate = best_wins / games
    result = "PASS" if passed else "REJECT"
    return (
        f"所有对局完成 | 比分 测试权重 {candidate_wins} : {best_wins} 最佳权重 | "
        f"测试权重胜率 {candidate_rate:.2%} ({candidate_wins}/{games}) | "
        f"最佳权重胜率 {best_rate:.2%} ({best_wins}/{games}) | "
        f"阈值 {threshold:.2%} | 结果 {result}"
    )


def setup_logger(
    stage: str,
    log_file: Path | None = None,
    *,
    append: bool = True,
    level: int = logging.INFO,
) -> logging.Logger:
    logger = logging.getLogger(stage)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            log_file, mode="a" if append else "w", encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def log_exception(logger: logging.Logger, prefix: str = "unhandled error") -> None:
    for line in traceback.format_exc().rstrip().splitlines():
        logger.error("%s | %s", prefix, line)
