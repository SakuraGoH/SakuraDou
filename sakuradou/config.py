"""Strict INI-style .cfg loading for the three per-round master configs.

All paths inside a cfg are resolved relative to the project root (not relative
to the cfg file). Unknown sections or keys are errors, so a typo cannot silently
disable a safety or windowing option.
"""

from __future__ import annotations

import configparser
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a cfg file is missing, malformed, or inconsistent."""


@dataclass(frozen=True)
class ModelConfig:
    d_model: int
    nhead: int
    layers: int
    dim_feedforward: int
    dropout: float


@dataclass(frozen=True)
class SearchConfig:
    depth: int
    top_k: int
    search_weight: float
    epsilon: float = 0.0


@dataclass(frozen=True)
class BiddingConfig:
    mode: str  # "call_rob" (Happy Dou Dizhu) or "bid_score" (JJ-style)
    epsilon: float = 0.0


@dataclass(frozen=True)
class BidTrainConfig:
    epochs: int
    batch_size: int
    max_steps: int
    learning_rate: float
    min_lr_ratio: float
    warmup_steps: int
    log_interval: int


@dataclass(frozen=True)
class SelfplayConfig:
    best_weights: Path
    data_current: Path
    replays_dir: Path
    logs: Path
    action_table: Path
    games_per_round: int
    workers: int
    games_per_shard: int
    seed: int
    seed_stride: int
    threads_per_worker: int
    search: SearchConfig
    bidding: BiddingConfig


@dataclass(frozen=True)
class TrainConfig:
    best_weights: Path
    test_weights: Path
    ckpt_dir: Path
    data_current: Path
    data_shuffled: Path
    logs: Path
    state: Path
    cycle_logs: Path
    action_table: Path
    window_rounds: int
    shuffled_rounds: int
    max_samples: int
    shuffle_seed: int
    model: ModelConfig
    seed: int
    device: str
    batch_size: int
    epochs: int
    max_steps: int
    grad_accum_steps: int
    learning_rate: float
    min_lr_ratio: float
    warmup_steps: int
    weight_decay: float
    grad_clip_norm: float
    value_loss_coef: float
    prob_loss_coef: float
    huber_beta: float
    amp: bool
    amp_dtype: str
    num_workers: int
    pin_memory: bool
    log_interval: int
    bid_train: BidTrainConfig


@dataclass(frozen=True)
class GateConfig:
    best_weights: Path
    test_weights: Path
    rejected_weights: Path
    logs: Path
    action_table: Path
    games: int
    workers: int
    threads_per_worker: int
    seed: int
    seed_stride: int
    win_threshold: float
    search: SearchConfig
    bidding: BiddingConfig


@dataclass(frozen=True)
class StageConfigs:
    selfplay: SelfplayConfig
    train: TrainConfig
    gate: GateConfig


SELFPLAY_SECTIONS = {
    "meta": {"name", "version"},
    "paths": {"best_weights", "data_current", "replays", "logs", "action_table"},
    "selfplay": {
        "games_per_round",
        "workers",
        "games_per_shard",
        "seed",
        "seed_stride",
        "threads_per_worker",
    },
    "search": {"depth", "top_k", "search_weight", "epsilon"},
    "bidding": {"mode", "epsilon"},
}

TRAIN_SECTIONS = {
    "meta": {"name", "version"},
    "paths": {
        "best_weights",
        "test_weights",
        "ckpt",
        "data_current",
        "data_shuffled",
        "logs",
        "state",
        "cycle_logs",
        "action_table",
    },
    "data_window": {"rounds", "shuffled_rounds", "max_samples", "shuffle_seed"},
    "model": {"d_model", "nhead", "layers", "dim_feedforward", "dropout"},
    "train": {
        "seed",
        "device",
        "batch_size",
        "epochs",
        "max_steps",
        "grad_accum_steps",
        "learning_rate",
        "min_lr_ratio",
        "warmup_steps",
        "weight_decay",
        "grad_clip_norm",
        "value_loss_coef",
        "prob_loss_coef",
        "huber_beta",
        "amp",
        "amp_dtype",
        "num_workers",
        "pin_memory",
        "log_interval",
    },
    "bid_train": {
        "epochs",
        "batch_size",
        "max_steps",
        "learning_rate",
        "min_lr_ratio",
        "warmup_steps",
        "log_interval",
    },
}

GATE_SECTIONS = {
    "meta": {"name", "version"},
    "paths": {
        "best_weights",
        "test_weights",
        "rejected_weights",
        "logs",
        "action_table",
    },
    "gate": {
        "games",
        "workers",
        "threads_per_worker",
        "seed",
        "seed_stride",
        "win_threshold",
    },
    "search": {"depth", "top_k", "search_weight"},
    "bidding": {"mode", "epsilon"},
}


def _read_cfg(path: Path) -> configparser.ConfigParser:
    if not path.is_file():
        raise ConfigError(f"missing config file: {path}")
    parser = configparser.ConfigParser(
        interpolation=None,
        delimiters=("=",),
        comment_prefixes=("#", ";"),
        inline_comment_prefixes=("#", ";"),
        strict=True,
        empty_lines_in_values=False,
    )
    try:
        with path.open("r", encoding="utf-8") as handle:
            parser.read_file(handle, source=str(path))
    except (configparser.Error, UnicodeError) as error:
        raise ConfigError(f"cannot parse {path}: {error}") from error
    return parser


def _validate_sections(
    parser: configparser.ConfigParser,
    expected: dict[str, set[str]],
    path: Path,
) -> None:
    if parser.defaults():
        raise ConfigError(f"{path}: [DEFAULT] section is not supported")
    actual_sections = set(parser.sections())
    expected_sections = set(expected)
    if actual_sections != expected_sections:
        missing = sorted(expected_sections - actual_sections)
        extra = sorted(actual_sections - expected_sections)
        raise ConfigError(
            f"{path}: section mismatch (missing={missing}, unexpected={extra})"
        )
    for section, expected_keys in expected.items():
        actual_keys = set(parser.options(section))
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ConfigError(
                f"{path} [{section}]: key mismatch "
                f"(missing={missing}, unexpected={extra})"
            )


def _string(parser: configparser.ConfigParser, section: str, key: str) -> str:
    value = parser.get(section, key).strip()
    if not value:
        raise ConfigError(f"[{section}] {key} must not be empty")
    return value


def _int(
    parser: configparser.ConfigParser,
    section: str,
    key: str,
    minimum: int,
    maximum: int,
) -> int:
    raw = _string(parser, section, key)
    try:
        value = int(raw, 10)
    except ValueError as error:
        raise ConfigError(f"[{section}] {key} must be an integer, got {raw!r}") from error
    if value < minimum or value > maximum:
        raise ConfigError(
            f"[{section}] {key} must be in [{minimum}, {maximum}], got {value}"
        )
    return value


def _float(
    parser: configparser.ConfigParser,
    section: str,
    key: str,
    minimum: float,
    maximum: float,
    *,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
) -> float:
    raw = _string(parser, section, key)
    try:
        value = float(raw)
    except ValueError as error:
        raise ConfigError(f"[{section}] {key} must be a number, got {raw!r}") from error
    if not math.isfinite(value):
        raise ConfigError(f"[{section}] {key} must be finite")
    too_small = value < minimum if minimum_inclusive else value <= minimum
    too_large = value > maximum if maximum_inclusive else value >= maximum
    if too_small or too_large:
        raise ConfigError(
            f"[{section}] {key} is outside its allowed range: {value}"
        )
    return value


def _bool(parser: configparser.ConfigParser, section: str, key: str) -> bool:
    raw = _string(parser, section, key)
    try:
        return parser.getboolean(section, key)
    except ValueError as error:
        raise ConfigError(f"[{section}] {key} must be true or false, got {raw!r}") from error


def _path(
    parser: configparser.ConfigParser,
    section: str,
    key: str,
    project_root: Path,
) -> Path:
    raw = _string(parser, section, key)
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return candidate.resolve(strict=False)


def _meta(parser: configparser.ConfigParser, expected_name: str) -> None:
    if _string(parser, "meta", "name") != expected_name:
        raise ConfigError(f"[meta] name must be {expected_name!r}")
    if _int(parser, "meta", "version", 1, 1) != 1:
        raise ConfigError("[meta] version must be 1")


def _search(
    parser: configparser.ConfigParser,
    *,
    with_epsilon: bool,
) -> SearchConfig:
    depth = _int(parser, "search", "depth", 0, 6)
    top_k = _int(parser, "search", "top_k", 1, 64)
    weight = _float(parser, "search", "search_weight", 0.0, 1.0)
    epsilon = _float(parser, "search", "epsilon", 0.0, 1.0) if with_epsilon else 0.0
    return SearchConfig(depth=depth, top_k=top_k, search_weight=weight, epsilon=epsilon)


def _bidding(parser: configparser.ConfigParser) -> BiddingConfig:
    mode = _string(parser, "bidding", "mode")
    if mode not in {"call_rob", "bid_score"}:
        raise ConfigError("[bidding] mode must be 'call_rob' or 'bid_score'")
    epsilon = _float(parser, "bidding", "epsilon", 0.0, 1.0)
    return BiddingConfig(mode=mode, epsilon=epsilon)


def load_selfplay_config(config_dir: Path, project_root: Path) -> SelfplayConfig:
    path = config_dir / "selfplay.cfg"
    parser = _read_cfg(path)
    _validate_sections(parser, SELFPLAY_SECTIONS, path)
    _meta(parser, "selfplay")
    games = _int(parser, "selfplay", "games_per_round", 1, 100_000_000)
    workers = _int(parser, "selfplay", "workers", 1, 256)
    per_shard = _int(parser, "selfplay", "games_per_shard", 1, 1_000_000)
    if workers > games:
        raise ConfigError("[selfplay] workers cannot exceed games_per_round")
    if per_shard > games:
        raise ConfigError("[selfplay] games_per_shard cannot exceed games_per_round")
    minimum_games_per_worker = games // workers
    if per_shard > minimum_games_per_worker:
        raise ConfigError(
            "[selfplay] games_per_shard must be <= floor(games_per_round / workers) "
            f"({minimum_games_per_worker}); otherwise a worker would receive fewer "
            "games than one shard"
        )
    seed = _int(parser, "selfplay", "seed", 0, 2**63 - 1)
    stride = _int(parser, "selfplay", "seed_stride", 0, 2**63 - 1)
    if stride < games:
        raise ConfigError(
            "[selfplay] seed_stride must be >= games_per_round to avoid overlapping "
            "deals between consecutive rounds"
        )
    return SelfplayConfig(
        best_weights=_path(parser, "paths", "best_weights", project_root),
        data_current=_path(parser, "paths", "data_current", project_root),
        replays_dir=_path(parser, "paths", "replays", project_root),
        logs=_path(parser, "paths", "logs", project_root),
        action_table=_path(parser, "paths", "action_table", project_root),
        games_per_round=games,
        workers=workers,
        games_per_shard=per_shard,
        seed=seed,
        seed_stride=stride,
        threads_per_worker=_int(parser, "selfplay", "threads_per_worker", 1, 128),
        search=_search(parser, with_epsilon=True),
        bidding=_bidding(parser),
    )


def load_train_config(config_dir: Path, project_root: Path) -> TrainConfig:
    path = config_dir / "train.cfg"
    parser = _read_cfg(path)
    _validate_sections(parser, TRAIN_SECTIONS, path)
    _meta(parser, "train")
    model = ModelConfig(
        d_model=_int(parser, "model", "d_model", 8, 4096),
        nhead=_int(parser, "model", "nhead", 1, 128),
        layers=_int(parser, "model", "layers", 1, 32),
        dim_feedforward=_int(parser, "model", "dim_feedforward", 8, 16384),
        dropout=_float(
            parser, "model", "dropout", 0.0, 1.0, maximum_inclusive=False
        ),
    )
    if model.d_model % model.nhead != 0:
        raise ConfigError("[model] d_model must be divisible by nhead")
    device = _string(parser, "train", "device")
    if device not in {"cuda", "cpu"}:
        raise ConfigError("[train] device must be 'cuda' or 'cpu'")
    amp_dtype = _string(parser, "train", "amp_dtype")
    if amp_dtype != "bfloat16":
        raise ConfigError("[train] amp_dtype must be 'bfloat16'")
    max_samples = _int(parser, "data_window", "max_samples", 0, 2**31 - 1)
    window_rounds = _int(parser, "data_window", "rounds", 1, 10000)
    shuffled_rounds = _int(parser, "data_window", "shuffled_rounds", 1, 10000)
    return TrainConfig(
        best_weights=_path(parser, "paths", "best_weights", project_root),
        test_weights=_path(parser, "paths", "test_weights", project_root),
        ckpt_dir=_path(parser, "paths", "ckpt", project_root),
        data_current=_path(parser, "paths", "data_current", project_root),
        data_shuffled=_path(parser, "paths", "data_shuffled", project_root),
        logs=_path(parser, "paths", "logs", project_root),
        state=_path(parser, "paths", "state", project_root),
        cycle_logs=_path(parser, "paths", "cycle_logs", project_root),
        action_table=_path(parser, "paths", "action_table", project_root),
        window_rounds=window_rounds,
        shuffled_rounds=shuffled_rounds,
        max_samples=max_samples,
        shuffle_seed=_int(parser, "data_window", "shuffle_seed", 0, 2**63 - 1),
        model=model,
        seed=_int(parser, "train", "seed", 0, 2**63 - 1),
        device=device,
        batch_size=_int(parser, "train", "batch_size", 1, 1_000_000),
        epochs=_int(parser, "train", "epochs", 1, 100000),
        max_steps=_int(parser, "train", "max_steps", 0, 2**31 - 1),
        grad_accum_steps=_int(parser, "train", "grad_accum_steps", 1, 10000),
        learning_rate=_float(
            parser, "train", "learning_rate", 0.0, 10.0, minimum_inclusive=False
        ),
        min_lr_ratio=_float(parser, "train", "min_lr_ratio", 0.0, 1.0),
        warmup_steps=_int(parser, "train", "warmup_steps", 0, 10_000_000),
        weight_decay=_float(parser, "train", "weight_decay", 0.0, 10.0),
        grad_clip_norm=_float(
            parser, "train", "grad_clip_norm", 0.0, 1e6, minimum_inclusive=False
        ),
        value_loss_coef=_float(parser, "train", "value_loss_coef", 0.0, 100.0),
        prob_loss_coef=_float(parser, "train", "prob_loss_coef", 0.0, 100.0),
        huber_beta=_float(
            parser, "train", "huber_beta", 0.0, 100.0, minimum_inclusive=False
        ),
        amp=_bool(parser, "train", "amp"),
        amp_dtype=amp_dtype,
        num_workers=_int(parser, "train", "num_workers", 0, 64),
        pin_memory=_bool(parser, "train", "pin_memory"),
        log_interval=_int(parser, "train", "log_interval", 1, 1_000_000),
        bid_train=BidTrainConfig(
            epochs=_int(parser, "bid_train", "epochs", 1, 100000),
            batch_size=_int(parser, "bid_train", "batch_size", 1, 1_000_000),
            max_steps=_int(parser, "bid_train", "max_steps", 0, 2**31 - 1),
            learning_rate=_float(
                parser,
                "bid_train",
                "learning_rate",
                0.0,
                10.0,
                minimum_inclusive=False,
            ),
            min_lr_ratio=_float(parser, "bid_train", "min_lr_ratio", 0.0, 1.0),
            warmup_steps=_int(parser, "bid_train", "warmup_steps", 0, 10_000_000),
            log_interval=_int(parser, "bid_train", "log_interval", 1, 1_000_000),
        ),
    )


def load_gate_config(config_dir: Path, project_root: Path) -> GateConfig:
    path = config_dir / "gate.cfg"
    parser = _read_cfg(path)
    _validate_sections(parser, GATE_SECTIONS, path)
    _meta(parser, "gate")
    games = _int(parser, "gate", "games", 3, 100_000_000)
    if games % 3 != 0:
        raise ConfigError("[gate] games must be divisible by 3 (one game per role)")
    workers = _int(parser, "gate", "workers", 1, 256)
    blocks = games // 3
    if workers > blocks:
        raise ConfigError("[gate] workers cannot exceed games / 3")
    stride = _int(parser, "gate", "seed_stride", 0, 2**63 - 1)
    if stride < games:
        raise ConfigError(
            "[gate] seed_stride must be >= games to avoid overlapping gate seeds"
        )
    return GateConfig(
        best_weights=_path(parser, "paths", "best_weights", project_root),
        test_weights=_path(parser, "paths", "test_weights", project_root),
        rejected_weights=_path(parser, "paths", "rejected_weights", project_root),
        logs=_path(parser, "paths", "logs", project_root),
        action_table=_path(parser, "paths", "action_table", project_root),
        games=games,
        workers=workers,
        threads_per_worker=_int(parser, "gate", "threads_per_worker", 1, 128),
        seed=_int(parser, "gate", "seed", 0, 2**63 - 1),
        seed_stride=stride,
        win_threshold=_float(parser, "gate", "win_threshold", 0.0, 1.0),
        search=_search(parser, with_epsilon=False),
        bidding=_bidding(parser),
    )


def validate_cross_config(cfg: StageConfigs) -> None:
    sp, tr, gt = cfg.selfplay, cfg.train, cfg.gate
    if not (sp.best_weights == tr.best_weights == gt.best_weights):
        raise ConfigError("paths.best_weights must agree in selfplay.cfg, train.cfg, gate.cfg")
    if sp.data_current != tr.data_current:
        raise ConfigError("paths.data_current must agree in selfplay.cfg and train.cfg")
    if tr.test_weights != gt.test_weights:
        raise ConfigError("paths.test_weights must agree in train.cfg and gate.cfg")
    if not (sp.action_table == tr.action_table == gt.action_table):
        raise ConfigError("paths.action_table must agree in all three cfgs")
    if sp.bidding.mode != gt.bidding.mode:
        raise ConfigError("bidding.mode must agree in selfplay.cfg and gate.cfg")
    if tr.test_weights == tr.best_weights:
        raise ConfigError("test_weights and best_weights must be different")
    if gt.rejected_weights in {gt.best_weights, gt.test_weights}:
        raise ConfigError("rejected_weights must be a separate directory root")
    if sp.replays_dir == sp.data_current or sp.data_current in sp.replays_dir.parents:
        raise ConfigError(
            "paths.replays must be outside data_current so replay archives survive "
            "data-window eviction"
        )
    if tr.state == tr.cycle_logs:
        raise ConfigError("state and cycle_logs must be different directories")


def load_all_configs(config_dir: Path, project_root: Path) -> StageConfigs:
    config_dir = Path(config_dir).resolve()
    project_root = Path(project_root).resolve()
    if not config_dir.is_dir():
        raise ConfigError(f"config directory does not exist: {config_dir}")
    configs = StageConfigs(
        selfplay=load_selfplay_config(config_dir, project_root),
        train=load_train_config(config_dir, project_root),
        gate=load_gate_config(config_dir, project_root),
    )
    validate_cross_config(configs)
    return configs


def describe(cfg: StageConfigs) -> dict[str, Any]:
    """Small JSON-friendly summary used in round-start logs."""
    return {
        "selfplay": {
            "games": cfg.selfplay.games_per_round,
            "workers": cfg.selfplay.workers,
            "search": cfg.selfplay.search.__dict__,
            "bidding": cfg.selfplay.bidding.__dict__,
        },
        "train": {
            "window_rounds": cfg.train.window_rounds,
            "shuffled_rounds": cfg.train.shuffled_rounds,
            "model": cfg.train.model.__dict__,
            "bid_train": cfg.train.bid_train.__dict__,
        },
        "gate": {
            "games": cfg.gate.games,
            "workers": cfg.gate.workers,
            "threshold": cfg.gate.win_threshold,
            "search": cfg.gate.search.__dict__,
            "bidding": cfg.gate.bidding.__dict__,
        },
    }
