"""Continuous training checkpoints and inference-only weight bundles.

A checkpoint is the single source of trainable model state. It is updated every
training round regardless of gate outcome. Weight bundles are inference-only
exports from checkpoints and are what Gate promotes or rejects.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .features import (
    BID_ACTION_COUNT,
    BID_GLOBAL_FEATURES,
    BID_RANK_FEATURES,
    GLOBAL_FEATURES,
    RANK_FEATURES,
    RANKS,
)
from .model import MultiActorCritic
from .utils import ensure_dir, now_iso, read_json, safe_rmtree

BUNDLE_FORMAT = "sakuradou-bundle-v4"
CHECKPOINT_MANIFEST_FORMAT = "sakuradou-checkpoint-v1"
CHECKPOINT_FORMAT = "sakuradou-transformer-v4"
LEGACY_BUNDLE_FORMAT = "sakuradou-bundle-v3"
LEGACY_CHECKPOINT_FORMATS = {"sakuradou-transformer-v3"}
INFERENCE_FILES = tuple(
    [f"inference/actor_{position}.pt" for position in range(3)]
    + ["inference/bid_actor.pt"]
)
ACTOR_FILES = INFERENCE_FILES  # backwards-compatible name for callers/tests


class BundleError(RuntimeError):
    """Raised when a checkpoint or weight bundle is missing/incompatible."""


def _model_config_from_manifest(manifest: dict[str, Any], path: Path) -> ModelConfig:
    try:
        return ModelConfig(**manifest["model_config"])
    except (TypeError, ValueError) as error:
        raise BundleError(f"{path}: invalid model_config: {error}") from error


def _check_counts_and_round(manifest: dict[str, Any], path: Path, *, allow_zero: bool) -> None:
    count = manifest.get("action_count")
    if not isinstance(count, int) or count <= 0:
        raise BundleError(f"{path}: invalid action_count")
    if manifest.get("bid_action_count") != BID_ACTION_COUNT:
        raise BundleError(f"{path}: unsupported bid_action_count")
    round_number = manifest.get("round")
    if (
        not isinstance(round_number, int)
        or (round_number < 0 if allow_zero else round_number < 1)
    ):
        raise BundleError(f"{path}: invalid round number")


def read_checkpoint_manifest(
    checkpoint_dir: Path, action_count: int | None = None
) -> dict[str, Any]:
    checkpoint_dir = Path(checkpoint_dir)
    manifest_path = checkpoint_dir / "checkpoint.json"
    if not manifest_path.is_file():
        raise BundleError(f"missing checkpoint manifest: {manifest_path}")
    try:
        manifest = read_json(manifest_path)
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"cannot read checkpoint manifest {manifest_path}: {error}") from error
    required = {
        "format",
        "kind",
        "round",
        "action_count",
        "bid_action_count",
        "model_config",
        "created_at",
        "metadata",
    }
    missing = required - set(manifest)
    if missing:
        raise BundleError(f"{manifest_path}: missing keys {sorted(missing)}")
    if manifest["format"] != CHECKPOINT_MANIFEST_FORMAT:
        raise BundleError(f"{manifest_path}: unsupported checkpoint manifest format")
    _check_counts_and_round(manifest, manifest_path, allow_zero=True)
    if action_count is not None and manifest["action_count"] != action_count:
        raise BundleError(
            f"{checkpoint_dir}: checkpoint action_count={manifest['action_count']} "
            f"does not match action table ({action_count})"
        )
    _model_config_from_manifest(manifest, manifest_path)
    checkpoint_file = checkpoint_dir / "checkpoint.pt"
    if not checkpoint_file.is_file() or checkpoint_file.stat().st_size == 0:
        raise BundleError(f"missing or empty checkpoint weights: {checkpoint_file}")
    return manifest


def is_valid_checkpoint(checkpoint_dir: Path, action_count: int | None = None) -> bool:
    try:
        read_checkpoint_manifest(checkpoint_dir, action_count)
        return True
    except BundleError:
        return False


def read_bundle_manifest(bundle_dir: Path, action_count: int | None = None) -> dict[str, Any]:
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "bundle.json"
    if not manifest_path.is_file():
        raise BundleError(f"missing bundle manifest: {manifest_path}")
    try:
        manifest = read_json(manifest_path)
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"cannot read bundle manifest {manifest_path}: {error}") from error
    required = {
        "format",
        "kind",
        "round",
        "action_count",
        "bid_action_count",
        "model_config",
        "inference_files",
        "source_checkpoint",
        "created_at",
        "metadata",
    }
    missing = required - set(manifest)
    if missing:
        raise BundleError(f"{manifest_path}: missing keys {sorted(missing)}")
    if manifest["format"] != BUNDLE_FORMAT:
        raise BundleError(f"{manifest_path}: unsupported bundle format")
    if (bundle_dir / "checkpoint.pt").exists():
        raise BundleError(
            f"{bundle_dir}: inference-only bundle must not contain checkpoint.pt"
        )
    _check_counts_and_round(manifest, manifest_path, allow_zero=True)
    if action_count is not None and manifest["action_count"] != action_count:
        raise BundleError(
            f"{bundle_dir}: action_count={manifest['action_count']} does not match "
            f"action table ({action_count})"
        )
    _model_config_from_manifest(manifest, manifest_path)
    for relative in INFERENCE_FILES:
        actor_file = bundle_dir / relative
        if not actor_file.is_file() or actor_file.stat().st_size == 0:
            raise BundleError(f"missing or empty TorchScript actor: {actor_file}")
    if manifest["inference_files"] != list(INFERENCE_FILES):
        raise BundleError(f"{manifest_path}: unexpected inference file list")
    if not isinstance(manifest["source_checkpoint"], dict):
        raise BundleError(f"{manifest_path}: invalid source_checkpoint metadata")
    return manifest


def is_valid_bundle(bundle_dir: Path, action_count: int | None = None) -> bool:
    try:
        read_bundle_manifest(bundle_dir, action_count)
        return True
    except BundleError:
        return False


def load_model_from_checkpoint(
    checkpoint_dir: Path, action_count: int, device: str | torch.device = "cpu"
) -> tuple[MultiActorCritic, dict[str, Any]]:
    checkpoint_dir = Path(checkpoint_dir)
    manifest = read_checkpoint_manifest(checkpoint_dir, action_count)
    checkpoint_path = checkpoint_dir / "checkpoint.pt"
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise BundleError(f"cannot load checkpoint {checkpoint_path}: {error}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise BundleError(f"{checkpoint_path}: not a SakuraDou training checkpoint")
    if checkpoint.get("action_count") != action_count:
        raise BundleError(f"{checkpoint_path}: action count mismatch")
    if checkpoint.get("bid_action_count") != BID_ACTION_COUNT:
        raise BundleError(f"{checkpoint_path}: bid action count mismatch")
    if checkpoint.get("model_config") != manifest["model_config"]:
        raise BundleError(f"{checkpoint_path}: model config differs from checkpoint manifest")
    model = MultiActorCritic(_model_config_from_manifest(manifest, checkpoint_path), action_count)
    try:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except Exception as error:
        raise BundleError(f"{checkpoint_path}: state_dict load failed: {error}") from error
    model.to(device)
    return model, manifest


def _export_module(
    actor: torch.nn.Module,
    path: Path,
    *,
    seed: int,
    rank_dim: int,
    global_dim: int,
    label: str,
) -> None:
    actor = actor.eval().to("cpu")
    example_rank = torch.zeros(2, RANKS, rank_dim)
    example_global = torch.zeros(2, global_dim)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(
            actor,
            (example_rank, example_global),
            check_trace=False,
            strict=False,
        )
        traced.save(str(path))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        loaded = torch.jit.load(str(path), map_location="cpu")
    loaded.eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for batch_size in (1, 4):
            rank = torch.randn(batch_size, RANKS, rank_dim, generator=generator)
            global_features = torch.randn(batch_size, global_dim, generator=generator)
            expected = actor(rank, global_features)
            actual = loaded(rank, global_features)
            for index, name in enumerate(("Q", "value", "win-probability logit")):
                if not torch.allclose(actual[index], expected[index], atol=1e-4, rtol=1e-4):
                    raise RuntimeError(
                        f"TorchScript {name} export mismatch for {label}, batch {batch_size}"
                    )


def _export_actor(actor: torch.nn.Module, path: Path, position: int) -> None:
    _export_module(
        actor,
        path,
        seed=20261230 + position,
        rank_dim=RANK_FEATURES,
        global_dim=GLOBAL_FEATURES,
        label=f"play actor {position}",
    )


def _export_bid_actor(actor: torch.nn.Module, path: Path) -> None:
    _export_module(
        actor,
        path,
        seed=20261230 + 3,
        rank_dim=BID_RANK_FEATURES,
        global_dim=BID_GLOBAL_FEATURES,
        label="bid actor",
    )


def save_checkpoint(
    target_dir: Path,
    model: MultiActorCritic,
    model_config: ModelConfig,
    action_count: int,
    metadata: dict[str, Any],
) -> Path:
    """Write a training checkpoint (source state) to a NEW directory."""
    target_dir = Path(target_dir)
    if target_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint directory: {target_dir}")
    round_number = metadata.get("round")
    if not isinstance(round_number, int) or round_number < 0:
        raise ValueError("checkpoint metadata requires a non-negative integer round")
    ensure_dir(target_dir)
    model = model.to("cpu").eval()
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "action_count": action_count,
        "bid_action_count": BID_ACTION_COUNT,
        "model_config": asdict(model_config),
        "state_dict": model.state_dict(),
        "metadata": metadata,
    }
    torch.save(checkpoint, target_dir / "checkpoint.pt")
    manifest = {
        "format": CHECKPOINT_MANIFEST_FORMAT,
        "kind": metadata.get("kind", "train"),
        "round": round_number,
        "action_count": action_count,
        "bid_action_count": BID_ACTION_COUNT,
        "model_config": asdict(model_config),
        "created_at": metadata.get("created_at", now_iso()),
        "metadata": metadata,
    }
    with (target_dir / "checkpoint.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return target_dir


def export_weights_from_checkpoint(
    checkpoint_dir: Path,
    target_dir: Path,
    action_count: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export an inference-only weight bundle from a training checkpoint."""
    target_dir = Path(target_dir)
    checkpoint_dir = Path(checkpoint_dir)
    if target_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing weight bundle: {target_dir}")
    cp_manifest = read_checkpoint_manifest(checkpoint_dir, action_count)
    count = int(cp_manifest["action_count"])
    model, _ = load_model_from_checkpoint(checkpoint_dir, count, device="cpu")
    model = model.to("cpu").eval()
    bundle_metadata = dict(metadata or {})
    round_number = bundle_metadata.get("round", cp_manifest["round"])
    if not isinstance(round_number, int) or round_number < 0:
        raise ValueError("weight bundle metadata requires a non-negative round")
    kind = bundle_metadata.get("kind", cp_manifest["kind"])
    ensure_dir(target_dir / "inference")
    for position, actor in enumerate(model.actors):
        _export_actor(actor, target_dir / "inference" / f"actor_{position}.pt", position)
    _export_bid_actor(model.bid_actor, target_dir / "inference" / "bid_actor.pt")
    bundle_metadata.setdefault("source_checkpoint_round", cp_manifest["round"])
    manifest = {
        "format": BUNDLE_FORMAT,
        "kind": kind,
        "round": round_number,
        "action_count": count,
        "bid_action_count": BID_ACTION_COUNT,
        "model_config": cp_manifest["model_config"],
        "inference_files": list(INFERENCE_FILES),
        "source_checkpoint": {
            "round": cp_manifest["round"],
            "kind": cp_manifest["kind"],
            "created_at": cp_manifest["created_at"],
        },
        "created_at": bundle_metadata.get("created_at", now_iso()),
        "metadata": bundle_metadata,
    }
    with (target_dir / "bundle.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return target_dir


def _history_round(name: str) -> int | None:
    match = re.fullmatch(r"round-(\d+)", name)
    return int(match.group(1)) if match else None


def _recover_latest_dirs(root: Path) -> None:
    latest = root / "latest"
    old = root / ".old"
    tmp = root / ".latest.tmp"
    if not latest.exists() and old.exists():
        os.replace(old, latest)
    elif latest.exists() and old.exists():
        safe_rmtree(old, root)
    safe_rmtree(tmp, root)


def recover_checkpoint_store(checkpoints_dir: Path) -> None:
    """Repair interrupted updates and keep latest at the newest history round."""
    root = Path(checkpoints_dir)
    if not root.exists():
        return
    _recover_latest_dirs(root)
    history = root / "history"
    if not history.is_dir():
        return
    rounds: list[tuple[int, Path]] = []
    for child in history.iterdir():
        if not child.is_dir():
            continue
        number = _history_round(child.name)
        if number is not None and is_valid_checkpoint(child):
            rounds.append((number, child))
    if not rounds:
        return
    highest_round, highest_dir = max(rounds, key=lambda item: item[0])
    latest = root / "latest"
    latest_round = -1
    if latest.exists() and is_valid_checkpoint(latest):
        latest_round = int(read_checkpoint_manifest(latest)["round"])
    if latest_round >= highest_round:
        return
    temporary = root / ".latest.tmp"
    old = root / ".old"
    safe_rmtree(temporary, root)
    shutil.copytree(highest_dir, temporary)
    if old.exists():
        safe_rmtree(old, root)
    if latest.exists():
        os.replace(latest, old)
    os.replace(temporary, latest)
    if old.exists():
        safe_rmtree(old, root)


def commit_checkpoint(
    checkpoints_dir: Path, staging_dir: Path, round_number: int
) -> tuple[Path, Path]:
    """Archive a staging checkpoint and atomically advance the latest pointer."""
    root = Path(checkpoints_dir)
    staging_dir = Path(staging_dir)
    ensure_dir(root)
    recover_checkpoint_store(root)
    history = ensure_dir(root / "history")
    history_dir = history / f"round-{round_number:04d}"
    if history_dir.exists():
        safe_rmtree(history_dir, history)
    os.replace(staging_dir, history_dir)
    temporary = root / ".latest.tmp"
    old = root / ".old"
    safe_rmtree(temporary, root)
    shutil.copytree(history_dir, temporary)
    latest = root / "latest"
    if old.exists():
        safe_rmtree(old, root)
    if latest.exists():
        os.replace(latest, old)
    os.replace(temporary, latest)
    if old.exists():
        safe_rmtree(old, root)
    return history_dir, latest


def _replace_weight_bundle(target: Path, staging: Path) -> None:
    backup = target.parent / f".{target.name}.legacy-backup"
    if backup.exists():
        safe_rmtree(backup, target.parent)
    if target.exists():
        os.replace(target, backup)
    os.replace(staging, target)
    if backup.exists():
        safe_rmtree(backup, target.parent)


def migrate_legacy_weights(
    best_weights: Path,
    test_weights: Path,
    rejected_weights: Path,
    checkpoints_dir: Path,
    action_count: int,
    logger: Any = None,
) -> int:
    """Migrate v3 bundles (checkpoint inside weights) to v4 + checkpoint store.

    Old training-format checkpoints are preserved in ckpt/history/round-*;
    old weight bundles are converted in place to inference-only v4 bundles.
    """
    best_weights = Path(best_weights)
    test_weights = Path(test_weights)
    rejected_weights = Path(rejected_weights)
    root = Path(checkpoints_dir)
    candidates: list[Path] = [best_weights, test_weights]
    if rejected_weights.is_dir():
        candidates.extend(
            sorted(
                (path for path in rejected_weights.iterdir() if path.is_dir()),
                key=lambda path: path.name,
            )
        )

    legacy: list[tuple[Path, dict[str, Any]]] = []
    for directory in candidates:
        if not directory.is_dir():
            continue
        manifest_path = directory / "bundle.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = read_json(manifest_path)
        except (OSError, json.JSONDecodeError) as error:
            raise BundleError(f"cannot read legacy bundle {manifest_path}: {error}") from error
        fmt = manifest.get("format")
        if fmt == BUNDLE_FORMAT:
            continue
        if fmt != LEGACY_BUNDLE_FORMAT or not (directory / "checkpoint.pt").is_file():
            raise BundleError(
                f"cannot migrate weight bundle {directory}: unsupported format {fmt!r} "
                f"or missing training checkpoint; only v3 bundles are migratable"
            )
        legacy.append((directory, manifest))

    converted = 0
    for directory, manifest in legacy:
        checkpoint_path = directory / "checkpoint.pt"
        try:
            old_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except Exception as error:
            raise BundleError(f"cannot read legacy checkpoint {checkpoint_path}: {error}") from error
        if not isinstance(old_checkpoint, dict) or old_checkpoint.get("format") not in LEGACY_CHECKPOINT_FORMATS:
            raise BundleError(f"{checkpoint_path}: unsupported legacy training checkpoint format")
        model_config = _model_config_from_manifest(manifest, directory / "bundle.json")
        model = MultiActorCritic(model_config, action_count)
        try:
            model.load_state_dict(old_checkpoint["state_dict"], strict=True)
        except Exception as error:
            raise BundleError(f"{checkpoint_path}: cannot load legacy state_dict: {error}") from error
        _check_counts_and_round(manifest, directory / "bundle.json", allow_zero=True)
        old_round = int(manifest["round"])
        metadata = {
            "kind": manifest.get("kind", "train"),
            "round": old_round,
            "created_at": manifest.get("created_at", now_iso()),
            "migrated_from": str(directory),
            "legacy_bundle_format": LEGACY_BUNDLE_FORMAT,
            "legacy_checkpoint_format": old_checkpoint.get("format"),
            "legacy_metadata": manifest.get("metadata", {}),
        }
        staging_checkpoint = root / f".legacy-checkpoint-{old_round:04d}"
        safe_rmtree(staging_checkpoint, root)
        save_checkpoint(staging_checkpoint, model, model_config, action_count, metadata)
        history_dir = ensure_dir(root / "history") / f"round-{old_round:04d}"
        if history_dir.exists():
            safe_rmtree(history_dir, root / "history")
        os.replace(staging_checkpoint, history_dir)
        staging_bundle = directory.parent / f".legacy-bundle-{directory.name}"
        safe_rmtree(staging_bundle, directory.parent)
        export_weights_from_checkpoint(
            history_dir,
            staging_bundle,
            action_count,
            metadata={
                "kind": manifest.get("kind", "train"),
                "round": old_round,
                "created_at": manifest.get("created_at", now_iso()),
                "migrated_from": str(directory),
            },
        )
        _replace_weight_bundle(directory, staging_bundle)
        converted += 1
        if logger is not None:
            logger.info(
                "migrated legacy v3 bundle %s | checkpoint round=%d archived in %s",
                directory,
                old_round,
                history_dir,
            )
    if converted:
        recover_checkpoint_store(root)
    return converted
