"""Foreground, resumable self-play -> train -> gate -> finalize loop."""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .checkpoint import (
    commit_checkpoint,
    export_weights_from_checkpoint,
    is_valid_bundle,
    is_valid_checkpoint,
    migrate_legacy_weights,
    read_checkpoint_manifest,
    read_bundle_manifest,
    recover_checkpoint_store,
    save_checkpoint,
)
from .config import (
    ConfigError,
    StageConfigs,
    describe,
    load_all_configs,
)
from .gate import recover_best_weights, route_after_gate, run_gate
from .logging_utils import log_exception, setup_logger
from .selfplay import run_selfplay
from .storage import (
    create_config_snapshot,
    ensure_action_table,
    gate_result_path,
    is_valid_round_dir,
    load_action_table,
    prune_data_window,
    round_dir,
    round_name,
)
from .train import run_training
from .utils import atomic_write_json, ensure_dir, now_iso, read_json, safe_rmtree

STAGES = ("selfplay", "train", "gate", "finalize")
STATE_FORMAT = "sakuradou-cycle-v1"


@dataclass
class CycleState:
    round: int = 1
    stage: str = "selfplay"
    last_completed_round: int = 0


def load_state(path: Path, logger: logging.Logger) -> CycleState:
    if not path.exists():
        return CycleState()
    try:
        payload = read_json(path)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read cycle state {path}: {error}") from error
    if payload.get("format") not in (None, STATE_FORMAT):
        raise RuntimeError(f"unsupported cycle state format in {path}")
    round_number = payload.get("round")
    stage = payload.get("stage")
    last_completed = payload.get("last_completed_round")
    if (
        not isinstance(round_number, int)
        or round_number < 1
        or stage not in STAGES
        or not isinstance(last_completed, int)
        or last_completed < 0
        or last_completed > round_number
    ):
        raise RuntimeError(f"invalid cycle state in {path}")
    if stage == "selfplay" and last_completed != round_number - 1:
        # This also catches a stale state file copied from an older run.
        raise RuntimeError(
            f"inconsistent state in {path}: stage=selfplay, round={round_number}, "
            f"last_completed_round={last_completed}"
        )
    if stage != "finalize" and last_completed not in (round_number - 1, round_number):
        raise RuntimeError(f"inconsistent completed-round counter in {path}")
    logger.info(
        "resume state | round=%s | stage=%s | last_completed_round=%d",
        round_number,
        stage,
        last_completed,
    )
    return CycleState(round=round_number, stage=stage, last_completed_round=last_completed)


def save_state(path: Path, state: CycleState) -> None:
    atomic_write_json(
        path,
        {
            "format": STATE_FORMAT,
            "round": state.round,
            "stage": state.stage,
            "last_completed_round": state.last_completed_round,
            "updated_at": now_iso(),
        },
    )


def _bootstrap_if_needed(
    cfgs: StageConfigs,
    state: CycleState,
    logger: logging.Logger,
) -> bool:
    """Create the initial checkpoint and export initial best weights once."""
    import torch

    from .model import MultiActorCritic

    best = cfgs.train.best_weights
    pending = cfgs.train.test_weights
    ckpt_root = cfgs.train.ckpt_dir
    latest_ckpt = ckpt_root / "latest"
    fresh = (
        state.round == 1
        and state.stage == "selfplay"
        and state.last_completed_round == 0
    )
    action_table = load_action_table(cfgs.train.action_table)
    if is_valid_checkpoint(latest_ckpt):
        read_checkpoint_manifest(latest_ckpt)
        if is_valid_bundle(best):
            return False
        if not fresh or pending.exists():
            raise RuntimeError(
                "best weights are missing while a training checkpoint exists; "
                "refusing to export un-gated weights outside a fresh bootstrap"
            )
        ensure_dir(best.parent)
        staging = best.parent / ".bootstrap-tmp"
        safe_rmtree(staging, best.parent)
        export_weights_from_checkpoint(
            latest_ckpt,
            staging,
            action_table.count,
            metadata={"kind": "bootstrap", "round": 0},
        )
        if best.exists():
            raise FileExistsError(f"best weights appeared during bootstrap: {best}")
        os.replace(staging, best)
        logger.info("bootstrap complete | exported best from checkpoint | best=%s", best)
        return True
    if best.exists():
        raise RuntimeError(
            "best weights exist but the training checkpoint artifacts/ckpt/latest is "
            "missing; refusing to train without a valid checkpoint"
        )
    if pending.exists():
        raise RuntimeError(
            "training checkpoint and best weights are missing while test weights exist; "
            "refusing to silently bootstrap over them"
        )
    if not (
        fresh
    ):
        raise RuntimeError(
            "best weights are missing but the cycle state is not a fresh start; "
            "refusing to silently replace weights"
        )
    logger.info(
        "no checkpoint found; bootstrapping deterministic random model in ckpt/ | "
        "seed=%d | model=%s | action_count=%d",
        cfgs.train.seed,
        cfgs.train.model.__dict__,
        action_table.count,
    )
    # fork_rng keeps this initialisation from perturbing any later RNG setup.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfgs.train.seed)
        model = MultiActorCritic(cfgs.train.model, action_table.count)
    metadata = {
        "kind": "bootstrap",
        "round": 0,
        "created_at": now_iso(),
        "seed": cfgs.train.seed,
        "action_count": action_table.count,
        "note": "random initial Transformer; no training data used",
    }
    ensure_dir(ckpt_root)
    staging_ckpt = ckpt_root / ".bootstrap-checkpoint"
    safe_rmtree(staging_ckpt, ckpt_root)
    ensure_dir(best.parent)
    staging_weights = best.parent / ".bootstrap-tmp"
    safe_rmtree(staging_weights, best.parent)
    try:
        save_checkpoint(
            staging_ckpt, model, cfgs.train.model, action_table.count, metadata
        )
        commit_checkpoint(ckpt_root, staging_ckpt, 0)
        export_weights_from_checkpoint(
            latest_ckpt,
            staging_weights,
            action_table.count,
            metadata={"kind": "bootstrap", "round": 0},
        )
        read_bundle_manifest(staging_weights, action_table.count)
        if best.exists():
            raise FileExistsError(f"best weights appeared during bootstrap: {best}")
        os.replace(staging_weights, best)
    except BaseException:
        if staging_weights.exists():
            safe_rmtree(staging_weights, best.parent)
        if staging_ckpt.exists():
            safe_rmtree(staging_ckpt, ckpt_root)
        raise
    logger.info(
        "bootstrap complete | checkpoint=%s | best=%s", latest_ckpt, best
    )
    return True


def _acquire_cycle_lock(state_dir: Path, logger: logging.Logger):
    """Prevent two concurrent loops from mutating the same artifact tree."""
    ensure_dir(state_dir)
    handle = (state_dir / "cycle.lock").open("a+", encoding="utf-8")
    try:
        import fcntl  # POSIX only; the production runner is Linux.
    except ImportError:
        logger.warning("fcntl unavailable; cycle lock is advisory only on this OS")
        return handle
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise RuntimeError(
            f"another cycling runner is already using {state_dir}"
        ) from error
    return handle


def _release_cycle_lock(handle) -> None:
    if handle is None:
        return
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:
            pass
    finally:
        handle.close()


def _reconcile_stage(
    state: CycleState,
    cfgs: StageConfigs,
    state_path: Path,
    logger: logging.Logger,
) -> None:
    """Make gate the top priority whenever test weights exist."""
    round_number = state.round
    action_count = load_action_table(cfgs.train.action_table).count
    if cfgs.gate.test_weights.exists():
        # Invariant: a candidate in weights/test/current must pass through the
        # gate before the loop may run self-play or training again. Validate the
        # bundle first so a broken test-weight directory fails closed instead of
        # being silently skipped.
        try:
            candidate_manifest = read_bundle_manifest(
                cfgs.gate.test_weights, action_count
            )
        except Exception as error:
            raise RuntimeError(
                "test weights exist but the bundle is invalid; refusing to start "
                f"self-play/training before a valid gate: {error}"
            ) from error
        candidate_round = candidate_manifest.get("round")
        if candidate_round != round_number:
            logger.warning(
                "test weights belong to bundle round %s but the active cycle round "
                "is %s; gating them at the active round before any further "
                "self-play/training",
                candidate_round,
                round_number,
            )
        if state.stage != "gate":
            logger.warning(
                "test weights detected while stage=%s; gate has priority before "
                "self-play/training",
                state.stage,
            )
            state.stage = "gate"
            save_state(state_path, state)
        return

    if state.stage == "selfplay" and is_valid_round_dir(
        round_dir(cfgs.selfplay.data_current, round_number), round_number
    ):
        logger.info("self-play data already complete; advancing to training")
        state.stage = "train"
        save_state(state_path, state)
    if state.stage == "gate":
        if gate_result_path(cfgs.gate, round_number).is_file():
            logger.info(
                "gate result and weight routing already completed; advancing to finalize"
            )
            state.stage = "finalize"
            save_state(state_path, state)
        else:
            raise RuntimeError(
                "test weights are missing and no gate result was recorded; "
                "cannot resume the gate stage safely"
            )


def _upgrade_legacy_snapshot_train_cfg(
    snapshot_dir: Path,
    project_root: Path,
    ckpt_dir: Path,
    logger: logging.Logger,
) -> bool:
    """Add paths.ckpt to a round snapshot written before checkpoint separation.

    Per-round snapshots are intentionally reused when a run resumes. Snapshots
    captured by older code predate the independent training checkpoint and
    therefore lack ``[paths] ckpt``. Add only that new key so the existing
    strict schema validation can load the snapshot; every other setting is
    left untouched.
    """
    path = snapshot_dir / "train.cfg"
    if not path.is_file():
        return False
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    in_paths = False
    has_paths = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_paths = stripped == "[paths]"
            has_paths = has_paths or in_paths
            continue
        if (
            in_paths
            and "=" in line
            and line.split("=", 1)[0].strip().lower() == "ckpt"
        ):
            return False
    if not has_paths:
        # A truly malformed snapshot must still fail strict validation.
        return False
    root = Path(project_root).resolve()
    resolved = Path(ckpt_dir).resolve()
    try:
        value = resolved.relative_to(root).as_posix()
    except ValueError:
        value = str(resolved)
    output: list[str] = []
    inserted = False
    for line in lines:
        output.append(line)
        if not inserted and line.strip() == "[paths]":
            if not line.endswith("\n"):
                output.append("\n")
            newline = "\r\n" if line.endswith("\r\n") else "\n"
            output.append(f"ckpt = {value}{newline}")
            inserted = True
    if not inserted:
        return False
    temporary = path.with_name(f".{path.name}.upgrade-tmp")
    temporary.write_text("".join(output), encoding="utf-8")
    os.replace(temporary, path)
    logger.warning(
        "upgraded legacy round snapshot | %s | added paths.ckpt = %s",
        path,
        value,
    )
    return True


def run_cycle(
    root: Path,
    config_dir: Path,
    *,
    max_rounds: int | None = None,
) -> None:
    root = Path(root).resolve()
    config_dir = Path(config_dir).resolve()
    if max_rounds is not None and max_rounds < 1:
        raise ConfigError("max_rounds must be >= 1")
    initial_cfgs = load_all_configs(config_dir, root)
    state_base = initial_cfgs.train.state
    cycle_logs_base = initial_cfgs.train.cycle_logs
    bootstrap_log = cycle_logs_base / "bootstrap.log"
    logger = setup_logger("cycle", bootstrap_log, append=True)
    logger.info(
        "SakuraDou cycle runner starting | project=%s | config_dir=%s | "
        "max_rounds=%s | package_state=startup",
        root,
        config_dir,
        "forever" if max_rounds is None else max_rounds,
    )
    lock_handle = None
    state: CycleState | None = None
    try:
        lock_handle = _acquire_cycle_lock(state_base, logger)
        state_path = state_base / "cycle.json"
        state = load_state(state_path, logger)
        recover_best_weights(initial_cfgs.gate, logger)
        action_table = ensure_action_table(root, initial_cfgs.train.action_table, logger)
        migrate_legacy_weights(
            initial_cfgs.gate.best_weights,
            initial_cfgs.gate.test_weights,
            initial_cfgs.gate.rejected_weights,
            initial_cfgs.train.ckpt_dir,
            action_table.count,
            logger,
        )
        recover_checkpoint_store(initial_cfgs.train.ckpt_dir)
        recover_best_weights(initial_cfgs.gate, logger)
        _bootstrap_if_needed(initial_cfgs, state, logger)
        if not is_valid_bundle(initial_cfgs.train.best_weights, action_table.count):
            raise RuntimeError("best weight bundle is invalid after startup checks")
        if not is_valid_checkpoint(
            initial_cfgs.train.ckpt_dir / "latest", action_table.count
        ):
            raise RuntimeError("training checkpoint is invalid after startup checks")

        completed_this_run = 0
        while max_rounds is None or completed_this_run < max_rounds:
            round_number = state.round
            snapshot_dir = (
                cycle_logs_base / "configs" / round_name(round_number)
            )
            if snapshot_dir.exists():
                _upgrade_legacy_snapshot_train_cfg(
                    snapshot_dir,
                    root,
                    initial_cfgs.train.ckpt_dir,
                    logger,
                )
                cfgs = load_all_configs(snapshot_dir, root)
                logger.info(
                    "using persisted round config snapshot | %s", snapshot_dir
                )
            else:
                fresh_cfgs = load_all_configs(config_dir, root)
                if (
                    fresh_cfgs.train.state != state_base
                    or fresh_cfgs.train.cycle_logs != cycle_logs_base
                ):
                    raise ConfigError(
                        "paths.state and paths.cycle_logs are runner-control paths "
                        "and cannot change while this process is running; restart "
                        "the runner after moving the control directories"
                    )
                create_config_snapshot(config_dir, snapshot_dir)
                cfgs = load_all_configs(snapshot_dir, root)
                logger.info(
                    "captured round config snapshot | source=%s | snapshot=%s",
                    config_dir,
                    snapshot_dir,
                )
            if (
                cfgs.train.state != state_base
                or cfgs.train.cycle_logs != cycle_logs_base
            ):
                raise ConfigError(
                    "round snapshot control paths disagree with the active runner"
                )
            logger = setup_logger(
                "cycle",
                cfgs.train.cycle_logs / f"{round_name(round_number)}.log",
                append=True,
            )
            logger.info(
                "round %s begins/resumes | stage=%s | last_completed_round=%d | "
                "config=%s",
                round_name(round_number),
                state.stage,
                state.last_completed_round,
                json.dumps(describe(cfgs), ensure_ascii=False, sort_keys=True),
            )
            ensure_action_table(root, cfgs.train.action_table, logger)
            recover_best_weights(cfgs.gate, logger)
            if not cfgs.selfplay.best_weights.exists():
                raise RuntimeError(
                    "best weights disappeared during the run; refusing to continue"
                )
            _reconcile_stage(state, cfgs, state_path, logger)

            if state.stage == "selfplay":
                run_selfplay(cfgs.selfplay, round_number, root)
                state.stage = "train"
                save_state(state_path, state)
                logger.info("stage transition | round=%s | next=train", round_name(round_number))
            if state.stage == "train":
                run_training(cfgs.train, round_number, root)
                state.stage = "gate"
                save_state(state_path, state)
                logger.info("stage transition | round=%s | next=gate", round_name(round_number))
            if state.stage == "gate":
                result = run_gate(cfgs.gate, round_number, root)
                route_after_gate(cfgs.gate, round_number, result, logger)
                state.stage = "finalize"
                save_state(state_path, state)
                logger.info(
                    "stage transition | round=%s | next=finalize | gate_passed=%s",
                    round_name(round_number),
                    result["passed"],
                )
            if state.stage == "finalize":
                prune_data_window(cfgs.train, round_number, logger)
                finished_round = state.round
                state.round = finished_round + 1
                state.stage = "selfplay"
                state.last_completed_round = finished_round
                save_state(state_path, state)
                completed_this_run += 1
                logger.info(
                    "round complete | round=%s | next_round=%s | completed_this_run=%d",
                    round_name(finished_round),
                    round_name(state.round),
                    completed_this_run,
                )
        logger.info(
            "cycle runner stopping after requested rounds | last_completed_round=%s",
            state.last_completed_round,
        )
    except KeyboardInterrupt:
        logger.warning(
            "interrupted by user; completed round=%s; state preserved for resume",
            None if state is None else state.last_completed_round,
        )
        raise
    except BaseException:
        log_exception(logger, prefix="cycle failed")
        raise
    finally:
        _release_cycle_lock(lock_handle)


def _emergency_log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for line in message.rstrip().splitlines():
        print(f"{timestamp} | ERROR | cycle | {line}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SakuraDou automatic cycle runner")
    parser.add_argument(
        "--config-dir",
        default="config",
        help="directory containing selfplay.cfg, train.cfg, and gate.cfg",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="optional testing limit; omit for the infinite production loop",
    )
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parent.parent
    try:
        run_cycle(
            project_root,
            Path(args.config_dir),
            max_rounds=args.max_rounds,
        )
        return 0
    except KeyboardInterrupt:
        return 130
    except BaseException as error:
        logger = logging.getLogger("cycle")
        if not logger.handlers:
            _emergency_log(f"{type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
