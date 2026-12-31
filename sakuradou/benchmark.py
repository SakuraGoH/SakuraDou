"""Reproducible throughput benchmark for search depth, C++ concurrency and GPU batch.

This script measures hardware efficiency only. It bootstraps a deterministic
untrained Transformer (unless the benchmark work directory already has weights),
then sweeps:
  * C++ self-play: search depth x worker count (= concurrent games per worker)
  * C++ gate: search depth x worker count (candidate == best, measuring cost only)
  * Python/GPU training: batch size at a fixed number of processed samples

All benchmark artifacts live in a disposable --work-dir; raw metrics are written
to --output JSON and --markdown for a reproducible record.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import logging
import math
import os
import platform
import socket
import subprocess
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .checkpoint import (
    commit_checkpoint,
    export_weights_from_checkpoint,
    is_valid_bundle,
    is_valid_checkpoint,
    migrate_legacy_weights,
    read_bundle_manifest,
    read_checkpoint_manifest,
    save_checkpoint,
)
from .config import (
    GateConfig,
    ModelConfig,
    SearchConfig,
    SelfplayConfig,
    StageConfigs,
    TrainConfig,
    load_all_configs,
)
from .features import GLOBAL_FEATURES, RANK_FEATURES, RECORD_BYTES, RANKS, decode_training_fields, encode_record_batch
from .gate import run_gate
from .logging_utils import setup_logger
from .model import MultiActorCritic
from .selfplay import run_selfplay
from .storage import collect_round_shards, load_action_table, round_dir, round_name
from .utils import atomic_write_json, ensure_dir, now_iso, read_json, safe_rmtree

ROOT = Path(__file__).resolve().parent.parent


def _int_list(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("expected a comma-separated list of non-negative integers")
    return values


def _read_cpu_usage_usec() -> int | None:
    path = Path("/sys/fs/cgroup/cpu.stat")
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("usage_usec "):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def _read_cpu_quota_cores() -> float:
    path = Path("/sys/fs/cgroup/cpu.max")
    try:
        quota, period = path.read_text(encoding="utf-8").split()[:2]
        if quota != "max":
            return float(quota) / float(period)
    except (OSError, ValueError):
        pass
    return float(os.cpu_count() or 1)


def _cpu_metrics(before: int | None, after: int | None, seconds: float) -> tuple[float | None, float | None]:
    if before is None or after is None or seconds <= 0:
        return None, None
    cores = (after - before) / 1_000_000.0 / seconds
    quota = _read_cpu_quota_cores()
    return cores, 100.0 * cores / quota


def _gpu_query() -> tuple[float, float] | None:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        first = output.strip().splitlines()[0]
        utilization, memory = [float(part.strip()) for part in first.split(",")[:2]]
        return utilization, memory
    except Exception:
        return None


class GpuSampler:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            sample = _gpu_query()
            if sample is not None:
                self.samples.append(sample)
            self._stop.wait(self.interval)

    def __enter__(self) -> "GpuSampler":
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def summary(self) -> dict[str, float | None]:
        if not self.samples:
            return {"gpu_util_avg": None, "gpu_util_max": None, "gpu_mem_used_max_mib": None}
        utils = [sample[0] for sample in self.samples]
        memories = [sample[1] for sample in self.samples]
        return {
            "gpu_util_avg": sum(utils) / len(utils),
            "gpu_util_max": max(utils),
            "gpu_mem_used_max_mib": max(memories),
        }


def _run_hidden(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _ensure_benchmark_weights(
    cfgs: StageConfigs,
    action_count: int,
    work_dir: Path,
    logger: logging.Logger,
) -> tuple[Path, int]:
    """Ensure this disposable work dir has a checkpoint plus an exported best bundle."""
    best = work_dir / "weights" / "best" / "current"
    ckpt_root = work_dir / "ckpt"
    latest = ckpt_root / "latest"
    migrate_legacy_weights(
        best,
        work_dir / "weights" / "test" / "current",
        work_dir / "weights" / "rejected",
        ckpt_root,
        action_count,
        logger,
    )
    if is_valid_bundle(best, action_count):
        manifest = read_bundle_manifest(best, action_count)
        count = MultiActorCritic(
            ModelConfig(**manifest["model_config"]), action_count
        ).parameter_count()
        return best, count
    ensure_dir(best.parent)
    ensure_dir(ckpt_root)
    if not is_valid_checkpoint(latest, action_count):
        staging_ckpt = ckpt_root / ".bootstrap-benchmark-checkpoint"
        safe_rmtree(staging_ckpt, ckpt_root)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfgs.train.seed)
            model = MultiActorCritic(cfgs.train.model, action_count)
        parameter_count = model.parameter_count()
        metadata = {
            "kind": "benchmark-bootstrap",
            "round": 0,
            "created_at": now_iso(),
            "seed": cfgs.train.seed,
            "action_count": action_count,
            "note": "deterministic untrained Transformer for cost benchmarking only",
        }
        try:
            save_checkpoint(
                staging_ckpt, model, cfgs.train.model, action_count, metadata
            )
            commit_checkpoint(ckpt_root, staging_ckpt, 0)
        except BaseException:
            if staging_ckpt.exists():
                safe_rmtree(staging_ckpt, ckpt_root)
            raise
        logger.info("created deterministic benchmark checkpoint at %s", latest)
    else:
        latest_manifest = read_checkpoint_manifest(latest, action_count)
        parameter_count = MultiActorCritic(
            ModelConfig(**latest_manifest["model_config"]), action_count
        ).parameter_count()
    staging_bundle = best.parent / ".bootstrap-benchmark-tmp"
    safe_rmtree(staging_bundle, best.parent)
    try:
        export_weights_from_checkpoint(
            latest,
            staging_bundle,
            action_count,
            metadata={"kind": "benchmark-bootstrap", "round": 0},
        )
        read_bundle_manifest(staging_bundle, action_count)
        if best.exists():
            raise FileExistsError(
                f"best weights appeared during benchmark bootstrap: {best}"
            )
        os.replace(staging_bundle, best)
    except BaseException:
        if staging_bundle.exists():
            safe_rmtree(staging_bundle, best.parent)
        raise
    logger.info("exported deterministic benchmark weights at %s", best)
    return best, parameter_count


def _selfplay_case(
    root: Path,
    work_dir: Path,
    base: SelfplayConfig,
    best_weights: Path,
    action_table: Path,
    depth: int,
    top_k: int,
    search_weight: float,
    epsilon: float,
    workers: int,
    games_per_worker: int,
) -> dict[str, Any]:
    games = workers * games_per_worker
    case_dir = work_dir / "selfplay" / f"d{depth}-w{workers}"
    ensure_dir(case_dir.parent)
    safe_rmtree(case_dir, case_dir.parent)
    cfg = replace(
        base,
        best_weights=best_weights,
        data_current=case_dir / "data",
        replays_dir=case_dir / "replays",
        logs=case_dir / "logs",
        action_table=action_table,
        games_per_round=games,
        workers=workers,
        games_per_shard=games_per_worker,
        seed=base.seed,
        seed_stride=max(base.seed_stride, games),
        threads_per_worker=1,
        search=SearchConfig(
            depth=depth,
            top_k=top_k,
            search_weight=search_weight,
            epsilon=epsilon,
        ),
    )
    cpu_before = _read_cpu_usage_usec()
    started = time.perf_counter()
    manifest = _run_hidden(run_selfplay, cfg, 1, root)
    elapsed = time.perf_counter() - started
    cpu_after = _read_cpu_usage_usec()
    cores, utilization = _cpu_metrics(cpu_before, cpu_after, elapsed)
    samples = int(manifest["samples"])
    return {
        "depth": depth,
        "workers": workers,
        "games": games,
        "samples": samples,
        "samples_per_game": samples / games,
        "seconds": elapsed,
        "games_per_sec": games / elapsed,
        "samples_per_sec": samples / elapsed,
        "cpu_cores_used": cores,
        "cpu_util_percent": utilization,
        "case_dir": str(case_dir),
    }


def _gate_case(
    root: Path,
    work_dir: Path,
    base: GateConfig,
    best_weights: Path,
    action_table: Path,
    depth: int,
    top_k: int,
    search_weight: float,
    workers: int,
    blocks_per_worker: int,
) -> dict[str, Any]:
    # Each block contains the same deal played with the candidate in all 3 roles.
    games = 3 * blocks_per_worker * workers
    case_dir = work_dir / "gate" / f"d{depth}-w{workers}"
    ensure_dir(case_dir.parent)
    safe_rmtree(case_dir, case_dir.parent)
    cfg = replace(
        base,
        best_weights=best_weights,
        test_weights=best_weights,
        rejected_weights=case_dir / "rejected",
        logs=case_dir / "logs",
        action_table=action_table,
        games=games,
        workers=workers,
        threads_per_worker=1,
        seed=base.seed,
        seed_stride=max(base.seed_stride, games),
        win_threshold=0.0,
        search=SearchConfig(
            depth=depth,
            top_k=top_k,
            search_weight=search_weight,
            epsilon=0.0,
        ),
    )
    cpu_before = _read_cpu_usage_usec()
    started = time.perf_counter()
    result = _run_hidden(run_gate, cfg, 1, root)
    elapsed = time.perf_counter() - started
    cpu_after = _read_cpu_usage_usec()
    cores, utilization = _cpu_metrics(cpu_before, cpu_after, elapsed)
    return {
        "depth": depth,
        "workers": workers,
        "games": games,
        "seconds": elapsed,
        "games_per_sec": games / elapsed,
        "candidate_win_rate": result["candidate_win_rate"],
        "cpu_cores_used": cores,
        "cpu_util_percent": utilization,
        "case_dir": str(case_dir),
    }


def _load_training_pool(work_dir: Path, selfplay_results: list[dict[str, Any]]) -> torch.Tensor:
    successful = [row for row in selfplay_results if "case_dir" in row and row.get("samples", 0) > 0]
    if successful:
        preferred = next(
            (row for row in successful if row["depth"] == 1 and row["workers"] == 8),
            successful[0],
        )
        data_current = Path(preferred["case_dir"]) / "data"
    else:
        # Allows reusing a prior benchmark work directory with --skip-selfplay.
        candidates = sorted((work_dir / "selfplay").glob("d*-w*/data/round-*"))
        if not candidates:
            raise RuntimeError(
                "training benchmark needs at least one successful self-play benchmark case"
            )
        preferred_dir = work_dir / "selfplay" / "d1-w8" / "data" / "round-0001"
        chosen_round = preferred_dir if preferred_dir.exists() else candidates[0]
        data_current = chosen_round.parent
    arrays, total, _ = collect_round_shards(data_current, [1])
    chunks: list[bytes] = []
    for array in arrays:
        chunks.append(bytes(memoryview(array).cast("B")))
    raw = torch.frombuffer(bytearray(b"".join(chunks)), dtype=torch.uint8)
    raw = raw.reshape(total, RECORD_BYTES).contiguous()
    return raw


def _train_step(
    model: MultiActorCritic,
    optimizer: torch.optim.Optimizer,
    raw_cpu: torch.Tensor,
    cfg: TrainConfig,
    action_count: int,
    device: torch.device,
) -> float:
    raw = raw_cpu.to(device, non_blocking=True)
    actions, results, positions = decode_training_fields(raw)
    rank_features, global_features = encode_record_batch(raw)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        q_sum = raw.new_zeros((), dtype=torch.float32)
        v_sum = raw.new_zeros((), dtype=torch.float32)
        prob_sum = raw.new_zeros((), dtype=torch.float32)
        for position, actor in enumerate(model.actors):
            indices = (positions == position).nonzero(as_tuple=False).squeeze(1)
            if indices.numel() == 0:
                continue
            group_rank = rank_features.index_select(0, indices)
            group_global = global_features.index_select(0, indices)
            group_action = actions.index_select(0, indices)
            group_target = results.index_select(0, indices)
            q_group, v_group, prob_logits = actor(group_rank, group_global)
            selected_q = q_group.gather(1, group_action.unsqueeze(1)).squeeze(1)
            q_sum = q_sum + F.smooth_l1_loss(
                selected_q.float(), group_target, beta=cfg.huber_beta, reduction="sum"
            )
            v_sum = v_sum + F.smooth_l1_loss(
                v_group.float(), group_target, beta=cfg.huber_beta, reduction="sum"
            )
            prob_sum = prob_sum + F.binary_cross_entropy_with_logits(
                prob_logits.float(), (group_target > 0).float(), reduction="sum"
            )
    batch = raw.shape[0]
    loss = (
        q_sum / batch
        + cfg.value_loss_coef * (v_sum / batch)
        + cfg.prob_loss_coef * (prob_sum / batch)
    )
    if not bool(torch.isfinite(loss).all().item()):
        raise RuntimeError("non-finite benchmark training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.actors.parameters(), cfg.grad_clip_norm)
    optimizer.step()
    return float(loss.detach().item())


def _train_batch_case(
    pool: torch.Tensor,
    cfg: TrainConfig,
    action_count: int,
    batch_size: int,
    warmup_steps: int,
    timed_steps: int,
    seed: int,
) -> dict[str, Any]:
    device = torch.device("cuda")
    torch.manual_seed(seed + batch_size)
    torch.cuda.manual_seed_all(seed + batch_size)
    needed = (warmup_steps + timed_steps) * batch_size
    repeats = math.ceil(needed / pool.shape[0])
    dataset_tensor = pool.repeat((repeats, 1))[:needed].contiguous()
    loader = DataLoader(
        TensorDataset(dataset_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + batch_size),
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
        persistent_workers=cfg.num_workers > 0,
    )
    model = MultiActorCritic(cfg.model, action_count).to(device).train()
    optimizer = torch.optim.AdamW(
        model.actors.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    iterator = iter(loader)

    def next_raw() -> torch.Tensor:
        batch = next(iterator)
        return batch[0] if isinstance(batch, (list, tuple)) else batch

    for _ in range(warmup_steps):
        _train_step(model, optimizer, next_raw(), cfg, action_count, device)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    cpu_before = _read_cpu_usage_usec()
    started = time.perf_counter()
    with GpuSampler() as sampler:
        for _ in range(timed_steps):
            _train_step(model, optimizer, next_raw(), cfg, action_count, device)
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    cpu_after = _read_cpu_usage_usec()
    cores, utilization = _cpu_metrics(cpu_before, cpu_after, elapsed)
    samples = timed_steps * batch_size
    result = {
        "batch_size": batch_size,
        "timed_steps": timed_steps,
        "warmup_steps": warmup_steps,
        "samples": samples,
        "seconds": elapsed,
        "samples_per_sec": samples / elapsed,
        "ms_per_step": elapsed * 1000.0 / timed_steps,
        "cpu_cores_used": cores,
        "cpu_util_percent": utilization,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 * 1024),
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 * 1024),
        **sampler.summary(),
    }
    del iterator
    del loader
    del model
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _environment(action_count: int, parameter_count: int) -> dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    total_memory = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else None
    )
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu_name,
        "gpu_memory_gib": total_memory,
        "cpu_quota_cores": _read_cpu_quota_cores(),
        "action_count": action_count,
        "parameters_per_bundle": parameter_count,
    }


def _format(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# SakuraDou benchmark (auto-generated)")
    lines.append("")
    lines.append(f"- Created: {report['created_at']}")
    env = report["environment"]
    lines.append(f"- Host: `{env['hostname']}`; GPU: {env['gpu']} ({_format(env['gpu_memory_gib'], 1)} GiB)")
    lines.append(f"- PyTorch: {env['torch']} (CUDA {env['torch_cuda']}); CPU quota: {_format(env['cpu_quota_cores'], 1)} cores")
    lines.append(
        f"- Model bundle: {env.get('parameters_per_bundle', env.get('parameters_per_three_actor_model', 0)):,} parameters "
        f"(play + bid); action count: {env['action_count']}"
    )
    lines.append("")
    lines.append("## Self-play (C++ workers, one game per worker at a time)")
    lines.append("")
    lines.append("| Depth | Workers / concurrent games | Games | Seconds | Games/s | Decisions/s | CPU cores | CPU util % |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["selfplay"]:
        if "error" in row:
            lines.append(f"| {row['depth']} | {row['workers']} | - | - | - | - | - | ERROR: {row['error']} |")
        else:
            lines.append(
                f"| {row['depth']} | {row['workers']} | {row['games']} | {row['seconds']:.2f} | "
                f"{row['games_per_sec']:.3f} | {row['samples_per_sec']:.1f} | "
                f"{_format(row['cpu_cores_used'], 2)} | {_format(row['cpu_util_percent'], 1)} |"
            )
    lines.append("")
    lines.append("## Gate (C++ workers, paired role deals, candidate == best for cost measurement)")
    lines.append("")
    lines.append("| Depth | Workers | Games | Seconds | Games/s | CPU cores | CPU util % |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["gate"]:
        if "error" in row:
            lines.append(f"| {row['depth']} | {row['workers']} | - | - | - | - | ERROR: {row['error']} |")
        else:
            lines.append(
                f"| {row['depth']} | {row['workers']} | {row['games']} | {row['seconds']:.2f} | "
                f"{row['games_per_sec']:.3f} | {_format(row['cpu_cores_used'], 2)} | "
                f"{_format(row['cpu_util_percent'], 1)} |"
            )
    lines.append("")
    lines.append("## GPU training (CUDA bfloat16, fixed samples per batch sweep)")
    lines.append("")
    lines.append("| Batch | Timed steps | Samples | Seconds | Samples/s | ms/step | GPU util avg % | GPU util max % | nvidia-smi mem max MiB | Torch peak alloc MiB |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["train"]:
        if "error" in row:
            lines.append(f"| {row['batch_size']} | - | - | - | - | - | - | - | - | ERROR: {row['error']} |")
        else:
            lines.append(
                f"| {row['batch_size']} | {row['timed_steps']} | {row['samples']} | {row['seconds']:.2f} | "
                f"{row['samples_per_sec']:.1f} | {row['ms_per_step']:.2f} | "
                f"{_format(row['gpu_util_avg'], 1)} | {_format(row['gpu_util_max'], 1)} | "
                f"{_format(row['gpu_mem_used_max_mib'], 0)} | {_format(row['torch_peak_allocated_mib'], 0)} |"
            )
    if report.get("errors"):
        lines.append("")
        lines.append("## Errors")
        lines.extend(f"- {error}" for error in report["errors"])
    lines.append("")
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.root).resolve()
    work_dir = Path(args.work_dir).resolve()
    output = Path(args.output).resolve()
    markdown_path = (
        Path(args.markdown).resolve()
        if args.markdown
        else output.with_suffix(".md")
    )
    ensure_dir(output.parent)
    ensure_dir(markdown_path.parent)
    ensure_dir(work_dir.parent)
    if not args.reuse_workdir:
        safe_rmtree(work_dir, work_dir.parent)
    ensure_dir(work_dir)
    logger = setup_logger("benchmark")
    cfgs = load_all_configs(root / "config", root)
    action_table_file = load_action_table(cfgs.train.action_table)
    action_count = action_table_file.count
    best_weights, parameter_count = _ensure_benchmark_weights(
        cfgs, action_count, work_dir, logger
    )
    report: dict[str, Any] = {
        "format": "sakuradou-benchmark-v1",
        "created_at": now_iso(),
        "parameters": {
            "selfplay_games_per_worker": args.games_per_worker,
            "gate_blocks_per_worker": args.gate_blocks_per_worker,
            "depths": args.depth_values,
            "gate_depths": args.gate_depth_values,
            "workers": args.worker_values,
            "train_batches": args.batch_values,
            "train_target_samples": args.train_samples,
            "train_min_timed_steps": args.min_timed_steps,
            "train_warmup_steps": args.warmup_steps,
            "train_num_workers": cfgs.train.num_workers,
            "train_amp_dtype": "bfloat16",
            "selfplay_top_k": cfgs.selfplay.search.top_k,
            "selfplay_search_weight": cfgs.selfplay.search.search_weight,
            "selfplay_epsilon": cfgs.selfplay.search.epsilon,
            "gate_top_k": cfgs.gate.search.top_k,
            "gate_search_weight": cfgs.gate.search.search_weight,
            "bidding_mode": cfgs.selfplay.bidding.mode,
            "bid_gate_epsilon": cfgs.gate.bidding.epsilon,
            "action_table_sha256": action_table_file.sha256,
        },
        "environment": _environment(action_count, parameter_count),
        "selfplay": [],
        "gate": [],
        "train": [],
        "errors": [],
    }
    try:
        if not args.skip_selfplay:
            for depth in args.depth_values:
                for workers in args.worker_values:
                    logger.info(
                        "selfplay benchmark | depth=%d workers=%d games=%d",
                        depth,
                        workers,
                        workers * args.games_per_worker,
                    )
                    try:
                        row = _selfplay_case(
                            root,
                            work_dir,
                            cfgs.selfplay,
                            best_weights,
                            action_table_file.path,
                            depth,
                            cfgs.selfplay.search.top_k,
                            cfgs.selfplay.search.search_weight,
                            cfgs.selfplay.search.epsilon,
                            workers,
                            args.games_per_worker,
                        )
                    except Exception as error:
                        logger.exception("selfplay benchmark case failed")
                        row = {"depth": depth, "workers": workers, "error": str(error)}
                        report["errors"].append(f"selfplay d{depth} w{workers}: {error}")
                    report["selfplay"].append(row)
                    logger.info("selfplay benchmark result | %s", row)
                    atomic_write_json(output, report)

        if not args.skip_gate:
            for depth in args.gate_depth_values:
                for workers in args.worker_values:
                    logger.info(
                        "gate benchmark | depth=%d workers=%d games=%d",
                        depth,
                        workers,
                        workers * args.gate_blocks_per_worker * 3,
                    )
                    try:
                        row = _gate_case(
                            root,
                            work_dir,
                            cfgs.gate,
                            best_weights,
                            action_table_file.path,
                            depth,
                            cfgs.gate.search.top_k,
                            cfgs.gate.search.search_weight,
                            workers,
                            args.gate_blocks_per_worker,
                        )
                    except Exception as error:
                        logger.exception("gate benchmark case failed")
                        row = {"depth": depth, "workers": workers, "error": str(error)}
                        report["errors"].append(f"gate d{depth} w{workers}: {error}")
                    report["gate"].append(row)
                    logger.info("gate benchmark result | %s", row)
                    atomic_write_json(output, report)

        if not args.skip_train:
            try:
                pool = _load_training_pool(work_dir, report["selfplay"])
                logger.info(
                    "training benchmark | pool=%d records | num_workers=%d | batches=%s",
                    pool.shape[0],
                    cfgs.train.num_workers,
                    args.batch_values,
                )
                for batch_size in args.batch_values:
                    timed_steps = max(
                        args.min_timed_steps,
                        math.ceil(args.train_samples / batch_size),
                    )
                    logger.info(
                        "training benchmark | batch=%d timed_steps=%d",
                        batch_size,
                        timed_steps,
                    )
                    try:
                        row = _train_batch_case(
                            pool,
                            cfgs.train,
                            action_count,
                            batch_size,
                            args.warmup_steps,
                            timed_steps,
                            cfgs.train.seed,
                        )
                    except Exception as error:
                        logger.exception("training benchmark case failed")
                        row = {"batch_size": batch_size, "error": str(error)}
                        report["errors"].append(f"train batch {batch_size}: {error}")
                        torch.cuda.empty_cache()
                    report["train"].append(row)
                    logger.info("training benchmark result | %s", row)
                    atomic_write_json(output, report)
            except Exception as error:
                logger.exception("training benchmark could not start")
                report["errors"].append(f"train setup: {error}")
    finally:
        atomic_write_json(output, report)
        markdown_path.write_text(_markdown(report), encoding="utf-8")
        if not args.keep_workdir:
            safe_rmtree(work_dir, work_dir.parent)
        logger.info("benchmark report written to %s and %s", output, markdown_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SakuraDou throughput benchmark")
    parser.add_argument("--root", default=str(ROOT), help="SakuraDou project root")
    parser.add_argument("--work-dir", default="/tmp/sakuradou-benchmark", help="disposable benchmark artifacts")
    parser.add_argument("--output", default="benchmarks/benchmark-results.json")
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--games-per-worker", type=int, default=3)
    parser.add_argument("--gate-blocks-per-worker", type=int, default=1)
    parser.add_argument("--depths", type=_int_list, default=_int_list("0,1,2"))
    parser.add_argument("--gate-depths", type=_int_list, default=_int_list("0,1,2"))
    parser.add_argument("--workers", type=_int_list, default=_int_list("4,8,12,16"))
    parser.add_argument("--batches", type=_int_list, default=_int_list("256,512,1024,2048,4096,8192"))
    parser.add_argument("--train-samples", type=int, default=65536)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--min-timed-steps", type=int, default=8)
    parser.add_argument("--skip-selfplay", action="store_true")
    parser.add_argument("--skip-gate", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--reuse-workdir", action="store_true")
    parser.add_argument("--keep-workdir", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.games_per_worker < 1 or args.gate_blocks_per_worker < 1:
        parser.error("games/blocks per worker must be >= 1")
    for name in ("workers",):
        if not getattr(args, name):
            parser.error(f"--{name} must not be empty")
    if args.workers != sorted(set(args.workers)):
        parser.error("--workers must be strictly increasing and unique")
    if not args.skip_selfplay and not args.depths:
        parser.error("--depths must not be empty unless --skip-selfplay")
    if not args.skip_gate and not args.gate_depths:
        parser.error("--gate-depths must not be empty unless --skip-gate")
    if not args.skip_train and not args.batches:
        parser.error("--batches must not be empty unless --skip-train")
    if args.train_samples < 1 or args.warmup_steps < 0 or args.min_timed_steps < 1:
        parser.error("invalid training sample/step settings")
    args.depth_values = args.depths
    args.gate_depth_values = args.gate_depths
    args.worker_values = args.workers
    args.batch_values = args.batches
    # Make the default output path relative to the project root, not caller CWD.
    if not Path(args.output).is_absolute():
        args.output = str(Path(args.root) / args.output)
    if args.markdown is not None and not Path(args.markdown).is_absolute():
        args.markdown = str(Path(args.root) / args.markdown)
    if not torch.cuda.is_available() and not args.skip_train:
        parser.error("CUDA is unavailable; use --skip-train or fix the GPU environment")
    return 0 if run_benchmark(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
