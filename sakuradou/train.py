"""Training stage: shuffled data window -> Transformer candidate weights."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .checkpoint import (
    commit_checkpoint,
    export_weights_from_checkpoint,
    load_model_from_checkpoint,
    read_bundle_manifest,
    read_checkpoint_manifest,
    recover_checkpoint_store,
    save_checkpoint,
)
from .config import TrainConfig
from .dataset import BidRecordDataset, RecordDataset
from .features import (
    BID_ACTION_COUNT,
    decode_bid_fields,
    decode_training_fields,
    encode_bid_batch,
    encode_record_batch,
)
from .logging_utils import log_exception, setup_logger
from .storage import (
    is_valid_round_dir,
    load_action_table,
    prepare_shuffled,
    round_dir,
    round_name,
)
from .utils import ensure_dir, now_iso, safe_rmtree


def _learning_rate(
    step_index: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step_index < warmup_steps:
        return base_lr * float(step_index + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr
    progress = (step_index - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _train_bid_actor(
    model,
    cfg: TrainConfig,
    shuffle_manifest: dict[str, Any],
    round_number: int,
    device: torch.device,
    use_cuda: bool,
    autocast_enabled: bool,
    seed: int,
    logger,
) -> dict[str, Any]:
    """Train the shared bidding actor on the shuffled .bds snapshot."""
    bid_file = (
        round_dir(cfg.data_shuffled, round_number)
        / shuffle_manifest["bid_train_file"]
    )
    dataset = BidRecordDataset(bid_file)
    generator = torch.Generator()
    generator.manual_seed(seed + 777)
    loader = DataLoader(
        dataset,
        batch_size=cfg.bid_train.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and use_cuda,
        drop_last=False,
        persistent_workers=cfg.num_workers > 0,
    )
    batch_cfg = cfg.bid_train
    model.eval()
    model.bid_actor.train()
    optimizer = torch.optim.AdamW(
        model.bid_actor.parameters(),
        lr=batch_cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    batches_per_epoch = len(loader)
    available_steps = batch_cfg.epochs * batches_per_epoch
    total_steps = (
        min(batch_cfg.max_steps, available_steps)
        if batch_cfg.max_steps > 0
        else available_steps
    )
    if total_steps <= 0:
        raise RuntimeError("bid training schedule has zero optimizer steps")
    logger.info(
        "starting bid training | round=%s | samples=%d | batch_size=%d | "
        "epochs=%d | max_steps=%d | optimizer_steps=%d | parameters=%d",
        round_name(round_number),
        len(dataset),
        batch_cfg.batch_size,
        batch_cfg.epochs,
        batch_cfg.max_steps,
        total_steps,
        sum(p.numel() for p in model.bid_actor.parameters()),
    )
    optimizer_steps = 0
    samples_seen = 0
    epoch = 0
    epoch_loss_sum = epoch_q_sum = epoch_v_sum = epoch_p_sum = 0.0
    total_loss_sum = total_q_sum = total_v_sum = total_p_sum = 0.0
    total_batches = 0
    all_batches = 0
    started = time.perf_counter()
    stop_training = False
    for epoch in range(1, batch_cfg.epochs + 1):
        epoch_loss_sum = epoch_q_sum = epoch_v_sum = epoch_p_sum = 0.0
        epoch_batches = 0
        epoch_samples = 0
        epoch_started = time.perf_counter()
        for raw_cpu in loader:
            raw = raw_cpu.to(device, non_blocking=use_cuda)
            actions, results, seats = decode_bid_fields(raw)
            if bool(((seats < 0) | (seats > 2)).any().item()):
                raise RuntimeError("bid training record has an invalid seat")
            if bool(((actions < 0) | (actions >= BID_ACTION_COUNT)).any().item()):
                raise RuntimeError("bid training record has an invalid action id")
            rank_features, global_features = encode_bid_batch(raw)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                q_values, value, prob_logits = model.bid_actor(
                    rank_features, global_features
                )
                selected_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
                q_loss = F.smooth_l1_loss(
                    selected_q.float(),
                    results,
                    beta=cfg.huber_beta,
                    reduction="mean",
                )
                v_loss = F.smooth_l1_loss(
                    value.float(), results, beta=cfg.huber_beta, reduction="mean"
                )
                p_loss = F.binary_cross_entropy_with_logits(
                    prob_logits.float(), (results > 0).float(), reduction="mean"
                )
            loss = (
                q_loss
                + cfg.value_loss_coef * v_loss
                + cfg.prob_loss_coef * p_loss
            )
            if not bool(torch.isfinite(loss).all().item()):
                raise RuntimeError("non-finite bid training loss")
            lr = _learning_rate(
                optimizer_steps,
                total_steps,
                batch_cfg.learning_rate,
                batch_cfg.warmup_steps,
                batch_cfg.min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.bid_actor.parameters(), cfg.grad_clip_norm
            )
            optimizer.step()
            optimizer_steps += 1
            batch = raw.shape[0]
            batch_loss = float(loss.detach().item())
            batch_q = float(q_loss.detach().item())
            batch_v = float(v_loss.detach().item())
            batch_p = float(p_loss.detach().item())
            epoch_loss_sum += batch_loss
            epoch_q_sum += batch_q
            epoch_v_sum += batch_v
            epoch_p_sum += batch_p
            epoch_batches += 1
            epoch_samples += batch
            total_loss_sum += batch_loss
            total_q_sum += batch_q
            total_v_sum += batch_v
            total_p_sum += batch_p
            total_batches += 1
            samples_seen += batch
            all_batches += 1
            if optimizer_steps % batch_cfg.log_interval == 0:
                logger.info(
                    "bid_step=%d/%d | loss=%.6f | q_loss=%.6f | v_loss=%.6f | "
                    "prob_loss=%.6f | "
                    "lr=%.6g | samples=%d | elapsed=%.1fs",
                    optimizer_steps,
                    total_steps,
                    batch_loss,
                    batch_q,
                    batch_v,
                    batch_p,
                    lr,
                    samples_seen,
                    time.perf_counter() - started,
                )
            if optimizer_steps >= total_steps:
                stop_training = True
                break
        if epoch_batches > 0:
            logger.info(
                "bid_epoch=%d/%d | batches=%d | samples=%d | loss=%.6f | "
                "q_loss=%.6f | v_loss=%.6f | prob_loss=%.6f | epoch_time=%.2fs",
                epoch,
                batch_cfg.epochs,
                epoch_batches,
                epoch_samples,
                epoch_loss_sum / epoch_batches,
                epoch_q_sum / epoch_batches,
                epoch_v_sum / epoch_batches,
                epoch_p_sum / epoch_batches,
                time.perf_counter() - epoch_started,
            )
        if stop_training:
            break
    if optimizer_steps != total_steps:
        raise RuntimeError(
            f"bid training ended after {optimizer_steps} steps, expected {total_steps}"
        )
    logger.info(
        "bid optimization finished | optimizer_steps=%d | samples_seen=%d | "
        "epochs_seen=%d | avg_loss=%.6f | avg_prob_loss=%.6f | elapsed=%.1fs",
        optimizer_steps,
        samples_seen,
        epoch,
        total_loss_sum / max(1, total_batches),
        total_p_sum / max(1, total_batches),
        time.perf_counter() - started,
    )
    del loader
    del dataset
    model.eval()
    return {
        "bid_optimizer_steps": optimizer_steps,
        "bid_epochs_seen": epoch,
        "bid_samples_seen": samples_seen,
        "bid_avg_loss": total_loss_sum / max(1, total_batches),
        "bid_avg_q_loss": total_q_sum / max(1, total_batches),
        "bid_avg_v_loss": total_v_sum / max(1, total_batches),
        "bid_avg_prob_loss": total_p_sum / max(1, total_batches),
    }


def run_training(cfg: TrainConfig, round_number: int, root: Path) -> dict[str, Any]:
    logger = setup_logger(
        "train", cfg.logs / f"{round_name(round_number)}.log", append=True
    )
    staging: Path | None = None
    checkpoint_staging: Path | None = None
    try:
        use_cuda = cfg.device == "cuda"
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError("[train] device=cuda but CUDA is not available")
        device = torch.device("cuda" if use_cuda else "cpu")
        action_table = load_action_table(cfg.action_table)
        if action_table.count != 26_143:
            logger.warning(
                "action table count is %d; model metadata will record this value",
                action_table.count,
            )
        if not is_valid_round_dir(
            round_dir(cfg.data_current, round_number), round_number
        ):
            raise FileNotFoundError(
                f"self-play data for {round_name(round_number)} is missing or invalid"
            )
        if cfg.test_weights.exists():
            raise FileExistsError(
                f"test weights already exist: {cfg.test_weights}; "
                "run the gate stage before training a new candidate"
            )

        seed = cfg.seed + round_number
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if use_cuda:
            torch.cuda.manual_seed_all(seed)

        shuffle_manifest = prepare_shuffled(cfg, round_number, logger)
        train_file = round_dir(cfg.data_shuffled, round_number) / shuffle_manifest["train_file"]
        dataset = RecordDataset(train_file)

        recover_checkpoint_store(cfg.ckpt_dir)
        latest_checkpoint = cfg.ckpt_dir / "latest"
        model, checkpoint_manifest = load_model_from_checkpoint(
            latest_checkpoint, action_table.count, device="cpu"
        )
        model.to(device)
        model.train()
        logger.info(
            "starting training | round=%s | init_checkpoint=%s | "
            "init_checkpoint_round=%s | samples=%d | "
            "source_rounds=%s | device=%s | amp=%s | parameters=%d | "
            "batch_size=%d | grad_accum=%d | epochs=%d | max_steps=%d",
            round_name(round_number),
            latest_checkpoint,
            checkpoint_manifest["round"],
            len(dataset),
            shuffle_manifest["source_rounds"],
            cfg.device,
            cfg.amp and use_cuda,
            model.parameter_count(),
            cfg.batch_size,
            cfg.grad_accum_steps,
            cfg.epochs,
            cfg.max_steps,
        )

        generator = torch.Generator()
        generator.manual_seed(seed)
        loader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory and use_cuda,
            drop_last=False,
            persistent_workers=cfg.num_workers > 0,
        )
        optimizer = torch.optim.AdamW(
            model.actors.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        batches_per_epoch = len(loader)
        optimizer_steps_per_epoch = math.ceil(
            batches_per_epoch / cfg.grad_accum_steps
        )
        available_steps = cfg.epochs * optimizer_steps_per_epoch
        if cfg.max_steps > 0:
            total_steps = min(cfg.max_steps, available_steps)
        else:
            total_steps = available_steps
        if total_steps <= 0:
            raise RuntimeError("training schedule has zero optimizer steps")
        if cfg.max_steps > available_steps:
            logger.warning(
                "max_steps=%d exceeds steps available in %d epoch(s) (%d); "
                "training will stop after %d steps",
                cfg.max_steps,
                cfg.epochs,
                available_steps,
                available_steps,
            )

        autocast_enabled = bool(cfg.amp and use_cuda)
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps = 0
        micro_batches = 0
        samples_seen = 0
        epoch = 0
        accum_loss = 0.0
        accum_q = 0.0
        accum_v = 0.0
        accum_p = 0.0
        accum_batches = 0
        overall_q = 0.0
        overall_v = 0.0
        overall_p = 0.0
        overall_loss = 0.0
        overall_batches = 0
        started = time.perf_counter()
        last_log_time = started
        stop_training = False

        for epoch in range(1, cfg.epochs + 1):
            epoch_loss = 0.0
            epoch_q = 0.0
            epoch_v = 0.0
            epoch_p = 0.0
            epoch_batches = 0
            epoch_samples = 0
            epoch_started = time.perf_counter()
            for batch_index, raw_cpu in enumerate(loader, start=1):
                raw = raw_cpu.to(device, non_blocking=use_cuda)
                actions, results, positions = decode_training_fields(raw)
                if bool(((positions < 0) | (positions > 2)).any().item()):
                    raise RuntimeError("training record has an invalid position")
                if bool((actions >= action_table.count).any().item()):
                    raise RuntimeError("training record has an out-of-range action id")
                rank_features, global_features = encode_record_batch(raw)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=autocast_enabled,
                ):
                    q_sum = raw.new_zeros((), dtype=torch.float32)
                    v_sum = raw.new_zeros((), dtype=torch.float32)
                    prob_sum = raw.new_zeros((), dtype=torch.float32)
                    for position, actor in enumerate(model.actors):
                        indices = (
                            (positions == position)
                            .nonzero(as_tuple=False)
                            .squeeze(1)
                        )
                        if indices.numel() == 0:
                            continue
                        group_rank = rank_features.index_select(0, indices)
                        group_global = global_features.index_select(0, indices)
                        group_action = actions.index_select(0, indices)
                        group_target = results.index_select(0, indices)
                        q_group, v_group, prob_logits = actor(
                            group_rank, group_global
                        )
                        selected_q = q_group.gather(
                            1, group_action.unsqueeze(1)
                        ).squeeze(1)
                        q_sum = q_sum + F.smooth_l1_loss(
                            selected_q.float(),
                            group_target,
                            beta=cfg.huber_beta,
                            reduction="sum",
                        )
                        v_sum = v_sum + F.smooth_l1_loss(
                            v_group.float(),
                            group_target,
                            beta=cfg.huber_beta,
                            reduction="sum",
                        )
                        prob_sum = prob_sum + F.binary_cross_entropy_with_logits(
                            prob_logits.float(),
                            (group_target > 0).float(),
                            reduction="sum",
                        )
                batch_size = raw.shape[0]
                q_loss = q_sum / batch_size
                v_loss = v_sum / batch_size
                prob_loss = prob_sum / batch_size
                loss = (
                    q_loss
                    + cfg.value_loss_coef * v_loss
                    + cfg.prob_loss_coef * prob_loss
                )
                if not bool(torch.isfinite(loss).all().item()):
                    raise RuntimeError(
                        f"non-finite training loss at optimizer step {optimizer_steps + 1}"
                    )
                (loss / cfg.grad_accum_steps).backward()

                q_value = float(q_loss.detach().item())
                v_value = float(v_loss.detach().item())
                p_value = float(prob_loss.detach().item())
                loss_value = float(loss.detach().item())
                accum_loss += loss_value
                accum_q += q_value
                accum_v += v_value
                accum_p += p_value
                accum_batches += 1
                epoch_loss += loss_value
                epoch_q += q_value
                epoch_v += v_value
                epoch_p += p_value
                epoch_batches += 1
                epoch_samples += batch_size
                micro_batches += 1
                samples_seen += batch_size

                is_boundary = (
                    batch_index % cfg.grad_accum_steps == 0
                    or batch_index == batches_per_epoch
                )
                if not is_boundary:
                    continue

                lr = _learning_rate(
                    optimizer_steps,
                    total_steps,
                    cfg.learning_rate,
                    cfg.warmup_steps,
                    cfg.min_lr_ratio,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(
                    model.actors.parameters(), cfg.grad_clip_norm
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1

                step_loss = accum_loss / accum_batches
                step_q = accum_q / accum_batches
                step_v = accum_v / accum_batches
                step_p = accum_p / accum_batches
                overall_loss += accum_loss
                overall_q += accum_q
                overall_v += accum_v
                overall_p += accum_p
                overall_batches += accum_batches
                accum_loss = accum_q = accum_v = accum_p = 0.0
                accum_batches = 0

                if optimizer_steps % cfg.log_interval == 0:
                    now = time.perf_counter()
                    elapsed = max(1e-9, now - last_log_time)
                    logger.info(
                        "step=%d/%d | loss=%.6f | q_loss=%.6f | v_loss=%.6f | "
                        "prob_loss=%.6f | "
                        "lr=%.6g | samples=%d | speed=%.1f samples/s | elapsed=%.1fs",
                        optimizer_steps,
                        total_steps,
                        step_loss,
                        step_q,
                        step_v,
                        step_p,
                        lr,
                        samples_seen,
                        cfg.batch_size * cfg.grad_accum_steps * cfg.log_interval
                        / elapsed,
                        time.perf_counter() - started,
                    )
                    last_log_time = now

                if optimizer_steps >= total_steps:
                    stop_training = True
                    break

            if epoch_batches > 0:
                logger.info(
                    "epoch=%d/%d | batches=%d | samples=%d | loss=%.6f | "
                    "q_loss=%.6f | v_loss=%.6f | prob_loss=%.6f | "
                    "optimizer_steps=%d | epoch_time=%.2fs",
                    epoch,
                    cfg.epochs,
                    epoch_batches,
                    epoch_samples,
                    epoch_loss / epoch_batches,
                    epoch_q / epoch_batches,
                    epoch_v / epoch_batches,
                    epoch_p / epoch_batches,
                    optimizer_steps,
                    time.perf_counter() - epoch_started,
                )
            if stop_training:
                break

        if optimizer_steps != total_steps:
            raise RuntimeError(
                f"training ended after {optimizer_steps} steps, expected {total_steps}"
            )
        elapsed = time.perf_counter() - started
        final_q = overall_q / max(1, overall_batches)
        final_v = overall_v / max(1, overall_batches)
        final_loss = overall_loss / max(1, overall_batches)
        final_p = overall_p / max(1, overall_batches)
        logger.info(
            "optimization finished | optimizer_steps=%d | samples_seen=%d | "
            "epochs_seen=%d | avg_loss=%.6f | avg_q_loss=%.6f | avg_v_loss=%.6f | "
            "avg_prob_loss=%.6f | "
            "elapsed=%.1fs",
            optimizer_steps,
            samples_seen,
            epoch,
            final_loss,
            final_q,
            final_v,
            final_p,
            elapsed,
        )
        # Release worker-backed DataLoader resources before the serialisation step.
        del loader
        del dataset
        bid_metrics = _train_bid_actor(
            model,
            cfg,
            shuffle_manifest,
            round_number,
            device,
            use_cuda,
            autocast_enabled,
            seed,
            logger,
        )
        model.eval()

        metadata = {
            "kind": "train",
            "round": round_number,
            "created_at": now_iso(),
            "source_rounds": shuffle_manifest["source_rounds"],
            "samples": shuffle_manifest["samples"],
            "bid_samples": shuffle_manifest["bid_samples"],
            "total_source_samples": shuffle_manifest["total_source_samples"],
            "total_source_bid_samples": shuffle_manifest["total_source_bid_samples"],
            "shuffled_sha256": shuffle_manifest["sha256"],
            "bid_shuffled_sha256": shuffle_manifest["bid_sha256"],
            "optimizer_steps": optimizer_steps,
            "epochs_seen": epoch,
            "samples_seen": samples_seen,
            "avg_loss": final_loss,
            "avg_q_loss": final_q,
            "avg_v_loss": final_v,
            "avg_prob_loss": final_p,
            "source_checkpoint_round": checkpoint_manifest["round"],
            "seed": seed,
            "device": cfg.device,
            "amp": autocast_enabled,
            **bid_metrics,
        }
        ensure_dir(cfg.ckpt_dir)
        checkpoint_staging = cfg.ckpt_dir / f".staging-{round_name(round_number)}"
        safe_rmtree(checkpoint_staging, cfg.ckpt_dir)
        save_checkpoint(
            checkpoint_staging,
            model,
            cfg.model,
            action_table.count,
            metadata,
        )
        read_checkpoint_manifest(checkpoint_staging, action_table.count)
        history_dir, latest_checkpoint = commit_checkpoint(
            cfg.ckpt_dir, checkpoint_staging, round_number
        )
        checkpoint_staging = None
        logger.info(
            "training checkpoint updated (gate-independent) | round=%s | "
            "history=%s | latest=%s",
            round_name(round_number),
            history_dir,
            latest_checkpoint,
        )
        test_parent = cfg.test_weights.parent
        ensure_dir(test_parent)
        staging = test_parent / f".staging-{round_name(round_number)}"
        safe_rmtree(staging, test_parent)
        export_weights_from_checkpoint(
            latest_checkpoint,
            staging,
            action_table.count,
            metadata=dict(metadata),
        )
        read_bundle_manifest(staging, action_table.count)
        if cfg.test_weights.exists():
            raise FileExistsError(
                f"test weights appeared during training: {cfg.test_weights}"
            )
        os.replace(staging, cfg.test_weights)
        staging = None
        logger.info(
            "test weights exported from checkpoint for gate | round=%s | path=%s | samples=%d | "
            "bid_samples=%d | optimizer_steps=%d | bid_optimizer_steps=%d",
            round_name(round_number),
            cfg.test_weights,
            shuffle_manifest["samples"],
            shuffle_manifest["bid_samples"],
            optimizer_steps,
            bid_metrics["bid_optimizer_steps"],
        )
        return metadata
    except BaseException:
        log_exception(logger, prefix="training failed")
        if checkpoint_staging is not None and checkpoint_staging.exists():
            try:
                safe_rmtree(checkpoint_staging, checkpoint_staging.parent)
            except Exception:
                pass
        if staging is not None:
            try:
                if staging.exists():
                    safe_rmtree(staging, staging.parent)
            except Exception:
                pass
        raise
