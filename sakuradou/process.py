"""Managed C++ worker processes with line-timestamped log forwarding."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class WorkerSpec:
    label: str
    argv: Sequence[str]


def worker_environment(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_workers(
    specs: Sequence[WorkerSpec],
    env: dict[str, str],
    logger: logging.Logger,
    on_line: Callable[[str, str], bool | None] | None = None,
) -> None:
    """Run C++ workers and verify exit.

    ``on_line`` may return False to keep a raw protocol line (for example a
    per-game C++ GAME line) out of the foreground log while still handling it.
    """
    if not specs:
        raise ValueError("no workers requested")
    processes: list[tuple[WorkerSpec, subprocess.Popen[str]]] = []
    threads: list[threading.Thread] = []
    hook_errors: list[str] = []

    def pump(spec: WorkerSpec, process: subprocess.Popen[str]) -> None:
        try:
            assert process.stdout is not None
            for raw in process.stdout:
                line = raw.rstrip("\r\n")
                keep_line = True
                if on_line is not None:
                    try:
                        if on_line(spec.label, line) is False:
                            keep_line = False
                    except Exception as error:  # keep draining the pipe
                        hook_errors.append(f"{spec.label}: line handler failed: {error}")
                if keep_line:
                    if line:
                        logger.info("[%s] %s", spec.label, line)
                    else:
                        logger.info("[%s] <empty line>", spec.label)
        except Exception as error:
            hook_errors.append(f"{spec.label}: stdout reader failed: {error}")
        finally:
            try:
                if process.stdout is not None:
                    process.stdout.close()
            except Exception:
                pass

    def terminate_all() -> None:
        for _, process in processes:
            if process.poll() is None:
                try:
                    process.terminate()
                except Exception:
                    pass
        for _, process in processes:
            try:
                process.wait(timeout=5)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
        for thread in threads:
            thread.join(timeout=5)

    try:
        for spec in specs:
            logger.debug(
                "[%s] launching %s %s",
                spec.label,
                Path(spec.argv[0]).name,
                " ".join(str(part) for part in spec.argv[1:]),
            )
            process = subprocess.Popen(
                [str(part) for part in spec.argv],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            processes.append((spec, process))
            thread = threading.Thread(
                target=pump, args=(spec, process), daemon=True, name=f"log-{spec.label}"
            )
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
    except BaseException:
        terminate_all()
        raise

    return_codes: list[tuple[str, int]] = []
    for spec, process in processes:
        try:
            return_code = process.wait(timeout=30)
        except BaseException:
            terminate_all()
            raise
        return_codes.append((spec.label, return_code))
        if return_code != 0:
            logger.error("[%s] exited with code %d", spec.label, return_code)
    if hook_errors:
        raise RuntimeError("worker output handling failed: " + "; ".join(hook_errors[:5]))
    failed = [f"{label}={code}" for label, code in return_codes if code != 0]
    if failed:
        raise RuntimeError("worker process failure: " + ", ".join(failed))
