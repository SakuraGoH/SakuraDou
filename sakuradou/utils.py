"""Small filesystem and metadata helpers shared by pipeline stages."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_within(path: Path, parent: Path) -> bool:
    path = path.resolve(strict=False)
    parent = parent.resolve(strict=False)
    return path != parent and parent in path.parents


def safe_rmtree(path: Path, allowed_parent: Path, *, must_exist: bool = False) -> bool:
    """Delete a directory only when it is strictly inside an expected parent."""
    path = Path(path)
    if not path.exists():
        if must_exist:
            raise FileNotFoundError(f"expected directory does not exist: {path}")
        return False
    if path.is_symlink():
        raise RuntimeError(f"refusing to recursively delete a symlink: {path}")
    if not path.is_dir():
        raise RuntimeError(f"refusing to recursively delete a non-directory: {path}")
    if not _is_within(path, Path(allowed_parent)):
        raise RuntimeError(
            f"refusing to delete {path}: it is not inside {allowed_parent}"
        )
    shutil.rmtree(path)
    return True

