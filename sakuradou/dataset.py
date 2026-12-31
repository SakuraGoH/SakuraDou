"""Shuffled .sds record dataset used by Python training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import BID_RECORD_BYTES, RECORD_BYTES


class RecordDataset(Dataset):
    """Memory-mapped records; each item is a copied 96-byte uint8 vector."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"shuffled training data not found: {self.path}")
        size = self.path.stat().st_size
        if size == 0 or size % RECORD_BYTES != 0:
            raise ValueError(
                f"invalid shuffled data size {size} for {self.path}; "
                f"expected a positive multiple of {RECORD_BYTES}"
            )
        self.records = np.memmap(
            self.path, dtype=np.uint8, mode="r", shape=(size // RECORD_BYTES, RECORD_BYTES)
        )

    def __len__(self) -> int:
        return int(self.records.shape[0])

    def __getitem__(self, index: int) -> np.ndarray:
        # Copying avoids returning a writable view of the read-only memmap.
        return np.array(self.records[index], dtype=np.uint8, copy=True)

    def tensor(self) -> torch.Tensor:
        """Return a compact CPU tensor of all raw records (used by small tests)."""
        return torch.from_numpy(np.array(self.records, dtype=np.uint8, copy=True))


class BidRecordDataset(Dataset):
    """Memory-mapped 64-byte auction decision records."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"shuffled bid data not found: {self.path}")
        size = self.path.stat().st_size
        if size == 0 or size % BID_RECORD_BYTES != 0:
            raise ValueError(
                f"invalid shuffled bid data size {size} for {self.path}; "
                f"expected a positive multiple of {BID_RECORD_BYTES}"
            )
        self.records = np.memmap(
            self.path,
            dtype=np.uint8,
            mode="r",
            shape=(size // BID_RECORD_BYTES, BID_RECORD_BYTES),
        )

    def __len__(self) -> int:
        return int(self.records.shape[0])

    def __getitem__(self, index: int) -> np.ndarray:
        return np.array(self.records[index], dtype=np.uint8, copy=True)

    def tensor(self) -> torch.Tensor:
        return torch.from_numpy(np.array(self.records, dtype=np.uint8, copy=True))
