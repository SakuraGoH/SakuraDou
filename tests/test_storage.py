from __future__ import annotations

import json
import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from sakuradou.config import load_all_configs
from sakuradou.features import BID_RECORD_BYTES, RECORD_BYTES
from sakuradou.storage import (
    is_valid_round_dir,
    prepare_shuffled,
    prune_data_window,
    validate_round_dir,
)

from tests.helpers import ROOT, bid_records, build_record, write_round


def records(count: int, start: int = 0) -> list[bytes]:
    return [
        build_record(
            action=(start + index) % 26_143,
            result=1 if (index % 2 == 0) else -1,
            game_id=start + index,
        )
        for index in range(count)
    ]


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        production = load_all_configs(ROOT / "config", ROOT).train
        self.cfg = replace(
            production,
            best_weights=self.base / "weights/best/current",
            test_weights=self.base / "weights/test/current",
            ckpt_dir=self.base / "ckpt",
            data_current=self.base / "data/current",
            data_shuffled=self.base / "data/shuffled",
            logs=self.base / "logs/train",
            state=self.base / "state",
            cycle_logs=self.base / "logs/cycle",
            action_table=ROOT / "build" / "action_table.bin",
            window_rounds=2,
            shuffled_rounds=1,
            max_samples=0,
        )
        self.logger = logging.getLogger("test_storage")

    def test_round_manifest_validation(self) -> None:
        directory = write_round(self.cfg.data_current, 1, records(12), shards=3)
        manifest = validate_round_dir(directory, 1)
        self.assertEqual(manifest["samples"], 12)
        shard = directory / manifest["shards"][0]["file"]
        with shard.open("ab") as handle:
            handle.write(b"\0")
        with self.assertRaisesRegex(ValueError, "expected"):
            validate_round_dir(directory, 1)
        self.assertFalse(is_valid_round_dir(directory, 1))

    def test_round_manifest_rejects_aggregate_mismatch(self) -> None:
        directory = write_round(self.cfg.data_current, 1, records(4))
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["samples"] = 99
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "aggregate counts"):
            validate_round_dir(directory, 1)

    def test_bid_shard_truncation_is_rejected(self) -> None:
        directory = write_round(
            self.cfg.data_current, 1, records(4), bid_records_override=bid_records(8, 3)
        )
        manifest = validate_round_dir(directory, 1)
        bid_shard = directory / manifest["bid_shards"][0]["file"]
        bid_shard.write_bytes(bid_shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "expected"):
            validate_round_dir(directory, 1)

    def test_shuffle_uses_only_trailing_window_and_is_deterministic(self) -> None:
        expected: list[bytes] = []
        expected_bids: list[bytes] = []
        for round_number, count in ((1, 10), (2, 7), (3, 5)):
            round_records = records(count, start=round_number * 100)
            round_bids = bid_records(count * 2, start=round_number * 1000)
            write_round(
                self.cfg.data_current,
                round_number,
                round_records,
                shards=2,
                bid_records_override=round_bids,
                bid_shards=2,
            )
            if round_number >= 2:
                expected.extend(round_records)
                expected_bids.extend(round_bids)
        manifest = prepare_shuffled(self.cfg, 3, self.logger)
        self.assertEqual(manifest["source_rounds"], [2, 3])
        self.assertEqual(manifest["samples"], 12)
        self.assertEqual(manifest["total_source_samples"], 12)
        self.assertEqual(manifest["bid_samples"], 24)
        self.assertEqual(manifest["total_source_bid_samples"], 24)
        train_file = self.cfg.data_shuffled / "round-0003" / manifest["train_file"]
        first = train_file.read_bytes()
        self.assertEqual(len(first), 12 * RECORD_BYTES)
        selected = [first[i : i + RECORD_BYTES] for i in range(0, len(first), RECORD_BYTES)]
        self.assertEqual(sorted(selected), sorted(expected))
        self.assertNotEqual(first, b"".join(expected))
        bid_file = self.cfg.data_shuffled / "round-0003" / manifest["bid_train_file"]
        bid_bytes = bid_file.read_bytes()
        self.assertEqual(len(bid_bytes), 24 * BID_RECORD_BYTES)
        selected_bids = [
            bid_bytes[i : i + BID_RECORD_BYTES]
            for i in range(0, len(bid_bytes), BID_RECORD_BYTES)
        ]
        self.assertEqual(sorted(selected_bids), sorted(expected_bids))
        self.assertNotEqual(bid_bytes, b"".join(expected_bids))

        second_manifest = prepare_shuffled(self.cfg, 3, self.logger)
        second = train_file.read_bytes()
        self.assertEqual(second_manifest["sha256"], manifest["sha256"])
        self.assertEqual(second_manifest["bid_sha256"], manifest["bid_sha256"])
        self.assertEqual(second, first)
        self.assertEqual(bid_file.read_bytes(), bid_bytes)

    def test_max_samples_caps_training_subset(self) -> None:
        write_round(self.cfg.data_current, 1, records(20), shards=2)
        cfg = replace(self.cfg, window_rounds=1, max_samples=7)
        manifest = prepare_shuffled(cfg, 1, self.logger)
        self.assertEqual(manifest["samples"], 7)
        self.assertEqual(manifest["total_source_samples"], 20)
        train_file = cfg.data_shuffled / "round-0001" / manifest["train_file"]
        self.assertEqual(train_file.stat().st_size, 7 * RECORD_BYTES)

    def test_missing_window_round_fails(self) -> None:
        write_round(self.cfg.data_current, 3, records(4))
        with self.assertRaisesRegex(FileNotFoundError, "window is incomplete"):
            prepare_shuffled(self.cfg, 3, self.logger)

    def test_prune_keeps_raw_window_and_newest_shuffled(self) -> None:
        for round_number in range(1, 5):
            write_round(self.cfg.data_current, round_number, records(2, start=round_number))
            shuffled_dir = self.cfg.data_shuffled / f"round-{round_number:04d}"
            shuffled_dir.mkdir(parents=True)
            (shuffled_dir / "train.sds").write_bytes(records(2)[0])
        removed = prune_data_window(self.cfg, 4, self.logger)
        raw_remaining = sorted(p.name for p in self.cfg.data_current.iterdir())
        shuffled_remaining = sorted(p.name for p in self.cfg.data_shuffled.iterdir())
        self.assertEqual(raw_remaining, ["round-0003", "round-0004"])
        self.assertEqual(shuffled_remaining, ["round-0004"])
        self.assertEqual(removed, {"raw": [1, 2], "shuffled": [1, 2, 3]})


if __name__ == "__main__":
    unittest.main()
