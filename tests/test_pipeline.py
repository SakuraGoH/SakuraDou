from __future__ import annotations

import configparser
import contextlib
import io
import json
import logging
import re
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

from sakuradou.checkpoint import (
    is_valid_checkpoint,
    read_bundle_manifest,
    read_checkpoint_manifest,
)
from sakuradou.cycle import run_cycle
from sakuradou.storage import validate_replay_archive

from tests.helpers import ROOT, make_tiny_config_dir

TIMESTAMP_LINE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \|")


def close_stage_loggers() -> None:
    for name in ("cycle", "selfplay", "train", "gate"):
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.artifacts = self.base / "artifacts"
        self.config_dir = make_tiny_config_dir(self.base / "config", self.artifacts)
        self.addCleanup(close_stage_loggers)

    def _run(self, max_rounds: int, config_dir: Path | None = None) -> str:
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                run_cycle(ROOT, config_dir or self.config_dir, max_rounds=max_rounds)
        except BaseException as error:
            raise AssertionError(
                f"run_cycle failed: {error}\n--- captured output ---\n{output.getvalue()}"
            ) from error
        return output.getvalue()

    def _set_threshold(self, threshold: str) -> None:
        path = self.config_dir / "gate.cfg"
        parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
        parser.read(path, encoding="utf-8")
        parser.set("gate", "win_threshold", threshold)
        with path.open("w", encoding="utf-8") as handle:
            parser.write(handle)

    def test_two_rounds_then_rejection_with_recovery_and_windowing(self) -> None:
        first_output = self._run(max_rounds=2)
        self.assertIn("round complete | round=round-0002", first_output)
        self.assertIn("已完成局数 1/6 | 本轮胜者权重:", first_output)
        self.assertIn("所有对局完成 | 比分 测试权重", first_output)
        self.assertNotIn("GAME {", first_output)
        self.assertNotIn("SUMMARY {", first_output)
        self.assertNotIn("launching sakuradou_engine", first_output)

        state_path = self.artifacts / "state" / "cycle.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["round"], 3)
        self.assertEqual(state["stage"], "selfplay")
        self.assertEqual(state["last_completed_round"], 2)

        best = self.artifacts / "weights" / "best" / "current"
        test_weights = self.artifacts / "weights" / "test" / "current"
        rejected_root = self.artifacts / "weights" / "rejected"
        self.assertFalse(test_weights.exists())
        best_manifest = read_bundle_manifest(best, 26_143)
        self.assertEqual(best_manifest["round"], 2)
        self.assertEqual(best_manifest["kind"], "train")
        self.assertFalse((best / "checkpoint.pt").exists())
        self.assertEqual(
            {entry.name for entry in best.iterdir()}, {"bundle.json", "inference"}
        )
        self.assertEqual(
            {entry.name for entry in (best / "inference").iterdir()},
            {"actor_0.pt", "actor_1.pt", "actor_2.pt", "bid_actor.pt"},
        )
        ckpt = self.artifacts / "ckpt"
        self.assertTrue(is_valid_checkpoint(ckpt / "latest", 26_143))
        self.assertEqual(read_checkpoint_manifest(ckpt / "latest")["round"], 2)
        self.assertEqual(
            sorted(p.name for p in (ckpt / "history").iterdir()),
            ["round-0000", "round-0001", "round-0002"],
        )
        for round_number in (1, 2):
            history = ckpt / "history" / f"round-{round_number:04d}"
            self.assertTrue(is_valid_checkpoint(history, 26_143))
            self.assertEqual(read_checkpoint_manifest(history)["round"], round_number)
            self.assertTrue((history / "checkpoint.pt").is_file())
            self.assertTrue((history / "checkpoint.json").is_file())
        self.assertEqual(
            sorted(p.name for p in ckpt.iterdir()), ["history", "latest"]
        )
        current_dirs = sorted(p.name for p in (self.artifacts / "data/current").iterdir())
        shuffled_dirs = sorted(
            p.name for p in (self.artifacts / "data/shuffled").iterdir()
        )
        self.assertEqual(current_dirs, ["round-0002"])
        self.assertEqual(shuffled_dirs, ["round-0002"])
        self.assertEqual(
            json.loads(
                (self.artifacts / "data/shuffled/round-0002/manifest.json").read_text(
                    encoding="utf-8"
                )
            )["source_rounds"],
            [2],
        )
        for round_number in (1, 2):
            for stage in ("selfplay", "train", "gate", "cycle"):
                path = self.artifacts / "logs" / stage / f"round-{round_number:04d}.log"
                self.assertTrue(path.is_file(), path)
                lines = path.read_text(encoding="utf-8").splitlines()
                self.assertTrue(lines)
                for line in lines:
                    self.assertRegex(line, TIMESTAMP_LINE)
            gate_result = json.loads(
                (self.artifacts / "logs/gate" / f"round-{round_number:04d}.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(gate_result["passed"])
            self.assertEqual(gate_result["games"], 6)
            self.assertEqual(gate_result["seat_games"], [2, 2, 2])
            self.assertEqual(
                gate_result["seat_wins"][0]
                + gate_result["seat_wins"][1]
                + gate_result["seat_wins"][2],
                gate_result["candidate_wins"],
            )
            snapshot = self.artifacts / "logs/cycle/configs" / f"round-{round_number:04d}"
            self.assertTrue((snapshot / "selfplay.cfg").is_file())
            self.assertTrue((snapshot / "train.cfg").is_file())
            self.assertTrue((snapshot / "gate.cfg").is_file())
            replay_dir = self.artifacts / "replays" / f"round-{round_number:04d}"
            replay_manifest = validate_replay_archive(replay_dir, round_number)
            self.assertEqual(replay_manifest["games"], 6)
            self.assertEqual(replay_manifest["file"], "replays.jsonl")
            self.assertEqual(
                {entry.name for entry in replay_dir.iterdir() if entry.is_file()},
                {"manifest.json", "replays.jsonl"},
            )
            self.assertEqual(len(list(replay_dir.glob("*.jsonl"))), 1)
            raw_round_dir = self.artifacts / "data/current" / f"round-{round_number:04d}"
            self.assertEqual(list(raw_round_dir.glob("*replay*")), [])
            replay_lines = 0
            for line in (replay_dir / replay_manifest["file"]).read_text(
                encoding="utf-8"
            ).splitlines():
                replay = json.loads(line)
                replay_lines += 1
                self.assertEqual(replay["format"], "sakuradou-replay-v1")
                self.assertIn("landlord_seat", replay)
                self.assertIn("decision_steps", replay)
                self.assertGreater(len(replay["decision_steps"]), 0)
                phases = {step["phase"] for step in replay["decision_steps"]}
                self.assertIn("play", phases)
                for step in replay["decision_steps"]:
                    self.assertIn("win_prob_actor", step)
                    self.assertIn("win_prob_other", step)
                    self.assertAlmostEqual(
                        step["win_prob_actor"] + step["win_prob_other"], 1.0, places=6
                    )
                    self.assertIsInstance(step["search_depth"], int)
                    self.assertGreaterEqual(step["search_depth"], 0)
                    self.assertIsInstance(step["actor_won"], bool)
                    if step["phase"] == "play":
                        self.assertIn("landlord_win_prob", step)
                        self.assertIn("farmers_win_prob", step)
                        self.assertAlmostEqual(
                            step["landlord_win_prob"] + step["farmers_win_prob"],
                            1.0,
                            places=6,
                        )
                        self.assertIn(step["search_depth"], {0, 1})
                    else:
                        self.assertIsNone(step["landlord_win_prob"])
                        self.assertEqual(step["search_depth"], 0)
            self.assertEqual(replay_lines, 6)
        self.assertTrue((self.artifacts / "logs/cycle/bootstrap.log").is_file())

        # Gate priority: place a copy of the current best in test weights while the
        # persisted state still says "selfplay". The loop must gate it before any
        # new self-play/training. Threshold 1.0 forces rejection.
        shutil.copytree(best, test_weights)
        self._set_threshold("1.0")
        rejection_output = self._run(max_rounds=1)
        self.assertIn("weights rejected | round=round-0003", rejection_output)
        self.assertIn(
            "test weights detected while stage=selfplay; gate has priority", rejection_output
        )

        final_state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(final_state["round"], 4)
        self.assertEqual(final_state["stage"], "selfplay")
        self.assertEqual(final_state["last_completed_round"], 3)
        self.assertFalse(test_weights.exists())
        rejected = rejected_root / "round-0003"
        self.assertTrue(rejected.is_dir())
        rejected_manifest = read_bundle_manifest(rejected, 26_143)
        self.assertEqual(rejected_manifest["round"], 2)
        self.assertEqual(read_bundle_manifest(best, 26_143)["round"], 2)
        self.assertFalse((rejected / "checkpoint.pt").exists())
        self.assertEqual(
            {entry.name for entry in rejected.iterdir()}, {"bundle.json", "inference"}
        )
        # Gate rejection only moves exported weights. The continuous training
        # checkpoint (round 2 here) is neither moved nor rolled back.
        self.assertEqual(read_checkpoint_manifest(ckpt / "latest")["round"], 2)
        self.assertEqual(
            sorted(p.name for p in (ckpt / "history").iterdir()),
            ["round-0000", "round-0001", "round-0002"],
        )
        rejection_result = json.loads(
            (self.artifacts / "logs/gate/round-0003.json").read_text(encoding="utf-8")
        )
        self.assertFalse(rejection_result["passed"])
        self.assertEqual(rejection_result["round"], 3)
        self.assertEqual(rejection_result["candidate_bundle_round"], 2)
        self.assertLess(
            rejection_result["candidate_win_rate"], 1.0
        )  # role-balanced identical models cannot sweep all three roles
        # The candidate was gated directly; round 3 never started self-play/training.
        self.assertFalse(
            (self.artifacts / "logs/selfplay/round-0003.log").exists()
        )
        self.assertFalse(
            (self.artifacts / "logs/train/round-0003.log").exists()
        )
        self.assertFalse((self.artifacts / "replays/round-0003").exists())
        self.assertTrue((self.artifacts / "replays/round-0001/manifest.json").is_file())
        self.assertNotIn("round-0002", [p.name for p in (self.artifacts / "data/current").iterdir()])
        self.assertNotIn("round-0002", [p.name for p in (self.artifacts / "data/shuffled").iterdir()])

        # The next training round continues from the continuous checkpoint
        # (round 2), not from the best weights (which were gated at round 2 too
        # here) and never from a rejected/missing bundle.
        self._set_threshold("0.0")
        continuation = self._run(max_rounds=1)
        self.assertIn("round complete | round=round-0004", continuation)
        train_log = (self.artifacts / "logs/train/round-0004.log").read_text(
            encoding="utf-8"
        )
        self.assertIn("init_checkpoint=", train_log)
        self.assertIn(f"init_checkpoint={ckpt / 'latest'}", train_log)
        self.assertIn("init_checkpoint_round=2", train_log)
        self.assertEqual(read_checkpoint_manifest(ckpt / "latest")["round"], 4)
        self.assertEqual(
            sorted(p.name for p in (ckpt / "history").iterdir()),
            ["round-0000", "round-0001", "round-0002", "round-0004"],
        )

    def test_rejected_training_round_keeps_checkpoint_for_next_training(self) -> None:
        # Threshold 1.0 with 60 games makes rejection of the freshly trained
        # round-1 candidate effectively certain. Its training checkpoint must
        # still remain the source for round-2 training, while the best weights
        # keep the bootstrap export.
        gate_path = self.config_dir / "gate.cfg"
        parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
        parser.read(gate_path, encoding="utf-8")
        parser.set("gate", "games", "60")
        with gate_path.open("w", encoding="utf-8") as handle:
            parser.write(handle)
        self._set_threshold("1.0")
        first = self._run(max_rounds=1)
        self.assertIn("weights rejected | round=round-0001", first)
        artifacts = self.artifacts
        ckpt = artifacts / "ckpt"
        best = artifacts / "weights/best/current"
        rejected = artifacts / "weights/rejected/round-0001"
        self.assertTrue(rejected.is_dir())
        self.assertFalse((rejected / "checkpoint.pt").exists())
        self.assertEqual(read_bundle_manifest(rejected, 26_143)["round"], 1)
        self.assertEqual(read_checkpoint_manifest(ckpt / "latest")["round"], 1)
        self.assertEqual(read_bundle_manifest(best, 26_143)["round"], 0)
        self.assertEqual(read_bundle_manifest(best, 26_143)["kind"], "bootstrap")

        parser.set("gate", "games", "6")
        with gate_path.open("w", encoding="utf-8") as handle:
            parser.write(handle)
        self._set_threshold("0.0")
        second = self._run(max_rounds=1)
        self.assertIn("round complete | round=round-0002", second)
        train_log = (artifacts / "logs/train/round-0002.log").read_text(encoding="utf-8")
        self.assertIn("init_checkpoint_round=1", train_log)
        self.assertEqual(read_checkpoint_manifest(ckpt / "latest")["round"], 2)
        self.assertEqual(
            sorted(p.name for p in (ckpt / "history").iterdir()),
            ["round-0000", "round-0001", "round-0002"],
        )
        # The previously rejected round-1 export stays archived and untouched.
        self.assertEqual(read_bundle_manifest(rejected, 26_143)["round"], 1)

    def test_bid_score_mode_full_cycle(self) -> None:
        config_dir = make_tiny_config_dir(
            self.base / "config-score",
            self.base / "artifacts-score",
            bidding_mode="bid_score",
        )
        output = self._run(max_rounds=1, config_dir=config_dir)
        self.assertIn("bidding={'mode': 'bid_score'", output)
        artifacts = self.base / "artifacts-score"
        raw_manifest = json.loads(
            (artifacts / "data/current/round-0001/manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(raw_manifest["bidding_mode"], "bid_score")
        self.assertGreater(raw_manifest["bid_samples"], 0)
        shuffled_manifest = json.loads(
            (artifacts / "data/shuffled/round-0001/manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertGreater(shuffled_manifest["bid_samples"], 0)
        self.assertTrue(
            (artifacts / "weights/best/current/inference/bid_actor.pt").is_file()
        )
        gate_result = json.loads(
            (artifacts / "logs/gate/round-0001.json").read_text(encoding="utf-8")
        )
        self.assertEqual(gate_result["bidding_mode"], "bid_score")
        self.assertTrue(gate_result["passed"])
        self.assertEqual(gate_result["seat_games"], [2, 2, 2])
        replay_manifest = validate_replay_archive(
            artifacts / "replays/round-0001", 1
        )
        self.assertEqual(replay_manifest["games"], 6)
        self.assertEqual(replay_manifest["bidding_mode"], "bid_score")

    def test_legacy_round_snapshot_without_ckpt_is_upgraded(self) -> None:
        # Existing runs may hold a round snapshot captured by code that predates
        # the independent checkpoint. Resuming that round must add only the new
        # paths.ckpt key instead of failing strict schema validation forever.
        self._run(max_rounds=1)
        artifacts = self.artifacts
        configs = artifacts / "logs/cycle/configs"
        legacy_snapshot = configs / "round-0002"
        shutil.copytree(configs / "round-0001", legacy_snapshot)
        train_path = legacy_snapshot / "train.cfg"
        original = train_path.read_text(encoding="utf-8")
        stripped = "".join(
            line
            for line in original.splitlines(keepends=True)
            if not re.match(r"^\s*ckpt\s*=", line)
        )
        self.assertNotEqual(stripped, original)
        train_path.write_text(stripped, encoding="utf-8")

        output = self._run(max_rounds=1)
        self.assertIn("upgraded legacy round snapshot", output)
        self.assertIn("round complete | round=round-0002", output)
        patched = train_path.read_text(encoding="utf-8")
        self.assertIn(f"ckpt = {artifacts / 'ckpt'}", patched)
        self.assertEqual(read_checkpoint_manifest(artifacts / "ckpt/latest")["round"], 2)
        train_log = (artifacts / "logs/train/round-0002.log").read_text(
            encoding="utf-8"
        )
        self.assertIn("init_checkpoint_round=1", train_log)

    def test_replay_file_is_written_streaming_before_round_completes(self) -> None:
        config_dir = make_tiny_config_dir(
            self.base / "config-stream",
            self.base / "artifacts-stream",
        )
        selfplay_path = config_dir / "selfplay.cfg"
        parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
        parser.read(selfplay_path, encoding="utf-8")
        parser.set("selfplay", "games_per_round", "80")
        parser.set("selfplay", "games_per_shard", "40")
        with selfplay_path.open("w", encoding="utf-8") as handle:
            parser.write(handle)

        artifacts = self.base / "artifacts-stream"
        replay_dir = artifacts / "replays/round-0001"
        replay_file = replay_dir / "replays.jsonl"
        manifest_file = replay_dir / "manifest.json"
        done = threading.Event()
        observed_partial_file = {"value": False}

        def monitor() -> None:
            while not done.is_set():
                try:
                    if (
                        replay_file.is_file()
                        and replay_file.stat().st_size > 0
                        and not manifest_file.exists()
                    ):
                        observed_partial_file["value"] = True
                        return
                except OSError:
                    pass
                time.sleep(0.005)

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                run_cycle(ROOT, config_dir, max_rounds=1)
        except BaseException as error:
            raise AssertionError(
                f"streaming cycle failed: {error}\n{output.getvalue()}"
            ) from error
        finally:
            done.set()
            thread.join(timeout=5)
        self.assertTrue(
            observed_partial_file["value"],
            "replays.jsonl was not observable before the round manifest was written",
        )
        manifest = validate_replay_archive(replay_dir, 1)
        self.assertTrue(manifest["streamed"])
        self.assertEqual(manifest["games"], 80)
        streamed_records = [
            json.loads(line)
            for line in replay_file.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(streamed_records), 80)
        self.assertTrue(
            all(record["format"] == "sakuradou-replay-v1" for record in streamed_records)
        )
        self.assertEqual(len({record["game_id"] for record in streamed_records}), 80)


if __name__ == "__main__":
    unittest.main()
