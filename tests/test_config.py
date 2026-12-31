from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from sakuradou.config import ConfigError, load_all_configs

from tests.helpers import ROOT


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config_dir = Path(self.temp.name) / "config"
        shutil.copytree(ROOT / "config", self.config_dir)

    def test_production_configs_are_valid_and_consistent(self) -> None:
        cfg = load_all_configs(ROOT / "config", ROOT)
        self.assertEqual(cfg.selfplay.games_per_round, 3000)
        self.assertEqual(cfg.selfplay.workers, 16)
        self.assertEqual(cfg.selfplay.games_per_shard, 125)
        self.assertEqual(cfg.train.window_rounds, 8)
        self.assertEqual(cfg.train.model.d_model, 256)
        self.assertEqual(cfg.train.batch_size, 4096)
        self.assertEqual(cfg.train.warmup_steps, 25)
        self.assertEqual(cfg.train.prob_loss_coef, 1.0)
        self.assertEqual(cfg.train.bid_train.epochs, 4)
        self.assertEqual(cfg.train.bid_train.batch_size, 512)
        self.assertEqual(cfg.gate.games, 600)
        self.assertEqual(cfg.gate.workers, 16)
        self.assertEqual(cfg.selfplay.bidding.mode, "call_rob")
        self.assertEqual(cfg.gate.bidding.mode, "call_rob")
        self.assertEqual(cfg.selfplay.bidding.epsilon, 0.05)
        self.assertEqual(cfg.gate.bidding.epsilon, 0.05)
        self.assertEqual(cfg.selfplay.best_weights, cfg.train.best_weights)
        self.assertEqual(cfg.train.test_weights, cfg.gate.test_weights)
        self.assertEqual(cfg.train.test_weights.name, "current")
        self.assertEqual(cfg.train.test_weights.parent.name, "test")
        self.assertEqual(cfg.train.ckpt_dir.name, "ckpt")
        self.assertEqual(cfg.train.ckpt_dir.parent.name, "artifacts")
        self.assertEqual(cfg.gate.search.epsilon, 0.0)
        self.assertGreaterEqual(cfg.selfplay.search.epsilon, 0.0)

    def test_unknown_key_is_rejected(self) -> None:
        path = self.config_dir / "selfplay.cfg"
        path.write_text(path.read_text(encoding="utf-8") + "\ntypo_key = 1\n", encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "key mismatch"):
            load_all_configs(self.config_dir, ROOT)

    def test_missing_section_is_rejected(self) -> None:
        path = self.config_dir / "gate.cfg"
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("[search]\n", "[search_typo]\n"), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "section mismatch"):
            load_all_configs(self.config_dir, ROOT)

    def test_gate_games_must_be_balanced_by_role(self) -> None:
        path = self.config_dir / "gate.cfg"
        path.write_text(
            path.read_text(encoding="utf-8").replace("games = 600", "games = 601"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ConfigError, "divisible by 3"):
            load_all_configs(self.config_dir, ROOT)

    def test_cross_config_weight_paths_must_agree(self) -> None:
        path = self.config_dir / "gate.cfg"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "best_weights = artifacts/weights/best/current",
                "best_weights = artifacts/weights/other/current",
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ConfigError, "best_weights must agree"):
            load_all_configs(self.config_dir, ROOT)

    def test_seed_stride_must_not_overlap_rounds(self) -> None:
        path = self.config_dir / "selfplay.cfg"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "seed_stride = 100003", "seed_stride = 2999"
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ConfigError, "seed_stride"):
            load_all_configs(self.config_dir, ROOT)

    def test_games_per_shard_must_fit_each_worker(self) -> None:
        path = self.config_dir / "selfplay.cfg"
        text = path.read_text(encoding="utf-8")
        text = text.replace("games_per_shard = 125", "games_per_shard = 188")
        path.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "games_per_shard"):
            load_all_configs(self.config_dir, ROOT)

    def test_bidding_mode_must_agree_between_selfplay_and_gate(self) -> None:
        path = self.config_dir / "gate.cfg"
        text = path.read_text(encoding="utf-8")
        text = text.replace("mode = call_rob", "mode = bid_score", 1)
        path.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "bidding.mode"):
            load_all_configs(self.config_dir, ROOT)


if __name__ == "__main__":
    unittest.main()
