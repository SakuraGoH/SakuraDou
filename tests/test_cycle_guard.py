from __future__ import annotations

import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from sakuradou.config import StageConfigs, load_all_configs
from sakuradou.cycle import CycleState, _reconcile_stage, save_state
from sakuradou.utils import read_json

from tests.helpers import ACTION_TABLE, ROOT


class CycleGateGuardTests(unittest.TestCase):
    def test_invalid_test_weights_fail_closed_before_selfplay_or_training(self) -> None:
        if not ACTION_TABLE.is_file():
            self.skipTest("action table not built; run scripts/build_cpp.sh")
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            production = load_all_configs(ROOT / "config", ROOT)
            best = base / "weights/best/current"
            test_weights = base / "weights/test/current"
            rejected = base / "weights/rejected"
            selfplay = replace(
                production.selfplay,
                best_weights=best,
                data_current=base / "data/current",
                logs=base / "logs/selfplay",
                action_table=ACTION_TABLE,
            )
            train = replace(
                production.train,
                best_weights=best,
                test_weights=test_weights,
                ckpt_dir=base / "ckpt",
                data_current=base / "data/current",
                data_shuffled=base / "data/shuffled",
                logs=base / "logs/train",
                state=base / "state",
                cycle_logs=base / "logs/cycle",
                action_table=ACTION_TABLE,
            )
            gate = replace(
                production.gate,
                best_weights=best,
                test_weights=test_weights,
                rejected_weights=rejected,
                logs=base / "logs/gate",
                action_table=ACTION_TABLE,
            )
            cfgs = StageConfigs(selfplay=selfplay, train=train, gate=gate)
            # A non-empty but incomplete test-weight directory must stop the loop,
            # not fall through to self-play or training.
            test_weights.mkdir(parents=True)
            (test_weights / "partial.pt").write_bytes(b"not a bundle")
            state_path = base / "state/cycle.json"
            state = CycleState(round=3, stage="selfplay", last_completed_round=2)
            save_state(state_path, state)
            with self.assertRaisesRegex(RuntimeError, "bundle is invalid"):
                _reconcile_stage(
                    state,
                    cfgs,
                    state_path,
                    logging.getLogger("test_cycle_guard"),
                )
            persisted = read_json(state_path)
            self.assertEqual(persisted["stage"], "selfplay")
            self.assertEqual(persisted["round"], 3)


if __name__ == "__main__":
    unittest.main()
