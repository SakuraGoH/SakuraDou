from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
import warnings
from dataclasses import asdict
from pathlib import Path

import torch

from sakuradou.checkpoint import (
    BUNDLE_FORMAT,
    CHECKPOINT_FORMAT,
    CHECKPOINT_MANIFEST_FORMAT,
    LEGACY_BUNDLE_FORMAT,
    BundleError,
    commit_checkpoint,
    export_weights_from_checkpoint,
    is_valid_bundle,
    is_valid_checkpoint,
    load_model_from_checkpoint,
    migrate_legacy_weights,
    read_bundle_manifest,
    read_checkpoint_manifest,
    recover_checkpoint_store,
    save_checkpoint,
)
from sakuradou.config import ModelConfig
from sakuradou.features import (
    BID_ACTION_COUNT,
    BID_GLOBAL_FEATURES,
    BID_RANK_FEATURES,
    GLOBAL_FEATURES,
    RANK_FEATURES,
    RANKS,
)
from sakuradou.model import MultiActorCritic


class ModelCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.config = ModelConfig(
            d_model=16, nhead=2, layers=1, dim_feedforward=32, dropout=0.0
        )
        self.action_count = 37
        torch.manual_seed(1234)
        self.model = MultiActorCritic(self.config, self.action_count)
        self.metadata = {
            "kind": "train",
            "round": 7,
            "created_at": "2026-01-01T00:00:00+00:00",
            "note": "unit-test",
        }

    def _save_checkpoint(self, directory: Path, model: MultiActorCritic, round_number: int) -> None:
        save_checkpoint(
            directory,
            model,
            self.config,
            self.action_count,
            {"kind": "train", "round": round_number},
        )

    def _write_legacy_v3_bundle(
        self, directory: Path, model: MultiActorCritic, round_number: int
    ) -> None:
        directory.mkdir(parents=True)
        metadata = {
            "kind": "train",
            "round": round_number,
            "created_at": "2026-01-01T00:00:00+00:00",
        }
        checkpoint = {
            "format": "sakuradou-transformer-v3",
            "action_count": self.action_count,
            "bid_action_count": BID_ACTION_COUNT,
            "model_config": asdict(self.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        }
        torch.save(checkpoint, directory / "checkpoint.pt")
        manifest = {
            "format": LEGACY_BUNDLE_FORMAT,
            "kind": "train",
            "round": round_number,
            "action_count": self.action_count,
            "bid_action_count": BID_ACTION_COUNT,
            "model_config": asdict(self.config),
            "inference_files": [
                "inference/actor_0.pt",
                "inference/actor_1.pt",
                "inference/actor_2.pt",
                "inference/bid_actor.pt",
            ],
            "created_at": metadata["created_at"],
            "metadata": metadata,
        }
        (directory / "bundle.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    def test_multi_actor_forward_uses_position_specific_heads(self) -> None:
        torch.manual_seed(7)
        rank = torch.randn(5, RANKS, RANK_FEATURES)
        global_features = torch.randn(5, GLOBAL_FEATURES)
        positions = torch.tensor([2, 0, 1, 0, 2])
        self.model.eval()
        with torch.no_grad():
            all_q, all_v = self.model(rank, global_features, positions)
            for index, position in enumerate(positions.tolist()):
                q_group, v_group, logits_group = self.model.actors[position](
                    rank[index : index + 1], global_features[index : index + 1]
                )
                self.assertTrue(torch.allclose(all_q[index], q_group[0], atol=1e-6))
                self.assertTrue(torch.allclose(all_v[index], v_group[0], atol=1e-6))
                self.assertEqual(tuple(logits_group.shape), (1,))

    def test_checkpoint_roundtrip_and_exported_inference_artifacts(self) -> None:
        checkpoint_dir = self.base / "ckpt" / "round"
        save_checkpoint(
            checkpoint_dir,
            self.model,
            self.config,
            self.action_count,
            self.metadata,
        )
        self.assertTrue(is_valid_checkpoint(checkpoint_dir, self.action_count))
        self.assertFalse(is_valid_checkpoint(checkpoint_dir, self.action_count + 1))
        manifest = read_checkpoint_manifest(checkpoint_dir)
        self.assertEqual(manifest["format"], CHECKPOINT_MANIFEST_FORMAT)
        self.assertEqual(manifest["round"], 7)
        self.assertEqual(manifest["kind"], "train")

        before = {
            name: parameter.detach().clone()
            for name, parameter in self.model.state_dict().items()
        }
        loaded, loaded_manifest = load_model_from_checkpoint(
            checkpoint_dir, self.action_count, device="cpu"
        )
        self.assertEqual(loaded_manifest["metadata"]["note"], "unit-test")
        self.assertEqual(loaded.state_dict().keys(), before.keys())
        for name, parameter in loaded.state_dict().items():
            self.assertTrue(torch.equal(parameter, before[name]))
        loaded.eval()
        self.model.eval()
        torch.manual_seed(42)
        rank = torch.randn(4, RANKS, RANK_FEATURES)
        global_features = torch.randn(4, GLOBAL_FEATURES)
        positions = torch.tensor([0, 1, 2, 1])
        with torch.no_grad():
            expected_q, expected_v = self.model(rank, global_features, positions)
            actual_q, actual_v = loaded(rank, global_features, positions)
        self.assertTrue(torch.allclose(actual_q, expected_q, atol=1e-6))
        self.assertTrue(torch.allclose(actual_v, expected_v, atol=1e-6))

        target = self.base / "bundle"
        export_weights_from_checkpoint(
            checkpoint_dir,
            target,
            self.action_count,
            metadata=dict(self.metadata),
        )
        self.assertTrue(is_valid_bundle(target, self.action_count))
        self.assertFalse(is_valid_bundle(target, self.action_count + 1))
        # The inference bundle is a separate artifact: no training state inside.
        self.assertFalse((target / "checkpoint.pt").exists())
        self.assertEqual(
            {entry.name for entry in target.iterdir()},
            {"bundle.json", "inference"},
        )
        bundle_manifest = read_bundle_manifest(target, self.action_count)
        self.assertEqual(bundle_manifest["format"], BUNDLE_FORMAT)
        self.assertEqual(bundle_manifest["round"], 7)
        self.assertEqual(bundle_manifest["kind"], "train")
        self.assertEqual(bundle_manifest["source_checkpoint"]["round"], 7)
        self.assertEqual(bundle_manifest["metadata"]["note"], "unit-test")
        for position in range(3):
            actor_file = target / "inference" / f"actor_{position}.pt"
            self.assertGreater(actor_file.stat().st_size, 0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                scripted = torch.jit.load(str(actor_file), map_location="cpu")
            scripted.eval()
            for batch in (1, 3):
                generator = torch.Generator().manual_seed(100 + position + batch)
                rank = torch.randn(batch, RANKS, RANK_FEATURES, generator=generator)
                global_features = torch.randn(
                    batch, GLOBAL_FEATURES, generator=generator
                )
                with torch.no_grad():
                    expected_q, expected_v, expected_logits = self.model.actors[position](
                        rank, global_features
                    )
                    actual_q, actual_v, actual_logits = scripted(rank, global_features)
                self.assertTrue(torch.allclose(actual_q, expected_q, atol=1e-4, rtol=1e-4))
                self.assertTrue(torch.allclose(actual_v, expected_v, atol=1e-4, rtol=1e-4))
                self.assertTrue(torch.allclose(actual_logits, expected_logits, atol=1e-4, rtol=1e-4))
        bid_actor_file = target / "inference" / "bid_actor.pt"
        self.assertGreater(bid_actor_file.stat().st_size, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            bid_scripted = torch.jit.load(str(bid_actor_file), map_location="cpu")
        bid_scripted.eval()
        for batch in (1, 3):
            generator = torch.Generator().manual_seed(500 + batch)
            rank = torch.randn(batch, RANKS, BID_RANK_FEATURES, generator=generator)
            global_features = torch.randn(
                batch, BID_GLOBAL_FEATURES, generator=generator
            )
            with torch.no_grad():
                expected_q, expected_v, expected_logits = self.model.bid_actor(
                    rank, global_features
                )
                actual_q, actual_v, actual_logits = bid_scripted(rank, global_features)
            self.assertEqual(tuple(actual_q.shape), (batch, BID_ACTION_COUNT))
            self.assertTrue(torch.allclose(actual_q, expected_q, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(actual_v, expected_v, atol=1e-4, rtol=1e-4))
            self.assertTrue(
                torch.allclose(actual_logits, expected_logits, atol=1e-4, rtol=1e-4)
            )

    def test_incomplete_bundle_is_not_valid(self) -> None:
        checkpoint_dir = self.base / "ckpt" / "round"
        self._save_checkpoint(checkpoint_dir, self.model, 7)
        target = self.base / "bundle"
        export_weights_from_checkpoint(checkpoint_dir, target, self.action_count)
        (target / "inference" / "actor_2.pt").unlink()
        self.assertFalse(is_valid_bundle(target, self.action_count))
        with self.assertRaisesRegex(BundleError, "TorchScript actor"):
            read_bundle_manifest(target)

    def test_missing_bid_actor_is_not_valid(self) -> None:
        checkpoint_dir = self.base / "ckpt" / "round"
        self._save_checkpoint(checkpoint_dir, self.model, 7)
        target = self.base / "bundle"
        export_weights_from_checkpoint(checkpoint_dir, target, self.action_count)
        (target / "inference" / "bid_actor.pt").unlink()
        self.assertFalse(is_valid_bundle(target, self.action_count))
        with self.assertRaisesRegex(BundleError, "TorchScript actor"):
            read_bundle_manifest(target)

    def test_inference_bundle_containing_checkpoint_is_rejected(self) -> None:
        checkpoint_dir = self.base / "ckpt" / "round"
        self._save_checkpoint(checkpoint_dir, self.model, 7)
        target = self.base / "bundle"
        export_weights_from_checkpoint(checkpoint_dir, target, self.action_count)
        shutil.copy2(checkpoint_dir / "checkpoint.pt", target / "checkpoint.pt")
        self.assertFalse(is_valid_bundle(target, self.action_count))
        with self.assertRaisesRegex(BundleError, "must not contain checkpoint.pt"):
            read_bundle_manifest(target)

    def test_save_refuses_to_overwrite(self) -> None:
        checkpoint = self.base / "ckpt"
        checkpoint.mkdir()
        with self.assertRaises(FileExistsError):
            save_checkpoint(
                checkpoint,
                self.model,
                self.config,
                self.action_count,
                {"kind": "bootstrap", "round": 0},
            )
        target = self.base / "bundle"
        export_weights_from_checkpoint(
            self._make_checkpoint("first"), target, self.action_count
        )
        with self.assertRaises(FileExistsError):
            export_weights_from_checkpoint(
                self._make_checkpoint("second"), target, self.action_count
            )

    def _make_checkpoint(self, name: str) -> Path:
        directory = self.base / name
        self._save_checkpoint(directory, self.model, 7)
        return directory

    def test_checkpoint_store_commits_latest_and_recovers(self) -> None:
        root = self.base / "ckpt"
        commitment = {}
        for round_number in (3, 4):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(round_number)
                model = MultiActorCritic(self.config, self.action_count)
            staging = root / f".staging-round-{round_number:04d}"
            save_checkpoint(
                staging,
                model,
                self.config,
                self.action_count,
                {"kind": "train", "round": round_number},
            )
            history_dir, latest_dir = commit_checkpoint(root, staging, round_number)
            self.assertEqual(history_dir, root / "history" / f"round-{round_number:04d}")
            self.assertEqual(latest_dir, root / "latest")
            self.assertFalse(staging.exists())
            commitment[round_number] = history_dir
        self.assertEqual(read_checkpoint_manifest(root / "latest")["round"], 4)
        self.assertEqual(
            sorted(p.name for p in (root / "history").iterdir()),
            ["round-0003", "round-0004"],
        )
        self.assertTrue(is_valid_checkpoint(commitment[4], self.action_count))

        # Simulate an interruption between moving latest away and installing the
        # replacement: recovery restores the newest valid history checkpoint.
        os.replace(root / "latest", root / ".old")
        recover_checkpoint_store(root)
        self.assertEqual(read_checkpoint_manifest(root / "latest")["round"], 4)
        self.assertFalse((root / ".old").exists())
        # Simulate a stale latest pointer (older than newest archived checkpoint).
        shutil.rmtree(root / "latest")
        shutil.copytree(commitment[3], root / "latest")
        recover_checkpoint_store(root)
        self.assertEqual(read_checkpoint_manifest(root / "latest")["round"], 4)

    def test_migrate_legacy_v3_bundles(self) -> None:
        best = self.base / "weights" / "best" / "current"
        test_weights = self.base / "weights" / "test" / "current"
        rejected = self.base / "weights" / "rejected"
        root = self.base / "ckpt"
        models: dict[int, MultiActorCritic] = {}
        for round_number, directory in (
            (6, best),
            (7, rejected / "round-0007"),
            (11, rejected / "round-0011"),
        ):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(round_number)
                model = MultiActorCritic(self.config, self.action_count)
            models[round_number] = model
            self._write_legacy_v3_bundle(directory, model, round_number)

        converted = migrate_legacy_weights(
            best, test_weights, rejected, root, self.action_count
        )
        self.assertEqual(converted, 3)
        self.assertEqual(read_bundle_manifest(best, self.action_count)["round"], 6)
        self.assertEqual(
            read_bundle_manifest(best, self.action_count)["source_checkpoint"]["round"],
            6,
        )
        for directory in (best, rejected / "round-0007", rejected / "round-0011"):
            self.assertFalse((directory / "checkpoint.pt").exists())
            self.assertTrue(is_valid_bundle(directory, self.action_count))
            self.assertEqual(
                read_bundle_manifest(directory)["format"], BUNDLE_FORMAT
            )
        self.assertEqual(read_checkpoint_manifest(root / "latest")["round"], 11)
        self.assertEqual(
            sorted(p.name for p in (root / "history").iterdir()),
            ["round-0006", "round-0007", "round-0011"],
        )
        archived, _ = load_model_from_checkpoint(
            root / "history" / "round-0011", self.action_count
        )
        for name, tensor in models[11].state_dict().items():
            self.assertTrue(torch.equal(tensor, archived.state_dict()[name]))
        # Idempotent: v4 bundles are left untouched on later starts.
        self.assertEqual(
            migrate_legacy_weights(best, test_weights, rejected, root, self.action_count),
            0,
        )
        self.assertEqual(read_bundle_manifest(best)["round"], 6)
        self.assertEqual(read_checkpoint_manifest(root / "latest")["round"], 11)

    def test_checkpoint_format_constant_is_v4(self) -> None:
        self.assertEqual(CHECKPOINT_FORMAT, "sakuradou-transformer-v4")


if __name__ == "__main__":
    unittest.main()
