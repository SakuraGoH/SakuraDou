from __future__ import annotations

import json
import subprocess
import unittest

import numpy as np
import torch

from sakuradou.features import (
    BID_ACTION_COUNT,
    BID_GLOBAL_FEATURES,
    BID_RANK_FEATURES,
    BID_RECORD_BYTES,
    GLOBAL_FEATURES,
    RANK_FEATURES,
    RANKS,
    RECORD_BYTES,
    decode_bid_fields,
    decode_training_fields,
    encode_bid_batch,
    encode_record_batch,
)

from tests.helpers import ACTION_TABLE, ENGINE, build_bid_record, build_record


def sample_record(*, inactive_last: bool = False) -> bytes:
    hands = [[0] * 15 for _ in range(3)]
    hands[0][0] = 1
    hands[0][3] = 2
    hands[0][5] = 1
    hands[0][12] = 1
    hands[0][13] = 1
    hands[1][0] = 1
    hands[1][4] = 2
    hands[1][6] = 1
    hands[1][14] = 1
    hands[2][1] = 1
    hands[2][7] = 2
    hands[2][8] = 1
    hands[2][12] = 1
    last = [0] * 15
    last[3] = 1
    bottom = [0] * 15
    bottom[0] = 1
    bottom[1] = 1
    bottom[2] = 1
    return build_record(
        hands=hands,
        last=last,
        bottom=bottom,
        current=1,
        last_player=255 if inactive_last else 0,
        last_type=1,
        last_len=1,
        last_main=3,
        bombs=1,
        action=26142,
        position=1,
        result=-1,
        multiplier=2,
        game_id=(1 << 40) + 123,
    )


class FeatureTests(unittest.TestCase):
    def test_feature_shapes_and_one_hot_sums(self) -> None:
        record = sample_record()
        self.assertEqual(len(record), RECORD_BYTES)
        raw = torch.frombuffer(bytearray(record), dtype=torch.uint8).reshape(1, RECORD_BYTES)
        rank, global_features = encode_record_batch(raw)
        self.assertEqual(tuple(rank.shape), (1, RANKS, RANK_FEATURES))
        self.assertEqual(tuple(global_features.shape), (1, GLOBAL_FEATURES))
        # Each rank token: own-hand one-hot + last one-hot + played one-hot + bottom one-hot.
        sums = rank.sum(dim=2)
        self.assertTrue(torch.allclose(sums, torch.full_like(sums, 4.0)))
        self.assertEqual(float(rank.sum().item()), 60.0)
        # Current = landlord_down, last player = landlord, type = SINGLE.
        self.assertEqual(global_features[0, 0:3].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(global_features[0, 3:7].tolist(), [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(global_features[0, 7 + 1].item(), 1.0)
        self.assertEqual(global_features[0, 24].item(), 1.0 / 8.0)

    def test_decode_training_fields(self) -> None:
        raw = torch.frombuffer(bytearray(sample_record()), dtype=torch.uint8).reshape(1, RECORD_BYTES)
        action, result, position = decode_training_fields(raw)
        self.assertEqual(action.tolist(), [26142])
        self.assertEqual(result.tolist(), [-1.0])
        self.assertEqual(position.tolist(), [1])

    def test_inactive_last_move_is_normalised_to_pass(self) -> None:
        raw_active = torch.frombuffer(bytearray(sample_record()), dtype=torch.uint8).reshape(1, RECORD_BYTES)
        raw_inactive = torch.frombuffer(
            bytearray(sample_record(inactive_last=True)), dtype=torch.uint8
        ).reshape(1, RECORD_BYTES)
        active_rank, _ = encode_record_batch(raw_active)
        inactive_rank, _ = encode_record_batch(raw_inactive)
        # Replacing the active last move with "inactive" increases the played count
        # of that rank by one and zeroes the last-move one-hot.
        self.assertNotEqual(active_rank.tolist(), inactive_rank.tolist())
        self.assertGreaterEqual(float(inactive_rank.min().item()), 0.0)
        self.assertLessEqual(float(inactive_rank.max().item()), 1.0)

    def test_swapping_opponent_hands_does_not_change_features(self) -> None:
        # The acting landlord's cards and all public counts are identical in both
        # records; only which farmer owns which ranks differs. The network must
        # not be able to tell those two hidden worlds apart.
        first_hands = [[0] * 15 for _ in range(3)]
        first_hands[0][0] = 1
        first_hands[1][2] = 1
        first_hands[1][3] = 1
        first_hands[2][1] = 1
        first_hands[2][4] = 1
        second_hands = [first_hands[0], first_hands[2], first_hands[1]]

        first = torch.frombuffer(
            bytearray(build_record(hands=first_hands, current=0, position=0)),
            dtype=torch.uint8,
        ).reshape(1, RECORD_BYTES)
        second = torch.frombuffer(
            bytearray(build_record(hands=second_hands, current=0, position=0)),
            dtype=torch.uint8,
        ).reshape(1, RECORD_BYTES)
        first_rank, first_global = encode_record_batch(first)
        second_rank, second_global = encode_record_batch(second)
        self.assertTrue(torch.equal(first_rank, second_rank))
        self.assertTrue(torch.equal(first_global, second_global))

    def test_cpp_and_python_encoders_match_exactly(self) -> None:
        if not ENGINE.is_file() or not ACTION_TABLE.is_file():
            self.skipTest("C++ engine/action table not built; run scripts/build_cpp.sh")
        for inactive in (False, True):
            record = sample_record(inactive_last=inactive)
            output = subprocess.check_output(
                [str(ENGINE), "dump-features", "--state-hex", record.hex()],
                text=True,
            )
            cpp = json.loads(output)
            raw = torch.frombuffer(bytearray(record), dtype=torch.uint8).reshape(1, RECORD_BYTES)
            rank, global_features = encode_record_batch(raw)
            cpp_rank = np.asarray(cpp["rank_features"], dtype=np.float32).reshape(
                RANKS, RANK_FEATURES
            )
            cpp_global = np.asarray(cpp["global_features"], dtype=np.float32)
            self.assertTrue(np.array_equal(rank.numpy()[0], cpp_rank))
            self.assertTrue(np.array_equal(global_features.numpy()[0], cpp_global))

    def test_bid_feature_layout_and_decode(self) -> None:
        hand = [0] * 15
        hand[0] = 2
        hand[3] = 1
        record = build_bid_record(
            hand=hand,
            mode=1,
            phase=2,
            highest_score=2,
            provisional_rel=3,
            caller_rel=1,
            call_passed_rel=0b101,
            rob_done_rel=0b010,
            actions_taken=3,
            robs=1,
            action=4,
            seat=2,
            result=-1,
            multiplier=2,
            game_id=123,
        )
        self.assertEqual(len(record), BID_RECORD_BYTES)
        raw = torch.frombuffer(bytearray(record), dtype=torch.uint8).reshape(
            1, BID_RECORD_BYTES
        )
        rank, global_features = encode_bid_batch(raw)
        self.assertEqual(tuple(rank.shape), (1, RANKS, BID_RANK_FEATURES))
        self.assertEqual(tuple(global_features.shape), (1, BID_GLOBAL_FEATURES))
        self.assertTrue(torch.allclose(rank.sum(dim=2), torch.ones(1, RANKS)))
        limits = [(0, 2), (2, 3), (5, 4), (9, 4), (13, 4)]
        for start, width in limits:
            self.assertEqual(float(global_features[0, start : start + width].sum()), 1.0)
        self.assertEqual(global_features[0, 0:2].tolist(), [0.0, 1.0])
        self.assertEqual(global_features[0, 2:5].tolist(), [0.0, 0.0, 1.0])
        self.assertEqual(global_features[0, 17:20].tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(global_features[0, 20:23].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(global_features[0, 23].item(), 0.5)
        self.assertEqual(global_features[0, 24].item(), 0.5)
        self.assertAlmostEqual(global_features[0, 25].item(), 2.0 / 3.0, places=6)
        self.assertTrue(torch.equal(global_features[0, 26:], torch.zeros(6)))
        action, result, seat = decode_bid_fields(raw)
        self.assertEqual(action.tolist(), [4])
        self.assertEqual(result.tolist(), [-1.0])
        self.assertEqual(seat.tolist(), [2])
        self.assertEqual(BID_ACTION_COUNT, 6)

    def test_cpp_and_python_bid_encoders_match_exactly(self) -> None:
        if not ENGINE.is_file() or not ACTION_TABLE.is_file():
            self.skipTest("C++ engine/action table not built; run scripts/build_cpp.sh")
        record = build_bid_record(
            hand=[1, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            mode=1,
            phase=2,
            highest_score=2,
            provisional_rel=3,
            caller_rel=10,  # deliberately out of range: C++ and Python both clamp
            call_passed_rel=0b101,
            rob_done_rel=0b010,
            actions_taken=5,
            robs=1,
            action=5,
            seat=1,
            result=-1,
            multiplier=3,
            game_id=99,
        )
        output = subprocess.check_output(
            [str(ENGINE), "dump-bid-features", "--record-hex", record.hex()],
            text=True,
        )
        cpp = json.loads(output)
        raw = torch.frombuffer(bytearray(record), dtype=torch.uint8).reshape(
            1, BID_RECORD_BYTES
        )
        rank, global_features = encode_bid_batch(raw)
        cpp_rank = np.asarray(cpp["rank_features"], dtype=np.float32).reshape(
            RANKS, BID_RANK_FEATURES
        )
        cpp_global = np.asarray(cpp["global_features"], dtype=np.float32)
        self.assertTrue(np.array_equal(rank.numpy()[0], cpp_rank))
        self.assertTrue(np.array_equal(global_features.numpy()[0], cpp_global))


if __name__ == "__main__":
    unittest.main()
