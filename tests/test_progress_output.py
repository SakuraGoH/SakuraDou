from __future__ import annotations

import unittest

from sakuradou.logging_utils import (
    format_gate_progress,
    format_gate_score,
    format_selfplay_progress,
)


class ProgressOutputTests(unittest.TestCase):
    def test_selfplay_progress_format(self) -> None:
        self.assertEqual(
            format_selfplay_progress(100, 3000),
            "已完成局数 100/3000",
        )

    def test_gate_game_progress_names_winning_weight(self) -> None:
        candidate = format_gate_progress(5, 600, True)
        self.assertEqual(
            candidate,
            "已完成局数 5/600 | 本轮胜者权重: 测试权重",
        )
        best = format_gate_progress(6, 600, False)
        self.assertEqual(
            best,
            "已完成局数 6/600 | 本轮胜者权重: 最佳权重",
        )

    def test_gate_summary_has_both_scores_and_win_rates(self) -> None:
        passed = format_gate_score(4, 6, 0.55, True)
        self.assertIn("所有对局完成", passed)
        self.assertIn("比分 测试权重 4 : 2 最佳权重", passed)
        self.assertIn("测试权重胜率 66.67% (4/6)", passed)
        self.assertIn("最佳权重胜率 33.33% (2/6)", passed)
        self.assertIn("结果 PASS", passed)
        rejected = format_gate_score(1, 6, 0.55, False)
        self.assertIn("比分 测试权重 1 : 5 最佳权重", rejected)
        self.assertIn("结果 REJECT", rejected)


if __name__ == "__main__":
    unittest.main()
