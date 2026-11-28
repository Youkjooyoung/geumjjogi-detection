"""eval/metrics.py 테스트. 실행: python -m unittest discover -s tests -t . -v"""
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from eval.metrics import bootstrap_ci, extraction_recall, kappa, match_events, no_yield_f1, not_stopped_f1, yield_rate_error


def events(rows):
    return pd.DataFrame(rows, columns=["video", "cls", "t_enter_s"])


class F1Test(unittest.TestCase):
    def test_hand_computed(self):
        # 미양보 기준: TP 1, FN 1, FP 1 → 정밀도 0.5, 재현율 0.5, F1 0.5
        y_true = ["no_yield", "no_yield", "yield", "yield"]
        y_pred = ["no_yield", "yield", "no_yield", "yield"]
        self.assertAlmostEqual(no_yield_f1(y_true, y_pred), 0.5)

    def test_true_exclude_is_dropped(self):
        self.assertAlmostEqual(no_yield_f1(["no_yield", "exclude"], ["no_yield", "no_yield"]), 1.0)

    def test_predicted_exclude_counts_as_miss(self):
        # TP 1, FN 1 → 정밀도 1, 재현율 0.5, F1 2/3
        self.assertAlmostEqual(no_yield_f1(["no_yield", "no_yield"], ["no_yield", "exclude"]), 2 / 3)


class RedF1Test(unittest.TestCase):
    def test_hand_computed(self):
        # 미정지 기준: TP 1, FN 1, FP 1 → F1 0.5
        y_true = ["not_stopped", "not_stopped", "stopped", "stopped"]
        y_pred = ["not_stopped", "stopped", "not_stopped", "stopped"]
        self.assertAlmostEqual(not_stopped_f1(y_true, y_pred), 0.5)

    def test_true_na_and_exclude_are_dropped(self):
        y_true = ["not_stopped", "na", "exclude"]
        y_pred = ["not_stopped", "not_stopped", "not_stopped"]
        self.assertAlmostEqual(not_stopped_f1(y_true, y_pred), 1.0)

    def test_predicted_na_or_exclude_counts_as_miss(self):
        # TP 1, FN 2 → 정밀도 1, 재현율 1/3, F1 0.5
        self.assertAlmostEqual(not_stopped_f1(["not_stopped"] * 3, ["not_stopped", "na", "exclude"]), 0.5)

    def test_no_target_is_nan(self):
        self.assertTrue(math.isnan(not_stopped_f1(["na", "exclude"], ["not_stopped", "stopped"])))


class MatchTest(unittest.TestCase):
    def test_window_and_cls(self):
        gt = events([("A", "vehicle", 10.0), ("A", "vehicle", 50.0), ("A", "motorcycle", 80.0)])
        pred = events([("A", "vehicle", 12.0), ("A", "vehicle", 53.0), ("A", "vehicle", 80.0)])
        # 2초 차이는 일치, 3초 차이는 불일치, 차종이 다르면 불일치
        self.assertEqual(match_events(gt, pred, 2.0), [(0, 0)])

    def test_one_to_one(self):
        gt = events([("A", "vehicle", 10.0), ("A", "vehicle", 11.0)])
        pred = events([("A", "vehicle", 10.5)])
        self.assertEqual(len(match_events(gt, pred, 2.0)), 1)

    def test_extraction_recall(self):
        gt = events([("A", "vehicle", 10.0), ("A", "vehicle", 50.0)])
        pred = events([("A", "vehicle", 11.0)])
        with tempfile.TemporaryDirectory() as tmp:
            gt_path, pred_path = Path(tmp) / "gt.csv", Path(tmp) / "pred.csv"
            gt.to_csv(gt_path, index=False, encoding="utf-8-sig")
            pred.to_csv(pred_path, index=False, encoding="utf-8-sig")
            self.assertAlmostEqual(extraction_recall(str(gt_path), str(pred_path), 2.0), 0.5)


class OtherMetricsTest(unittest.TestCase):
    def test_kappa(self):
        same = ["yield", "no_yield", "exclude", "yield"]
        self.assertAlmostEqual(kappa(same, same), 1.0)
        # 관측 일치 0.5, 우연 일치 0.5 → kappa 0
        self.assertAlmostEqual(kappa(["yield", "yield", "no_yield", "no_yield"],
                                     ["yield", "no_yield", "yield", "no_yield"]), 0.0)

    def test_yield_rate_error(self):
        self.assertAlmostEqual(yield_rate_error(0.30, 0.22), 8.0)

    def test_bootstrap_ci(self):
        y_true = ["no_yield", "yield"] * 10
        self.assertEqual(bootstrap_ci(y_true, y_true, 200), (1.0, 1.0))
        y_pred = ["no_yield", "yield", "yield", "yield"] * 5
        low, high = bootstrap_ci(y_true, y_pred, 200)
        self.assertTrue(0.0 <= low <= no_yield_f1(y_true, y_pred) <= high <= 1.0)

    def test_bootstrap_ci_for_not_stopped(self):
        # 판정 대상이 2건뿐이라 재표본의 일부는 na만 뽑혀 F1이 nan이 된다 → 그 회차는 빼고 구간을 낸다
        y_true = ["not_stopped", "stopped"] + ["na"] * 4
        y_pred = ["not_stopped", "stopped"] + ["na"] * 4
        self.assertEqual(bootstrap_ci(y_true, y_pred, 200, not_stopped_f1), (0.0, 1.0))
        y_true = ["not_stopped", "stopped"] * 10
        y_pred = ["not_stopped", "stopped", "stopped", "stopped"] * 5
        low, high = bootstrap_ci(y_true, y_pred, 200, not_stopped_f1)
        self.assertTrue(0.0 <= low <= not_stopped_f1(y_true, y_pred) <= high <= 1.0)


if __name__ == "__main__":
    unittest.main()
