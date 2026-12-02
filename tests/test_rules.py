import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from ess.annual_env import AnnualESSEnv
from ess.rules import margin_flags, percentile_thresholds
from reference_lines import pass_line, position
from run import run_policy

ROOT = Path(__file__).resolve().parents[1]


class PercentileRuleTests(unittest.TestCase):
    def test_uses_only_prior_days_same_hour_in_rolling_window(self):
        date = datetime(2013, 1, 8, 10)
        prior = [(date - timedelta(days=d), float(8 - d)) for d in range(1, 8)]
        prior += [(date - timedelta(days=8), 10000), (date - timedelta(days=1, hours=1), 10000)]
        rows = [(date, 2000), (date + timedelta(days=1), 3000)]
        thresholds = percentile_thresholds(rows, prior)
        self.assertAlmostEqual(thresholds[0], 6.7)
        self.assertGreater(thresholds[1], 1000)
        self.assertEqual(percentile_thresholds([(date, 9000)], prior)[0], thresholds[0])

    def test_missing_history_leaves_threshold_unset(self):
        date = datetime(2013, 1, 8, 10)
        self.assertEqual(percentile_thresholds([(date, 10)], [(date - timedelta(days=1), 20)]), [None])


class MarginRuleTests(unittest.TestCase):
    """마진 규칙: 요금 차이가 경부하 충전비(÷ 효율)와 열화비보다 클 때만 충·방전한다."""

    def env(self, day):
        cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        cfg["self_discharge_per_day"] = 0
        rows = [(day.replace(hour=2), 100.0), (day.replace(hour=14), 100.0)]  # 경부하, 최대부하(여름·봄 평일)
        return AnnualESSEnv({(day.year, day.month): rows}, cfg, 120, [0.0, 0.0])

    def test_summer_weekday_spread_beats_charging_and_wear(self):
        # 2013-07-01 월요일: 최대부하 188.4원 > 경부하 53.4 ÷ 0.83 + 열화비 약 68.9원
        env = self.env(datetime(2013, 7, 1))
        self.assertEqual(margin_flags(env), [(True, False), (True, True)])
        actions = [row["action"] for row in run_policy(env, "rule_margin").history]
        self.assertEqual(actions, [0, 4])

    def test_spring_weekday_spread_is_smaller_than_cost(self):
        # 2013-04-01 월요일: 봄가을 최대부하 106.6원 < 비용 약 133원 → 충전도 방전도 하지 않는다
        env = self.env(datetime(2013, 4, 1))
        self.assertEqual(margin_flags(env), [(False, False), (False, False)])
        actions = [row["action"] for row in run_policy(env, "rule_margin").history]
        self.assertEqual(actions, [2, 2])


class PassLineTests(unittest.TestCase):
    def test_pass_line_places_breakeven_between_margin_rule_and_upper_bound(self):
        self.assertAlmostEqual(position(0.5, 0.0, 1.0), 0.5)
        self.assertAlmostEqual(pass_line(0.033, 1.140), (1 - 0.033) / (1.140 - 0.033))
        self.assertGreater(pass_line(0.091, 0.566), 1)      # 상한으로도 본전이 안 되는 칸
        self.assertIsNone(pass_line(0.5, 0.4))               # 상한이 규칙보다 낮으면 정의하지 않는다
