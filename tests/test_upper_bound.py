import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from ess.annual_env import AnnualESSEnv
from ess.tariff_engine import original_monthly_peaks
from run import run_policy
from upper_bound import carried_months, solve_upper_bound

ROOT = Path(__file__).resolve().parents[1]


def month_rows(year, month, days):
    start = datetime(year, month, 1)
    return [(start + timedelta(hours=i), 100 + 40 * (9 <= (start + timedelta(hours=i)).hour < 18) + i % 5)
            for i in range(days * 24)]


class UpperBoundTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        self.target = {(2013, 7): month_rows(2013, 7, 7), (2013, 8): month_rows(2013, 8, 7)}
        self.prior = {(2012, 12): month_rows(2012, 12, 7)}

    def test_ratchet_window_differs_by_scenario(self):
        july, august = 2013 * 12 + 6, 2013 * 12 + 7
        own = {july, august}
        self.assertIn((august, True), carried_months(july, own, "steady"))
        self.assertIn((august - 12, False), carried_months(july, own, "year1"))
        self.assertIn((july, True), carried_months(august, own, "year1"))

    def test_upper_bound_is_at_least_idle_and_tou_policy(self):
        solved = solve_upper_bound(self.target, self.prior, self.cfg, 150, "year1")
        rows = [row for month in sorted(self.target) for row in self.target[month]]
        env = AnnualESSEnv(self.target, self.cfg, 150, [load for _, load in rows])
        env.set_opening(original_monthly_peaks(self.prior, self.cfg))
        tou = run_policy(env, "rule_tou").summary()
        self.assertAlmostEqual(solved["base_bill_won"], tou["base_bill_won"], places=3)
        self.assertGreaterEqual(solved["net_saving_won"], tou["net_saving_won"] - 1e-3)
        env.set_opening(original_monthly_peaks(self.prior, self.cfg))
        state, done = env.reset(), False
        while not done:
            state, _, done, _ = env.step(2)
        self.assertGreaterEqual(solved["net_saving_won"], env.summary()["net_saving_won"] - 1e-3)


if __name__ == "__main__":
    unittest.main()
