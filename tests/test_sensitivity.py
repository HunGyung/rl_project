"""비용 민감도 · 스파이크 구조 (2026-12-04, 2014 실행 전 정의 고정)."""
import json
import math
import unittest
from datetime import datetime
from pathlib import Path

import sensitivity as sens
import spike_structure as spike
from ess import economics as eco

ROOT = Path(__file__).resolve().parents[1]


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

    def test_base_matches_the_year1_economics(self):
        size = eco.size_from_run(378.0, 378.0)
        result = dict(bill_saving_won=2e7, discharge_kwh=60000.0)
        expected = eco.economics_by_basis(size, result, result, self.cfg["round_trip_efficiency"], "year1",
                                          cycle_life=self.cfg["cycle_life"],
                                          calendar_life=self.cfg["calendar_life_years"])["breakeven_ratio"]
        self.assertAlmostEqual(sens.breakeven(378.0, 378.0, 2e7, 60000.0, self.cfg), expected)

    def test_scenarios_are_the_preregistered_ones(self):
        self.assertEqual([name for name, _ in sens.SCENARIOS],
                         ["base", "cost_x0.5", "cost_x0.7", "cost_x0.9", "cost_x1.1", "cost_x1.3", "pnnl_2030",
                          "discount_3", "discount_8", "no_residual"])

    def test_cheaper_equipment_raises_the_breakeven_ratio(self):
        base = sens.breakeven(378.0, 378.0, 2e7, 60000.0, self.cfg)
        cheap = sens.breakeven(378.0, 378.0, 2e7, 60000.0, self.cfg, cost_multiplier=0.5)
        self.assertGreater(cheap, base)

    def test_reference_mismatch_stops(self):
        ref = dict(factory="C", condition="p05_h1", power_kw="378", capacity_kwh="378",
                   margin_year1_bill_saving_won="2e7", margin_year1_discharge_kwh="60000",
                   arbitrage_upper_year1_bill_saving_won="2e7", arbitrage_upper_year1_discharge_kwh="60000",
                   upper_year1_bill_saving_won="2e7", upper_year1_discharge_kwh="60000",
                   margin_breakeven="0.5", arbitrage_upper_breakeven="0.5", upper_breakeven="0.5",
                   rl_breakeven_median="")
        with self.assertRaises(RuntimeError):
            sens.sensitivity([ref], {}, self.cfg)


class SpikeHelperTests(unittest.TestCase):
    def test_months_between_counts_calendar_months(self):
        self.assertEqual(spike._months_between(datetime(2012, 8, 16, 14), datetime(2013, 1, 1)), 5)
        self.assertEqual(spike._months_between(datetime(2012, 7, 1), datetime(2013, 7, 1)), 12)


if __name__ == "__main__":
    unittest.main()
