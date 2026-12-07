"""판정 도구 (2026-12-04): final 실행 폴더 읽기, 2014 규칙 평가 단계, 고정 마진 규칙, 강건성 조건. 2014 데이터로 평가하지 않는다."""
import csv
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import judge_candidates as jc
from ess.annual_env import AnnualESSEnv
from ess.dqn import DuelingQ
from ess.rules import margin_flags
from run import run_policy

ROOT = Path(__file__).resolve().parents[1]


class FinalRunFolderTests(unittest.TestCase):
    """final 실행 폴더: final_model.pt와 test_annual.csv를 읽고, 다시 계산한 값이 기록과 다르면 멈춘다."""

    def case(self, folder, recorded_year1=100.0):
        case = Path(folder) / "p05_h1"
        case.mkdir()
        meta = dict(config={"x": 1}, stage="final", factory="A", seed=0, candidate=None, forecaster={"r": 1},
                    data_sha256=hashlib.sha256(jc.data_file("A").read_bytes()).hexdigest(),
                    observation_size=50, action_count=6)
        (case / "settings.json").write_text(json.dumps(meta), encoding="utf-8")
        torch.save(DuelingQ(50, 6).state_dict(), case / "final_model.pt")
        with (case / "test_annual.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["scenario", "policy", "net_saving_won"])
            w.writeheader()
            w.writerows([dict(scenario="year1", policy="rl", net_saving_won=recorded_year1),
                         dict(scenario="steady", policy="rl", net_saving_won=200.0),
                         dict(scenario="year1", policy="original", net_saving_won=0.0)])
        return case

    def run_case(self, case):
        inputs = SimpleNamespace(forecaster=SimpleNamespace(report={"r": 1}))
        env = SimpleNamespace(obs_dim=50, n_actions=6)
        with patch.object(jc, "stage_inputs", return_value=inputs) as stage_inputs, \
                patch.object(jc, "build", return_value=(None, env)), \
                patch.object(jc, "measure", return_value=dict(m2_y1_net_won=100, m3_steady_net_won=200)):
            row = jc.measure_case((str(case), "B0-y1"))
        self.assertEqual(stage_inputs.call_args.args[0], "final")
        return row

    def test_final_folder_reads_the_final_model_and_test_record(self):
        with tempfile.TemporaryDirectory() as folder:
            row = self.run_case(self.case(folder))
        self.assertEqual((row["stage"], row["variant"], row["m2_y1_net_won"]), ("final", "B0-y1", 100))

    def test_final_folder_stops_when_the_record_differs(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                self.run_case(self.case(folder, recorded_year1=105.0))

    def test_final_folder_needs_the_final_model(self):
        with tempfile.TemporaryDirectory() as folder:
            case = self.case(folder)
            (case / "final_model.pt").rename(case / "last_model.pt")
            with self.assertRaises(FileNotFoundError):
                self.run_case(case)


class RuleStageTests(unittest.TestCase):
    def test_rules_follow_the_requested_stage(self):
        calls = []

        def fake_build(stage, cfg, factory, options, multiplier=1.0):
            calls.append(stage)
            env = SimpleNamespace(reserved_soc_floor=lambda: 0.9)
            return SimpleNamespace(target_env=env), env

        with patch.object(jc, "build", side_effect=fake_build), patch.object(jc, "measure", return_value={}):
            row = jc.rule_case(("C", 1, "S3_rated", "final"))
        self.assertEqual(set(calls), {"final"})
        self.assertEqual(row["stage"], "final")


class FixedMarginTests(unittest.TestCase):
    def test_fixed_flags_reproduce_the_margin_rule(self):
        cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        start = datetime(2013, 7, 1)
        rows = [(start + timedelta(hours=h), 100.0 + 20 * (9 <= (h % 24) < 18)) for h in range(24 * 7)]
        env = lambda: AnnualESSEnv({(2013, 7): rows}, cfg, 200, [x for _, x in rows])
        expected = [t["action"] for t in run_policy(env(), "rule_margin").history]
        fixed = env()
        actual = [t["action"] for t in run_policy(fixed, jc.fixed_margin_policy(margin_flags(fixed))).history]
        self.assertEqual(actual, expected)
        self.assertIn(4, expected)


class RobustConditionTests(unittest.TestCase):
    def test_conditions_are_the_preregistered_ones(self):
        # 최종_계획서 7-3절 (2026-12-04, 2014 실행 전 고정)
        self.assertEqual(jc.ROBUST_CONDITIONS,
                         (("base", 1.0, None), ("load_x0.90", 0.90, None), ("load_x0.99", 0.99, None),
                          ("load_x1.01", 1.01, None), ("load_x1.10", 1.10, None), ("eta_0.78", 1.0, 0.78),
                          ("eta_0.88", 1.0, 0.88)))

    def test_summary_reports_change_from_the_base_median(self):
        def row(seed, label, m2, m1=0):
            return dict(variant="B0-y1", factory="C", condition="p05_h1", seed=seed, perturbation=label,
                        m2_y1_net_won=m2 * 1e4, m1_y1_demand_won=m1 * 1e4, violations=0)
        rows = [row(s, "base", v) for s, v in enumerate((100, 110, 120))]
        rows += [row(s, "load_x1.10", v) for s, v in enumerate((90, 99, 130))]
        summary = {r["perturbation"]: r for r in jc.robust_summary(rows)}
        self.assertEqual((summary["base"]["m2_median_man"], summary["base"]["m2_change_man"]), (110, 0))
        self.assertEqual((summary["load_x1.10"]["m2_median_man"], summary["load_x1.10"]["m2_change_man"]), (99, -11))
        self.assertEqual(summary["load_x1.10"]["m2_change_pct"], -10.0)


if __name__ == "__main__":
    unittest.main()
