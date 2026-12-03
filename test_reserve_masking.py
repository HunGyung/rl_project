import json
import math
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from analyze_reserve import analyze_run, classify_breach_event
from annual_env import AnnualESSEnv
from dqn import DuelingQ
import run as run_mod
from run import POLICIES_COMPARE, _summarize_annual, evaluate, save_settings, write_csv


class SoCReserveMaskingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8"))
        self.cfg["soc_reserve_enabled"] = True
        self.cfg["soc_reserve"] = 0.5
        self.cfg["soc_reserve_months"] = [1, 2, 7, 8, 9, 12]
        self.cfg["soc_reserve_measured_only"] = True
        self.cfg["self_discharge_per_day"] = 0.0
        # power_fraction=0.05, duration=2.0 -> train_max=100 => power=5 kW, capacity=10 kWh

    def _env(self, rows, forecasts=None, self_discharge=0.0):
        cfg = dict(self.cfg, self_discharge_per_day=self_discharge)
        months = {}
        for dt, load in rows:
            months.setdefault(dt.month, []).append((dt, load))
        fc = [load for _, load in rows] if forecasts is None else forecasts
        return AnnualESSEnv(months, cfg, train_max=100.0, forecasts=fc)

    def test_reserve_mask_active_only_in_ratchet_metered_hours(self):
        rows = [
            (datetime(2012, 1, 2, 0), 100.0),   # 성수기 + 비계량(band=0)
            (datetime(2012, 1, 2, 10), 100.0),  # 성수기 + 계량(band=2)
            (datetime(2012, 3, 2, 10), 100.0),  # 비성수기 + 계량(band=2)
        ]
        env = self._env(rows)
        env.reset()
        # initial_soc = 0.5 == soc_reserve
        env.i = 0  # 성수기 비계량 -> 일반 방전 허용
        np.testing.assert_array_equal(env.action_mask(), [True, True, True, True, True, True])

        env.i = 1  # 성수기 계량, soc == 0.5 -> 행동 3, 4 차단 / 행동 5 허용
        np.testing.assert_array_equal(env.action_mask(), [True, True, True, False, False, True])

        env.i = 2  # 비성수기(3월) 계량 -> 일반 방전 허용
        np.testing.assert_array_equal(env.action_mask(), [True, True, True, True, True, True])

        # 물리 하한(soc_min=0.1) 도달 시에는 행동 5도 차단
        env.energy = env.capacity * self.cfg["soc_min"]
        env.i = 1
        np.testing.assert_array_equal(env.action_mask(), [True, True, True, False, False, False])

    def test_arbitrage_discharge_clamps_at_reserve_and_peak_defense_uses_reserve_zone(self):
        # 1월 평일 계량 시간(10시, 11시)
        rows = [
            (datetime(2012, 1, 2, 10), 100.0),
            (datetime(2012, 1, 2, 11), 120.0),
        ]
        env = self._env(rows, forecasts=[100.0, 120.0])
        env.reset()
        # 시작 SoC를 0.6으로 설정 (capacity=10 kWh => 6 kWh, reserve=5 kWh)
        env.energy = env.capacity * 0.6
        # Action 4(-100% = -5 kW) 요청 -> 예비선 0.5(5 kWh)에서 멈춰야 함
        _, _, done, info1 = env.step(4)
        self.assertFalse(done)
        expected_max_arb_discharge = (0.6 - 0.5) * env.capacity * env.eta
        self.assertAlmostEqual(info1["discharge_kw"], expected_max_arb_discharge, places=6)
        self.assertAlmostEqual(info1["soc"], 0.5, places=6)
        self.assertGreater(info1["reserve_clamped_kw"], 0.0)
        self.assertEqual(info1["used_reserve_zone"], 0)

        # 다음 시간(11시): soc == 0.5이므로 일반 방전(3, 4)은 마스킹되고 피크 방어(5)만 가능
        np.testing.assert_array_equal(env.action_mask(), [True, True, True, False, False, True])
        _, _, done, info2 = env.step(5)
        self.assertTrue(done)
        self.assertGreater(info2["discharge_kw"], 0.0)
        self.assertLess(info2["soc"], 0.5)
        self.assertEqual(info2["used_reserve_zone"], 1)
        self.assertAlmostEqual(info2["reserve_discharge_kwh"], info2["discharge_kw"], places=6)

    def test_self_discharge_below_reserve_does_not_inflate_energy(self):
        rows = [
            (datetime(2012, 1, 2, 10), 100.0),
            (datetime(2012, 1, 2, 11), 100.0),
        ]
        env = self._env(rows, self_discharge=0.01)
        env.reset()
        env.energy = env.capacity * 0.3  # reserve(0.5)보다 아래, soc_min(0.1)보다 위
        before = env.energy
        _, _, _, info = env.step(2)  # 대기
        self.assertLess(env.energy, before)
        self.assertGreaterEqual(env.energy, env.capacity * self.cfg["soc_min"] - 1e-9)
        self.assertEqual(info["reserve_masked"], 1)

    def test_terminal_step_action_mask_does_not_crash(self):
        rows = [(datetime(2012, 1, 2, 10), 100.0)]
        env = self._env(rows)
        env.reset()
        _, _, done, _ = env.step(2)
        self.assertTrue(done)
        self.assertFalse(env.is_reserve_active())
        mask = env.action_mask()
        np.testing.assert_array_equal(mask, np.ones(6, dtype=bool))

    def test_breach_cause_classifier_distinguishes_all_modes(self):
        eta = math.sqrt(0.83)
        common = dict(
            billing_peak_before_kw=100.0,
            power_kw=20.0,
            capacity_kwh=40.0,
            eta=eta,
            soc_min=0.1,
            soc_reserve=0.5,
        )

        # 1. 방어 성공
        ok = classify_breach_event(
            load_kw=115.0, grid_kw=100.0, forecast_kw=116.0,
            action=5, requested_kw=-16.0, discharge_kw=15.0, soc_before=0.7,
            prior_day_arb_discharge_kwh=0.0, prior_day_peak_defense_kwh=0.0, **common,
        )
        self.assertEqual(ok["primary_cause"], "방어 성공")

        # 2. 차익거래 조기 고갈
        arb = classify_breach_event(
            load_kw=115.0, grid_kw=115.0, forecast_kw=116.0,
            action=2, requested_kw=0.0, discharge_kw=0.0, soc_before=0.1,
            prior_day_arb_discharge_kwh=14.0, prior_day_peak_defense_kwh=0.0, **common,
        )
        self.assertEqual(arb["primary_cause"], "차익거래 조기 고갈")

        # 3. 연속 피크 잔량 소진
        consec = classify_breach_event(
            load_kw=115.0, grid_kw=115.0, forecast_kw=116.0,
            action=5, requested_kw=-16.0, discharge_kw=0.0, soc_before=0.1,
            prior_day_arb_discharge_kwh=0.0, prior_day_peak_defense_kwh=14.0, **common,
        )
        self.assertEqual(consec["primary_cause"], "연속 피크 잔량 소진")

        # 4. 사전 충전 부족
        pre = classify_breach_event(
            load_kw=115.0, grid_kw=115.0, forecast_kw=116.0,
            action=5, requested_kw=-16.0, discharge_kw=0.0, soc_before=0.1,
            prior_day_arb_discharge_kwh=0.0, prior_day_peak_defense_kwh=0.0, **common,
        )
        self.assertEqual(pre["primary_cause"], "사전 충전 부족")

        # 5. 예측 과소(기습 피크)
        under = classify_breach_event(
            load_kw=115.0, grid_kw=110.0, forecast_kw=105.0,
            action=5, requested_kw=-5.0, discharge_kw=5.0, soc_before=0.8,
            prior_day_arb_discharge_kwh=0.0, prior_day_peak_defense_kwh=0.0, **common,
        )
        self.assertEqual(under["primary_cause"], "예측 과소(기습 피크)")

        # 6. 정책 미선택(행동 5 미사용)
        nod = classify_breach_event(
            load_kw=115.0, grid_kw=115.0, forecast_kw=116.0,
            action=2, requested_kw=0.0, discharge_kw=0.0, soc_before=0.8,
            prior_day_arb_discharge_kwh=0.0, prior_day_peak_defense_kwh=0.0, **common,
        )
        self.assertEqual(nod["primary_cause"], "정책 미선택(행동 5 미사용)")

        # 7. 출력 한계(정격 초과)
        cap = classify_breach_event(
            load_kw=130.0, grid_kw=110.0, forecast_kw=130.0,
            action=5, requested_kw=-20.0, discharge_kw=20.0, soc_before=0.8,
            prior_day_arb_discharge_kwh=0.0, prior_day_peak_defense_kwh=0.0, **common,
        )
        self.assertEqual(cap["primary_cause"], "출력 한계(정격 초과)")

    def test_evaluate_dict_models_and_full_analysis_pipeline(self):
        # 12개월 합성 데이터 (1월 10일 20시에 피크 스파이크 발생)
        months = {}
        for m in range(1, 13):
            day = datetime(2013, m, 10 if m == 1 else 2, 0)
            rows_m = []
            for h in range(24):
                load = 125.0 if (m == 1 and h == 20) else (105.0 if 10 <= h <= 19 else 80.0)
                rows_m.append((day + timedelta(hours=h), load))
            months[m] = rows_m
        forecasts = [load for m in range(1, 13) for _, load in months[m]]
        percentile_limits = [100.0 for _ in forecasts]

        reserve_cfg = dict(self.cfg, soc_reserve_enabled=True)
        base_cfg = dict(self.cfg, soc_reserve_enabled=False)
        val_res = AnnualESSEnv(months, reserve_cfg, train_max=120.0, forecasts=forecasts)
        val_base = AnnualESSEnv(months, base_cfg, train_max=120.0, forecasts=forecasts)

        models = {
            "rl_baseline": DuelingQ(val_base.obs_dim, val_base.n_actions).eval(),
            "rl_reserve": DuelingQ(val_res.obs_dim, val_res.n_actions).eval(),
        }
        policy_envs = {
            "rule_tou": val_base,
            "rule_percentile": val_base,
            "rl_baseline": val_base,
            "rl_reserve": val_res,
        }
        summaries, traces = evaluate(policy_envs, models, policies=POLICIES_COMPARE, percentile_limits=percentile_limits)
        annual = _summarize_annual(summaries, POLICIES_COMPARE)
        self.assertEqual({r["policy"] for r in annual}, {"original", *POLICIES_COMPARE})

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            case_dir = run_dir / "p05_h2"
            case_dir.mkdir()
            meta = dict(
                factory="B", seed=0, episodes=24,
                soc_reserve_enabled=True, soc_reserve=0.5,
                soc_reserve_months=[1, 2, 7, 8, 9, 12], compare_baseline=True,
                status="complete",
            )
            save_settings(run_dir, meta)
            save_settings(case_dir, dict(meta, config=reserve_cfg, baseline_config=base_cfg,
                                          power_kw=val_res.power, capacity_kwh=val_res.capacity))
            write_csv(case_dir / "validation_monthly.csv", summaries)
            write_csv(case_dir / "validation_hourly.csv", traces)
            write_csv(case_dir / "validation_annual.csv", annual)
            write_csv(case_dir / "validation_history.csv", [
                dict(episode=24, policy="rl_reserve", net_saving_won=100000.0,
                     bill_saving_won=120000.0, demand_saving_won=80000.0,
                     peak_breach_hours=0, best_net_saving_won=100000.0, best_episode=24, improved=1)
            ])
            write_csv(case_dir / "baseline_validation_history.csv", [
                dict(episode=24, policy="rl_baseline", net_saving_won=50000.0,
                     bill_saving_won=70000.0, demand_saving_won=30000.0,
                     peak_breach_hours=1, best_net_saving_won=50000.0, best_episode=24, improved=1)
            ])
            analysis_dir = analyze_run(run_dir, make_plots=True)
            for fname in (
                "peak_defense_comparison.csv",
                "peak_breach_events.csv",
                "failure_cause_summary.csv",
                "monthly_peak_comparison.csv",
                "analysis_summary.md",
            ):
                self.assertTrue((analysis_dir / fname).is_file(), f"Missing {fname}")
            fig_dir = analysis_dir / "figures"
            for fname in (
                "fig1_grid_savings_and_tradeoff.png",
                "fig2_monthly_ratchet_peaks.png",
                "fig3_failure_cause_breakdown.png",
                "fig4_soc_reserve_mechanism_and_threat_soc.png",
                "fig5_critical_peak_day_1.png",
                "fig5_critical_peak_day_2.png",
                "fig6_action_profile_and_training_curve.png",
                "per_condition/p05_h2/monthly_peaks.png",
            ):
                p = fig_dir / fname
                self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing or empty {fname}")

    def test_run_cli_accepts_forecaster_tau_and_no_compare_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_file = tmp_path / "dummy.csv"
            data_file.write_text("dummy\n", encoding="utf-8")
            out_dir = tmp_path / "run_tau098"

            train_start = datetime(2012, 1, 1, 0)
            val_start = datetime(2013, 1, 1, 0)
            train_months = {1: [(train_start + timedelta(hours=h), 100.0 + (h % 24) * 5.0) for h in range(216)]}
            val_months = {1: [(val_start + timedelta(hours=h), 105.0 + (h % 24) * 5.0) for h in range(96)]}

            def fake_load_year(_path, year):
                return train_months if year == 2012 else val_months

            argv = [
                "run.py", "--factory", "A", "--episodes", "1", "--eval-every", "1",
                "--power-percent", "5", "--duration-hours", "2", "--seed", "0",
                "--soc-reserve", "0.5", "--forecaster-tau", "0.98",
                "--no-compare-baseline", "--no-plots",
                "--data", str(data_file), "--output", str(out_dir),
            ]
            with mock.patch.object(run_mod, "load_year", side_effect=fake_load_year), \
                 mock.patch.object(sys, "argv", argv):
                run_mod.main()

            meta = json.loads((out_dir / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "complete")
            self.assertFalse(meta["compare_baseline"])
            self.assertAlmostEqual(meta["forecaster_tau"], 0.98, places=6)
            self.assertAlmostEqual(meta["forecaster"]["tau"], 0.98, places=6)
            self.assertTrue((out_dir / "p05_h2" / "validation_annual.csv").is_file())
            self.assertTrue((out_dir / "p05_h2" / "last_validation_monthly.csv").is_file())
            self.assertFalse((out_dir / "p05_h2" / "baseline_last_validation_monthly.csv").exists())
            self.assertTrue((out_dir / "analysis" / "failure_cause_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
