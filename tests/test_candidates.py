"""후보 실험 옵션 (2026-12-03): K1 예비량 비율, K2 정격 1시간 예비량, K3 4시간 예측 상태, K4 LP-MPC, K5 MSE, D5 차단."""
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from ess.annual_env import AnnualESSEnv
from ess.battery import dispatch
from ess.dqn import train
from ess.forecaster import QuantileForecaster
from ess.lp_mpc import LPMPCAnnualESSEnv, build_horizon_forecasts
from ess.tariff_engine import month_index, tariff

ROOT = Path(__file__).resolve().parents[1]


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        self.cfg["self_discharge_per_day"] = 0
        self.jan = datetime(2012, 1, 31, 22)   # 래칫 대상 달, 겨울 최대부하 (계량)
        self.mar = datetime(2012, 3, 30, 10)   # 래칫 대상이 아닌 달, 최대부하 (계량)
        self.assertGreater(tariff(self.jan, self.cfg)[1], 0)
        self.assertGreater(tariff(self.mar, self.cfg)[1], 0)

    def env(self, date, forecast=100.0, opening=None, hours=4, **options):
        cfg = dict(self.cfg, power_fraction=0.05, duration_hours=hours)
        months = {date.month: [(date, 100.0)]}
        return AnnualESSEnv(months, cfg, 1000, [forecast], opening, **options)

    def set_soc(self, env, soc):
        env.reset()
        env.energy = soc * env.capacity

    def test_dispatch_default_floor_is_unchanged(self):
        cfg = dict(self.cfg)
        for request in (-50.0, -10.0, 0.0, 30.0):
            old_lower = cfg["soc_min"] * 100
            expected = min(max(0, -request), 50, 80, max(0, (30.0 - old_lower) * 0.9))
            self.assertEqual(dispatch(request, 80, 30.0, 50, 100, 0.9, cfg)[1], expected)
        self.assertAlmostEqual(dispatch(-50.0, 80, 30.0, 50, 100, 0.9, cfg, discharge_floor=25.0)[1], 4.5)

    def test_level_reserve_blocks_arbitrage_but_not_peak_defense_in_ratchet_metered_hours(self):
        env = self.env(self.jan, reserve_level=0.5)
        self.set_soc(env, 0.4)
        mask = env.action_mask()
        self.assertFalse(mask[3] or mask[4])
        self.assertTrue(mask[5])
        other = self.env(self.mar, reserve_level=0.5)
        self.set_soc(other, 0.4)
        self.assertTrue(other.action_mask()[3:].all())

    def test_level_reserve_clamps_arbitrage_discharge_at_the_level(self):
        env = self.env(self.jan, reserve_level=0.5)
        self.set_soc(env, 0.6)
        _, _, _, info = env.step(4)
        self.assertAlmostEqual(info["soc"], 0.5)
        self.assertAlmostEqual(info["discharge_floor_soc"], 0.5)

    def test_rated_reserve_keeps_one_rated_hour_and_releases_it_at_peak_risk(self):
        env = self.env(self.jan, forecast=100.0, opening={month_index(datetime(2011, 12, 1)): 500.0},
                       reserve_rated=True)
        floor = env.reserved_soc_floor()
        self.assertAlmostEqual(floor, 0.1 + 1 / (np.sqrt(0.83) * 4))
        self.set_soc(env, 0.9)
        _, _, _, info = env.step(4)
        self.assertGreater(info["soc"], floor)
        self.set_soc(env, floor + 0.05)
        _, _, _, info = env.step(4)
        self.assertAlmostEqual(info["soc"], floor)
        self.set_soc(env, floor)
        self.assertFalse(env.action_mask()[3:].any())
        # 예측이 청구 기준 피크를 넘으면 예비를 푼다.
        risky = self.env(self.jan, forecast=600.0, opening={month_index(datetime(2011, 12, 1)): 500.0},
                         reserve_rated=True)
        self.set_soc(risky, floor)
        self.assertTrue(risky.action_mask()[3:].all())
        _, _, _, info = risky.step(4)
        self.assertLess(info["soc"], floor - 1e-6)

    def test_one_hour_battery_reserves_the_whole_usable_energy(self):
        env = self.env(self.jan, hours=1, reserve_rated=True)
        self.assertAlmostEqual(env.reserved_soc_floor(), 0.9)

    def test_reserve_rules_are_exclusive(self):
        with self.assertRaises(ValueError):
            self.env(self.jan, reserve_level=0.5, reserve_rated=True)

    def test_reserve_options_give_a_mask_after_the_last_hour(self):
        # 2012-12 본 실행에서 학습 마지막 시간 뒤 다음 마스크를 구하다 rows[i] 범위를 벗어났다 (스모크 2회는 연말에 닿지 않음).
        for options in (dict(reserve_level=0.5), dict(reserve_rated=True)):
            env = self.env(self.jan, **options)
            env.reset()
            _, _, done, _ = env.step(2)
            self.assertTrue(done)
            self.assertTrue(env.action_mask()[2])

    def test_blocked_hour_requests_nothing(self):
        env = self.env(self.jan)
        env.blocked = frozenset({self.jan})
        env.reset()
        _, _, _, info = env.step(4)
        self.assertEqual(info["discharge_kw"], 0.0)
        self.assertEqual(info["requested_kw"], 0.0)


class LookaheadTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        rng = np.random.default_rng(0)
        start = datetime(2012, 1, 1)
        rows = [(start + timedelta(hours=h), 100 + 30 * np.sin(h / 24 * 2 * np.pi) + rng.normal(0, 5))
                for h in range(24 * 60)]
        self.months = {}
        for date, load in rows:
            self.months.setdefault((date.year, date.month), []).append((date, float(load)))
        self.rows = rows

    def test_current_hour_weights_do_not_change_with_the_horizon(self):
        one = QuantileForecaster(self.months, self.cfg, horizon_hours=1)
        four = QuantileForecaster(self.months, self.cfg, horizon_hours=4)
        np.testing.assert_array_equal(one.w, four.w)
        self.assertEqual(len(four.future_weights), 3)
        self.assertEqual(one.predict(self.rows, 500), four.predict(self.rows, 500))

    def test_future_predictions_read_only_completed_hours(self):
        four = QuantileForecaster(self.months, self.cfg, horizon_hours=4)
        changed = list(self.rows)
        for k in range(500, 504):
            changed[k] = (changed[k][0], 10_000.0)
        for offset in range(4):
            self.assertEqual(four.predict(self.rows, 500, offset), four.predict(changed, 500, offset))

    def test_lookahead_adds_two_observations(self):
        cfg = dict(self.cfg, power_fraction=0.05, duration_hours=4)
        months = {k: v for k, v in self.months.items() if k == (2012, 1)}
        rows = months[(2012, 1)]
        env = AnnualESSEnv(months, cfg, 200, [x for _, x in rows], lookahead_forecasts=[[150.0] * 3] * len(rows))
        self.assertEqual(env.obs_dim, 52)
        self.assertEqual(env.reset().shape, (52,))
        self.assertEqual(AnnualESSEnv.obs_dim, 50)


class LPMPCTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        self.cfg.update(self_discharge_per_day=0, power_fraction=0.1, duration_hours=2)
        day = datetime(2012, 1, 31)            # 화요일, 겨울 최대부하 17~20시
        self.rows = [(day + timedelta(hours=h), 100.0) for h in range(24)]
        self.rows[18] = (self.rows[18][0], 180.0)
        self.forecasts = [x for _, x in self.rows]

    def env(self):
        horizons = [np.array(self.forecasts[i:], dtype=float) for i in range(24)]
        opening = {month_index(datetime(2011, 12, 1)): 120.0}
        return LPMPCAnnualESSEnv({1: self.rows}, self.cfg, 200, self.forecasts, horizons, opening)

    def test_lp_defends_the_forecast_peak_and_rl_chooses_among_five_actions(self):
        env = self.env()
        self.assertEqual(env.n_actions, 5)
        env.reset()
        records = []
        done = False
        while not done:
            mask = env.action_mask()
            self.assertEqual(mask.shape, (5,))
            self.assertTrue(mask.any())
            action = 2 if mask[2] else int(np.flatnonzero(mask)[0])
            _, _, done, info = env.step(action)
            records.append(info)
        peak_hour = records[18]
        self.assertEqual(peak_hour["lp_intervened"], 1)
        self.assertGreater(peak_hour["discharge_kw"], 0)
        self.assertLess(peak_hour["grid_kw"], 180.0)

    def test_full_battery_held_for_a_later_peak_is_not_released_by_self_discharge(self):
        # 9시(겨울 중간부하)에 가득 찬 배터리, 10·11시(최대부하)에 큰 피크 예상: LP는 가득 찬 채로 들고 가려 한다(e1 = 상한).
        # 자가방전 손실(시간당 약 0.0008%)이 허용 오차 0.001 kWh를 넘도록 용량을 400 kWh로 키운다 (공장 설비는 81 kWh 이상).
        cfg = dict(self.cfg, self_discharge_per_day=0.0002)
        rows = [(d, 1800.0 if d.hour in (10, 11) else 1000.0) for d, _ in self.rows]
        forecasts = [x for _, x in rows]
        horizons = [np.array(forecasts[i:], dtype=float) for i in range(24)]
        opening = {month_index(datetime(2011, 12, 1)): 1200.0}
        env = LPMPCAnnualESSEnv({1: rows}, cfg, 2000, forecasts, horizons, opening)
        env.reset()
        while env.i < 9:
            env.step(2)
        env.energy = env.e_max
        self.assertGreater(env._solve_mpc_plan()[1], env.e_max - 0.01)
        mask = env.action_mask()
        # 이전(팀원 원본): 모든 행동이 예비 부족 → 피크 상한만 보는 대체 규칙 → 차익 방전 3·4 허용
        self.assertTrue(mask[2])
        self.assertFalse(mask[3] or mask[4])

    def test_blocked_hour_overrides_the_lp_defense(self):
        env = self.env()
        env.blocked = frozenset({self.rows[18][0]})
        env.reset()
        done = False
        while not done:
            mask = env.action_mask()
            _, _, done, info = env.step(2 if mask[2] else int(np.flatnonzero(mask)[0]))
            if info["timestamp"] == self.rows[18][0].isoformat():
                self.assertEqual(info["discharge_kw"], 0.0)

    def test_horizon_forecasts_cover_the_rest_of_the_day(self):
        class Fixed:
            def predict(self, rows, i):
                return 1.0

            def _p(self, date):
                return 0.0
        horizons = build_horizon_forecasts(self.rows, Fixed(), self.rows, self.cfg)
        self.assertEqual([len(h) for h in horizons], [24 - h for h in range(24)])
        self.assertEqual(horizons[0][0], 1.0)


class LossTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        self.cfg.update(self_discharge_per_day=0, warmup_steps=1, batch_size=2, train_every=1,
                        power_fraction=0.05, duration_hours=4)
        start = datetime(2012, 1, 30)
        self.months = {1: [(start + timedelta(hours=h), 100.0 + 10 * (h % 24 > 9)) for h in range(48)]}

    def trained(self, loss):
        env = AnnualESSEnv(self.months, dict(self.cfg, loss=loss), 1000, [100.0] * 48)
        model, _ = train(env, dict(self.cfg, loss=loss), episodes=2, seed=0, carry_peaks=False)
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    def test_mse_changes_the_update_and_unknown_loss_fails(self):
        self.assertFalse(torch.equal(self.trained("huber"), self.trained("mse")))
        with self.assertRaises(ValueError):
            self.trained("l1")


if __name__ == "__main__":
    unittest.main()
