import json
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ess.annual_env import AnnualESSEnv
from ess.dqn import train
from ess.forecaster import QuantileForecaster
from run import forecasts_for_year
from ess.tariff_engine import month_index, ratchet_history


class AnnualRatchetTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
        self.cfg["self_discharge_per_day"] = 0
        self.jan = datetime(2012, 1, 31, 22)  # 계량 대상 평일 겨울 최대부하
        self.feb = datetime(2012, 2, 1, 10)
        self.months = {1: [(self.jan, 100)], 2: [(self.feb, 50)]}

    def env(self, opening=None):
        return AnnualESSEnv(self.months, self.cfg, train_max=120, forecasts=[100, 50], opening_history=opening)

    def test_energy_and_independent_ratchet_peaks_carry_to_next_month(self):
        env = self.env()
        state = env.reset()
        self.assertEqual(state.shape, (env.obs_dim,))
        _, _, done, january = env.step(4)
        self.assertFalse(done)
        self.assertAlmostEqual(env.energy / env.capacity, january["soc"])
        self.assertAlmostEqual(january["settlement_won"], 0.0)
        _, _, done, february = env.step(2)
        self.assertTrue(done)
        self.assertEqual(february["month_peak_kw"], 50)
        self.assertEqual(february["base_billing_peak_kw"], 100)
        self.assertAlmostEqual(february["billing_peak_kw"], january["grid_kw"])
        self.assertAlmostEqual(february["demand_won"], january["grid_kw"] * 8320)
        self.assertGreater(february["settlement_won"], 0)
        summary = env.summary()
        self.assertAlmostEqual(summary["reward_sum_won"], summary["net_saving_won"])  # 벌점 없이 실제 비용만 보상
        # 열화비는 배터리에서 나간 DC 방전량 기준이다.
        self.assertAlmostEqual(january["degradation_won"],
                               env.degradation_per_dc_kwh * january["discharge_kw"] / env.eta)

    def test_rolling_window_expiry_and_seasonal_filter(self):
        history = {month_index(datetime(2012, m, 1)): p for m, p in ((7, 150), (8, 120), (10, 900))}
        self.assertEqual(max(ratchet_history(history, month_index(datetime(2013, 6, 1)))), 150)
        self.assertEqual(max(ratchet_history(history, month_index(datetime(2013, 7, 1)))), 120)
        self.assertEqual(max(ratchet_history(history, month_index(datetime(2013, 8, 1)))), 0)

    def test_shared_opening_history_and_soc_masks(self):
        env = self.env({month_index(datetime(2011, 12, 1)): 150})
        env.reset()
        self.assertEqual(env.peak, env.base_peak)
        self.assertEqual(env.peak, 150)
        np.testing.assert_array_equal(env.action_mask(), np.ones(6, dtype=bool))
        env.energy = env.capacity * self.cfg["soc_max"]
        np.testing.assert_array_equal(env.action_mask(), [False, False, True, True, True, True])
        env.energy = env.capacity * self.cfg["soc_min"]
        np.testing.assert_array_equal(env.action_mask(), [True, True, True, False, False, False])

    def test_current_hour_load_is_excluded_from_forecast_and_observation(self):
        forecaster = QuantileForecaster.__new__(QuantileForecaster)
        forecaster.cfg = self.cfg
        forecaster.profile = np.full((3, 24), 80.0)
        forecaster.w = np.array([0.0, 1.0, 0.0, 0.0])
        changed = {1: self.months[1], 2: [(self.feb, 500)]}
        envs = [AnnualESSEnv(months, self.cfg, 120, forecasts_for_year(months, forecaster))
                for months in (self.months, changed)]
        states = []
        for env in envs:
            env.reset()
            states.append(env.step(2)[0])
        np.testing.assert_array_equal(states[0], states[1])
        self.assertAlmostEqual(envs[0].forecasts[1], 100.0)

    def test_optional_defense_target_changes_only_requested_power(self):
        env = self.env()
        env.reset()
        _, _, _, info = env.step(5, peak_target_kw=98)
        self.assertEqual(info["requested_kw"], -2)
        self.assertEqual(info["discharge_kw"], 2)
        self.assertEqual(info["peak_defense_target_kw"], 98)
        env.reset()
        _, _, _, default = env.step(5)
        self.assertEqual(default["requested_kw"], -env.power)

    def test_training_counts_months_but_only_terminates_at_end_of_data(self):
        env = self.env()
        with patch("ess.dqn.PrioritizedReplay") as replay_factory:
            _, logs = train(env, self.cfg, episodes=3, seed=0)
        stored = [call.args[0] for call in replay_factory.return_value.append.call_args_list]
        self.assertEqual([(r["training_pass"], r["month"], r["steps"], r["year_terminal"]) for r in logs],
                         [(1, 1, 1, 0), (1, 2, 2, 1), (2, 1, 3, 0)])
        self.assertEqual([r[4] for r in stored], [False, True, False])
        np.testing.assert_array_equal(stored[0][3], stored[1][0])
        # 2회차는 1회차의 피크 기록을 직전 해 이력으로 이어받아 시작한다 (2월은 래칫 대상 월).
        self.assertEqual(set(env.ess_opening), {month_index(datetime(2011, 2, 1))})
        self.assertFalse(np.array_equal(stored[0][0], stored[2][0]))

    def test_year1_training_restarts_every_pass_from_the_opening_history(self):
        env = self.env()
        opening = (dict(env.base_opening), dict(env.ess_opening))
        with patch("ess.dqn.PrioritizedReplay") as replay_factory:
            train(env, self.cfg, episodes=3, seed=0, carry_peaks=False)
        stored = [call.args[0] for call in replay_factory.return_value.append.call_args_list]
        # 2회차도 1회차와 같은 시작 이력이므로 첫 상태가 같다.
        self.assertEqual((env.base_opening, env.ess_opening), opening)
        np.testing.assert_array_equal(stored[0][0], stored[2][0])

    def test_separate_ess_opening_history(self):
        december = month_index(datetime(2011, 12, 1))
        env = AnnualESSEnv(self.months, self.cfg, 120, [100, 50], {december: 150}, {december: 120})
        env.reset()
        self.assertEqual((env.base_peak, env.peak), (150, 120))

    def test_remaining_time_means_the_same_for_one_and_two_year_data(self):
        def hours(year, month, count):
            return [(datetime(year, month, 1, hour), 100.0) for hour in range(count)]

        def remaining(months, skip=0):
            rows = sum(len(value) for value in months.values())
            env = AnnualESSEnv(months, self.cfg, 120, [100.0] * rows)
            state = env.reset()
            for _ in range(skip):
                state = env.step(2)[0]
            values = [float(state[12])]
            while env.i < rows - 1:
                values.append(float(env.step(2)[0][12]))
            return values

        evaluation = {(2014, 7): hours(2014, 7, 4), (2014, 8): hours(2014, 8, 2)}
        training = {(2012, 1): hours(2012, 1, 6), (2013, 7): hours(2013, 7, 4), (2013, 8): hours(2013, 8, 2)}
        expected = [1.0, 0.75, 0.5, 0.25, 1.0, 0.5]
        self.assertEqual(remaining(evaluation), expected)
        self.assertEqual(remaining(training, skip=6), expected)

    def test_roll_over_uses_own_peaks_as_previous_year(self):
        env = self.env()
        env.reset()
        _, _, _, january = env.step(4)
        _, _, done, february = env.step(2)
        self.assertTrue(done)
        env.roll_over()
        previous_february = month_index(datetime(2011, 2, 1))
        self.assertEqual(env.ess_opening, {previous_february: february["grid_kw"]})
        self.assertEqual(env.base_opening, {previous_february: 50})
        env.reset()
        self.assertEqual(env.peak, max(env.floor, february["grid_kw"]))


class YearRestartTests(unittest.TestCase):
    """final 학습(2012~2013)도 연도마다 설치 첫해(year1)처럼 다시 시작한다 (2026-12-04, 결정 5를 final에 맞춤)."""

    def setUp(self):
        self.cfg = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
        self.cfg["self_discharge_per_day"] = 0
        self.dec = datetime(2012, 12, 31, 22)   # 월요일, 래칫 대상 달의 계량 시간
        self.jan = datetime(2013, 1, 2, 22)     # 수요일 (1/1 공휴일 다음 날)
        self.months = {(2012, 12): [(self.dec, 100.0)], (2013, 1): [(self.jan, 100.0)]}
        from ess.tariff_engine import tariff
        self.assertGreater(tariff(self.dec, self.cfg)[1], 0)
        self.assertGreater(tariff(self.jan, self.cfg)[1], 0)

    def env(self, **options):
        return AnnualESSEnv(self.months, self.cfg, 120, [100.0, 100.0], **options)

    def test_default_two_year_episode_carries_the_ess_peak_into_the_next_year(self):
        env = self.env()
        env.reset()
        _, _, done, december = env.step(0)          # 충전 → ESS의 12월 피크가 원래 운영보다 높다
        self.assertFalse(done)
        self.assertGreater(december["grid_kw"], 100.0)
        self.assertGreater(env.peak, env.base_peak)

    def test_restart_ends_the_year_and_reopens_like_an_installation_year(self):
        env = self.env(restart_each_year=True)
        env.reset()
        _, _, done, december = env.step(0)
        self.assertTrue(done)
        self.assertGreater(december["grid_kw"], 100.0)
        env.reset()
        self.assertEqual(env.i, 1)
        self.assertAlmostEqual(env.energy, self.cfg["initial_soc"] * env.capacity)
        # 1월은 ESS와 원래 운영 모두 원래 운영의 12월 피크(100 kW)로 시작한다.
        self.assertEqual((env.base_peak, env.peak), (100.0, 100.0))
        _, _, done, january = env.step(2)
        self.assertTrue(done)
        self.assertEqual(january["billing_peak_kw"], 100.0)
        env.reset()
        self.assertEqual(env.i, 0)

    def test_restart_settles_the_missing_charge_at_each_year_end(self):
        env = self.env(restart_each_year=True)
        env.reset()
        _, _, done, december = env.step(4)
        self.assertTrue(done)
        self.assertGreater(december["settlement_won"], 0.0)

    def test_restart_shifts_the_opening_by_one_year(self):
        months = {(y, m): [(datetime(y, m, 1, 22), 100.0)] for y in (2012, 2013) for m in range(1, 13)}
        peaks = {month_index(datetime(y, m, 1)): 100.0 + m for (y, m) in months}
        default = AnnualESSEnv(months, self.cfg, 120, [100.0] * 24)
        yearly = AnnualESSEnv(months, self.cfg, 120, [100.0] * 24, restart_each_year=True)
        self.assertEqual(min(default.as_previous_year(peaks)), month_index(datetime(2010, 1, 1)))
        # 2012년은 develop과 같이 2012 원래 피크를 직전 해 대신으로 쓴다.
        self.assertEqual(min(yearly.as_previous_year(peaks)), month_index(datetime(2011, 1, 1)))

    def test_training_cuts_the_bootstrap_at_every_year_end(self):
        env = self.env(restart_each_year=True)
        with patch("ess.dqn.PrioritizedReplay") as replay_factory:
            _, logs = train(env, self.cfg, episodes=4, seed=0, carry_peaks=False)
        stored = [call.args[0] for call in replay_factory.return_value.append.call_args_list]
        self.assertEqual([r[4] for r in stored], [True, True, True, True])
        self.assertEqual([(r["training_pass"], r["year"], r["year_terminal"]) for r in logs],
                         [(1, 2012, 1), (1, 2013, 1), (2, 2012, 1), (2, 2013, 1)])
        with self.assertRaises(ValueError):
            train(self.env(restart_each_year=True), self.cfg, episodes=2, seed=0, carry_peaks=True)
