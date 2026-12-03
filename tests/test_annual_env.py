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
