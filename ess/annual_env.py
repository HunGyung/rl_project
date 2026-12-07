"""연간 ESS 에피소드. 시간 시작에 결정하고, 월마다 래칫 기본요금을 정산한다.

후보 실험 옵션 (2026-12-03, 기본은 모두 꺼짐. 끄면 이전과 같은 계산):
  reserve_level=r       K1 (soc-reserve-50): 래칫 대상 달의 계량 시간에 SoC ≤ r이면 차익 방전(행동 3·4)을 막고,
                        r 위에서도 3·4는 r까지만 방전한다. 피크 방어(행동 5)는 SoC 하한까지 쓸 수 있다.
  reserve_rated=True    K2 (peak-lookahead-soc-reserve): 래칫 대상 달에 정격 출력 1시간 방전량을 예비로 남긴다.
                        계량 시간에 현재 예측이 청구 기준 피크를 넘으면 예비를 푼다.
  lookahead_forecasts   K3: 현재 포함 4시간 τ 예측 중 당월 계량 시간의 최대 초과량과 방전 부족량을 상태에 더한다 (50→52).
  blocked               진단 D5용: 이 시각들은 요청을 0으로 바꾼다 (하위 클래스의 강제 방전도 포함).

학습 옵션 (2026-12-04):
  restart_each_year=True  여러 해 학습 데이터(final 2012~2013)를 해마다 설치 첫해(year1)처럼 돌린다.
                        연말에 종료(done)와 잔량 정산을 하고, reset()은 다음 해를 초기 SoC와 원래 운영의 직전 해 피크로
                        다시 시작한다. 시작 이력은 develop과 같이 첫해 자료를 1년 앞으로 옮겨 쓴다. 한 해 데이터에서는 차이 없음.
"""
from collections import defaultdict
from itertools import accumulate
import math

import numpy as np

from .economics import degradation_krw_per_dc_kwh
from .battery import dispatch, energy_after_self_discharge
from .tariff_engine import RATCHET_MONTHS, month_index, price_parts, ratchet_history, tariff

PEAK_LOOKAHEAD_HOURS = 4


class AnnualESSEnv:
    obs_dim = 50
    n_actions = 6

    def __init__(self, months, cfg, train_max, forecasts, opening_history=None, ess_opening_history=None, *,
                 lookahead_forecasts=None, reserve_level=None, reserve_rated=False, restart_each_year=False):
        self.rows = tuple(row for month in sorted(months) for row in months[month])
        self.month_ends = tuple(accumulate(len(months[month]) for month in sorted(months)))
        if not self.rows or len(forecasts) != len(self.rows):
            raise ValueError("Each hour requires a load and a forecast")
        self.forecasts = np.asarray(forecasts, dtype=float)
        if not np.all(np.isfinite(self.forecasts)) or np.any(self.forecasts < 0):
            raise ValueError("Forecast values must be finite and nonnegative")
        self.cfg, self.scale = cfg, float(train_max)
        self.power = self.scale * cfg["power_fraction"]
        self.capacity = self.power * cfg["duration_hours"]
        self.eta = math.sqrt(cfg["round_trip_efficiency"])
        # 방전 DC kWh당 사이클 열화비. 설비의 명목 지속시간 단가와 config의 사이클 수명으로 정한다.
        self.degradation_per_dc_kwh = degradation_krw_per_dc_kwh(cfg["duration_hours"], cfg["cycle_life"])
        self.floor = self.scale * cfg["contract_multiplier"] * cfg["demand_floor_fraction"]
        self.price_scale = max(max(rates) for rates in cfg["rates"].values()) + cfg["surcharge_per_kwh"]
        self.tariffs = tuple(tariff(date, cfg) for date, _ in self.rows)
        if reserve_level is not None and reserve_rated:
            raise ValueError("Choose one reserve rule")
        if reserve_level is not None and not cfg["soc_min"] < reserve_level < cfg["soc_max"]:
            raise ValueError("reserve_level must lie between soc_min and soc_max")
        self.reserve_level, self.reserve_rated = reserve_level, bool(reserve_rated)
        # K2: 정격 출력으로 한 시간 방전할 배터리 에너지. 사용 가능 용량을 넘으면 그 용량까지만.
        self.reserve_kwh = min(self.power / self.eta, (cfg["soc_max"] - cfg["soc_min"]) * self.capacity)
        self.peak_forecasts = None
        if lookahead_forecasts is not None:
            self.peak_forecasts = self._metered_lookahead(lookahead_forecasts)
            self.obs_dim = type(self).obs_dim + 2
        self.blocked = frozenset()
        self.first_month = month_index(self.rows[0][0])
        self.restart_each_year, self._year_restart = bool(restart_each_year), False
        # 이력을 '직전 해'로 옮길 때 달력 월(래칫 대상 월)이 맞도록 12개월 단위로 민다.
        # 해마다 다시 시작하면 첫해의 직전 해만 필요하므로 1년만 민다 (develop과 같은 시작 이력).
        self.shift_months = 12 if self.restart_each_year else 12 * math.ceil(len(self.month_ends) / 12)
        self.set_opening(opening_history, ess_opening_history)

    def _metered_lookahead(self, future_forecasts):
        """[현재, +1, +2, +3시간] 예측에서 같은 달의 계량 시간만 남긴다 (그 밖은 0)."""
        future = np.asarray(future_forecasts, dtype=float)
        if (future.shape != (len(self.rows), PEAK_LOOKAHEAD_HOURS - 1)
                or not np.all(np.isfinite(future)) or np.any(future < 0)):
            raise ValueError("Lookahead needs three nonnegative, finite future predictions per hour")
        forecasts = np.column_stack((self.forecasts, future))
        measured = np.array([band > 0 for _, band, _ in self.tariffs], dtype=float)
        for start, end in zip((0, *self.month_ends), self.month_ends):
            for i in range(start, end):
                count = min(PEAK_LOOKAHEAD_HOURS, end - i)
                forecasts[i, :count] *= measured[i:i + count]
                forecasts[i, count:] = 0.0
        return forecasts

    def reserved_soc_floor(self):
        """설정 기록용: 예비량 규칙이 차익 방전에 거는 SoC 하한 (없으면 None)."""
        if self.reserve_level is not None:
            return self.reserve_level
        if self.reserve_rated:
            return self.cfg["soc_min"] + self.reserve_kwh / self.capacity
        return None

    def _ratchet_month(self):
        return self.rows[self.i][0].month in RATCHET_MONTHS

    def _peak_risk(self):
        """K2: 현재 시간 예측과 행동 전 청구 기준 피크로만 예비를 푼다."""
        return self.tariffs[self.i][1] > 0 and self.forecasts[self.i] > self.peak

    def _level_reserve_active(self):
        return self.reserve_level is not None and self._ratchet_month() and self.tariffs[self.i][1] > 0

    def _rated_reserve_kwh(self):
        if self.reserve_rated and self._ratchet_month() and not self._peak_risk():
            return self.reserve_kwh
        return 0.0

    def _window(self, history):
        return {m: p for m, p in (history or {}).items() if self.first_month - 11 <= m < self.first_month}

    def set_opening(self, base_history, ess_history=None):
        """첫 달 직전 11개월의 월 피크. 원래 운영과 ESS 운영의 이력을 따로 줄 수 있다 (생략하면 같은 값)."""
        self.base_opening = self._window(base_history)
        self.ess_opening = self._window(base_history if ess_history is None else ess_history)

    def as_previous_year(self, history):
        """이 데이터 구간의 월 피크를 구간 바로 앞의 '직전 해' 이력으로 옮긴다."""
        return {m - self.shift_months: p for m, p in history.items() if m >= self.first_month}

    def ess_peaks(self):
        """마지막 운전에서 ESS 운영이 남긴 월 피크 (이 데이터 구간의 달만)."""
        return {m: p for m, p in self.ess_history.items() if m >= self.first_month}

    def roll_over(self):
        """다음 운전이 이번 운전의 피크 기록을 직전 해 이력으로 이어받는다 (같은 데이터를 해마다 반복 운영)."""
        self.set_opening(self.as_previous_year(self.base_history), self.as_previous_year(self.ess_history))

    def reset(self):
        if self._year_restart:
            # 학습 데이터 안의 연말 뒤: 다음 해를 설치 첫해로 시작한다. ESS도 원래 운영의 직전 해 피크를 이어받고
            # (ESS가 지난해 만든 피크는 버림), SoC는 초기값. 기록(history)은 이어서 쌓아 행 번호와 맞춘다.
            self._year_restart = False
            self.energy = self.capacity * self.cfg["initial_soc"]
            self.ess_history = dict(self.base_history)
            self._start_month()
            return self.observation()
        self.i = 0
        self.energy = self.capacity * self.cfg["initial_soc"]
        self.base_history = dict(self.base_opening)
        self.ess_history = dict(self.ess_opening)
        self.history = []
        self._start_month()
        return self.observation()

    def _start_month(self):
        current = month_index(self.rows[self.i][0])
        self.base_carry = ratchet_history(self.base_history, current)
        self.ess_carry = ratchet_history(self.ess_history, current)
        self.base_peak = max(self.floor, *self.base_carry)
        self.peak = max(self.floor, *self.ess_carry)
        self.base_raw_peak = self.ess_raw_peak = 0.0
        self.month_start = self.i
        self.month_end = next(end for end in self.month_ends if end > self.i)

    def action_mask(self):
        """상한의 충전과 하한의 방전을 제외. 대기는 항상 유효하다."""
        mask = np.ones(self.n_actions, dtype=bool)
        soc = self.energy / self.capacity
        if soc >= self.cfg["soc_max"] - 1e-9:
            mask[:2] = False
        if soc <= self.cfg["soc_min"] + 1e-9:
            mask[3:] = False
        if self.i >= len(self.rows):
            return mask              # 연말 종료 뒤: 학습의 다음 마스크 기록용 (다음 시간이 없어 예비량 규칙은 보지 않는다)
        if soc > self.cfg["soc_min"] + 1e-9 and self._level_reserve_active() and soc <= self.reserve_level + 1e-9:
            mask[3:5] = False
        if self._rated_reserve_kwh() > 0:
            available = energy_after_self_discharge(self.energy, self.capacity, self.cfg)
            if available - self.cfg["soc_min"] * self.capacity <= self.reserve_kwh + 1e-9:
                mask[3:] = False
        return mask

    def observation(self):
        if self.i == len(self.rows):
            return np.zeros(self.obs_dim, dtype=np.float32)
        date = self.rows[self.i][0]
        price, band, season = self.tariffs[self.i]
        recent = [self.rows[self.i - k][1] / self.scale if self.i >= k else 0.0 for k in range(1, 5)]
        today = self.rows[max(0, self.i - date.hour):self.i]
        day_mean = sum(load for _, load in today) / (len(today) * self.scale) if today else 0.0
        hour_angle = 2 * math.pi * date.hour / 24
        month_angle = 2 * math.pi * (date.month - 1) / 12
        state = [math.sin(hour_angle), math.cos(hour_angle)]
        state += [float(date.weekday() == k) for k in range(7)]
        state += [float(season == k) for k in range(3)]
        # 이번 달 남은 시간 비율. 학습(1~2년)과 평가(1년)의 데이터 길이가 달라도 뜻이 같다.
        month_left = (self.month_end - self.i) / (self.month_end - self.month_start)
        state += [month_left, float(band > 0), *recent]
        state += [day_mean, self.peak / self.scale, self.energy / self.capacity, price / self.price_scale]
        state += [self.forecasts[self.i] / self.scale, self.ess_raw_peak / self.scale,
                  self.base_peak / self.scale, self.base_raw_peak / self.scale]
        state += [peak / self.scale for peak in (*self.ess_carry, *self.base_carry)]
        state += [math.sin(month_angle), math.cos(month_angle)]
        if self.peak_forecasts is not None:
            excess = np.maximum(0.0, self.peak_forecasts[self.i] - self.peak)
            available = max(0.0, self.energy - self.cfg["soc_min"] * self.capacity) * self.eta
            # 한 시간 간격이므로 초과 kW의 합이 필요한 방전량(kWh)이다.
            shortage = max(0.0, excess.sum() - available)
            state += [excess.max() / self.power, shortage / self.capacity]
        return np.asarray(state, dtype=np.float32)

    def _request(self, action, forecast, target):
        """행동 → 계통 기준 요청 kW (+충전, −방전). 하위 클래스가 바꿀 수 있다."""
        requests = (self.power, self.power / 2, 0, -self.power / 2, -self.power,
                    -min(self.power, max(0, forecast - target)))
        return requests[action]

    def _discharge_floor(self, action):
        """예비량 규칙이 이번 방전에 거는 저장 에너지 하한 (kWh). 없으면 None."""
        if self._level_reserve_active() and action in (3, 4):
            return self.reserve_level * self.capacity
        reserve = self._rated_reserve_kwh()
        if reserve > 0:
            return self.cfg["soc_min"] * self.capacity + reserve
        return None

    def _extra_info(self):
        return {}

    def step(self, action, *, peak_target_kw=None):
        if self.i >= len(self.rows):
            raise RuntimeError("Episode ended; call reset")
        if action not in range(self.n_actions):
            raise ValueError("Action must be in 0..5")
        date = self.rows[self.i][0]
        cfg = self.cfg
        price, band, _ = self.tariffs[self.i]
        forecast = self.forecasts[self.i]
        target = self.peak if peak_target_kw is None else peak_target_kw
        request = self._request(action, forecast, target)
        if self.blocked and date in self.blocked:
            request = 0.0
        floor = self._discharge_floor(action)
        extra = self._extra_info()
        if self.reserve_level is not None or self.reserve_rated:
            extra["discharge_floor_soc"] = None if floor is None else floor / self.capacity
        # 실측 부하는 행동 요청을 결정한 다음 물리 한도와 요금에만 사용한다.
        load = self.rows[self.i][1]
        before = self.energy / self.capacity
        charge, discharge, self.energy = dispatch(request, load, self.energy, self.power, self.capacity, self.eta, cfg,
                                                  discharge_floor=floor)
        grid = load + charge - discharge
        base_previous, previous = self.base_peak, self.peak
        if band > 0:
            self.base_raw_peak = max(self.base_raw_peak, load)
            self.ess_raw_peak = max(self.ess_raw_peak, grid)
            self.base_peak = max(self.base_peak, load)
            self.peak = max(self.peak, grid)

        # 첫 시간에는 이월/하한 기본요금을, 이후에는 요금 적용 피크 증가분을 반영한다.
        first_hour = self.i == self.month_start
        rate = cfg["demand_rate"]
        base_demand = rate * (self.base_peak - (0 if first_hour else base_previous))
        demand = rate * (self.peak - (0 if first_hour else previous))
        degradation = self.degradation_per_dc_kwh * discharge / self.eta   # 계통 방전(AC) ÷ 효율 = 배터리 DC
        clipped = abs(request - (charge - discharge))   # 진단용. 보상에는 실제 실행 결과만 반영한다
        self.i += 1
        done = self.i == len(self.rows)
        if not done and self.restart_each_year and self.rows[self.i][0].year != date.year:
            done = self._year_restart = True
        settlement = 0.0
        if done:
            missing = max(0, cfg["initial_soc"] * self.capacity - self.energy)
            settlement = missing / self.eta * sum(price_parts(date, cfg, 0))
        reward = price * (load - grid) + base_demand - demand - degradation - settlement
        info = dict(timestamp=date.isoformat(), month=date.month, action=int(action), forecast_kw=forecast,
                    peak_defense_target_kw=target if action == 5 else None,
                    load_kw=load, grid_kw=grid, requested_kw=request, charge_kw=charge, discharge_kw=discharge,
                    soc_before=before, soc=self.energy / self.capacity, measured=int(band > 0), price=price,
                    base_month_peak_kw=self.base_raw_peak, month_peak_kw=self.ess_raw_peak,
                    base_billing_peak_kw=self.base_peak, billing_peak_kw=self.peak,
                    base_energy_won=price * load, energy_won=price * grid, base_demand_won=base_demand,
                    demand_won=demand, degradation_won=degradation, settlement_won=settlement,
                    clipped_kw=clipped, reward_won=reward, **extra)
        self.history.append(info)
        if done or month_index(self.rows[self.i][0]) != month_index(date):
            self.ess_history[month_index(date)] = self.ess_raw_peak
            self.base_history[month_index(date)] = self.base_raw_peak
            if not done:
                self._start_month()
        return self.observation(), reward / cfg["reward_scale"], done, info

    def monthly_summaries(self):
        monthly = defaultdict(list)
        for row in self.history:
            monthly[row["month"]].append(row)
        return [dict(month=month, base_month_peak_kw=rows[-1]["base_month_peak_kw"],
                     month_peak_kw=rows[-1]["month_peak_kw"],
                     base_billing_peak_kw=rows[-1]["base_billing_peak_kw"],
                     billing_peak_kw=rows[-1]["billing_peak_kw"], **self._summary(rows))
                for month, rows in monthly.items()]

    def summary(self, start=0):
        return self._summary(self.history[start:])

    @staticmethod
    def _summary(rows):
        totals = {key: sum(row[key] for row in rows) for key in (
            "base_energy_won", "energy_won", "base_demand_won", "demand_won", "degradation_won",
            "settlement_won", "reward_won", "charge_kw", "discharge_kw")}
        base_bill = totals["base_energy_won"] + totals["base_demand_won"]
        bill = totals["energy_won"] + totals["demand_won"]
        saving = base_bill - bill
        return dict(base_bill_won=base_bill, bill_won=bill, bill_saving_won=saving,
                    energy_saving_won=totals["base_energy_won"] - totals["energy_won"],
                    demand_saving_won=totals["base_demand_won"] - totals["demand_won"],
                    degradation_won=totals["degradation_won"], settlement_won=totals["settlement_won"],
                    reward_sum_won=totals["reward_won"],
                    net_saving_won=saving - totals["degradation_won"] - totals["settlement_won"],
                    charge_kwh=totals["charge_kw"], discharge_kwh=totals["discharge_kw"],
                    clipped_steps=sum(row["clipped_kw"] > 1e-8 for row in rows), final_soc=rows[-1]["soc"])
