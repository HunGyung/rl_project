"""K4 LP-MPC 분리형 (lp-mpc-hybrid 브랜치 compare_abc_all_grid_s012.py에서 이식, 2026-12-03).

피크 방어 · 피크 상한 보호 · 잔량 예약은 그날 남은 시간에 대한 LP-MPC가 맡고,
RL은 차익 행동 5개(0:+P, 1:+P/2, 2:0, 3:−P/2, 4:−P)만 고른다.

방식 B: LP와 마스크는 예측 부하만 쓴다. 시평 예측은
  0시간 뒤 = 기존 τ 예측기, 1시간 뒤부터 = 학습 연도의 (하루 유형 × 시각) τ 분위 프로파일 + 직전 완료 구간 잔차 × 0.85^h.
조정값(래칫 대상 달 피크 가중치 6배, 잔차 감쇠 0.85)은 팀원 값 그대로이며 2013 결과를 보고 바꾸지 않는다.
이식하면서 바꾼 것: 환경의 공통 step을 그대로 쓰도록 요청 계산만 덮어쓴다(보상 · 정산 · 기록은 기본 환경과 같다).
이식하면서 고친 것 (2026-12-03, 본 실행 전 점검): 배터리가 가득 찬 상태에서 LP가 가득 찬 채로 들고 있기(e1 = 상한)를
계획하면, 충전은 SoC 상한 마스크로 막혀 있고 대기도 자가방전(시간당 약 0.0008%)만큼 e1보다 낮아져 모든 행동이 예비 부족으로
판정됐다. 그러면 마지막 대체 규칙(피크 상한만 확인)으로 넘어가 차익 방전까지 허용돼 LP가 지키려던 예비가 무력화됐다.
충전할 수 없을 때는 대기 후 에너지를 예비 기준으로 쓴다.
"""
import numpy as np
from scipy.optimize import linprog

from .annual_env import AnnualESSEnv
from .battery import dispatch, energy_after_self_discharge
from .forecaster import day_type
from .tariff_engine import RATCHET_MONTHS

RATCHET_PEAK_WEIGHT = 6.0
RESIDUAL_DECAY = 0.85


def build_horizon_forecasts(rows, forecaster, train_rows, cfg, tau=0.95):
    """각 시각에서 그날 끝(23시)까지의 예측 배열. rows는 이어진 시간축, train_rows는 학습 연도만."""
    by_type_hour = {}
    for date, load in train_rows:
        by_type_hour.setdefault((day_type(date, cfg), date.hour), []).append(load)
    by_hour = {}
    for date, load in train_rows:
        by_hour.setdefault(date.hour, []).append(load)
    profile = np.zeros((3, 24))
    for k in range(3):
        for h in range(24):
            values = by_type_hour.get((k, h)) or by_hour[h]
            profile[k, h] = np.quantile(values, tau)
    horizons = []
    for i, (date, _) in enumerate(rows):
        length = 24 - date.hour
        residual = rows[i - 1][1] - forecaster._p(rows[i - 1][0]) if i > 0 else 0.0
        values = np.empty(length, dtype=float)
        values[0] = forecaster.predict(rows, i)
        for h in range(1, length):
            future = rows[i + h][0]
            values[h] = max(0.0, profile[day_type(future, cfg), future.hour] + RESIDUAL_DECAY ** h * residual)
        horizons.append(values)
    return horizons


class LPMPCAnnualESSEnv(AnnualESSEnv):
    n_actions = 5

    def __init__(self, months, cfg, train_max, forecasts, horizon_forecasts, opening_history=None,
                 ess_opening_history=None, **options):
        super().__init__(months, cfg, train_max, forecasts, opening_history, ess_opening_history, **options)
        if len(horizon_forecasts) != len(self.rows):
            raise ValueError("Each hour requires a horizon forecast")
        self.horizon_forecasts = horizon_forecasts
        self.hourly_decay = (1.0 - cfg["self_discharge_per_day"]) ** (1.0 / 24.0)
        self.e_min = cfg["soc_min"] * self.capacity
        self.e_max = cfg["soc_max"] * self.capacity
        self._cached_i, self._cached_plan = -1, None
        self._lp_intervened = 0

    def reset(self):
        self._cached_i, self._cached_plan = -1, None
        return super().reset()

    def _solve_mpc_plan(self):
        """(이번 시간 방어 방전 kW, 다음 시간 남겨야 할 에너지 kWh, 허용 피크 kW)."""
        if self._cached_i == self.i:
            return self._cached_plan
        forecast = self.horizon_forecasts[self.i]
        horizon = len(forecast)
        need_defense = any(self.tariffs[self.i + k][1] > 0 and forecast[k] > self.peak + 1e-6 for k in range(horizon))
        if not need_defense:
            plan = (0.0, self.e_min, self.peak)
        else:
            n = 3 * horizon + 1          # 충전 c_k, 방전 d_k, 에너지 e_k, 피크 초과 z
            cost = np.zeros(n)
            month = self.rows[self.i][0].month
            cost[3 * horizon] = self.cfg["demand_rate"] * (RATCHET_PEAK_WEIGHT if month in RATCHET_MONTHS else 1.0)
            bounds = []
            for k in range(horizon):
                price = self.tariffs[self.i + k][0]
                cost[k] = price
                cost[horizon + k] = -price + self.degradation_per_dc_kwh / self.eta
                bounds.append((0.0, self.power))
            bounds += [(0.0, min(self.power, float(forecast[k]))) for k in range(horizon)]
            bounds += [(self.e_min, self.e_max)] * horizon
            bounds.append((0.0, None))
            a_eq, b_eq = np.zeros((horizon, n)), np.zeros(horizon)
            start = max(self.e_min, self.energy * self.hourly_decay)
            for k in range(horizon):
                a_eq[k, k], a_eq[k, horizon + k], a_eq[k, 2 * horizon + k] = -self.eta, 1.0 / self.eta, 1.0
                if k == 0:
                    b_eq[k] = start
                else:
                    a_eq[k, 2 * horizon + k - 1] = -self.hourly_decay
            rows, rhs = [], []
            for k in range(horizon):
                if self.tariffs[self.i + k][1] > 0:
                    row = np.zeros(n)
                    row[k], row[horizon + k], row[3 * horizon] = 1.0, -1.0, -1.0
                    rows.append(row)
                    rhs.append(self.peak - float(forecast[k]))
            result = linprog(cost, A_ub=np.asarray(rows) if rows else None, b_ub=np.asarray(rhs) if rhs else None,
                             A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
            measured_now = self.tariffs[self.i][1] > 0
            if result.success:
                d0 = float(result.x[horizon])
                defense = d0 if (measured_now and d0 > 1e-3) else 0.0
                plan = (defense, max(self.e_min, float(result.x[2 * horizon]) - 1e-3),
                        self.peak + float(result.x[3 * horizon]))
            else:
                defense = min(self.power, max(0.0, float(forecast[0]) - self.peak)) if measured_now else 0.0
                plan = (defense, self.e_min, max(self.peak, float(forecast[0]) - defense))
        self._cached_i, self._cached_plan = self.i, plan
        return plan

    def _arbitrage_requests(self):
        return (self.power, self.power / 2.0, 0.0, -self.power / 2.0, -self.power)

    def action_mask(self):
        mask = np.ones(self.n_actions, dtype=bool)
        if self.i >= len(self.rows):
            return mask
        soc = self.energy / self.capacity
        if soc >= self.cfg["soc_max"] - 1e-9:
            mask[:2] = False
        if soc <= self.cfg["soc_min"] + 1e-9:
            mask[3:] = False
        defense, reserve, target_peak = self._solve_mpc_plan()
        if defense > 0.0:
            return mask              # 이번 시간은 LP가 방전을 정한다 (RL 행동은 쓰이지 않음)
        predicted = float(self.forecasts[self.i])
        measured_now = self.tariffs[self.i][1] > 0
        requests = self._arbitrage_requests()
        if not mask[0]:
            # 가득 차 충전할 수 없으면 자가방전으로 줄어드는 만큼은 예비 부족으로 보지 않는다.
            reserve = min(reserve, energy_after_self_discharge(self.energy, self.capacity, self.cfg) - 1e-9)
        safe, next_energy = mask.copy(), []
        for a, request in enumerate(requests):
            if not mask[a]:
                next_energy.append(-1.0)
                continue
            charge, discharge, energy = dispatch(request, predicted, self.energy, self.power, self.capacity,
                                                 self.eta, self.cfg)
            next_energy.append(energy)
            if reserve > self.e_min + 1e-6 and energy < reserve:
                safe[a] = False
            if measured_now and predicted + charge - discharge > target_peak + 1e-3:
                safe[a] = False
        if safe.any():
            return safe
        if measured_now:
            peak_safe = np.zeros(self.n_actions, dtype=bool)
            for a, request in enumerate(requests):
                if mask[a]:
                    charge, discharge, _ = dispatch(request, predicted, self.energy, self.power, self.capacity,
                                                    self.eta, self.cfg)
                    peak_safe[a] = predicted + charge - discharge <= target_peak + 1e-3
            if peak_safe.any():
                return peak_safe
        fallback = np.zeros(self.n_actions, dtype=bool)
        fallback[int(np.argmax(next_energy))] = True
        return fallback

    def _request(self, action, forecast, target):
        defense, _, _ = self._solve_mpc_plan()
        self._lp_intervened = int(defense > 0.0)
        return -defense if defense > 0.0 else self._arbitrage_requests()[action]

    def _extra_info(self):
        return dict(lp_intervened=self._lp_intervened)
