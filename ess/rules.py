"""학습 없는 규칙 정책의 판단 기준.

percentile_thresholds : 완료된 일별 부하 이력으로 이동 분위수 방전 기준을 계산한다.
margin_flags          : 요금표와 열화비만으로 충·방전할 가치가 있는지 판단한다 (마진 규칙).
"""
from datetime import timedelta

import numpy as np

from .tariff_engine import price_parts


def percentile_thresholds(rows, prior_rows=(), *, lookback_days=7, quantile=0.95, min_days=3):
    """각 시간대의 기준값은 그날 자정 전에 끝난 동일 시간대 구간만 사용한다."""
    history = dict(prior_rows)
    thresholds = []
    for date, load in rows:
        previous_dates = (date - timedelta(days=days) for days in range(1, lookback_days + 1))
        samples = [history[previous] for previous in previous_dates if previous in history]
        thresholds.append(float(np.quantile(samples, quantile)) if len(samples) >= min_days else None)
        history[date] = load
    return thresholds


def margin_flags(env):
    """마진 규칙: 부하 예측 없이 요금표와 열화비만으로 시간마다 (충전할 가치, 방전할 가치)를 정한다.

    계통으로 1 kWh를 방전하는 비용 = 그날 경부하 단가 ÷ 왕복효율 + 열화비(DC kWh당) ÷ √왕복효율.
      go   : 그날 계절의 최대부하 단가가 이 비용보다 비싸면 경부하에 충전할 가치가 있다.
      sell : 이 시간 단가가 이 비용보다 비싸면 이 시간에 방전할 가치가 있다.
    """
    cfg = env.cfg
    wear_per_ac_kwh = env.degradation_per_dc_kwh / env.eta
    flags = []
    for (date, _), (price, _, _) in zip(env.rows, env.tariffs):
        cost = sum(price_parts(date, cfg, 0)) / cfg["round_trip_efficiency"] + wear_per_ac_kwh
        flags.append((sum(price_parts(date, cfg, 2)) > cost, price > cost))
    return flags
