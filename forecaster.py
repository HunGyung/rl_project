"""이번 시간 사용량 예측기: 선형 분위수 회귀 (방식 B).

매시간 시작 시점에 t−1까지 완료된 구간만으로 이번 구간 사용량의 τ 분위수(기본 0.95)를 예측한다.
학습은 단계별 학습 연도로만 한다. 여러 시간을 예측할 때는 각 시간에 별도 회귀를 적합한다.

  예측(τ) = w0 + w1·L(t−1) + w2·p(t) + w3·(L(t−1) − p(t−1))
    L(t−1) : 직전 완료 구간 사용량
    p(t)   : Train 연도의 (하루 유형 × 시각) 평균 사용량. 하루 유형 = 평일 / 토요일 / 일요일·공휴일
    L(t−1) − p(t−1) : 오늘이 평소보다 얼마나 높은가
  계수는 핀볼 손실 Σ max(τ·u, (τ−1)·u), u = 실제 − 예측 을 최소화해 정한다 (선형계획, scipy HiGHS).
"""
from datetime import timedelta

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity


def day_type(date, cfg):
    """0 평일, 1 토요일, 2 일요일·공휴일 (config.json의 공휴일 목록)."""
    if date.weekday() == 6 or date.date().isoformat() in cfg["holidays"]:
        return 2
    return 1 if date.weekday() == 5 else 0


class QuantileForecaster:
    START = 168          # 학습 행렬은 첫 주 이후부터 만든다 (sandbox 실험과 같은 구간)

    def __init__(self, train_months, cfg, tau=0.95, horizon_hours=1):
        self.cfg, self.tau = cfg, float(tau)
        rows = [r for m in sorted(train_months) for r in train_months[m]]
        dates = [d for d, _ in rows]
        load = np.array([x for _, x in rows], dtype=float)
        dt = np.array([day_type(d, cfg) for d in dates])
        hr = np.array([d.hour for d in dates])
        self.profile = np.zeros((3, 24))
        for k in range(3):
            for h in range(24):
                sel = (dt == k) & (hr == h)
                self.profile[k, h] = load[sel].mean() if sel.any() else load[hr == h].mean()
        if not 1 <= horizon_hours <= len(load) - self.START:
            raise ValueError("Not enough training hours for the forecast horizon")
        weights, reports = [], []
        for offset in range(horizon_hours):
            origin = np.arange(self.START, len(load) - offset)
            target = origin + offset
            p = self.profile[dt[target], hr[target]]
            p1 = self.profile[dt[origin - 1], hr[origin - 1]]
            last = load[origin - 1]
            features = np.column_stack([np.ones(len(origin)), last, p, last - p1])
            w = self._fit(features, load[target])
            weights.append(w)
            reports.append(dict(weights=w.tolist(), train_coverage=float(np.mean(load[target] <= features @ w))))
        self.w = weights[0]
        self.future_weights = weights[1:]
        self.report = dict(tau=self.tau, **reports[0])
        if self.future_weights:
            self.report["future_hours"] = dict(enumerate(reports[1:], 1))

    def _fit(self, X, y):
        n, k = X.shape
        sc = X.std(0); sc[sc == 0] = 1.0
        A = hstack([csr_matrix(X / sc), identity(n), -identity(n)]).tocsr()
        c = np.concatenate([np.zeros(k), self.tau * np.ones(n), (1 - self.tau) * np.ones(n)])
        res = linprog(c, A_eq=A, b_eq=y, bounds=[(None, None)] * k + [(0, None)] * (2 * n), method="highs")
        if not res.success:
            raise RuntimeError(f"Quantile regression failed: {res.message}")
        return res.x[:k] / sc

    def _p(self, date):
        return self.profile[day_type(date, self.cfg), date.hour]

    def predict(self, rows, i, offset=0):
        """시각 i에서 i+offset 구간을 예측한다. 직전 완료 구간의 사용량만 읽는다."""
        date = rows[i][0]
        prev = date - timedelta(hours=1)
        p, p1 = self._p(date + timedelta(hours=offset)), self._p(prev)
        # 에피소드 첫 시간만 평균 패턴을 쓰고, 다음 월부터는 실제 직전 완료 구간을 쓴다.
        l1 = rows[i - 1][1] if i > 0 else p1
        weights = self.w if offset == 0 else self.future_weights[offset - 1]
        return float(max(0.0, weights @ np.array([1.0, l1, p, l1 - p1])))
