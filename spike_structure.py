"""래칫 스파이크 구조와 피크 시간 예측 (2026-12-04, 2014 실행 전 정의 고정). 원래 운영(ESS 없음)의 year1 청구만 본다.

  python spike_structure.py --stage develop --output outputs\\1204_rehearsal\\spike_develop.csv
  python spike_structure.py --stage final --output outputs\\final\\spike_final.csv     (2014 평가를 마친 뒤)

공장마다 한 줄 (금액이 아니라 부하 · 시간 구조):
  billing_peak_ts, billing_peak_kw, billing_months
                                        청구 기준 피크: 달마다 청구 피크를 만든 계량 시간(그달 자기 피크 또는 래칫 이월 시간)을
                                        찾고, 가장 많은 달의 청구를 정한 시간과 그 달 수 (같으면 큰 kW)
  billing_peak_from_prior_year          그 시간이 직전 해(래칫 이월)인지
  billing_sources                       달별 청구 피크 출처 시간 수 (서로 다른 시간 몇 개가 12달 청구를 정했나)
  carry_locked_months                   래칫 이월값(직전 11개월의 래칫 달 피크, 직전 해 포함)이 그달 자기 피크보다 커서
                                        청구를 정한 달 수. 이런 달은 그달 피크를 줄여도 기본요금이 줄지 않는다
  top_ts, top_kw                        평가 연도 래칫 달(12 · 1 · 2 · 7 · 8 · 9월) 계량 시간 최대 부하
  hours_within_1/3/5pct, days_within_5pct  top_kw의 1 · 3 · 5% 안에 드는 래칫 달 계량 시간 수와 날 수 (스파이크의 폭)
  second_day_gap_pct                    top이 난 날을 뺀 래칫 달 계량 시간 최대와의 차이 (%)
  monthly_peak_hits                     달마다 계량 시간 최대 부하 시각에서 τ 예측 ≥ 실제인 달 수 (/12)
  monthly_peak_forecast_error_median_pct  그 시각들의 (예측 ÷ 실제 − 1) 중앙값 (%)
  defense_trigger_hours                 계량 시간 중 τ 예측 > 그 시간 직전 청구 기준 피크인 시간 수 (방어가 필요하다고 알 수 있는 시간)
  top_hour_triggered                    top 시간에 그 조건을 만족했는지
예측은 run.py와 같은 τ 예측기(학습 연도로만 적합)다. 판정에는 쓰지 않는 진단 표다.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import median

from ess.tariff_engine import RATCHET_MONTHS
from judge_candidates import data_file
from run import ROOT, STAGES, StageInputs, write_csv

PCTS = (1, 3, 5)


def standby_trace(inputs, cfg):
    """원래 운영과 같은 계통 부하(대기만)로 year1을 돌리며, 결정 시점의 청구 기준 피크와 예측을 기록한다."""
    seen = []

    def standby(env):
        _, band, _ = env.tariffs[env.i]
        seen.append(dict(ts=env.rows[env.i][0], load=env.rows[env.i][1], forecast=float(env.forecasts[env.i]),
                         billing_before=env.peak, measured=band > 0))
        return 2, None

    ev = inputs.evaluator(cfg)
    env = ev.run("year1", standby)
    return seen, env


def _months_between(earlier, month_start):
    return (month_start.year - earlier.year) * 12 + month_start.month - earlier.month


def _metered(date, cfg):
    from ess.tariff_engine import tariff
    return tariff(date, cfg)[1] > 0


def spike_row(stage, factory, cfg):
    inputs = StageInputs(stage, cfg, data_file(factory))
    case = dict(cfg, power_fraction=0.05, duration_hours=1)   # 대기만 하므로 설비 크기는 결과에 영향이 없다
    seen, env = standby_trace(inputs, case)
    months = env.monthly_summaries()
    metered = [s for s in seen if s["measured"]]
    year = STAGES[stage]["evaluate_year"]
    # 달마다 청구 피크를 만든 계량 시간: 그달 계량 시간 ∪ 직전 11개월 래칫 달의 계량 시간(직전 해 포함) 중 같은 부하
    hours = [(s["ts"], s["load"]) for s in metered]
    hours += [(d, x) for v in inputs.prior_months.values() for d, x in v if _metered(d, cfg)]
    sources = []
    for m in months:
        month = datetime(year, m["month"], 1)
        window = [(d, x) for d, x in hours
                  if (d.year, d.month) == (year, m["month"])
                  or (d.month in RATCHET_MONTHS and 0 < _months_between(d, month) <= 11)]
        gap, ts = min((abs(x - m["billing_peak_kw"]), d) for d, x in window)
        sources.append(ts if gap < 1e-6 else None)       # None = 30% 하한이 청구를 정함
    counted = {}
    for ts in sources:
        if ts is not None:
            counted[ts] = counted.get(ts, 0) + 1
    load_at = dict(hours)
    source = max(counted, key=lambda d: (counted[d], load_at[d]))
    locked = sum(1 for m in months if m["base_billing_peak_kw"] > m["base_month_peak_kw"] + 1e-6)
    ratchet = [s for s in metered if s["ts"].month in RATCHET_MONTHS]
    top = max(ratchet, key=lambda s: s["load"])
    within = {p: [s for s in ratchet if s["load"] >= top["load"] * (1 - p / 100)] for p in PCTS}
    other_days = [s["load"] for s in ratchet if s["ts"].date() != top["ts"].date()]
    by_month = {}
    for s in metered:
        if s["ts"].month not in by_month or s["load"] > by_month[s["ts"].month]["load"]:
            by_month[s["ts"].month] = s
    hits = sum(1 for s in by_month.values() if s["forecast"] >= s["load"])
    errors = [100 * (s["forecast"] / s["load"] - 1) for s in by_month.values()]
    triggers = [s for s in metered if s["forecast"] > s["billing_before"] + 1e-6]
    return dict(
        stage=stage, evaluate_year=year, factory=factory,
        billing_peak_ts=source.isoformat(), billing_peak_kw=round(load_at[source], 1), billing_months=counted[source],
        billing_peak_from_prior_year=source.year != year, billing_sources=len(counted),
        floor_months=sources.count(None), carry_locked_months=locked,
        top_ts=top["ts"].isoformat(), top_kw=round(top["load"], 1),
        **{f"hours_within_{p}pct": len(within[p]) for p in PCTS},
        days_within_5pct=len({s["ts"].date() for s in within[5]}),
        second_day_gap_pct=round(100 * (1 - max(other_days) / top["load"]), 2),
        monthly_peak_hits=hits, months=len(by_month),
        monthly_peak_forecast_error_median_pct=round(median(errors), 1),
        defense_trigger_hours=len(triggers), metered_hours=len(metered),
        top_hour_triggered=any(s["ts"] == top["ts"] for s in triggers))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=tuple(STAGES), default="develop")
    parser.add_argument("--factory", nargs="+", default=["A", "B", "C"], choices=("A", "B", "C"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    rows = [spike_row(args.stage, f, cfg) for f in args.factory]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
