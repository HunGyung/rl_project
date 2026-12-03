"""학습 없이 계산하는 기준선 표: 마진 규칙, 차익 상한, 완전정보 상한, 본전 합격선, RL 달성률.

  python reference_lines.py --stage develop --runs outputs\\1122 --output outputs\\1122\\reference_lines.csv

공장 × 크기 칸마다 한 줄을 만든다. 금액은 연간 운영 순절감(원, 설치비 제외)이다.
2026-12-03부터 주 값은 설치 첫해(year1) 기준이다. 경제성은 add_economics.py와 같은 식이다.
  *_breakeven, pass_line, peak_share_of_upper, margin_share_of_arbitrage : year1 기준 (15년 모두 year1 절감)
  *_breakeven_mixed, pass_line_mixed, *_steady : 참고 (1년차 year1 + 2~15년차 steady, steady 순절감 비율)

  margin_*          마진 규칙. 요금 차이가 경부하 충전비와 열화비보다 클 때만 충·방전한다 (ess/rules.py margin_flags).
                    부하 예측을 쓰지 않는다.
  arbitrage_upper_* 차익 상한. 기본요금 단가를 0으로 둔 완전정보 LP. 요금 차익만으로 얻을 수 있는 최댓값
  upper_*           완전정보 상한. upper_bound.py와 같은 LP (기본요금 포함)
  peak_share_of_upper        완전정보 상한 순절감 중 차익 상한을 넘는 몫 (피크 대응으로 생기는 몫)
  margin_share_of_arbitrage  마진 규칙 순절감 ÷ 차익 상한 순절감
  pass_line         본전 합격선. 마진 규칙의 본전 설치비율을 0, 완전정보 상한을 1로 놓았을 때 1.0(본전)의 위치.
                    1보다 크면 완전정보로 운영해도 본전이 안 된다.
  rl_*              --runs 폴더의 RL 마지막 모델 본전 설치비율(시드별). add_economics.py를 먼저 실행해야 한다.
  rl_attainment_median       RL 시드 중앙값을 같은 축(마진 규칙 0, 완전정보 상한 1)에 놓은 값
  *_year1_bill_saving_won, *_year1_discharge_kwh, power_kw, capacity_kwh  비용 민감도(sensitivity.py) 입력 (12-04)

develop은 2013, final은 2014를 계산한다. final은 2014 평가를 마친 뒤에만 실행한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

from ess import economics as eco
from ess.forecaster import QuantileForecaster
from ess.rules import percentile_thresholds
from run import (DURATIONS_HOURS, PERCENTILE_RULE, POWER_PERCENTAGES, ROOT, SCENARIOS, SIZE_BASE_YEAR, STAGES,
                 Evaluator, flat, forecasts_for_year, load_months)
from upper_bound import solve_upper_bound


def position(value, low, high):
    """low를 0, high를 1로 놓은 상대 위치. high가 low보다 크지 않으면 정의하지 않는다(None)."""
    return (value - low) / (high - low) if high > low else None


def pass_line(margin_breakeven, upper_breakeven):
    """본전 설치비율 1.0이 마진 규칙(0)과 완전정보 상한(1) 사이 어디에 있는지."""
    return position(1.0, margin_breakeven, upper_breakeven)


def economics_of(power_kw, capacity_kwh, steady, year1, cfg, basis="year1"):
    """add_economics.py · upper_bound.py와 같은 입력: 요금 절감(열화비 전)과 방전량. basis는 ess.economics 참고."""
    return eco.economics_by_basis(eco.size_from_run(power_kw, capacity_kwh), year1, steady,
                                  cfg["round_trip_efficiency"], basis,
                                  cycle_life=cfg["cycle_life"], calendar_life=cfg["calendar_life_years"])


def prepare(stage, factory, data_dir, cfg):
    """run.py main()과 같은 데이터 · 예측 · 이동 분위수 기준. 학습 연도로만 예측기를 맞춘다."""
    stage_cfg = STAGES[stage]
    year = stage_cfg["evaluate_year"]
    months = load_months(Path(data_dir) / f"factory_{factory}_hourly_kwh_v3.csv",
                         tuple(range(min(stage_cfg["train_years"]), year + 1)))
    by_year = lambda y: {k: v for k, v in months.items() if k[0] == y}
    training = {k: v for k, v in months.items() if k[0] in stage_cfg["train_years"]}
    maximum = max(load for _, load in flat(by_year(SIZE_BASE_YEAR)))
    forecaster = QuantileForecaster(training, cfg, tau=cfg["forecaster_tau"])
    rows = flat(months)
    forecast_at = {date: value for (date, _), value in zip(rows, forecasts_for_year(months, forecaster))}
    limit_at = dict(zip((date for date, _ in rows), percentile_thresholds(rows, **PERCENTILE_RULE)))
    return maximum, by_year(year), by_year(year - 1), forecast_at, limit_at


def rl_breakevens(runs_dir, stage, factory, cycle_life):
    """{칸: [시드별 RL 마지막 모델 본전 설치비율]}. settings.json의 단계 · 공장 · 수명이 같은 실행만 모은다."""
    found = {}
    if runs_dir is None:
        return found
    for run in sorted(Path(runs_dir).iterdir()):
        settings, economics = run / "settings.json", run / "grid_economics.csv"
        if not (settings.exists() and economics.exists()):
            continue
        meta = json.loads(settings.read_text(encoding="utf-8"))
        if meta.get("stage") != stage or meta.get("factory") != factory or float(meta.get("cycle_life", 0)) != cycle_life:
            continue
        with economics.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["policy"] == "rl":
                    found.setdefault(row["condition"], []).append(float(row["breakeven_ratio"]))
    return found


def solve_case(job):
    stage, factory, power, hours, data_dir, runs_dir, cycle_life = job
    base = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg = dict(base, factory=factory, cycle_life=cycle_life or base["cycle_life"])
    maximum, target, prior, forecast_at, limit_at = prepare(stage, factory, data_dir, cfg)
    case = dict(cfg, power_fraction=power / 100, duration_hours=hours)
    evaluator = Evaluator(case, maximum, target, prior, forecast_at, limit_at)
    margin = {scenario: evaluator.run(scenario, "rule_margin").summary() for scenario in SCENARIOS}
    env = evaluator.target_env
    arbitrage = {s: solve_upper_bound(target, prior, dict(case, demand_rate=0.0), maximum, s) for s in SCENARIOS}
    upper = {s: solve_upper_bound(target, prior, case, maximum, s) for s in SCENARIOS}
    econ = {basis: {name: economics_of(env.power, env.capacity, result["steady"], result["year1"], case, basis)
                    for name, result in (("margin", margin), ("arbitrage", arbitrage), ("upper", upper))}
            for basis in eco.ECONOMICS_BASES}
    e_margin, e_arbitrage, e_upper = (econ["year1"][name] for name in ("margin", "arbitrage", "upper"))
    m_margin, m_arbitrage, m_upper = (econ["mixed"][name] for name in ("margin", "arbitrage", "upper"))
    condition = f"p{power:02d}_h{hours}"
    rl = rl_breakevens(runs_dir, stage, factory, case["cycle_life"]).get(condition, [])
    rl_median = median(rl) if rl else None
    ratio = lambda a, b: a / b if b else None
    line = pass_line(e_margin["breakeven_ratio"], e_upper["breakeven_ratio"])
    attainment = position(rl_median, e_margin["breakeven_ratio"], e_upper["breakeven_ratio"]) if rl else None
    rounded = lambda x, digits=4: "" if x is None else round(x, digits)
    net = lambda result, scenario: result[scenario]["net_saving_won"]
    peak_share = lambda s: ratio(net(upper, s) - net(arbitrage, s), net(upper, s))
    margin_share = lambda s: ratio(net(margin, s), net(arbitrage, s))
    return dict(
        stage=stage, evaluate_year=STAGES[stage]["evaluate_year"], cycle_life=case["cycle_life"], factory=factory,
        condition=condition, power_percent=power, duration_hours=hours,
        margin_year1_net_won=round(margin["year1"]["net_saving_won"]),
        margin_steady_net_won=round(margin["steady"]["net_saving_won"]),
        margin_year1_energy_saving_won=round(margin["year1"]["energy_saving_won"]),
        margin_year1_demand_saving_won=round(margin["year1"]["demand_saving_won"]),
        margin_year1_degradation_won=round(margin["year1"]["degradation_won"]),
        margin_energy_saving_won=round(margin["steady"]["energy_saving_won"]),
        margin_demand_saving_won=round(margin["steady"]["demand_saving_won"]),
        margin_degradation_won=round(margin["steady"]["degradation_won"]),
        margin_breakeven=round(e_margin["breakeven_ratio"], 4), margin_npv_won=round(e_margin["npv_krw"]),
        arbitrage_upper_year1_net_won=round(arbitrage["year1"]["net_saving_won"]),
        arbitrage_upper_steady_net_won=round(arbitrage["steady"]["net_saving_won"]),
        arbitrage_upper_breakeven=round(e_arbitrage["breakeven_ratio"], 4),
        upper_year1_net_won=round(upper["year1"]["net_saving_won"]),
        upper_year1_demand_saving_won=round(upper["year1"]["demand_saving_won"]),
        upper_steady_net_won=round(upper["steady"]["net_saving_won"]),
        upper_demand_saving_won=round(upper["steady"]["demand_saving_won"]),
        upper_breakeven=round(e_upper["breakeven_ratio"], 4), upper_npv_won=round(e_upper["npv_krw"]),
        peak_share_of_upper=rounded(peak_share("year1")),
        margin_share_of_arbitrage=rounded(margin_share("year1")),
        pass_line=rounded(line),
        margin_breakeven_mixed=round(m_margin["breakeven_ratio"], 4),
        arbitrage_upper_breakeven_mixed=round(m_arbitrage["breakeven_ratio"], 4),
        upper_breakeven_mixed=round(m_upper["breakeven_ratio"], 4),
        pass_line_mixed=rounded(pass_line(m_margin["breakeven_ratio"], m_upper["breakeven_ratio"])),
        peak_share_of_upper_steady=rounded(peak_share("steady")),
        margin_share_of_arbitrage_steady=rounded(margin_share("steady")),
        # 비용 민감도(sensitivity.py) 입력: year1 요금 절감(열화비 전)과 방전량 (2026-12-04 추가)
        margin_year1_bill_saving_won=round(margin["year1"]["bill_saving_won"]),
        margin_year1_discharge_kwh=round(margin["year1"]["discharge_kwh"], 1),
        arbitrage_upper_year1_bill_saving_won=round(arbitrage["year1"]["bill_saving_won"]),
        arbitrage_upper_year1_discharge_kwh=round(arbitrage["year1"]["discharge_kwh"], 1),
        upper_year1_bill_saving_won=round(upper["year1"]["bill_saving_won"]),
        upper_year1_discharge_kwh=round(upper["year1"]["discharge_kwh"], 1),
        power_kw=round(env.power, 6), capacity_kwh=round(env.capacity, 6),
        rl_seeds=len(rl), rl_breakeven_median=rounded(rl_median),
        rl_breakeven_min=rounded(min(rl) if rl else None), rl_breakeven_max=rounded(max(rl) if rl else None),
        rl_attainment_median=rounded(attainment))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=tuple(STAGES), default="develop")
    parser.add_argument("--factory", choices=("A", "B", "C"), nargs="+", default=["A", "B", "C"])
    parser.add_argument("--power-percent", type=int, choices=POWER_PERCENTAGES, nargs="+", default=list(POWER_PERCENTAGES))
    parser.add_argument("--duration-hours", type=int, choices=DURATIONS_HOURS, nargs="+", default=list(DURATIONS_HOURS))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--runs", type=Path, help="RL run folders (with grid_economics.csv) for attainment")
    parser.add_argument("--cycle-life", type=float, help="Default: config.json (5250)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(args.stage, factory, power, hours, str(args.data_dir), args.runs, args.cycle_life)
            for factory, power, hours in product(args.factory, args.power_percent, args.duration_hours)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(solve_case, jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {args.output} ({len(rows)} rows)")
    for factory in args.factory:
        subset = [r for r in rows if r["factory"] == factory]
        total = lambda key: sum(r[key] for r in subset) / 1e4
        for scenario in ("year1", "steady"):
            print(f"{factory} {scenario} net, sum of {len(subset)} cells (10k KRW): "
                  f"margin {total(f'margin_{scenario}_net_won'):,.0f}"
                  f" | arbitrage upper {total(f'arbitrage_upper_{scenario}_net_won'):,.0f}"
                  f" | upper {total(f'upper_{scenario}_net_won'):,.0f}")


if __name__ == "__main__":
    main()
