"""완전정보 상한: 평가 연도의 부하를 미리 다 안다고 가정한 선형계획(LP). 학습에는 쓰지 않는 사후 참고선이다.

  python upper_bound.py --stage develop --data-dir ..\\data --output outputs\\1122\\upper_bound.csv

RL · 규칙과 같은 요금, 래칫, SoC, 출력, 역송 금지, 열화비, 연말 정산을 쓴다. 행동은 연속값이다.
  year1  : 직전 해 원래 피크를 이어받는 설치 첫해
  steady : 평가 연도가 되풀이될 때의 정상상태 (같은 운전이 매년 반복되어 자기 피크를 이어받음)
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ess import economics as eco
from ess.annual_env import AnnualESSEnv
from ess.tariff_engine import RATCHET_MONTHS, month_index, original_monthly_peaks, price_parts
from run import DURATIONS_HOURS, POWER_PERCENTAGES, ROOT, SIZE_BASE_YEAR, STAGES, flat, load_months

SCENARIOS = ("year1", "steady")


def carried_months(month, own_months, scenario):
    """직전 11개월의 래칫 대상 달. (달, True)는 평가 연도의 ESS 피크, (달, False)는 직전 해의 고정 피크이다."""
    carried = []
    for previous in range(month - 11, month):
        if previous % 12 + 1 not in RATCHET_MONTHS:
            continue
        if previous in own_months:
            carried.append((previous, True))
        elif scenario == "steady":
            carried.append((previous + 12, True))
        else:
            carried.append((previous, False))
    return carried


def billing_peaks(peaks, prior, floor, scenario):
    own = set(peaks)
    return {month: max(floor, peaks[month], *[peaks[k] if is_own else prior.get(k, 0.0)
                                              for k, is_own in carried_months(month, own, scenario)])
            for month in peaks}


def solve_upper_bound(target, prior_months, cfg, maximum, scenario):
    """연간 운영 비용을 최소화하고, 해를 요금식으로 다시 계산해 일치를 확인한다."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    env = AnnualESSEnv(target, cfg, maximum, [0.0] * sum(len(rows) for rows in target.values()))
    loads = np.array([load for _, load in env.rows])
    prices = np.array([row[0] for row in env.tariffs])
    measured = np.array([row[1] > 0 for row in env.tariffs])
    month_ids = sorted({month_index(date) for date, _ in env.rows})
    month_position = {month: i for i, month in enumerate(month_ids)}
    hour_month = np.array([month_position[month_index(date)] for date, _ in env.rows])
    n, months = len(loads), len(month_ids)
    C, D, E, U, P, B, S = 0, n, 2 * n, 3 * n, 4 * n, 4 * n + months, 4 * n + 2 * months
    size = S + 1

    retain = (1 - cfg["self_discharge_per_day"]) ** (1 / 24)
    lower, upper = cfg["soc_min"] * env.capacity, cfg["soc_max"] * env.capacity
    start = cfg["initial_soc"] * env.capacity
    wear = env.degradation_per_dc_kwh / env.eta
    settle_price = sum(price_parts(env.rows[-1][0], cfg, 0)) / env.eta

    cost = np.zeros(size)
    cost[C:C + n] = prices
    cost[D:D + n] = wear - prices
    cost[B:B + months] = cfg["demand_rate"]
    cost[S] = settle_price

    hours = np.arange(n)
    eq_rows = [hours, hours, hours, hours, hours[1:]]
    eq_cols = [E + hours, U + hours, C + hours, D + hours, E + hours[:-1]]
    eq_data = [np.ones(n), -np.ones(n), -env.eta * np.ones(n), np.ones(n) / env.eta, -retain * np.ones(n - 1)]
    a_eq = coo_matrix((np.concatenate(eq_data), (np.concatenate(eq_rows), np.concatenate(eq_cols))), shape=(n, size)).tocsr()
    b_eq = np.zeros(n)
    b_eq[0] = retain * start

    metered = np.flatnonzero(measured)
    count = len(metered)
    rows = [np.arange(count), np.arange(count), np.arange(count)]
    cols = [C + metered, D + metered, P + hour_month[metered]]
    data = [np.ones(count), -np.ones(count), -np.ones(count)]
    right = list(-loads[metered])
    prior = original_monthly_peaks(prior_months, cfg)
    floors = np.full(months, env.floor)
    row = count
    for month in month_ids:
        i = month_position[month]
        links = [i]
        for k, is_own in carried_months(month, set(month_ids), scenario):
            if is_own:
                links.append(month_position[k])
            else:
                floors[i] = max(floors[i], prior.get(k, 0.0))
        for link in sorted(set(links)):
            rows += [np.array([row]), np.array([row])]
            cols += [np.array([P + link]), np.array([B + i])]
            data += [np.ones(1), -np.ones(1)]
            right.append(0.0)
            row += 1
    rows += [np.array([row]), np.array([row])]
    cols += [np.array([E + n - 1]), np.array([S])]
    data += [-np.ones(1), -np.ones(1)]
    right.append(-start)
    a_ub = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(row + 1, size)).tocsr()

    bounds = [(0, env.power)] * n
    bounds += [(0, min(env.power, load)) for load in loads]
    bounds += [(lower, upper)] * n
    bounds += [(0, (1 - retain) * lower)] * n
    bounds += [(0, None)] * months
    bounds += [(floor, None) for floor in floors]
    bounds += [(0, None)]
    result = linprog(cost, A_ub=a_ub, b_ub=np.array(right), A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if result.status != 0:
        raise RuntimeError(f"LP failed: {result.message}")

    charge, discharge = result.x[C:C + n], result.x[D:D + n]
    grid = loads + charge - discharge
    ess_peaks = {m: float(grid[measured & (hour_month == month_position[m])].max(initial=0.0)) for m in month_ids}
    base_peaks = {m: float(loads[measured & (hour_month == month_position[m])].max(initial=0.0)) for m in month_ids}
    ess_bill = billing_peaks(ess_peaks, prior, env.floor, scenario)
    base_bill = billing_peaks(base_peaks, prior, env.floor, scenario)
    energy_saving = float(prices @ (loads - grid))
    demand_saving = cfg["demand_rate"] * (sum(base_bill.values()) - sum(ess_bill.values()))
    degradation = float(wear * discharge.sum())
    settlement = float(settle_price * max(0.0, start - result.x[E + n - 1]))
    base_cost = float(prices @ loads) + cfg["demand_rate"] * sum(base_bill.values())
    net = energy_saving + demand_saving - degradation - settlement
    objective_net = base_cost - float(prices @ loads) - result.fun
    if abs(net - objective_net) > max(1.0, abs(base_cost) * 1e-7):
        raise RuntimeError(f"LP replay mismatch: {net} vs {objective_net}")
    return dict(base_bill_won=base_cost, bill_saving_won=energy_saving + demand_saving, energy_saving_won=energy_saving,
                demand_saving_won=demand_saving, degradation_won=degradation, settlement_won=settlement,
                net_saving_won=net, discharge_kwh=float(discharge.sum()), power_kw=env.power, capacity_kwh=env.capacity)


def solve_cell(job):
    factory, life, power, hours, data_dir, stage = job
    stage_cfg = STAGES[stage]
    base = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg = dict(base, factory=factory, cycle_life=life, power_fraction=power / 100, duration_hours=hours)
    year = stage_cfg["evaluate_year"]
    all_months = load_months(Path(data_dir) / f"factory_{factory}_hourly_kwh_v3.csv", tuple(range(SIZE_BASE_YEAR, year + 1)))
    by_year = lambda y: {k: v for k, v in all_months.items() if k[0] == y}
    maximum = max(load for _, load in flat(by_year(SIZE_BASE_YEAR)))
    solved = {scenario: solve_upper_bound(by_year(year), by_year(year - 1), cfg, maximum, scenario) for scenario in SCENARIOS}
    steady, first = solved["steady"], solved["year1"]
    size = eco.size_from_run(steady["power_kw"], steady["capacity_kwh"])
    # 주 값: 15년 모두 year1 절감 (2026-12-03~). mixed: 1년차 year1 + 2~15년차 steady (참고)
    economics, mixed = (eco.economics_by_basis(size, first, steady, cfg["round_trip_efficiency"], basis,
                                               cycle_life=life, calendar_life=cfg["calendar_life_years"])
                        for basis in ("year1", "mixed"))
    return [dict(factory=factory, stage=stage, evaluate_year=year, cycle_life=life, condition=f"p{power:02d}_h{hours}",
                 scenario=scenario, breakeven_ratio=economics["breakeven_ratio"],
                 breakeven_ratio_mixed=mixed["breakeven_ratio"],
                 **{key: value for key, value in row.items() if key not in ("power_kw", "capacity_kwh")})
            for scenario, row in solved.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=tuple(STAGES), default="develop")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cycle-life", type=float, nargs="+", default=[5250])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(factory, life, power, hours, str(args.data_dir), args.stage)
            for factory, life, power, hours in product("ABC", args.cycle_life, POWER_PERCENTAGES, DURATIONS_HOURS)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for cell in pool.map(solve_cell, jobs) for row in cell]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {args.output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
