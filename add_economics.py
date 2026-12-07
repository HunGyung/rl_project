"""run.py 출력 폴더에 15년 경제성(설치비 · O&M · 본전 설치비율)을 붙인다. 재학습 없음.

  python add_economics.py outputs/<run 폴더>

칸 폴더(p03_h1 …)마다 settings.json(power_kw, capacity_kwh)과 연간 결과를 읽어
정책별로 ess.economics.economics()를 계산하고 <run 폴더>/grid_economics.csv로 저장한다.
  develop 실행 → validation_annual.csv (2013),  final 실행 → test_annual.csv (2014)
  정책 rl = 보고 기준인 마지막 모델. develop의 최고 체크포인트는 rl_best(참고)로 따로 적는다.
  주 값(breakeven_ratio, npv_won, simple_payback_yr, equivalent_cycles): 15년 모두 year1 요금 절감 · 방전량
    (2026-12-03부터. 보수적 하한. ess.economics.economics_by_basis(basis="year1"))
  참고 값(mixed_*): 1년차 year1, 2~15년차 steady 요금 절감 (2026-12-02까지의 주 값. 반복 가정이라 낙관적)
  scenario 열이 없는 이전 결과는 한 값을 두 상황 모두에 쓴다.

입력 규칙 (ess/economics.py 맨 위 가정 참고)
  - 크기: capacity_kwh = 명목 용량 (kW × 지속시간). 실사용은 그 × 0.8
  - 절감액: bill_saving_won (래칫 기준 요금 절감). net_saving_won은 열화비를 이미 뺀 값이라 쓰면 이중 계산
  - 방전량: discharge_kwh(계통으로 나간 AC) ÷ √왕복효율 = 배터리에서 나간 DC (사이클 수 계산용).
    주 값은 year1, mixed는 steady 방전량
유망 칸 선택: 칸 사이 비교는 breakeven_ratio(본전 설치비율)로 한다. 칸 안 체크포인트는 순절감 그대로.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from ess import economics as eco

POLICIES = ("rule_tou", "rule_percentile", "rl", "rl_best")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


ANNUAL_FILES = ("test_annual.csv", "validation_annual.csv")


def annual_file(case_dir: Path) -> Path | None:
    return next((case_dir / name for name in ANNUAL_FILES if (case_dir / name).exists()), None)


def annual_by_policy(case_dir: Path) -> dict:
    """{정책: {상황: 연간 행}}. develop의 validation_annual의 rl은 최고 체크포인트라 rl_best로 구분한다."""
    path = annual_file(case_dir)
    is_develop = path.name == "validation_annual.csv"
    by_policy = {}
    for r in read_csv(path):
        policy = "rl_best" if is_develop and r["policy"] == "rl" else r["policy"]
        if policy in POLICIES:
            by_policy.setdefault(policy, {})[r.get("scenario") or "steady"] = r
    last = case_dir / "last_validation_annual.csv"
    if is_develop and last.exists():
        for r in read_csv(last):
            if r["policy"] == "rl":
                by_policy.setdefault("rl", {})[r.get("scenario") or "steady"] = r
    return by_policy


def case_rows(case_dir: Path) -> list[dict]:
    settings = json.loads((case_dir / "settings.json").read_text(encoding="utf-8"))
    size = eco.size_from_run(settings["power_kw"], settings["capacity_kwh"])
    rte = settings["config"]["round_trip_efficiency"]
    cycle_life = settings["config"].get("cycle_life", eco.CYCLE_LIFE)
    calendar_life = settings["config"].get("calendar_life_years", eco.CALENDAR_LIFE)
    by_policy = annual_by_policy(case_dir)
    rows = []
    for policy in POLICIES:
        if policy not in by_policy:
            continue
        steady = by_policy[policy].get("steady") or by_policy[policy]["year1"]
        year1 = by_policy[policy].get("year1", steady)
        bill, bill1 = float(steady["bill_saving_won"]), float(year1["bill_saving_won"])
        dc1 = float(year1["discharge_kwh"]) / math.sqrt(rte)
        lives = dict(cycle_life=cycle_life, calendar_life=calendar_life)
        e = eco.economics_by_basis(size, year1, steady, rte, "year1", **lives)
        mixed = eco.economics_by_basis(size, year1, steady, rte, "mixed", **lives)
        payback = lambda result: (round(result["simple_payback_yr"], 1)
                                  if math.isfinite(result["simple_payback_yr"]) else "")
        rows.append(dict(
            condition=case_dir.name, policy=policy,
            power_kw=round(size.power_kw, 1), nominal_kwh=round(size.nominal_kwh, 1),
            usable_kwh=round(size.usable_kwh, 1),
            capex_won=round(e["capex_krw"]), annual_om_won=round(e["annual_fixed_om_krw"]),
            year1_bill_saving_won=round(bill1), bill_saving_won=round(bill),
            year1_net_saving_won=round(float(year1["net_saving_won"])),
            net_saving_won=round(float(steady["net_saving_won"])),
            cycle_life=cycle_life, equivalent_cycles=round(dc1 / (size.nominal_kwh * eco.DOD), 1),
            economics_basis="year1",
            breakeven_ratio=round(e["breakeven_ratio"], 4), npv_won=round(e["npv_krw"]),
            mixed_breakeven_ratio=round(mixed["breakeven_ratio"], 4), mixed_npv_won=round(mixed["npv_krw"]),
            simple_payback_yr=payback(e),
            breakeven_capex_usd_per_kwh=round(e["breakeven_capex_usd_per_kwh"], 1),
            pnnl_capex_usd_per_kwh=round(e["pnnl_capex_usd_per_kwh"], 1),
            battery_life_yr=round(e["battery_life_yr"], 1),
            replacement_years=" ".join(str(year) for year in e["replacement_years"]),
            residual_value_won=round(e["residual_value_krw"])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    cases = sorted(p for p in args.run_dir.iterdir()
                   if p.is_dir() and annual_file(p) is not None and (p / "settings.json").exists())
    if not cases:
        raise SystemExit(f"No case folders with test_annual.csv or validation_annual.csv in {args.run_dir}")
    rows = [row for case in cases for row in case_rows(case)]
    out = args.run_dir / "grid_economics.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out}")
    for policy in POLICIES:
        subset = [r for r in rows if r["policy"] == policy]
        if subset:
            top = sorted(subset, key=lambda r: r["breakeven_ratio"], reverse=True)[:3]
            print(f"{policy:16s} top 3 by breakeven_ratio: " +
                  ", ".join(f"{r['condition']} {r['breakeven_ratio']:.3f}" for r in top))


if __name__ == "__main__":
    main()
