"""비용 민감도 (2026-12-04, 2014 실행 전 정의 고정): 운전은 그대로 두고 경제성 가정만 바꿔 본전 설치비율을 다시 계산한다.

  python sensitivity.py --reference outputs\\final\\reference_lines.csv --runs outputs\\final\\B0-y1 --output <csv>

입력
  --reference  reference_lines.py 결과. 마진 규칙 · 차익 상한 · 완전정보 상한의 year1 요금 절감과 방전량, 설비 크기
  --runs       RL 실행 폴더들(<stage>_<F>_s<seed>)이 든 상위 폴더. 칸마다 RL year1 요금 절감과 방전량을 읽는다
               (develop은 last_validation_annual.csv의 마지막 모델, final은 test_annual.csv)
경제성 식과 기준(15년 모두 year1 절감, 할인율 5%, PNNL 2021 단가)은 add_economics.py · reference_lines.py와 같다.
기준 시나리오의 값이 reference_lines.csv와 다르면 멈춘다.

시나리오 (3차_개선_방향.md 5절과 같음)
  base          기준
  cost_x0.5 … cost_x1.3   장비 · 설치 · 교체 · 폐기 단가 × 0.5 · 0.7 · 0.9 · 1.1 · 1.3 (고정 O&M은 그대로)
  pnnl_2030     PNNL 2030 전망 단가 (고정 O&M도 2030 값)
  discount_3, discount_8  할인율 3% · 8%
  no_residual   15년 말 잔존가치 제외

출력: <output> (칸 × 시나리오의 본전 설치비율) · <output>_summary.csv (시나리오별 본전 이상 칸 수)
판정은 하지 않는다. 결론(본전 여부)이 비용 가정에 얼마나 민감한지 보여 주는 보조 표다.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from ess import economics as eco
from run import ROOT, write_csv

SCENARIOS = (("base", {}), ("cost_x0.5", dict(cost_multiplier=0.5)), ("cost_x0.7", dict(cost_multiplier=0.7)),
             ("cost_x0.9", dict(cost_multiplier=0.9)), ("cost_x1.1", dict(cost_multiplier=1.1)),
             ("cost_x1.3", dict(cost_multiplier=1.3)), ("pnnl_2030", dict(year=2030)),
             ("discount_3", dict(discount=0.03)), ("discount_8", dict(discount=0.08)),
             ("no_residual", dict(residual_value=False)))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def breakeven(power_kw, capacity_kwh, bill_saving, discharge_ac_kwh, cfg, **scenario):
    """15년 모두 year1 절감 (economics_by_basis basis="year1"과 같은 식)."""
    dc = float(discharge_ac_kwh) / math.sqrt(cfg["round_trip_efficiency"])
    return eco.economics(eco.size_from_run(power_kw, capacity_kwh), float(bill_saving), dc,
                         first_year_bill_saving_krw=float(bill_saving), cycle_life=cfg["cycle_life"],
                         calendar_life=cfg["calendar_life_years"], **scenario)["breakeven_ratio"]


def rl_cases(runs_dir):
    """{(공장, 칸): [(시드, 출력 kW, 용량 kWh, year1 요금 절감, year1 방전량)]}"""
    found = {}
    for run in sorted(Path(runs_dir).iterdir()):
        if not (run / "settings.json").exists():
            continue
        for case in sorted(p for p in run.iterdir() if p.is_dir() and (p / "settings.json").exists()):
            meta = json.loads((case / "settings.json").read_text(encoding="utf-8"))
            recorded = case / ("last_validation_annual.csv" if meta["stage"] == "develop" else "test_annual.csv")
            year1 = next(r for r in read_csv(recorded) if r["policy"] == "rl" and r["scenario"] == "year1")
            found.setdefault((meta["factory"], case.name), []).append(
                (meta["seed"], meta["power_kw"], meta["capacity_kwh"], year1["bill_saving_won"], year1["discharge_kwh"]))
    return found


def sensitivity(reference_rows, rl, cfg):
    rows = []
    for ref in reference_rows:
        factory, condition = ref["factory"], ref["condition"]
        power, capacity = float(ref["power_kw"]), float(ref["capacity_kwh"])
        seeds = rl.get((factory, condition), [])
        for name, scenario in SCENARIOS:
            value = lambda prefix: breakeven(power, capacity, ref[f"{prefix}_year1_bill_saving_won"],
                                             ref[f"{prefix}_year1_discharge_kwh"], cfg, **scenario)
            margin, arbitrage, upper = value("margin"), value("arbitrage_upper"), value("upper")
            rl_values = [breakeven(p, c, s, d, cfg, **scenario) for _, p, c, s, d in seeds]
            if name == "base":
                # 기준 시나리오는 reference_lines.csv와 같아야 한다 (입력 · 식이 같은지 확인)
                for label, mine in (("margin_breakeven", margin), ("arbitrage_upper_breakeven", arbitrage),
                                    ("upper_breakeven", upper)):
                    if abs(mine - float(ref[label])) > 1e-4:
                        raise RuntimeError(f"{factory} {condition} {label}: {mine:.4f} != {ref[label]}")
                if rl_values and ref.get("rl_breakeven_median") not in ("", None) and \
                        abs(median(rl_values) - float(ref["rl_breakeven_median"])) > 1e-4:
                    raise RuntimeError(f"{factory} {condition} RL median differs from reference_lines")
            line = (1 - margin) / (upper - margin) if upper > margin else None
            rows.append(dict(
                factory=factory, condition=condition, scenario=name,
                margin_breakeven=round(margin, 4), arbitrage_upper_breakeven=round(arbitrage, 4),
                upper_breakeven=round(upper, 4), pass_line="" if line is None else round(line, 4),
                rl_seeds=len(rl_values),
                rl_breakeven_median="" if not rl_values else round(median(rl_values), 4),
                rl_breakeven_min="" if not rl_values else round(min(rl_values), 4),
                rl_breakeven_max="" if not rl_values else round(max(rl_values), 4)))
    return rows


def summary(rows):
    out = []
    for name, _ in SCENARIOS:
        rs = [r for r in rows if r["scenario"] == name]
        count = lambda key: sum(1 for r in rs if r[key] != "" and float(r[key]) >= 1.0)
        best = lambda key: max((float(r[key]), f"{r['factory']} {r['condition']}") for r in rs if r[key] != "")
        top_rl = best("rl_breakeven_max") if any(r["rl_breakeven_max"] != "" for r in rs) else ("", "")
        out.append(dict(scenario=name, cells=len(rs),
                        upper_cells_at_least_1=count("upper_breakeven"),
                        arbitrage_upper_cells_at_least_1=count("arbitrage_upper_breakeven"),
                        margin_cells_at_least_1=count("margin_breakeven"),
                        rl_median_cells_at_least_1=count("rl_breakeven_median"),
                        rl_any_seed_cells_at_least_1=count("rl_breakeven_max"),
                        upper_best=f"{best('upper_breakeven')[0]:.3f} {best('upper_breakeven')[1]}",
                        rl_best_seed="" if top_rl[0] == "" else f"{top_rl[0]:.3f} {top_rl[1]}"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--runs", type=Path, help="Folder holding RL run folders")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    rows = sensitivity(read_csv(args.reference), rl_cases(args.runs) if args.runs else {}, cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)
    write_csv(args.output.with_name(args.output.stem + "_summary.csv"), summary(rows))
    for r in summary(rows):
        print(r)


if __name__ == "__main__":
    main()
