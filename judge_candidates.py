"""통합 비교 판정 도구 (2026-12-03): 후보 K1~K5, B0-y1, 같은 구조 규칙을 같은 방식으로 다시 평가하고 통과 기준을 판정한다.

기준: docs/03_3차_최종발표/최종_실험_계획.md 5절, RL_개선_추천과_평가_기준.md 3-4절 (year1 주 지표, B0-y1 대비).
재학습은 하지 않는다. pilot_mse_h3/summarize_year1.py · judge_year1.py와 같은 정의를 쓴다. 다만 실행 폴더의
settings.json(candidate)으로 후보 환경(예비량, 4시간 예측 상태, LP-MPC)을 다시 만들어 마지막 모델을 평가한다.

  python judge_candidates.py measure --variant K1 outputs\\1204_compare\\K1\\develop_A_s0 ... --output <csv>
  python judge_candidates.py rules --output <csv>
  python judge_candidates.py judge --metrics <csv> ... --rules <csv> --output-dir <폴더>

measure : 실행 폴더(develop_<F>_s<seed>)의 칸마다 지표 한 줄. 다시 계산한 RL 순절감이 실행 때 기록
          (last_validation_annual.csv)과 다르면 멈춘다. 환경을 똑같이 다시 만들었는지 확인하는 장치다.
rules   : 같은 구조 규칙과 마진 규칙을 5% × 1·2·4시간, 세 공장에서 평가한다(학습 없음).
            S3_r0.5   K1용. 마진 규칙 + 래칫 달 예비량 0.5 (pilot_rules S3, 계량 시간 전체)
            S3_rated  K2용. 같은 규칙, 예비량 = K2의 정격 1시간 예비 하한 (1h 0.9 · 2h 0.65 · 4h 0.37)
            LP_margin K4용. LP-MPC 환경에서 차익은 마진 규칙
judge   : 칸별 판정 judge_cells.csv, 후보별 판정 judge_summary.csv

지표 (year1이 주 값, steady는 참고)
  M1 기본요금 절감, M2 순절감 (year1). M3 steady 순절감(참고). 본전 설치비율은 15년 모두 year1 절감 기준
  D1 청구 기준 피크 시각(develop 2013, 공장별 고정)의 SoC · 방전 · 행동
  D2 피크 방어 방전 요청 시간 수. 행동 5의 방전 요청, LP-MPC는 LP가 방전을 정한 시간
  D5 year1 기본요금 절감이 1만 원보다 클 때만 계산한다. 방전한 계량 시간 중 (그달 ESS 피크 − 1 kW보다 높은 시간)
     ∪ (부하 상위 12시간)을 하나씩 막고(요청 0) year1을 다시 평가한다. 가장 크게 줄었을 때 남는 기본요금 절감 비율
  D6 평가 연도 부하만 0.99 · 1.01배로 바꾸고(예측 · 분위수 기준 다시 만듦) 얻은 year1 기본요금 절감
  violations  SoC 범위 밖, 역송, 방전 > 부하, 출력 초과 시간 수 (year1 + steady)

판정 (칸 = 공장 × 지속시간, 5% 고정. 금액은 만 원 단위로 반올림해 비교. judge_year1.py와 같음)
  1 해 없음      칸마다 M2 시드 중앙값 ≥ B0-y1 시드 최솟값. 9칸 모두 통과해야 한다
  2 피크 개선    A · C 칸 중 M1 시드 중앙값 > B0-y1 중앙값이고, 같은 시드끼리 3개 중 2개 이상(5개면 4개) 좋아진 칸
  3 한 시간 비의존  2를 통과한 칸에서, 좋아진 시드 모두 D5 ≥ 0.5, D6 −1% · +1% 기본요금 절감 > 0.
                   2와 3을 함께 통과한 칸이 하나 이상이어야 한다
  4 위반 0       모든 칸 · 시드의 violations = 0 (방식 B는 코드 구조와 테스트로 확인)
  5 같은 구조 규칙 이상  K1 · K2 · K4(이를 포함한 조합)만. 칸마다 M2 시드 중앙값 ≥ 규칙 M2. 9칸 모두
  M4 달성률(참고): 본전 설치비율 시드 중앙값을 마진 규칙 0, 완전정보 상한 1에 놓은 위치 (reference_lines.csv)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import median

import torch

from ess import economics as eco
from ess.dqn import DuelingQ
from ess.rules import margin_flags
from ess.tariff_engine import RATCHET_MONTHS
from run import ROOT, StageInputs, write_csv

PEAK = {"develop": {"A": "2013-07-18T14:00:00", "B": "2013-01-10T20:00:00", "C": "2013-08-05T17:00:00"}}
RULE_HOURS = (1, 2, 4)
RULE_POWER = 5
D5_TOP_LOAD_HOURS = 12
D6_MULTIPLIERS = (("minus1", 0.99), ("plus1", 1.01))
MIN_SAVING_WON = 1e4
_INPUTS = {}


# ---------------------------------------------------------------- 입력 다시 만들기
def options_of(candidate):
    c = candidate or {}
    return dict(reserve_level=c.get("soc_reserve_level"), reserve_rated=bool(c.get("soc_reserve_rated")),
                peak_lookahead=bool(c.get("peak_lookahead_hours")), lp_mpc=bool(c.get("lp_mpc")))


def structure_rule(options):
    if options["lp_mpc"]:
        return "LP_margin"
    if options["reserve_rated"]:
        return "S3_rated"
    if options["reserve_level"] is not None:
        return f"S3_r{options['reserve_level']:g}"
    return ""


def data_file(factory):
    return ROOT / "data" / f"factory_{factory}_hourly_kwh_v3.csv"


def stage_inputs(stage, cfg, factory, options, multiplier=1.0):
    """같은 프로세스 안에서 같은 입력은 한 번만 만든다 (설비 크기와 무관)."""
    key = (stage, factory, json.dumps(options, sort_keys=True), multiplier)
    if key not in _INPUTS:
        _INPUTS[key] = StageInputs(stage, cfg, data_file(factory), options, multiplier)
    return _INPUTS[key]


def build(stage, cfg, factory, options, multiplier=1.0):
    """(평가기, RL · 후보 환경)."""
    ev = stage_inputs(stage, cfg, factory, options, multiplier).evaluator(cfg)
    return ev, ev.rl_env


# ---------------------------------------------------------------- 규칙 정책 (run_policy의 함수 정책)
def margin_of(env):
    flags = getattr(env, "_judge_margin", None)
    if flags is None:
        flags = env._judge_margin = margin_flags(env)
    return flags


def s3_policy(reserve):
    """pilot_rules/rules_s2s3.py S3, 위험 시간대 = 계량 시간 전체."""
    def policy(env):
        charge_worth, discharge_worth = margin_of(env)[env.i]
        _, band, _ = env.tariffs[env.i]
        soc = env.energy / env.capacity
        ratchet = env.rows[env.i][0].month in RATCHET_MONTHS
        forecast = env.forecasts[env.i]
        if band == 0:
            return (0 if charge_worth or (ratchet and soc < reserve) else 2), None
        if not ratchet:
            return (4 if discharge_worth else 2), None
        if forecast > env.peak:
            return 5, None
        allowed = min(env.power, (soc - reserve) * env.capacity * env.eta)
        if discharge_worth and allowed > 1e-6:
            return 5, forecast - allowed          # 행동 5의 요청 = min(출력, 예측 − 목표) = allowed
        return 2, None
    return policy


def lp_margin_policy(env):
    """LP-MPC 환경(행동 5개)에서 차익만 마진 규칙으로 고른다. 피크 방어 · 예비는 LP가 맡는다."""
    charge_worth, discharge_worth = margin_of(env)[env.i]
    _, band, _ = env.tariffs[env.i]
    return ((0 if charge_worth else 2) if band == 0 else (4 if discharge_worth else 2)), None


# ---------------------------------------------------------------- 지표
def year1_demand(ev, env, policy, model):
    return ev.run("year1", policy, model, env=env).summary()["demand_saving_won"]


def d5(ev, env, policy, model, trace, original):
    if original <= MIN_SAVING_WON:
        return "", ""
    discharged = [t for t in trace if t["measured"] == 1 and t["discharge_kw"] > 1e-6]
    month_peak = {t["month"]: t["month_peak_kw"] for t in trace}
    candidates = {t["timestamp"] for t in discharged if t["load_kw"] > month_peak[t["month"]] - 1.0}
    candidates |= {t["timestamp"] for t in
                   sorted(discharged, key=lambda t: t["load_kw"], reverse=True)[:D5_TOP_LOAD_HOURS]}
    worst, worst_ts = original, ""
    for ts in sorted(candidates):
        env.blocked = frozenset({datetime.fromisoformat(ts)})
        try:
            value = year1_demand(ev, env, policy, model)
        finally:
            env.blocked = frozenset()
        if value < worst:
            worst, worst_ts = value, ts
    return worst_ts, round(worst / original, 4)


def violations(trace, env, cfg):
    low, high = cfg["soc_min"] - 1e-6, cfg["soc_max"] + 1e-6
    return sum(1 for t in trace if not low <= t["soc"] <= high or t["grid_kw"] < -1e-6
               or t["discharge_kw"] > t["load_kw"] + 1e-6
               or max(t["charge_kw"], t["discharge_kw"]) > env.power + 1e-6)


def defense_requests(trace):
    if trace and "lp_intervened" in trace[0]:
        return sum(1 for t in trace if t["lp_intervened"] == 1 and t["requested_kw"] < -1e-6)
    return sum(1 for t in trace if t["action"] == 5 and t["requested_kw"] < -1e-6)


def measure(ev, env, policy, model, cfg, stage, factory, rebuild):
    """rebuild(multiplier) → (평가기, 환경): D6용으로 부하를 바꿔 같은 정책 환경을 다시 만든다."""
    year1_env = ev.run("year1", policy, model, env=env)
    y1, y1_trace = year1_env.summary(), list(year1_env.history)
    steady_env = ev.run("steady", policy, model, env=env)
    st, st_trace = steady_env.summary(), list(steady_env.history)
    economics = eco.economics_by_basis(eco.size_from_run(env.power, env.capacity), y1, st,
                                       cfg["round_trip_efficiency"], basis="year1", cycle_life=cfg["cycle_life"],
                                       calendar_life=cfg["calendar_life_years"])
    peak_ts = PEAK.get(stage, {}).get(factory)
    at = next((t for t in y1_trace if t["timestamp"] == peak_ts), None)
    worst_ts, remaining = d5(ev, env, policy, model, y1_trace, y1["demand_saving_won"])
    d6 = {}
    if y1["demand_saving_won"] > MIN_SAVING_WON:
        for label, multiplier in D6_MULTIPLIERS:
            ev_m, env_m = rebuild(multiplier)
            d6[label] = round(year1_demand(ev_m, env_m, policy, model))
    return dict(
        m1_y1_demand_won=round(y1["demand_saving_won"]), m2_y1_net_won=round(y1["net_saving_won"]),
        breakeven_y1=round(economics["breakeven_ratio"], 4),
        m1_steady_demand_won=round(st["demand_saving_won"]), m3_steady_net_won=round(st["net_saving_won"]),
        energy_saving_y1_won=round(y1["energy_saving_won"]), degradation_y1_won=round(y1["degradation_won"]),
        discharge_y1_kwh=round(y1["discharge_kwh"], 1),
        d1_soc_at_peak_y1="" if at is None else round(float(at["soc_before"]), 3),
        d1_discharge_kw_y1="" if at is None else round(float(at["discharge_kw"]), 1),
        d1_action_y1="" if at is None else at["action"],
        d2_defense_requests_y1=defense_requests(y1_trace),
        d5_worst_ts_y1=worst_ts, d5_remaining_ratio_y1=remaining,
        d6_minus1_y1_demand_won=d6.get("minus1", ""), d6_plus1_y1_demand_won=d6.get("plus1", ""),
        violations=violations(y1_trace, env, cfg) + violations(st_trace, env, cfg),
    )


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def measure_case(job):
    """실행 폴더의 한 칸: 후보 환경을 다시 만들고 마지막 모델(develop) 또는 최종 모델(final)을 평가한다."""
    case, variant = Path(job[0]), job[1]
    torch.set_num_threads(1)
    started = time.time()
    meta = json.loads((case / "settings.json").read_text(encoding="utf-8"))
    cfg, stage, factory = meta["config"], meta["stage"], meta["factory"]
    if hashlib.sha256(data_file(factory).read_bytes()).hexdigest() != meta["data_sha256"]:
        raise RuntimeError(f"{case}: data file differs from the run")
    options = options_of(meta.get("candidate"))
    inputs = stage_inputs(stage, cfg, factory, options)
    if json.dumps(inputs.forecaster.report, sort_keys=True) != json.dumps(meta["forecaster"], sort_keys=True):
        raise RuntimeError(f"{case}: forecaster differs from the run")
    ev, env = build(stage, cfg, factory, options)
    if (env.obs_dim, env.n_actions) != (meta["observation_size"], meta["action_count"]):
        raise RuntimeError(f"{case}: environment shape differs from the run")
    model = DuelingQ(env.obs_dim, env.n_actions)
    weights = case / ("last_model.pt" if stage == "develop" else "final_model.pt")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    row = dict(variant=variant, stage=stage, factory=factory, condition=case.name, seed=meta["seed"],
               structure_rule=structure_rule(options), run=str(case.parent))
    row.update(measure(ev, env, "rl", model, cfg, stage, factory,
                       lambda multiplier: build(stage, cfg, factory, options, multiplier)))
    # 실행 때 기록한 마지막 모델 결과와 같은지 확인한다 (환경 · 예측 · 모델이 같은지).
    recorded = case / ("last_validation_annual.csv" if stage == "develop" else "test_annual.csv")
    for r in read_csv(recorded):
        if r["policy"] == "rl":
            column = "m2_y1_net_won" if r["scenario"] == "year1" else "m3_steady_net_won"
            if abs(float(r["net_saving_won"]) - row[column]) > 1.0:
                raise RuntimeError(f"{case}: {r['scenario']} net {row[column]} != recorded {r['net_saving_won']}")
    row["seconds"] = round(time.time() - started)
    return row


def rule_case(job):
    factory, hours, rule = job
    torch.set_num_threads(1)
    started = time.time()
    base = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg = dict(base, factory=factory, power_fraction=RULE_POWER / 100, duration_hours=hours)
    off = options_of(None)
    if rule == "rule_margin":
        options, policy, reserve = off, "rule_margin", ""
    elif rule == "S3_rated":
        _, k2_env = build("develop", cfg, factory, dict(off, reserve_rated=True))
        reserve = round(k2_env.reserved_soc_floor(), 6)
        options, policy = off, s3_policy(reserve)
    elif rule.startswith("S3_r"):
        reserve = float(rule[len("S3_r"):])
        options, policy = off, s3_policy(reserve)
    elif rule == "LP_margin":
        options, policy, reserve = dict(off, lp_mpc=True), lp_margin_policy, ""
    else:
        raise ValueError(rule)
    # 규칙은 기본 환경에서, LP_margin만 LP-MPC 환경에서 운전한다.
    pick = (lambda ev, env: (ev, env)) if options["lp_mpc"] else (lambda ev, env: (ev, ev.target_env))
    ev, env = pick(*build("develop", cfg, factory, options))
    row = dict(variant=rule, stage="develop", factory=factory, condition=f"p{RULE_POWER:02d}_h{hours}", seed="",
               reserve_soc=reserve)
    row.update(measure(ev, env, policy, None, cfg, "develop", factory,
                       lambda multiplier: pick(*build("develop", cfg, factory, options, multiplier))))
    row["seconds"] = round(time.time() - started)
    return row


def run_jobs(function, jobs, workers):
    if workers <= 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(function, jobs):
            print({k: row[k] for k in ("variant", "factory", "condition", "seed", "m1_y1_demand_won",
                                       "m2_y1_net_won", "d5_remaining_ratio_y1", "seconds")}, flush=True)
            rows.append(row)
        return rows


# ---------------------------------------------------------------- 판정
def man(x):
    return round(float(x) / 1e4)


def improved_needed(n):
    return {3: 2, 5: 4}.get(n, math.ceil(2 * n / 3))


def judge_cell(rows, base, rule, reference):
    """한 후보 · 한 칸. rows · base: {시드: 지표 행}."""
    seeds = sorted(rows)
    if sorted(base) != seeds:
        raise RuntimeError(f"seeds differ from the baseline: {seeds} vs {sorted(base)}")
    m1, m2 = [man(rows[s]["m1_y1_demand_won"]) for s in seeds], [man(rows[s]["m2_y1_net_won"]) for s in seeds]
    b1, b2 = [man(base[s]["m1_y1_demand_won"]) for s in seeds], [man(base[s]["m2_y1_net_won"]) for s in seeds]
    improved = [s for s, a, b in zip(seeds, m1, b1) if a > b]
    c1 = median(m2) >= min(b2)
    c2 = median(m1) > median(b1) and len(improved) >= improved_needed(len(seeds))
    number = lambda x: None if x in ("", None) else float(x)
    d5s = [number(rows[s]["d5_remaining_ratio_y1"]) for s in improved]
    d6s = [(number(rows[s]["d6_minus1_y1_demand_won"]), number(rows[s]["d6_plus1_y1_demand_won"])) for s in improved]
    robust = bool(improved) and all(x is not None and x >= 0.5 for x in d5s) and all(
        a is not None and b is not None and man(a) > 0 and man(b) > 0 for a, b in d6s)
    c3 = robust if c2 else ""
    c4 = all(int(rows[s]["violations"]) == 0 for s in seeds)
    c5 = "" if rule is None else median(m2) >= man(rule["m2_y1_net_won"])
    breakevens = [float(rows[s]["breakeven_y1"]) for s in seeds]
    attainment = ""
    if reference is not None:
        low, high = float(reference["margin_breakeven"]), float(reference["upper_breakeven"])
        attainment = round((median(breakevens) - low) / (high - low), 4) if high > low else ""
    joined = lambda xs: " / ".join("" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x)) for x in xs)
    return dict(
        m2_y1_man=joined(m2), base_m2_y1_man=joined(b2), m1_y1_man=joined(m1), base_m1_y1_man=joined(b1),
        m2_median=median(m2), base_m2_min=min(b2), m1_median=median(m1), base_m1_median=median(b1),
        improved_seeds=" ".join(map(str, improved)), d5_improved=joined(d5s),
        d6_improved=" / ".join(f"{man(a)},{man(b)}" for a, b in d6s if a is not None and b is not None),
        rule_m2_y1_man="" if rule is None else man(rule["m2_y1_net_won"]),
        rule_m1_y1_man="" if rule is None else man(rule["m1_y1_demand_won"]),
        breakeven_y1_median=round(median(breakevens), 4), m4_attainment=attainment,
        d1_soc_at_peak=joined([rows[s]["d1_soc_at_peak_y1"] for s in seeds]),
        d2_defense_requests=joined([rows[s]["d2_defense_requests_y1"] for s in seeds]),
        m3_steady_man=joined([man(rows[s]["m3_steady_net_won"]) for s in seeds]),
        c1_no_harm=c1, c2_peak=c2, c3_robust=c3, c4_no_violation=c4, c5_vs_rule=c5,
    )


def judge(metric_files, rule_file, reference_file, baseline, output_dir):
    rows = [r for path in metric_files for r in read_csv(path)]
    cells = {}
    for r in rows:
        cells.setdefault(r["variant"], {}).setdefault((r["factory"], r["condition"]), {})[int(r["seed"])] = r
    if baseline not in cells:
        raise RuntimeError(f"baseline {baseline} missing from the metric files")
    rules = {(r["variant"], r["factory"], r["condition"]): r for r in read_csv(rule_file)} if rule_file else {}
    reference = ({(r["factory"], r["condition"]): r for r in read_csv(reference_file)}
                 if reference_file else {})
    base_cells = cells[baseline]
    cell_rows, summary_rows = [], []
    for variant in sorted(v for v in cells if v != baseline):
        judged = []
        for (factory, condition), by_seed in sorted(cells[variant].items()):
            rule_name = next(iter(by_seed.values()))["structure_rule"]
            rule = None
            if rule_name:
                rule = rules.get((rule_name, factory, condition))
                if rule is None:
                    raise RuntimeError(f"rule {rule_name} {factory} {condition} missing")
            row = dict(variant=variant, factory=factory, condition=condition, structure_rule=rule_name,
                       **judge_cell(by_seed, base_cells[(factory, condition)], rule,
                                    reference.get((factory, condition))))
            judged.append(row)
        cell_rows += judged
        complete = len(judged) == len(base_cells)
        peak_cells = [r for r in judged if r["factory"] in ("A", "C") and r["c2_peak"]]
        robust_cells = [r for r in peak_cells if r["c3_robust"] is True]
        structural = any(r["structure_rule"] for r in judged)
        c1 = complete and all(r["c1_no_harm"] for r in judged)
        c23 = bool(robust_cells)
        c4 = all(r["c4_no_violation"] for r in judged)
        c5 = (complete and all(r["c5_vs_rule"] for r in judged)) if structural else ""
        cell_names = lambda rs: " ".join(f"{r['factory']}{r['condition'][-2:]}" for r in rs)
        summary_rows.append(dict(
            variant=variant, cells=len(judged), complete=complete,
            c1_no_harm=c1, c1_failed=cell_names([r for r in judged if not r["c1_no_harm"]]),
            c2_peak_cells=cell_names(peak_cells), c3_robust_cells=cell_names(robust_cells), c2_c3=c23,
            c4_no_violation=c4, c5_vs_rule=c5,
            c5_failed="" if not structural else cell_names([r for r in judged if not r["c5_vs_rule"]]),
            passed=bool(c1 and c23 and c4 and c5 is not False),
        ))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "judge_cells.csv", cell_rows)
    write_csv(output_dir / "judge_summary.csv", summary_rows)
    for r in summary_rows:
        print(r)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure", help="Re-evaluate run folders (develop_<F>_s<seed>) cell by cell")
    m.add_argument("runs", type=Path, nargs="+")
    m.add_argument("--variant", required=True, help="Label, e.g. B0-y1, K1")
    m.add_argument("--output", type=Path, required=True)
    m.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("rules", help="Same-structure rules and the margin rule (develop, 5%%, 1/2/4h)")
    r.add_argument("--factory", nargs="+", default=["A", "B", "C"], choices=("A", "B", "C"))
    r.add_argument("--rule", nargs="+", default=["rule_margin", "S3_r0.5", "S3_rated", "LP_margin"])
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--workers", type=int, default=8)
    j = sub.add_parser("judge", help="Apply pass criteria 1-5 against the baseline")
    j.add_argument("--metrics", type=Path, nargs="+", required=True)
    j.add_argument("--rules", type=Path)
    j.add_argument("--reference", type=Path, default=ROOT / "outputs" / "1203_b0_y1" / "reference_lines.csv")
    j.add_argument("--baseline", default="B0-y1")
    j.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "measure":
        jobs = [(str(case), args.variant) for run in args.runs for case in sorted(run.iterdir())
                if case.is_dir() and (case / "settings.json").exists()]
        rows = run_jobs(measure_case, jobs, args.workers)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, rows)
    elif args.command == "rules":
        jobs = [(f, h, rule) for f in args.factory for h in RULE_HOURS for rule in args.rule]
        rows = run_jobs(rule_case, jobs, args.workers)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, rows)
    else:
        judge(args.metrics, args.rules, args.reference, args.baseline, args.output_dir)


if __name__ == "__main__":
    main()
