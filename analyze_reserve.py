"""성수기 비상 예비 잔량(SoC Reserve) 마스킹 효과 분석 및 피크 방어 실패 원인 진단·시각화 도구.

실행 예시:
  python analyze_reserve.py outputs/annual_B_reserve50_...
  python analyze_reserve.py outputs/annual_B_reserve50_... --no-plots
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from tariff_engine import RATCHET_MONTHS

CAUSE_LABELS = (
    "방어 성공",
    "출력 한계(정격 초과)",
    "차익거래 조기 고갈",
    "연속 피크 잔량 소진",
    "사전 충전 부족",
    "예측 과소(기습 피크)",
    "정책 미선택(행동 5 미사용)",
    "기타(복합 요인)",
)
BREACH_CAUSES = tuple(c for c in CAUSE_LABELS if c != "방어 성공")
CAUSE_COLORS = {
    "출력 한계(정격 초과)": "#7f8c8d",
    "차익거래 조기 고갈": "#e74c3c",
    "연속 피크 잔량 소진": "#e67e22",
    "사전 충전 부족": "#f1c40f",
    "예측 과소(기습 피크)": "#9b59b6",
    "정책 미선택(행동 5 미사용)": "#3498db",
    "기타(복합 요인)": "#95a5a6",
}
ACTION_LABELS = (
    "0: +100%\n충전",
    "1: +50%\n충전",
    "2: 대기",
    "3: -50%\n방전",
    "4: -100%\n방전",
    "5: 피크\n방어",
)
POLICY_DISPLAY = {
    "original": "원래 운영",
    "rule_tou": "TOU 규칙",
    "rule_percentile": "분위수 규칙",
    "rl_baseline": "기존 RL (예비 잠금 없음)",
    "rl_reserve": "제안 RL (SoC Reserve 마스킹)",
    "rl": "RL",
}


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _f(val, default=0.0) -> float:
    if val is None or val == "":
        return float(default)
    return float(val)


def _i(val, default=0) -> int:
    if val is None or val == "":
        return int(default)
    return int(round(float(val)))


def classify_breach_event(
    *,
    load_kw: float,
    grid_kw: float,
    forecast_kw: float,
    billing_peak_before_kw: float,
    action: int,
    requested_kw: float,
    discharge_kw: float,
    soc_before: float,
    power_kw: float,
    capacity_kwh: float,
    eta: float,
    soc_min: float,
    soc_reserve: float,
    prior_day_arb_discharge_kwh: float,
    prior_day_peak_defense_kwh: float,
    threat_kw: float | None = None,
) -> dict:
    """피크 위협/돌파 시간대의 방어 성공 여부 및 7대 실패 원인 플래그·주원인을 판정한다."""
    threat = max(0.0, load_kw - billing_peak_before_kw) if threat_kw is None else float(threat_kw)
    avail_discharge_kw = max(0.0, (soc_before - soc_min) * capacity_kwh * eta)
    needed_kw = min(power_kw, threat)
    breach_kw = max(0.0, grid_kw - billing_peak_before_kw)

    flag_power_cap = threat > power_kw + 1e-6
    flag_soc_shortage = avail_discharge_kw < needed_kw - 1e-6
    flag_arb_depletion = (
        flag_soc_shortage
        and prior_day_arb_discharge_kwh > 1e-6
        and (
            soc_before < soc_reserve - 1e-6
            or avail_discharge_kw + prior_day_arb_discharge_kwh >= needed_kw - 1e-6
        )
    )
    flag_consecutive_peak_depletion = (
        flag_soc_shortage
        and prior_day_peak_defense_kwh > 1e-6
        and not flag_arb_depletion
    )
    flag_insufficient_precharge = (
        flag_soc_shortage
        and not flag_arb_depletion
        and not flag_consecutive_peak_depletion
    )
    flag_forecast_underpredict = (
        int(action) == 5
        and abs(requested_kw) < needed_kw - 1e-6
        and forecast_kw < load_kw - 1e-6
    )
    flag_policy_no_defense = (
        int(action) != 5
        and discharge_kw < min(needed_kw, avail_discharge_kw) - 1e-6
    )

    if breach_kw <= 1e-6:
        outcome = "defended_full"
        primary_cause = "방어 성공"
    elif discharge_kw >= power_kw - 1e-6 and flag_power_cap:
        outcome = "breach_partial_max_power"
        primary_cause = "출력 한계(정격 초과)"
    elif flag_arb_depletion:
        outcome = "breach"
        primary_cause = "차익거래 조기 고갈"
    elif flag_consecutive_peak_depletion:
        outcome = "breach"
        primary_cause = "연속 피크 잔량 소진"
    elif flag_insufficient_precharge:
        outcome = "breach"
        primary_cause = "사전 충전 부족"
    elif flag_forecast_underpredict:
        outcome = "breach"
        primary_cause = "예측 과소(기습 피크)"
    elif flag_policy_no_defense:
        outcome = "breach"
        primary_cause = "정책 미선택(행동 5 미사용)"
    else:
        outcome = "breach"
        primary_cause = "기타(복합 요인)"

    return dict(
        threat_kw=threat,
        avail_discharge_kw=avail_discharge_kw,
        needed_kw=needed_kw,
        breach_kw=breach_kw,
        outcome=outcome,
        primary_cause=primary_cause,
        flag_power_cap=int(flag_power_cap),
        flag_soc_shortage=int(flag_soc_shortage),
        flag_arb_depletion=int(flag_arb_depletion),
        flag_consecutive_peak_depletion=int(flag_consecutive_peak_depletion),
        flag_insufficient_precharge=int(flag_insufficient_precharge),
        flag_forecast_underpredict=int(flag_forecast_underpredict),
        flag_policy_no_defense=int(flag_policy_no_defense),
    )


def _discover_cases(run_dir: Path) -> list[Path]:
    cases = sorted(
        p for p in run_dir.iterdir()
        if p.is_dir() and (p / "validation_hourly.csv").exists() and (p / "settings.json").exists()
    )
    if not cases:
        raise SystemExit(f"No completed condition directories found in {run_dir}")
    return cases


def _analyze_condition(case_dir: Path) -> dict:
    settings = json.loads((case_dir / "settings.json").read_text(encoding="utf-8"))
    cfg = settings["config"]
    power_kw = float(settings["power_kw"])
    capacity_kwh = float(settings["capacity_kwh"])
    eta = math.sqrt(float(cfg["round_trip_efficiency"]))
    soc_min = float(cfg["soc_min"])
    soc_reserve = float(cfg.get("soc_reserve", soc_min))

    annual_rows = _read_csv(case_dir / "validation_annual.csv")
    monthly_rows = _read_csv(case_dir / "validation_monthly.csv")
    hourly_rows = _read_csv(case_dir / "validation_hourly.csv")

    by_policy_annual = {r["policy"]: r for r in annual_rows}
    policies = [r["policy"] for r in annual_rows if r["policy"] != "original"]

    hourly_by_policy: dict[str, list[dict]] = defaultdict(list)
    for row in hourly_rows:
        hourly_by_policy[row["policy"]].append(row)
    for pol in hourly_by_policy:
        hourly_by_policy[pol].sort(key=lambda r: r["timestamp"])

    events: list[dict] = []
    hourly_stats_by_policy: dict[str, dict] = {}
    ratchet_threat_socs: dict[str, list[float]] = {}
    ratchet_action_counts: dict[str, list[int]] = {}

    for pol in policies:
        rows = hourly_by_policy.get(pol, [])
        threat_socs = []
        ratchet_threats = []
        action_counts = [0] * 6
        ratchet_metered_hours = 0
        ratchet_below_reserve_hours = 0
        breach_kws = []

        current_day = None
        prior_arb_kwh = 0.0
        prior_peak_def_kwh = 0.0
        prior_charge_kwh = 0.0
        day_start_soc = None

        for row in rows:
            ts = row["timestamp"]
            day = ts[:10]
            if day != current_day:
                current_day = day
                prior_arb_kwh = 0.0
                prior_peak_def_kwh = 0.0
                prior_charge_kwh = 0.0
                day_start_soc = None

            measured = _i(row.get("measured", 0))
            is_ratchet = _i(row.get("is_ratchet_month"), 1 if _i(row.get("month")) in RATCHET_MONTHS else 0)
            action = _i(row["action"])
            soc_before = _f(row["soc_before"])
            load_kw = _f(row["load_kw"])
            grid_kw = _f(row["grid_kw"])
            forecast_kw = _f(row["forecast_kw"])
            requested_kw = _f(row["requested_kw"])
            charge_kw = _f(row["charge_kw"])
            discharge_kw = _f(row["discharge_kw"])
            threat_kw = _f(row.get("threat_kw"))
            peak_breach = _i(row.get("peak_breach"))
            billing_before = _f(row.get("billing_peak_before_kw"))
            billing_after = _f(row.get("billing_peak_kw"))

            if measured == 1 and day_start_soc is None:
                day_start_soc = soc_before
            if is_ratchet == 1 and measured == 1:
                ratchet_metered_hours += 1
                if 0 <= action < 6:
                    action_counts[action] += 1
                if soc_before < soc_reserve - 1e-6:
                    ratchet_below_reserve_hours += 1

            if threat_kw > 1e-8:
                threat_socs.append(soc_before)
                if is_ratchet == 1:
                    ratchet_threats.append(soc_before)

            if threat_kw > 1e-8 or peak_breach == 1:
                diag = classify_breach_event(
                    load_kw=load_kw,
                    grid_kw=grid_kw,
                    forecast_kw=forecast_kw,
                    billing_peak_before_kw=billing_before,
                    action=action,
                    requested_kw=requested_kw,
                    discharge_kw=discharge_kw,
                    soc_before=soc_before,
                    power_kw=power_kw,
                    capacity_kwh=capacity_kwh,
                    eta=eta,
                    soc_min=soc_min,
                    soc_reserve=soc_reserve,
                    prior_day_arb_discharge_kwh=prior_arb_kwh,
                    prior_day_peak_defense_kwh=prior_peak_def_kwh,
                    threat_kw=threat_kw,
                )
                if diag["breach_kw"] > 1e-6:
                    breach_kws.append(diag["breach_kw"])
                events.append(dict(
                    condition=case_dir.name,
                    policy=pol,
                    timestamp=ts,
                    month=_i(row["month"]),
                    is_ratchet_month=is_ratchet,
                    band=_i(row.get("band", measured)),
                    load_kw=round(load_kw, 4),
                    forecast_kw=round(forecast_kw, 4),
                    grid_kw=round(grid_kw, 4),
                    billing_peak_before_kw=round(billing_before, 4),
                    billing_peak_after_kw=round(billing_after, 4),
                    threat_kw=round(diag["threat_kw"], 4),
                    breach_kw=round(diag["breach_kw"], 4),
                    demand_won=round(_f(row.get("demand_won")), 2),
                    action=action,
                    requested_kw=round(requested_kw, 4),
                    charge_kw=round(charge_kw, 4),
                    discharge_kw=round(discharge_kw, 4),
                    soc_before=round(soc_before, 6),
                    soc_after=round(_f(row["soc"]), 6),
                    avail_discharge_kw=round(diag["avail_discharge_kw"], 4),
                    needed_kw=round(diag["needed_kw"], 4),
                    reserve_active=_i(row.get("reserve_active", 0)),
                    reserve_masked=_i(row.get("reserve_masked", 0)),
                    used_reserve_zone=_i(row.get("used_reserve_zone", 0)),
                    reserve_discharge_kwh=round(_f(row.get("reserve_discharge_kwh", 0.0)), 4),
                    day_start_soc=round(soc_before if day_start_soc is None else day_start_soc, 6),
                    prior_day_charge_kwh=round(prior_charge_kwh, 4),
                    prior_day_arb_discharge_kwh=round(prior_arb_kwh, 4),
                    prior_day_peak_defense_kwh=round(prior_peak_def_kwh, 4),
                    outcome=diag["outcome"],
                    primary_cause=diag["primary_cause"],
                    flag_power_cap=diag["flag_power_cap"],
                    flag_soc_shortage=diag["flag_soc_shortage"],
                    flag_arb_depletion=diag["flag_arb_depletion"],
                    flag_consecutive_peak_depletion=diag["flag_consecutive_peak_depletion"],
                    flag_insufficient_precharge=diag["flag_insufficient_precharge"],
                    flag_forecast_underpredict=diag["flag_forecast_underpredict"],
                    flag_policy_no_defense=diag["flag_policy_no_defense"],
                ))

            # 당일 누적량은 현재 시간(t) 분류가 끝난 뒤 반영한다.
            if action in (3, 4):
                prior_arb_kwh += discharge_kw
            elif action == 5:
                prior_peak_def_kwh += discharge_kw
            if action in (0, 1):
                prior_charge_kwh += charge_kw

        ratchet_threat_socs[pol] = ratchet_threats
        ratchet_action_counts[pol] = action_counts
        hourly_stats_by_policy[pol] = dict(
            total_breach_kw=sum(breach_kws),
            max_single_breach_kw=max(breach_kws, default=0.0),
            mean_threat_soc=float(np.mean(threat_socs)) if threat_socs else None,
            min_threat_soc=float(np.min(threat_socs)) if threat_socs else None,
            ratchet_metered_hours=ratchet_metered_hours,
            ratchet_below_reserve_hours=ratchet_below_reserve_hours,
        )

    base_ann = by_policy_annual.get("rl_baseline")
    comparison_rows = []
    for pol in policies:
        ann = by_policy_annual[pol]
        hs = hourly_stats_by_policy[pol]
        threat_h = _i(ann.get("peak_threat_hours", 0))
        defended_h = _i(ann.get("peak_defended_hours", 0))
        breach_h = _i(ann.get("peak_breach_hours", 0))
        defense_rate = (100.0 * defended_h / threat_h) if threat_h > 0 else 100.0
        rm_h = hs["ratchet_metered_hours"]
        below_h = hs["ratchet_below_reserve_hours"]
        below_pct = (100.0 * below_h / rm_h) if rm_h > 0 else 0.0

        comparison_rows.append(dict(
            condition=case_dir.name,
            power_percent=_i(cfg["power_fraction"] * 100),
            duration_hours=_f(cfg["duration_hours"]),
            power_kw=round(power_kw, 2),
            capacity_kwh=round(capacity_kwh, 2),
            policy=pol,
            net_saving_won=round(_f(ann["net_saving_won"]), 2),
            bill_saving_won=round(_f(ann["bill_saving_won"]), 2),
            demand_saving_won=round(_f(ann["demand_saving_won"]), 2),
            energy_saving_won=round(_f(ann["energy_saving_won"]), 2),
            degradation_won=round(_f(ann["degradation_won"]), 2),
            settlement_won=round(_f(ann["settlement_won"]), 2),
            delta_net_vs_baseline_won=round(_f(ann["net_saving_won"]) - _f(base_ann["net_saving_won"]), 2) if base_ann else "",
            delta_demand_vs_baseline_won=round(_f(ann["demand_saving_won"]) - _f(base_ann["demand_saving_won"]), 2) if base_ann else "",
            delta_energy_vs_baseline_won=round(_f(ann["energy_saving_won"]) - _f(base_ann["energy_saving_won"]), 2) if base_ann else "",
            delta_degr_vs_baseline_won=round(_f(ann["degradation_won"]) - _f(base_ann["degradation_won"]), 2) if base_ann else "",
            max_month_peak_kw=round(_f(ann["max_month_peak_kw"]), 2),
            max_billing_peak_kw=round(_f(ann["max_billing_peak_kw"]), 2),
            sum_billing_peak_kw=round(_f(ann["sum_billing_peak_kw"]), 2),
            ratchet_months_max_peak_kw=round(_f(ann["ratchet_months_max_peak_kw"]), 2),
            peak_threat_hours=threat_h,
            peak_defended_hours=defended_h,
            peak_breach_hours=breach_h,
            defense_rate_pct=round(defense_rate, 2),
            total_breach_kw=round(hs["total_breach_kw"], 2),
            max_single_breach_kw=round(hs["max_single_breach_kw"], 2),
            mean_threat_soc=round(hs["mean_threat_soc"], 4) if hs["mean_threat_soc"] is not None else "",
            min_threat_soc=round(hs["min_threat_soc"], 4) if hs["min_threat_soc"] is not None else "",
            ratchet_metered_hours=rm_h,
            ratchet_below_reserve_hours=below_h,
            ratchet_below_reserve_pct=round(below_pct, 2),
            reserve_masked_hours=_i(ann.get("reserve_masked_hours", 0)),
            reserve_clamped_hours=_i(ann.get("reserve_clamped_hours", 0)),
            reserve_clamped_kwh=round(_f(ann.get("reserve_clamped_kwh", 0.0)), 2),
            action5_hours=_i(ann.get("action5_hours", 0)),
            action5_discharge_kwh=round(_f(ann.get("action5_discharge_kwh", 0.0)), 2),
            reserve_zone_defense_hours=_i(ann.get("reserve_zone_defense_hours", 0)),
            reserve_zone_discharge_kwh=round(_f(ann.get("reserve_zone_discharge_kwh", 0.0)), 2),
            charge_kwh=round(_f(ann["charge_kwh"]), 2),
            discharge_kwh=round(_f(ann["discharge_kwh"]), 2),
        ))

    monthly_comp_rows = []
    for row in monthly_rows:
        month = _i(row["month"])
        base_mp = _f(row["base_month_peak_kw"])
        mp = _f(row["month_peak_kw"])
        base_bp = _f(row["base_billing_peak_kw"])
        bp = _f(row["billing_peak_kw"])
        monthly_comp_rows.append(dict(
            condition=case_dir.name,
            policy=row["policy"],
            month=month,
            is_ratchet_month=int(month in RATCHET_MONTHS),
            base_month_peak_kw=round(base_mp, 2),
            month_peak_kw=round(mp, 2),
            peak_reduction_kw=round(base_mp - mp, 2),
            base_billing_peak_kw=round(base_bp, 2),
            billing_peak_kw=round(bp, 2),
            billing_peak_reduction_kw=round(base_bp - bp, 2),
            bill_saving_won=round(_f(row["bill_saving_won"]), 2),
            net_saving_won=round(_f(row["net_saving_won"]), 2),
            demand_saving_won=round(_f(row["demand_saving_won"]), 2),
            energy_saving_won=round(_f(row["energy_saving_won"]), 2),
            degradation_won=round(_f(row["degradation_won"]), 2),
            peak_threat_hours=_i(row.get("peak_threat_hours", 0)),
            peak_defended_hours=_i(row.get("peak_defended_hours", 0)),
            peak_breach_hours=_i(row.get("peak_breach_hours", 0)),
            reserve_masked_hours=_i(row.get("reserve_masked_hours", 0)),
            reserve_clamped_hours=_i(row.get("reserve_clamped_hours", 0)),
            reserve_zone_defense_hours=_i(row.get("reserve_zone_defense_hours", 0)),
            reserve_zone_discharge_kwh=round(_f(row.get("reserve_zone_discharge_kwh", 0.0)), 2),
            final_soc=row["final_soc"],
        ))

    return dict(
        condition=case_dir.name,
        case_dir=case_dir,
        settings=settings,
        soc_reserve=soc_reserve,
        soc_min=soc_min,
        policies=policies,
        comparison_rows=comparison_rows,
        monthly_rows=monthly_comp_rows,
        events=events,
        hourly_by_policy=hourly_by_policy,
        ratchet_threat_socs=ratchet_threat_socs,
        ratchet_action_counts=ratchet_action_counts,
    )


def _aggregate_failure_causes(events: list[dict], case_results: list[dict]) -> list[dict]:
    summary_rows = []
    by_cond_pol_cause: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    by_pol_cause: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for ev in events:
        by_cond_pol_cause[(ev["condition"], ev["policy"], ev["primary_cause"])].append(ev)
        by_pol_cause[(ev["policy"], ev["primary_cause"])].append(ev)

    def _make_group_rows(cond_label: str, pol: str, source_map: dict, is_all: bool):
        total_breach_h = sum(
            sum(1 for e in (source_map[(pol, c)] if is_all else source_map[(cond_label, pol, c)]) if e["breach_kw"] > 1e-6)
            for c in BREACH_CAUSES
        )
        total_breach_kw = sum(
            sum(e["breach_kw"] for e in (source_map[(pol, c)] if is_all else source_map[(cond_label, pol, c)]) if e["breach_kw"] > 1e-6)
            for c in BREACH_CAUSES
        )
        for cause in CAUSE_LABELS:
            grp = source_map[(pol, cause)] if is_all else source_map[(cond_label, pol, cause)]
            ev_h = len(grp)
            br_kws = [e["breach_kw"] for e in grp if e["breach_kw"] > 1e-6]
            br_h = len(br_kws)
            br_kw = sum(br_kws)
            max_kw = max(br_kws, default=0.0)
            share_h = (100.0 * br_h / total_breach_h) if (cause != "방어 성공" and total_breach_h > 0) else 0.0
            share_kw = (100.0 * br_kw / total_breach_kw) if (cause != "방어 성공" and total_breach_kw > 0) else 0.0
            summary_rows.append(dict(
                condition=cond_label,
                policy=pol,
                primary_cause=cause,
                event_hours=ev_h,
                breach_hours=br_h,
                total_breach_kw=round(br_kw, 2),
                max_breach_kw=round(max_kw, 2),
                share_of_breach_hours_pct=round(share_h, 2),
                share_of_breach_kw_pct=round(share_kw, 2),
            ))

    for cr in case_results:
        for pol in cr["policies"]:
            _make_group_rows(cr["condition"], pol, by_cond_pol_cause, is_all=False)

    all_policies = []
    for cr in case_results:
        for pol in cr["policies"]:
            if pol not in all_policies:
                all_policies.append(pol)
    for pol in all_policies:
        _make_group_rows("ALL", pol, by_pol_cause, is_all=True)

    return summary_rows


def _pick_representative_condition(case_results: list[dict]) -> dict:
    for cr in case_results:
        if cr["condition"] == "p05_h2":
            return cr
    best = case_results[0]
    best_score = -1.0
    for cr in case_results:
        by_pol = {r["policy"]: r for r in cr["comparison_rows"]}
        if "rl_reserve" in by_pol and "rl_baseline" in by_pol:
            score = abs(by_pol["rl_reserve"]["net_saving_won"] - by_pol["rl_baseline"]["net_saving_won"])
        elif "rl_reserve" in by_pol:
            score = abs(by_pol["rl_reserve"]["net_saving_won"])
        else:
            score = 0.0
        if score > best_score:
            best_score = score
            best = cr
    return best


def _select_top_peak_days(case_result: dict, top_n: int = 3) -> list[dict]:
    """방어 실패/위협 강도와 계량 부하 기준으로 대표 조건의 핵심 피크일 Top-N을 자동 추출한다."""
    hourly_by_pol = case_result["hourly_by_policy"]
    events_by_pol_day: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for ev in case_result["events"]:
        if ev["condition"] == case_result["condition"]:
            events_by_pol_day[(ev["policy"], ev["timestamp"][:10])].append(ev)

    ref_pol = "rl_baseline" if "rl_baseline" in hourly_by_pol else "rl_reserve"
    ref_rows = hourly_by_pol.get(ref_pol, [])
    by_day: dict[str, list[dict]] = defaultdict(list)
    for r in ref_rows:
        by_day[r["timestamp"][:10]].append(r)

    scored_days = []
    for day, rows in by_day.items():
        metered_loads = [_f(r["load_kw"]) for r in rows if _i(r["measured"]) == 1]
        max_metered_load = max(metered_loads, default=0.0)
        max_threat = max((_f(r.get("threat_kw")) for r in rows), default=0.0)

        rl_breach_max = 0.0
        rl_threat_max = max_threat
        for pol in ("rl_baseline", "rl_reserve"):
            for ev in events_by_pol_day.get((pol, day), []):
                rl_breach_max = max(rl_breach_max, ev["breach_kw"])
                rl_threat_max = max(rl_threat_max, ev["threat_kw"])
        # 피크 시간(원본 최대 계량 부하 시각) 추출
        peak_row = max((r for r in rows if _i(r["measured"]) == 1), key=lambda r: _f(r["load_kw"]), default=rows[0])
        scored_days.append(dict(
            day=day,
            score=(round(rl_breach_max, 3), round(rl_threat_max, 3), round(max_metered_load, 3)),
            max_metered_load=max_metered_load,
            peak_timestamp=peak_row["timestamp"],
        ))

    scored_days.sort(key=lambda d: d["score"], reverse=True)
    return scored_days[:top_n]


def _setup_matplotlib(run_dir: Path):
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplcache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    return plt


def _plot_fig1_savings_and_tradeoff(plt, comp_rows: list[dict], out_path: Path, has_baseline: bool):
    conditions = []
    for r in comp_rows:
        if r["condition"] not in conditions:
            conditions.append(r["condition"])
    by_cp = {(r["condition"], r["policy"]): r for r in comp_rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))
    x = np.arange(len(conditions))

    if has_baseline:
        pols = [("rule_tou", "TOU 규칙", "#7f8c8d"), ("rl_baseline", "기존 RL (예비 잠금 없음)", "#e67e22"),
                ("rl_reserve", "제안 RL (SoC Reserve)", "#2980b9")]
    else:
        pols = [("rule_tou", "TOU 규칙", "#7f8c8d"), ("rl_reserve", "제안 RL (SoC Reserve)", "#2980b9")]

    w = 0.78 / len(pols)
    all_vals = [by_cp[(c, pol)]["net_saving_won"] / 1e4 for pol, _, _ in pols for c in conditions if (c, pol) in by_cp]
    span1 = max(max(all_vals, default=0.0) - min(all_vals, default=0.0), 1.0)
    for idx, (pol, label, color) in enumerate(pols):
        vals = [by_cp[(c, pol)]["net_saving_won"] / 1e4 for c in conditions if (c, pol) in by_cp]
        bars = ax1.bar(x + (idx - (len(pols) - 1) / 2) * w, vals, width=w, label=label, color=color, alpha=0.92)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + (span1 * 0.02 if v >= 0 else -span1 * 0.02),
                     f"{v:,.0f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)

    ax1.axhline(0, color="#333333", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(conditions, rotation=20 if len(conditions) > 4 else 0)
    ax1.set_ylabel("연간 순절감액 (만원)")
    ax1.set_title("설비 조건별 연간 순절감 비교")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    if has_baseline:
        d_demand = np.array([(by_cp[(c, "rl_reserve")]["demand_saving_won"] - by_cp[(c, "rl_baseline")]["demand_saving_won"]) / 1e4 for c in conditions])
        d_energy = np.array([(by_cp[(c, "rl_reserve")]["energy_saving_won"] - by_cp[(c, "rl_baseline")]["energy_saving_won"]) / 1e4 for c in conditions])
        d_degr = np.array([(-(by_cp[(c, "rl_reserve")]["degradation_won"] - by_cp[(c, "rl_baseline")]["degradation_won"])
                            - (by_cp[(c, "rl_reserve")]["settlement_won"] - by_cp[(c, "rl_baseline")]["settlement_won"])) / 1e4 for c in conditions])
        d_net = d_demand + d_energy + d_degr
        components = [
            (d_demand, "Δ 기본요금 절감 (피크 방어 이득)", "#27ae60"),
            (d_energy, "Δ 전력량 요금 차익 (충방전 손익)", "#e74c3c"),
            (d_degr, "Δ 열화비·정산 절감", "#3498db"),
        ]
        pos_bottom = np.zeros(len(conditions))
        neg_bottom = np.zeros(len(conditions))
        for arr, label, color in components:
            pos = np.where(arr >= 0, arr, 0.0)
            neg = np.where(arr < 0, arr, 0.0)
            ax2.bar(x, pos, bottom=pos_bottom, width=0.52, color=color, alpha=0.85, label=label)
            ax2.bar(x, neg, bottom=neg_bottom, width=0.52, color=color, alpha=0.85)
            pos_bottom += pos
            neg_bottom += neg
        ax2.plot(x, d_net, "D-", color="#111111", markersize=6, linewidth=1.4, label="Δ 순절감 합계")
        span2 = max(abs(pos_bottom).max(), abs(neg_bottom).max(), 1.0)
        for xi, v in zip(x, d_net):
            ax2.text(xi, v + (span2 * 0.04 if v >= 0 else -span2 * 0.04),
                     f"{v:+,.0f}만", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, fontweight="bold")
        ax2.set_title("SoC Reserve 도입에 따른 손익 변화 분해 (제안 RL − 기존 RL)")
    else:
        b_dem = np.array([by_cp[(c, "rl_reserve")]["demand_saving_won"] / 1e4 for c in conditions])
        b_eng = np.array([by_cp[(c, "rl_reserve")]["energy_saving_won"] / 1e4 for c in conditions])
        b_deg = np.array([-(by_cp[(c, "rl_reserve")]["degradation_won"] + by_cp[(c, "rl_reserve")]["settlement_won"]) / 1e4 for c in conditions])
        b_net = b_dem + b_eng + b_deg
        ax2.bar(x, b_dem, width=0.52, color="#27ae60", alpha=0.85, label="기본요금 절감")
        ax2.bar(x, b_eng, bottom=np.maximum(0, b_dem), width=0.52, color="#2980b9", alpha=0.85, label="전력량 절감")
        ax2.bar(x, b_deg, width=0.52, color="#e74c3c", alpha=0.85, label="−(열화비 + 정산)")
        ax2.plot(x, b_net, "D-", color="#111111", markersize=6, label="순절감 합계")
        ax2.set_title("제안 RL 연간 순절감 요인 분해")

    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(conditions, rotation=20 if len(conditions) > 4 else 0)
    ax2.set_ylabel("금액 (만원)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.suptitle("비상 예비 잔량(SoC Reserve) 분리 마스킹 — 순절감 및 트레이드오프 분석", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_monthly_ratchet_peaks(plt, monthly_rows: list[dict], condition: str, out_path: Path, has_baseline: bool):
    sub = [r for r in monthly_rows if r["condition"] == condition]
    by_pm = {(r["policy"], r["month"]): r for r in sub}
    months = list(range(1, 13))
    orig_mp = [by_pm[("original", m)]["month_peak_kw"] for m in months]
    orig_bp = [by_pm[("original", m)]["billing_peak_kw"] for m in months]
    res_mp = [by_pm[("rl_reserve", m)]["month_peak_kw"] for m in months]
    res_bp = [by_pm[("rl_reserve", m)]["billing_peak_kw"] for m in months]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.6), sharex=True)
    for ax in (ax1, ax2):
        for rm in RATCHET_MONTHS:
            ax.axvspan(rm - 0.42, rm + 0.42, color="#f39c12", alpha=0.13, label="성수기(래칫 결정월)" if (ax is ax1 and rm == RATCHET_MONTHS[0]) else None)

    ax1.plot(months, orig_mp, "o--", color="#7f8c8d", linewidth=1.6, label="원래 운영 (Original)")
    if has_baseline and ("rl_baseline", 1) in by_pm:
        base_mp = [by_pm[("rl_baseline", m)]["month_peak_kw"] for m in months]
        ax1.plot(months, base_mp, "s-", color="#e67e22", linewidth=1.9, label="기존 RL (예비 잠금 없음)")
    ax1.plot(months, res_mp, "^-", color="#2980b9", linewidth=2.2, label="제안 RL (SoC Reserve)")
    ax1.set_ylabel("당월 계량 최대수요 (kW)")
    ax1.set_title(f"[{condition}] 월별 당월 계량 최대수요 (음영 = 래칫 결정 성수기 1·2·7·8·9·12월)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.plot(months, orig_bp, "o--", color="#7f8c8d", linewidth=1.6, label="원래 운영 요금적용전력")
    if has_baseline and ("rl_baseline", 1) in by_pm:
        base_bp = [by_pm[("rl_baseline", m)]["billing_peak_kw"] for m in months]
        ax2.plot(months, base_bp, "s-", color="#e67e22", linewidth=1.9, label="기존 RL 요금적용전력")
        ax2.fill_between(months, res_bp, base_bp, where=np.array(base_bp) >= np.array(res_bp),
                         color="#27ae60", alpha=0.16, label="기존 RL 대비 요금적용전력 감축폭")
    else:
        ax2.fill_between(months, res_bp, orig_bp, where=np.array(orig_bp) >= np.array(res_bp),
                         color="#27ae60", alpha=0.16, label="원래 운영 대비 요금적용전력 감축폭")
    ax2.plot(months, res_bp, "^-", color="#2980b9", linewidth=2.2, label="제안 RL 요금적용전력")
    ax2.set_xticks(months)
    ax2.set_xticklabels([f"{m}월{'*' if m in RATCHET_MONTHS else ''}" for m in months])
    ax2.set_ylabel("요금적용전력 (kW)")
    ax2.set_title(f"[{condition}] 월별 요금적용전력(래칫 이월 반영) 궤적")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig3_failure_causes(plt, failure_rows: list[dict], out_path: Path, has_baseline: bool):
    all_rows = {(r["policy"], r["primary_cause"]): r for r in failure_rows if r["condition"] == "ALL"}
    causes = list(BREACH_CAUSES)
    y = np.arange(len(causes))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), sharey=True)
    if has_baseline:
        res_h = [all_rows.get(("rl_reserve", c), {}).get("breach_hours", 0) for c in causes]
        base_h = [all_rows.get(("rl_baseline", c), {}).get("breach_hours", 0) for c in causes]
        res_kw = [all_rows.get(("rl_reserve", c), {}).get("total_breach_kw", 0.0) for c in causes]
        base_kw = [all_rows.get(("rl_baseline", c), {}).get("total_breach_kw", 0.0) for c in causes]

        if sum(res_h) + sum(base_h) == 0:
            for ax in (ax1, ax2):
                ax.text(0.5, 0.5, "모든 피크 위협 시간대 방어 성공\n(피크 돌파 0건)",
                        ha="center", va="center", transform=ax.transAxes, fontsize=11, fontweight="bold")
        else:
            h = 0.36
            b1 = ax1.barh(y + h / 2, base_h, height=h, color="#e67e22", alpha=0.9, label="기존 RL (예비 잠금 없음)")
            b2 = ax1.barh(y - h / 2, res_h, height=h, color="#2980b9", alpha=0.9, label="제안 RL (SoC Reserve)")
            for bar, v in zip(b1, base_h):
                ax1.text(v + max(base_h + res_h + [1]) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v}h", va="center", fontsize=8)
            for bar, v in zip(b2, res_h):
                ax1.text(v + max(base_h + res_h + [1]) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v}h", va="center", fontsize=8)

            k1 = ax2.barh(y + h / 2, base_kw, height=h, color="#e67e22", alpha=0.9, label="기존 RL")
            k2 = ax2.barh(y - h / 2, res_kw, height=h, color="#2980b9", alpha=0.9, label="제안 RL")
            for bar, v in zip(k1, base_kw):
                ax2.text(v + max(base_kw + res_kw + [1]) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,.0f} kW", va="center", fontsize=8)
            for bar, v in zip(k2, res_kw):
                ax2.text(v + max(base_kw + res_kw + [1]) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,.0f} kW", va="center", fontsize=8)
    else:
        res_h = [all_rows.get(("rl_reserve", c), {}).get("breach_hours", 0) for c in causes]
        res_kw = [all_rows.get(("rl_reserve", c), {}).get("total_breach_kw", 0.0) for c in causes]
        if sum(res_h) == 0:
            for ax in (ax1, ax2):
                ax.text(0.5, 0.5, "모든 피크 위협 시간대 방어 성공\n(피크 돌파 0건)",
                        ha="center", va="center", transform=ax.transAxes, fontsize=11, fontweight="bold")
        else:
            b2 = ax1.barh(y, res_h, height=0.52, color=[CAUSE_COLORS[c] for c in causes], alpha=0.9, label="제안 RL")
            for bar, v in zip(b2, res_h):
                ax1.text(v + max(res_h + [1]) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v}h", va="center", fontsize=8.5)
            k2 = ax2.barh(y, res_kw, height=0.52, color=[CAUSE_COLORS[c] for c in causes], alpha=0.9, label="제안 RL")
            for bar, v in zip(k2, res_kw):
                ax2.text(v + max(res_kw + [1]) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,.0f} kW", va="center", fontsize=8.5)

    ax1.set_yticks(y)
    ax1.set_yticklabels(causes, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("피크 돌파 시간 수 (시간)")
    ax1.set_title("실패 원인별 피크 돌파 건수 (시간)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("누적 돌파 초과 전력 (kW)")
    ax2.set_title("실패 원인별 누적 피크 돌파량 (kW)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.suptitle("피크 방어 실패 원인 분해 (차익거래 조기 고갈 vs 잔존 4대+ 복합 실패 원인)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig4_reserve_mechanism(plt, case_results: list[dict], comp_rows: list[dict], out_path: Path, has_baseline: bool):
    soc_reserve = case_results[0]["soc_reserve"]
    soc_min = case_results[0]["soc_min"]

    base_socs = [s * 100.0 for cr in case_results for s in cr["ratchet_threat_socs"].get("rl_baseline", [])]
    res_socs = [s * 100.0 for cr in case_results for s in cr["ratchet_threat_socs"].get("rl_reserve", [])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    ax1.axhspan(soc_min * 100.0, soc_reserve * 100.0, color="#2ecc71", alpha=0.14, label=f"비상 방어 전용 구간 ({soc_min*100:.0f}~{soc_reserve*100:.0f}%)")
    ax1.axhline(soc_reserve * 100.0, color="#27ae60", linestyle="--", linewidth=1.7, label=f"예비 잔량 기준선 ({soc_reserve*100:.0f}%)")
    ax1.axhline(soc_min * 100.0, color="#c0392b", linestyle=":", linewidth=1.4, label=f"물리 하한 ({soc_min*100:.0f}%)")

    groups, labels, colors = [], [], []
    if has_baseline and base_socs:
        groups.append(base_socs)
        labels.append(f"기존 RL\n(n={len(base_socs)})")
        colors.append("#e67e22")
    if res_socs:
        groups.append(res_socs)
        labels.append(f"제안 RL\n(n={len(res_socs)})")
        colors.append("#2980b9")

    if groups:
        bp = ax1.boxplot(groups, patch_artist=True, widths=0.42, showfliers=False)
        ax1.set_xticks(range(1, len(labels) + 1))
        ax1.set_xticklabels(labels)
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.35)
        rng = np.random.default_rng(0)
        for idx, (vals, col) in enumerate(zip(groups, colors), start=1):
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax1.scatter(np.full(len(vals), idx) + jitter, vals, color=col, alpha=0.7, s=22, zorder=3)
    else:
        ax1.text(0.5, 0.5, "성수기 피크 위협 시간대 없음", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("위협 시점 SoC (%)")
    ax1.set_title("성수기 피크 위협 시점 시작 SoC 분포")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8)

    conditions = [cr["condition"] for cr in case_results]
    by_cp = {(r["condition"], r["policy"]): r for r in comp_rows}
    x = np.arange(len(conditions))
    series = []
    if has_baseline:
        series.append(([by_cp[(c, "rl_baseline")]["ratchet_below_reserve_hours"] for c in conditions],
                       "기존 RL: 성수기 계량 중 SoC < 예비선 (h)", "#e67e22"))
    series.extend([
        ([by_cp[(c, "rl_reserve")]["ratchet_below_reserve_hours"] for c in conditions],
         "제안 RL: 성수기 계량 중 SoC < 예비선 (h)", "#2980b9"),
        ([by_cp[(c, "rl_reserve")]["reserve_masked_hours"] for c in conditions],
         "제안 RL: 예비 잠금 발동 시간 (h)", "#16a085"),
        ([by_cp[(c, "rl_reserve")]["reserve_zone_defense_hours"] for c in conditions],
         "제안 RL: 예비구간 비상 피크방어 사용 (회)", "#8e44ad"),
    ])
    w = 0.8 / len(series)
    for idx, (vals, label, col) in enumerate(series):
        bars = ax2.bar(x + (idx - (len(series) - 1) / 2) * w, vals, width=w, color=col, alpha=0.88, label=label)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + max(max(vals, default=0) * 0.015, 0.2), f"{v}",
                     ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(conditions, rotation=20 if len(conditions) > 4 else 0)
    ax2.set_ylabel("시간 / 횟수")
    ax2.set_title("성수기 예비 잔량 보호 및 비상 방어 활용도")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.5)

    fig.suptitle("비상 예비 잔량(SoC Reserve) 동작 메커니즘 검증", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_critical_peak_day(plt, case_result: dict, day: str, out_path: Path, has_baseline: bool):
    hourly_by_pol = case_result["hourly_by_policy"]
    soc_reserve = case_result["soc_reserve"] * 100.0
    soc_min = case_result["soc_min"] * 100.0
    cond = case_result["condition"]

    res_rows = [r for r in hourly_by_pol["rl_reserve"] if r["timestamp"].startswith(day)]
    base_rows = [r for r in hourly_by_pol.get("rl_baseline", []) if r["timestamp"].startswith(day)]
    if not res_rows:
        return

    hours = np.arange(len(res_rows))
    load = np.array([_f(r["load_kw"]) for r in res_rows])
    forecast = np.array([_f(r["forecast_kw"]) for r in res_rows])
    res_grid = np.array([_f(r["grid_kw"]) for r in res_rows])
    res_soc = np.array([_f(r["soc"]) * 100.0 for r in res_rows])
    res_net_p = np.array([_f(r["charge_kw"]) - _f(r["discharge_kw"]) for r in res_rows])
    res_act = [_i(r["action"]) for r in res_rows]
    res_masked = [_i(r.get("reserve_masked", 0)) for r in res_rows]
    bands = [_i(r.get("band", r.get("measured", 0))) for r in res_rows]
    res_bp_before = np.array([_f(r.get("billing_peak_before_kw")) for r in res_rows])

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13.5, 9.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0, 1.0]})

    for h, b in enumerate(bands):
        if b == 2:
            for ax in (ax1, ax2, ax3):
                ax.axvspan(h - 0.45, h + 0.45, color="#e74c3c", alpha=0.09)
        elif b == 1:
            for ax in (ax1, ax2, ax3):
                ax.axvspan(h - 0.45, h + 0.45, color="#f1c40f", alpha=0.06)

    ax1.plot(hours, load, "o--", color="#555555", linewidth=1.6, markersize=4, label="원본 부하 (Load)")
    ax1.plot(hours, forecast, ":", color="#7f8c8d", linewidth=1.4, label="부하 예측 (τ=0.95)")
    ax1.step(hours, res_bp_before, where="mid", color="#c0392b", linestyle="-.", linewidth=1.3, label="직전 요금적용전력 (방어 기준선)")
    if has_baseline and len(base_rows) == len(res_rows):
        base_grid = np.array([_f(r["grid_kw"]) for r in base_rows])
        base_soc = np.array([_f(r["soc"]) * 100.0 for r in base_rows])
        base_net_p = np.array([_f(r["charge_kw"]) - _f(r["discharge_kw"]) for r in base_rows])
        base_act = [_i(r["action"]) for r in base_rows]
        ax1.plot(hours, base_grid, "s-", color="#e67e22", linewidth=1.8, markersize=4, label="기존 RL 수전 (Grid)")
    ax1.plot(hours, res_grid, "^-", color="#2980b9", linewidth=2.2, markersize=5, label="제안 RL 수전 (Grid)")

    pk_idx = int(np.argmax(np.where(np.array(bands) > 0, load, -1.0)))
    callout = f"{pk_idx:02d}시 원본={load[pk_idx]:,.0f}kW\n제안RL={res_grid[pk_idx]:,.0f}kW"
    if has_baseline and len(base_rows) == len(res_rows):
        callout += f"\n기존RL={base_grid[pk_idx]:,.0f}kW"
    ax1.annotate(callout, xy=(pk_idx, load[pk_idx]), xytext=(min(pk_idx + 1.2, 18.0), load[pk_idx] * 0.96),
                 fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#333333", alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color="#333333"))
    ax1.set_ylabel("전력 (kW)")
    ax1.set_title(f"[{cond}] 핵심 피크일 {day} 시간별 부하 · 예측 · 수전량 (적색 음영=최대부하, 황색 음영=중간부하)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8, ncol=2)

    ax2.axhspan(soc_min, soc_reserve, color="#2ecc71", alpha=0.14, label=f"비상 방어 전용 구간 ({soc_min:.0f}~{soc_reserve:.0f}%)")
    ax2.axhline(soc_reserve, color="#27ae60", linestyle="--", linewidth=1.8, label=f"SoC Reserve 기준선 ({soc_reserve:.0f}%)")
    ax2.axhline(soc_min, color="#c0392b", linestyle=":", linewidth=1.3, label=f"하한 ({soc_min:.0f}%)")
    if has_baseline and len(base_rows) == len(res_rows):
        ax2.plot(hours, base_soc, "s--", color="#e67e22", linewidth=1.8, markersize=4, label="기존 RL 종료 SoC (%)")
    ax2.plot(hours, res_soc, "^-", color="#2980b9", linewidth=2.2, markersize=5, label="제안 RL 종료 SoC (%)")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("SoC (%)")
    ax2.set_title("시간별 SoC 궤적 (차익 방전이 예비 기준선에서 정지하고 비상시에만 하단 잔량 투입 여부 확인)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8, ncol=2)

    if has_baseline and len(base_rows) == len(res_rows):
        b_bars = ax3.bar(hours - 0.18, base_net_p, width=0.36, color="#e67e22", alpha=0.88, label="기존 RL (+충전 / −방전)")
        r_bars = ax3.bar(hours + 0.18, res_net_p, width=0.36, color="#2980b9", alpha=0.92, label="제안 RL (+충전 / −방전)")
        for h, (bv, ba) in enumerate(zip(base_net_p, base_act)):
            if ba == 5:
                ax3.text(h - 0.18, bv - (abs(bv) * 0.08 + 5), "P5", ha="center", va="top", fontsize=7, color="#d35400", fontweight="bold")
        for h, (rv, ra, rm) in enumerate(zip(res_net_p, res_act, res_masked)):
            if ra == 5:
                ax3.text(h + 0.18, rv - (abs(rv) * 0.08 + 5), "P5", ha="center", va="top", fontsize=7, color="#1f618d", fontweight="bold")
            if rm == 1:
                ax3.text(h + 0.18, max(0.0, rv) + 6, "M", ha="center", va="bottom", fontsize=7, color="#16a085", fontweight="bold")
    else:
        ax3.bar(hours, res_net_p, width=0.52, color="#2980b9", alpha=0.92, label="제안 RL (+충전 / −방전)")
        for h, (rv, ra, rm) in enumerate(zip(res_net_p, res_act, res_masked)):
            if ra == 5:
                ax3.text(h, rv - (abs(rv) * 0.08 + 5), "P5", ha="center", va="top", fontsize=7.5, color="#1f618d", fontweight="bold")
            if rm == 1:
                ax3.text(h, max(0.0, rv) + 6, "M", ha="center", va="bottom", fontsize=7.5, color="#16a085", fontweight="bold")

    ax3.axhline(0, color="#333333", linewidth=0.8)
    ax3.set_xticks(hours)
    ax3.set_xticklabels([f"{h:02d}" for h in hours])
    ax3.set_xlabel("시각 (hour) — P5: 행동 5(피크 방어), M: 예비 잔량 마스킹 발동")
    ax3.set_ylabel("충·방전 (kW)")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig6_actions_and_training(plt, case_results: list[dict], rep_case: dict, out_path: Path, has_baseline: bool):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    res_counts = np.sum([cr["ratchet_action_counts"]["rl_reserve"] for cr in case_results], axis=0)
    res_pct = 100.0 * res_counts / max(1, res_counts.sum())
    x = np.arange(6)
    if has_baseline:
        base_counts = np.sum([cr["ratchet_action_counts"]["rl_baseline"] for cr in case_results], axis=0)
        base_pct = 100.0 * base_counts / max(1, base_counts.sum())
        w = 0.38
        b1 = ax1.bar(x - w / 2, base_pct, width=w, color="#e67e22", alpha=0.9, label="기존 RL (예비 잠금 없음)")
        b2 = ax1.bar(x + w / 2, res_pct, width=w, color="#2980b9", alpha=0.9, label="제안 RL (SoC Reserve)")
        for bar, v in zip(b1, base_pct):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        for bar, v in zip(b2, res_pct):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    else:
        b2 = ax1.bar(x, res_pct, width=0.52, color="#2980b9", alpha=0.9, label="제안 RL (SoC Reserve)")
        for bar, v in zip(b2, res_pct):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ACTION_LABELS, fontsize=8.5)
    ax1.set_ylabel("행동 선택 비율 (%)")
    ax1.set_title("성수기(1·2·7·8·9·12월) 계량 시간대 행동 분포")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    rep_dir = rep_case["case_dir"]
    res_hist_path = rep_dir / "validation_history.csv"
    base_hist_path = rep_dir / "baseline_validation_history.csv"
    if res_hist_path.exists():
        rh = _read_csv(res_hist_path)
        ep_r = [_i(r["episode"]) for r in rh]
        net_r = [_f(r["net_saving_won"]) / 1e4 for r in rh]
        ax2.plot(ep_r, net_r, "^-", color="#2980b9", linewidth=2.0, label="제안 RL 검증 순절감")
        best_idx = int(np.argmax(net_r))
        ax2.scatter([ep_r[best_idx]], [net_r[best_idx]], color="#1f618d", s=110, marker="*", zorder=5,
                    label=f"제안 RL 최고 (ep {ep_r[best_idx]}: {net_r[best_idx]:,.0f}만)")
    if has_baseline and base_hist_path.exists():
        bh = _read_csv(base_hist_path)
        ep_b = [_i(r["episode"]) for r in bh]
        net_b = [_f(r["net_saving_won"]) / 1e4 for r in bh]
        ax2.plot(ep_b, net_b, "s--", color="#e67e22", linewidth=1.8, label="기존 RL 검증 순절감")
        best_idx_b = int(np.argmax(net_b))
        ax2.scatter([ep_b[best_idx_b]], [net_b[best_idx_b]], color="#d35400", s=110, marker="*", zorder=5,
                    label=f"기존 RL 최고 (ep {ep_b[best_idx_b]}: {net_b[best_idx_b]:,.0f}만)")

    ax2.axhline(0, color="#333333", linewidth=0.8)
    ax2.set_xlabel("학습 에피소드 (월 단위)")
    ax2.set_ylabel("2013 검증 연간 순절감 (만원)")
    ax2.set_title(f"[{rep_case['condition']}] 2013 검증 학습 곡선")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.suptitle("행동 정책 변화 및 2013 검증 학습 안정성", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _build_markdown_report(
    run_meta: dict,
    case_results: list[dict],
    comp_rows: list[dict],
    failure_rows: list[dict],
    rep_case: dict,
    top_days: list[dict],
    generated_figs: list[str],
    has_baseline: bool,
) -> str:
    soc_reserve_pct = round(float(run_meta.get("soc_reserve", case_results[0]["soc_reserve"])) * 100)
    months_str = ", ".join(str(m) for m in run_meta.get("soc_reserve_months", list(RATCHET_MONTHS)))
    lines = [
        f"# 성수기 비상 예비 잔량(SoC Reserve = {soc_reserve_pct}%) 분리 마스킹 분석 보고서",
        "",
        "## 1. 실험 설정 요약",
        f"- **대상 공장**: 공장 `{run_meta.get('factory', '')}`",
        f"- **시드 / 에피소드**: `seed={run_meta.get('seed', '')}`, `episodes={run_meta.get('episodes', '')}`",
        f"- **SoC Reserve 기준선**: `{soc_reserve_pct}%` (물리 하한 `{round(case_results[0]['soc_min'] * 100)}%` ~ `{soc_reserve_pct}%` 구간을 피크 방어 전용으로 잠금)",
        f"- **적용 월 / 시간대**: `{months_str}월` 중 계량 시간대(`band > 0`, 일요일·공휴일·23~09시 제외)",
        f"- **비교 기준선 동시 실행 (`compare_baseline`)**: `{has_baseline}`",
        f"- **실행 설비 수**: `{len(case_results)}`개 조건 ({', '.join(cr['condition'] for cr in case_results)})",
        "",
        "## 2. 조건별 성과 비교 (연간 순절감 · 기본요금 절감 · 피크 방어율)",
        "",
    ]
    by_cp = {(r["condition"], r["policy"]): r for r in comp_rows}
    if has_baseline:
        lines.append(
            "| 조건 | 기존 RL 순절감(원) | 제안 RL 순절감(원) | Δ순절감(원) | Δ기본요금(원) | Δ전력량(원) | Δ열화비(원) | 최대요금피크(기존→제안 kW) | 방어율(기존→제안) | 돌파(기존→제안 h) | 예비구간 방어(회) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cr in case_results:
            c = cr["condition"]
            rb, rr = by_cp[(c, "rl_baseline")], by_cp[(c, "rl_reserve")]
            lines.append(
                f"| `{c}` | {rb['net_saving_won']:,.0f} | {rr['net_saving_won']:,.0f} | "
                f"{rr['delta_net_vs_baseline_won']:+,.0f} | {rr['delta_demand_vs_baseline_won']:+,.0f} | "
                f"{rr['delta_energy_vs_baseline_won']:+,.0f} | {rr['delta_degr_vs_baseline_won']:+,.0f} | "
                f"{rb['max_billing_peak_kw']:,.1f} → {rr['max_billing_peak_kw']:,.1f} | "
                f"{rb['defense_rate_pct']:.1f}% → {rr['defense_rate_pct']:.1f}% | "
                f"{rb['peak_breach_hours']}h → {rr['peak_breach_hours']}h | {rr['reserve_zone_defense_hours']}회 |"
            )
    else:
        lines.append(
            "| 조건 | TOU 순절감(원) | 제안 RL 순절감(원) | 기본요금 절감(원) | 전력량 절감(원) | 열화비(원) | 최대요금피크(kW) | 방어율 | 돌파(h) | 예비잠금(h) | 예비구간 방어(회) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cr in case_results:
            c = cr["condition"]
            rt, rr = by_cp[(c, "rule_tou")], by_cp[(c, "rl_reserve")]
            lines.append(
                f"| `{c}` | {rt['net_saving_won']:,.0f} | {rr['net_saving_won']:,.0f} | "
                f"{rr['demand_saving_won']:,.0f} | {rr['energy_saving_won']:,.0f} | {rr['degradation_won']:,.0f} | "
                f"{rr['max_billing_peak_kw']:,.1f} | {rr['defense_rate_pct']:.1f}% | {rr['peak_breach_hours']}h | "
                f"{rr['reserve_masked_hours']}h | {rr['reserve_zone_defense_hours']}회 |"
            )

    lines.extend([
        "",
        "## 3. 피크 방어 실패 원인 분해 (전 조건 합산)",
        "> **핵심 확인 포인트**: SoC 예비 잠금이 **‘차익거래 조기 고갈’**을 얼마나 줄였는지, 그리고 여전히 남는 실패 원인(**연속 피크 잔량 소진 / 사전 충전 부족 / 예측 과소 / 정책 미선택 / 출력 한계**)이 무엇인지 확인합니다.",
        "",
    ])
    all_fail = {(r["policy"], r["primary_cause"]): r for r in failure_rows if r["condition"] == "ALL"}
    if has_baseline:
        lines.append("| 실패 원인 | 기존 RL 돌파(h) | 제안 RL 돌파(h) | 증감(h) | 기존 RL 누적 돌파(kW) | 제안 RL 누적 돌파(kW) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for cause in CAUSE_LABELS:
            rb = all_fail.get(("rl_baseline", cause), {"breach_hours": 0, "event_hours": 0, "total_breach_kw": 0.0})
            rr = all_fail.get(("rl_reserve", cause), {"breach_hours": 0, "event_hours": 0, "total_breach_kw": 0.0})
            bh_b = rb["event_hours"] if cause == "방어 성공" else rb["breach_hours"]
            bh_r = rr["event_hours"] if cause == "방어 성공" else rr["breach_hours"]
            lines.append(
                f"| {cause} | {bh_b} | {bh_r} | {bh_r - bh_b:+d} | {rb['total_breach_kw']:,.1f} | {rr['total_breach_kw']:,.1f} |"
            )
    else:
        lines.append("| 분류 | 해당 시간 수(h) | 누적 돌파량(kW) | 최대 단일 돌파(kW) |")
        lines.append("|---|---:|---:|---:|")
        for cause in CAUSE_LABELS:
            rr = all_fail.get(("rl_reserve", cause), {"breach_hours": 0, "event_hours": 0, "total_breach_kw": 0.0, "max_breach_kw": 0.0})
            cnt = rr["event_hours"] if cause == "방어 성공" else rr["breach_hours"]
            lines.append(f"| {cause} | {cnt} | {rr['total_breach_kw']:,.1f} | {rr['max_breach_kw']:,.1f} |")

    lines.extend([
        "",
        f"## 4. 대표 설비(`{rep_case['condition']}`) 2013 핵심 피크일 Top-{len(top_days)} 상세 진단",
        "",
        "| 날짜 | 대표 피크 시각 | 정책 | 시작 SoC | 행동 | 방전(kW) | 수전량(kW) | 돌파량(kW) | 판정 원인 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ])
    ev_lookup = {(e["policy"], e["timestamp"]): e for e in rep_case["events"]}
    hourly_lookup = {pol: {r["timestamp"]: r for r in rows} for pol, rows in rep_case["hourly_by_policy"].items()}
    pols_show = ("rl_baseline", "rl_reserve") if has_baseline else ("rl_reserve",)
    for td in top_days:
        ts = td["peak_timestamp"]
        for pol in pols_show:
            ev = ev_lookup.get((pol, ts))
            hr = hourly_lookup.get(pol, {}).get(ts)
            if ev:
                lines.append(
                    f"| `{td['day']}` | `{ts[11:16]}` | `{pol}` | {ev['soc_before']*100:.1f}% | "
                    f"{ev['action']} | {ev['discharge_kw']:,.1f} | {ev['grid_kw']:,.1f} | "
                    f"{ev['breach_kw']:,.1f} | {ev['primary_cause']} |"
                )
            elif hr:
                lines.append(
                    f"| `{td['day']}` | `{ts[11:16]}` | `{pol}` | {_f(hr['soc_before'])*100:.1f}% | "
                    f"{_i(hr['action'])} | {_f(hr['discharge_kw']):,.1f} | {_f(hr['grid_kw']):,.1f} | "
                    f"0.0 | 위협 없음(기존 요금피크 이하) |"
                )

    lines.extend([
        "",
        "## 5. 생성된 분석 CSV 및 시각화 파일 목록",
        "- **CSV 데이터 (`analysis/`)**: `peak_defense_comparison.csv`, `peak_breach_events.csv`, `failure_cause_summary.csv`, `monthly_peak_comparison.csv`",
        "- **시각화 PNG (`analysis/figures/`)**:",
    ])
    for fig_name in generated_figs:
        lines.append(f"  - `{fig_name}`")
    lines.append("")
    return "\n".join(lines)


def analyze_run(run_dir: Path, make_plots: bool = True) -> Path:
    run_dir = Path(run_dir)
    cases = _discover_cases(run_dir)
    run_settings_path = run_dir / "settings.json"
    run_meta = json.loads(run_settings_path.read_text(encoding="utf-8")) if run_settings_path.exists() else {}

    case_results = [_analyze_condition(c) for c in cases]
    comp_rows = [r for cr in case_results for r in cr["comparison_rows"]]
    monthly_rows = [r for cr in case_results for r in cr["monthly_rows"]]
    events = [ev for cr in case_results for ev in cr["events"]]
    failure_rows = _aggregate_failure_causes(events, case_results)

    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(analysis_dir / "peak_defense_comparison.csv", comp_rows)
    _write_csv(analysis_dir / "monthly_peak_comparison.csv", monthly_rows)
    _write_csv(
        analysis_dir / "peak_breach_events.csv",
        events,
        fieldnames=[
            "condition", "policy", "timestamp", "month", "is_ratchet_month", "band",
            "load_kw", "forecast_kw", "grid_kw", "billing_peak_before_kw", "billing_peak_after_kw",
            "threat_kw", "breach_kw", "demand_won", "action", "requested_kw", "charge_kw", "discharge_kw",
            "soc_before", "soc_after", "avail_discharge_kw", "needed_kw",
            "reserve_active", "reserve_masked", "used_reserve_zone", "reserve_discharge_kwh",
            "day_start_soc", "prior_day_charge_kwh", "prior_day_arb_discharge_kwh", "prior_day_peak_defense_kwh",
            "outcome", "primary_cause", "flag_power_cap", "flag_soc_shortage", "flag_arb_depletion",
            "flag_consecutive_peak_depletion", "flag_insufficient_precharge",
            "flag_forecast_underpredict", "flag_policy_no_defense",
        ],
    )
    _write_csv(analysis_dir / "failure_cause_summary.csv", failure_rows)

    has_baseline = all("rl_baseline" in cr["policies"] for cr in case_results)
    rep_case = _pick_representative_condition(case_results)
    top_days = _select_top_peak_days(rep_case, top_n=3)

    generated_figs: list[str] = []
    if make_plots:
        try:
            plt = _setup_matplotlib(run_dir)
            fig_dir = analysis_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)

            tasks = [
                ("fig1_grid_savings_and_tradeoff.png",
                 lambda p: _plot_fig1_savings_and_tradeoff(plt, comp_rows, p, has_baseline)),
                ("fig2_monthly_ratchet_peaks.png",
                 lambda p: _plot_monthly_ratchet_peaks(plt, monthly_rows, rep_case["condition"], p, has_baseline)),
                ("fig3_failure_cause_breakdown.png",
                 lambda p: _plot_fig3_failure_causes(plt, failure_rows, p, has_baseline)),
                ("fig4_soc_reserve_mechanism_and_threat_soc.png",
                 lambda p: _plot_fig4_reserve_mechanism(plt, case_results, comp_rows, p, has_baseline)),
                ("fig6_action_profile_and_training_curve.png",
                 lambda p: _plot_fig6_actions_and_training(plt, case_results, rep_case, p, has_baseline)),
            ]
            for idx, td in enumerate(top_days[:2], start=1):
                day_str = td["day"]
                tasks.append((
                    f"fig5_critical_peak_day_{idx}.png",
                    lambda p, d=day_str: _plot_critical_peak_day(plt, rep_case, d, p, has_baseline),
                ))

            for fname, fn in tasks:
                try:
                    fn(fig_dir / fname)
                    generated_figs.append(fname)
                except Exception as exc:
                    print(f"[WARNING] Failed to plot {fname}: {exc}", flush=True)

            per_cond_root = fig_dir / "per_condition"
            for cr in case_results:
                c = cr["condition"]
                c_dir = per_cond_root / c
                c_dir.mkdir(parents=True, exist_ok=True)
                try:
                    _plot_monthly_ratchet_peaks(plt, monthly_rows, c, c_dir / "monthly_peaks.png", has_baseline)
                    generated_figs.append(f"per_condition/{c}/monthly_peaks.png")
                except Exception as exc:
                    print(f"[WARNING] Failed monthly plot for {c}: {exc}", flush=True)
                c_top = _select_top_peak_days(cr, top_n=1)
                if c_top:
                    d0 = c_top[0]["day"]
                    try:
                        _plot_critical_peak_day(plt, cr, d0, c_dir / f"peak_day_{d0}.png", has_baseline)
                        generated_figs.append(f"per_condition/{c}/peak_day_{d0}.png")
                    except Exception as exc:
                        print(f"[WARNING] Failed peak day plot for {c} {d0}: {exc}", flush=True)
        except Exception as exc:
            print(f"[WARNING] Matplotlib unavailable or plotting failed ({exc}); CSVs and Markdown report saved.", flush=True)

    md = _build_markdown_report(
        run_meta or case_results[0]["settings"],
        case_results,
        comp_rows,
        failure_rows,
        rep_case,
        top_days,
        generated_figs,
        has_baseline,
    )
    (analysis_dir / "analysis_summary.md").write_text(md, encoding="utf-8")
    print(f"Analysis saved to: {analysis_dir} ({len(generated_figs)} figures)", flush=True)
    return analysis_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Output folder produced by run.py")
    parser.add_argument("--no-plots", action="store_true", help="Only generate CSVs and analysis_summary.md")
    args = parser.parse_args()
    analyze_run(args.run_dir, make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
