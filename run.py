"""공장별 3×3 ESS 설비를 연간 래칫 요금으로 학습·검증하고 성수기 비상 예비 잔량(SoC Reserve) 마스킹 효과를 비교한다."""
import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import torch

from annual_env import AnnualESSEnv
from dqn import DuelingQ, greedy, train
from ess_env import load_year
from forecaster import QuantileForecaster
from rules import percentile_thresholds
from tariff_engine import RATCHET_MONTHS, original_monthly_peaks

ROOT = Path(__file__).resolve().parent
POLICIES_COMPARE = ("rule_tou", "rule_percentile", "rl_baseline", "rl_reserve")
POLICIES_RESERVE_ONLY = ("rule_tou", "rule_percentile", "rl_reserve")
POWER_PERCENTAGES = (3, 5, 7)
DURATIONS_HOURS = (1, 2, 4)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve_data_path(factory: str, explicit_path: Path | None = None) -> Path:
    if explicit_path is not None:
        return explicit_path
    filename = f"factory_{factory}_hourly_kwh_v3.csv"
    local = ROOT / "data" / filename
    if local.is_file():
        return local
    shared = ROOT.parent / "data" / filename
    if shared.is_file():
        return shared
    return local


def evaluate(env_or_envs, model_or_models, policies=POLICIES_RESERVE_ONLY, collect_traces=True, *, percentile_limits=None):
    if "rule_percentile" in policies:
        p_env = env_or_envs["rule_percentile"] if isinstance(env_or_envs, dict) else env_or_envs
        if percentile_limits is None or len(percentile_limits) != len(p_env.rows):
            raise ValueError("The percentile rule requires one threshold per evaluation hour")
    summaries, traces = [], []
    for policy in policies:
        env = env_or_envs[policy] if isinstance(env_or_envs, dict) else env_or_envs
        model = model_or_models.get(policy) if isinstance(model_or_models, dict) else model_or_models
        state, done = env.reset(), False
        while not done:
            _, band, _ = env.tariffs[env.i]
            mask = env.action_mask()
            target = None
            if policy in ("rl", "rl_baseline", "rl_reserve"):
                action = greedy(model, state, mask)
            elif band == 0:
                action = 0
            elif policy == "rule_tou":
                action = 4 if band == 2 else 2
            elif policy == "rule_percentile":
                target = percentile_limits[env.i]
                action = 5 if target is not None and env.forecasts[env.i] > target else 2
            else:
                raise ValueError(f"Unknown policy: {policy}")
            state, _, done, _ = env.step(action if mask[action] else 2, peak_target_kw=target)
        summaries.extend(dict(policy=policy, **row) for row in env.monthly_summaries())
        if collect_traces:
            traces.extend(dict(policy=policy,
                               percentile_threshold_kw=percentile_limits[i] if policy == "rule_percentile" else None,
                               **row) for i, row in enumerate(env.history))
    # 원래 운영은 ESS 자체가 없다. 자가방전/월말 정산도 없다.
    first_policy_rows = [row for row in summaries if row["policy"] == policies[0]]
    for row in first_policy_rows:
        base = {k: 0.0 for k in row}
        base.update(policy="original", month=row["month"], base_bill_won=row["base_bill_won"],
                    bill_won=row["base_bill_won"], final_soc="", base_month_peak_kw=row["base_month_peak_kw"],
                    month_peak_kw=row["base_month_peak_kw"], base_billing_peak_kw=row["base_billing_peak_kw"],
                    billing_peak_kw=row["base_billing_peak_kw"])
        summaries.append(base)
    return summaries, traces


class BestCheckpoint:
    """2013 검증 순절감으로 선택. 검증은 학습 환경/난수 상태를 바꾸지 않는다."""
    def __init__(self, env, out, interval, total, *, policy_name="rl_reserve", prefix=""):
        self.env, self.out, self.interval, self.total = env, out, interval, total
        self.policy_name = policy_name
        self.prefix = prefix
        self.best_score = -float("inf")
        self.best_episode = None
        self.history = []

    def __call__(self, model, episode, logs):
        if episode % self.interval and episode != self.total:
            return
        was_training = model.training
        model.eval()
        summaries, _ = evaluate(self.env, model, policies=(self.policy_name,), collect_traces=False)
        rl = [r for r in summaries if r["policy"] == self.policy_name]
        score = sum(r["net_saving_won"] for r in rl)
        if not np.isfinite(score):
            raise ValueError("Non-finite validation score")
        improved = score > self.best_score
        if improved:
            self.best_score, self.best_episode = score, episode
            torch.save(model.state_dict(), self.out / f"{self.prefix}best_model.pt")
            (self.out / f"{self.prefix}best_checkpoint.json").write_text(json.dumps(dict(
                episode=episode, policy=self.policy_name, validation_year=2013,
                metric="annual_net_saving_won", score=score, includes_capex=False), indent=2), encoding="utf-8")
        self.history.append(dict(episode=episode, policy=self.policy_name, net_saving_won=score,
                                 bill_saving_won=sum(r["bill_saving_won"] for r in rl),
                                 demand_saving_won=sum(r["demand_saving_won"] for r in rl),
                                 peak_breach_hours=sum(r["peak_breach_hours"] for r in rl),
                                 best_net_saving_won=self.best_score,
                                 best_episode=self.best_episode, improved=int(improved)))
        write_csv(self.out / f"{self.prefix}validation_history.csv", self.history)
        write_csv(self.out / f"{self.prefix}training.csv", logs)
        print(f"VALIDATION [{self.policy_name}] episode={episode} net={score:,.0f} KRW "
              f"best={self.best_score:,.0f} at episode {self.best_episode}", flush=True)
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", choices=("A", "B", "C"), default="A")
    parser.add_argument("--episodes", type=int, default=12, help="Monthly episodes per ESS size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval-every", type=int, default=12, help="Validate every N monthly episodes and at the end")
    parser.add_argument("--power-percent", type=int, choices=POWER_PERCENTAGES, help="Run only this output percentage")
    parser.add_argument("--duration-hours", type=int, choices=DURATIONS_HOURS, help="Run only this duration")
    parser.add_argument("--soc-reserve", type=float, default=None,
                        help="Override config soc_reserve threshold in [soc_min, soc_max)")
    parser.add_argument("--forecaster-tau", type=float, default=None,
                        help="Override config forecaster_tau quantile level in (0, 1)")
    parser.add_argument("--compare-baseline", action=argparse.BooleanOptionalAction, default=True,
                        help="Also train/evaluate baseline RL (without SoC reserve) for controlled comparison")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots during post-run analysis")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.eval_every < 1:
        parser.error("--eval-every must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg["factory"] = args.factory
    if args.soc_reserve is not None:
        if not (cfg["soc_min"] <= args.soc_reserve < cfg["soc_max"]):
            parser.error(f"--soc-reserve must be in [{cfg['soc_min']}, {cfg['soc_max']})")
        cfg["soc_reserve"] = float(args.soc_reserve)
    if args.forecaster_tau is not None:
        if not (0.0 < args.forecaster_tau < 1.0):
            parser.error("--forecaster-tau must be in (0, 1)")
        cfg["forecaster_tau"] = float(args.forecaster_tau)
    cfg["soc_reserve_enabled"] = True

    data = resolve_data_path(args.factory, args.data)
    if not data.is_file():
        parser.error(f"Data file missing: {data}. See README.md.")
    data_hash = hashlib.sha256(data.read_bytes()).hexdigest()
    training = load_year(data, cfg["train_year"])
    validation = load_year(data, cfg["validation_year"])
    maximum = max(x for rows in training.values() for _, x in rows)
    forecaster = QuantileForecaster(training, cfg, tau=cfg["forecaster_tau"])
    train_forecast = forecasts_for_year(training, forecaster)
    validation_forecast = forecasts_for_year(validation, forecaster)
    prior = original_monthly_peaks(training, cfg)
    validation_rows = [row for month in sorted(validation) for row in validation[month]]
    validation_start = validation_rows[0][0]
    lookback_days, quantile, min_days = 7, 0.95, 3
    prior_rows = [row for rows in training.values() for row in rows
                  if validation_start - timedelta(days=lookback_days) <= row[0] < validation_start]
    percentile_limits = percentile_thresholds(validation_rows, prior_rows, lookback_days=lookback_days,
                                              quantile=quantile, min_days=min_days)
    grid = list(product((args.power_percent,) if args.power_percent is not None else POWER_PERCENTAGES,
                        (args.duration_hours,) if args.duration_hours is not None else DURATIONS_HOURS))
    reserve_tag = int(round(cfg["soc_reserve"] * 100))
    out = args.output or ROOT / "outputs" / datetime.now().strftime(
        f"annual_{args.factory}_reserve{reserve_tag}_%Y%m%d_%H%M%S_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        factory=args.factory, grid=grid, seed=args.seed, episodes=args.episodes, eval_every=args.eval_every,
        episode_unit="calendar_month", terminal_boundary="end_of_calendar_year",
        selection_metric="2013 annual ratchet net saving, excluding CAPEX",
        train_max_kw=maximum, data_path=str(data), data_sha256=data_hash, replay_mode="per", n_step=1,
        observation_timing="hour_start_completed_intervals_only",
        soc_mask="upper_charge_lower_discharge_plus_ratchet_reserve_split",
        soc_reserve_enabled=bool(cfg.get("soc_reserve_enabled", True)),
        soc_reserve=float(cfg["soc_reserve"]),
        soc_reserve_months=list(cfg.get("soc_reserve_months", RATCHET_MONTHS)),
        soc_reserve_measured_only=bool(cfg.get("soc_reserve_measured_only", True)),
        compare_baseline=bool(args.compare_baseline),
        forecaster_tau=float(cfg["forecaster_tau"]),
        forecaster=forecaster.report,
        percentile_rule=dict(lookback_days=lookback_days, quantile=quantile, min_days=min_days,
                             history="same hour of previous calendar days"),
        training_opening_peak_history="unavailable before 2012; billing floor used until peaks accrue",
        validation_opening_peak_history="previous 11 months of 2012 original load for every policy",
        settlement="SoC carried across months, shortage settled at year end",
        python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
        status="running",
    )
    save_settings(out, metadata)
    print(f"Output: {out}\nData: {data}\n{cfg['tariff_status']}", flush=True)
    print(f"SoC Reserve: enabled={cfg['soc_reserve_enabled']} threshold={cfg['soc_reserve']:.2f} "
          f"months={cfg.get('soc_reserve_months', list(RATCHET_MONTHS))} "
          f"measured_only={cfg.get('soc_reserve_measured_only', True)} "
          f"forecaster_tau={cfg['forecaster_tau']:.4g} compare_baseline={args.compare_baseline}",
          flush=True)

    results = []
    for index, (power, hours) in enumerate(grid, 1):
        size = f"p{power:02d}_h{hours}"
        case_out = out / size
        case_out.mkdir()
        reserve_cfg = dict(cfg, power_fraction=power / 100, duration_hours=hours, soc_reserve_enabled=True)
        base_cfg = dict(reserve_cfg, soc_reserve_enabled=False)
        train_env_reserve = AnnualESSEnv(training, reserve_cfg, maximum, train_forecast)
        val_env_reserve = AnnualESSEnv(validation, reserve_cfg, maximum, validation_forecast, prior)
        val_env_base = AnnualESSEnv(validation, base_cfg, maximum, validation_forecast, prior)
        train_env_base = AnnualESSEnv(training, base_cfg, maximum, train_forecast) if args.compare_baseline else None
        case_settings = dict(metadata, config=reserve_cfg, baseline_config=base_cfg,
                             power_kw=train_env_reserve.power, capacity_kwh=train_env_reserve.capacity,
                             observation_size=train_env_reserve.obs_dim, action_count=train_env_reserve.n_actions)
        save_settings(case_out, case_settings)
        print(f"\n[{index}/{len(grid)}] {args.factory} {size} "
              f"({train_env_reserve.power:.1f} kW, {train_env_reserve.capacity:.1f} kWh)", flush=True)
        info = run_case(
            case_out, train_env_reserve, val_env_reserve, reserve_cfg,
            train_env_base, val_env_base, base_cfg, args, percentile_limits,
        )
        by_policy = {row["policy"]: row for row in info["annual"]}
        res_row = by_policy["rl_reserve"]
        base_row = by_policy.get("rl_baseline")
        results.append(dict(
            factory=args.factory, condition=size, power_percent=power, duration_hours=hours,
            power_kw=train_env_reserve.power, capacity_kwh=train_env_reserve.capacity,
            seed=args.seed, episodes=args.episodes, soc_reserve=cfg["soc_reserve"],
            best_episode=info["reserve_best_episode"],
            baseline_best_episode=info["baseline_best_episode"] if info["baseline_best_episode"] is not None else "",
            rl_reserve_best_net_won=res_row["net_saving_won"],
            rl_reserve_last_net_won=info["reserve_last_net"],
            rl_baseline_best_net_won=base_row["net_saving_won"] if base_row else "",
            rl_baseline_last_net_won=info["baseline_last_net"] if info["baseline_last_net"] is not None else "",
            delta_net_won=(res_row["net_saving_won"] - base_row["net_saving_won"]) if base_row else "",
            rl_reserve_demand_saving_won=res_row["demand_saving_won"],
            rl_baseline_demand_saving_won=base_row["demand_saving_won"] if base_row else "",
            delta_demand_won=(res_row["demand_saving_won"] - base_row["demand_saving_won"]) if base_row else "",
            rl_reserve_energy_saving_won=res_row["energy_saving_won"],
            rl_baseline_energy_saving_won=base_row["energy_saving_won"] if base_row else "",
            delta_energy_won=(res_row["energy_saving_won"] - base_row["energy_saving_won"]) if base_row else "",
            rl_reserve_peak_breach_hours=res_row["peak_breach_hours"],
            rl_baseline_peak_breach_hours=base_row["peak_breach_hours"] if base_row else "",
            rl_reserve_max_billing_peak_kw=res_row["max_billing_peak_kw"],
            rl_baseline_max_billing_peak_kw=base_row["max_billing_peak_kw"] if base_row else "",
            rl_reserve_reserve_masked_hours=res_row["reserve_masked_hours"],
            rl_reserve_reserve_zone_defense_hours=res_row["reserve_zone_defense_hours"],
            rule_percentile_net_won=by_policy["rule_percentile"]["net_saving_won"],
            rule_tou_net_won=by_policy["rule_tou"]["net_saving_won"],
            original_net_won=by_policy["original"]["net_saving_won"],
        ))
        write_csv(out / "grid_summary.csv", results)
        save_settings(case_out, dict(case_settings, status="complete"))
    save_settings(out, dict(metadata, status="complete"))
    print(f"\nCompleted grid run: {out / 'grid_summary.csv'}", flush=True)

    try:
        from analyze_reserve import analyze_run
        analyze_run(out, make_plots=not args.no_plots)
    except Exception as exc:
        print(f"[WARNING] Post-run analysis failed: {exc}", flush=True)


def forecasts_for_year(months, forecaster):
    rows = [row for month in sorted(months) for row in months[month]]
    # predict()는 시각과 직전 완료 부하만 읽는다. 첫 시간은 학습 프로필을 사용한다.
    return [forecaster.predict(rows, i) for i in range(len(rows))]


def save_settings(folder, metadata):
    (folder / "settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def _summarize_annual(summaries, policies):
    annual = []
    sum_fields = (
        "base_bill_won", "bill_won", "demand_saving_won", "energy_saving_won", "degradation_won",
        "settlement_won", "charge_kwh", "discharge_kwh",
        "reserve_masked_hours", "reserve_clamped_hours", "reserve_clamped_kwh",
        "action5_hours", "action5_discharge_kwh",
        "reserve_zone_defense_hours", "reserve_zone_discharge_kwh",
        "peak_threat_hours", "peak_breach_hours", "peak_defended_hours",
    )
    for policy in ("original", *policies):
        subset = [r for r in summaries if r["policy"] == policy]
        bill = sum(r["bill_saving_won"] for r in subset)
        net = sum(r["net_saving_won"] for r in subset)
        row = dict(policy=policy, bill_saving_won=bill, net_saving_won=net,
                   **{key: sum(r[key] for r in subset) for key in sum_fields})
        row["max_month_peak_kw"] = max((r["month_peak_kw"] for r in subset), default=0.0)
        row["max_billing_peak_kw"] = max((r["billing_peak_kw"] for r in subset), default=0.0)
        row["sum_billing_peak_kw"] = sum(r["billing_peak_kw"] for r in subset)
        row["ratchet_months_max_peak_kw"] = max(
            (r["month_peak_kw"] for r in subset if int(r["month"]) in RATCHET_MONTHS),
            default=0.0,
        )
        annual.append(row)
    return annual


def run_case(out, train_env_reserve, val_env_reserve, reserve_cfg,
             train_env_base, val_env_base, base_cfg, args, percentile_limits):
    baseline_best_episode = None
    baseline_last_net = None
    models = {}
    if args.compare_baseline:
        base_ckpt = BestCheckpoint(val_env_base, out, args.eval_every, args.episodes,
                                   policy_name="rl_baseline", prefix="baseline_")
        base_model, base_logs = train(train_env_base, base_cfg, args.episodes, args.seed,
                                      base_ckpt, label="TRAIN[baseline]")
        torch.save(base_model.state_dict(), out / "baseline_last_model.pt")
        base_last_summaries, _ = evaluate(val_env_base, base_model, policies=("rl_baseline",), collect_traces=False)
        write_csv(out / "baseline_last_validation_monthly.csv", base_last_summaries)
        write_csv(out / "baseline_training.csv", base_logs)
        baseline_last_net = sum(r["net_saving_won"] for r in base_last_summaries if r["policy"] == "rl_baseline")
        baseline_best_episode = base_ckpt.best_episode
        best_base_model = DuelingQ(val_env_base.obs_dim, val_env_base.n_actions)
        best_base_model.load_state_dict(torch.load(out / "baseline_best_model.pt", map_location="cpu", weights_only=True))
        best_base_model.eval()
        models["rl_baseline"] = best_base_model

    res_ckpt = BestCheckpoint(val_env_reserve, out, args.eval_every, args.episodes,
                              policy_name="rl_reserve", prefix="")
    res_model, res_logs = train(train_env_reserve, reserve_cfg, args.episodes, args.seed,
                                res_ckpt, label="TRAIN[reserve]")
    torch.save(res_model.state_dict(), out / "last_model.pt")
    res_last_summaries, _ = evaluate(val_env_reserve, res_model, policies=("rl_reserve",), collect_traces=False)
    write_csv(out / "last_validation_monthly.csv", res_last_summaries)
    reserve_last_net = sum(r["net_saving_won"] for r in res_last_summaries if r["policy"] == "rl_reserve")

    best_res_model = DuelingQ(val_env_reserve.obs_dim, val_env_reserve.n_actions)
    best_res_model.load_state_dict(torch.load(out / "best_model.pt", map_location="cpu", weights_only=True))
    best_res_model.eval()
    models["rl_reserve"] = best_res_model

    policies = POLICIES_COMPARE if args.compare_baseline else POLICIES_RESERVE_ONLY
    policy_envs = {
        "rule_tou": val_env_base,
        "rule_percentile": val_env_base,
        "rl_reserve": val_env_reserve,
    }
    if args.compare_baseline:
        policy_envs["rl_baseline"] = val_env_base

    summaries, traces = evaluate(policy_envs, models, policies=policies, percentile_limits=percentile_limits)
    write_csv(out / "training.csv", res_logs)
    write_csv(out / "validation_monthly.csv", summaries)
    write_csv(out / "validation_hourly.csv", traces)

    annual = _summarize_annual(summaries, policies)
    write_csv(out / "validation_annual.csv", annual)
    for row in annual:
        print(
            f"{row['policy']:16s} bill={row['bill_saving_won']:>13,.0f} "
            f"net={row['net_saving_won']:>13,.0f} demand={row['demand_saving_won']:>12,.0f} "
            f"breach_h={int(row['peak_breach_hours']):>3d} max_bill_pk={row['max_billing_peak_kw']:>8,.1f}",
            flush=True,
        )
    by_pol = {r["policy"]: r for r in annual}
    if "rl_baseline" in by_pol:
        r_res, r_base = by_pol["rl_reserve"], by_pol["rl_baseline"]
        print(
            f"DELTA (reserve - baseline): "
            f"net={r_res['net_saving_won'] - r_base['net_saving_won']:+,.0f} KRW | "
            f"demand={r_res['demand_saving_won'] - r_base['demand_saving_won']:+,.0f} KRW | "
            f"energy={r_res['energy_saving_won'] - r_base['energy_saving_won']:+,.0f} KRW | "
            f"breach_h={int(r_res['peak_breach_hours'] - r_base['peak_breach_hours']):+d} | "
            f"reserve_zone_uses={int(r_res['reserve_zone_defense_hours'])}",
            flush=True,
        )
    print(f"BEST reserve ep={res_ckpt.best_episode}"
          + (f", baseline ep={baseline_best_episode}" if baseline_best_episode is not None else "")
          + ". Last model saved separately.", flush=True)
    return dict(
        annual=annual,
        reserve_best_episode=res_ckpt.best_episode,
        reserve_last_net=reserve_last_net,
        baseline_best_episode=baseline_best_episode,
        baseline_last_net=baseline_last_net,
    )


if __name__ == "__main__":
    main()
