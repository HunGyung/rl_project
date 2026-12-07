"""공장별 3×3 ESS 설비를 연간 래칫 요금으로 학습·평가한다.

두 단계로 실행한다.
  --stage develop (기본) : 2012 학습 → 2013 검증. 에피소드 수 · 설정 · 격자 칸 비교를 여기서 확정한다.
  --stage final          : 2012+2013 학습 → 2014 평가 1회. develop에서 정한 설정 그대로, 마지막 모델을 평가한다.

평가 연도는 두 상황으로 계산한다. 2026-12-03부터 주 지표는 year1이고 steady는 보조 분석이다.
  year1  : 그해 ESS를 설치. 원래 운영과 ESS 모두 직전 해 원래 운영의 피크 이력으로 시작한다.
  steady : 2년차 이후(정상상태). 설치 후 평가 연도의 부하가 되풀이된다고 보고 3년차를 평가한다.
           1회차는 year1과 같고, 2·3회차는 ESS가 직전 회차에 평가 연도에서 만든 자기 피크로 시작한다.
           원래 운영도 평가 연도의 원래 피크를 이어받는다. 학습 연도에서 ESS가 낮춘 피크는 쓰지 않는다.
           평가 연도 부하가 반복된다는 가정이라, 3회차 상태에 그해 뒤쪽 달의 피크가 미리 들어간다(낙관적).

학습 시작 조건 (--training-opening)
  year1 (기본) : 모든 회차를 학습 데이터의 원래 운영 피크(직전 해 이력)로 다시 시작한다. year1 평가와 같은 조건.
                 학습 데이터가 여러 해(final 2012~2013)면 해마다 따로 끝나고 다시 시작한다 (2026-12-04): 연말 종료·정산,
                 다음 해는 초기 SoC와 원래 운영의 직전 해 피크로 시작. 첫해(2012)의 직전 해는 develop과 같이 2012 자료로 대신.
  carry        : 2회차부터 직전 회차의 ESS 피크를 이어받는다. 2026-12-02까지의 B0 (outputs/1122 재현용).

금액은 설치비를 뺀 값이 아니라 연간 운영 순절감이다. 보고의 기준은 마지막 모델(시드 평균과 범위)이다.

후보 실험 옵션 (2026-12-03, docs/03_3차_최종발표/최종_실험_계획.md. 기본은 모두 꺼짐이며 끄면 이전과 같은 결과)
  --soc-reserve-level 0.5 : K1 래칫 달 계량 시간 예비량 50% (soc-reserve-50)
  --soc-reserve-rated     : K2 래칫 달 정격 1시간 예비량, 피크 위험 때 해제 (peak-lookahead-soc-reserve)
  --peak-lookahead        : K3 4시간 예측의 최대 초과량 · 방전 부족량을 상태에 추가 (같은 브랜치)
  --lp-mpc                : K4 피크 방어는 LP-MPC, RL은 차익 행동 5개 (lp-mpc-hybrid)
  --loss mse              : K5 DQN 손실 MSE
  옵션은 RL 정책에만 적용한다. TOU · 이동 분위수 규칙은 기본 환경에서 그대로 평가한다.
"""
import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch

from ess.annual_env import AnnualESSEnv, PEAK_LOOKAHEAD_HOURS
from ess.data import load_year
from ess.dqn import train, greedy, DuelingQ
from ess.forecaster import QuantileForecaster
from ess.lp_mpc import LPMPCAnnualESSEnv, build_horizon_forecasts
from ess.rules import margin_flags, percentile_thresholds
from ess.tariff_engine import original_monthly_peaks

ROOT = Path(__file__).resolve().parent
POLICIES = ("rule_tou", "rule_percentile", "rl")
SCENARIOS = ("year1", "steady")
POWER_PERCENTAGES = (3, 5, 7)
DURATIONS_HOURS = (1, 2, 4)
SIZE_BASE_YEAR = 2012          # 출력 비율 · 계약전력의 기준 연도 (두 단계 모두 같은 설비)
STAGES = {
    # episodes: 월 단위 에피소드 기본값. 두 단계 모두 학습 데이터를 20번 반복한다 (README "에피소드 수 결정").
    "develop": dict(train_years=(2012,), evaluate_year=2013, label="validation", episodes=240),
    "final": dict(train_years=(2012, 2013), evaluate_year=2014, label="test", episodes=480),
}
WARMUP_PASSES = 2
PERCENTILE_RULE = dict(lookback_days=7, quantile=0.95, min_days=3)


def write_csv(path, rows):
    # 열 이름은 모든 행의 합집합 (후보 환경의 진단 열이 규칙 정책 행에는 없을 수 있다). 모두 같으면 첫 행의 열과 같다.
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def flat(months):
    return [row for month in sorted(months) for row in months[month]]


def load_months(path, years):
    """{(연, 월): [(시각, kWh), ...]}. 여러 해를 이어 붙여도 정렬 순서가 시간 순서이다."""
    return {(year, month): rows for year in years for month, rows in load_year(path, year).items()}


def forecasts_for_year(months, forecaster):
    rows = flat(months)
    # predict()는 시각과 직전 완료 부하만 읽는다. 데이터의 첫 시간은 학습 프로필을 사용한다.
    return [forecaster.predict(rows, i) for i in range(len(rows))]


def run_policy(env, policy, model=None, limits=None):
    """env.reset()부터 연말까지 한 정책으로 운전한다. 결정은 모두 시간 시작 시점 정보로 한다.

    rule_margin(마진 규칙)은 POLICIES에 넣지 않아 run.py의 결과 파일은 바뀌지 않는다.
    reference_lines.py가 학습 없이 따로 계산한다.
    policy가 함수이면 env → (행동, 방어 목표 kW 또는 None)으로 쓴다 (judge_candidates.py의 같은 구조 규칙)."""
    if callable(policy):
        state, done = env.reset(), False
        while not done:
            mask = env.action_mask()
            action, target = policy(env)
            if not mask[action]:
                action, target = (2 if mask[2] else int(np.flatnonzero(mask)[0])), None
            state, _, done, _ = env.step(action, peak_target_kw=target)
        return env
    margin = margin_flags(env) if policy == "rule_margin" else None
    state, done = env.reset(), False
    while not done:
        _, band, _ = env.tariffs[env.i]
        mask = env.action_mask()
        target = None
        if policy == "rl":
            action = greedy(model, state, mask)
        elif policy == "rule_margin":
            charge_worth, discharge_worth = margin[env.i]
            action = (0 if charge_worth else 2) if band == 0 else (4 if discharge_worth else 2)
        elif band == 0:
            action = 0
        elif policy == "rule_tou":
            action = 4 if band == 2 else 2
        elif policy == "rule_percentile":
            target = limits[env.i]
            action = 5 if target is not None and env.forecasts[env.i] > target else 2
        else:
            raise ValueError(f"Unknown policy: {policy}")
        state, _, done, _ = env.step(action if mask[action] else 2, peak_target_kw=target)
    return env


class Evaluator:
    """한 설비 · 한 평가 연도의 year1 / steady 평가.

    직전 해는 설치 시점의 원래 피크로만 쓴다. steady는 설치 첫해부터 평가 연도를 되풀이하므로,
    모델이 학습 연도에서 외운 피크 절감이 평가 성적에 들어가지 않는다."""

    def __init__(self, cfg, maximum, target_months, prior_months, forecast_at, limit_at, passes=WARMUP_PASSES,
                 rl_env_factory=None):
        self.prior_peaks = original_monthly_peaks(prior_months, cfg)
        self.passes = passes
        dates = [date for date, _ in flat(target_months)]
        self.target_env = AnnualESSEnv(target_months, cfg, maximum, [forecast_at[d] for d in dates], self.prior_peaks)
        # 후보 옵션이 있으면 RL만 후보 환경에서 평가한다. 없으면 같은 환경 (이전과 같은 계산).
        self.rl_env = (self.target_env if rl_env_factory is None
                       else rl_env_factory(target_months, dates, self.prior_peaks))
        self.limits = [limit_at[d] for d in dates]

    def run(self, scenario, policy, model=None, env=None):
        """env를 주지 않으면 RL은 후보 환경, 규칙은 기본 환경에서 운전한다."""
        if env is None:
            env = self.rl_env if policy == "rl" else self.target_env
        if scenario == "year1":
            env.set_opening(self.prior_peaks)
        elif scenario == "steady":
            env.set_opening(self.prior_peaks)   # 1회차 = 설치 첫해
            for _ in range(self.passes):
                run_policy(env, policy, model, self.limits)
                env.roll_over()         # 이번 회차의 원래 · ESS 피크가 다음 회차의 직전 해 이력이 된다
        else:
            raise ValueError(f"Unknown scenario: {scenario}")
        return run_policy(env, policy, model, self.limits)

    def evaluate(self, model, policies=POLICIES, scenarios=SCENARIOS, collect_traces=True):
        summaries, traces = [], []
        for scenario in scenarios:
            for policy in policies:
                env = self.run(scenario, policy, model)
                monthly = env.monthly_summaries()
                summaries.extend(dict(scenario=scenario, policy=policy, **row) for row in monthly)
                if collect_traces:
                    traces.extend(dict(scenario=scenario, policy=policy,
                                       percentile_threshold_kw=self.limits[i] if policy == "rule_percentile" else None,
                                       **row) for i, row in enumerate(env.history))
            # 원래 운영은 ESS 자체가 없다. 자가방전 · 연말 정산도 없다. 두 상황 모두 직전 해 원래 피크로 시작한다.
            for row in [r for r in summaries if r["scenario"] == scenario and r["policy"] == policies[0]]:
                base = {k: 0.0 for k in row}
                base.update(scenario=scenario, policy="original", month=row["month"],
                            base_bill_won=row["base_bill_won"], bill_won=row["base_bill_won"], final_soc="",
                            base_month_peak_kw=row["base_month_peak_kw"], month_peak_kw=row["base_month_peak_kw"],
                            base_billing_peak_kw=row["base_billing_peak_kw"],
                            billing_peak_kw=row["base_billing_peak_kw"])
                summaries.append(base)
        return summaries, traces


class StageInputs:
    """한 단계 · 한 공장의 입력: 데이터, 예측, 분위수 규칙 기준, 후보 환경. run.py와 judge_candidates.py가 같이 쓴다."""

    def __init__(self, stage_name, cfg, data, options=None, target_load_multiplier=1.0):
        stage = STAGES[stage_name]
        self.cfg = cfg
        self.options = {**dict(reserve_level=None, reserve_rated=False, peak_lookahead=False, lp_mpc=False),
                        **(options or {})}
        self.train_years, self.evaluate_year = stage["train_years"], stage["evaluate_year"]
        self.prior_year = self.evaluate_year - 1
        years = tuple(range(min(self.train_years), self.evaluate_year + 1))   # 평가 연도 이후 데이터는 읽지 않는다
        all_months = load_months(data, years)
        if target_load_multiplier != 1.0:
            # 진단 D6: 평가 연도 부하만 바꾸고 예측 · 규칙 기준을 다시 만든다 (예측기는 학습 연도로만 적합).
            all_months = {k: ([(d, x * target_load_multiplier) for d, x in v] if k[0] == self.evaluate_year else v)
                          for k, v in all_months.items()}
        by_year = lambda year: {k: v for k, v in all_months.items() if k[0] == year}
        self.training = {k: v for k, v in all_months.items() if k[0] in self.train_years}
        self.maximum = max(x for _, x in flat(by_year(SIZE_BASE_YEAR)))
        horizon = PEAK_LOOKAHEAD_HOURS if self.options["peak_lookahead"] else 1
        self.forecaster = QuantileForecaster(self.training, cfg, tau=cfg["forecaster_tau"], horizon_hours=horizon)
        # 모든 시간의 예측 · 분위수 규칙 기준을 이어진 시간축에서 한 번에 만든다 (각 값은 그 시각 이전 정보만 사용).
        all_rows = flat(all_months)
        self.forecast_at = {date: value for (date, _), value in
                            zip(all_rows, forecasts_for_year(all_months, self.forecaster))}
        self.lookahead_at = self.horizon_at = None
        if self.options["peak_lookahead"]:
            self.lookahead_at = {date: [self.forecaster.predict(all_rows, i, offset) for offset in range(1, horizon)]
                                 for i, (date, _) in enumerate(all_rows)}
        if self.options["lp_mpc"]:
            self.horizon_at = dict(zip((date for date, _ in all_rows),
                                       build_horizon_forecasts(all_rows, self.forecaster, flat(self.training), cfg,
                                                               cfg["forecaster_tau"])))
        self.limit_at = dict(zip((date for date, _ in all_rows), percentile_thresholds(all_rows, **PERCENTILE_RULE)))
        self.target_months, self.prior_months = by_year(self.evaluate_year), by_year(self.prior_year)

    @property
    def candidate_on(self):
        o = self.options
        return bool(o["reserve_level"] is not None or o["reserve_rated"] or o["peak_lookahead"] or o["lp_mpc"])

    def candidate_env(self, months, case_cfg, dates, opening=None, restart_each_year=False):
        """후보 옵션을 켠 RL 환경 (학습 · 평가 공통). 옵션이 없으면 기본 환경."""
        forecasts = [self.forecast_at[d] for d in dates]
        options = dict(reserve_level=self.options["reserve_level"], reserve_rated=self.options["reserve_rated"],
                       lookahead_forecasts=(None if self.lookahead_at is None
                                            else [self.lookahead_at[d] for d in dates]),
                       restart_each_year=restart_each_year)
        if self.options["lp_mpc"]:
            return LPMPCAnnualESSEnv(months, case_cfg, self.maximum, forecasts, [self.horizon_at[d] for d in dates],
                                     opening, **options)
        return AnnualESSEnv(months, case_cfg, self.maximum, forecasts, opening, **options)

    def train_env(self, case_cfg, restart_each_year=False):
        """restart_each_year=True (--training-opening year1): 학습 데이터가 여러 해(final 2012~2013)여도 해마다
        설치 첫해처럼 다시 시작한다 (2026-12-04). 한 해(develop 2012)에서는 이전과 같다."""
        env = self.candidate_env(self.training, case_cfg, [d for d, _ in flat(self.training)],
                                 restart_each_year=restart_each_year)
        env.set_opening(env.as_previous_year(original_monthly_peaks(self.training, case_cfg)))
        return env

    def evaluator(self, case_cfg):
        factory = ((lambda months, dates, prior: self.candidate_env(months, case_cfg, dates, prior))
                   if self.candidate_on else None)
        return Evaluator(case_cfg, self.maximum, self.target_months, self.prior_months, self.forecast_at,
                         self.limit_at, rl_env_factory=factory)


def prepare_stage(stage_name, cfg, data, options=None, target_load_multiplier=1.0):
    return StageInputs(stage_name, cfg, data, options, target_load_multiplier)


def annual_rows(summaries):
    fields = ("base_bill_won", "bill_won", "demand_saving_won", "energy_saving_won", "degradation_won",
              "settlement_won", "charge_kwh", "discharge_kwh", "clipped_steps")
    rows = []
    for scenario in SCENARIOS:
        for policy in ("original", *POLICIES):
            subset = [r for r in summaries if r["scenario"] == scenario and r["policy"] == policy]
            if subset:
                rows.append(dict(scenario=scenario, policy=policy,
                                 bill_saving_won=sum(r["bill_saving_won"] for r in subset),
                                 net_saving_won=sum(r["net_saving_won"] for r in subset),
                                 **{key: sum(r[key] for r in subset) for key in fields}))
    return rows


def rl_net(summaries, scenario):
    return sum(r["net_saving_won"] for r in summaries if r["policy"] == "rl" and r["scenario"] == scenario)


class BestCheckpoint:
    """develop 단계: 2013 steady(2년차 이후) 순절감으로 체크포인트를 고른다. 학습 환경 · 난수는 건드리지 않는다."""
    def __init__(self, evaluator, out, interval, total):
        self.evaluator, self.out, self.interval, self.total = evaluator, out, interval, total
        self.best_score = -float("inf")
        self.best_episode = None
        self.history = []

    def __call__(self, model, episode, logs):
        if episode % self.interval and episode != self.total:
            return
        was_training = model.training
        model.eval()
        summaries, _ = self.evaluator.evaluate(model, policies=("rl",), collect_traces=False)
        score, year1 = rl_net(summaries, "steady"), rl_net(summaries, "year1")
        if not (np.isfinite(score) and np.isfinite(year1)):
            raise ValueError("Non-finite validation score")
        improved = score > self.best_score
        if improved:
            self.best_score, self.best_episode = score, episode
            torch.save(model.state_dict(), self.out / "best_model.pt")
            (self.out / "best_checkpoint.json").write_text(json.dumps(dict(
                episode=episode, validation_year=2013, metric="annual_net_saving_won (steady)",
                score=score, includes_capex=False), indent=2), encoding="utf-8")
        self.history.append(dict(episode=episode, steady_net_saving_won=score, year1_net_saving_won=year1,
                                 best_steady_net_saving_won=self.best_score,
                                 best_episode=self.best_episode, improved=int(improved)))
        write_csv(self.out / "validation_history.csv", self.history)
        write_csv(self.out / "training.csv", logs)
        print(f"VALIDATION episode={episode} steady={score:,.0f} year1={year1:,.0f} KRW "
              f"best steady={self.best_score:,.0f} at episode {self.best_episode}", flush=True)
        model.train(was_training)


class TrainingLog:
    """final 단계: 평가 연도(2014)는 학습이 끝날 때까지 보지 않는다. 학습 기록만 저장한다."""
    def __init__(self, out, interval):
        self.out, self.interval = out, interval

    def __call__(self, model, episode, logs):
        if episode % self.interval == 0:
            write_csv(self.out / "training.csv", logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=tuple(STAGES), default="develop")
    parser.add_argument("--factory", choices=("A", "B", "C"), default="A")
    parser.add_argument("--episodes", type=int,
                        help="Monthly episodes per ESS size (default: develop 240 = 20 passes over 2012; "
                             "final 480 = 20 passes over 2012-2013)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval-every", type=int, default=12, help="develop: validate every N monthly episodes and at the end")
    parser.add_argument("--power-percent", type=int, choices=POWER_PERCENTAGES, help="Run only this output percentage")
    parser.add_argument("--duration-hours", type=int, choices=DURATIONS_HOURS, help="Run only this duration")
    parser.add_argument("--training-opening", choices=("year1", "carry"), default="year1",
                        help="year1 (default since 2026-12-03): every training year restarts from the original "
                             "peaks of the year before (final 2012-2013: two installation-year episodes per pass, "
                             "2026-12-04); carry: later passes inherit the previous pass's ESS peaks (old B0, outputs/1122)")
    parser.add_argument("--soc-reserve-level", type=float,
                        help="K1: in ratchet months' metered hours block arbitrage discharge (actions 3, 4) at or "
                             "below this SoC and clamp it there; peak defense (action 5) may use the reserve")
    parser.add_argument("--soc-reserve-rated", action="store_true",
                        help="K2: in ratchet months keep one hour of rated discharge in reserve; release it in metered "
                             "hours whose forecast exceeds the billing peak")
    parser.add_argument("--peak-lookahead", action="store_true",
                        help="K3: add the four-hour forecast's peak excess and discharge shortage to the observation")
    parser.add_argument("--lp-mpc", action="store_true",
                        help="K4: same-day LP-MPC handles peak defense and reserve; RL chooses among 5 arbitrage actions")
    parser.add_argument("--loss", choices=("huber", "mse"), default="huber", help="K5: DQN loss (default huber)")
    parser.add_argument("--cycle-life", type=float,
                        help="Cycle life (default config.json 5250 = PNNL 4,200 full-depth cycles / 0.8; "
                             "the only scenario used since 2026-11-24)")
    args = parser.parse_args()
    if args.episodes is None:
        args.episodes = STAGES[args.stage]["episodes"]
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.eval_every < 1:
        parser.error("--eval-every must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    stage = STAGES[args.stage]
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg["factory"] = args.factory
    if args.cycle_life is not None:
        if args.cycle_life <= 0:
            parser.error("--cycle-life must be positive")
        cfg["cycle_life"] = args.cycle_life
    if args.soc_reserve_level is not None and not cfg["soc_min"] < args.soc_reserve_level < cfg["soc_max"]:
        parser.error("--soc-reserve-level must lie between soc_min and soc_max")
    if args.soc_reserve_level is not None and args.soc_reserve_rated:
        parser.error("Choose one of --soc-reserve-level and --soc-reserve-rated")
    if args.lp_mpc and (args.soc_reserve_level is not None or args.soc_reserve_rated):
        parser.error("--lp-mpc already plans its own reserve; do not combine it with a reserve option")
    if args.loss != "huber":
        cfg["loss"] = args.loss
    candidate = dict(soc_reserve_level=args.soc_reserve_level, soc_reserve_rated=args.soc_reserve_rated,
                     peak_lookahead_hours=PEAK_LOOKAHEAD_HOURS if args.peak_lookahead else 0,
                     lp_mpc=args.lp_mpc, loss=args.loss)
    data = args.data or ROOT / "data" / f"factory_{args.factory}_hourly_kwh_v3.csv"
    if not data.is_file():
        parser.error(f"Data file missing: {data}. See README.md.")
    data_hash = hashlib.sha256(data.read_bytes()).hexdigest()

    options = dict(reserve_level=args.soc_reserve_level, reserve_rated=args.soc_reserve_rated,
                   peak_lookahead=args.peak_lookahead, lp_mpc=args.lp_mpc)
    inputs = prepare_stage(args.stage, cfg, data, options)
    train_years, evaluate_year, prior_year = inputs.train_years, inputs.evaluate_year, inputs.prior_year
    training, maximum, forecaster = inputs.training, inputs.maximum, inputs.forecaster
    target_months, prior_months = inputs.target_months, inputs.prior_months

    grid = list(product((args.power_percent,) if args.power_percent is not None else POWER_PERCENTAGES,
                        (args.duration_hours,) if args.duration_hours is not None else DURATIONS_HOURS))
    out = args.output or ROOT / "outputs" / datetime.now().strftime(
        f"{args.stage}_{args.factory}_%Y%m%d_%H%M%S_seed{args.seed}_cycle{cfg['cycle_life']:g}")
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(stage=args.stage, factory=args.factory, grid=grid, seed=args.seed, episodes=args.episodes,
                    eval_every=args.eval_every if args.stage == "develop" else None,
                    train_years=list(train_years), evaluate_year=evaluate_year, size_base_year=SIZE_BASE_YEAR,
                    episode_unit="calendar_month", terminal_boundary="end_of_training_data",
                    training_opening=args.training_opening, candidate=candidate,
                    training_opening_peak_history=(
                        "every training year: original peaks of the year before (first year: its own original "
                        "peaks shifted one year), episode ends at every year end (same as year1)"
                        if args.training_opening == "year1" else
                        "pass 1: training-data original peaks shifted before the data; "
                        "later passes: previous pass's own peaks"),
                    primary_scenario="year1",
                    scenarios=dict(year1=f"ESS installed in {evaluate_year}; every policy opens with {prior_year} original peaks",
                                   steady=f"third year after installation with {evaluate_year} load repeated: pass 1 equals "
                                          f"year1, later passes open with the ESS peaks of the previous {evaluate_year} "
                                          f"pass; original operation inherits {evaluate_year} original peaks; "
                                          "ESS peaks from training years are not used"),
                    model=("report last model; best checkpoint by 2013 steady net saving is reference only"
                           if args.stage == "develop"
                           else "last model after the fixed number of episodes (no checkpoint selection)"),
                    money_basis="annual operating net saving, excluding CAPEX and fixed O&M",
                    cycle_life=cfg["cycle_life"], calendar_life_years=cfg["calendar_life_years"],
                    aging_model="1/life = cycles/cycle_life + 1/calendar_life; "
                                "operation charges the cycle part per DC kWh",
                    train_max_kw=maximum, data_sha256=data_hash, replay_mode="per", n_step=1,
                    observation_timing="hour_start_completed_intervals_only",
                    soc_mask="upper_charge_lower_discharge", forecaster=forecaster.report,
                    percentile_rule=dict(PERCENTILE_RULE, history="same hour of previous calendar days"),
                    settlement="SoC carried across months, shortage settled at the end of each annual run",
                    python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                    status="running")
    save_settings(out, metadata)
    print(f"Output: {out}\nStage {args.stage}: train {list(train_years)} -> evaluate {evaluate_year}\n"
          f"{cfg['tariff_status']}", flush=True)
    results = []
    for index, (power, hours) in enumerate(grid, 1):
        size = f"p{power:02d}_h{hours}"
        case_out = out / size
        case_out.mkdir()
        case_cfg = dict(cfg, power_fraction=power / 100, duration_hours=hours)
        train_env = inputs.train_env(case_cfg, restart_each_year=args.training_opening == "year1")
        evaluator = inputs.evaluator(case_cfg)
        case_settings = dict(metadata, config=case_cfg, power_kw=train_env.power, capacity_kwh=train_env.capacity,
                             degradation_krw_per_dc_kwh=train_env.degradation_per_dc_kwh,
                             reserved_soc_floor=train_env.reserved_soc_floor(),
                             observation_size=train_env.obs_dim, action_count=train_env.n_actions)
        save_settings(case_out, case_settings)
        print(f"\n[{index}/{len(grid)}] {args.factory} {size} ({train_env.power:.1f} kW, {train_env.capacity:.1f} kWh, "
              f"degradation {train_env.degradation_per_dc_kwh:.1f} KRW/DC kWh)",
              flush=True)
        annual, extra = run_case(case_out, train_env, evaluator, case_cfg, args, stage["label"])
        for scenario in SCENARIOS:
            nets = {row["policy"]: row["net_saving_won"] for row in annual if row["scenario"] == scenario}
            # develop의 annual은 최고 체크포인트이므로 참고 열로 두고, 보고 기준은 항상 마지막 모델이다.
            model_columns = (dict(rl_last_net_won=extra[scenario]["rl_last_net_won"], rl_best_net_won=nets["rl"],
                                  best_episode=extra[scenario]["best_episode"])
                             if args.stage == "develop" else dict(rl_last_net_won=nets["rl"]))
            results.append(dict(factory=args.factory, stage=args.stage, evaluate_year=evaluate_year,
                                condition=size, scenario=scenario, power_percent=power, duration_hours=hours,
                                power_kw=train_env.power, capacity_kwh=train_env.capacity, seed=args.seed,
                                episodes=args.episodes, cycle_life=cfg["cycle_life"],
                                rule_percentile_net_won=nets["rule_percentile"], rule_tou_net_won=nets["rule_tou"],
                                original_net_won=nets["original"], **model_columns))
        write_csv(out / "grid_summary.csv", results)
        save_settings(case_out, dict(case_settings, status="complete"))
    save_settings(out, dict(metadata, status="complete"))
    print(f"Completed: {out / 'grid_summary.csv'}")


def save_settings(folder, metadata):
    (folder / "settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def run_case(out, train_env, evaluator, cfg, args, label):
    extra = {}
    if args.stage == "develop":
        checkpoint = BestCheckpoint(evaluator, out, args.eval_every, args.episodes)
        model, logs = train(train_env, cfg, args.episodes, args.seed, checkpoint,
                            carry_peaks=args.training_opening == "carry")
        torch.save(model.state_dict(), out / "last_model.pt")
        last_summaries, _ = evaluator.evaluate(model, policies=("rl",), collect_traces=False)
        write_csv(out / "last_validation_monthly.csv", last_summaries)
        write_csv(out / "last_validation_annual.csv", annual_rows(last_summaries))
        for scenario in SCENARIOS:
            extra[scenario] = dict(best_episode=checkpoint.best_episode,
                                   rl_last_net_won=rl_net(last_summaries, scenario))
        model = DuelingQ(train_env.obs_dim, train_env.n_actions)
        model.load_state_dict(torch.load(out / "best_model.pt", map_location="cpu", weights_only=True))
    else:
        model, logs = train(train_env, cfg, args.episodes, args.seed, TrainingLog(out, 12),
                            carry_peaks=args.training_opening == "carry")
        torch.save(model.state_dict(), out / "final_model.pt")
    model.eval()
    summaries, traces = evaluator.evaluate(model)
    write_csv(out / "training.csv", logs)
    write_csv(out / f"{label}_monthly.csv", summaries)
    write_csv(out / f"{label}_hourly.csv", traces)
    annual = annual_rows(summaries)
    write_csv(out / f"{label}_annual.csv", annual)
    for row in annual:
        name = "rl_best(ref)" if args.stage == "develop" and row["policy"] == "rl" else row["policy"]
        print(f"{row['scenario']:7s} {name:16s} bill savings={row['bill_saving_won']:>14,.0f} "
              f"operating net (excl. CAPEX)={row['net_saving_won']:>14,.0f} KRW")
    if args.stage == "develop":
        for scenario in SCENARIOS:
            print(f"{scenario:7s} {'rl_last':16s} operating net (excl. CAPEX)="
                  f"{extra[scenario]['rl_last_net_won']:>14,.0f} KRW")
        print(f"Reference best checkpoint: episode {extra['steady']['best_episode']}. Report the last model.")
    return annual, extra


if __name__ == "__main__":
    main()
