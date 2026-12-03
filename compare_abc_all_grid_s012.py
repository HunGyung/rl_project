import os
import sys
import json
import time
import io
import contextlib
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import linprog

# ---------------------------------------------------------
# 0. 환경 설정 (저장소 루트 실행 기준)
# ---------------------------------------------------------
PROJECT_DIR = Path(".")
OUT_CSV = Path("comparison_6act_vs_lpmpc_ABC_allgrid_s012.csv")

EXISTING_RESULT_CSVS = [
    Path("comparison_6act_vs_lpmpc_ABC_p05_s012.csv"),
    Path("comparison_6act_vs_lpmpc_ABC_p05_s0.csv"),
    Path("comparison_6act_vs_lpmpc_ABC_p05_s12.csv"),
]

FACTORY_DATA_PATHS = {
    "A": Path("factory_A_hourly_kwh_v3.csv"),
    "B": Path("factory_B_hourly_kwh_v3.csv"),
    "C": Path("factory_C_hourly_kwh_v3.csv"),
}

NUM_WORKERS = 2
sys.path.insert(0, str(PROJECT_DIR))

from ess_env import load_year, dispatch
from annual_env import AnnualESSEnv
from forecaster import QuantileForecaster, day_type
from tariff_engine import original_monthly_peaks, RATCHET_MONTHS, price_parts, month_index
from dqn import train, greedy
from economics import size_from_run, economics


# ---------------------------------------------------------
# 1. 분리형 환경 (LP-MPC 피크 방어 + RL 5-행동 차익 거래)
# ---------------------------------------------------------
class LPMPCAnnualESSEnv(AnnualESSEnv):
    """피크 방어·피크 상한 보호·잔량 예약은 당일 잔여 구간 LP-MPC가 전담하고,
    RL은 5개 차익 행동(+P, +P/2, 0, -P/2, -P)만 학습하는 분리형 환경."""
    n_actions = 5  # 0:+P, 1:+P/2, 2:0, 3:-P/2, 4:-P

    def __init__(self, months, cfg, train_max, forecasts, horizon_forecasts,
                 opening_history=None, ess_opening_history=None):
        super().__init__(months, cfg, train_max, forecasts, opening_history, ess_opening_history)
        self.horizon_forecasts = horizon_forecasts
        self.hourly_decay = (1.0 - cfg["self_discharge_per_day"]) ** (1.0 / 24.0)
        self.e_min = cfg["soc_min"] * self.capacity
        self.e_max = cfg["soc_max"] * self.capacity
        self._cached_i = -1
        self._cached_plan = None

    def reset(self):
        self._cached_i = -1
        self._cached_plan = None
        return super().reset()

    def _solve_mpc_plan(self):
        if self._cached_i == self.i:
            return self._cached_plan
        h_f = self.horizon_forecasts[self.i]
        H = len(h_f)
        need_defense = False
        for k in range(H):
            _, band_k, _ = self.tariffs[self.i + k]
            if band_k > 0 and h_f[k] > self.peak + 1e-6:
                need_defense = True
                break
        if not need_defense:
            plan = (0.0, self.e_min, self.peak)
            self._cached_i = self.i
            self._cached_plan = plan
            return plan

        n_vars = 3 * H + 1
        c_obj = np.zeros(n_vars, dtype=float)
        month = self.rows[self.i][0].month
        peak_weight = self.cfg["demand_rate"] * (6.0 if month in RATCHET_MONTHS else 1.0)
        c_obj[3 * H] = peak_weight

        bounds = []
        for k in range(H):
            price_k, _, _ = self.tariffs[self.i + k]
            c_obj[k] = price_k
            c_obj[H + k] = -price_k + self.degradation_per_dc_kwh / self.eta
            bounds.append((0.0, self.power))
        for k in range(H):
            bounds.append((0.0, min(self.power, float(h_f[k]))))
        for k in range(H):
            bounds.append((self.e_min, self.e_max))
        bounds.append((0.0, None))

        A_eq = np.zeros((H, n_vars), dtype=float)
        b_eq = np.zeros(H, dtype=float)
        e0 = max(self.e_min, self.energy * self.hourly_decay)
        for k in range(H):
            A_eq[k, k] = -self.eta
            A_eq[k, H + k] = 1.0 / self.eta
            A_eq[k, 2 * H + k] = 1.0
            if k == 0:
                b_eq[k] = e0
            else:
                A_eq[k, 2 * H + k - 1] = -self.hourly_decay

        ub_rows, ub_rhs = [], []
        for k in range(H):
            _, band_k, _ = self.tariffs[self.i + k]
            if band_k > 0:
                row = np.zeros(n_vars, dtype=float)
                row[k] = 1.0
                row[H + k] = -1.0
                row[3 * H] = -1.0
                ub_rows.append(row)
                ub_rhs.append(self.peak - float(h_f[k]))

        A_ub = np.asarray(ub_rows, dtype=float) if ub_rows else None
        b_ub = np.asarray(ub_rhs, dtype=float) if ub_rhs else None

        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            d0 = float(res.x[H])
            e1_req = float(res.x[2 * H])
            z_star = float(res.x[3 * H])
            _, band0, _ = self.tariffs[self.i]
            defense_d = d0 if (band0 > 0 and d0 > 1e-3) else 0.0
            reserve_e = max(self.e_min, e1_req - 1e-3)
            target_peak = self.peak + z_star
        else:
            _, band0, _ = self.tariffs[self.i]
            defense_d = min(self.power, max(0.0, float(h_f[0]) - self.peak)) if band0 > 0 else 0.0
            reserve_e = self.e_min
            target_peak = max(self.peak, float(h_f[0]) - defense_d)

        plan = (defense_d, reserve_e, target_peak)
        self._cached_i = self.i
        self._cached_plan = plan
        return plan

    def action_mask(self):
        mask = np.ones(self.n_actions, dtype=bool)
        if self.i >= len(self.rows):
            return mask
        soc = self.energy / self.capacity
        if soc >= self.cfg["soc_max"] - 1e-9:
            mask[:2] = False
        if soc <= self.cfg["soc_min"] + 1e-9:
            mask[3:] = False

        defense_d, reserve_e, target_peak = self._solve_mpc_plan()
        if defense_d > 0.0:
            return mask

        requests = (self.power, self.power / 2.0, 0.0, -self.power / 2.0, -self.power)
        pred_load = float(self.forecasts[self.i])
        _, band0, _ = self.tariffs[self.i]
        next_energies = []
        safe_mask = mask.copy()

        for a, req in enumerate(requests):
            if not mask[a]:
                next_energies.append(-1.0)
                continue
            chg, dis, e_next = dispatch(req, pred_load, self.energy, self.power, self.capacity, self.eta, self.cfg)
            next_energies.append(e_next)
            if reserve_e > self.e_min + 1e-6 and e_next < reserve_e:
                safe_mask[a] = False
            if band0 > 0 and (pred_load + chg - dis) > target_peak + 1e-3:
                safe_mask[a] = False

        if np.any(safe_mask):
            return safe_mask
        if band0 > 0:
            peak_safe = []
            for a in range(self.n_actions):
                if not mask[a]:
                    peak_safe.append(False)
                    continue
                chg, dis, _ = dispatch(requests[a], pred_load, self.energy, self.power, self.capacity, self.eta, self.cfg)
                peak_safe.append((pred_load + chg - dis) <= target_peak + 1e-3)
            peak_safe = np.array(peak_safe, dtype=bool)
            if np.any(peak_safe):
                return peak_safe
        best_a = int(np.argmax(next_energies))
        fallback = np.zeros(self.n_actions, dtype=bool)
        fallback[best_a] = True
        return fallback

    def step(self, action, *, peak_target_kw=None):
        if self.i >= len(self.rows):
            raise RuntimeError("Episode ended; call reset")
        if action not in range(self.n_actions):
            raise ValueError("Action must be in 0..4")
        date = self.rows[self.i][0]
        cfg = self.cfg
        price, band, _ = self.tariffs[self.i]
        forecast = self.forecasts[self.i]

        defense_d, _, _ = self._solve_mpc_plan()
        if defense_d > 0.0:
            request = -defense_d
            lp_intervened = 1
        else:
            requests = (self.power, self.power / 2.0, 0.0, -self.power / 2.0, -self.power)
            request = requests[action]
            lp_intervened = 0

        load = self.rows[self.i][1]
        before = self.energy / self.capacity
        charge, discharge, self.energy = dispatch(request, load, self.energy, self.power, self.capacity, self.eta, cfg)
        grid = load + charge - discharge
        base_previous, previous = self.base_peak, self.peak
        if band > 0:
            self.base_raw_peak = max(self.base_raw_peak, load)
            self.ess_raw_peak = max(self.ess_raw_peak, grid)
            self.base_peak = max(self.base_peak, load)
            self.peak = max(self.peak, grid)

        first_hour = self.i == self.month_start
        rate = cfg["demand_rate"]
        base_demand = rate * (self.base_peak - (0 if first_hour else base_previous))
        demand = rate * (self.peak - (0 if first_hour else previous))
        degradation = self.degradation_per_dc_kwh * discharge / self.eta
        clipped = abs(request - (charge - discharge))
        self.i += 1
        done = self.i == len(self.rows)
        settlement = 0.0
        if done:
            missing = max(0, cfg["initial_soc"] * self.capacity - self.energy)
            settlement = missing / self.eta * sum(price_parts(date, cfg, 0))
        reward = price * (load - grid) + base_demand - demand - degradation - settlement
        info = dict(timestamp=date.isoformat(), month=date.month, action=int(action),
                    lp_intervened=lp_intervened, forecast_kw=forecast,
                    peak_defense_target_kw=self.peak if lp_intervened else None,
                    load_kw=load, grid_kw=grid, requested_kw=request, charge_kw=charge, discharge_kw=discharge,
                    soc_before=before, soc=self.energy / self.capacity, measured=int(band > 0), price=price,
                    base_month_peak_kw=self.base_raw_peak, month_peak_kw=self.ess_raw_peak,
                    base_billing_peak_kw=self.base_peak, billing_peak_kw=self.peak,
                    base_energy_won=price * load, energy_won=price * grid, base_demand_won=base_demand,
                    demand_won=demand, degradation_won=degradation, settlement_won=settlement,
                    clipped_kw=clipped, reward_won=reward)
        self.history.append(info)
        if done or month_index(self.rows[self.i][0]) != month_index(date):
            self.ess_history[month_index(date)] = self.ess_raw_peak
            self.base_history[month_index(date)] = self.base_raw_peak
            if not done:
                self._start_month()
        return self.observation(), reward / cfg["reward_scale"], done, info


# ---------------------------------------------------------
# 2. 예측 및 평가 헬퍼 함수
# ---------------------------------------------------------
def build_horizon_forecasts(rows, forecaster, train_rows, cfg):
    q95_profile = np.zeros((3, 24))
    for k in range(3):
        for h in range(24):
            vals = [x for d, x in train_rows if day_type(d, cfg) == k and d.hour == h]
            q95_profile[k, h] = (
                np.quantile(vals, 0.95)
                if vals
                else np.quantile([x for d, x in train_rows if d.hour == h], 0.95)
            )
    horizon_list = []
    for i, (date, _) in enumerate(rows):
        H = 24 - date.hour
        f0 = forecaster.predict(rows, i)
        if i > 0:
            prev_date, l1 = rows[i - 1]
            resid0 = l1 - forecaster._p(prev_date)
        else:
            resid0 = 0.0
        arr = np.empty(H, dtype=float)
        arr[0] = f0
        for h in range(1, H):
            dt_k = rows[i + h][0]
            arr[h] = max(0.0, q95_profile[day_type(dt_k, cfg), dt_k.hour] + (0.85 ** h) * resid0)
        horizon_list.append(arr)
    return horizon_list


def evaluate_rl_policy(env, prior_peaks, model, scenario):
    if scenario == "year1":
        env.set_opening(prior_peaks)
    elif scenario == "steady":
        env.set_opening(prior_peaks)
        for _ in range(2):
            state, done = env.reset(), False
            while not done:
                mask = env.action_mask()
                action = greedy(model, state, mask)
                state, _, done, _ = env.step(action if mask[action] else 2)
            env.roll_over()
    state, done = env.reset(), False
    while not done:
        mask = env.action_mask()
        action = greedy(model, state, mask)
        state, _, done, _ = env.step(action if mask[action] else 2)
    s = env.summary()
    s["lp_intervened_hours"] = sum(r.get("lp_intervened", 0) for r in env.history)
    return s


# ---------------------------------------------------------
# 3. 공장별 데이터 캐시 로드 및 단일 작업 실행기
# ---------------------------------------------------------
BASE_CFG = json.loads((PROJECT_DIR / "config.json").read_text(encoding="utf-8"))
FACTORY_CACHE = {}

for fac_id, csv_path in FACTORY_DATA_PATHS.items():
    if not csv_path.exists():
        raise FileNotFoundError(f"공장 {fac_id} 데이터 파일을 찾을 수 없습니다: {csv_path}")
    fac_cfg = dict(BASE_CFG, factory=fac_id)
    all_months = {(y, m): rows for y in (2012, 2013) for m, rows in load_year(csv_path, y).items()}
    training = {k: v for k, v in all_months.items() if k[0] == 2012}
    target_months = {k: v for k, v in all_months.items() if k[0] == 2013}
    maximum = max(x for rows in training.values() for _, x in rows)
    forecaster = QuantileForecaster(training, fac_cfg, tau=fac_cfg["forecaster_tau"])

    all_rows = [r for m in sorted(all_months) for r in all_months[m]]
    train_rows = [r for m in sorted(training) for r in training[m]]
    all_f = [forecaster.predict(all_rows, i) for i in range(len(all_rows))]
    all_hf = build_horizon_forecasts(all_rows, forecaster, train_rows, fac_cfg)
    f_at = {d: v for (d, _), v in zip(all_rows, all_f)}
    hf_at = {d: v for (d, _), v in zip(all_rows, all_hf)}
    train_dates = [d for d, _ in train_rows]
    test_dates = [d for m in sorted(target_months) for d, _ in target_months[m]]

    FACTORY_CACHE[fac_id] = {
        "cfg": fac_cfg,
        "training": training,
        "target_months": target_months,
        "maximum": maximum,
        "train_f": [f_at[d] for d in train_dates],
        "train_hf": [hf_at[d] for d in train_dates],
        "test_f": [f_at[d] for d in test_dates],
        "test_hf": [hf_at[d] for d in test_dates],
    }


def calc_econ(eval_env, y1, st, case_cfg):
    size = size_from_run(eval_env.power, eval_env.capacity)
    return economics(
        size,
        annual_bill_saving_krw=st["bill_saving_won"],
        annual_discharge_dc_kwh=st["discharge_kwh"] / eval_env.eta,
        first_year_bill_saving_krw=y1["bill_saving_won"],
        cycle_life=case_cfg["cycle_life"],
        calendar_life=case_cfg["calendar_life_years"],
    )


def run_single_experiment(task):
    fac_id, mode, p_pct, h_dur, seed = task
    t_start = time.time()
    cond = f"p{p_pct:02d}_h{h_dur}"
    f_data = FACTORY_CACHE[fac_id]
    case_cfg = dict(f_data["cfg"], power_fraction=p_pct / 100.0, duration_hours=float(h_dur))
    prior_peaks = original_monthly_peaks(f_data["training"], case_cfg)

    if mode == "orig_6act":
        train_env = AnnualESSEnv(f_data["training"], case_cfg, f_data["maximum"], f_data["train_f"])
        train_env.set_opening(train_env.as_previous_year(prior_peaks))
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = train(train_env, case_cfg, episodes=240, seed=seed)

        eval_env = AnnualESSEnv(f_data["target_months"], case_cfg, f_data["maximum"], f_data["test_f"])
        y1 = evaluate_rl_policy(eval_env, prior_peaks, model, "year1")
        st = evaluate_rl_policy(eval_env, prior_peaks, model, "steady")

    elif mode == "sep_lpmpc_5act":
        train_env = LPMPCAnnualESSEnv(
            f_data["training"], case_cfg, f_data["maximum"], f_data["train_f"], f_data["train_hf"]
        )
        train_env.set_opening(train_env.as_previous_year(prior_peaks))
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = train(train_env, case_cfg, episodes=240, seed=seed)

        eval_env = LPMPCAnnualESSEnv(
            f_data["target_months"], case_cfg, f_data["maximum"], f_data["test_f"], f_data["test_hf"]
        )
        y1 = evaluate_rl_policy(eval_env, prior_peaks, model, "year1")
        st = evaluate_rl_policy(eval_env, prior_peaks, model, "steady")

    else:
        raise ValueError(f"Unknown mode: {mode}")

    econ = calc_econ(eval_env, y1, st, case_cfg)
    elapsed = time.time() - t_start
    print(
        f"[완료] 공장 {fac_id} | {mode:14s} | {cond} | seed={seed} | "
        f"steady순절감={st['net_saving_won']:,.0f}원 | 본전율={econ['breakeven_ratio']*100:.2f}% | 소요={elapsed:.1f}s",
        flush=True,
    )

    return {
        "factory": fac_id,
        "mode": mode,
        "condition": cond,
        "power_percent": p_pct,
        "duration_hours": h_dur,
        "seed": seed,
        "power_kw": eval_env.power,
        "capacity_kwh": eval_env.capacity,
        "year1_net_won": y1["net_saving_won"],
        "year1_bill_saving_won": y1["bill_saving_won"],
        "year1_energy_saving_won": y1["energy_saving_won"],
        "year1_demand_saving_won": y1["demand_saving_won"],
        "year1_degradation_won": y1["degradation_won"],
        "steady_net_won": st["net_saving_won"],
        "steady_bill_saving_won": st["bill_saving_won"],
        "steady_energy_saving_won": st["energy_saving_won"],
        "steady_demand_saving_won": st["demand_saving_won"],
        "steady_degradation_won": st["degradation_won"],
        "steady_lp_hours": st.get("lp_intervened_hours", 0),
        "steady_clipped_steps": st["clipped_steps"],
        "breakeven_ratio": econ["breakeven_ratio"],
        "npv_won": econ["npv_krw"],
    }


if __name__ == "__main__":
    all_tasks = []
    for fac in ("A", "B", "C"):
        for p in (3, 5, 7):
            for h in (1, 2, 4):
                for s in (0, 1, 2):
                    all_tasks.append((fac, "orig_6act", p, h, s))
                    all_tasks.append((fac, "sep_lpmpc_5act", p, h, s))

    dfs_to_merge = []
    if OUT_CSV.exists():
        dfs_to_merge.append(pd.read_csv(OUT_CSV))
    for prev_path in EXISTING_RESULT_CSVS:
        if prev_path.exists():
            dfs_to_merge.append(pd.read_csv(prev_path))

    done_keys = set()
    if dfs_to_merge:
        merged_prev = pd.concat(dfs_to_merge, ignore_index=True).drop_duplicates(
            subset=["factory", "mode", "power_percent", "duration_hours", "seed"]
        )
        merged_prev.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        for _, r in merged_prev.iterrows():
            done_keys.add(
                (r["factory"], r["mode"], int(r["power_percent"]), int(r["duration_hours"]), int(r["seed"]))
            )
        print(f"기존 완료 결과 로드: {len(done_keys)}개 스킵 -> 남은 {len(all_tasks) - len(done_keys)}개만 실행합니다.", flush=True)

    todo_tasks = [t for t in all_tasks if t not in done_keys]
    print(f"총 {len(all_tasks)}개 중 {len(todo_tasks)}개 실행 예정 (워커 수: {NUM_WORKERS})", flush=True)

    t0 = time.time()
    for i in range(0, len(todo_tasks), NUM_WORKERS):
        batch = todo_tasks[i : i + NUM_WORKERS]
        if NUM_WORKERS == 1:
            batch_res = [run_single_experiment(t) for t in batch]
        else:
            with Pool(processes=NUM_WORKERS) as pool:
                batch_res = pool.map(run_single_experiment, batch)

        df_batch = pd.DataFrame(batch_res)
        if OUT_CSV.exists():
            df_all = pd.concat([pd.read_csv(OUT_CSV), df_batch], ignore_index=True).drop_duplicates(
                subset=["factory", "mode", "power_percent", "duration_hours", "seed"]
            )
        else:
            df_all = df_batch
        df_all.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"\n전체 완료! 총 소요 시간: {(time.time() - t0) / 60:.2f}분", flush=True)

    final_df = pd.read_csv(OUT_CSV)
    final_df = final_df.sort_values(["factory", "power_percent", "duration_hours", "mode", "seed"])
    final_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    grid_summary = (
        final_df.groupby(["factory", "condition", "mode"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            year1_net_mean=("year1_net_won", "mean"),
            year1_net_median=("year1_net_won", "median"),
            steady_net_mean=("steady_net_won", "mean"),
            steady_net_median=("steady_net_won", "median"),
            steady_net_min=("steady_net_won", "min"),
            steady_net_max=("steady_net_won", "max"),
            steady_demand_mean=("steady_demand_saving_won", "mean"),
            breakeven_mean=("breakeven_ratio", "mean"),
            breakeven_median=("breakeven_ratio", "median"),
        )
    )

    factory_summary = (
        final_df.groupby(["factory", "mode"], as_index=False)
        .agg(
            cases=("seed", "count"),
            year1_net_mean=("year1_net_won", "mean"),
            steady_net_mean=("steady_net_won", "mean"),
            steady_net_median=("steady_net_won", "median"),
            steady_demand_mean=("steady_demand_saving_won", "mean"),
            steady_energy_mean=("steady_energy_saving_won", "mean"),
            breakeven_mean=("breakeven_ratio", "mean"),
            breakeven_median=("breakeven_ratio", "median"),
        )
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 280)

    print("\n=== [1] 공장별 · 9격자 규격별 비교 요약 (시드 0·1·2 평균 & 중앙값) ===")
    print(grid_summary.to_string(index=False))

    print("\n=== [2] 공장별 전체 9격자 통합 평균 비교 ===")
    print(factory_summary.to_string(index=False))
