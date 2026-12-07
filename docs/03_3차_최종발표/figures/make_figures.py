"""최종 보고서 · 발표 그림 13개 (2026-12-04). 평가 환경(.venv)과 분리해 시스템 Python + matplotlib으로 그린다.

  python docs/03_3차_최종발표/figures/make_figures.py          # 전부
  python docs/03_3차_최종발표/figures/make_figures.py 4b 5    # 일부
  python docs/03_3차_최종발표/figures/make_figures.py --slides # 발표용(제목 · 각주 없음) → slides/

입력은 rl_project/outputs의 고정된 결과 파일뿐이다(새 학습 · 평가 없음). 출력: 이 폴더의 fig*.png
색은 정책(개체)마다 고정: 기준 RL 파랑 · 마진 규칙 주황 · TOU 청록 · 이동 분위수 회색 · 완전정보 상한 검정.
흑백 출력에서도 구분되도록 표식 모양 · 선 모양을 함께 쓴다(14주차 S14).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import textwrap
import pandas as pd

HERE = Path(__file__).resolve().parent
_ROOT = HERE.parents[2]  # 저장소 안(docs/03_3차_최종발표/figures)이면 저장소 루트, 팀 폴더면 Project
OUT = (_ROOT / "outputs") if (_ROOT / "ess").is_dir() else (_ROOT / "rl_project" / "outputs")
FACTORIES = ("A", "B", "C")
CONDS = ("p05_h1", "p05_h2", "p05_h4")
HOURS = {"p05_h1": "1시간", "p05_h2": "2시간", "p05_h4": "4시간"}

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
POLICY = {  # 개체 → (이름, 색, 표식, 채움)
    "tou": ("TOU 규칙", "#00b894", "^", True),
    "pct": ("이동 분위수 규칙", "#8c8c8c", "v", False),
    "margin": ("마진 규칙", "#f47230", "s", True),
    "rl": ("기준 RL (DDQN)", "#257de0", "o", True),
    "upper": ("완전정보 상한", INK, "D", False),
}

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 9, "text.color": INK,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def man(x):
    return x / 1e4


SLIDES = "--slides" in sys.argv  # 발표용: 제목(suptitle) · 각주 없이 slides/ 에 저장 (슬라이드 제목이 주장을 맡음)
SLIDE_SCALE = 0.8                # 발표용은 그림 크기만 0.8배 → 글자가 그림 대비 1.25배 (슬라이드에서 읽히게)
_figure = plt.figure


def _scaled_figure(*args, slide_scale=True, **kw):
    if SLIDES and slide_scale and "figsize" in kw:
        kw["figsize"] = (kw["figsize"][0] * SLIDE_SCALE, kw["figsize"][1] * SLIDE_SCALE)
    return _figure(*args, **kw)


plt.figure = _scaled_figure  # plt.subplots도 내부에서 이 figure를 부른다


def save(fig, name, note):
    if SLIDES:
        if fig._suptitle is not None:
            fig._suptitle.set_visible(False)
        (HERE / "slides").mkdir(exist_ok=True)
        fig.savefig(HERE / "slides" / name)
        plt.close(fig)
        print("saved slides/", name)
        return
    width = int(fig.get_figwidth() * 72 / 6.0)  # 7.5pt 한글·영문 혼합 기준 한 줄 글자 수
    note = "\n".join(textwrap.fill(line, width, break_long_words=False) for line in note.split("\n"))
    fig.text(0.0, -0.01, note, fontsize=7.5, color=INK2, ha="left", va="top")
    fig.savefig(HERE / name)
    plt.close(fig)
    print("saved", name)


def ref(year):
    path = OUT / ("1203_b0_y1/reference_lines.csv" if year == 2013 else "final/reference_lines.csv")
    r = pd.read_csv(path)
    return r[r.power_percent == 5].set_index(["factory", "condition"])


def rl_metrics(year):
    path = OUT / ("1204_rehearsal/metrics_B0-y1.csv" if year == 2013 else "final/metrics_B0-y1.csv")
    return pd.read_csv(path)


def policy_marker(ax, x, y, key, size=7, **kw):
    name, color, marker, filled = POLICY[key]
    kw.setdefault("label", name)
    edge = "white" if filled else (INK if key == "upper" else color)  # 채운 표식은 흰 테두리(막대·선 위에서도 구분)
    ax.plot(x, y, marker=marker, ls="none", ms=size + (1 if filled else 0), mfc=color if filled else "white", mec=edge,
            mew=1.2 if filled else 1.6, zorder=4, **kw)


# ---------------------------------------------------------------- 그림 1 가치 분해
def fig1():
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.6), sharex=True)
    for ax, year in zip(axes, (2013, 2014)):
        r, m = ref(year), rl_metrics(year)
        xs, labels = [], []
        for i, (f, c) in enumerate([(f, c) for f in FACTORIES for c in CONDS]):
            x = i + (i // 3) * 0.6
            xs.append(x)
            labels.append(f"{f}\n{HOURS[c]}")
            row = r.loc[(f, c)]
            up = row.upper_year1_net_won
            arb = 100 * row.arbitrage_upper_year1_net_won / up
            ax.bar(x, 100, width=0.62, color="#ececec", zorder=1, label="완전정보 상한 = 100% (피크 대응 몫)" if i == 0 else None)
            ax.bar(x, arb, width=0.62, color="#9e9e9e", zorder=2, label="차익 상한" if i == 0 else None)
            policy_marker(ax, x - 0.13, 100 * row.margin_year1_net_won / up, "margin", label=None)
            v = 100 * m[(m.factory == f) & (m.condition == c)].m2_y1_net_won.to_numpy() / up
            ax.vlines(x + 0.13, v.min(), v.max(), color=POLICY["rl"][1], lw=1.6, zorder=3)
            policy_marker(ax, x + 0.13, np.median(v), "rl", label=None)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("완전정보 상한 순절감 대비 (%)")
        ax.set_title(f"{year}년 (설치 첫해)", loc="left")
        ax.set_xticks(xs, labels)
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="s", ls="none", ms=8, color=POLICY["margin"][1], mec="white", mew=1.2),
          plt.Line2D([], [], marker="o", ls="-", ms=8, color=POLICY["rl"][1], mec="white", mew=1.2)]
    l += ["마진 규칙", "기준 RL (시드 중앙값, 선 = 범위)"]
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.005))
    fig.suptitle("그림 1. ESS 가치는 어디서 나오나 — 차익은 규칙이 거의 다 얻고, 남은 가치는 피크 대응", x=0.0, ha="left", y=1.045,
                 fontsize=11.5, fontweight="bold")
    save(fig, "fig1_value_decomposition.png",
         "출력 5%. 막대 높이는 완전정보 상한(미래 부하를 아는 LP)의 순절감을 100%로 둔 비율. 2014년 A(1·2·4시간)와 C 4시간은 마진 규칙이 기본요금도 줄여 차익 상한보다 높다.\n"
         "출처: outputs/1203_b0_y1/reference_lines.csv, outputs/final/reference_lines.csv, metrics_B0-y1.csv (시드 3개)")


# ---------------------------------------------------------------- 그림 2 스파이크 구조
def monthly(year, factory):
    path = (OUT / f"1203_b0_y1/develop_{factory}_s0/p05_h1/last_validation_monthly.csv" if year == 2013
            else OUT / f"final/B0-y1/final_{factory}_s0/p05_h1/test_monthly.csv")
    m = pd.read_csv(path)
    return m[(m.scenario == "year1") & (m.policy == "original")].sort_values("month")


def fig2(years=(2013, 2014), name="fig2_ratchet_spike.png"):
    spike = {2013: pd.read_csv(OUT / "1204_rehearsal/spike_develop.csv").set_index("factory"),
             2014: pd.read_csv(OUT / "final/spike_final.csv").set_index("factory")}
    one = len(years) == 1
    fig, axes = plt.subplots(len(years), 3, figsize=(10.5, 3.5 if one else 5.8), sharex=True, squeeze=False)
    for j, f in enumerate(FACTORIES):
        lo = min(monthly(y, f).base_month_peak_kw.min() for y in years)
        hi = max(monthly(y, f).base_billing_peak_kw.max() for y in years)
        for i, year in enumerate(years):
            ax = axes[i, j]
            m = monthly(year, f)
            mo, own, bill = m.month.to_numpy(), m.base_month_peak_kw.to_numpy(), m.base_billing_peak_kw.to_numpy()
            gap = bill > own + 1
            ax.bar(mo[gap], (bill - own)[gap], bottom=own[gap], width=0.62, color="#dcdcdc", lw=0, zorder=1,
                   label="이월로 잠긴 차이 (그달 피크를 줄여도 요금 불변)")
            ax.plot(mo, bill, color=INK, lw=2, drawstyle="steps-mid", zorder=3, label="청구 기준 피크 (래칫)")
            ax.plot(mo, own, color=INK2, lw=1.2, marker="o", ms=4.5, mfc="white", zorder=4, label="그달 자기 피크")
            s = spike[year].loc[f]
            ts = pd.Timestamp(s.billing_peak_ts)
            ax.set_title(f"{ts:%Y-%m-%d} {ts.hour}시 · {s.billing_peak_kw:,.0f} kW\n"
                         f"{int(s.billing_months)}개월 청구 · 잠긴 달 {int(s.carry_locked_months)}/12", loc="right", fontsize=7.6, fontweight="normal",
                         color=INK2)
            pad = (hi - lo) * 0.08
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(range(1, 13), [str(k) if (k % 2 == 1 or not SLIDES) else "" for k in range(1, 13)])  # 발표용: 10 11 12가 붙지 않게
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
            if j == 0:
                ax.set_ylabel(f"{year}년\nkW")
            if i == 0:
                ax.set_title(f"공장 {f}", loc="left")
            if i == len(years) - 1:
                ax.set_xlabel("월")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.10 if one else 1.02))
    fig.suptitle("그림 2. 한 시간이 1년치 기본요금을 정한다 — 래칫 달의 스파이크 한 시간이 이후 여러 달을 잠근다 (원래 운영)",
                 x=0.0, ha="left", y=1.065, fontsize=11.5, fontweight="bold")
    save(fig, name,
         "그달 자기 피크 = 기본요금 계량 시간(중간·최대부하)의 최대. 청구 기준 피크 = max(그달 피크, 직전 11개월 12·1·2·7·8·9월 피크). 패널 오른쪽 위 = 가장 많은 달의 청구를 정한 계량 시간 · 그 피크 · 그 피크로 청구한 달 수 · 잠긴 달 수(청구 기준이 그달 자기 피크보다 높은 달. 직전 해 또는 같은 해 앞선 래칫 달 피크 때문, 12달 중).\n"
         "출처: outputs/1203_b0_y1/develop_*_s0/p05_h1/last_validation_monthly.csv, outputs/final/B0-y1/final_*_s0/p05_h1/test_monthly.csv, spike_*.csv")


# ---------------------------------------------------------------- 그림 3 2014 비교 사다리
def fig3():
    r = ref(2014)
    m = rl_metrics(2014)
    summ = pd.read_csv(OUT / "final/results_summary_B0-y1.csv").set_index(["factory", "condition"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    offs = {"tou": -0.28, "pct": -0.14, "margin": 0.0, "rl": 0.14, "upper": 0.28}
    for ax, f in zip(axes, FACTORIES):
        for k, c in enumerate(CONDS):
            row, s = r.loc[(f, c)], summ.loc[(f, c)]
            v = man(m[(m.factory == f) & (m.condition == c)].m2_y1_net_won.to_numpy())
            policy_marker(ax, k + offs["tou"], man(s.year1_rule_tou_won), "tou")
            policy_marker(ax, k + offs["pct"], man(s.year1_rule_percentile_won), "pct")
            policy_marker(ax, k + offs["margin"], man(row.margin_year1_net_won), "margin")
            ax.vlines(k + offs["rl"], v.min(), v.max(), color=POLICY["rl"][1], lw=1.6, zorder=3)
            policy_marker(ax, k + offs["rl"], np.median(v), "rl")
            policy_marker(ax, k + offs["upper"], man(row.upper_year1_net_won), "upper")
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.set_xticks(range(3), [HOURS[c] for c in CONDS])
        ax.set_title(f"공장 {f}", loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].set_ylabel("2014 설치 첫해 순절감 (만 원)")
    c2 = np.median(man(m[(m.factory == "C") & (m.condition == "p05_h2")].m2_y1_net_won.to_numpy()))
    axes[2].annotate("2시간 중앙값은\n08-06 13시 한 시간의\n차익 방전에 의존", xy=(1 + offs["rl"], c2), xytext=(0.03, 0.62) if SLIDES else (0.06, 0.36),
                     textcoords="axes fraction", fontsize=7.6, color=INK, ha="left", va="bottom", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    h, l = axes[0].get_legend_handles_labels()
    seen = dict(zip(l, h))
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("그림 3. 2014 결과 — 기준 RL은 마진 규칙과 비슷하고(3칸 위 · 6칸 아래) 완전정보 상한과는 거리가 멀다",
                 x=0.0, ha="left", y=1.15, fontsize=11.5, fontweight="bold")
    save(fig, "fig3_ladder_2014.png",
         "출력 5%. 기준 RL은 시드 3개 중앙값(점)과 범위(선). 공장마다 y축 범위가 다르다. 위반은 모든 정책 0시간.\n"
         "출처: outputs/final/results_summary_B0-y1.csv, reference_lines.csv, metrics_B0-y1.csv")


# ---------------------------------------------------------------- 그림 4 스파이크 날 궤적
def hourly(factory, seed, cond):
    h = pd.read_csv(OUT / f"final/B0-y1/final_{factory}_s{seed}/{cond}/test_hourly.csv")
    h = h[(h.scenario == "year1") & (h.policy == "rl")].copy()
    h["t"] = pd.to_datetime(h.timestamp)
    return h


def fig4():
    start, end = pd.Timestamp("2014-08-06 05:00"), pd.Timestamp("2014-08-06 20:00")
    s1, s0 = hourly("C", 1, "p05_h2"), hourly("C", 0, "p05_h2")
    w1, w0 = s1[(s1.t >= start) & (s1.t <= end)], s0[(s0.t >= start) & (s0.t <= end)]
    spike = pd.Timestamp("2014-08-06 13:00")
    fig, (top, bot) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    for ax in (top, bot):  # 여름 평일 최대부하 시간(10~12시, 13~17시) 음영
        for d in pd.date_range(start.normalize(), end.normalize(), freq="D"):
            for a, b in ((10, 12), (13, 17)):
                ax.axvspan(d + pd.Timedelta(hours=a) - pd.Timedelta(minutes=30), d + pd.Timedelta(hours=b) - pd.Timedelta(minutes=30),
                           color="#f3f3f3", lw=0, zorder=0)
    top.plot(w1.t, w1.load_kw, color="#b0b0b0", lw=3.2, label="원래 부하 (ESS 없음)", zorder=2)
    top.plot(w0.t, w0.grid_kw, color=INK, lw=1.5, ls="--", label="시드 0 수전 전력 (못 막음)", zorder=3)
    top.plot(w1.t, w1.grid_kw, color=POLICY["rl"][1], lw=1.8, label="시드 1 수전 전력 (막음)", zorder=4)
    top.plot(w1.t, w1.forecast_kw, color=INK2, lw=0, marker=".", ms=4, label="1시간 앞 예측 (τ 0.95)", zorder=2)
    prior = float(w1[w1.t == spike - pd.Timedelta(hours=1)].base_billing_peak_kw.iloc[0])  # 스파이크 직전 청구 기준 피크
    top.axhline(prior, color=INK2, lw=0.9, zorder=1)
    label = (f"8월 청구 기준(스파이크 전) {prior:,.0f} kW" if SLIDES
             else f"원래 운영의 8월 청구 기준 (스파이크 전) {prior:,.0f} kW = 7월 피크")
    top.text(start + pd.Timedelta(minutes=20), prior + 90, label, fontsize=7.8, color=INK2)
    r1, r0 = w1[w1.t == spike].iloc[0], w0[w0.t == spike].iloc[0]
    top.annotate(f"08-06 13시 스파이크 {r1.load_kw:,.0f} kW\n예측 {r1.forecast_kw:,.0f} kW (예측 못함)\n"
                 f"시드 1: 차익 방전(P/2) {r1.discharge_kw:,.0f} kW → 8~12월 청구 -{r1.discharge_kw:,.0f} kW\n"
                 f"시드 0: SoC {r0.soc_before:.2f}, 방전 0",
                 xy=(spike, r1.grid_kw), xytext=(spike + pd.Timedelta(hours=2), 19850 if SLIDES else 18300), fontsize=8, color=INK, va="top",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID), arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    top.set_ylabel("전력 (kW)")
    lo = min(w1.load_kw.min(), w1.grid_kw.min(), w0.grid_kw.min(), w1.forecast_kw.min())
    top.set_ylim(lo - 400, 20000 if SLIDES else 18900)  # 발표용: 주석 상자를 위로 올려 14~17시 선을 가리지 않게
    top.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    h, l = top.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965), fontsize=8.5)
    bot.plot(w0.t, w0.soc_before, color=INK, lw=1.5, ls="--", label="시드 0")
    bot.plot(w1.t, w1.soc_before, color=POLICY["rl"][1], lw=1.8, label="시드 1")
    bot.axvline(spike, color=INK2, lw=0.8)
    bot.set_ylim(0, 1)
    bot.set_yticks([0.1, 0.5, 0.9])
    bot.set_ylabel("SoC (시간 시작)")
    bot.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H시"))
    bot.xaxis.set_major_locator(matplotlib.dates.HourLocator(byhour=range(6, 21, 2)))
    bot.set_xlabel("2014-08-06 (수)")
    fig.suptitle("그림 4. 스파이크 날의 기준 RL (공장 C, 5% · 2시간, 2014) — 막은 시드도 방어가 아니라 차익 방전이 겹친 것",
                 x=0.0, ha="left", y=1.005, fontsize=11.5, fontweight="bold")
    save(fig, "fig4_spike_day_C.png",
         "회색 띠 = 여름 평일 최대부하 시간(10~12시, 13~17시). 시드 0은 10·11시(최대부하)에 차익 방전(행동 3·4)으로 배터리를 비웠고, 시드 1은 13시에 첫 방전(행동 3)을 했다. 13시 예측 13,842 kW는 두 시드의 청구 기준(16,856 · 16,380 kW, 7월 피크를 일부 깎은 값)보다 낮아 방어 신호가 없었다. 위: 전력, 아래: 시간 시작 SoC(같은 시간축, 단위가 달라 축을 나눔, 선 모양은 위와 같음). 13시에 피크 방어 행동(5번)을 고른 시드는 없었다.\n"
         "출처: outputs/final/B0-y1/final_C_s0 · s1/p05_h2/test_hourly.csv (year1, rl)")


# ---------------------------------------------------------------- 그림 7 학습 곡선
def fig7():
    margin13 = ref(2013)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.9 if SLIDES else 6.0))  # 발표용: 슬라이드 너비를 채우게 납작하게
    for j, f in enumerate(FACTORIES):
        ax = axes[0, j]
        runs = [pd.read_csv(OUT / f"1203_b0_y1/develop_{f}_s{s}/p05_h2/validation_history.csv") for s in range(3)]
        x = runs[0].episode.to_numpy() / 12
        y = np.array([man(r.year1_net_saving_won.to_numpy()) for r in runs])
        for k in range(3):
            ax.plot(x, y[k], color="#9dc8f7", lw=1, zorder=2, label="시드별" if k == 0 else None)
        mu, sd = y.mean(0), y.std(0, ddof=1)
        ax.fill_between(x, mu - sd, mu + sd, color=POLICY["rl"][1], alpha=0.15, lw=0, zorder=1, label="평균 ± 표준편차")
        ax.plot(x, mu, color=POLICY["rl"][1], lw=2, zorder=3, label="평균")
        mg = man(margin13.loc[(f, "p05_h2")].margin_year1_net_won)
        ax.axhline(mg, color=POLICY["margin"][1], lw=1.4, ls="--", zorder=2, label="마진 규칙")
        ax.set_title(f"공장 {f}", loc="left")
        ax.set_xlim(0.5, 20.5)
        ax.set_xticks([1, 5, 10, 15, 20])
        if j == 0:
            ax.set_ylabel("검증(2013) 순절감\n(만 원, 설치 첫해)")
        ax2 = axes[1, j]
        tr = []
        for s in range(3):
            t = pd.read_csv(OUT / f"final/B0-y1/final_{f}_s{s}/p05_h2/training.csv")
            tr.append(man(t.groupby("training_pass").net_saving_won.sum().to_numpy()))
            eps = t.groupby("training_pass").epsilon.min().to_numpy()
        tr = np.array(tr)
        px = np.arange(1, tr.shape[1] + 1)
        for k in range(3):
            ax2.plot(px, tr[k], color="#9dc8f7", lw=1, zorder=2)
        ax2.fill_between(px, tr.mean(0) - tr.std(0, ddof=1), tr.mean(0) + tr.std(0, ddof=1), color=POLICY["rl"][1], alpha=0.15, lw=0)
        ax2.plot(px, tr.mean(0), color=POLICY["rl"][1], lw=2, zorder=3)
        ax2.axhline(0, color=AXIS, lw=0.8)
        first = int(np.argmax(eps <= 0.0501)) + 1   # 전체 step의 80%(16회차 끝)에서 0.05 도달
        ax2.axvline(first + 0.5, color=INK2, lw=0.8)
        ax2.text(first, ax2.get_ylim()[0] * 0.92, f"ε 0.05 도달\n({first}회차 끝)", ha="right", va="bottom", fontsize=7.8, color=INK2)
        ax2.set_xlim(0.5, 20.5)
        ax2.set_xticks([1, 5, 10, 15, 20])
        ax2.set_xlabel("학습 회차")
        ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        if j == 0:
            ax2.set_ylabel("final 학습 회차 순절감\n(만 원, 2012~13 합, 탐험 포함)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.045 if SLIDES else 0.985))  # 발표용은 납작해서 위로 올려 제목과 안 겹치게
    fig.suptitle("그림 7. 학습 곡선 — 3~4회차 뒤로는 더 오르지 않는다 (C는 마진 규칙 수준, A는 피크 한 시간에 따라 출렁임)", x=0.0, ha="left", y=1.035,
                 fontsize=11.5, fontweight="bold")
    save(fig, "fig7_learning_curves.png",
         "출력 5% · 2시간. 위: develop(2012 학습)에서 회차마다 정책을 2013 설치 첫해로 평가. 아래: final(2012~13 학습) 회차별 학습 중 순절감(ε-탐험 포함, 2년 합). 띠 = 시드 3개 평균 ± 표준편차. 공장마다 y축 범위가 다르다. 보고는 마지막 모델로 하며 최고 체크포인트를 고르지 않았다.\n"
         "출처: outputs/1203_b0_y1/develop_*/p05_h2/validation_history.csv, outputs/final/B0-y1/final_*/p05_h2/training.csv (시드 3개)")


# ---------------------------------------------------------------- 그림 8 요금 분해
def fig8():
    r = ref(2014)
    comp_colors = {"energy": "#84b9f3", "demand": "#1757ac", "degr": "#c2c2c2"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0))
    cond = "p05_h2"
    for ax, f in zip(axes, FACTORIES):
        rows = []
        ann = {}
        for s in range(3):
            a = pd.read_csv(OUT / f"final/B0-y1/final_{f}_s{s}/{cond}/test_annual.csv")
            a = a[a.scenario == "year1"].set_index("policy")
            for p in ("rule_tou", "rule_percentile", "rl"):
                ann.setdefault(p, []).append(a.loc[p])
        def mean(p, k):
            return man(np.mean([x[k] for x in ann[p]]))
        for key, p in (("tou", "rule_tou"), ("pct", "rule_percentile")):
            rows.append(({"tou": "TOU" if SLIDES else "TOU\n규칙", "pct": "이동\n분위수"}[key], mean(p, "energy_saving_won"), mean(p, "demand_saving_won"), mean(p, "degradation_won"), mean(p, "net_saving_won")))
        row = r.loc[(f, cond)]
        rows.append(("마진\n규칙", man(row.margin_year1_energy_saving_won), man(row.margin_year1_demand_saving_won),
                     man(row.margin_year1_degradation_won), man(row.margin_year1_net_won)))
        mid = ann["rl"][int(np.argsort([x["net_saving_won"] for x in ann["rl"]])[1])]   # 순절감이 중앙값인 시드 (다른 장과 같은 중앙값)
        rows.append(("RL\n(중앙값)" if SLIDES else "기준 RL\n(중앙값 시드)", man(mid["energy_saving_won"]), man(mid["demand_saving_won"]), man(mid["degradation_won"]), man(mid["net_saving_won"])))
        ub, ud, un = man(row.upper_year1_bill_saving_won), man(row.upper_year1_demand_saving_won), man(row.upper_year1_net_won)
        rows.append(("상한" if SLIDES else "완전정보\n상한", ub - ud, ud, ub - un, un))  # 발표용: 이웃 라벨과 붙지 않게 짧게
        for i, (name, en, de, dg, net) in enumerate(rows):
            ax.bar(i, en, width=0.62, color=comp_colors["energy"], label="전력량요금 절감" if i == 0 else None, zorder=2)
            ax.bar(i, de, bottom=en, width=0.62, color=comp_colors["demand"], label="기본요금 절감" if i == 0 else None, zorder=2)
            ax.bar(i, -dg, width=0.62, color=comp_colors["degr"], hatch="////", edgecolor="white", lw=0, label="열화비 (-)" if i == 0 else None, zorder=2)
            ax.plot(i, net, marker="D", ms=6.5, color=INK, mec="white", mew=1.5, ls="none", zorder=4, label="순절감" if i == 0 else None)
        rl_net = [man(x["net_saving_won"]) for x in ann["rl"]]  # 기준 RL 순절감 시드 범위(최소~최대)
        ax.vlines(3 + 0.22, min(rl_net), max(rl_net), color=INK, lw=1.4, zorder=4, label="RL 순절감 시드 범위" if f == "A" else None)
        ax.hlines([min(rl_net), max(rl_net)], 3 + 0.17, 3 + 0.27, color=INK, lw=1.4, zorder=4)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xticks(range(len(rows)), [x[0] for x in rows], fontsize=8)
        ax.set_title(f"공장 {f} (5% · 2시간)", loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        top = max(en + de for _, en, de, _, _ in rows)
        ax.set_ylim(-max(dg for *_, dg, _ in rows) * 1.15, top * 1.18)
        for i, (name, en, de, dg, net) in enumerate(rows):
            ax.annotate(f"{net:,.0f}", xy=(i, net), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.8, color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)
    axes[0].set_ylabel("2014 설치 첫해 (만 원)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("그림 8. 요금 분해 — 실제 정책과 완전정보 상한의 차이는 대부분 기본요금 절감(진한 막대)이다",
                 x=0.0, ha="left", y=1.15, fontsize=11.5, fontweight="bold")
    save(fig, "fig8_bill_breakdown.png",
         "◆와 숫자 = 순절감(요금 절감 - 열화비 - 정산). 기준 RL은 순절감이 중앙값인 시드의 분해이고, 옆 세로선은 순절감의 시드 범위(최소~최대, 표준편차는 보고서 표 6-2). 공장마다 y축 범위가 다르다(출력이 공장 최대 부하의 5%). 위반은 모든 정책 0시간.\n"
         "출처: outputs/final/B0-y1/final_*/p05_h2/test_annual.csv, outputs/final/reference_lines.csv")


# ---------------------------------------------------------------- 그림 4b 학습된 정책
SPRING_FALL = (3, 4, 5, 9, 10)


def policy_hourly(factory, seed, cond, policy):
    h = pd.read_csv(OUT / f"final/B0-y1/final_{factory}_s{seed}/{cond}/test_hourly.csv",
                    usecols=["scenario", "policy", "timestamp", "price", "charge_kw", "discharge_kw"])
    h = h[(h.scenario == "year1") & (h.policy == policy)].copy()
    h["t"] = pd.to_datetime(h.timestamp)
    return h


def summer_weekday_profile(h):
    """여름(6~8월) 중 그달 최대부하 단가가 있는 날(평일)의 시각별 평균 배터리 출력(방전 +, 충전 -)."""
    s = h[h.t.dt.month.isin([6, 7, 8])].copy()
    s["d"] = s.t.dt.normalize()
    dmax = s.groupby("d").price.transform("max")
    mmax = s.groupby(s.t.dt.month).price.transform("max")
    s = s[dmax >= mmax - 0.01]
    return (s.discharge_kw - s.charge_kw).groupby(s.t.dt.hour).mean().reindex(range(24)).to_numpy(), s.d.nunique()


def fig4b():
    cond = "p05_h2"
    blue, green = POLICY["rl"][1], POLICY["tou"][1]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4))
    mo = np.arange(1, 13)
    for j, f in enumerate(FACTORIES):
        ax = axes[0, j]
        for m_ in SPRING_FALL:
            ax.axvspan(m_ - 0.5, m_ + 0.5, color="#f1f1f1", lw=0, zorder=0)
        rl = []
        for s in (0, 1, 2):
            m = pd.read_csv(OUT / f"final/B0-y1/final_{f}_s{s}/{cond}/test_monthly.csv")
            m = m[m.scenario == "year1"]
            rl.append(m[m.policy == "rl"].sort_values("month").discharge_kwh.to_numpy() / 1000)
            if s == 0:
                tou = m[m.policy == "rule_tou"].sort_values("month").discharge_kwh.to_numpy() / 1000
        rl = np.array(rl)
        sf = np.isin(mo, SPRING_FALL)
        share = [r[sf].sum() / r.sum() for r in rl]
        ax.plot(mo, tou, color=green, lw=1.3, marker="^", ms=5, mec="white", mew=0.8, label="TOU 규칙", zorder=3)
        ax.fill_between(mo, rl.min(0), rl.max(0), color=blue, alpha=0.18, lw=0, label="기준 RL 시드 범위", zorder=2)
        ax.plot(mo, rl.mean(0), color=blue, lw=1.8, marker="o", ms=5, mec="white", mew=0.8, label="기준 RL (시드 평균)", zorder=4)
        ax.set_title(f"공장 {f}", loc="left")
        ax.set_title(f"봄·가을 방전 비중\nTOU {tou[sf].sum() / tou.sum():.0%} · RL " + (f"{max(share):.1%}" if max(share) - min(share) < 0.0005 else f"{min(share):.1%}~{max(share):.1%}"),
                     loc="right", fontsize=7.6, fontweight="normal", color=INK2)
        ax.set_xticks(mo, [str(k) for k in mo])
        ax.set_ylim(bottom=0)
        if j == 0:
            ax.set_ylabel("월 방전량 (MWh)")
        ax.set_xlabel("월 (음영 = 봄·가을)", fontsize=8.5)

        ax = axes[1, j]
        for a, b in ((10, 12), (13, 17)):
            ax.axvspan(a - 0.5, b - 0.5, color="#f1f1f1", lw=0, zorder=0)
        prof = []
        for s in (0, 1, 2):
            pr, ndays = summer_weekday_profile(policy_hourly(f, s, cond, "rl"))
            prof.append(pr)
        prof = np.array(prof)
        tp, _ = summer_weekday_profile(policy_hourly(f, 0, cond, "rule_tou"))
        hrs = np.arange(24)
        ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
        ax.plot(hrs, tp, color=green, lw=1.3, marker="^", ms=4, mec="white", mew=0.6, zorder=3)
        ax.fill_between(hrs, prof.min(0), prof.max(0), color=blue, alpha=0.18, lw=0, zorder=2)
        ax.plot(hrs, prof.mean(0), color=blue, lw=1.8, zorder=4)
        step = 6 if SLIDES else 3  # 발표용은 글자가 커서 6시간 간격
        ax.set_xticks(range(0, 24, step), [f"{k}시" for k in range(0, 24, step)])
        ax.set_xlim(-0.5, 23.5)
        ax.set_xlabel(f"시각 (여름 평일 {ndays}일 평균, 음영 = 최대부하)", fontsize=8.5)
        if j == 0:
            ax.set_ylabel("배터리 출력 (kW, 방전 +)" if SLIDES else "평균 배터리 출력 (kW)\n방전 + / 충전 -")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("그림 4b. 에이전트가 배운 것 — 봄·가을에는 방전을 거의 끄고, 여름 평일에는 경부하 충전 · 최대부하 방전 (2014, 5% · 2시간)",
                 x=0.0, ha="left", y=1.035, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig4b_learned_policy.png",
         "위: 월별 방전량. 봄·가을(3~5 · 9~10월)에는 최대 · 경부하 단가 차가 충전 손실과 열화비보다 작다. TOU 규칙은 계절과 무관하게 같은 운전을 하지만, "
         "RL은 규칙 없이 보상만으로 이 계절 방전을 거의 끈다. 아래: 여름 평일(그달 최대부하 단가가 있는 날)의 시각별 평균 배터리 출력. "
         "둘 다 밤 경부하에 충전하고 최대부하에 방전한다. TOU는 오전 최대부하(10 · 11시)에 대부분을 쓰고, RL은 일부를 오후 최대부하(13~16시)로 나눈다(C에서 뚜렷). 띠 = 시드 3개의 최소~최대. 공장마다 y축 범위가 다르다.\n"
         "출처: outputs/final/B0-y1/final_*_s0~2/p05_h2/test_monthly.csv, test_hourly.csv (year1)")


# ---------------------------------------------------------------- 그림 5 강건성
def fig5():
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    r = pd.read_csv(OUT / "final/robust_final_summary.csv")
    perts = [("eta_0.78", "효율\n0.78"), ("eta_0.88", "효율\n0.88"), ("load_x0.90", "부하\n×0.90"),
             ("load_x0.99", "부하\n×0.99"), ("load_x1.01", "부하\n×1.01"), ("load_x1.10", "부하\n×1.10")]
    cells = [(f, c) for f in FACTORIES for c in CONDS]
    cmap = LinearSegmentedColormap.from_list("div", ["#b8452c", "#f4f4f4", "#2c6db0"])
    norm = TwoSlopeNorm(vmin=-75, vcenter=0, vmax=75)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9))
    for ax, (var, title) in zip(axes, [("B0-y1", "기준 RL (시드 3개 중앙값)"), ("rule_margin", "마진 규칙")]):
        sub = r[r.variant == var].set_index(["factory", "condition", "perturbation"])
        Z = np.array([[sub.loc[(f, c, p)].m2_change_pct for p, _ in perts] for f, c in cells])
        base = [sub.loc[(f, c, "base")].m2_median_man for f, c in cells]
        ax.imshow(np.clip(Z, -75, 75), cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(cells)):
            for k in range(len(perts)):
                v = Z[i, k]
                txt = "0" if abs(v) < 0.5 else f"{v:+.0f}"
                ax.text(k, i, txt, ha="center", va="center", fontsize=8.2, color="white" if abs(v) > 40 else INK)
        ax.set_xticks(range(len(perts)), [p[1] for p in perts])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(cells)), [f"{f} {HOURS[c]}  ({b:,.0f})" for (f, c), b in zip(cells, base)])
        ax.grid(False)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for y in (2.5, 5.5):
            ax.axhline(y, color="white", lw=3)
        ax.axvline(1.5, color="white", lw=3)
        ax.set_title(title, loc="left", pad=34)
    fig.suptitle("그림 5. 강건성 (2014, 재학습 없이 조건만 바꿈) — 부하 ±1%에는 대부분 그대로, C 2시간의 RL 우위만 무너진다",
                 x=0.0, ha="left", y=1.03, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig5_robustness.png",
         "칸 숫자 = 기준 조건 대비 순절감(M2) 변화율(%), 색은 ±75%에서 포화(빨강 = 감소, 파랑 = 증가). 행 이름 괄호 = 기준 조건 M2(만 원). "
         "부하 ×0.90에서 A가 크게 줄어드는 것은 피크가 직전 해 이월 피크 아래로 내려가 청구가 잠기기 때문이다. 위반은 모든 조건 0.\n"
         "출처: outputs/final/robust_final_summary.csv")


# ---------------------------------------------------------------- 그림 6 비용 민감도
def fig6():
    s = pd.read_csv(OUT / "final/sensitivity_final.csv")
    cost = [("cost_x0.5", 0.5), ("cost_x0.7", 0.7), ("cost_x0.9", 0.9), ("base", 1.0), ("cost_x1.1", 1.1), ("cost_x1.3", 1.3)]
    other = [("base", "기준\n(PNNL 2021)"), ("pnnl_2030", "PNNL 2030\n전망 단가"), ("discount_3", "할인율\n3%"),
             ("discount_8", "할인율\n8%"), ("no_residual", "잔존가치\n제외")]
    if SLIDES:  # 발표용: 좁은 칸에서 이웃 글자와 겹치지 않게
        other[0], other[1] = ("base", "기준"), ("pnnl_2030", "2030\n전망")
    series = [("upper_breakeven", "완전정보 상한", INK, "D", False, "-"),
              ("margin_breakeven", "마진 규칙", POLICY["margin"][1], "s", True, "-"),
              ("rl_breakeven_max", "기준 RL 최고 시드", POLICY["rl"][1], "o", False, "--"),
              ("rl_breakeven_median", "기준 RL (시드 중앙값)", POLICY["rl"][1], "o", True, "-")]

    def best(sc, col):
        g = s[s.scenario == sc]
        i = g[col].idxmax()
        return g.loc[i, col], f"{g.loc[i, 'factory']} {HOURS[g.loc[i, 'condition']]}"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1]))
    for ax in (a1, a2):
        ax.axhline(1, color=INK, lw=1.0, ls=":", zorder=1)
    a1.text(1.32, 1.02, "본전 (설치비율 1 = NPV 0)", fontsize=8, color=INK, va="bottom", ha="right")
    where = {}
    for col, name, color, mk, filled, ls in series:
        ys = [best(sc, col)[0] for sc, _ in cost]
        where[name] = {best(sc, col)[1] for sc, _ in cost}
        xs = [x for _, x in cost]
        a1.plot(xs, ys, color=color, lw=1.3, ls=ls, zorder=2)
        a1.plot(xs, ys, ls="none", marker=mk, ms=7 if not filled else 8, mfc=color if filled else "white",
                mec="white" if filled else color, mew=1.2 if filled else 1.6, label=name, zorder=3)
        for k, (sc, lab) in enumerate(other):
            v = best(sc, col)[0]
            off = {"완전정보 상한": -0.21, "마진 규칙": -0.07, "기준 RL 최고 시드": 0.07, "기준 RL (시드 중앙값)": 0.21}[name]
            a2.plot(k + off, v, ls="none", marker=mk, ms=7 if not filled else 8, mfc=color if filled else "white",
                    mec="white" if filled else color, mew=1.2 if filled else 1.6, zorder=3)
    up05 = best("cost_x0.5", "upper_breakeven")[0]
    rb05 = best("cost_x0.5", "rl_breakeven_max")[0]
    mg05 = best("cost_x0.5", "margin_breakeven")[0]
    a1.annotate(f"설치비 절반: 상한 {up05:.2f}\n(9칸 중 4칸 ≥ 1)", xy=(0.5, up05), xytext=(0.6, 1.2), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a1.annotate(f"설치비 절반에서도 실제 정책은 1 미만\n마진 규칙 {mg05:.2f} · RL 최고 시드 {rb05:.2f}", xy=(0.5, mg05), xytext=(0.56, 0.06),
                fontsize=8, color=INK, va="bottom", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a1.set_xticks([x for _, x in cost], ["×0.5", "×0.7", "×0.9", "×1.0\n(기준)", "×1.1", "×1.3"])
    a1.set_xlabel("설치비 배수 (PNNL 2021 단가 기준)")
    a1.set_ylabel("본전 설치비율 (9칸 중 최고 칸)")
    a1.set_title("설치비를 바꿀 때", loc="left")
    a2.set_xticks(range(len(other)), [lab for _, lab in other])
    a2.set_xlim(-0.6, len(other) - 0.4)
    a2.set_title("다른 경제성 가정 (설치비 기준)", loc="left")
    a1.set_ylim(0, 1.32)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("그림 6. 비용 민감도 (2014, 출력 5%) — 설치비가 절반이 되어도 실제 운영 정책은 본전에 못 미친다",
                 x=0.0, ha="left", y=1.04, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig6_cost_sensitivity.png",
         "본전 설치비율 = 15년 절감의 현재가치 ÷ 설치비(주 값 year1: 설치 첫해 절감을 15년 반복하는 보수적 계산, 할인율 5%. 낙관적 참고값 mixed는 그림 9). 각 정책의 9칸(공장 × 1·2·4시간) 중 가장 높은 칸만 표시했다 "
         f"(상한 {'·'.join(sorted(where['완전정보 상한']))}, 마진 규칙 {'·'.join(sorted(where['마진 규칙']))}, RL 최고 시드 {'·'.join(sorted(where['기준 RL 최고 시드']))}).\n"
         "출처: outputs/final/sensitivity_final.csv, sensitivity_final_summary.csv")


# ---------------------------------------------------------------- 그림 9 크기와 본전 (H3)
def fig9():
    r = ref(2014)
    x = np.array([0, 1, 2])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    for ax, f in zip(axes, FACTORIES):
        rows = [r.loc[(f, c)] for c in CONDS]
        up = np.array([q.upper_breakeven for q in rows])
        upm = np.array([q.upper_breakeven_mixed for q in rows])   # 참고: 1년차 year1 + 2~15년차 steady
        mg = np.array([q.margin_breakeven for q in rows])
        rm = np.array([q.rl_breakeven_median for q in rows])
        lo = np.array([q.rl_breakeven_min for q in rows])
        hi = np.array([q.rl_breakeven_max for q in rows])
        ax.axhline(1, color=INK, lw=1.0, ls=":", zorder=1)
        ax.plot(x, upm, color="#8c8c8c", lw=1.1, ls="--", zorder=2)
        ax.plot(x, upm, ls="none", marker="D", ms=6, mfc="white", mec="#8c8c8c", mew=1.3, zorder=3,
                label="완전정보 상한 (mixed 참고: 2년 차부터 자기 피크 이월)" if f == "A" else None)
        ax.plot(x, up, color=INK, lw=1.2, zorder=2)
        ax.plot(x - 0.16, mg, color=POLICY["margin"][1], lw=1.2, zorder=2)
        ax.plot(x + 0.16, rm, color=POLICY["rl"][1], lw=1.2, zorder=2)
        ax.vlines(x + 0.16, lo, hi, color=POLICY["rl"][1], lw=1.6, zorder=3)
        for k in range(3):
            policy_marker(ax, x[k], up[k], "upper", label="완전정보 상한 (year1, 주 값)" if k == 0 else None)
            policy_marker(ax, x[k] - 0.16, mg[k], "margin", label="마진 규칙" if k == 0 else None)
            policy_marker(ax, x[k] + 0.16, rm[k], "rl", label="기준 RL (시드 중앙값, 선 = 범위)" if k == 0 else None)
        ax.annotate(f"{up[0]:.2f}", xy=(x[0], up[0]), xytext=(-8, 6), textcoords="offset points", ha="right", fontsize=7.8, color=INK)
        ax.annotate(f"{up[2]:.2f}", xy=(x[2], up[2]), xytext=(8, 6), textcoords="offset points", ha="left", fontsize=7.8, color=INK)
        ax.annotate(f"{upm[0]:.2f}", xy=(x[0], upm[0]), xytext=(10, 2), textcoords="offset points", ha="left", va="bottom",
                    fontsize=7.8, color=INK2)
        ax.set_xticks(x, ["1시간", "2시간", "4시간"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(f"공장 {f}", loc="left")
    axes[0].set_ylabel("본전 설치비율 (기준 설치비)")
    axes[0].set_ylim(0, 1.2)
    axes[0].text(2.45, 1.01, "본전", fontsize=8, color=INK, va="bottom", ha="right")
    h, l = axes[0].get_legend_handles_labels()
    order = [1, 0, 2, 3]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    fig.suptitle("그림 9. 크기와 본전 (2014, 출력 5%) — 피크까지 줄이면 1시간, 차익 위주면 4시간이 유리. 실제 정책은 모두 본전 아래",
                 x=0.0, ha="left", y=1.2, fontsize=11.5, fontweight="bold")
    save(fig, "fig9_size_breakeven.png",
         "같은 출력에서 용량만 1·2·4시간으로 바꿨다. 상한(완전정보 LP)은 피크를 줄이는 몫이 커서 짧은 배터리가 유리하고, 마진 규칙은 차익 위주라(2014년 A와 C 4시간은 기본요금도 일부 줄임) kWh당 설치비가 싼 긴 배터리가 유리하다(H3). "
         "기준 RL은 C 2시간이 가장 높지만 그 절감은 한 시간에 달려 있다(그림 4). 주 값(year1)은 15년 모두 설치 첫해 절감을 반복하는 보수적 계산이고, "
         "mixed(회색 점선)는 2년 차부터 자기 ESS 피크가 이월되지만 같은 해 부하가 되풀이된다고 보는 낙관적 참고값이다(사전 등록). mixed에서는 완전정보 1시간만 본전을 넘고, "
         "실제 정책은 mixed에서도 최고 0.53(마진 규칙 C 4시간)이다. 검정 숫자 = year1 상한의 1 · 4시간 값, 회색 숫자 = mixed 1시간 값.\n"
         "출처: outputs/final/reference_lines.csv (upper_breakeven, upper_breakeven_mixed, margin_breakeven, rl_breakeven_*)")


# ---------------------------------------------------------------- 그림 9r RL만 (발표 RQ3: 실제로 돌릴 RL로 크기 고르기)
def fig9r():
    r = ref(2014)
    x = np.array([0, 1, 2])
    col = POLICY["rl"][1]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    pick = {"A": None, "B": 2, "C": 1}   # 중앙값 최고 칸 (A는 세 칸 차이가 시드 범위 안)
    notes = {"A": "세 크기 차이 없음", "B": "4시간이 최고", "C": "2시간 최고 · 한 시간 의존" + chr(10) + "안정적으로는 4시간"}
    for ax, f in zip(axes, FACTORIES):
        rows = [r.loc[(f, c)] for c in CONDS]
        rm = np.array([q.rl_breakeven_median for q in rows])
        lo = np.array([q.rl_breakeven_min for q in rows])
        hi = np.array([q.rl_breakeven_max for q in rows])
        ax.axhline(1, color=INK, lw=1.0, ls=":", zorder=1)
        ax.plot(x, rm, color=col, lw=1.2, zorder=2)
        ax.vlines(x, lo, hi, color=col, lw=2.2, alpha=0.45, zorder=2)
        for k in range(3):
            big = pick[f] == k
            ax.plot(x[k], rm[k], marker="o", ls="none", ms=10 if big else 7, mfc=col, mec="white", mew=1.2, zorder=4,
                    label="기준 RL (시드 3개 중앙값, 선 = 범위)" if (f == "A" and k == 0) else None)
            ax.annotate(f"{rm[k]:.2f}", xy=(x[k], max(hi[k], rm[k])), xytext=(0, 5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=9, color=INK, fontweight="bold" if big else "normal")
        ax.text(0.03, 0.62, notes[f], transform=ax.transAxes, fontsize=9, color=col, va="top", fontweight="bold")
        ax.set_xticks(x, ["1시간", "2시간", "4시간"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(f"공장 {f}", loc="left")
    axes[0].set_ylabel("본전 설치비율 (2021 설치비)")
    axes[0].set_ylim(0, 1.08)
    axes[2].text(2.45, 1.01, "본전 1.0", fontsize=8.5, color=INK, va="bottom", ha="right")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("그림 9r. 기준 RL로 고른 크기 (2014, 출력 5%) — 모두 본전 아래", x=0.0, ha="left", y=1.14, fontsize=11.5, fontweight="bold")
    save(fig, "fig9r_rl_size.png",
         "기준 RL(시드 3개)의 본전 설치비율 = 15년 절감 현재가치 ÷ 설치비(year1). 큰 점 = 공장별로 고를 크기. "
         "C 2시간은 2014-08-06 13시 한 시간의 차익 방전에 의존(부하 ×0.99에 −72%)." + chr(10) +
         "출처: outputs/final/reference_lines.csv (rl_breakeven_*)")

# ---------------------------------------------------------------- 그림 9s RL 연 순절감액 (발표 RQ3: ESS 없을 때 대비)
def fig9s():
    m = rl_metrics(2014)
    m = m[m.variant == "B0-y1"]
    x = np.array([0, 1, 2])
    col = POLICY["rl"][1]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, f in zip(axes, FACTORIES):
        vals = [man(m[(m.factory == f) & (m.condition == c)].m2_y1_net_won.to_numpy()) for c in CONDS]
        med = np.array([np.median(v) for v in vals])
        lo = np.array([v.min() for v in vals])
        hi = np.array([v.max() for v in vals])
        ax.bar(x, med, width=0.55, color=col, alpha=0.55, zorder=2, label="막대 = 시드 3개 중앙값" if f == "A" else None)
        for k, v in enumerate(vals):   # n = 3이라 막대 + 범위선 대신 시드 값을 모두 점으로 보여 준다
            ax.plot(x[k] + np.array([-0.12, 0.0, 0.12])[:len(v)], np.sort(v), marker="o", ls="none", ms=6.5, mfc=INK, mec="white",
                    mew=1.0, zorder=4, label="점 = 시드 하나" if (f == "A" and k == 0) else None)
        top = max(hi.max(), med.max())
        for k in range(3):
            if hi[k] > med[k] * 1.3:   # 시드 하나가 멀리 튀면(B 4시간) 중앙값 숫자를 막대 왼쪽에 둬 튄 점의 값으로 읽히지 않게
                ax.annotate(f"{med[k]:,.0f}", xy=(x[k] - 0.3, med[k]), xytext=(-3, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=9.5, color=INK, fontweight="bold")
            else:
                ax.annotate(f"{med[k]:,.0f}", xy=(x[k], max(hi[k], med[k])), xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9.5, color=INK, fontweight="bold")
        ax.set_ylim(0, top * 1.22)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xticks(x, ["1시간", "2시간", "4시간"])
        ax.set_title(f"공장 {f}", loc="left")
    axes[0].set_ylabel("연 순절감 (만 원, ESS 없을 때 대비)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("그림 9s. 기준 RL의 연 순절감액 (2014 설치 첫해, 출력 5%) — 공장마다 세로축이 다르다", x=0.0, ha="left", y=1.14,
                 fontsize=11.5, fontweight="bold")
    save(fig, "fig9s_rl_saving.png",
         "순절감 = ESS 없을 때 요금 − ESS 쓸 때 요금 − 열화비 − 정산. 막대 = 시드 3개 중앙값, 점 = 시드별 값. 공장마다 세로축 범위가 다르다." + chr(10) +
         "출처: outputs/final/metrics_B0-y1.csv (m2_y1_net_won)")

# ---------------------------------------------------------------- 그림 10 RL 개선 5종
def fig10():
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    j = pd.read_csv(OUT / "1204_compare/judge_cells.csv")
    summ = pd.read_csv(OUT / "1204_compare/judge_summary.csv").set_index("variant")
    vs = ["K1", "K2", "K3", "K4", "K5"]
    desc = {"K1": "K1 래칫 달 SoC 50% 예비", "K2": "K2 정격 1시간 예비 + 예측 해제", "K3": "K3 4시간 앞 예측 추가",
            "K4": "K4 LP-MPC 방어 + RL 차익", "K5": "K5 손실 Huber → MSE"}
    if SLIDES:  # 발표용: 내부 이름 없이 읽히게
        desc = {"K1": "K1 래칫 달에 SoC 50% 남기기", "K2": "K2 정격 1시간분 남기기", "K3": "K3 4시간 앞 예측 추가",
                "K4": "K4 피크는 LP-MPC, 차익은 RL", "K5": "K5 손실 Huber → MSE"}
    cells = [(f, c) for f in FACTORIES for c in CONDS]

    def seeds(v):
        return np.array([float(x) for x in str(v).split(" / ")])

    D = np.zeros((len(vs), len(cells)))
    fail = np.zeros_like(D, dtype=bool)
    for a, v in enumerate(vs):
        failed = str(summ.loc[v, "c1_failed"]).split()
        for b, (f, c) in enumerate(cells):
            row = j[(j.variant == v) & (j.factory == f) & (j.condition == c)].iloc[0]
            D[a, b] = row.m2_median - np.median(seeds(row.base_m2_y1_man))
            fail[a, b] = f"{f}h{c.split('_h')[1]}" in failed
    fig = plt.figure(figsize=(12.2 if SLIDES else 10.5, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[3.1 if SLIDES else 2.3, 1, 1], wspace=0.35)  # 발표용: 칸 숫자가 읽히게 히트맵을 넓게
    ax = fig.add_subplot(gs[0])
    cmap = LinearSegmentedColormap.from_list("div", ["#b8452c", "#f4f4f4", "#2c6db0"])
    ax.imshow(D, cmap=cmap, norm=SymLogNorm(linthresh=30, vmin=-3000, vmax=3000), aspect="auto")
    for a in range(len(vs)):
        for b in range(len(cells)):
            v = D[a, b]
            ax.text(b, a, f"{v:+,.0f}" if abs(v) >= 0.5 else "0", ha="center", va="center", fontsize=7.6,
                    color="white" if abs(v) > 600 else INK)
            if fail[a, b]:
                ax.add_patch(plt.Rectangle((b - 0.47, a - 0.45), 0.94, 0.9, fill=False, ec=INK, lw=1.4))
    ax.set_xticks(range(len(cells)), [f"{f}\n{HOURS[c][0]}h" for f, c in cells])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(vs)), [desc[v] for v in vs], fontsize=8.5)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for xline in (2.5, 5.5):
        ax.axvline(xline, color="white", lw=3)
    ax.set_title("개선안과 기준 RL의 차이 · 2013 순절감 중앙값 (만 원)" if SLIDES else "순절감(M2) 중앙값 - 기준 RL 중앙값 (만 원)",
                 loc="left", pad=30, fontsize=9.5)

    cand = "#7a5ba6"
    for k, (v, rule) in enumerate((("K1", "S3_r0.5"), ("K2", "S3_rated"))):
        axk = fig.add_subplot(gs[k + 1])
        for b, c in enumerate(CONDS):
            row = j[(j.variant == v) & (j.factory == "C") & (j.condition == c)].iloc[0]
            sv = seeds(row.m2_y1_man)
            axk.plot(np.full(3, b) + np.array([-0.12, 0, 0.12]), sv, ls="none", marker="o", ms=6, mfc=cand, mec="white", mew=0.8,
                     label=f"{v} 시드 3개" if b == 0 else None, zorder=3)
            axk.plot([b - 0.3, b + 0.3], [row.rule_m2_y1_man] * 2, color=INK, lw=2.2, zorder=2,
                     label="같은 구조 규칙 (학습 없음)" if b == 0 else None)
            bm = seeds(row.base_m2_y1_man)
            axk.plot([b - 0.3, b + 0.3], [np.median(bm)] * 2, color=POLICY["rl"][1], lw=1.4, ls="--", zorder=1,
                     label="기준 RL 중앙값" if b == 0 else None)
        axk.set_xticks(range(3), ["C 1h", "C 2h", "C 4h"])
        axk.set_xlim(-0.6, 2.6)
        axk.set_ylim(-200, 6300)
        axk.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v_, _: f"{v_:,.0f}"))
        axk.set_title(f"{v} · 공장 C" if SLIDES else f"{v} vs {rule} (공장 C)", loc="left", fontsize=9.5)
        if k == 0:
            axk.set_ylabel("2013 순절감 (만 원)" if SLIDES else "2013 순절감 M2 (만 원)")
        axk.legend(loc="upper left", fontsize=7.2, handlelength=1.4, borderaxespad=0.2)
    fig.suptitle("그림 10. RL 개선 5종 (2013 검증, 결과 전에 정한 기준) — 통과 0개, C의 큰 절감은 학습 없는 같은 구조 규칙과 같다",
                 x=0.0, ha="left", y=1.06, fontsize=11.5, fontweight="bold")
    save(fig, "fig10_improvements.png",
         "왼쪽: 굵은 테두리 = 통과 기준 ①(M2 중앙값 ≥ 기준 RL 최솟값) 실패 칸. 파랑 = 기준 RL보다 큼, 빨강 = 작음(색은 대칭 로그 척도, 숫자가 실제 값). "
         "K1 · K2의 C 칸 절감은 모두 2013-08-05 17시 한 시간에 달려 있다(D5 = 0). 오른쪽: 예비량 구조만 같은 규칙(S3)이 학습 없이 같은 크기를 얻는다. 위반은 모두 0.\n"
         "출처: outputs/1204_compare/judge_cells.csv, judge_summary.csv")


# ---------------------------------------------------------------- 그림 11 MDP 구조도
def fig11():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig = plt.figure(figsize=(11, 6.0), slide_scale=False)  # 글상자 위치가 그림 좌표라 축소하지 않음
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc="#f6f6f6", ec=AXIS, title_color=INK, fs=8.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=1.0))
        ax.text(x + 1.3, y + h - 1.3, title, fontsize=9.8, fontweight="bold", color=title_color, va="top")
        ax.text(x + 1.3, y + h - 5.4, "\n".join(lines), fontsize=fs, color=INK, va="top", linespacing=1.55)

    box(1, 33, 36, 21, "환경 (시뮬레이터)", [
        "· 공장 부하: A · B · C 2012~2014 시간별 kWh",
        "· 요금: 산업용(을) 고압A 선택Ⅱ (2021)",
        "    전력량 = 시간대 단가 × 수전 kWh",
        "    기본요금 = 8,320원 × max(당월 피크,",
        "        직전 11개월 래칫 달 피크, 계약 30%)",
        "· ESS: LFP, SoC 10~90%, 왕복 효율 83%,",
        "    열화비 약 62원/kWh, 역송 금지",
        "· 1 step = 1시간, 에피소드 = 1년 (8,760 step)"])
    box(63, 33, 36, 21, "에이전트: Dueling Double DQN + PER", [
        "· Q(s, a) = V(s) + A(s, a) - 평균 A",
        "· 신경망 50 → 128 → 128 → V, A(6)",
        "· Double: 온라인망이 고르고 타깃망이 평가",
        "· PER α 0.6 · β 0.4→1, Huber 손실",
        "· ε 1 → 0.05 (학습의 80%까지), γ = 1",
        "· 모든 칸 · 공장 · 후보에 같은 값 (튜닝 없음)",
        "· 시드 0 · 1 · 2, 결정적 연산 (재현 바이트 일치)"], fc="#eef5fd", ec="#9cc3ee")

    def arrow(x0, x1, y, label, color=INK):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=color))
        ax.text((x0 + x1) / 2, y + 0.9, label, ha="center", va="bottom", fontsize=8.6, color=INK)

    arrow(38.5, 61.5, 49.5, "상태 s_t (50차원)")
    arrow(61.5, 38.5, 43, "행동 a_t (6개 중 하나)", color=POLICY["rl"][1])
    arrow(38.5, 61.5, 36.5, "보상 r_t (원 ÷ 10,000)")

    box(1, 1, 31, 29, "상태 s_t: 시간 시작에 아는 것만", [
        "· 시각 sin·cos, 요일 7, 계절 3, 월 sin·cos   14",
        "· 이번 달 남은 시간, 기본요금 계량 여부   2",
        "· 직전 4시간 부하, 오늘 평균   5",
        "· SoC, 현재 단가   2",
        "· 1시간 앞 예측 (τ 0.95 분위수)   1",
        "· 당월 피크 4 + 직전 11개월 피크 22   26",
        "   (ESS 운영 · 원래 운영 각각, 래칫 기준선)"], fs=8.1)
    box(34, 1, 31, 29, "행동 a_t (6개)와 보상 r_t", [
        "0 · 1   충전 P · P/2",
        "2        대기",
        "3 · 4   방전 P/2 · P",
        "5        피크 방어: 방전 min(P, 예측 - 청구 피크)",
        "          (예측 ≤ 청구 피크면 대기와 같음)",
        "r_t = 원래 요금 - ESS 요금 - 열화비 - 연말 정산",
        "    합계 = 실제 연간 순절감 (γ = 1)",
        "SoC 한도는 마스킹, 정격 · 역송은 클리핑, 벌점 없음"], fs=8.1)
    box(67, 1, 32, 29, "정보 구조 (방식 B)", [
        "결정에 쓰는 것: 직전 완료 시간까지의 부하,",
        "  달력, SoC, 청구 이력, 1시간 앞 예측",
        "결정에 안 쓰는 것: 그 시간의 실제 부하",
        "  (상태 · 행동 · 진단 어디에도 넣지 않음)"], fs=8.1)
    ax.text(68.3, 3.2, "예측기: 선형 분위수 회귀, 학습 연도로만 적합", fontsize=8.1, color=INK, va="bottom")
    # 방식 B 시간선
    y0 = 8.8
    ax.add_patch(FancyArrowPatch((69, y0), (97, y0), arrowstyle="-|>", mutation_scale=12, lw=1.1, color=INK2))
    for xx, lab in ((71, "t 시작\n상태 관측 · 결정"), (83, "t 동안\n실제 부하 (모름)"), (95, "t 끝\n요금 · 보상")):
        ax.plot([xx, xx], [y0 - 0.8, y0 + 0.8], color=INK2, lw=1.1)
        ax.text(xx, y0 + 1.4, lab, ha="center", va="bottom", fontsize=7.6, color=INK)
    ax.text(0.5, 57.6, "그림 11. MDP와 학습 구조 — 시간 시작에 아는 정보로 결정하고, 보상의 합은 실제 요금 절감과 같다",
            fontsize=11.5, fontweight="bold", va="top")
    save(fig, "fig11_mdp_structure.png",
         "P = 정격 출력(2012 최대 부하의 5%). 래칫 이월분 기본요금은 매월 첫 시간 보상에 넣어 보상 합이 실제 월 요금과 같다. 연말 SoC 50% 미달분은 경부하 단가 ÷ 효율로 정산한다.\n"
         "출처: 보고서 2 · 3절, rl_project 설정 파일 (settings.json)")


# ---------------------------------------------------------------- 그림 12 래칫 요금 설명
def fig12():
    cols = ["scenario", "policy", "timestamp", "load_kw", "measured", "base_demand_won"]
    h13 = pd.read_csv(OUT / "1203_b0_y1/develop_C_s0/p05_h2/validation_hourly.csv", usecols=cols)
    h14 = pd.read_csv(OUT / "final/B0-y1/final_C_s0/p05_h2/test_hourly.csv", usecols=cols)
    h = pd.concat([h13, h14])
    h = h[(h.scenario == "year1") & (h.policy == "rl")].copy()
    h["t"] = pd.to_datetime(h.timestamp)
    w = h[(h.t >= "2013-08-01") & (h.t < "2014-08-01")].sort_values("t")
    meas = w[w.measured.astype(bool)]
    sp = meas.loc[meas.load_kw.idxmax()]
    demand_sum = w.base_demand_won.sum()
    m13, m14 = monthly(2013, "C"), monthly(2014, "C")
    mm = pd.concat([m13[m13.month >= 8].assign(year=2013), m14[m14.month <= 7].assign(year=2014)])
    mm["t"] = pd.to_datetime(dict(year=mm.year, month=mm.month, day=15))
    print("fig12 check: spike", sp.t, round(sp.load_kw, 1), "demand won sum", round(demand_sum),
          "formula", round(8320 * mm.base_billing_peak_kw.sum()), "billing peaks", mm.base_billing_peak_kw.round(1).unique())

    fig, (top, bot) = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1]))
    top.plot(w.t, w.load_kw, color="#a9a9a9", lw=0.35, zorder=1, label="시간별 부하 (8,760시간)")
    top.axhline(sp.load_kw, color=INK, lw=1.0, ls="--", zorder=2)
    top.plot([sp.t], [sp.load_kw], ls="none", marker="o", ms=8, mfc=POLICY["margin"][1], mec="white", mew=1.2, zorder=3,
             label="기본요금 계량 시간의 연중 최대")
    top.annotate(f"{sp.t:%Y-%m-%d} {sp.t.hour}시  {sp.load_kw:,.0f} kW\n이 한 시간이 그 달부터 12개월의 요금적용전력",
                 xy=(sp.t, sp.load_kw), xytext=(sp.t + pd.Timedelta(days=45), sp.load_kw - 1200), fontsize=8.4, color=INK, va="top",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID), arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    top.set_ylabel("부하 (kW)")
    top.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


    own, bill = mm.base_month_peak_kw.to_numpy(), mm.base_billing_peak_kw.to_numpy()
    gap = bill > own + 1
    bot.bar(mm.t[gap], (bill - own)[gap], bottom=own[gap], width=18, color="#dcdcdc", lw=0, zorder=1,
            label="이월로 잠긴 차이 (그달 피크를 줄여도 요금 불변)")
    bot.plot(mm.t, bill, color=INK, lw=2, drawstyle="steps-mid", zorder=3, label="청구 기준 피크 (래칫)")
    bot.plot(mm.t, own, color=INK2, lw=1.2, marker="o", ms=4.5, mfc="white", zorder=4, label="그달 자기 피크 (계량 시간)")
    rmonths = mm[mm.month.isin([12, 1, 2, 7, 8, 9])]
    for tt in rmonths.t:
        bot.text(tt, own.min() - 700, "래칫 달", ha="center", va="top", fontsize=7, color=INK2)
    bot.set_ylim(own.min() - 1500, bill.max() + 800)
    bot.set_ylabel("월 피크 (kW)")
    bot.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    h1, l1 = top.get_legend_handles_labels()
    h2, l2 = bot.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.975), fontsize=8.2)
    bot.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m"))
    bot.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    plt.setp(bot.get_xticklabels(), fontsize=8)
    fig.suptitle(f"그림 12. 래칫 기본요금 — 8,760시간 중 한 시간({sp.t:%Y-%m-%d} {sp.t.hour}시)이 그 달부터 12개월 기본요금을 정했다 (공장 C, 원래 운영)",
                 x=0.0, ha="left", y=1.0, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    save(fig, "fig12_ratchet_explainer.png",
         "요금적용전력 = max(당월 중간 · 최대부하 시간 최대수요, 직전 11개월 중 래칫 달(12 · 1 · 2 · 7 · 8 · 9월) 최대수요, 계약전력의 30%). "
         f"이 기간 기본요금 합계 {demand_sum / 1e8:,.1f}억 원은 모두 이 한 시간의 {sp.load_kw:,.0f} kW로 정해졌다. "
         "그달 피크를 ESS로 깎아도 청구는 그대로인 달이 11개월이다.\n"
         "출처: outputs/1203_b0_y1/develop_C_s0/p05_h2/validation_hourly.csv, outputs/final/B0-y1/final_C_s0/p05_h2/test_hourly.csv, *_monthly.csv (원래 운영 열)")


if __name__ == "__main__":
    figs = {"1": fig1, "2": fig2, "2s": lambda: fig2((2013,), "fig2_ratchet_spike_2013.png"), "3": fig3, "4": fig4, "4b": fig4b, "5": fig5, "6": fig6, "7": fig7, "8": fig8,
            "9": fig9, "9r": fig9r, "9s": fig9s, "10": fig10, "11": fig11, "12": fig12}
    keys = [a for a in sys.argv[1:] if a != "--slides"]
    for key in (keys or figs):
        if key == "2s" and not SLIDES:
            continue  # 2013만 그린 판은 발표용 전용
        figs[key]()
