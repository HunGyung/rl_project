# 공장 ESS 성수기 ‘비상 예비 잔량(SoC Reserve)’ 분리 마스킹 실험

기존 `강화학습_2차발표코드`를 기반으로, 래칫이 결정되는 **성수기(`1·2·7·8·9·12월`) 계량 시간대(`band > 0`)**에 일반 차익 방전(행동 3·4: `-50%`, `-100%`)이 배터리를 바닥(`10%`)까지 소진하지 못하도록 **`soc_reserve`(기본 50%)**에서 마스킹·클램핑하고, 그 아래 `10~50%` 잔량은 오직 **피크 방어(행동 5)**에만 사용하도록 잠그는 실험 코드입니다.

또한 SoC 예비 잠금이 **“차익거래로 인한 조기 고갈”**을 실제로 얼마나 차단하는지, 그리고 그럼에도 남는 실패 원인(**연속 피크 잔량 소진 / 사전 충전 부족 / 예측 과소 기습 피크 / 정책 미선택 / 정격 출력 한계**)을 정밀 분해하는 자동 분석 및 시각화 도구를 포함합니다.

---

## 1. 핵심 동작 원리 (`ess_env.py` · `annual_env.py`)

1. **액션 마스킹 (`AnnualESSEnv.action_mask`)**
   - 성수기(`soc_reserve_months`: `[1, 2, 7, 8, 9, 12]`)이면서 계량 시간대(`band > 0`)일 때:
     - `SoC <= soc_reserve` (`<= 50%`)이고 `SoC > soc_min` (`> 10%`)이면 **일반 차익 방전 행동 3(`-50%`), 4(`-100%`)만 마스킹(`False`)**하고, **행동 5(피크 방어)**·대기·충전은 계속 허용합니다.
     - `SoC <= soc_min` (`<= 10%`)에 도달하면 기존과 동일하게 방전·피크 방어 3개(`3, 4, 5`)를 모두 차단합니다.
   - 비성수기(`3·4·5·6·10·11월`) 또는 비계량 시간대(`band == 0`, 일요일·공휴일·23~09시)에는 예비 잔량 잠금을 적용하지 않습니다.
2. **부분 방전 하한 클램핑 (`ess_env.dispatch`)**
   - 성수기 계량 시간대에 `SoC > soc_reserve` 상태에서 행동 3·4를 선택하더라도 `soc_reserve` 아래로 내려가지 못하도록 `discharge_soc_min=soc_reserve`로 방전량을 클램핑합니다.
   - 행동 5(피크 방어)는 `discharge_soc_min=None`으로 두어 `soc_min`(10%)까지 비상 잔량을 모두 사용할 수 있습니다.
3. **공정한 대조 실험 (`--compare-baseline`, 기본값 활성)**
   - `run.py`는 기본적으로 동일한 `seed`와 동일한 부하 예측기로 **기존 RL(`rl_baseline`, 예비 잠금 없음)**과 **제안 RL(`rl_reserve`, SoC Reserve 마스킹 적용)**을 나란히 학습·검증하여 순수한 마스킹 효과를 정량 비교합니다.

---

## 2. VS Code에서 실행하기

### 환경 준비 (최초 1회)
```cmd
python -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
```
*(이미 시스템 Python 또는 상위 환경에 `torch`, `numpy`, `scipy`, `matplotlib`이 설치되어 있다면 해당 인터프리터를 그대로 사용해도 됩니다.)*

### 단위 테스트 검증
```cmd
python -m unittest -v
```

### 빠른 단일 조건 테스트 (공장 B `p05_h2`, 예: `1월 10일 20시` 기습 피크 사례 점검)
```cmd
python run.py --factory B --episodes 24 --eval-every 12 --power-percent 5 --duration-hours 2 --seed 0
```

### 전체 3×3 설비 그리드 실행 (예: 공장 B, 240 에피소드)
```cmd
python run.py --factory B --episodes 240 --eval-every 12 --seed 0
```
- 공장 A·C도 `--factory A`, `--factory C`로 동일하게 실행할 수 있습니다.
- 데이터 경로는 현재 폴더의 `data/factory_{A,B,C}_hourly_kwh_v3.csv`를 먼저 찾고, 없으면 상위 폴더 `../data/`를 자동으로 참조합니다. (필요 시 `--data <경로>`로 직접 지정 가능)

### 주요 옵션
- `--soc-reserve 0.4` : 예비 잔량 기준선 변경 (기본값 `0.5`, 허용 범위 `[0.1, 0.9)`)
- `--no-compare-baseline` : `rl_baseline` 재학습을 생략하고 `rl_reserve` + 규칙 기반(`rule_tou`, `rule_percentile`)만 빠르게 실행
- `--no-plots` : PNG 그래프 생성을 생략하고 CSV와 마크다운 보고서만 저장

### 이미 완료된 실행 폴더만 다시 분석/시각화하기
```cmd
python analyze_reserve.py outputs\annual_B_reserve50_...
```

### 15년 경제성 사후 계산 추가
```cmd
python add_economics.py outputs\annual_B_reserve50_...
```

---

## 3. 생성되는 출력물 및 시각화 자료 (`outputs/<run_dir>/`)

| 경로 | 설명 |
|---|---|
| `grid_summary.csv` | 설비별 `rl_reserve` vs `rl_baseline` 순절감, 기본요금 절감, 전력량 절감, 피크 돌파 시간, 최대 요금적용전력 비교 |
| `<cond>/validation_annual.csv` | 정책별 연간 요금·절감·열화비·예비잠금 시간·예비구간 피크방어 횟수·피크 돌파 시간 요약 |
| `<cond>/validation_monthly.csv` | 1~12월 당월 최대수요·요금적용전력·예비구간 방어량 |
| `<cond>/validation_hourly.csv` | 8,760시간 예측·실측·행동·SoC·요금적용전력 변동·예비 마스킹 발동 여부 |
| `analysis/peak_defense_comparison.csv` | 조건별 피크 방어율(`defense_rate_pct`), 누적 돌파량(`total_breach_kw`), 성수기 `SoC < 예비선` 노출 시간 비교 |
| `analysis/peak_breach_events.csv` | 모든 피크 위협/돌파 시간대의 상세 이력 및 7대 실패 원인 판정(`방어 성공`, `차익거래 조기 고갈`, `연속 피크 잔량 소진`, `사전 충전 부족`, `예측 과소`, `정책 미선택`, `출력 한계`) |
| `analysis/failure_cause_summary.csv` | 실패 원인별 돌파 건수 및 누적 돌파량(kW) 집계 |
| `analysis/monthly_peak_comparison.csv` | 월별 피크 및 래칫 이월 감축폭 비교 |
| `analysis/analysis_summary.md` | 전체 실험 요약 표, 실패 원인 분해표, 핵심 피크일 Top-3 상세 진단 마크다운 보고서 |
| `analysis/figures/fig1_grid_savings_and_tradeoff.png` | 조건별 연간 순절감 비교 및 손익 변화 분해(`Δ기본요금` vs `Δ전력량` vs `Δ열화비`) |
| `analysis/figures/fig2_monthly_ratchet_peaks.png` | 대표 조건의 1~12월 당월 피크 및 래칫 요금적용전력 궤적 (성수기 음영 표시) |
| `analysis/figures/fig3_failure_cause_breakdown.png` | 실패 원인별 돌파 건수 및 누적 돌파량(kW) 비교 (`rl_baseline` vs `rl_reserve`) |
| `analysis/figures/fig4_soc_reserve_mechanism_and_threat_soc.png` | 성수기 위협 시점 SoC 분포 및 예비 잠금·예비구간 피크 방어 활용도 |
| `analysis/figures/fig5_critical_peak_day_1.png`, `_2.png` | 2013년 핵심 피크일 Top-2의 24시간 부하·수전·SoC 궤적·충방전·마스킹(`M`)·피크방어(`P5`) 타임라인 |
| `analysis/figures/fig6_action_profile_and_training_curve.png` | 성수기 계량 시간대 행동 분포 변화 및 2013 검증 학습 곡선 |
| `analysis/figures/per_condition/<cond>/` | 모든 실행 조건 각각의 월별 피크 및 최악 피크일 타임라인 |
