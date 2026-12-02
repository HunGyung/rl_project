# 공장 ESS 팀 공통 실험

공장 A·B·C 중 하나를 선택해 출력 **3%·5%·7%**와 지속시간 **1h·2h·4h**의 9개 조건을 비교합니다. 출력 비율의 기준은 선택한 공장의 2012년 최대 부하이며, 용량은 출력(kW) × 지속시간(h)입니다. 각 조건에서 원래 운영, TOU 규칙, 이동 분위수 규칙과 Dueling Double DQN을 비교합니다.

## 폴더 구조

```text
rl_project/
├─ run.py                학습과 평가
├─ add_economics.py      15년 경제성 계산
├─ summarize_results.py  여러 시드 결과 요약
├─ upper_bound.py        완전정보 상한 LP (사후 참고선)
├─ config.json           요금, 배터리, 학습 설정
├─ requirements.txt
├─ ess/
│  ├─ annual_env.py      연간 래칫 ESS 환경
│  ├─ battery.py         충·방전 물리 제약
│  ├─ data.py            부하 CSV 읽기
│  ├─ dqn.py             Dueling Double DQN
│  ├─ economics.py       설치비, 교체, 잔존가치, 본전 설치비율
│  ├─ forecaster.py      τ=0.95 분위수 회귀 예측
│  ├─ replay.py          우선순위 경험 재생
│  ├─ rules.py           이동 분위수 기준
│  └─ tariff_engine.py   한전 요금과 래칫 계산
├─ tests/                단위 테스트
├─ docs/
│  ├─ method.md          학습, 요금, 노화, 경제성 가정
│  └─ changes/           날짜별 수정 기록
├─ data/                 CSV (Git 제외)
└─ outputs/              실행 결과 (Git 제외)
```

## 실행 방법

코드는 Python 3.14.4에서 검증했고, `outputs/1122` 결과는 Python 3.12.10으로 실행했습니다. 팀이 관리하는 CSV를 `data`에 놓습니다. 예를 들어 공장 B는 `data/factory_B_hourly_kwh_v3.csv`입니다. 다른 위치에 있다면 `--data`로 지정합니다.

Windows CMD에서 설치하고 테스트합니다.

```cmd
python -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
.venv\Scripts\python -m unittest -v
```

설치 확인용으로 한 조건만 짧게 실행합니다.

```cmd
.venv\Scripts\python run.py --factory A --episodes 1 --power-percent 3 --duration-hours 1
```

실제 실험은 공장과 시드마다 실행합니다. 사이클 수명은 기본값 5,250회만 사용합니다. `--power-percent`, `--duration-hours`를 생략하면 9개 조건을 모두 실행합니다.

```cmd
.venv\Scripts\python run.py --stage develop --factory A --seed 0 --output outputs\1122\develop_A_s0_c5250
.venv\Scripts\python add_economics.py outputs\1122\develop_A_s0_c5250
.venv\Scripts\python summarize_results.py outputs\1122 --output outputs\1122\results_summary.csv
.venv\Scripts\python upper_bound.py --stage develop --data-dir data --output outputs\1122\upper_bound.csv
```

| 단계 | 학습 | 평가 | 하는 일 |
|---|---|---|---|
| `--stage develop` (기본) | 2012 | 2013 | 에피소드 수, 설정, 격자 칸 비교를 여기서 확정. 기본 240 월 에피소드 |
| `--stage final` | 2012 + 2013 | 2014 (**한 번만**) | develop에서 정한 설정으로 재학습하고 마지막 모델을 평가. 기본 480 월 에피소드 |

학습, 요금, 노화, 경제성 가정은 [docs/method.md](docs/method.md)에 있습니다.

## 결과 확인

모든 결과 표에 `scenario`(`year1`/`steady`) 열이 있습니다. develop은 `validation_*`, final은 `test_*` 파일을 씁니다.

| 파일 | 내용 |
|---|---|
| `outputs/develop_.../grid_summary.csv` | 설비 × 상황별 사이클 수명, RL 마지막 모델(`rl_last_net_won`), 원래 운영·규칙의 연간 운영 순절감. develop은 참고용 `rl_best_net_won` 포함 |
| `results_summary.csv` (`summarize_results.py`) | 여러 시드를 모은 발표용 표. RL 마지막 모델의 평균·최소·최대, 본전 설치비율, 유망 칸 |
| `upper_bound.csv` (`upper_bound.py`) | 미래 부하를 모두 안다고 가정한 LP의 요금 분해, 순절감, 본전 설치비율. 달성할 수 없는 참고선 |
| `p05_h2/training.csv` | 월별 순절감, 보상, loss, 탐험 확률, 상·하한 마스킹 시간 및 데이터 끝 종료 표시 |
| `p05_h2/validation_history.csv` | develop: 검증 회차별 steady·year1 순절감과 최고 체크포인트 |
| `p05_h2/validation_annual.csv`, `validation_monthly.csv` (final은 `test_...`) | 규칙과 RL의 요금·비용 비교, 월별 피크. develop의 `rl`은 최고 체크포인트(참고) |
| `p05_h2/last_validation_annual.csv`, `last_validation_monthly.csv` | develop 마지막 모델의 연간·월별 결과 (보고 기준) |
| `p05_h2/validation_hourly.csv` (final은 `test_hourly.csv`) | 시간별 예측·실측·요금·행동·SoC와 분위수 규칙의 방전 기준 |
| `p05_h2/best_model.pt`, `last_model.pt` (final은 `final_model.pt`) | 신경망 가중치 |
| `settings.json` | 단계, 데이터 해시, 실행 설정과 예측 모델 정보 |

### 결과 해석 순서

1. **같은 설비에서 정책 비교.** `year1`과 `steady`를 함께 봅니다. `rl_last_net_won`을 `rule_tou_net_won`, `rule_percentile_net_won`, `original_net_won`과 비교합니다. 원래 운영은 0원이고, 순절감이 양수면 원래 운영보다 운영비가 줄었고 음수면 늘었습니다. 금액은 **원** 단위입니다.
2. **이익이라고 쓰지 않기.** 이 금액은 전기요금 절감에서 열화비와 연말 정산만 뺀 **연간 운영 순절감**이며 설치비와 고정 O&M은 빠져 있습니다. 투자 판단은 본전 설치비율로 합니다.
3. **마지막 모델의 평균과 범위 보고.** `summarize_results.py`로 시드 3개 이상을 모아 평균·최소·최대를 씁니다. `rl_best_net_won`은 검증 연도로 고른 값이라 성능 수치로 쓰지 않습니다.
4. **유망 구간으로 말하기.** `promising=1`은 평균 본전 설치비율이 가장 높은 칸과 시드 범위가 겹치는 칸입니다. 이 칸들은 시드 차이로 구분되지 않으므로 "최적 1칸"으로 말하지 않습니다.
5. **차이의 원인 확인.** `last_validation_annual.csv`와 `validation_annual.csv`에서 `demand_saving_won`(기본요금 절감), `energy_saving_won`(전력량 관련 절감), `degradation_won`(열화비)을 확인합니다. `clipped_steps`는 물리 한도 때문에 요청이 잘린 시간 수입니다. 월별 파일의 `month_peak_kw`와 `billing_peak_kw`가 다르면, 이월 피크 또는 계약전력 하한이 청구 기준에 영향을 준 달입니다. `validation_hourly.csv`에는 최고 체크포인트의 예측, 실제 방전, SoC가 기록됩니다.

팀원끼리 결과를 대조할 때는 같은 공장·설비에서 설정, 시드, 데이터 해시가 일치하는지 각 실행의 `settings.json`으로 확인합니다.
