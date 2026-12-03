# 공장 ESS 팀 공통 실험

공장 A·B·C에서 ESS 출력 **3·5·7%**와 명목 방전 시간 **1·2·4시간**(실사용 0.8·1.6·3.2시간)을 조합한 9개 크기를 비교합니다. 출력 비율의 기준은 각 공장의 2012년 최대 부하입니다.

- **요금:** 2021 산업용(을) 고압A 선택Ⅱ. 기본요금은 당월과 직전 11개월의 12·1·2·7·8·9월 피크(래칫), 계약전력 30% 하한 적용
- **비교 정책:** 원래 운영, TOU 규칙, 이동 분위수 규칙, Dueling Double DQN. 마진 규칙과 차익 상한·완전정보 상한 LP는 `reference_lines.py`로 따로 계산하는 기준선
- **운전 정보 (방식 B):** 매시간 시작 시점에 끝난 시간의 부하와 τ=0.95 예측만 사용합니다. 그 시간의 실제 부하는 결과 계산에만 씁니다.
- **수명:** 5,250회(PNNL 4,200회 ÷ 0.8) 하나만 사용합니다.

가정의 자세한 설명은 [docs/method.md](docs/method.md), 수정 기록은 [docs/changes](docs/changes/)에 있습니다.

## 폴더 구조

```text
rl_project/
├─ run.py                학습과 평가 (develop · final)
├─ upper_bound.py        완전정보 상한 LP (사후 참고선)
├─ reference_lines.py    학습 없는 기준선 표: 마진 규칙, 차익 상한, 완전정보 상한, 본전 합격선, RL 달성률
├─ add_economics.py      15년 경제성 (설치비, O&M, 교체, 잔존가치, 본전 설치비율)
├─ summarize_results.py  여러 시드 결과 요약표
├─ config.json           요금, 배터리, 학습 설정
├─ requirements.txt
├─ ess/
│  ├─ annual_env.py      연간 래칫 ESS 환경
│  ├─ battery.py         충·방전 물리 제약
│  ├─ data.py            부하 CSV 읽기
│  ├─ dqn.py             Dueling Double DQN 학습
│  ├─ economics.py       설치비, 교체, 잔존가치, 본전 설치비율
│  ├─ forecaster.py      τ=0.95 분위수 회귀 예측
│  ├─ replay.py          우선순위 경험 재생
│  ├─ rules.py           이동 분위수 기준, 마진 규칙 판단
│  └─ tariff_engine.py   한전 요금과 래칫 계산
├─ tests/                단위 테스트 44개
├─ docs/
│  ├─ method.md          학습, 요금, 노화, 경제성 가정
│  └─ changes/           날짜별 수정 기록
├─ data/                 factory_A·B·C_hourly_kwh_v3.csv (Git 제외)
└─ outputs/              실행 결과 (Git 제외)
   └─ 1122/              2차 발표 develop 결과: 3공장 × 시드 0·1·2 × 9칸, 수명 5,250회
```

## 1. 환경 준비

`outputs/1122`는 **Python 3.12.10, torch 2.15.0+cpu**로 실행했습니다. 같은 결과를 얻으려면 같은 버전을 씁니다.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -t .
```

팀이 관리하는 CSV 세 개를 `data/`에 둡니다. 각 실행의 `settings.json`에 있는 `data_sha256`과 같아야 합니다.

| 파일 | SHA-256 앞 16자리 |
|---|---|
| `factory_A_hourly_kwh_v3.csv` | `3b128d0358017ebd` |
| `factory_B_hourly_kwh_v3.csv` | `792cb270742197d0` |
| `factory_C_hourly_kwh_v3.csv` | `b9384bf0e5851ec3` |

## 2. 실행 순서

> **2026-12-03 변경 (브랜치 `year1-primary`):** 주 지표를 설치 첫해(`year1`)로 바꿨습니다.
> - 학습: `run.py`의 기본값이 `--training-opening year1`입니다. 모든 학습 회차를 원래 운영 피크(직전 해 이력)로 다시 시작합니다. 이전 B0(`outputs/1122`)는 `--training-opening carry`로 재현합니다.
> - **final 학습 (2026-12-04):** 학습 데이터가 2012~2013 두 해이므로, year1에서는 해마다 따로 끝나고 다시 시작합니다. 2012년 말에 종료(done)와 잔량 정산을 하고, 2013년은 초기 SoC와 **원래 운영의 2012 피크**로 시작합니다. 이전에는 2년이 한 에피소드라 2013년이 ESS가 만든 2012 피크를 이어받는 2년차 조건이었습니다. 2012년의 시작 이력은 develop과 같습니다. develop(한 해)은 바뀌지 않으며, C 시드 0 5%·1시간이 B0-y1과 바이트 단위로 같습니다.
> - 경제성: `breakeven_ratio`·`npv_won`·`pass_line` 등 주 값은 15년 모두 year1 절감으로 계산합니다(보수적 하한). 이전 식(1년차 year1 + 2~15년차 steady)은 `mixed_*`, `*_mixed` 열로 함께 남깁니다.
> - 기준선: `peak_share_of_upper`, `margin_share_of_arbitrage`는 year1 순절감 기준이고, steady 값은 `*_steady` 열입니다.
> - 이유: steady는 평가 연도 부하가 반복된다고 가정해 3회차 상태에 그해 뒤쪽 달의 피크가 미리 들어갑니다. 또 이전 학습은 20회차 중 19회차가 steady와 같은 상태여서 year1 평가와 조건이 어긋났습니다.
> - `outputs/1122`의 저장된 `grid_economics.csv`, `reference_lines.csv`는 이전 식으로 계산한 값입니다. 다시 돌리면 새 열 구성으로 바뀝니다.

| 순서 | 단계 | 명령 | 결과 |
|:---:|---|---|---|
| 0 | 테스트 | `python -m unittest discover -s tests -t .` | 46개 통과 |
| 1 | 기준 재현 확인 | 아래 "재현 확인" | `outputs/1122`와 같은 값 |
| 2 | 개발 실험 (2012 → 2013) | `run.py --stage develop` | `grid_summary.csv`, 칸별 학습·검증 결과 |
| 3 | 경제성 | `add_economics.py <실행 폴더>` | `grid_economics.csv` |
| 4 | 시드 요약 | `summarize_results.py <폴더들>` | `results_summary.csv` |
| 5 | 완전정보 상한 | `upper_bound.py --stage develop` | `upper_bound.csv` |
| 6 | 기준선과 합격선 | `reference_lines.py --stage develop --runs <폴더>` | `reference_lines.csv` |
| 7 | 설정·칸 고정 | 팀 결정, 2014 가설 등록 | — |
| 8 | **최종 평가 (2012~13 → 2014, 한 번만)** | `run.py --stage final` | `test_*.csv`, `final_model.pt` |
| 9 | 최종 경제성·요약·상한·기준선 | 3~6을 final 결과에 실행 | 2014 결과표 |

**개발 실험 (공장·시드마다 실행)**

```powershell
.venv\Scripts\python run.py --stage develop --factory A --seed 0 --output outputs\1122\develop_A_s0_c5250
.venv\Scripts\python add_economics.py outputs\1122\develop_A_s0_c5250
```

- `--power-percent 5`처럼 출력을, `--duration-hours 1`처럼 방전 시간을 정하면 그 칸만 실행합니다. 둘 다 생략하면 9칸을 모두 실행합니다.
- 출력 폴더가 이미 있으면 실행이 멈춥니다. 실험마다 새 폴더 이름을 씁니다.
- 11-22 실험은 6~7개를 동시에 돌려 칸당 약 4분 걸렸습니다. 12-03 측정: 한 칸만 돌리면 약 160초입니다.
- 12-03부터 year1 학습 결과는 `outputs\1203_b0_y1\develop_<공장>_s<시드>`처럼 폴더 이름에 표시합니다. 각 실행의 `settings.json`에는 `training_opening`이 기록됩니다.

**요약과 상한**

```powershell
.venv\Scripts\python summarize_results.py outputs\1122 --output outputs\1122\results_summary.csv
.venv\Scripts\python upper_bound.py --stage develop --output outputs\1122\upper_bound.csv
```

**기준선과 합격선 (학습 없음, 27칸 약 30초)**

```powershell
.venv\Scripts\python reference_lines.py --stage develop --runs outputs\1122 --output outputs\1122\reference_lines.csv
```

- 칸마다 마진 규칙의 순절감·본전 설치비율, 차익 상한(기본요금을 0으로 둔 LP), 완전정보 상한, **본전 합격선**, RL 시드 중앙값의 **달성률**을 한 줄로 만듭니다.
- 합격선과 달성률은 마진 규칙의 본전 설치비율을 0, 완전정보 상한을 1로 놓은 위치입니다. 합격선이 1보다 크면 완전정보로 운영해도 본전이 안 되는 칸입니다.
- 주 값은 year1 경제성 기준입니다. 이전 기준 값은 `pass_line_mixed`, `*_breakeven_mixed`입니다.
- `--runs`의 실행 폴더에는 `add_economics.py`를 먼저 돌려 둡니다. 새 RL 후보를 비교할 때는 그 후보의 실행 폴더를 `--runs`로 지정합니다.

**최종 평가 (설정과 칸을 고정한 뒤 한 번만)**

```powershell
.venv\Scripts\python run.py --stage final --factory A --seed 0 --power-percent 5 --output outputs\final\final_A_s0
.venv\Scripts\python add_economics.py outputs\final\final_A_s0
.venv\Scripts\python upper_bound.py --stage final --output outputs\final\upper_bound.csv
.venv\Scripts\python reference_lines.py --stage final --power-percent 5 --runs outputs\final --output outputs\final\reference_lines.csv
```

- 2014 결과를 본 뒤에는 설정, 칸, 판정 기준을 바꾸지 않습니다.
- `--power-percent 5`는 3차 최종 칸(5% × 1·2·4시간)을 쓸 때입니다. 2차 계획대로 3·5·7% × 4시간이면 `--duration-hours 4`를 씁니다.

### 2-1. 후보 실험 옵션 (2026-12-03, 브랜치 `final-candidates`)

팀원 브랜치 3개와 MSE 시험을 옵션으로 옮겼습니다. 계획과 판정은 `docs/03_3차_최종발표/최종_실험_계획.md`(프로젝트 폴더)에 있습니다.
- 옵션은 모두 기본 꺼짐이고, **끄면 B0-y1과 바이트 단위로 같습니다**(3절 표).
- 옵션은 RL에만 적용합니다. TOU·이동 분위수 규칙은 기본 환경에서 평가합니다.

| ID | 옵션 | 내용 | 출처 |
|---|---|---|---|
| K1 | `--soc-reserve-level 0.5` | 래칫 달 계량 시간에 SoC ≤ 50%이면 차익 방전(행동 3·4) 금지, 3·4는 50%까지만 방전. 피크 방어(행동 5)는 10%까지 | `soc-reserve-50` |
| K2 | `--soc-reserve-rated` | 래칫 달에 정격 1시간 방전량을 예비로 남김(SoC 하한 1h 0.9·2h 0.65·4h 0.37), 예측 > 청구 기준 피크인 계량 시간에 해제 | `experiment/peak-lookahead-soc-reserve` |
| K3 | `--peak-lookahead` | 4시간 τ 예측의 당월 계량 시간 최대 초과량·방전 부족량을 상태에 추가 (50→52) | 같은 브랜치 |
| K4 | `--lp-mpc` | 그날 남은 시간 LP-MPC가 피크 방어·예비량, RL은 차익 행동 5개 | `lp-mpc-hybrid` |
| K5 | `--loss mse` | DQN 손실 Huber → MSE | `pilot_mse_h3` |

```powershell
.venv\Scripts\python run.py --stage develop --factory A --seed 0 --power-percent 5 --soc-reserve-level 0.5 --output outputs\1204_compare\K1\develop_A_s0
```

- K1과 K2는 함께 켤 수 없고, K4는 예비량 옵션과 함께 켤 수 없습니다.
- `settings.json`에 `candidate`(켠 옵션), `reserved_soc_floor`, `observation_size`, `action_count`가 기록됩니다.
- 시간별 기록에는 K1·K2의 `discharge_floor_soc`, K4의 `lp_intervened` 열이 추가됩니다.

**판정 도구 `judge_candidates.py`** (재학습 없음, 기준은 계획 문서 5절)

```powershell
.venv\Scripts\python judge_candidates.py measure --variant K1 outputs\1204_compare\K1\develop_A_s0 outputs\1204_compare\K1\develop_A_s1 --output outputs\1204_compare\metrics_K1.csv
.venv\Scripts\python judge_candidates.py rules --output outputs\1204_compare\rules.csv
.venv\Scripts\python judge_candidates.py judge --metrics outputs\1204_compare\metrics_B0-y1.csv outputs\1204_compare\metrics_K1.csv --rules outputs\1204_compare\rules.csv --output-dir outputs\1204_compare
```

- `measure`: 실행 폴더의 `settings.json`으로 후보 환경을 다시 만들어 마지막 모델의 year1 M1·M2, 본전 설치비율, D1·D2·D5·D6, 위반 수를 계산합니다. 다시 계산한 순절감이 실행 기록과 다르면 멈춥니다.
- `rules`: 같은 구조 규칙 S3_r0.5(K1용), S3_rated(K2용), LP_margin(K4용)과 마진 규칙을 계산합니다.
- `judge`: B0-y1 대비 통과 기준 1~5를 칸마다(`judge_cells.csv`), 후보마다(`judge_summary.csv`) 판정합니다.
- `run.py`의 입력 준비(데이터·예측·분위수 기준·후보 환경)는 `StageInputs`로 묶어 두 스크립트가 같이 씁니다.

### 2-2. 2014 평가 도구 (2026-12-04, 사전 등록 `docs/03_3차_최종발표/최종_계획서.md` 7절)

2014를 보기 전에 정의를 고정하고 2013(develop)으로 리허설했습니다(`outputs/1204_rehearsal`). 12-03 규칙·B0-y1 지표와 값이 모두 같습니다.

```powershell
.venv\Scripts\python judge_candidates.py rules --stage final --rule rule_margin S3_rated --output outputs\final\rules_final.csv
.venv\Scripts\python judge_candidates.py measure --variant B0-y1 outputs\final\B0-y1\final_A_s0 ... --output outputs\final\metrics_B0-y1.csv
.venv\Scripts\python judge_candidates.py robust --variant B0-y1 outputs\final\B0-y1\final_A_s0 ... --rule-stage final --output outputs\final\robust_final.csv
.venv\Scripts\python judge_candidates.py table --metrics outputs\final\metrics_B0-y1.csv outputs\final\metrics_K2.csv --rules outputs\final\rules_final.csv --output outputs\final\table_final.csv
.venv\Scripts\python sensitivity.py --reference outputs\final\reference_lines.csv --runs outputs\final\B0-y1 --output outputs\final\sensitivity_final.csv
.venv\Scripts\python spike_structure.py --stage final --output outputs\final\spike_final.csv
```

- `rules --stage final`: 마진 규칙과 S3_rated를 2014에서 평가합니다(학습 없음).
- `robust`: 학습한 정책을 고정하고 평가 연도 부하 ×0.90·0.99·1.01·1.10, 왕복 효율 0.78·0.88에서 year1을 다시 평가합니다. 마진 규칙은 기준 효율로 정한 판단표를 그대로 씁니다. 기준 조건이 실행 기록과 다르면 멈춥니다. `<output>_summary.csv`에 시드 중앙값·범위와 기준 대비 변화가 나옵니다. 판정은 하지 않습니다.
- `table`: 변형(B0-y1, K2)과 규칙의 칸별 M1·M2 시드 중앙값과 시드별 값, 기본요금을 줄인 시드의 D5 (K2 사후 참고표).
- `sensitivity.py`: 운전은 그대로 두고 장비·설치·교체·폐기 단가 ×0.5·0.7·0.9·1.1·1.3, PNNL 2030 단가, 할인율 3·8%, 잔존가치 제외에서 본전 설치비율을 다시 계산합니다. `reference_lines.py`가 12-04부터 기록하는 year1 요금 절감·방전량 열을 씁니다. 기준 시나리오가 `reference_lines.csv`와 다르면 멈춥니다.
- `spike_structure.py`: 원래 운영의 청구 기준 피크(가장 많은 달의 청구를 정한 계량 시간), 래칫 이월로 잠긴 달 수, 피크의 폭(1·3·5% 안의 시간 수), 월 최대 시각의 예측 적중, 방어가 필요하다고 알 수 있는 시간 수.

## 3. 재현 확인

코드나 PC가 바뀌면 먼저 한 칸을 다시 돌려 `outputs/1122`와 비교합니다. 이전 B0와 같은 학습 조건이 되도록 `--training-opening carry`를 붙입니다.

```powershell
.venv\Scripts\python run.py --stage develop --factory A --seed 0 --power-percent 5 --duration-hours 1 --training-opening carry --output outputs\check\develop_A_s0
```

`outputs\check\develop_A_s0\grid_summary.csv`의 `rl_last_net_won`(steady 1,408,552원, year1 1,412,470원)이 `outputs\1122\develop_A_s0_c5250\grid_summary.csv`의 `p05_h1` 행과 같으면 됩니다.

**2026-12-02 점검 결과** (정리 전 커밋 `b278607`과 같은 계산 로직)

| 항목 | 방법 | 결과 |
|---|---|---|
| 단위 테스트 | `unittest discover` | 41개 통과 (마진 규칙·합격선 테스트를 더한 뒤 44개 통과) |
| 데이터 | `settings.json`의 `data_sha256`과 대조 | A·B·C 일치 |
| 학습 재현 | A 시드 0 5%·1시간, C 시드 1 5%·4시간을 다시 학습 | `last_model.pt`, `best_model.pt`, 학습·검증 CSV 6개 모두 **바이트 단위로 같음** |
| 상한 재현 | `upper_bound.py --stage develop` | 5,250회 54행이 저장본과 같음 |
| 경제성 재현 | A 시드 0, C 시드 2에 `add_economics.py` | `grid_economics.csv` 같음 |
| 요약 재현 | `summarize_results.py outputs\1122` | 5,250회 27행이 저장본과 같음 |

**2026-12-03 점검 결과** (브랜치 `year1-primary`)

| 항목 | 방법 | 결과 |
|---|---|---|
| 단위 테스트 | `unittest discover` | 46개 통과 (year1 학습, 경제성 기준 테스트 추가) |
| 이전 B0 재현 | A 시드 0 5%·1시간, `--training-opening carry` | `last_model.pt`가 `outputs/1122`와 **바이트 단위로 같음** |
| 후보 옵션 끔 (`final-candidates`) | C 시드 0 5%·1시간, 기본 옵션 | `last_model.pt`가 `outputs/1203_b0_y1`과 바이트 단위로 같아야 함 |
| 기준선 이전 값 | C 5%·1시간 `reference_lines.py` | `*_mixed`, `*_steady` 열이 `outputs/1122/reference_lines.csv`와 같음 |

최종 단계(`--stage final`)는 2014 결과를 보지 않기 위해 실제 데이터로 돌리지 않았습니다. 합성 데이터 테스트(`tests/test_run.py`)로 경로만 확인합니다.

## 4. 결과 파일

모든 결과 표에 `scenario`(`year1`: 설치 첫해 = **주 지표**, `steady`: 3년 차 = 보조 분석) 열이 있습니다. develop은 `validation_*`, final은 `test_*` 파일을 씁니다.

| 파일 | 내용 |
|---|---|
| `<실행>/grid_summary.csv` | 칸 × 상황별 RL 마지막 모델(`rl_last_net_won`), 원래 운영·규칙의 연간 운영 순절감. develop은 참고용 `rl_best_net_won` 포함 |
| `<실행>/grid_economics.csv` | 정책·칸별 설치비, O&M, NPV, 본전 설치비율, 회수기간 (주 값 year1 기준, `mixed_*`는 이전 식) |
| `results_summary.csv` | 여러 시드를 모은 표. RL 마지막 모델의 평균·최소·최대, 본전 설치비율, 유망 칸 |
| `upper_bound.csv` | 완전정보 LP의 요금 분해, 순절감, 본전 설치비율. 달성할 수 없는 참고선 |
| `reference_lines.csv` | 칸별 마진 규칙, 차익 상한, 완전정보 상한, 피크 몫, 본전 합격선, RL 달성률 |
| `<칸>/training.csv` | 월별 순절감, 보상, loss, 탐험 확률, 마스킹 시간 |
| `<칸>/validation_history.csv` | develop: 검증 회차별 순절감과 최고 체크포인트 |
| `<칸>/last_validation_annual.csv`, `last_validation_monthly.csv` | develop 마지막 모델의 연간·월별 결과 (**보고 기준**) |
| `<칸>/validation_annual.csv`, `validation_monthly.csv` | 규칙과 RL의 요금·비용 비교. develop의 `rl`은 최고 체크포인트(참고) |
| `<칸>/validation_hourly.csv` | 시간별 예측·실측·행동·SoC (최고 체크포인트). `billing_peak_kw`는 그 시간을 반영한 뒤의 값 |
| `<칸>/last_model.pt`, `best_model.pt` (final은 `final_model.pt`) | 신경망 가중치 |
| `settings.json` | 단계, 데이터 해시, 실행 설정, 예측 모델 정보 |

## 5. 결과 해석 원칙

1. **마지막 모델의 평균과 범위로 보고합니다.** `rl_best_net_won`은 검증 연도로 고른 값이라 성능 수치로 쓰지 않습니다.
2. **운영 순절감은 이익이 아닙니다.** 요금 절감에서 열화비와 연말 정산만 뺀 값이며 설치비와 고정 O&M은 빠져 있습니다. 투자 판단은 `grid_economics.csv`의 NPV와 본전 설치비율로 합니다.
3. **"최적 1칸"이라고 말하지 않습니다.** `promising=1`은 시드 범위가 겹쳐 구분되지 않는 칸입니다.
4. **차이의 원인을 분해합니다.** `demand_saving_won`(기본요금), `energy_saving_won`(전력량), `degradation_won`(열화비), `clipped_steps`(한도로 잘린 시간)를 함께 봅니다.
5. **팀원끼리 비교할 때는** 같은 PC, 같은 `.venv`, 같은 데이터 해시, 같은 시드로 다시 돌린 결과만 비교합니다.
