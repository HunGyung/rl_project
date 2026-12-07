# 래칫 요금에서 공장 ESS의 크기와 강화학습 운영

강화학습 기말 프로젝트 8팀(김헌경 · 유동균 · 정문필 · 최영훈)의 코드와 재현 자료입니다.

공장 A·B·C의 2012~2014년 시간별 부하에 한전 산업용(을) 요금과 래칫 기본요금을 구현하고, 최대부하 5% 출력의 ESS(명목 1·2·4시간)를 Dueling Double DQN으로 운영했습니다. 2012년 학습 → 2013년 검증 → 가설과 판정 기준을 사전 등록한 뒤 2014년 한 번 평가로 나눴습니다.

- **결과 요약:** [docs/03_3차_최종발표/2014_결과.md](docs/03_3차_최종발표/2014_결과.md)
- **사전 등록:** [PREREGISTRATION_2014.md](PREREGISTRATION_2014.md) (태그 `final-eval`, 커밋 `d5d30c4`)
- **가정 · 숫자의 근거:** [docs/04_근거/가정_선택_근거.md](docs/04_근거/가정_선택_근거.md), 문서 목록은 [docs/README.md](docs/README.md)
- **방법 요약:** [docs/method.md](docs/method.md), 수정 기록은 [docs/changes/](docs/changes/)

| 2014 설치 첫해, 5% × 1·2·4시간 9칸 합 | ESS 없을 때 대비 순절감 |
|---|---:|
| 기준 RL (시드 3개 평균 ± 표준편차) | 8,330 ± 807만 원 (원래 요금의 0.21%) |
| 마진 규칙 (열화비를 아는 단순 규칙) | 8,866만 원 |
| 완전정보 상한 (참고선) | 21,326만 원 (0.53%) |

## 폴더 구조

```text
rl_project/
├─ run.py                 학습과 평가 (develop: 2012→2013, final: 2012~13→2014)
├─ add_economics.py       15년 경제성 (설치비, O&M, 교체, 잔존가치, 본전 설치비율)
├─ summarize_results.py   여러 시드 결과 요약표
├─ upper_bound.py         완전정보 상한 LP (사후 참고선)
├─ reference_lines.py     마진 규칙, 차익 상한, 완전정보 상한, 본전 합격선 (학습 없음)
├─ judge_candidates.py    개선 후보 판정, 2014 지표 · 규칙 · 강건성 표
├─ sensitivity.py         비용 민감도 (본전 설치비율 재계산)
├─ spike_structure.py     원래 운영의 청구 피크 구조
├─ config.json            요금, 배터리, 학습 설정 (sha256은 사전 등록에 고정)
├─ requirements.txt
├─ PREREGISTRATION_2014.md
├─ ess/
│  ├─ annual_env.py       연간 래칫 ESS 환경 (상태 50, 행동 6, 보상 = 실제 순절감)
│  ├─ battery.py          충 · 방전 물리 제약
│  ├─ data.py             부하 CSV 읽기
│  ├─ dqn.py              Dueling Double DQN
│  ├─ replay.py           우선순위 경험 재생
│  ├─ forecaster.py       1시간 앞 τ=0.95 분위수 회귀 예측
│  ├─ rules.py            TOU · 이동 분위수 · 마진 규칙
│  ├─ lp_mpc.py           LP-MPC (개선 후보 K4)
│  ├─ tariff_engine.py    한전 요금과 래칫 계산
│  └─ economics.py        설치비, 교체, 잔존가치, 본전 설치비율
├─ final_eval/
│  ├─ run_final.sh        2014 평가 전체를 사전 등록 순서대로 한 번에 실행
│  ├─ hypotheses.py       H1~H4 판정표
│  └─ 판정_세부_사전.md    판정의 칸별/합계 읽는 법 (2014 결과 전에 기록)
├─ tests/                 단위 테스트 82개
├─ docs/                  재현과 근거 문서 (docs/README.md)
├─ data/                  부하 CSV 3개를 직접 넣는 곳 (저장소에 없음, 2절)
└─ outputs/               실행 결과 (저장소에 없음, 실행하면 생김)
```

## 1. 환경 준비

결과는 **Python 3.12.10, torch 2.15.0+cpu**(Windows, 단일 스레드 결정적 연산)로 만들었습니다. 같은 버전이면 같은 시드의 모델과 결과 파일이 바이트 단위로 같습니다.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -t .
```

테스트 82개가 통과해야 합니다(약 5초, 합성 데이터라 2절의 CSV 없이도 돌아감). 그림 스크립트만 matplotlib · pandas가 더 필요합니다(3-3).

## 2. 데이터

부하 데이터는 수업에서 받은 자료라 저장소에 넣지 않았습니다. 아래 파일 3개를 `data/`에 둡니다. 실행할 때 `settings.json`의 `data_sha256`에 기록되며, 사전 등록의 해시와 같아야 같은 결과가 나옵니다.

| 파일 | SHA-256 앞 16자리 |
|---|---|
| `factory_A_hourly_kwh_v3.csv` | `3b128d0358017ebd` |
| `factory_B_hourly_kwh_v3.csv` | `792cb270742197d0` |
| `factory_C_hourly_kwh_v3.csv` | `b9384bf0e5851ec3` |

## 3. 2014 최종 평가 재현

### 3-1. 학습 · 평가 · 후처리 한 번에

```bash
bash final_eval/run_final.sh
```

- Git Bash에서 실행합니다(스크립트의 파이썬 경로가 `.venv/Scripts/python.exe`). 다른 OS는 스크립트의 `PY=`만 바꿉니다.
- 기준 RL(B0-y1)과 사후 참고 K2를 공장 3개 × 시드 3개씩 **9개 동시에** 학습 · 평가하고(각 실행이 5% × 1·2·4시간 3칸), 경제성 · 상한 · 기준선 · 지표 · 규칙 · 강건성 · 민감도 · 스파이크 표를 만듭니다.
- 원래 실행(8코어 노트북)에서 B0-y1 학습 21분, K2 33분, 후처리 23분, 합계 약 76분 걸렸습니다(`outputs/final/logs/timing.txt`).
- 끝난 실행은 `outputs/final/logs/done_*` 표시가 남아, 다시 돌리면 건너뜁니다. 처음부터 다시 하려면 빈 `outputs/final`에서 시작합니다.

### 3-2. 가설 판정

```powershell
.venv\Scripts\python final_eval\hypotheses.py --reference outputs\final\reference_lines.csv --runs outputs\final\B0-y1 --output outputs\final\hypotheses_final.csv
```

### 3-3. 보고서 그림 · 사후 진단

```powershell
python docs\03_3차_최종발표\figures\make_figures.py          # 전체, 또는 번호만: ... make_figures.py 1 3 9s
.venv\Scripts\python docs\03_3차_최종발표\사후진단\value_probe_maxq.py . p05_h2
```

- 그림은 `outputs/`의 결과 파일만 읽고 새 계산은 하지 않습니다. matplotlib 3.11 · pandas 3.0이 있는 파이썬으로 실행하며, 글꼴은 맑은 고딕입니다. 그림은 스크립트 폴더에 생깁니다(저장소에는 넣지 않음).
- 사후 진단은 학습된 V(s) · max Q를 연중 시점별로 보고 실제 남은 보상과 비교합니다(읽기 전용, 2014 결과를 본 뒤 한 분석). 저장된 출력은 `docs/03_3차_최종발표/사후진단/value_probe_maxq_h2.txt`.

### 3-4. 2026-12-07 재현 점검

- `final_eval/hypotheses.py`를 저장소 위치에서 다시 돌린 `hypotheses_final.csv`가 2014 실행 때 저장본과 바이트 단위로 같음.
- `make_figures.py 1`로 다시 그린 그림 1이 보고서 그림과 바이트 단위로 같음.
- 단위 테스트 82개 통과.

## 4. 개발 단계 (2012 학습 → 2013 검증)

```powershell
.venv\Scripts\python run.py --stage develop --factory A --seed 0 --power-percent 5 --output outputs\develop\B0-y1\develop_A_s0
.venv\Scripts\python add_economics.py outputs\develop\B0-y1\develop_A_s0
.venv\Scripts\python summarize_results.py outputs\develop\B0-y1 --output outputs\develop\results_summary.csv
.venv\Scripts\python upper_bound.py --stage develop --output outputs\develop\upper_bound.csv
.venv\Scripts\python reference_lines.py --stage develop --power-percent 5 --runs outputs\develop\B0-y1 --output outputs\develop\reference_lines.csv
```

- `--power-percent`와 `--duration-hours`를 생략하면 출력 3·5·7% × 1·2·4시간 9칸을 모두 실행합니다. 최종 칸은 5% × 1·2·4시간입니다.
- 한 칸 학습은 약 160초입니다(단독 실행 기준).
- 출력 폴더가 이미 있으면 실행이 멈춥니다. 실험마다 새 폴더 이름을 씁니다.
- `--training-opening`의 기본값 `year1`은 모든 학습 회차를 원래 운영의 직전 해 피크로 시작합니다(평가 지표와 같은 조건). 2차 발표 때의 방식은 `carry`입니다.

### 개선 후보 옵션 K1~K5 (2013 통합 비교, 모두 사전 기준 탈락)

옵션은 모두 기본 꺼짐이고, 끄면 기준 RL(B0-y1)과 바이트 단위로 같습니다. RL에만 적용합니다.

| ID | 옵션 | 내용 |
|---|---|---|
| K1 | `--soc-reserve-level 0.5` | 래칫 달 계량 시간에 SoC ≤ 50%이면 차익 방전(행동 3·4) 금지. 피크 방어(행동 5)는 10%까지 |
| K2 | `--soc-reserve-rated` | 래칫 달에 정격 1시간 방전량을 예비로 남기고, 예측 > 청구 기준 피크인 계량 시간에 해제 |
| K3 | `--peak-lookahead` | 4시간 앞 예측 2개를 상태에 추가 (50 → 52) |
| K4 | `--lp-mpc` | 그날 남은 시간 LP-MPC가 피크 방어 · 예비량, RL은 차익 행동 5개 |
| K5 | `--loss mse` | DQN 손실 Huber → MSE |

```powershell
.venv\Scripts\python judge_candidates.py measure --variant K1 outputs\develop\K1\develop_A_s0 ... --output outputs\develop\metrics_K1.csv
.venv\Scripts\python judge_candidates.py rules --output outputs\develop\rules.csv
.venv\Scripts\python judge_candidates.py judge --metrics outputs\develop\metrics_B0-y1.csv outputs\develop\metrics_K1.csv --rules outputs\develop\rules.csv --output-dir outputs\develop
```

통과 기준은 [docs/03_3차_최종발표/최종_실험_계획.md](docs/03_3차_최종발표/최종_실험_계획.md) 5절입니다. K1과 K2는 함께 켤 수 없고, K4는 예비량 옵션과 함께 켤 수 없습니다.

## 5. 도구 정리

| 스크립트 | 하는 일 |
|---|---|
| `judge_candidates.py measure` | 실행 폴더의 설정으로 환경을 다시 만들어 마지막 모델의 M1(기본요금 절감) · M2(순절감), 본전 설치비율, D1·D2·D5·D6 진단, 위반 수를 계산. 실행 기록과 다르면 멈춤 |
| `judge_candidates.py rules` | 마진 규칙과 같은 구조 규칙(S3_r0.5, S3_rated, LP_margin) 평가 (학습 없음) |
| `judge_candidates.py judge` | 후보별 통과 기준 판정 |
| `judge_candidates.py table` | 변형 · 규칙의 칸별 M1·M2 시드 중앙값과 시드별 값 |
| `judge_candidates.py robust` | 학습한 정책을 고정하고 부하 ×0.90·0.99·1.01·1.10, 왕복 효율 0.78·0.88에서 다시 평가 |
| `sensitivity.py` | 단가 ×0.5~1.3, PNNL 2030 단가, 할인율 3·8%, 잔존가치 제외에서 본전 설치비율 재계산 |
| `spike_structure.py` | 청구를 정한 시간, 이월로 잠긴 달, 피크 폭, 월 최대 시각 예측 적중, 방어 신호 시간 |

## 6. 결과 파일

모든 결과 표에 `scenario` 열이 있습니다(`year1`: 설치 첫해 = **주 지표**, `steady`: 3년 차 = 보조). develop은 `validation_*`, final은 `test_*` 파일입니다.

| 파일 | 내용 |
|---|---|
| `<실행>/grid_summary.csv` | 칸 × 상황별 RL 마지막 모델과 규칙의 연간 순절감 |
| `<실행>/grid_economics.csv` | 정책 · 칸별 설치비, O&M, NPV, 본전 설치비율 (주 값 year1, `mixed_*`는 1년차 year1 + 2~15년차 steady) |
| `<칸>/training.csv` | 월별 순절감, 보상, loss, 탐험 확률, 마스킹 시간 |
| `<칸>/test_annual.csv`, `test_monthly.csv`, `test_hourly.csv` | 2014 정책별 요금 분해 · 월별 · 시간별 기록 (예측 · 실측 · 행동 · SoC) |
| `<칸>/final_model.pt` | 신경망 가중치 (develop은 `last_model.pt`, 참고용 `best_model.pt`) |
| `settings.json` | 단계, 데이터 해시, 실행 설정, 예측 모델 정보 |
| `outputs/final/reference_lines.csv` 외 | 3-1의 후처리 표 (상한, 기준선, 지표, 규칙, 강건성, 민감도, 스파이크) |

## 7. 결과 해석 원칙

1. **마지막 모델로 보고합니다.** 검증 연도로 고른 최고 체크포인트는 성능 수치로 쓰지 않습니다.
2. **칸별 비교는 시드 중앙값과 범위로 합니다.** 한 시드가 스파이크 한 시간을 잡으면 평균이 크게 흔들립니다.
3. **운영 순절감은 이익이 아닙니다.** 요금 절감에서 열화비와 연말 정산만 뺀 값입니다. 투자 판단은 본전 설치비율로 합니다.
4. **차이의 원인을 분해합니다.** 기본요금 · 전력량 · 열화비 · 클리핑 시간을 함께 보고, 기본요금 절감은 D5(한 시간 의존도)로 확인합니다.
5. **2014 결과를 본 뒤에는 설정 · 칸 · 판정 기준을 바꾸지 않습니다.** 이후 분석은 사후 참고로만 적습니다.
