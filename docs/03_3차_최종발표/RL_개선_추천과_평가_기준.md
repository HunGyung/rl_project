# RL 개선 추천과 평가 기준

> **작성:** 2026-12-02 · **수정:** 2026-12-03 (주 지표 year1 전환, 3-0절) · **판정 마감:** 2026-12-04 밤
> **목적:** 팀원마다 다른 RL 개선 방식을 시도해도 **같은 기준으로 비교하고 고를 수 있게** 하기 위한 문서다. 각자 실험한 방식은 마지막에 **한 PC에서 같은 환경으로 다시 돌려** 비교한다(2-4절). 팀 공통으로 바꿀 것은 [3차_개선_방향.md](3차_개선_방향.md)에 있다.
> **전제:** 방식 B(시간 시작 시점의 정보와 예측으로 결정), 2012 학습 → 2013 평가. **2014는 쓰지 않는다.**

---

## 1. 무엇을 고쳐야 하나

2013 마지막 모델 재실행과 학습 로그로 확인한 병목이다. 자세한 근거는 [3차_개선_방향.md 3-3절](3차_개선_방향.md)에 있다.

| # | 병목 | 한 줄 근거 | 겨냥하는 개선 |
|---|---|---|---|
| P1 | 피크 날 오전에 배터리를 다 씀 | 18개 모델 중 16개가 피크 시각에 SoC 0.10 | S1·S3, R3, R5 |
| P2 | 피크 방어 행동(행동 5)이 사실상 대기 | 연 540~4,711시간 선택, 실제 방전 요청 0~4시간 | R2 |
| P3 | 방어 방전량이 너무 작고 래칫 수준을 낮추지 못함 | 방전량 = 예측 − 청구 피크 (C 925kW, 실제 초과 2,315kW) | S2, R2 |
| P4 | 탐험 중 올라간 피크가 다음 회차로 이어짐 | 기본요금 절감 음수 회차가 모델당 A 11~20, B 7~19, C 2~15회 | R1 |
| P5 | 래칫 가치가 늦게, 일부만 보상됨 | 학습 데이터 끝(12월)에서 종료 | R3, R4 |
| P6 | 돌발 스파이크를 예측 못 함 (B) | 예측 2,239 대 실제 2,734kW | O1·O2 (효과 불확실) |

**기대 범위:** A·C는 P1~P5를 고치면 좋아질 여지가 있다. B는 P6 때문에 방식 B로는 어렵다. **B에서 개선되지 않는 것은 실패가 아니라 예상된 결과**로 본다.

---

## 2. 추천 개선 방식

### 2-0. 먼저: 규칙으로 하는 사전 시험 (재학습 없음, 1명, 반나절)

같은 아이디어를 **규칙으로 먼저** 시험한다. 규칙으로도 효과가 없으면 RL로 넣어도 효과를 기대하기 어렵다. 반대로 규칙이 효과를 내면 RL 개선의 **공정한 비교 기준**이 된다.

| ID | 규칙 | 겨냥 | 조정 (2012에서만) |
|---|---|---|---|
| **S1** | 단가가 같은 시간이 여럿이면 **평소 부하(2012 패턴)가 가장 큰 시간**에 방전한다 | P1 | 없음 |
| **S2** | 예측이 목표를 넘으면 초과분이 아니라 **정격 출력**으로 방전한다 | P3 | 목표 수준 |
| **S3** | 래칫 대상 달의 **피크 위험 시간대**에 SoC 예비량을 남긴다 | P1 | 예비량, 위험 시간대 |

- 차익 부분은 마진 규칙을 그대로 쓴다.
- 위험 시간대는 2012 원자료에서 정한다. 2013 피크 날짜를 보고 정하면 안 된다.
- **판단:** A·C에서 기본요금 절감이 마진 규칙보다 늘면 구조가 유효하다.

**결과 (12-03, `pilot_rules/결과_S2_S3.md`, 2012 조정 → 2013 year1 한 번):**
- **S2: 효과 없음.** 기본요금 절감 0. 피크 시각에 배터리가 이미 비어 있어(SoC 0.10) 방전량을 키워도 쓸 에너지가 없다. R2(b) 단독 개선은 기대가 낮다.
- **S3: C만 유효.** 2012 조정값 r 0.3(위험 시간대 2012 기준 13~17시). C year1 기본요금 721 / 1,441 / 2,882만, 순절감 1,042 / 2,090 / 4,247만(1·2·4h, 마진 규칙의 약 2.8배). **D5 = 0**(8/5 17시), D6 유지. A는 2012년 8·9월 피크가 이월돼 "예측 > 청구 기준" 방어가 작동하지 않았고, B는 예측 한계(P6)로 차익만 줄었다.
- S1은 하지 않았다(P1은 S3가 더 직접 다룸).
- 통과 기준 5번의 비교 규칙: 정격 방전 후보는 S2, 예비량·방어 구조 후보는 S3.

### 2-1. RL 개선 후보

| 순위 | ID | 바꾸는 것 | 겨냥 | 수정 위치 | 부담 |
|:---:|---|---|---|---|:---:|
| **1** | **R2** | **피크 방어 행동 재정의:** (a) 예측이 목표 이하이면 행동 5를 마스킹, (b) 작동하면 정격 출력으로 방전, (c) 목표를 청구 피크보다 낮게 둠 (예: 청구 피크 − k·P). (a)·(b)·(c)는 따로 시험 | P2·P3 | `annual_env.py`의 `action_mask`, `step`의 `requests` | 작음 |
| **2** | **R1** | **계량 시간 충전 마스킹:** 계량 시간(`band > 0`)에 충전 행동(0·1) 금지. 계량 시간 재충전이 필요한지 먼저 2012 상한에서 확인 | P4 | `action_mask` | 작음 |
| 2-ε | R1-ε | ε이 최솟값에 닿는 시점을 학습의 80%에서 50%로 (14주차 S10). **R1과 따로 시험** | P4 | `dqn.py`의 `decay_steps` | 작음 |
| **3** | **R4** | **학습 끝의 래칫 가치 보정:** 학습 데이터 끝에 남은 래칫 차이(ESS 이월 피크 − 원래 운영 이월 피크)를 다음 해에 영향을 주는 달 수만큼 기본요금으로 환산해 마지막 보상에 더함 | P5 | `step`의 종료 처리 | 중간 |
| **4** | **R3** | **상태 추가:** ① 현재 청구 기준이 이월 기록인지, ② 그 기록이 빠질 때까지 남은 달, ③ 빠진 뒤의 기준, ④ 오늘 남은 계량 시간의 평소 부하 최대 − 현재 예측. 한 번에 1~2개씩 | P1·P5 | `observation`, `obs_dim` | 중간 |
| **5** | **R5** | **계층형:** 차익은 마진 규칙, RL은 하루 한 번 (예비량, 목표 k)만 선택. **같은 구조의 규칙(S2+S3)과 반드시 비교** | P1·P3·P5 | 새 환경 래퍼 | 큼 |

**R4를 퍼텐셜 셰이핑(PBRS) 형태로 구현할 때 주의:** 학습 끝에 남는 래칫 비용을 퍼텐셜로 넣으면 종료 시점 퍼텐셜이 0이 아니어서 **정책이 바뀐다.** "정책을 바꾸지 않는 셰이핑(Ng 1999)"이 아니라 **학습 기간 밖의 비용을 넣는 목적 함수 보정**이라고 설명해야 한다. 매월 첫 시간의 이월 정산과 중복 계산되지 않는지 테스트로 확인한다. 평가는 원래 요금으로만 한다.

### 2-2. 선택 과제 (시간이 남을 때)

| ID | 내용 | 먼저 확인할 것 |
|---|---|---|
| O1 | 학습 데이터에만 스파이크를 무작위로 넣는 **도메인 무작위화** (14주차) | 넣는 스파이크의 크기와 빈도는 2012 원자료의 분포로 정함 |
| O2 | 4시간 앞 예측을 상태에 추가 | 2012 내부 검증에서 월 최대 피크 적중률이 1시간 예측보다 나을 때만 |
| O3 | 같은 예측을 쓰는 MPC를 비교 기준으로 추가 | 구현 시간. 예측이 같으면 B에서는 똑같이 실패할 가능성이 큼 |

### 2-3. 하지 않을 것

| 하지 않을 것 | 이유 |
|---|---|
| PER 강화, 피크 경험 과표집 | 11-18 sandbox에서 효과 없음 (피크 경험의 대부분이 이미 배터리가 빈 상태). 방식 A 가정의 결과라 참고만 |
| n-step 6 이상 | 같은 sandbox에서 길수록 나빠짐 |
| PPO·LSTM으로 교체 | 병목이 알고리즘이 아니라 행동·보상 구조에 있음 |
| 그 시간 실제 부하를 상태·방전량·진단에 쓰기 (방식 A) | 정보 누수 (2026-11-18, 12-02 팀 결정) |
| 설치비를 보상에 넣기 | 크기가 정해지면 바뀌지 않는 비용이라 운전이 달라지지 않음 |
| 2013 피크 날짜를 겨냥한 장치, 2014 사용 | 결과를 보고 맞춘 것이 됨 |

### 2-4. 각자 실험 → 한 PC에서 통합 비교 (2026-12-02 팀 결정)

> **12-03 확정:** 통합 비교 후보는 K1 예비량 50%(`soc-reserve-50`), K2 정격 1시간 예비량·K3 4시간 예측 상태(`experiment/peak-lookahead-soc-reserve`), K4 LP-MPC 분리형(`lp-mpc-hybrid`), K5 MSE 손실이다. 이식 방법·명령·순서·시간은 [최종_실험_계획.md](최종_실험_계획.md)에 있다.

팀원마다 다른 방식을 실험하고 있으므로 분담은 정하지 않는다. 대신 **각자 가장 좋은 방식을 가져와 한 PC에서 같은 환경으로 모두 다시 돌려** 비교한다. PC가 다르면 같은 시드라도 결과가 조금 달라질 수 있기 때문이다.

**가져올 것 (각자)**
1. `rl_project`의 브랜치 이름과 커밋 (예: `exp/R2b-full-discharge`). 기준 커밋은 **`year1-primary` 브랜치**(12-03, `b67ccb0`. 그 전은 `final-cleanup`)
2. 바꾼 것 한 줄 요약과 겨냥한 병목(P1~P6)
3. `config.json`에서 바꾼 값 (없으면 "없음")
4. 자기 PC에서 낸 2013 결과(4절 양식). 통합 비교 결과와 다르면 통합 비교를 따른다

**통합 비교 PC에서 할 일**
1. 환경 고정: `rl_project\.venv` (Python 3.12.10, torch 2.15.0+cpu), 같은 데이터(각 실행의 `settings.json`에 있는 `data_sha256`이 같아야 함)
2. **B0-y1을 같은 PC에서 돌린다** (3-0절). 이전 B0의 재현 확인(5절)은 코드가 같은지 보는 용도로 그대로 한다
3. 후보마다 3공장 × 시드 0·1·2 × `--power-percent 5`를 같은 명령(**`run.py`, 기본 `--training-opening year1`**)으로 실행 → `add_economics.py` → 3-3 지표 → 3-4 통과 기준
4. 결과는 `outputs/1204_compare/<후보ID>/develop_<공장>_s<시드>`에 모으고, 표 하나로 정리
5. **조합은 각각 통과한 뒤에만** 2개까지 시험한다 (예: R2(b) + R1)

같은 아이디어를 규칙으로 시험한 S1~S3 결과도 같은 표에 넣는다. 그래야 RL의 효과와 구조의 효과를 구분할 수 있다.

---

## 3. 평가 기준

### 3-0. 12-03 변경: 주 지표를 설치 첫해(year1)로 통일

2014를 보기 전에 팀이 정했다([최종 계획서 3절 결정 5](최종_계획서.md)). 바뀐 것은 다음 세 가지다.

| 항목 | 이전 (12-02) | 지금 (12-03~) |
|---|---|---|
| 판정 지표 M1·M2 | 3년 차(steady) | **설치 첫해(year1)** |
| 학습 시작 조건 | 1회차만 원래 피크로 시작, 2회차부터 직전 회차 ESS 피크를 이어받음 | **모든 회차를 원래 피크(직전 해 이력)로 다시 시작** (`run.py` 기본 `--training-opening year1`, 브랜치 `year1-primary`) |
| 비교 기준 B0 | `outputs/1122` | **B0-y1** (같은 B0를 year1 학습 조건으로 다시 학습, `rl_project/outputs/1203_b0_y1`). `outputs/1122`는 참고 |

- **이유:** steady는 평가 연도 부하가 3년 반복된다고 가정한다. 그래서 3회차의 청구 기준 피크에 그해 뒤쪽 달 피크가 미리 들어가, 상태가 미래 정보를 담게 된다(방식 B 위반은 아니지만 낙관 편향이며 피크 방어형 방식에 특히 유리). 또 이전 학습은 20회차 중 19회차가 steady와 같은 상태여서 year1 평가와 조건이 어긋났다.
- **steady는 버리지 않는다.** 래칫의 장기 효과를 보여 주는 보조 분석으로 같은 표에 적되, 판정에는 쓰지 않는다.
- **이미 판정한 후보 (12-03 year1 재판정, `pilot_mse_h3/summarize_year1.py` → `judge_year1.csv`):** 같은 모델을 year1 지표로 다시 계산해 B0-y1과 비교했다. 재학습은 하지 않았다(MSE·H3 모델은 이전 학습 조건). 둘 다 **탈락**이며 결론은 이전 판정과 같다.
  - **MSE:** 1번은 9칸 중 C 1h만 통과(순절감 2,621 / −140 / 1,150만 vs B0-y1 362~367만), 나머지 8칸은 B0-y1 범위 아래. 2번도 C 1h만 통과(시드 0·2가 기본요금 2,882·1,641만). 3번은 D5 = 0.00(모두 8/5 17시 한 시간), D6 ±1%는 유지.
  - **H3:** 1번 9칸 모두 탈락. 래칫 6개월 차익 방전을 막아 A·B 순절감이 B0-y1의 약 1/6~1/3로 줄었다. year1에서 C 스파이크를 잡은 것은 2·4시간 시드 0뿐이라(steady에서는 더 많았다) 2번도 탈락. D5 = 0.00, 5번은 규칙과 같거나 낮음.
  - **같은 구조의 규칙(마진 + 래칫 달 행동 5):** year1에서도 C 순절감 2,980 / 4,043 / 4,264만(1·2·4h), 본전 0.45 / 0.37 / 0.24로 B0-y1보다 훨씬 높지만 D5 = 0.00이고 A·B는 기본요금 절감 0이다.
  - B0-y1 자신도 기본요금 절감이 있는 시드(A 2·4h)는 D5 = 0.00이다. 즉 2013에서는 어떤 방식이든 피크 가치가 한 시간에서 나온다.

### 3-1. 고정 조건

| 항목 | 값 |
|---|---|
| 데이터 | 2012 학습 → 2013 평가 (`--stage develop`) |
| 크기 | **5% × 1·2·4시간** (`--power-percent 5`) |
| 공장 | A·B·C 모두 |
| 시드 | **0·1·2** (기존 결과와 짝지어 비교). 시간이 되면 3·4 추가 |
| 학습량 | 240개월(2012 × 20회), 다른 하이퍼파라미터는 바꾼 항목 외에는 그대로 |
| 학습 시작 조건 | **모든 회차를 원래 피크로 다시 시작** (`run.py` 기본값, 3-0절) |
| 보고 모델 | **마지막 모델**. 최고 체크포인트(2013 steady 기준)는 참고만 |
| 평가 상황 | **설치 첫해(`year1`)가 주 지표**, 3년 차(`steady`)는 보조 분석 |
| 수명 | 5,250회 |
| 정보 | 방식 B만 사용 |

### 3-2. 비교군 (모든 보고에 포함)

1. **B0-y1:** 2차 RL을 year1 학습 조건으로 다시 학습한 것 (`outputs/1203_b0_y1/develop_*_s*`, 시드 0·1·2). 이전 B0(`outputs/1122/develop_*_s*_c5250`)는 참고
2. **마진 규칙** (`reference_lines.py`가 학습 없이 계산)
3. **같은 구조의 규칙** (행동이나 구조를 바꾼 경우. 예: R2(b)라면 S2)
4. **완전정보 상한** (참고선)

### 3-3. 지표

**필수 지표 (판정에 사용)**

| ID | 지표 | 계산 |
|---|---|---|
| M1 | **기본요금 절감** (설치 첫해, 만 원) | `last_validation_annual.csv`에서 `scenario = year1` 행의 `demand_saving_won`. 공장별 시드 중앙값과 범위 |
| M2 | **운영 순절감** (설치 첫해) | `year1` 행의 `net_saving_won` |
| M3 | 3년 차 순절감 (**보조, 판정에 쓰지 않음**) | `steady` 행의 `net_saving_won` |
| M4 | **본전 설치비율과 합격선 달성률** (15년 모두 year1 절감으로 계산, 코드 수정 후) | `add_economics.py` 후 `reference_lines.py --runs <후보 실행 폴더>`의 `pass_line`, `rl_attainment_median`. 달성률 = (BE − BE마진) ÷ (BE상한 − BE마진). 5%·1시간 합격선은 B 87%, C 92% |

**진단 지표 (원인 설명에 사용, 이 값에 맞춰 튜닝하지 않음)**

| ID | 지표 | 기대 |
|---|---|---|
| D1 | 청구 기준 피크 시각의 SoC (A 7/18 14시, B 1/10 20시, C 8/5 17시) | 0.10보다 높아짐 |
| D2 | 행동 5의 실제 방전 요청 시간 수 | 0~4시간에서 늘어남 |
| D3 | 학습 중 기본요금 절감이 음수인 회차 수 | R1에서 줄어듦 |
| D4 | 청구 피크를 원래 운영보다 낮춘 달 수 | 늘어남 |
| D5 | **한 시간 의존성:** 기본요금을 가장 크게 줄인 한 시간의 방전을 0으로 바꿨을 때 남는 개선 비율 | 50% 이상 |
| D6 | **부하 ±1%** 변화에서 개선 유지 여부 | 유지 |
| D7 | 학습 곡선(시드 평균 ± 표준편차), 제약 위반 시간 | 위반 0 |

### 3-4. 통과 기준 (12/4 판정, 미리 고정)

아래를 **모두** 만족해야 2014 평가에 넣는다. M1·M2는 12-03부터 **year1** 값이고, 비교 기준은 **B0-y1**이다(3-0절).

1. **해가 없다:** 세 공장 모두 M2 시드 중앙값이 B0-y1의 시드 범위 아래로 내려가지 않는다.
2. **피크가 좋아진다:** A·C 중 한 곳 이상에서 M1 시드 중앙값이 B0-y1보다 크다. 그 공장에서 **같은 시드끼리 비교해 3개 중 2개 이상**(5개면 4개 이상)이 좋아진다.
3. **한 시간에 의존하지 않는다:** D5에서 개선의 50% 이상이 남고, D6 ±1%에서도 개선이 유지된다.
4. **위반 0, 방식 B 정보만 사용한다.**
5. **구조를 바꾼 경우:** 같은 구조의 규칙보다 낫거나 같다. 같으면 "RL 학습 효과"가 아니라 "구조 효과"로 보고한다.

통과한 방식이 여럿이면 **더 단순한 것**을 고른다. 통과한 것이 없으면 B0-y1로 2014를 평가하고, 시험 결과를 원인 분석으로 발표한다.

### 3-5. 결과 해석

| 규칙 사전 시험 | RL 개선 | 해석 | 발표에서 할 말 |
|:---:|:---:|---|---|
| 개선 | 개선 | 구조가 효과 있고 RL도 학습함 | RL과 규칙의 차이가 RL의 몫 |
| 개선 | 실패 | **학습 문제** (보상 신호, 탐험) | R1·R4 쪽 원인 |
| 실패 | 실패 | **정보 문제** (예측) | 방식 B의 한계, 특히 B 공장 |
| 실패 | 개선 | RL이 규칙보다 더 배움 | 가장 좋은 경우. D5·D6를 반드시 확인 |

### 3-6. 공정성 규칙

- **한 번에 하나만 바꾼다.** 조합은 각각 통과한 뒤에만 시험한다.
- 같은 시드, 같은 학습량, 같은 평가 구간을 쓴다. 비교 규칙도 2012에서 같은 정도로 조정한다.
- 2013 피크 날짜와 시각은 **진단 지표로만** 보고, 설정을 고르는 데 쓰지 않는다.
- 시도한 변형은 **실패를 포함해 모두** 보고 양식에 남긴다.
- **기준 재현 확인:** 코드를 바꾸기 전에 현재 코드로 B0 한 칸을 다시 돌려 `outputs/1122`의 값과 같은지 확인한다(아래 5절). 다르면 B0도 새로 돌린다.

---

## 4. 실험 보고 양식

각자 아래 표를 채워 팀 문서에 붙인다.

```markdown
### [ID] 실험 이름 — 담당자, 날짜
- 바꾼 것 (한 가지): 
- 겨냥한 병목: P?
- 코드: 브랜치 `exp/<ID>`, 커밋 `<hash>`
- 출력 폴더: `rl_project/outputs/1203_<ID>/`

| 공장 | 칸 | M1 기본요금 절감 year1 (B0-y1 → 개선, 시드 중앙값 [범위]) | M2 순절감 year1 | M3 3년 차(참고) | 좋아진 시드 수 | D1 피크 시각 SoC | D2 행동 5 방전 요청 | D5 한 시간 의존 | D6 ±1% |
|---|---|---|---|---|---|---|---|---|---|
| A | 5%·1h | | | | /3 | | | | |
| A | 5%·4h | | | | /3 | | | | |
| B | 5%·1h | | | | /3 | | | | |
| … | | | | | | | | | |

- 같은 구조의 규칙 결과: 
- 통과 기준 1~5: ✅/❌
- 해석 (3-5 표 기준): 
```

---

## 5. 실행 방법 (PowerShell, `rl_project` 폴더에서)

**기준 재현 확인 (먼저 한 번)**

```powershell
.venv\Scripts\python run.py --stage develop --factory A --seed 0 --power-percent 5 --duration-hours 1 --training-opening carry --output outputs\check_B0\develop_A_s0
```

`outputs\check_B0\develop_A_s0\grid_summary.csv`의 `rl_last_net_won`(`steady`·`year1` 두 행)이 `outputs\1122\develop_A_s0_c5250\grid_summary.csv`의 `p05_h1` 행과 같은지 본다. 이전 B0와 같은 학습 조건이 되도록 `--training-opening carry`를 붙인다(12-03 이 PC에서 모델 파일까지 바이트 단위로 같음을 확인).

**개선 실험** (공장·시드마다 한 번, 5% × 1·2·4시간 3칸). 12-03부터 **브랜치 `year1-primary`를 기준으로** 각자 브랜치를 만들거나 합친다. `run.py`의 기본값이 year1 학습이므로 명령은 그대로다(3-0절).

```powershell
.venv\Scripts\python run.py --stage develop --factory A --seed 0 --power-percent 5 --output outputs\1204_R2b\develop_A_s0
```

```powershell
.venv\Scripts\python run.py --stage develop --factory B --seed 0 --power-percent 5 --output outputs\1204_R2b\develop_B_s0
```

- B0-y1은 위 명령에서 출력 폴더만 `outputs\1203_b0_y1\develop_<공장>_s<시드>`로 바꾼 것이다(12-03 이 PC에서 실행).
- 이전 브랜치(`final-cleanup`)에서 분기한 팀원은 `year1-primary`를 먼저 합친다. 합치지 않으면 이전 학습 조건(carry)으로 돌아가 비교가 공정하지 않다.
- 각 실행의 `settings.json`에 `training_opening: year1`이 있는지 확인한다.

- `rl_project\data`에 A·B·C가 모두 있으면 `--data`는 생략해도 된다(2026-12-02부터 이 PC는 세 파일 모두 있음). 다른 PC에서는 데이터 해시를 [rl_project/README.md](../../rl_project/README.md)와 대조한다.
- 기준 코드는 `rl_project`의 `year1-primary` 브랜치다(12-03). `--training-opening carry`로 돌리면 `outputs/1122`와 모델이 바이트 단위로 같다(12-02 `final-cleanup`, 12-03 `year1-primary` 모두 확인).
- 출력 폴더가 이미 있으면 실행이 멈춘다. 실험마다 새 이름을 쓴다.
- 경제성은 실행 폴더마다 붙인다. 결과는 그 폴더의 `grid_economics.csv`에 저장된다.

```powershell
.venv\Scripts\python add_economics.py outputs\1203_R2b\develop_A_s0
```
- **시간 (12-03 실측, 이 PC 8코어):** year1 학습으로 C 5%·1h 시드 0 한 칸만 돌리면 **160초**. 12-02 MSE·H3 실험에서는 9개를 동시에 돌려 칸당 약 4분이었다. 따라서 3공장 × 시드 3 = 9개를 동시에 돌리면(각 3칸) **약 12~15분**, final(480회차)은 그 약 2배로 예상한다.

---

## 6. 부록: 측정 코드

### 6-1. D3 학습 중 기본요금 절감이 음수인 회차 수

```python
import csv
from collections import defaultdict

def negative_passes(training_csv, threshold_won=-10_000):
    """training.csv에서 회차(12개월)별 기본요금 절감 합계가 음수인 회차 수와 최솟값(만 원)."""
    by_pass = defaultdict(float)
    for row in csv.DictReader(open(training_csv, encoding="utf-8-sig")):
        by_pass[int(row["training_pass"])] += float(row["demand_saving_won"])
    values = [by_pass[k] for k in sorted(by_pass)]
    return sum(v < threshold_won for v in values), min(values) / 1e4, values[-1] / 1e4

print(negative_passes(r"outputs\1122\develop_A_s0_c5250\p05_h4\training.csv"))
```

### 6-2. D1·D2 마지막 모델로 피크 날 SoC와 행동 5 확인

`rl_project` 폴더에서 실행한다. 학습하지 않고 저장된 모델로 2013 설치 첫해(year1)만 다시 계산한다(12-03 전 결과는 `"steady"`로 계산했다). **상태나 행동을 바꾼 실험은 그 실험의 환경과 모델 클래스로 바꿔서** 써야 한다.

```python
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, ".")
from run import load_months, flat, forecasts_for_year, Evaluator, PERCENTILE_RULE
from ess.forecaster import QuantileForecaster
from ess.rules import percentile_thresholds
from ess.dqn import DuelingQ

PEAK = {"A": ("2013-07-18", 14), "B": ("2013-01-10", 20), "C": ("2013-08-05", 17)}

def peak_day_check(factory, run_dir, hours=1, power=5):
    base = json.loads(Path("config.json").read_text(encoding="utf-8"))
    cfg = dict(base, factory=factory)
    months = load_months(Path("..") / "data" / f"factory_{factory}_hourly_kwh_v3.csv", (2012, 2013))
    by_year = lambda y: {k: v for k, v in months.items() if k[0] == y}
    train = by_year(2012)
    maximum = max(x for _, x in flat(train))
    rows = flat(months)
    forecaster = QuantileForecaster(train, cfg, tau=cfg["forecaster_tau"])
    forecast_at = {d: v for (d, _), v in zip(rows, forecasts_for_year(months, forecaster))}
    limit_at = dict(zip((d for d, _ in rows), percentile_thresholds(rows, **PERCENTILE_RULE)))
    case = dict(cfg, power_fraction=power / 100, duration_hours=hours)
    evaluator = Evaluator(case, maximum, by_year(2013), by_year(2012), forecast_at, limit_at)
    model = DuelingQ(50, 6)
    model.load_state_dict(torch.load(Path(run_dir) / f"p{power:02d}_h{hours}" / "last_model.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    history = evaluator.run("year1", "rl", model).history
    day, hour = PEAK[factory]
    at_peak = next(r for r in history if r["timestamp"] == f"{day}T{hour:02d}:00:00")
    return dict(action5_hours=sum(r["action"] == 5 for r in history),
                action5_discharge_requests=int(sum(r["action"] == 5 and r["requested_kw"] < 0 for r in history)),
                soc_before_peak=round(at_peak["soc_before"], 2), discharge_at_peak_kw=round(at_peak["discharge_kw"]),
                demand_saving_manwon=round(sum(r["base_demand_won"] - r["demand_won"] for r in history) / 1e4))

print(peak_day_check("C", r"outputs\1122\develop_C_s0_c5250", hours=1))
```

### 6-3. M4 합격선 달성률

```python
def attainment(be_policy, be_margin, be_upper):
    """마진 규칙을 0, 완전정보 상한을 1로 놓은 본전 설치비율의 상대 위치."""
    return (be_policy - be_margin) / (be_upper - be_margin)

# 5%·1시간, 2013, year1 기준(12-03): 마진 규칙 0.033, 상한 B 1.140 · C 0.494 (이전 식 C 1.080)
# 실제 비교에서는 계산하지 말고 reference_lines.py --runs <후보 폴더>의 rl_attainment_median을 쓴다
print(attainment(1.0, 0.033, 1.140), attainment(1.0, 0.033, 0.494))  # 합격선 B 0.87, C 2.10 (이전 식 C 0.92)
```

**B0-y1 달성률 (12-03, `rl_project/outputs/1203_b0_y1/reference_lines.csv`, 후보 비교의 기준값):**

| 5% | A | B | C |
|---|---|---|---|
| 1시간 | −1.6% (합격선 329%) | −3.2% (87%) | 0.0% (210%) |
| 2시간 | −0.5% (346%) | −3.0% (107%) | −0.3% (256%) |
| 4시간 | **23.5%** (539%) | −4.6% (180%) | −0.6% (433%) |

A 4시간만 0을 넘는 것은 시드 중앙값인 시드 2가 기본요금 306만 원을 줄였기 때문이다.
