# 2014 평가 사전 등록 (2026-12-04, 2014 실행 전 고정)

이 파일과 함께 커밋한 코드(태그 `final-eval`)로 2014를 **한 번** 평가한다. 결과를 본 뒤에는 아래 내용을 바꾸지 않는다.
결정의 근거와 배경은 팀 문서 `docs/03_3차_최종발표/최종_계획서.md` 7절(사전 등록), `최종_실험_계획.md` 5-3절(통합 비교 판정)에 있다.

## 1. 고정한 것

| 항목 | 값 |
|---|---|
| 데이터 분할 | 2012~2013 학습 → 2014 평가 1회 (`run.py --stage final`, 480개월, 시드 0·1·2) |
| 학습 조건 | `--training-opening year1`: 2012년·2013년을 각각 설치 첫해로 학습 (연말 종료·정산, 2013년은 원래 운영의 2012 피크로 시작) |
| 최종 칸 | 출력 5% × 명목 1·2·4시간, A·B·C |
| 주 지표 | 2014 설치 첫해(year1) 순절감 M2·기본요금 절감 M1, 본전 설치비율(15년 모두 year1 절감). steady는 참고 |
| 공휴일 | 2014-09-10 대체공휴일 포함(한전 공급약관세칙 별표: 「관공서의 공휴일에 관한 규정」의 공휴일, 임시공휴일만 제외) |
| `config.json` sha256 | `f16cb4aa25bd354973c5692525d9d43464516542273701b2c8d9618a4615e330` |
| 데이터 sha256 | A `3b128d03…7faa`, B `792cb270…5473`, C `b9384bf0…29fe` (`data/factory_*_hourly_kwh_v3.csv`) |

## 2. 평가 대상

| 구분 | 대상 | 역할 |
|---|---|---|
| **주 결론** | **B0-y1** (옵션 없음) | 2014 RL 성능. 통합 비교(12-03, K1~K5)에서 통과 후보가 없어 B0 |
| 기준선 | 원래 운영, TOU, 이동 분위수, 마진 규칙, 차익 상한, 완전정보 상한 | 같은 칸·같은 2014 부하 |
| 사후 참고 | **K2**(`--soc-reserve-rated`)와 같은 구조 규칙 **S3_rated** | 2013 C 절감(구조 효과, D5 0)이 2014에도 반복되는지. 가설 판정·결론에 쓰지 않고, 주 결론을 K2로 바꾸지 않는다 |

## 3. 가설 (2014 year1)

| # | 가설 | 판정 |
|---|---|---|
| H1 | 요금 차익은 규칙으로 충분하다 | `reference_lines.py --stage final`의 `margin_share_of_arbitrage`가 세 공장 모두 0.95 이상 |
| H2 | ESS 가치의 대부분은 피크 대응에서 나온다 | 최종 칸 합계에서 완전정보 상한 순절감 중 피크 몫(`peak_share_of_upper`)이 0.8 이상 |
| H3 | 피크를 줄일 수 있는 운영에서는 짧은 배터리가 유리하다 | 5%에서 완전정보 상한의 본전 설치비율이 1시간 > 4시간, 마진 규칙은 4시간 > 1시간 (공장별) |
| H4 | 현재 설치비에서 실제 운영 정책은 본전에 못 미친다 | TOU·이동 분위수·마진 규칙·RL의 본전 설치비율이 모든 최종 칸에서 1 미만 |
| H5 | — | 판정하지 않음 (통과한 개선 RL 없음) |

**K2 사후 참고의 읽는 법:** C 5% × 1·2·4시간에서 K2·S3_rated·B0-y1의 M1·M2 시드 중앙값과 K2 시드별 D5를 적는다.
- K2와 S3_rated 모두 C 기본요금 절감 > 0이고 차이가 작으면: "예비량 구조의 효과가 2014에도 반복된다"
- 둘 다 0이면: "2013 C 절감은 그해 스파이크 한 시간에 맞은 결과였다"
- K2 > S3_rated(만 원 반올림 중앙값)이면: "RL이 구조에 더한 몫"으로 기록만 한다
- A·B에서 K2가 B0-y1보다 낮은지도 함께 적는다

## 4. 보조 분석 (판정 없음, 정의 고정)

| 분석 | 도구 | 조건 |
|---|---|---|
| 강건성 | `judge_candidates.py robust` | B0-y1 9개 모델과 마진 규칙. 2014 부하 ×0.90·0.99·1.01·1.10(예측·분위수 기준 다시 만듦), 왕복 효율 0.78·0.88. 재학습 없음, 마진 규칙 판단표는 기준 효율 0.83 |
| 비용 민감도 | `sensitivity.py` | 장비·설치·교체·폐기 단가 ×0.5·0.7·0.9·1.1·1.3, PNNL 2030 단가, 할인율 3·8%, 잔존가치 제외. 운전은 그대로 |
| 스파이크 구조 | `spike_structure.py --stage final` | 청구 기준 피크(가장 많은 달의 청구를 정한 계량 시간), 래칫 이월로 잠긴 달, 피크 폭(1·3·5%), 월 최대 시각 예측 적중, 방어 신호 시간 |
| K2 참고표 | `judge_candidates.py table` | 3절 읽는 법 |

## 5. 실행 순서 (12/5)

```powershell
.venv\Scripts\python -m unittest discover -s tests
# 공장 F = A B C, 시드 S = 0 1 2 (9개 동시)
.venv\Scripts\python run.py --stage final --factory F --seed S --power-percent 5 --output outputs\final\B0-y1\final_F_sS
.venv\Scripts\python run.py --stage final --factory F --seed S --power-percent 5 --soc-reserve-rated --output outputs\final\K2\final_F_sS
.venv\Scripts\python add_economics.py outputs\final\<변형>\final_F_sS
.venv\Scripts\python summarize_results.py outputs\final\B0-y1 --output outputs\final\results_summary_B0-y1.csv
.venv\Scripts\python upper_bound.py --stage final --output outputs\final\upper_bound.csv
.venv\Scripts\python reference_lines.py --stage final --power-percent 5 --runs outputs\final\B0-y1 --output outputs\final\reference_lines.csv
.venv\Scripts\python judge_candidates.py measure --variant B0-y1 outputs\final\B0-y1\final_* --output outputs\final\metrics_B0-y1.csv
.venv\Scripts\python judge_candidates.py measure --variant K2 outputs\final\K2\final_* --output outputs\final\metrics_K2.csv
.venv\Scripts\python judge_candidates.py rules --stage final --rule rule_margin S3_rated --output outputs\final\rules_final.csv
.venv\Scripts\python judge_candidates.py table --metrics outputs\final\metrics_B0-y1.csv outputs\final\metrics_K2.csv --rules outputs\final\rules_final.csv --output outputs\final\table_final.csv
.venv\Scripts\python judge_candidates.py robust --variant B0-y1 outputs\final\B0-y1\final_* --rule-stage final --output outputs\final\robust_final.csv
.venv\Scripts\python sensitivity.py --reference outputs\final\reference_lines.csv --runs outputs\final\B0-y1 --output outputs\final\sensitivity_final.csv
.venv\Scripts\python spike_structure.py --stage final --output outputs\final\spike_final.csv
```

## 6. 리허설 (2013, `outputs/1204_rehearsal`)

같은 도구를 develop(2013)에 돌려 확인했다. 규칙 18칸·B0-y1 지표 27칸이 12-03 값과 같고, 강건성 기준 조건 36칸이 실행 기록과 같으며 위반 0, 기준선 표의 기존 열이 이전 표와 같고, 민감도 기준 시나리오가 기준선 표와 같다. 2014 데이터로는 아무것도 평가하지 않았다.
