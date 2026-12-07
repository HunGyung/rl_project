#!/usr/bin/env bash
# 2014 평가 1회 (PREREGISTRATION_2014.md 5절 순서 그대로, 태그 final-eval = d5d30c4)
# 12-04 12:27 강제 재부팅 뒤 수정(명령·인자는 같음): 실행이 종료 코드 0으로 끝나면 logs/done_<변형>_<공장>_s<시드> 표시.
# 다시 돌리면 표시가 있는 실행은 건너뛰고, 표시 없는 실행 폴더는 _crashed_<시각>/로 옮긴 뒤 그 실행만 처음부터 다시 한다
# (단일 스레드 · 결정적 학습이라 같은 시드면 결과가 같다). 후처리는 학습이 모두 끝난 뒤 매번 전부 다시 한다(몇 분).
# 저장소용 사본: 원래 outputs/final/에서 실행했던 스크립트를 final_eval/로 옮기며 아래 cd 경로만 바꿈(명령 · 인자는 같음).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/final
LOG=$OUT/logs
T=$LOG/timing.txt
mkdir -p $LOG
echo "start $(date '+%F %T') commit $(git rev-parse --short HEAD) tag $(git describe --tags --exact-match 2>/dev/null) dirty=$(git status --short | wc -l)" >> $T
declare -A OPT=([B0-y1]="" [K2]="--soc-reserve-rated")
for V in B0-y1 K2; do
  start=$(date +%s); mkdir -p $OUT/$V; n=0
  for F in A B C; do for S in 0 1 2; do
    R=final_${F}_s$S
    [ -f $LOG/done_${V}_$R ] && continue
    if [ -e $OUT/$V/$R ]; then B=$OUT/_crashed_$(date +%Y%m%d_%H%M)/$V; mkdir -p $B; mv $OUT/$V/$R $B/; echo "$V $R partial moved to $B" >> $T; fi
    ( $PY run.py --stage final --factory $F --seed $S --power-percent 5 ${OPT[$V]} --output $OUT/$V/$R > $LOG/${V}_$R.log 2>&1 \
      && touch $LOG/done_${V}_$R ) &
    n=$((n+1))
  done; done
  wait
  done_n=$(ls $LOG/done_${V}_* 2>/dev/null | wc -l)
  echo "$V train started=$n done=$done_n/9 $(( $(date +%s) - start ))s $(date '+%T')" >> $T
  [ $done_n -eq 9 ] || { echo "$V train FAILED, stop" >> $T; exit 1; }
done
for V in B0-y1 K2; do
  for d in $OUT/$V/final_*; do $PY add_economics.py $d >> $LOG/${V}_economics.log 2>&1 || echo "economics FAIL $d" >> $T; done
done
echo "economics done $(date '+%T')" >> $T
$PY summarize_results.py $OUT/B0-y1 --output $OUT/results_summary_B0-y1.csv > $LOG/summarize.log 2>&1;  echo "summarize exit=$? $(date '+%T')" >> $T
$PY upper_bound.py --stage final --output $OUT/upper_bound.csv > $LOG/upper_bound.log 2>&1;               echo "upper_bound exit=$? $(date '+%T')" >> $T
$PY reference_lines.py --stage final --power-percent 5 --runs $OUT/B0-y1 --output $OUT/reference_lines.csv > $LOG/reference_lines.log 2>&1; echo "reference_lines exit=$? $(date '+%T')" >> $T
$PY judge_candidates.py measure --variant B0-y1 $OUT/B0-y1/final_* --output $OUT/metrics_B0-y1.csv --workers 8 > $LOG/measure_B0-y1.log 2>&1; echo "measure B0-y1 exit=$? $(date '+%T')" >> $T
$PY judge_candidates.py measure --variant K2 $OUT/K2/final_* --output $OUT/metrics_K2.csv --workers 8 > $LOG/measure_K2.log 2>&1;          echo "measure K2 exit=$? $(date '+%T')" >> $T
$PY judge_candidates.py rules --stage final --rule rule_margin S3_rated --output $OUT/rules_final.csv > $LOG/rules.log 2>&1;            echo "rules exit=$? $(date '+%T')" >> $T
$PY judge_candidates.py table --metrics $OUT/metrics_B0-y1.csv $OUT/metrics_K2.csv --rules $OUT/rules_final.csv --output $OUT/table_final.csv > $LOG/table.log 2>&1; echo "table exit=$? $(date '+%T')" >> $T
$PY judge_candidates.py robust --variant B0-y1 $OUT/B0-y1/final_* --rule-stage final --output $OUT/robust_final.csv > $LOG/robust.log 2>&1; echo "robust exit=$? $(date '+%T')" >> $T
$PY sensitivity.py --reference $OUT/reference_lines.csv --runs $OUT/B0-y1 --output $OUT/sensitivity_final.csv > $LOG/sensitivity.log 2>&1; echo "sensitivity exit=$? $(date '+%T')" >> $T
$PY spike_structure.py --stage final --output $OUT/spike_final.csv > $LOG/spike.log 2>&1;                  echo "spike exit=$? $(date '+%T')" >> $T
echo "end $(date '+%F %T')" >> $T
