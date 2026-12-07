"""H1~H4 판정표 (판정_세부_사전.md의 읽는 법 그대로). 2013 리허설 입력으로 먼저 검증한 뒤 2014에 쓴다.

  python final_eval/hypotheses.py --reference <reference_lines.csv> --runs <RL 실행 상위 폴더> --output <csv>

출력: <output> (가설 · 공장 · 칸별 값과 판정), 화면에 요약.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import median

CONDITIONS = ("p05_h1", "p05_h2", "p05_h4")
FACTORIES = ("A", "B", "C")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def grid(runs_dir):
    """{(공장, 칸, 정책): [시드별 year1 본전 설치비율]}, {(…): [mixed]}"""
    found, mixed = {}, {}
    for run in sorted(Path(runs_dir).iterdir()):
        path = run / "grid_economics.csv"
        if not path.exists():
            continue
        factory = run.name.split("_")[1]
        for r in read_csv(path):
            if r["condition"] not in CONDITIONS:
                continue
            assert r["economics_basis"] == "year1", path
            key = (factory, r["condition"], r["policy"])
            found.setdefault(key, []).append(float(r["breakeven_ratio"]))
            mixed.setdefault(key, []).append(float(r["mixed_breakeven_ratio"]))
    return found, mixed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    ref = {(r["factory"], r["condition"]): r for r in read_csv(a.reference) if r["condition"] in CONDITIONS}
    assert len(ref) == 9, f"reference cells {len(ref)}"
    be, be_mixed = grid(a.runs)
    rows, verdict = [], {}
    f = lambda r, k: float(r[k])

    # H1 칸별 (판정) + 공장별 합계 (참고)
    cell_ok = []
    for fa in FACTORIES:
        for c in CONDITIONS:
            v = f(ref[fa, c], "margin_share_of_arbitrage")
            cell_ok.append(v >= 0.95)
            rows.append(dict(hypothesis="H1", factory=fa, condition=c, value=v, threshold=0.95, holds=v >= 0.95, note="cell"))
        s = sum(f(ref[fa, c], "margin_year1_net_won") for c in CONDITIONS) / \
            sum(f(ref[fa, c], "arbitrage_upper_year1_net_won") for c in CONDITIONS)
        rows.append(dict(hypothesis="H1", factory=fa, condition="sum", value=round(s, 4), threshold=0.95, holds=s >= 0.95,
                         note="factory sum (reference)"))
    verdict["H1"] = "지지" if all(cell_ok) else f"기각 ({sum(cell_ok)}/9칸 ≥ 0.95)"

    # H2 공장별 합계
    h2 = {}
    for fa in FACTORIES:
        up = sum(f(ref[fa, c], "upper_year1_net_won") for c in CONDITIONS)
        arb = sum(f(ref[fa, c], "arbitrage_upper_year1_net_won") for c in CONDITIONS)
        share = 1 - arb / up
        h2[fa] = share >= 0.8
        rows.append(dict(hypothesis="H2", factory=fa, condition="sum", value=round(share, 4), threshold=0.8,
                         holds=share >= 0.8, note=f"upper {up/1e4:.0f}만, arbitrage {arb/1e4:.0f}만"))
        for c in CONDITIONS:
            rows.append(dict(hypothesis="H2", factory=fa, condition=c, value=f(ref[fa, c], "peak_share_of_upper"),
                             threshold=0.8, holds="", note="cell (reference)"))
    verdict["H2"] = "지지" if all(h2.values()) else "공장별: " + ", ".join(f"{k} {'지지' if v else '기각'}" for k, v in h2.items())

    # H3 공장별
    h3 = {}
    for fa in FACTORIES:
        u1, u4 = f(ref[fa, "p05_h1"], "upper_breakeven"), f(ref[fa, "p05_h4"], "upper_breakeven")
        m1, m4 = f(ref[fa, "p05_h1"], "margin_breakeven"), f(ref[fa, "p05_h4"], "margin_breakeven")
        h3[fa] = (u1 > u4, m4 > m1)
        rows.append(dict(hypothesis="H3", factory=fa, condition="upper 1h>4h", value=f"{u1:.4f} vs {u4:.4f}", threshold="",
                         holds=u1 > u4, note=""))
        rows.append(dict(hypothesis="H3", factory=fa, condition="margin 4h>1h", value=f"{m4:.4f} vs {m1:.4f}", threshold="",
                         holds=m4 > m1, note=""))
    verdict["H3"] = ", ".join(f"{k} {'지지' if all(v) else '기각' + ('(상한 1h≤4h)' if not v[0] else '') + ('(마진 4h≤1h)' if not v[1] else '')}"
                              for k, v in h3.items())

    # H4 칸별
    h4_fail = []
    for fa in FACTORIES:
        for c in CONDITIONS:
            for policy in ("rule_tou", "rule_percentile"):
                vals = be[fa, c, policy]
                assert max(vals) - min(vals) < 1e-9, (fa, c, policy, vals)   # 규칙은 시드와 무관
                rows.append(dict(hypothesis="H4", factory=fa, condition=c, value=vals[0], threshold=1, holds=vals[0] < 1,
                                 note=f"{policy}, mixed {be_mixed[fa, c, policy][0]}"))
                if vals[0] >= 1:
                    h4_fail.append(f"{fa} {c} {policy}")
            m = f(ref[fa, c], "margin_breakeven")
            rows.append(dict(hypothesis="H4", factory=fa, condition=c, value=m, threshold=1, holds=m < 1,
                             note=f"rule_margin, mixed {ref[fa, c]['margin_breakeven_mixed']}"))
            if m >= 1:
                h4_fail.append(f"{fa} {c} margin")
            rl = be[fa, c, "rl"]
            assert len(rl) == 3, (fa, c, rl)
            rows.append(dict(hypothesis="H4", factory=fa, condition=c, value=max(rl), threshold=1, holds=max(rl) < 1,
                             note=f"rl max of seeds {rl}, median {median(rl)}, mixed max {max(be_mixed[fa, c, 'rl'])}"))
            if max(rl) >= 1:
                h4_fail.append(f"{fa} {c} rl")
    verdict["H4"] = "지지" if not h4_fail else "기각: " + "; ".join(h4_fail)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k, v in verdict.items():
        print(k, v)
    for r in rows:
        print(r, file=sys.stderr)


if __name__ == "__main__":
    main()
