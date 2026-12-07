"""사후 진단(읽기 전용): 2014 final_model.pt의 V(s)·max Q를 연중 시점별로 보고, 실제 남은 보상 합과 비교한다.
저장소 파일은 바꾸지 않는다. 사용: <rl_project>/.venv/Scripts/python value_probe.py <rl_project 경로>"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import run
from ess.dqn import DuelingQ, greedy

torch.set_num_threads(1)
cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
probe = {"01-01 00시": (1, 1, 0), "07-01 00시": (7, 1, 0), "08-06 12시": (8, 6, 12), "12-31 23시": (12, 31, 23)}
cond = sys.argv[2] if len(sys.argv) > 2 else "p05_h2"
power, hours = int(cond[1:3]), int(cond.split("_h")[1])
print(f"cond {cond}")
for f in "ABC":
    c = dict(cfg, factory=f)
    inputs = run.prepare_stage("final", c, ROOT / "data" / f"factory_{f}_hourly_kwh_v3.csv")
    case = dict(c, power_fraction=power / 100, duration_hours=hours)
    for s in (0, 1, 2):
        ev = inputs.evaluator(case)
        env = ev.rl_env
        env.set_opening(ev.prior_peaks)
        model = DuelingQ(env.obs_dim, env.n_actions)
        model.load_state_dict(torch.load(ROOT / f"outputs/final/B0-y1/final_{f}_s{s}/{cond}/final_model.pt",
                                         map_location="cpu", weights_only=True))
        model.eval()
        state, done = env.reset(), False
        rec, rewards = [], []
        while not done:
            date = env.rows[env.i][0]
            mask = env.action_mask()
            with torch.no_grad():
                x = torch.from_numpy(state).unsqueeze(0)
                feat = model.features(x)
                v = float(model.value(feat)[0, 0])
                q = model(x)[0].masked_fill(~torch.from_numpy(mask), -torch.inf)
            rec.append((date, v, float(q.max())))
            action = greedy(model, state, mask)
            state, r, done, _ = env.step(action)
            rewards.append(r)
        togo = np.cumsum(np.asarray(rewards)[::-1])[::-1]
        total = togo[0]
        out = []
        for name, (mo, d, h) in probe.items():
            k = next(i for i, (dt, _, _) in enumerate(rec) if (dt.month, dt.day, dt.hour) == (mo, d, h))
            out.append(f"{name}: V {rec[k][1]:7.1f} maxQ {rec[k][2]:7.1f} 남은보상 {togo[k]:7.1f}")
        vs = np.array([v for _, v, _ in rec])
        qs = np.array([q for _, _, q in rec])
        corr = np.corrcoef(vs, togo)[0, 1]
        corr_q = np.corrcoef(qs, togo)[0, 1]
        print(f"{f} s{s} 연간 보상 합 {total:8.1f} | " + " | ".join(out)
              + f" | corr(V, 남은보상) {corr:.2f} | corr(maxQ, 남은보상) {corr_q:.2f} | 1/1 비율 V {total / rec[0][1]:.1f} maxQ {total / rec[0][2]:.1f}"
              + f" | maxQ-V 평균 {np.mean(qs - vs):.2f} 최대 {np.max(qs - vs):.2f}", flush=True)
