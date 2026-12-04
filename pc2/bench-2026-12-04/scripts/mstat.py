"""mstat.py RUN_DIR... : per mini run, c1 rounds (B1, B2, A1):
pooled step ms, pooled acc/step, pooled tok/s = sum(out)/sum(wall-ttft) over spec calls,
eq tok/s = mean over requests of (1+acc)/step (each request weighs the same),
max share = biggest single request's share of all steps.
With several runs it also prints mean, sd and cv of each column."""
import json, os, sys, statistics as st
rows = []
for d in sys.argv[1:]:
    T = D = A = 0; eq = []; per = []
    for r in ("B1-warm-c1", "B2-cold-c1", "A1-warm-c1"):
        p = os.path.join(d, r, "raw.jsonl")
        if not os.path.exists(p): continue
        for l in open(p):
            j = json.loads(l)
            if j.get("step_ms") is None or not j.get("spec_drafts"): continue
            t = j["wall"] - j["ttft"]; T += t; D += j["spec_drafts"]; A += j["spec_accepted"]
            eq.append((j["spec_drafts"] + j["spec_accepted"]) / t); per.append(j["spec_drafts"])
    if not D: continue
    v = (1000 * T / D, A / D, (D + A) / T, st.mean(eq), max(per) / D)
    rows.append(v)
    print(f"{os.path.basename(d):<34} step {v[0]:.3f}  acc {v[1]:.3f}  pooled {v[2]:.1f}  eq {v[3]:.1f}  maxshare {v[4]:.2f}  reqs {len(eq)}")
if len(rows) > 1:
    for i, n in enumerate(("step", "acc", "pooled", "eq")):
        c = [r[i] for r in rows]; m = st.mean(c); s = st.stdev(c)
        print(f"  {n:<6} mean {m:.3f}  sd {s:.3f}  cv {100 * s / m:.1f}%")
