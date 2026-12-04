"""c1cmp.py DIR_A DIR_B : pooled step/acc/tok/s and equal-weight tok/s for B1 and A1 in each, plus a paired
per-request comparison (same source + index) of (1+acc)/step, with a bootstrap 95% interval of the mean ratio."""
import json, os, sys, random, statistics as st
def load(d, r):
    out = {}
    for i, l in enumerate(open(os.path.join(d, r, "raw.jsonl"))):
        j = json.loads(l)
        if j.get("ok") and j.get("spec_drafts") and j["wall"] > j["ttft"]:
            out[(j["source"], i)] = j
    return out
def summ(rows):
    D = sum(j["spec_drafts"] for j in rows); A = sum(j["spec_accepted"] for j in rows); T = sum(j["wall"] - j["ttft"] for j in rows)
    eq = st.mean((j["spec_drafts"] + j["spec_accepted"]) / (j["wall"] - j["ttft"]) for j in rows)
    return f"n {len(rows)} step {1000*T/D:.3f} acc {A/D:.3f} pooled {(D+A)/T:.1f} eq {eq:.1f}"
a, b = sys.argv[1], sys.argv[2]
allr = []
for r in ("B1-warm-c1", "A1-warm-c1"):
    if not all(os.path.exists(os.path.join(d, r, "raw.jsonl")) for d in (a, b)): continue
    x, y = load(a, r), load(b, r)
    print(r); print("  A", summ(list(x.values()))); print("  B", summ(list(y.values())))
    for k in x.keys() & y.keys():
        f = lambda j: (j["spec_drafts"] + j["spec_accepted"]) / (j["wall"] - j["ttft"])
        allr.append(f(y[k]) / f(x[k]))
import math
rng = random.Random(0); m = math.exp(st.mean(math.log(v) for v in allr))
allr = [math.log(v) for v in allr]
bs = sorted(math.exp(st.mean(rng.choices(allr, k=len(allr)))) for _ in range(2000))
print(f"paired B/A per-request tok/s ratio: geomean {m:.3f}  95% [{bs[50]:.3f}, {bs[1949]:.3f}]  pairs {len(allr)}")
