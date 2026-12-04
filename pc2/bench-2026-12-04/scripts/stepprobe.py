"""Decode step-time probe for np8f2-like servers. Fixed contexts, fixed output length, single stream.
step ms = (last token time - first token time) / (drafts counted during the request - 1).
python -I stepprobe.py [--base http://pc2:8036] [--ctx 2000,32000,100000] [--rep 4] [--out 384] [--label X]"""
import argparse, json, random, re, statistics as st, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://pc2:8037")
ap.add_argument("--model", default="vllm/qwen3.8-flash-next")
ap.add_argument("--ctx", default="2000,32000,100000")
ap.add_argument("--rep", type=int, default=4)
ap.add_argument("--out", type=int, default=384)
ap.add_argument("--label", default="")
a = ap.parse_args()

def post(path, body, stream=False):
    req = urllib.request.Request(a.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)

def drafts():
    txt = urllib.request.urlopen(a.base + "/metrics", timeout=10).read().decode()
    d = acc = 0.0
    for line in txt.splitlines():
        if line.startswith("vllm:spec_decode_num_drafts_total"):
            d += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            acc += float(line.rsplit(" ", 1)[1])
    return d, acc

def ntok(text):
    r = json.loads(post("/tokenize", {"model": a.model, "prompt": text}).read())
    return r["count"]

rng = random.Random(1234)
words = [w for w in re.split(r"\W+", open(__file__).read() * 3) if w] + ["river", "stone", "garden", "signal", "ledger", "orbit", "maple", "harbor"]
def make_ctx(target):
    parts, n = [], 0
    chunk = 2000
    while True:
        para = " ".join(rng.choice(words) for _ in range(chunk))
        parts.append(para)
        n = ntok("\n".join(parts))
        if n >= target:
            break
    text = "\n".join(parts)
    while ntok(text) > target:
        text = text[: int(len(text) * 0.97)]
    return text

res = {}
for ctx in [int(x) for x in a.ctx.split(",")]:
    body_text = make_ctx(ctx)
    vals, accs = [], []
    for r in range(a.rep):
        prompt = body_text + f"\n\nTask {r}: write a long story about the words above. Do not stop early."
        d0, a0 = drafts()
        t_first = t_last = None
        n = 0
        resp = post("/v1/completions", {"model": a.model, "prompt": prompt, "max_tokens": a.out, "min_tokens": a.out,
                                        "ignore_eos": True, "stream": True})
        t0 = time.time()
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            j = json.loads(line[5:])
            if j["choices"][0].get("text"):
                now = time.time()
                t_first = t_first or now
                t_last = now
                n += 1
        d1, a1 = drafts()
        nd = d1 - d0
        step = 1000 * (t_last - t_first) / max(nd - 1, 1)
        if r > 0:            # first rep warms the prefix cache
            vals.append(step); accs.append((a1 - a0) / max(nd, 1))
        print(f"  ctx {ctx} rep {r}: ttft {t_first - t0:.2f}s drafts {nd:.0f} step {step:.3f} ms acc {(a1 - a0) / max(nd, 1):.2f}", flush=True)
    res[ctx] = (st.median(vals), st.mean(accs))
print(f"STEPPROBE {a.label}: " + "  ".join(f"ctx{c}: {v[0]:.3f}ms (acc {v[1]:.2f})" for c, v in res.items()))
