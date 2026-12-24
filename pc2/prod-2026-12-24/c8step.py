#!/usr/bin/env python3
"""c8step.py PORT LABEL [N=8] : decode step ms with N requests running at once, independent of acceptance.
N requests (thinking off, ignore_eos, 3000 tokens, temperature 0.6, fixed seeds) start together. /metrics is read
every 0.5 s; windows where all N are running give step_ms = dt / (d num_drafts / N). Reports the median of 3 rounds."""
import sys, time, json, threading, re, urllib.request, statistics
port, label = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
B = "http://localhost:%s" % port; M = "vllm/qwen3.8-flash-next"
TOP = ["TCP congestion control", "photosynthesis", "the French Revolution", "binary search trees", "how vaccines work",
       "the Roman aqueducts", "quantum entanglement", "compound interest"]
def met():
    t = urllib.request.urlopen(B + "/metrics", timeout=10).read().decode()
    g = lambda k: float(re.search(r"^" + k + r"\{[^}]*\} (\S+)", t, re.M).group(1))
    return time.time(), g("vllm:spec_decode_num_drafts_total"), g("vllm:num_requests_running"), g("vllm:spec_decode_num_accepted_tokens_total")
def req(i):
    body = {"model": M, "messages": [{"role": "user", "content": "Write a detailed, well-structured explanation of %s for a university student." % TOP[i % len(TOP)]}],
            "max_tokens": 3000, "ignore_eos": True, "temperature": 0.6, "seed": 100 + i, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(r, timeout=900).read()
res = []
for rnd in range(3):
    th = [threading.Thread(target=req, args=(i + 8 * rnd,)) for i in range(N)]
    for x in th: x.start()
    samples = []
    while any(x.is_alive() for x in th):
        samples.append(met()); time.sleep(0.5)
    for x in th: x.join()
    full = [s for s in samples if s[2] == N]
    full = full[2:]  # skip the prefill-adjacent start
    if len(full) < 4: print("too few full samples", len(full)); continue
    a, b = full[0], full[-1]
    steps = (b[1] - a[1]) / N
    ms = (b[0] - a[0]) * 1000 / steps; acc = (b[3] - a[3]) / (b[1] - a[1])
    res.append(ms); print("round %d step %.3f ms  acc %.3f  window %.1f s" % (rnd, ms, acc, b[0] - a[0]), flush=True)
print("== c8step %s N=%d: step median %.3f ms  (%s)" % (label, N, statistics.median(res), " ".join("%.3f" % r for r in res)))
