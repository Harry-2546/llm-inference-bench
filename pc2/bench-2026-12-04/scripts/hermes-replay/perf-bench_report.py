#!/usr/bin/env python3
"""Report + fidelity gate over a replay run's raw.jsonl.

    python perf-bench_report.py --raw <run>/raw.jsonl --profile <profile.json>
        [--expect-warm-hit 0.90] [--expect-cold-hit 0.05] [--size-tol 0.10] [--json OUT]

Gate (FAIL = the run did not reproduce the intended shape; numbers must not be quoted):
  1. size: every call calibrated, median(in / target_in) within +-size-tol, and
     (when the profile has a current-engine size histogram for the source)
     >= 80% of calls inside that histogram's 5-95% band
  2. cache: warm arm mean cached/prefix_tokens >= expect-warm-hit (the prefix
     was really reused); cold arm mean cached/in <= expect-cold-hit
  3. >= 5 ok calls per source x arm and failure rate <= 10%
  4. traffic guard (meta.json next to raw.jsonl): no foreign request reached
     the engine during the run (engine finished-request delta <= requests sent,
     nothing still running at the end)
INFO only (never FAIL): output composition (tool-call reply rate, reasoning
share vs the profile), output length vs profile, truncation rate, and the
historical agent.log latency per input bin (a faster config must not FAIL).
decode tok/s = out / (wall - ttft). pooled = sum(out) / sum(wall - ttft): at n=5 the
per-call decode is two clusters (tool-call JSON ~470-550, reasoning ~200-290,
by MTP acceptance), so the p50 jumps between them, the pooled value does not.
step ms / acc (concurrency 1 only, INFO): MTP verify step time and accepted
tokens per step from the engine's spec_decode counters around each call.
decode = (1 + acc) / step. The step time is the engine's speed and repeats
to ~0.1 ms, acc follows what the model happened to write (sampling is not
reproducible on this engine, even at temperature 0), so compare runs by
step ms and read decode p50 together with acc.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "bench_common", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "perf-hermes-bench-common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)


def pct(values, q):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    return _common.percentile(v, q)


def rnd(x, n=3):
    return None if x is None else round(x, n)


def shape_band(bench_in, hist):
    if not bench_in or not hist or not hist.get("n"):
        return None
    lo, hi = _common._hist_band(hist, 0.05, 0.95)
    return round(sum(1 for b in bench_in if lo <= b < hi) / len(bench_in), 3)


def guard_check(guard, failures, warnings):
    if not guard:
        warnings.append("no traffic guard in meta.json (older run or meta missing); "
                        "foreign traffic was not checked")
    elif not guard.get("available"):
        warnings.append("endpoint has no /metrics; foreign traffic was not checked")
    else:
        if guard.get("foreign") or guard.get("busy_at_end"):
            failures.append(f"traffic guard: engine finished {guard['engine_delta']} requests, we sent "
                            f"{guard['sent']}, {guard.get('busy_at_end', 0)} still running at the end "
                            "(foreign traffic mixed into the run)")
        if guard.get("lost"):
            warnings.append(f"traffic guard: {guard['lost']} of our requests never reached the engine")


def build_report(recs, prof, args, guard=None):
    ok = [r for r in recs if r.get("ok")]
    fail = [r for r in recs if not r.get("ok")]
    rows, failures, warnings = {}, [], []
    guard_check(guard, failures, warnings)
    if recs and len(fail) / len(recs) > 0.10:
        failures.append(f"failure rate {len(fail)}/{len(recs)} > 10%")
    for key in sorted({(r["source"], r.get("arm")) for r in ok}):
        source, arm = key
        rs = [r for r in ok if (r["source"], r.get("arm")) == key]
        entry = prof.get("sources", {}).get(source) or {}
        sh = entry.get("size_hist") or {}
        name = f"{source}/{arm}"
        ttfts = [r.get("ttft") for r in rs]
        dec_rs = [r for r in rs if r.get("out") and r.get("ttft") and r.get("wall") and r["wall"] > r["ttft"]]
        decodes = [r["out"] / (r["wall"] - r["ttft"]) for r in dec_rs]
        dec_time = sum(r["wall"] - r["ttft"] for r in dec_rs)
        size_ratio = [r["in"] / r["target_in"] for r in rs if r.get("in") and r.get("target_in")]
        med_ratio = pct(size_ratio, 0.5)
        band = shape_band([r["in"] for r in rs if r.get("in")], sh.get("in"))
        outs = [r.get("out") for r in rs]
        reas = [r["reasoning"] / r["out"] for r in rs if r.get("reasoning") is not None and r.get("out")]
        stepped = [r for r in rs if r.get("step_ms")]
        drafts = sum(r["spec_drafts"] for r in stepped)
        row = {
            "n": len(rs),
            "ttft_p50": rnd(pct(ttfts, 0.5)), "ttft_p90": rnd(pct(ttfts, 0.9)),
            "wall_p50": rnd(pct([r["wall"] for r in rs], 0.5)),
            "decode_tps_p50": rnd(pct(decodes, 0.5), 1),
            "decode_tps_pooled": rnd(sum(r["out"] for r in dec_rs) / dec_time, 1) if dec_time else None,
            "step_ms_p50": rnd(pct([r["step_ms"] for r in stepped], 0.5), 2),
            "accept_per_step": rnd(sum(r["spec_accepted"] for r in stepped) / drafts, 2) if drafts else None,
            "in_p50": pct([r.get("in") for r in rs], 0.5),
            "size_ratio_p50": rnd(med_ratio), "inside_profile_band": band,
            "calibrated": all(r.get("calibrated") for r in rs),
            "sized_from": sorted({r.get("sized_from") for r in rs}),
            "out_p50": pct(outs, 0.5),
            "profile_out_p50": _common._hist_pct(sh["out"], 0.5) if sh.get("out") else None,
            "truncated_rate": rnd(sum(1 for r in rs if r.get("finish_reason") == "length") / len(rs)),
            "reply_has_tool_call": rnd(sum(1 for r in rs if r.get("out_tool_call")) / len(rs)),
            "reasoning_share_p50": rnd(pct(reas, 0.5)),
            "profile_reasoning_share": entry.get("reasoning_share"),
        }
        if len(rs) < 5:
            failures.append(f"{name}: only {len(rs)} ok calls (<5)")
        if not row["calibrated"]:
            failures.append(f"{name}: some calls were not size-calibrated (no /tokenize?)")
        if med_ratio is not None and abs(med_ratio - 1) > args.size_tol:
            failures.append(f"{name}: median in/target {med_ratio:.3f} off by > {args.size_tol:.0%}")
        if band is not None and band < 0.8:
            failures.append(f"{name}: only {band:.0%} of calls inside the profile 5-95% size band")
        if band is None:
            warnings.append(f"{name}: profile has no current-engine size histogram for {source}; "
                            "sizes are from the all-history ledger mean (shape unverified)")
        if arm == "warm":
            hits = [r["prefix_hit"] for r in rs if r.get("prefix_hit") is not None]
            row["prefix_hit_mean"] = rnd(sum(hits) / len(hits)) if hits else None
            if not hits:
                failures.append(f"{name}: no cached_tokens in usage, prefix reuse unverifiable")
            elif row["prefix_hit_mean"] < args.expect_warm_hit:
                failures.append(f"{name}: warm prefix hit {row['prefix_hit_mean']:.2f} < {args.expect_warm_hit} "
                                "(prefix not reused: check prefix caching on the server)")
            if max(hits, default=0) > 1.02:
                failures.append(f"{name}: a measured call hit {max(hits):.2f} of its prefix "
                                "(the cold delta came from cache, TTFT too low)")
        else:
            # the tool-definition block renders first and is identical in every
            # request (as in production), so it may always hit; exclude it
            hc = [max(0, (r.get("cached") or 0) - (r.get("fixed_tokens") or 0)) /
                  max(1, (r.get("in") or 1) - (r.get("fixed_tokens") or 0))
                  for r in rs if r.get("cached") is not None]
            row["cold_hit_mean"] = rnd(sum(hc) / len(hc)) if hc else None
            if hc and row["cold_hit_mean"] > args.expect_cold_hit:
                failures.append(f"{name}: cold hit {row['cold_hit_mean']:.2f} > {args.expect_cold_hit} "
                                "(cold prefixes are not unique)")
        rows[name] = row

    # historical latency reference (info only)
    ref = (prof.get("turn_shape") or {}).get("latency_reference_info_only") or {}
    lat = []
    for b, vals in sorted(ref.items(), key=lambda x: int(x[0])):
        bench = [r["wall"] for r in ok if r.get("in") and _common.bin_of(r["in"]) == int(b)]
        lat.append({"bin": _common.bin_label(int(b)), "real_n": len(vals),
                    "real_p50": rnd(_common.percentile(sorted(vals), 0.5), 2),
                    "bench_n": len(bench), "bench_wall_p50": rnd(pct(bench, 0.5), 2)})
    return {"verdict": "PASS" if not failures else "FAIL", "gate_failures": failures,
            "warnings": warnings, "traffic_guard": guard, "n_total": len(recs), "n_ok": len(ok), "n_fail": len(fail),
            "failures_sample": [f.get("error") for f in fail[:3]], "rows": rows,
            "latency_reference_info_only": lat}


def render_md(rep):
    out = [f"verdict: {rep['verdict']}  ({rep['n_ok']}/{rep['n_total']} ok)"]
    g = rep.get("traffic_guard") or {}
    if g.get("available"):
        out.append(f"traffic guard: sent {g['sent']}, engine finished {g['engine_delta']}, "
                   f"foreign {g['foreign']}, lost {g['lost']}")
    out.append("")
    out.append("| source/arm | n | TTFT p50/p90 s | wall p50 s | decode p50 / pooled tok/s | step ms p50 | acc/step "
               "| in p50 | in/target | band | hit | out p50 (profile) | trunc | tool-call reply "
               "| reasoning share (profile) |")
    out.append("|" + "---|" * 15)
    for k, r in rep["rows"].items():
        hit = r.get("prefix_hit_mean", r.get("cold_hit_mean"))
        out.append(f"| {k} | {r['n']} | {r['ttft_p50']}/{r['ttft_p90']} | {r['wall_p50']} | {r['decode_tps_p50']} / {r.get('decode_tps_pooled')} "
                   f"| {r.get('step_ms_p50')} | {r.get('accept_per_step')} | {r['in_p50']} | {r['size_ratio_p50']} | {r['inside_profile_band']} | {hit} "
                   f"| {r['out_p50']} ({r['profile_out_p50']}) | {r['truncated_rate']} | {r['reply_has_tool_call']} "
                   f"| {r['reasoning_share_p50']} ({r['profile_reasoning_share']}) |")
    if rep["gate_failures"]:
        out += ["", "gate failures:"] + [f"- {f}" for f in rep["gate_failures"]]
    if rep["warnings"]:
        out += ["", "warnings:"] + [f"- {w}" for w in rep["warnings"]]
    if rep["latency_reference_info_only"]:
        out += ["", "historical latency (agent.log, info only, never a gate):", "",
                "| input bin | real n | real p50 s | bench n | bench wall p50 s |", "|---|---|---|---|---|"]
        out += [f"| {x['bin']} | {x['real_n']} | {x['real_p50']} | {x['bench_n']} | {x['bench_wall_p50']} |"
                for x in rep["latency_reference_info_only"]]
    return "\n".join(out)


def _selftest():
    class A:
        expect_warm_hit, expect_cold_hit, size_tol = 0.90, 0.05, 0.10
    prof = {"sources": {"local": {"reasoning_share": 0.5, "size_hist": {
        "in": {"counts": [0, 0, 0, 0, 0, 0, 0, 100, 0, 0, 0], "n": 100, "sum": 0},
        "out": {"counts": [0, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0], "n": 100, "sum": 0}}},
        "desktop": {"reasoning_share": 0.2}},
        "turn_shape": {"latency_reference_info_only": {"7": [5.0, 6.0, 7.0]}}}
    good = {"ok": True, "source": "local", "arm": "warm", "in": 100000, "target_in": 101000,
            "prefix_tokens": 95000, "cached": 94000, "prefix_hit": 94000 / 95000, "out": 600,
            "reasoning": 300, "ttft": 0.8, "wall": 5.0, "finish_reason": "stop", "calibrated": True,
            "sized_from": "size_hist", "out_tool_call": True}
    G = {"available": True, "sent": 12, "engine_delta": 12, "busy_at_start": 0, "busy_at_end": 0,
         "foreign": 0, "lost": 0}
    rep = build_report([dict(good) for _ in range(6)], prof, A, G)
    assert rep["verdict"] == "PASS", rep["gate_failures"]
    mixed = build_report([dict(good) for _ in range(6)], prof, A, dict(G, engine_delta=15, foreign=3))
    assert any("traffic guard" in f for f in mixed["gate_failures"])
    assert any("traffic guard" in f for f in build_report(
        [dict(good) for _ in range(6)], prof, A, dict(G, busy_at_end=1))["gate_failures"])
    assert build_report([dict(good) for _ in range(6)], prof, A)["warnings"]
    assert rep["rows"]["local/warm"]["decode_tps_p50"] == round(600 / 4.2, 1)
    assert rep["rows"]["local/warm"]["step_ms_p50"] is None
    assert rep["rows"]["local/warm"]["decode_tps_pooled"] == round(600 / 4.2, 1)
    mix = [dict(good, out=o, wall=0.8 + t) for o, t in ((500, 1.0), (500, 1.0), (300, 1.5), (300, 1.5), (300, 1.5))]
    mrow = build_report(mix, prof, A, G)["rows"]["local/warm"]
    assert mrow["decode_tps_p50"] == 200.0 and mrow["decode_tps_pooled"] == round(1900 / 6.5, 1), mrow
    sp = [dict(good, spec_drafts=100 + k, spec_accepted=500 - k, step_ms=6.7 + k / 100) for k in range(6)]
    srow = build_report(sp, prof, A, G)["rows"]["local/warm"]
    assert srow["step_ms_p50"] == 6.72 and srow["accept_per_step"] == round(2985 / 615, 2), srow
    bad = [dict(good, **{"in": 60000}) for _ in range(6)]               # 40% undersized
    assert any("in/target" in f for f in build_report(bad, prof, A)["gate_failures"])
    nohit = [dict(good, prefix_hit=0.3) for _ in range(6)]
    overhit = [dict(good, prefix_hit=1.2) for _ in range(6)]
    assert any("cold delta came from cache" in f for f in build_report(overhit, prof, A)["gate_failures"])
    assert any("warm prefix hit" in f for f in build_report(nohit, prof, A)["gate_failures"])
    cold = [dict(good, arm="cold", cached=0, prefix_hit=None) for _ in range(6)]
    assert build_report(cold, prof, A, G)["verdict"] == "PASS"
    dk = [dict(good, source="desktop", sized_from="ledger_mean") for _ in range(6)]
    assert build_report(dk, prof, A)["warnings"]
    md = render_md(rep)
    _common.audit_text(md, "selftest report")
    print("report selftest: PASS (size gate, warm/cold cache gate, traffic guard, unverified-source warning, decode math)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--expect-warm-hit", type=float, default=0.90)
    ap.add_argument("--expect-cold-hit", type=float, default=0.05)
    ap.add_argument("--size-tol", type=float, default=0.10)
    ap.add_argument("--json", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return
    if not args.raw or not args.profile:
        ap.error("--raw and --profile are required outside --selftest")
    recs = [json.loads(l) for l in open(args.raw, encoding="utf-8") if l.strip()]
    prof = json.load(open(args.profile, encoding="utf-8"))
    meta_path = os.path.join(os.path.dirname(os.path.abspath(args.raw)), "meta.json")
    guard = None
    if os.path.exists(meta_path):
        guard = json.load(open(meta_path, encoding="utf-8")).get("traffic_guard")
    rep = build_report(recs, prof, args, guard)
    md = render_md(rep)
    _common.audit_text(md, "report")
    print(md)
    md_path = os.path.join(os.path.dirname(os.path.abspath(args.raw)), "bench-results.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(f"\nsaved: {md_path}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        print(f"report -> {args.json}")
    sys.exit(0 if rep["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
