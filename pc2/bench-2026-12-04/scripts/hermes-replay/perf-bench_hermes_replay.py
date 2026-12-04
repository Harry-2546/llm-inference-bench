#!/usr/bin/env python3
"""Load generator: hits the endpoint with requests shaped like real Hermes
turns, either from the measured per-message distributions (Mode B, default)
or from frozen real request skeletons (Mode A).

    python perf-bench_hermes_replay.py [--base-url URL] [--model ID] \\
        [--profile PATH] [--sources local,cron,gui,telegram] \\
        [--mode B|A] [--arm warm|cold] [--n 30] [--concurrency 1] [--seed 1] \\
        [--max-context 262144] [--max-tokens N] [--dry] [--calibrate-only] \\
        [--check] [--selftest]

Shape rules (aligned with the production wire shape):
  - no sampling params (Hermes sends zero sampling keys to custom providers);
    reasoning_effort passed through (default medium, --no-reasoning omits it)
  - conversation-valid history: system, user, then assistant turns; every
    assistant tool call is followed by its tool result(s); an assistant turn
    without a call is followed by a user message. Per-message sizes are drawn
    from the profile's real per-category length histograms, and per-turn
    probabilities (thinking / text / call, calls per message, user turns) come
    from the same histograms' counts, which reproduces the measured input mix
    (tool results ~48%, thinking ~28%, tool args ~17%, user ~4%, text ~4%)
  - the prefix ends with an assistant message whose tool call(s) are still
    pending; the measured call appends their tool result(s) (the "cold delta"),
    exactly like a live Hermes continuation turn
  - sizes are calibrated against the server's real tokenizer (vLLM /tokenize,
    no generation) for BOTH arms: prefix and cold delta separately. Structure
    and text use separate RNGs, so a size rescale changes lengths only, not
    the turn structure, and calibration converges in 1-3 tokenize calls
  - warm arm: one primer on the prefix, then the measured call (prefix + fresh
    cold delta). cold arm: no primer; every call has a unique prefix
  - --prefix-tag TAG (warm arm only): each prefix nonce comes from TAG and the
    request's seed instead of os.urandom, so later warm rounds of the same run
    rebuild the same prefixes and their primers hit the cache instead of
    prefilling 80-180K tokens again. The cold delta then starts with its own
    random nonce, so the measured call still prefills it fresh. A new TAG
    per run keeps runs apart
  - output stops naturally; max_tokens is only a safety cap (profile out-hist
    p99 bin edge, min 2048) and the truncation rate is reported
"""
import argparse, hashlib, json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "bench_common", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "perf-hermes-bench-common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)

CAL_TOL = 0.03          # calibration target: within 3% of the wanted token count
CAL_ITERS = 5
MIN_MSG_CHARS = 16
SKEL_MIN_MSGS = 8       # Mode A uses only real skeletons with history (half the dumps are system+user only)
TEMPLATE_TOK_PER_MSG = 8  # chat-template control tokens per message (role markers, newlines)
ASSIST_SPLIT = {"thinking": 0.58, "args": 0.35, "text": 0.07}   # assistant chars split for Mode A (v2 report mix)


# ---------- per-turn probabilities from the profile ----------
def turn_probs(prof):
    """Per-assistant-message probabilities, from the real per-category message
    counts in msg_length_hists (state.db, numbers only). The histograms count
    only non-empty fields, so the number of assistant messages is approximated
    by the most frequent assistant field."""
    h = prof.get("msg_length_hists") or {}
    n = {k: (h.get(k) or {}).get("n", 0) for k in
         ("assistant_tool_args", "thinking", "assistant_text", "tool_results", "user")}
    a = max(n["assistant_tool_args"], n["thinking"], n["assistant_text"], 1) / 0.97
    return {"p_think": min(n["thinking"] / a, 1.0),
            "p_text": min(n["assistant_text"] / a, 1.0),
            "p_call": min(n["assistant_tool_args"] / a, 1.0),
            "calls_per_msg": max(n["tool_results"] / max(n["assistant_tool_args"], 1), 1.0),
            "p_user": min(n["user"] / a, 0.5)}


def _tool_names(tools):
    names = [(t.get("function") or {}).get("name") for t in tools or []]
    return [x for x in names if x] or ["terminal", "read_file", "execute_code", "write_file", "patch"]


def _uniform_mean(h):
    """Mean that sample_hist (uniform inside each bin) would produce."""
    e = _common.BIN_EDGES
    tot = 0.0
    for i, c in enumerate(h["counts"]):
        lo = e[i]
        hi = e[i + 1] if i + 1 < len(e) else max(lo * 2, lo + 1)
        tot += c * (lo + hi - 1) / 2
    return tot / max(h["n"], 1)


def _draw(prof, cat, srng):
    """One message size (chars) from the real per-category histogram, rescaled
    so the draws keep the category's TRUE mean (sum/n): uniform sampling inside
    wide log bins otherwise biases means by up to ~20%."""
    h = (prof.get("msg_length_hists") or {}).get(cat)
    if not (h and h.get("n")):
        return max(srng.randint(200, 4000), MIN_MSG_CHARS)
    v = _common.sample_hist(h, srng)
    if h.get("sum"):
        v = v * (h["sum"] / h["n"]) / max(_uniform_mean(h), 1)
    return max(int(v), MIN_MSG_CHARS)


# ---------- skeleton plans (structure only, no text) ----------
# A plan is a list of steps: ("system", chars) ("user", chars)
# ("assistant", {"thinking": c, "text": c, "calls": [args_chars, ...]}) ("tool", chars)
# Text is rendered later by render(plan, scale, trng), so rescaling never
# changes structure.

def plan_mode_b(prof, srng, budget_tok):
    """Mode B plan sized to ~budget_tok NOMINAL tokens (chars * real-traffic
    tok/char ratio). The nominal budget only fixes the structure; real token
    counts come from calibration."""
    r = prof["ratios_tok_per_char"]
    p = turn_probs(prof)
    plan = [("system", _draw(prof, "system_prompt_chars", srng))]
    used = plan[0][1] * r["system"]
    u = _draw(prof, "user", srng)
    plan.append(("user", u)); used += u * r["user"]
    need_user = False
    while True:
        step = []
        # user turns follow assistant turns that made no call (the data: user msgs per
        # assistant msg 0.12 ~= 1 - p_call 0.13), never inserted at random
        if need_user:
            u = _draw(prof, "user", srng)
            step.append(("user", u)); need_user = False
        a = {"thinking": 0, "text": 0, "calls": []}
        if srng.random() < p["p_think"]:
            a["thinking"] = _draw(prof, "thinking", srng)
        if srng.random() < p["p_text"]:
            a["text"] = _draw(prof, "assistant_text", srng)
        if srng.random() < p["p_call"]:
            k = int(p["calls_per_msg"]) + (1 if srng.random() < p["calls_per_msg"] % 1 else 0)
            total_args = _draw(prof, "assistant_tool_args", srng)
            a["calls"] = [max(total_args // k, MIN_MSG_CHARS)] * k
        if not (a["thinking"] or a["text"] or a["calls"]):
            a["text"] = _draw(prof, "assistant_text", srng)
        step.append(("assistant", a))
        if a["calls"]:
            step += [("tool", _draw(prof, "tool_results", srng)) for _ in a["calls"]]
        else:
            need_user = True
        cost = sum(_nominal(s, r) for s in step)
        if used + cost > budget_tok and len(plan) > 2:
            break
        plan += step
        used += cost
    return _end_with_pending(prof, srng, plan)


def _nominal(step, r):
    role, v = step
    if role == "assistant":
        return v["thinking"] * r["thinking"] + v["text"] * r["assistant_text"] + \
            sum(v["calls"]) * r["assistant_tool_args"]
    return v * {"system": r["system"], "user": r["user"], "tool": r["tool_results"]}[role]


def _end_with_pending(prof, srng, plan):
    """Strip a trailing resolved/plain tail so the plan ends with an assistant
    message whose calls are pending (their results form the cold delta)."""
    while plan and plan[-1][0] == "tool":
        plan.pop()
    if plan and plan[-1][0] == "assistant" and plan[-1][1]["calls"]:
        return plan
    a = {"thinking": _draw(prof, "thinking", srng), "text": 0,
         "calls": [_draw(prof, "assistant_tool_args", srng)]}
    plan.append(("assistant", a))
    return plan


def plan_mode_a(skeleton):
    """Mode A plan from one frozen real skeleton (role, chars). The skeleton's
    last message is the real 'new' part of that request and becomes the cold
    delta; everything before it is the prefix. Assistant chars are split into
    thinking/args/text; an assistant followed by k tool messages gets k calls."""
    seq = [(r, max(int(c), MIN_MSG_CHARS)) for r, c in skeleton]
    plan = []
    i = 0
    while i < len(seq):
        role, c = seq[i]
        if role == "assistant":
            k = 0
            while i + 1 + k < len(seq) and seq[i + 1 + k][0] == "tool":
                k += 1
            a = {"thinking": int(c * ASSIST_SPLIT["thinking"]), "text": int(c * ASSIST_SPLIT["text"]),
                 "calls": [max(int(c * ASSIST_SPLIT["args"]) // k, MIN_MSG_CHARS)] * k if k else []}
            if not k:
                a["text"] += int(c * ASSIST_SPLIT["args"])
            plan.append(("assistant", a))
        elif role in ("system", "user", "tool"):
            if role == "tool" and not (plan and plan[-1][0] in ("assistant", "tool")):
                plan.append(("user", c))        # stray tool without a call: keep the size, fix the role
            else:
                plan.append((role, c))
        i += 1
    return _split_delta(plan)


DB_ROLES = ("user", "assistant", "tool")


def load_db_skeletons(path, min_msgs):
    """data/workload_skeletons-db.json -> {source: [[skeleton, ...] per session]}.
    Keeps chat roles only (drops e.g. session_meta rows), skeletons with at
    least min_msgs messages, and only those whose last message is a user or
    tool message (the real new part of that request). Session ids are used
    for grouping in memory only and are never written anywhere."""
    _common.audit_json_file(path)
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data.get("sources"), dict):      # r3 layout: {"_per_call_wire_injections", "sources"}
        data = data["sources"]
    out, kept, dropped = {}, 0, 0
    for source, lst in data.items():
        if source.startswith("_"):
            continue
        by_sess = {}
        for e in lst:
            ms = [m for m in e.get("msgs", []) if m.get("role") in DB_ROLES]
            if len(ms) < min_msgs or ms[-1]["role"] == "assistant":
                dropped += 1
                continue
            by_sess.setdefault(e.get("session"), []).append(ms)
            kept += 1
        if by_sess:
            out[source] = list(by_sess.values())
    return out, kept, dropped


def plan_from_db(msgs, sys_chars):
    """Plan from one state.db skeleton. Unlike the request dumps it carries
    real per-message thinking / text / tool-argument sizes, so no fixed split
    is needed. The system prompt is not in state.db and is drawn from the
    profile. Sizes use thinking_chars (one copy) and args_chars (arguments
    only), never thinking_wire_chars or args_json_chars: the chat template
    renders past thinking once even when both reasoning keys are sent, and
    renders only name + arguments of a tool call, not its id or type
    (verified with /tokenize on vLLM, +0 tokens for either)."""
    plan = [("system", sys_chars)]
    for i, m in enumerate(msgs):
        role = m["role"]
        if role == "assistant":
            k = 0
            while i + 1 + k < len(msgs) and msgs[i + 1 + k]["role"] == "tool":
                k += 1
            a = {"thinking": int(m.get("thinking_chars") or 0), "text": int(m.get("content_chars") or 0),
                 "calls": []}
            args = int(m.get("args_chars") or 0)
            if k:
                a["calls"] = [max(args // k, MIN_MSG_CHARS)] * k
            else:
                a["text"] += args
            if not (a["thinking"] or a["text"] or a["calls"]):
                a["text"] = MIN_MSG_CHARS
            plan.append(("assistant", a))
        else:
            c = max(int(m.get("content_chars") or 0), MIN_MSG_CHARS)
            if role == "tool" and not (plan and plan[-1][0] in ("assistant", "tool")):
                plan.append(("user", c))
            else:
                plan.append((role, c))
    return _split_delta(plan)


def load_recall(path):
    """Supermemory recall block (<memory-context>) from the skeleton file's
    _wire_vs_stored section (ANSWER r4): appended to the newest user message
    at send time and never stored in state.db, so Mode A must add it.
    Returns {"p": share, "edges": [...], "counts": [...]} or None."""
    data = json.load(open(path, encoding="utf-8"))
    rc = (data.get("_wire_vs_stored") or {}).get("memory_context_recall") or {}
    h = rc.get("hist") or {}
    p = rc.get("observed_share_of_dump_user_msgs")
    if not (h.get("n") and h.get("edges_chars") and p):
        return None
    return {"p": min(float(p), 1.0), "edges": h["edges_chars"], "counts": h["counts"], "n": h["n"]}


def _draw_edges(edges, counts, srng):
    """One value from a plain bin histogram (uniform inside the bin)."""
    x = srng.random() * sum(counts)
    for i, c in enumerate(counts):
        x -= c
        if x < 0:
            return srng.randint(edges[i], edges[i + 1] - 1)
    return edges[-2]


def inject_recall(plan, dplan, recall, srng):
    """With the measured per-request share, grow the newest user message
    (delta first, else the prefix) by one recall block. Returns the added
    chars (0 when not injected)."""
    if not recall or srng.random() >= recall["p"]:
        return 0
    add = _draw_edges(recall["edges"], recall["counts"], srng)
    for seq in (dplan, plan):
        for i in range(len(seq) - 1, -1, -1):
            if seq[i][0] == "user":
                seq[i] = ("user", seq[i][1] + add)
                return add
    return 0


def _split_delta(plan):
    """Last real message becomes the cold delta (with its tool siblings)."""
    delta = plan.pop() if len(plan) > 2 else None
    if delta and delta[0] == "tool":
        # last real message was a tool result: keep its siblings in the delta too
        tail = [delta]
        while plan and plan[-1][0] == "tool":
            tail.insert(0, plan.pop())
        return plan, tail
    return plan, [delta] if delta else []


# ---------- rendering ----------
def render(plan, scale, trng, tools, nonce=""):
    """Turn a plan into OpenAI messages; every length is multiplied by scale.
    nonce (per request, random) heads the system prompt so no two requests,
    and no two runs, share a prefix beyond the fixed tool-definition block.
    Returns (messages, pending_call_ids)."""
    names = _tool_names(tools)
    msgs, pending = [], []
    for role, v in plan:
        if role == "system":
            msgs.append({"role": "system", "content": (f"[session {nonce}] " if nonce else "")
                         + _common.filler_chars("prose", v * scale, trng)})
        elif role == "user":
            msgs.append({"role": "user", "content": _common.task_prompt(trng) + " " +
                         _common.filler_chars("prose", v * scale, trng)})
        elif role == "assistant":
            m = {"role": "assistant", "content": _common.filler_chars("prose", v["text"] * scale, trng)
                 if v["text"] else ""}
            if v["thinking"]:
                # Hermes re-sends past thinking under BOTH keys with identical text
                # (ANSWER-20261202 item 8); vLLM renders it once (verified)
                th = _common.filler_chars("prose", v["thinking"] * scale, trng)
                m["reasoning_content"] = th
                m["reasoning"] = th
            if v["calls"]:
                m["tool_calls"] = []
                for c in v["calls"]:
                    cid = f"call_{_common.unique_token_hex(trng, 3)}"
                    m["tool_calls"].append({"id": cid, "type": "function",
                                            "function": {"name": trng.choice(names),
                                                         "arguments": _common.args_json(c * scale, trng)}})
                pending = [tc["id"] for tc in m["tool_calls"]]
            else:
                pending = []
            msgs.append(m)
        elif role == "tool":
            cid = pending.pop(0) if pending else None
            if cid is None:
                raise ValueError("plan has a tool result without a pending call")
            msgs.append({"role": "tool", "tool_call_id": cid,
                         "content": _common.filler_chars("code", v * scale, trng)})
    return msgs, pending


def prefix_nonce(tag, mode, tseed):
    """Same tag + mode + request seed -> same 12-hex nonce (shared prefix)."""
    return hashlib.sha256(f"{tag}:{mode}:{tseed}".encode()).hexdigest()[:12]


def render_delta(delta_plan, pending, scale, trng, dnonce=""):
    """Cold delta: tool results for the pending calls (and/or a user turn).
    dnonce (shared prefixes only) heads the first delta message, so a delta is
    never served from an earlier round's cache."""
    out = render_delta_body(delta_plan, pending, scale, trng)
    if dnonce and out:
        out[0] = dict(out[0], content=f"[{dnonce}] " + out[0]["content"])
    return out


def render_delta_body(delta_plan, pending, scale, trng):
    out = []
    pend = list(pending)
    for role, v in delta_plan:
        if role == "tool" and pend:
            out.append({"role": "tool", "tool_call_id": pend.pop(0),
                        "content": _common.filler_chars("code", v * scale, trng)})
        else:
            out.append({"role": "user", "content": _common.task_prompt(trng) + " " +
                        _common.filler_chars("prose", v * scale, trng)})
    # any call still unanswered gets a small result (history must stay valid)
    for cid in pend:
        out.insert(0, {"role": "tool", "tool_call_id": cid,
                       "content": _common.filler_chars("code", 200 * scale, trng)})
    return out


def delta_plan_b(prof, srng, pending_n, cold_tok):
    """Mode B cold delta: one result per pending call, total ~cold_tok nominal;
    with the profile's user-turn probability a user message rides along."""
    r = prof["ratios_tok_per_char"]
    p = turn_probs(prof)
    chars = cold_tok / r["tool_results"]
    plan = [("tool", max(int(chars / max(pending_n, 1)), MIN_MSG_CHARS)) for _ in range(max(pending_n, 1))]
    if srng.random() < p["p_user"]:
        plan.append(("user", _draw(prof, "user", srng)))
    return plan


# ---------- calibration ----------
def calibrate(build, want, count, fixed=0, start=2.0):
    """Find scale so count(build(scale)) is within CAL_TOL of want. build must
    be deterministic in scale (structure fixed). fixed = tokens that do not
    scale (tool definitions, template overhead). Returns (msgs, extra, scale,
    tokens, ok); tokens None when no counter is available."""
    scale = start
    best = None
    for _ in range(CAL_ITERS):
        msgs, extra = build(scale)
        n = count(msgs)
        if n is None:
            return msgs, extra, scale, None, False
        err = abs(n / max(want, 1) - 1)
        if best is None or err < best[5]:
            best = (msgs, extra, scale, n, err <= CAL_TOL, err)
        if err <= CAL_TOL:
            break
        scale *= max(0.2, min(5.0, (want - fixed) / max(n - fixed, 1)))
    return best[:5]


def make_counter(args, tools, offset=0):
    def count(msgs):
        n = _common.count_tokens(args.base_url, args.model, msgs, tools)
        return None if n is None else n + offset
    return count


def tools_overhead(args, tools):
    """Tokens contributed by the tool definitions (do not scale)."""
    base = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    a = _common.count_tokens(args.base_url, args.model, base, tools)
    b = _common.count_tokens(args.base_url, args.model, base, None)
    return (a - b) if (a is not None and b is not None) else 0


# ---------- one measured call ----------
def out_cap(entry, args, srng=None):
    """Output safety cap. Production sends no max_tokens and stops naturally.
    p99 (default): the upper edge of the profile's p99 output bin, >= 2048.
    sample: one draw from the source's real output-length histogram, so the
    per-call output cost follows production (synthetic text tends to make
    the model think on, so most calls then stop at the cap by design)."""
    if args.max_tokens:
        return args.max_tokens
    h = (entry.get("size_hist") or {}).get("out")
    if h and h.get("n"):
        if getattr(args, "out_cap", "p99") == "sample" and srng is not None:
            return max(64, _common.sample_hist(h, srng))
        _, hi = _common._hist_band(h, 0.0, 0.99)
        return max(2048, hi)
    return 8192


def build_request(prof, source, args, rng, tools, count, fixed):
    """Everything except the network calls for generation. Returns a dict with
    prefix messages, measured messages and the size bookkeeping."""
    entry = prof["sources"].get(source) or {}
    srng = random.Random(f"{args.seed}:{source}:{rng.randrange(1 << 48)}:s")
    tseed = f"{args.seed}:{source}:{rng.randrange(1 << 48)}:t"
    hist_in = (entry.get("size_hist") or {}).get("in")
    sized_from = "size_hist" if hist_in and hist_in.get("n") else "ledger_mean"
    recall_chars = 0
    if args.mode == "A" and (prof.get("_skels") or prof.get("_db")):
        if prof.get("_db"):
            # uniform over skeletons: production is counted per call, so long
            # sessions weigh more (the extractor already caps each session)
            skel = srng.choice([s for g in prof["_db"][source] for s in g])
            plan, dplan = plan_from_db(skel, _draw(prof, "system_prompt_chars", srng))
            # state.db lacks the send-time recall block; the compaction
            # handoff is stored and already in the skeleton (ANSWER r4)
            recall_chars = inject_recall(plan, dplan, prof.get("_recall"), srng)
        else:
            skel = srng.choice(prof["_skels"])
            plan, dplan = plan_mode_a(skel)
        r = prof["ratios_tok_per_char"]
        # + chat-template control tokens per message (ANSWER r3: ~8)
        prefix_want = int(sum(_nominal(s, r) for s in plan)) + TEMPLATE_TOK_PER_MSG * len(plan) + fixed
        cold_want = max(int(sum(_nominal(s, r) for s in dplan)) + TEMPLATE_TOK_PER_MSG * len(dplan), 64)
        target = min(prefix_want + cold_want, args.max_context)
        if prefix_want + cold_want > args.max_context:
            f = args.max_context / (prefix_want + cold_want)
            prefix_want, cold_want = int(prefix_want * f), max(int(cold_want * f), 64)
        sized_from = "db_skeleton" if prof.get("_db") else "skeleton"
    else:
        if sized_from == "size_hist":
            target = _common.sample_hist(hist_in, srng)
        else:
            mean = entry.get("mean_prompt_tokens_per_call") or 40000
            target = int(srng.gauss(mean, mean * 0.35))
        target = max(4096, min(target, args.max_context))
        dh = entry.get("delta_in_hist")
        if args.cold_tokens:
            cold_want = int(srng.gauss(args.cold_tokens, args.cold_tokens * 0.5))
        elif dh and dh.get("n"):
            cold_want = _common.sample_hist(dh, srng)
        else:
            m = entry.get("mean_new_tokens_per_call") or 5000
            cold_want = int(srng.gauss(m, m * 0.5))
        cold_want = max(256, min(cold_want, target // 2))
        prefix_want = target - cold_want
        plan = plan_mode_b(prof, srng, prefix_want - fixed)
        dplan = None

    shared = bool(getattr(args, "prefix_tag", "")) and args.arm == "warm"
    nonce = prefix_nonce(args.prefix_tag, args.mode, tseed) if shared else os.urandom(6).hex()
    dnonce = os.urandom(6).hex() if shared else ""

    def build_prefix(scale):
        msgs, pending = render(plan, scale, random.Random(tseed), tools, nonce)
        return msgs, pending

    msgs, pending, pscale, ptok, pok = calibrate(build_prefix, prefix_want, count, fixed=fixed)
    if dplan is None:
        dplan = delta_plan_b(prof, srng, len(pending), cold_want)

    def build_full(scale):
        d = render_delta(dplan, pending, scale, random.Random(tseed + ":d"), dnonce)
        return msgs + d, d

    if ptok is not None:
        full, delta, dscale, ftok, dok = calibrate(build_full, ptok + cold_want, count, fixed=ptok)
    else:
        full, delta, dscale, ftok, dok = (*build_full(2.0), 2.0, None, False)
    return {"target_in": target, "prefix_want": prefix_want, "cold_want": cold_want,
            "prefix": msgs, "measured": full, "prefix_tokens": ptok,
            "measured_tokens": ftok, "calibrated": bool(pok and dok),
            "scale": round(pscale, 3), "delta_scale": round(dscale, 3),
            "sized_from": sized_from, "max_tokens": out_cap(entry, args, srng), "fixed": fixed,
            "recall_chars": recall_chars,
            # 2026-12-04: same seed for the same request across runs (opt-in, BENCH_REQ_SEED=1)
            "req_seed": int(hashlib.sha256(tseed.encode()).hexdigest()[:8], 16)
            if os.environ.get("BENCH_REQ_SEED") else None}


_SENT = {"n": 0}
_SENT_LOCK = threading.Lock()


def _sent():
    """Count every generation request this process sends (primer + measured)
    so the traffic guard can tell our load from anyone else's."""
    with _SENT_LOCK:
        _SENT["n"] += 1


def traffic_guard(before, after, sent):
    """Compare the engine's finished-request delta with what we sent.
    foreign > 0: someone else used the engine during the run (numbers mixed).
    lost > 0: some of our requests never reached the engine (client-side errors)."""
    (b_done, b_busy), (a_done, a_busy) = before, after
    if b_done is None or a_done is None:
        return {"available": False, "sent": sent}
    delta = int(round(a_done - b_done))
    return {"available": True, "sent": sent, "engine_delta": delta,
            "busy_at_start": int(b_busy or 0), "busy_at_end": int(a_busy or 0),
            "foreign": max(0, delta - sent), "lost": max(0, sent - delta)}


def spec_step(before, after, res):
    """Step time and MTP acceptance of one measured call (concurrency 1 only:
    the counters are engine-wide). Decode speed = (1 + accept) / step, the
    step time is the engine's speed and the acceptance depends on what the
    model happens to write (tool-call JSON accepts far more than reasoning).
    None when the counters are missing or do not add up to the output."""
    (d0, a0), (d1, a1) = before, after
    out = (res.get("usage") or {}).get("completion_tokens")
    if None in (d0, a0, d1, a1) or not out or not res.get("ttft") or res["wall"] <= res["ttft"]:
        return {}
    drafts, acc = int(round(d1 - d0)), int(round(a1 - a0))
    if drafts <= 0 or abs(drafts + acc - out) > max(3, 0.02 * out):
        return {"spec_drafts": drafts, "spec_accepted": acc, "step_ms": None}
    return {"spec_drafts": drafts, "spec_accepted": acc,
            "step_ms": round(1000 * (res["wall"] - res["ttft"]) / drafts, 3),
            "accept_per_step": round(acc / drafts, 3)}


def wait_idle(base_url, model, limit_s=60):
    """Let the engine finish bookkeeping for our last stream before reading
    the after-snapshot. Returns the last (finished, busy) reading."""
    t0 = time.time()
    snap = _common.engine_counters(base_url, model)
    while snap[1] and time.time() - t0 < limit_s:
        time.sleep(1)
        snap = _common.engine_counters(base_url, model)
    time.sleep(1)
    return _common.engine_counters(base_url, model)


def one_call(prof, source, args, rng, tools, count, fixed, barrier=None):
    """barrier (concurrency > 1): every call of the group finishes building
    and priming first, then all measured requests start together. Otherwise a
    measured call queues behind another worker's cold primer prefill (5-12 s
    at 80-180K tokens), which production never does: its 2-3 concurrent
    calls are all warm continuations."""
    primer = None
    try:
        req = build_request(prof, source, args, rng, tools, count, fixed)
        if args.arm == "warm":
            _sent()
            primer = _common.stream_call(args.base_url, args.model, req["prefix"], tools, 1,
                                         reasoning_effort=args.effort)
            if req["prefix_tokens"] is None:
                req["prefix_tokens"] = (primer.get("usage") or {}).get("prompt_tokens")
    except Exception:
        if barrier is not None:
            barrier.abort()
        raise
    aligned = None
    if barrier is not None:
        try:
            barrier.wait(timeout=900)
            aligned = True
        except threading.BrokenBarrierError:
            aligned = False
    solo = args.concurrency == 1
    spec0 = _common.spec_counters(args.base_url, args.model) if solo else (None, None)
    _sent()
    res = _common.stream_call(args.base_url, args.model, req["measured"], tools,
                              req["max_tokens"], reasoning_effort=args.effort, seed=req["req_seed"])
    spec = spec_step(spec0, _common.spec_counters(args.base_url, args.model), res) if solo else {}
    u = res.get("usage") or {}
    pt = req["prefix_tokens"]
    return {"ts": time.time(), "source": source, "mode": args.mode, "arm": args.arm,
            "target_in": req["target_in"], "prefix_tokens": pt, "measured_tokens": req["measured_tokens"],
            "cold_want": req["cold_want"], "calibrated": req["calibrated"], "sized_from": req["sized_from"],
            "scale": req["scale"], "max_tokens": req["max_tokens"], "fixed_tokens": req["fixed"],
            "recall_chars": req["recall_chars"], "group_aligned": aligned,
            "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"),
            "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cached": res.get("cached_tokens"),
            "primer_cached": (primer or {}).get("cached_tokens"),
            "prefix_hit": round(res["cached_tokens"] / pt, 4)
            if (args.arm == "warm" and res.get("cached_tokens") is not None and pt) else None,
            "ttft": res["ttft"], "wall": round(res["wall"], 3),
            "finish_reason": res["finish_reason"], "deltas": res["deltas"],
            "out_tool_call": res["tool_call_deltas"] > 0, "out_content": res["content_deltas"] > 0,
            **spec, "ok": True}


def run_jobs(prof, args, tools, count, fixed):
    jobs = [(source, i) for source in args.sources for i in range(args.n)]
    if getattr(args, "pick", None):
        # 2026-12-04 (mini2): run only the listed (source, index) requests, same prompts as the
        # full run because each request's rng depends only on seed, source and index.
        want = {(s, int(i)) for s, i in json.load(open(args.pick, encoding="utf-8"))[args.mode + "-" + args.arm]}
        jobs = [j for j in jobs if j in want]
    recs, lock = [], threading.Lock()

    def worker(job, barrier=None):
        source, i = job
        rng = random.Random(f"{args.seed}:{source}:{i}")
        try:
            r = one_call(prof, source, args, rng, tools, count, fixed, barrier)
            r["idx"] = i
            print(f"  ok {source} #{i} in={r['in']} (target {r['target_in']}) cached={r['cached']} "
                  f"out={r['out']} ttft={r['ttft'] and round(r['ttft'], 2)} wall={r['wall']}s "
                  f"finish={r['finish_reason']} tool_call={r['out_tool_call']}"
                  + (f" step={r['step_ms']}ms acc={r['accept_per_step']}" if r.get("step_ms") else ""),
                  flush=True)
        except Exception as e:
            r = {"ts": time.time(), "source": source, "arm": args.arm, "mode": args.mode,
                 "ok": False, "error": str(e)[:200]}
            print(f"  FAIL {source} #{i}: {str(e)[:160]}", flush=True)
        with lock:
            recs.append(r)

    if args.concurrency > 1:
        # groups of `concurrency` calls: prime all, then measure all at once
        c = args.concurrency
        for g in range(0, len(jobs), c):
            group = jobs[g:g + c]
            barrier = threading.Barrier(len(group))
            with ThreadPoolExecutor(max_workers=len(group)) as ex:
                list(ex.map(lambda j: worker(j, barrier), group))
    else:
        for j in jobs:
            worker(j)
    return recs


def check_endpoint(base_url, model):
    """GET /v1/models (vLLM rejects POST with 405)."""
    url = _common.normalize_base(base_url) + "/models"
    try:
        data = _common.http_get_json(url, timeout=15)
    except Exception as e:
        sys.exit(f"--check FAILED: endpoint unreachable {url}: {e}")
    ids = [d.get("id") for d in data.get("data", [])]
    if model not in ids:
        sys.exit(f"--check FAILED: model '{model}' not in endpoint list {ids} (verify model id before any load)")
    print(f"--check ok: {url} serves {ids}, target {model} present")
    return True


# ---------- structure checks (shared by --dry and --selftest) ----------
def validate(msgs, final=True):
    """History validity: starts system,user; every tool result answers a
    pending call of the most recent assistant; if final, no call left open."""
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user", [m["role"] for m in msgs[:2]]
    open_ids = []
    for m in msgs:
        if m["role"] == "assistant":
            assert not open_ids, f"assistant while calls still open {open_ids}"
            open_ids = [tc["id"] for tc in m.get("tool_calls") or []]
            for tc in m.get("tool_calls") or []:
                json.loads(tc["function"]["arguments"])
        elif m["role"] == "tool":
            assert m["tool_call_id"] in open_ids, f"orphan tool result {m['tool_call_id']}"
            open_ids.remove(m["tool_call_id"])
        elif m["role"] == "user":
            assert not open_ids, "user turn while calls still open"
    if final:
        assert not open_ids, f"unanswered calls {open_ids}"
    return True


def char_mix(msgs):
    c = {"tool_results": 0, "thinking": 0, "tool_args": 0, "user": 0, "assistant_text": 0, "system": 0}
    for m in msgs:
        if m["role"] == "tool":
            c["tool_results"] += len(m["content"])
        elif m["role"] == "assistant":
            c["assistant_text"] += len(m.get("content") or "")
            c["thinking"] += len(m.get("reasoning_content") or "")
            c["tool_args"] += sum(len(t["function"]["arguments"]) for t in m.get("tool_calls") or [])
        else:
            c[m["role"]] += len(m["content"])
    return c


def nominal_mix(plan, r):
    """Token mix of a plan using real-traffic ratios (what the shape stands for)."""
    c = {"tool_results": 0, "thinking": 0, "tool_args": 0, "user": 0, "assistant_text": 0}
    for role, v in plan:
        if role == "assistant":
            c["thinking"] += v["thinking"] * r["thinking"]
            c["assistant_text"] += v["text"] * r["assistant_text"]
            c["tool_args"] += sum(v["calls"]) * r["assistant_tool_args"]
        elif role == "tool":
            c["tool_results"] += v * r["tool_results"]
        elif role == "user":
            c["user"] += v * r["user"]
    return c


def _selftest():
    prof = {"ratios_tok_per_char": {"system": 0.291, "assistant_text": 0.398, "tool_results": 0.31,
                                     "thinking": 0.293, "user": 0.325, "assistant_tool_args": 0.457},
            "msg_length_hists": {
                "tool_results": {"counts": [3601, 10902, 9423, 4506, 3718, 2335, 352, 17, 0, 0, 0], "n": 34854, "sum": 165190794},
                "assistant_text": {"counts": [4608, 1402, 976, 253, 211, 106, 13, 0, 0, 0, 0], "n": 7569, "sum": 9734241},
                "assistant_tool_args": {"counts": [301, 16573, 8458, 649, 240, 168, 103, 4, 0, 0, 0], "n": 26496, "sum": 40015387},
                "thinking": {"counts": [2724, 8634, 10584, 4281, 2309, 754, 164, 24, 2, 0, 0], "n": 29476, "sum": 105182516},
                "user": {"counts": [2325, 435, 552, 92, 59, 72, 115, 45, 0, 0, 0], "n": 3695, "sum": 14054973},
                "system_prompt_chars": {"counts": [0, 0, 0, 1, 11, 561, 113, 0, 0, 0, 0], "n": 686, "sum": 19833966}},
            "sources": {"local": {"mean_prompt_tokens_per_call": 120000, "mean_new_tokens_per_call": 5000,
                                  "size_hist": {"in": {"counts": [0, 0, 0, 0, 0, 28, 780, 1521, 1509, 26, 0], "n": 3864, "sum": 0},
                                                "out": {"counts": [911, 2091, 817, 39, 6, 0, 0, 0, 0, 0, 0], "n": 3864, "sum": 0}}}},
            "_skels": None}
    tools = [{"type": "function", "function": {"name": "terminal", "description": "run", "parameters": {}}}]
    r = prof["ratios_tok_per_char"]
    # 1) Mode B structure + mix (40 plans)
    tot = {}
    for s in range(200):
        plan = plan_mode_b(prof, random.Random(s), 120000)
        msgs, pending = render(plan, 1.0, random.Random(1000 + s), tools)
        assert pending, "prefix must end with pending calls"
        validate(msgs, final=False)
        d = render_delta(delta_plan_b(prof, random.Random(s), len(pending), 4000), pending, 1.0, random.Random(s))
        validate(msgs + d, final=True)
        for k, v in nominal_mix(plan, r).items():
            tot[k] = tot.get(k, 0) + v
    t = sum(tot.values())
    share = {k: v / t for k, v in tot.items()}
    want = {"tool_results": 0.476, "thinking": 0.283, "tool_args": 0.168, "user": 0.042, "assistant_text": 0.036}
    for k, w in want.items():
        assert abs(share[k] - w) < 0.04, (k, round(share[k], 3), w)
    # 2) calibration converges with a fake tokenizer (synthetic text 0.15 tok/char + fixed tools)
    fake = lambda msgs: int(sum(len(json.dumps(m)) for m in msgs) * 0.15) + 900
    plan = plan_mode_b(prof, random.Random(7), 80000)
    msgs, _, sc, n, ok = calibrate(lambda s: render(plan, s, random.Random(3), tools), 80000, fake, fixed=900)
    assert ok and abs(n / 80000 - 1) <= CAL_TOL, (n, sc)
    # 3) Mode A: no flooding by the last element; delta is the real last message
    skel = [("system", 30000), ("user", 2000)] + [("assistant", 3000), ("tool", 5000)] * 10 + [("assistant", 800), ("user", 600)]
    plan, dplan = plan_mode_a(skel)
    msgs, pending = render(plan, 1.0, random.Random(5), tools)
    validate(msgs, final=True)
    assert dplan == [("user", 600)] and sum(1 for m in msgs if m["role"] == "user") == 1
    skel2 = [("system", 30000), ("user", 2000)] + [("assistant", 3000), ("tool", 5000), ("tool", 4000)] * 4
    plan2, dplan2 = plan_mode_a(skel2)
    m2, p2 = render(plan2, 1.0, random.Random(6), tools)
    d2 = render_delta(dplan2, p2, 1.0, random.Random(6))
    validate(m2 + d2, final=True)
    # 4) rescaling changes sizes, not structure
    plan = plan_mode_b(prof, random.Random(9), 50000)
    a, _ = render(plan, 1.0, random.Random(4), tools)
    b, _ = render(plan, 2.0, random.Random(4), tools)
    assert [m["role"] for m in a] == [m["role"] for m in b]
    assert sum(char_mix(b).values()) > 1.8 * sum(char_mix(a).values())
    _common.audit_text(json.dumps(m2 + d2), "selftest msgs")
    # 4) state.db skeletons: real per-field sizes, session_meta dropped, pending calls answered
    M = lambda role, c=0, n=0, a=0, t=0: {"role": role, "content_chars": c, "tool_calls_n": n,
                                         "args_chars": a, "thinking_chars": t}
    db = [M("user", 900), M("session_meta", 40)] + [M("assistant", 50, 2, 1200, 2000), M("tool", 3000),
                                                     M("tool", 800)] * 4 + [M("assistant", 0, 1, 500, 900), M("tool", 2500)]
    plan3, dplan3 = plan_from_db([m for m in db if m["role"] in DB_ROLES], 29000)
    assert plan3[0] == ("system", 29000) and plan3[1] == ("user", 900)
    assert plan3[2][1] == {"thinking": 2000, "text": 50, "calls": [600, 600]}
    assert dplan3 == [("tool", 2500)] and plan3[-1][1]["calls"] == [500]
    m3, p3 = render(plan3, 1.0, random.Random(8), tools)
    validate(m3 + render_delta(dplan3, p3, 1.0, random.Random(9)), final=True)
    import tempfile
    tmp = os.path.join(tempfile.mkdtemp(), "sk.json")
    json.dump({"local": [{"session": "a", "msgs": db}, {"session": "a", "msgs": db[:3]},
                         {"session": "b", "msgs": db[:-1]}]}, open(tmp, "w", encoding="utf-8"))
    loaded, kept, dropped = load_db_skeletons(tmp, SKEL_MIN_MSGS)
    assert kept == 1 and dropped == 2 and len(loaded["local"]) == 1
    assert all(m["role"] in DB_ROLES for m in loaded["local"][0][0])
    # recall block: layout r4, share respected, lands on the newest user message
    json.dump({"_wire_vs_stored": {"memory_context_recall": {
        "hist": {"edges_chars": [0, 1024, 2048, 4096], "counts": [0, 0, 5], "n": 5},
        "observed_share_of_dump_user_msgs": 0.4}}, "sources": {}}, open(tmp, "w", encoding="utf-8"))
    rc = load_recall(tmp)
    assert rc and rc["p"] == 0.4
    hits = 0
    for s in range(500):
        pl, dp = [("system", 100), ("user", 900), ("assistant", {"thinking": 0, "text": 5, "calls": []})], [("user", 300)]
        add = inject_recall(pl, dp, rc, random.Random(s))
        if add:
            hits += 1
            assert 2048 <= add < 4096 and dp[0] == ("user", 300 + add) and pl[1] == ("user", 900)
    assert 150 < hits < 250, hits
    pl, dp = [("system", 100), ("user", 900)], [("tool", 300)]
    rc1 = dict(rc, p=1.0)
    add = inject_recall(pl, dp, rc1, random.Random(1))
    assert pl[1] == ("user", 900 + add) and dp == [("tool", 300)]
    g = traffic_guard((535.0, 0.0), (595.0, 0.0), 60)
    assert g["foreign"] == 0 and g["lost"] == 0 and g["engine_delta"] == 60
    g = traffic_guard((535.0, 0.0), (598.0, 1.0), 60)
    assert g["foreign"] == 3 and g["busy_at_end"] == 1
    assert traffic_guard((535.0, 0.0), (593.0, 0.0), 60)["lost"] == 2
    assert traffic_guard((None, None), (None, None), 60) == {"available": False, "sent": 60}
    assert prefix_nonce("t", "B", "1:local:9:t") == prefix_nonce("t", "B", "1:local:9:t")
    assert prefix_nonce("t", "B", "1:local:9:t") != prefix_nonce("u", "B", "1:local:9:t")
    assert prefix_nonce("t", "B", "1:local:9:t") != prefix_nonce("t", "A", "1:local:9:t")
    dd = render_delta([("tool", 50)], ["c1"], 1.0, random.Random(3), "abc")
    assert dd[0]["content"].startswith("[abc] ") and dd[0]["tool_call_id"] == "c1"
    assert render_delta([("tool", 50)], ["c1"], 1.0, random.Random(3))[0]["content"] == dd[0]["content"][6:]
    print("replay selftest: PASS (pairing, system+user start, input mix "
          + ", ".join(f"{k} {share[k]:.0%}" for k in want) + "; calibration; Mode A; rescale keeps structure; state.db skeletons; "
          "traffic guard)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--sources", default="local,cron,gui,telegram",
                    help="default = sources with a current-engine size histogram in the profile")
    ap.add_argument("--mode", choices=["A", "B"], default="B")
    ap.add_argument("--arm", choices=["warm", "cold"], default="warm")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pick", default=None,
                    help="JSON file {\"B-warm\": [[source, index], ...], ...}: run only these requests (mini2)")
    ap.add_argument("--prefix-tag", default="",
                    help="warm arm: derive prefix nonces from this tag (one per run) so later warm "
                         "rounds of the run reuse the cached prefixes, see the header")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--no-reasoning", action="store_true")
    ap.add_argument("--max-context", type=int, default=262144)
    ap.add_argument("--max-tokens", type=int, default=None, help="override the output safety cap")
    ap.add_argument("--out-cap", choices=["p99", "sample"], default="p99",
                    help="p99: fixed cap at the profile p99 bin edge. sample: cap drawn per call "
                         "from the real output-length histogram (production-like output cost)")
    ap.add_argument("--skeletons", default=None,
                    help="Mode A from state.db skeletons (data/workload_skeletons-db.json), per source")
    ap.add_argument("--no-recall", action="store_true",
                    help="with --skeletons: do not add the send-time memory recall block")
    ap.add_argument("--cold-tokens", type=int, default=None,
                    help="pressure option: mean cold-delta size instead of the profile delta_in_hist")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry", action="store_true", help="build and validate requests without any network")
    ap.add_argument("--calibrate-only", action="store_true",
                    help="build + /tokenize only (no generation): report size accuracy per source")
    ap.add_argument("--check", action="store_true", help="only verify endpoint and model id (GET)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    args.sources = [s for s in args.sources.split(",") if s]

    if args.selftest:
        _selftest()
        return

    home = _common.hermes_home()
    ppath = args.profile or os.path.join(_common.workloads_dir(), "workload_profile.json")
    prof = json.load(open(ppath, encoding="utf-8"))
    _common.audit_json_file(ppath)
    prof["_db"] = None
    if args.skeletons:
        args.mode = "A"
        prof["_db"], kept, dropped = load_db_skeletons(args.skeletons, SKEL_MIN_MSGS)
        prof["_recall"] = None if args.no_recall else load_recall(args.skeletons)
        if prof["_recall"]:
            print(f"recall block: injected into {prof['_recall']['p']:.0%} of requests, sizes from "
                  f"{prof['_recall']['n']} measured blocks (--no-recall to disable)")
        elif not args.no_recall:
            print("warn: skeleton file has no recall histogram; Mode A requests run small")
        missing = [s for s in args.sources if s not in prof["_db"]]
        if missing:
            sys.exit(f"no usable state.db skeletons for {missing} (have {sorted(prof['_db'])})")
        print("Mode A (state.db): " + ", ".join(
            f"{s} {sum(len(x) for x in prof['_db'][s])} skeletons / {len(prof['_db'][s])} sessions"
            for s in args.sources) + f" (dropped {dropped} short or assistant-ended)")
        prof["_skels"] = None
    elif args.mode == "A":
        sk = [s["msgs"] for s in prof.get("request_skeleton", {}).get("skeletons_frozen", []) if s.get("msgs")]
        if not sk:
            sk = [s["msgs"] for s in _common.dump_skeletons(home) if s["msgs"]]
        prof["_skels"] = [s for s in sk if len(s) >= SKEL_MIN_MSGS]
        print(f"Mode A: {len(prof['_skels'])} of {len(sk)} skeletons have >= {SKEL_MIN_MSGS} messages")
        if not prof["_skels"]:
            sys.exit("Mode A needs skeletons with history; none found")
    else:
        prof["_skels"] = None
    if args.no_reasoning:
        args.effort = None
    tools = _common.extract_tools_blob(home, embedded=prof.get("tools_schema_scrubbed"))
    if not tools:
        print("warn: no tools schema in profile or local dumps; requests omit tool defs "
              "(shape degraded, do not quote numbers)")
    for s in args.sources:
        e = prof["sources"].get(s)
        if not e:
            sys.exit(f"source '{s}' not in profile (have {sorted(prof['sources'])})")
        if not ((e.get("size_hist") or {}).get("in") or {}).get("n") and args.mode == "B":
            print(f"warn: {s} has no current-engine size histogram; sizes come from the all-history "
                  f"ledger mean and the shape gate cannot verify it")

    if args.dry:
        r = prof["ratios_tok_per_char"]
        for source in args.sources:
            rng = random.Random(args.seed)
            no_count = lambda m: None
            req = build_request(prof, source, args, rng, tools, no_count, 0)
            validate(req["measured"], final=True)
            cm = char_mix(req["measured"])
            t = sum(cm.values()) or 1
            roles = {}
            for m in req["measured"]:
                roles[m["role"]] = roles.get(m["role"], 0) + 1
            print(f"  dry {source:<9} msgs={len(req['measured']):>3} roles={roles} target_in={req['target_in']} "
                  f"cold_want={req['cold_want']} sized_from={req['sized_from']}")
            print("      char mix " + ", ".join(f"{k} {v / t:.0%}" for k, v in cm.items()))
        print("dry run ok: structure valid (no network used; sizes are calibrated at run time)")
        return

    cfg_base, cfg_model = _common.config_endpoint()
    args.base_url = args.base_url or cfg_base
    args.model = args.model or cfg_model
    if not args.base_url or not args.model:
        sys.exit("endpoint unset: pass --base-url/--model or keep model.base_url/default in config.yaml")
    check_endpoint(args.base_url, args.model)
    if args.check:
        return
    offset = _common.effort_offset(args.base_url, args.model, args.effort)
    count = make_counter(args, tools, offset)
    fixed = tools_overhead(args, tools) if tools else 0
    if count([{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]) is None:
        print("warn: endpoint has no /tokenize; warm arm calibrates from primer usage, "
              "cold arm runs UNCALIBRATED (sizes are guesses, flagged in raw)")

    if args.calibrate_only:
        for source in args.sources:
            errs = []
            for i in range(max(args.n, 1)):
                req = build_request(prof, source, args, random.Random(f"{args.seed}:{source}:{i}"),
                                    tools, count, fixed)
                if req["measured_tokens"]:
                    errs.append(req["measured_tokens"] / (req["prefix_want"] + req["cold_want"]) - 1)
                print(f"  {source} #{i} want {req['prefix_want'] + req['cold_want']} got {req['measured_tokens']} "
                      f"prefix {req['prefix_tokens']} calibrated={req['calibrated']} scale={req['scale']}")
            if errs:
                print(f"  {source}: worst size error {max(abs(e) for e in errs):.1%} over {len(errs)}")
        return

    out_dir = args.out_dir or os.path.join(_common.workloads_dir(), "runs", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    meta = {"args": vars(args), "profile": os.path.basename(ppath), "tools_overhead_tokens": fixed,
            "reasoning_effort_offset_tokens": offset, "turn_probs": turn_probs(prof)}
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    before = wait_idle(args.base_url, args.model)
    if before[1]:
        sys.exit(f"engine busy before start ({int(before[1])} running/waiting after 60 s): "
                 "someone else is using it, stop live sessions first")
    if before[0] is None:
        print("warn: no /metrics on this endpoint; foreign traffic cannot be detected")
    print(f"endpoint={args.base_url} model={args.model} mode={args.mode} arm={args.arm} "
          f"sources={args.sources} n={args.n} concurrency={args.concurrency} seed={args.seed} "
          f"max_context={args.max_context} tools_overhead={fixed} effort_offset={offset}")
    t0 = time.time()
    recs = run_jobs(prof, args, tools, count, fixed)
    guard = traffic_guard(before, wait_idle(args.base_url, args.model), _SENT["n"])
    meta["traffic_guard"] = guard
    meta["wall_s"] = round(time.time() - t0, 1)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    raw = os.path.join(out_dir, "raw.jsonl")
    with open(raw, "w", encoding="utf-8") as f:
        for r in recs:
            _common.audit_text(json.dumps(r), "raw record")
            f.write(json.dumps(r) + "\n")
    ok = sum(1 for r in recs if r.get("ok"))
    print(f"done in {time.time() - t0:.0f}s: {ok}/{len(recs)} ok, raw -> {raw}")
    print(f"traffic guard: {guard}")
    if guard.get("foreign"):
        print(f"WARNING: {guard['foreign']} foreign requests hit the engine during the run (numbers mixed)")
    print(f"next: python perf-bench_report.py --raw {raw} --profile {ppath}")


if __name__ == "__main__":
    main()
