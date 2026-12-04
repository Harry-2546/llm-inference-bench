#!/usr/bin/env python3
"""Shared module for the Hermes real-shape benchmark trio (stdlib only).

Provides: histograms/percentiles, agent.log truth parsing, PII audit and
scrubbing, streaming probe, naive hermes config scan, synthetic corpus
(zero personal information, high per-call diversity).

Privacy design: all bench/profile text is synthesized here. Real conversation
text is used ONLY to extract numeric length distributions, then discarded;
every artifact written to disk contains numbers and scrubbed schemas only.
"""
import json, os, re, sys, math, random, sqlite3, urllib.request
from pathlib import Path

# ---------- paths ----------
def hermes_home():
    h = os.environ.get("HERMES_HOME")
    if h:
        return h
    lad = os.environ.get("LOCALAPPDATA")
    if lad and os.path.isdir(os.path.join(lad, "hermes")):
        return os.path.join(lad, "hermes")
    return os.path.expanduser("~/.hermes")

def workloads_dir():
    d = os.path.join(hermes_home(), "workloads")
    os.makedirs(d, exist_ok=True)
    return d

def connect_ro(db_path):
    """Always open state.db read-only (uri mode=ro), per external-state rule."""
    return sqlite3.connect(Path(db_path).as_uri() + "?mode=ro", uri=True)

# ---------- bins and percentiles ----------
BIN_EDGES = [0, 256, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]

def bin_of(x):
    for i, e in enumerate(BIN_EDGES[1:]):
        if x < e:
            return i
    return len(BIN_EDGES) - 1

def bin_label(i):
    lo, hi = BIN_EDGES[i], (BIN_EDGES[i + 1] if i + 1 < len(BIN_EDGES) else None)
    def f(v):
        return f"{v // 1024}K" if v >= 1024 else str(v)
    return f"<{f(hi)}" if hi else f">={f(lo)}"

class Hist:
    def __init__(self): self.counts = [0] * (len(BIN_EDGES)); self.n = 0; self.sum = 0
    def add(self, x):
        self.counts[bin_of(x)] += 1; self.n += 1; self.sum += x
    def mean(self): return self.sum / self.n if self.n else 0
    def shares(self):
        return [c / self.n if self.n else 0.0 for c in self.counts]
    def to_dict(self): return {"counts": self.counts, "n": self.n, "sum": self.sum}
    @classmethod
    def from_dict(cls, d):
        h = cls(); h.counts = list(d.get("counts", [])); h.n = d.get("n", 0)
        h.sum = d.get("sum", 0); return h

def percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)

def _as_hist(x):
    return Hist.from_dict(x) if isinstance(x, dict) else x

def sample_hist(hist, rng):
    """Draw one value from the histogram: bins by frequency, then uniform
    across the FULL bin range (not just the low end)."""
    h = _as_hist(hist)
    if not h.n:
        return 0
    r = rng.randrange(h.n)
    acc = 0
    for i, c in enumerate(h.counts):
        acc += c
        if r < acc:
            lo = BIN_EDGES[i]
            hi = BIN_EDGES[i + 1] if i + 1 < len(BIN_EDGES) else max(lo * 2, lo + 1)
            if hi <= lo:
                return lo
            return rng.randint(lo, hi - 1)
    return 0


def _hist_pct(hist, q):
    """Percentile (bin midpoint) of a stored histogram dict."""
    h = _as_hist(hist)
    if not h.n:
        return 0
    target = h.n * q
    acc = 0
    for i, c in enumerate(h.counts):
        acc += c
        if acc >= target:
            lo = BIN_EDGES[i]
            hi = BIN_EDGES[i + 1] if i + 1 < len(BIN_EDGES) else max(lo * 2, lo + 1)
            return (lo + hi) // 2
    return BIN_EDGES[-1]


def _hist_band(hist, q_lo, q_hi):
    """[lo, hi) bin EDGES spanning the histogram's q_lo..q_hi quantiles."""
    h = _as_hist(hist)
    if not h.n:
        return 0, 0

    def binidx(target):
        acc = 0
        for i, c in enumerate(h.counts):
            acc += c
            if acc >= target:
                return i
        return len(h.counts) - 1

    lo = BIN_EDGES[binidx(h.n * q_lo)]
    hi_i = min(binidx(h.n * q_hi) + 1, len(BIN_EDGES) - 1)
    return lo, BIN_EDGES[hi_i]

# ---------- PII audit and scrubbing ----------
# Every artifact must pass audit_text before being written; a hit aborts.
PII_PATTERNS = [
    (r"(?i)\b(api[_-]?key|secret|password|passwd)\b\s*[:=]\s*\S", "secret-assignment"),
    (r"\bsk-[A-Za-z0-9]{16,}", "openai-style-key"),
    (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "email"),
    (r"\b\+?1[-. ]?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}\b", "phone"),
    (r"(?i)[C-F]:\\+Users\\+[^\s\"'\\,)}]+", "user-path"),
    (r"/home/[a-z][a-z0-9_-]{2,}/", "home-path"),
    (r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "raw-ip"),
    (r"[a-z0-9-]+\.tailnet[a-z0-9-]*\.ts\.net", "tailnet-host"),
]

def audit_text(text, where=""):
    hits = []
    for pat, name in PII_PATTERNS:
        for m in re.finditer(pat, text):
            hits.append((name, m.group(0)[:40]))
    if hits:
        raise ValueError(f"PII audit failed at {where}: {sorted(set(h[0] for h in hits))}")
    return True

def audit_json_file(path):
    with open(path, encoding="utf-8") as f:
        audit_text(f.read(), path)

def scrub_text(text):
    """Replace real user paths / emails / IPs with placeholders so generic
    Hermes schemas can be reused. Audit runs after scrubbing."""
    text = text.replace(hermes_home(), "/app/hermes-home")
    for pat, repl in [
        (r"(?i)[C-F]:\\+Users\\+[^\s\"'\\,)}]+", "/home/<user>"),
        (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<user@example>"),
        (r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "<ip>"),
        # drop the whole match (key name too): a "key=<redacted>" replacement
        # would still read as secret-assignment to the audit
        (r"(?i)\b(api[_-]?key|secret|password|passwd)\b\s*[:=]\s*\S+", "<redacted-secret>"),
    ]:
        text = re.sub(pat, repl, text)
    return text

# ---------- truth source: agent.log ----------
API_CALL_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})\s+\S+\s+\[([^\]]+)\]\s+.*API call #\d+: "
    r"model=(\S+) provider=(\S+) in=(\d+) out=(\d+) total=(\d+) latency=([\d.]+)s")

def iter_agent_log_lines(home=None):
    home = home or hermes_home()
    logdir = os.path.join(home, "logs")
    names = []
    for fn in sorted(os.listdir(logdir)) if os.path.isdir(logdir) else []:
        if fn == "agent.log" or fn.startswith("agent.log."):
            names.append(os.path.join(logdir, fn))
    for p in names:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                yield line.rstrip("\n")

def parse_truth(home=None, model=None, provider=None):
    """Billing-grade truth rows (session, model, provider, in, out, latency, ts).
    Filter by model/provider so comparisons never mix engines or eras. Numbers
    and session ids only, never message bodies."""
    calls = []
    for line in iter_agent_log_lines(home):
        m = API_CALL_RE.search(line)
        if not m:
            continue
        mdl, prov = m.group(4), m.group(5)
        if model and mdl != model:
            continue
        if provider and prov != provider:
            continue
        calls.append({"session": m.group(3), "model": mdl, "provider": prov,
                      "in": int(m.group(6)), "out": int(m.group(7)),
                      "latency": float(m.group(9)),
                      "ts": m.group(1), "ms": int(m.group(2))})
    return calls

def session_sources(home=None):
    db = os.path.join(home or hermes_home(), "state.db")
    c = connect_ro(db)
    try:
        return {r[0]: r[1] for r in c.execute("select id, source from sessions")}
    finally:
        c.close()

# ---------- truth source: state.db (numbers only) ----------
def session_ledger(home=None):
    db = os.path.join(home or hermes_home(), "state.db")
    c = connect_ro(db)
    try:
        rows = c.execute("""select source, count(*), sum(api_call_count), sum(input_tokens),
            sum(output_tokens), sum(reasoning_tokens), sum(cache_read_tokens), sum(tool_call_count)
            from sessions group by source""").fetchall()
        out = {}
        for r in rows:
            out[str(r[0])] = {"sessions": r[1], "calls": r[2] or 0, "input": r[3] or 0,
                              "output": r[4] or 0, "reasoning": r[5] or 0,
                              "cache_read": r[6] or 0, "tool_calls": r[7] or 0}
        return out
    finally:
        c.close()

def message_length_hists(home=None, max_rows=400000):
    """Per-message character-length histograms by category (numbers only)."""
    db = os.path.join(home or hermes_home(), "state.db")
    c = connect_ro(db)
    cats = {
        "tool_results": "select length(coalesce(content,'')) from messages where role='tool' and active=1",
        "assistant_text": "select length(coalesce(content,'')) from messages where role='assistant' and active=1",
        "assistant_tool_args": "select length(coalesce(tool_calls,'')) from messages where role='assistant' and tool_calls is not null and active=1",
        "thinking": "select length(coalesce(reasoning,''))+length(coalesce(reasoning_content,'')) from messages where role='assistant' and active=1",
        "user": "select length(coalesce(content,'')) from messages where role='user' and active=1",
    }
    out = {}
    try:
        for k, q in cats.items():
            h = Hist()
            for (n,) in c.execute(q + f" limit {max_rows}"):
                if n:
                    h.add(int(n))
            out[k] = h.to_dict()
        h = Hist()
        for (n,) in c.execute("select length(prompt) from system_prompts"):
            h.add(int(n))
        out["system_prompt_chars"] = h.to_dict()
        return out
    finally:
        c.close()

def ledger_category_chars(home=None):
    return {k: h["sum"] for k, h in message_length_hists(home).items()
            if k != "system_prompt_chars"}

# ---------- truth source: request dumps (skeletons and scrubbed schemas) ----------
def dump_skeletons(home=None):
    """Read dumps, extract (role sequence, per-message char size, tools count).
    Message text is discarded on read; only numbers stay."""
    sdir = os.path.join(home or hermes_home(), "sessions")
    out = []
    for fn in sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []:
        if not fn.startswith("request_dump_"):
            continue
        try:
            with open(os.path.join(sdir, fn), encoding="utf-8") as f:
                data = json.load(f)
            body = data["request"]["body"]
            skel = {"tools_n": len(body.get("tools") or []),
                    "model": scrub_text(str(body.get("model") or "")), "msgs": []}
            for m in body.get("messages", []):
                role = m.get("role", "?")
                size = len(m.get("content") or "") if isinstance(m.get("content"), str) else 0
                size += sum(len(t.get("function", {}).get("arguments") or "")
                            for t in (m.get("tool_calls") or []))
                for k in ("reasoning_content", "reasoning_details", "reasoning"):
                    v = m.get(k)
                    size += len(v) if isinstance(v, str) else (len(json.dumps(v)) if v else 0)
                skel["msgs"].append((role, size))
            out.append(skel)
        except Exception:
            continue
    return out

def extract_tools_blob(home=None, embedded=None):
    """Hermes' own generic tool schemas: profile-embedded first (the package is
    then self-contained on machines without Hermes), local dumps second;
    scrubbed then audited."""
    if embedded:
        return embedded
    sdir = os.path.join(home or hermes_home(), "sessions")
    best = None
    for fn in sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []:
        if fn.startswith("request_dump_") and (best is None or fn > best):
            best = fn
    if not best:
        return None
    with open(os.path.join(sdir, best), encoding="utf-8") as f:
        tools = json.load(f)["request"]["body"].get("tools") or []
    scrubbed = json.loads(scrub_text(json.dumps(tools, ensure_ascii=False)))
    audit_text(json.dumps(scrubbed, ensure_ascii=False), f"tools schema from {best}")
    return scrubbed

# ---------- naive hermes config scan (defaults for the endpoint only) ----------
def config_endpoint():
    cfg = os.path.join(hermes_home(), "config.yaml")
    base_url = default_model = None
    try:
        with open(cfg, encoding="utf-8") as f:
            in_model = False
            for line in f:
                stripped = line.rstrip()
                if re.match(r"^model:\s*$", stripped):
                    in_model = True
                    continue
                if in_model:
                    if stripped and not stripped.startswith((" ", "\t")):
                        in_model = False
                        continue
                    m = re.match(r'\s+base_url:\s*"?([^"#]+?)"?\s*$', stripped)
                    if m:
                        base_url = m.group(1).strip()
                    m = re.match(r'\s+default:\s*"?([^"#]+?)"?\s*$', stripped)
                    if m:
                        default_model = m.group(1).strip()
    except FileNotFoundError:
        pass
    return base_url, default_model

# ---------- synthetic corpus (zero PII, high diversity per call) ----------
_WORDS = ("system runtime token stream kernel latency profile bench workload session "
          "context prefix engine queue batch slot replay sample script gateway thread "
          "memory cache table report bucket window delta value result metric network "
          "request response parser render index query record source target payload "
          "vector matrix schema commit branch patch review module harness fixture").split()
_CODE_LINES = [
    "    total += sum(1 for _ in range(abs(v)))",
    "    if x is None or not isinstance(x, dict):",
    "        continue",
    "def process(items, limit=64):",
    "    result = {k: _clean(v) for k, v in data.items() if v}",
    "class SessionState:",
    "    def __init__(self, sid, ttl=300):",
    "        self.sid, self.ttl, self.hits = sid, ttl, 0",
    "    rows = sorted(rows, key=lambda r: -r['score'])[: top]",
    "    with lock:",
    "        recs.append(record)",
    "try:",
    "    payload = json.loads(raw.decode('utf-8', 'replace'))",
    "except (ValueError, UnicodeDecodeError):",
    "    payload = {}",
    "assert len(out) == n, (len(out), n)",
    "for i, chunk in enumerate(chunks):",
    "    if chunk.endswith('[DONE]'):",
    "        break",
    "return max(total, 0) * 2 - 1",
    "kv = {(r['id'], r['ts']): r for r in fetched}",
    "schedule.append((now + ttl, job))",
]
_USER_TASKS = [
    "Continue the task: write the complete implementation of the fixed function,",
    "Apply the fix we discussed and emit the full updated file, then verify it runs,",
    "Draft the report table for the measured values and note every assumption,",
    "Write a test that reproduces the failure, then the minimal patch,",
    "Summarize the diff below with per-hunk rationale and risk,",
]

def filler_chars(pool, n_chars, rng):
    """~n_chars of synthetic text assembled from many randomized small units
    (never one repeated blob), so speculative-decoding acceptance on the
    prompt side stays honest. Token count is NOT predicted here: callers
    calibrate against the real tokenizer (synthetic text tokenizes far denser
    per char than real traffic, so chars*ratio estimates run 25-70% low)."""
    target_chars = max(int(n_chars), 8)
    chunks = []
    have = 0
    while have < target_chars:
        if pool == "code":
            piece = rng.choice(_CODE_LINES) + "\n" * rng.randint(0, 2)
        elif pool == "json":
            piece = json.dumps({"id": rng.randrange(10**6), "score": round(rng.random(), 4),
                                "tag": rng.choice(_WORDS), "ok": rng.random() > 0.3}) + ","
        elif pool == "args":
            piece = json.dumps({"path": "/app/work/" + rng.choice(_WORDS) + ".py",
                                "content": " ".join(rng.choice(_WORDS) for _ in range(rng.randint(6, 24)))}) + "\n"
        else:
            piece = " ".join(rng.choice(_WORDS) for _ in range(rng.randint(12, 60))) + ". "
        chunks.append(piece)
        have += len(piece)
    return "".join(chunks)[:target_chars]


def filler(pool, n_tokens, rng, ratio):
    """Back-compat wrapper: n_tokens via a chars/ratio guess (uncalibrated)."""
    return filler_chars(pool, int(n_tokens / max(ratio, 0.05)), rng)


def args_json(n_chars, rng):
    """A tool-call arguments string that is valid JSON of ~n_chars."""
    body = filler_chars("code", max(n_chars - 40, 8), rng)
    return json.dumps({"path": "/app/work/" + rng.choice(_WORDS) + ".py", "content": body})


def task_prompt(rng):
    return rng.choice(_USER_TASKS)


def unique_token_hex(rng, n=8):
    return "".join(f"{rng.randrange(1 << 32):08x}" for _ in range(n))


# ---------- HTTP ----------
def http_get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def http_post_json(url, payload, timeout=30):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def normalize_base(base_url):
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        return url
    return url + "/v1"


def server_root(base_url):
    url = base_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def parse_engine_metrics(text, model):
    """From Prometheus text: (finished requests summed over every
    finished_reason, running + waiting) for one model. vLLM counts each
    chat request that reached the engine once, aborts included. /tokenize
    never reaches the engine and is not counted."""
    done = busy = None
    tag = f'model_name="{model}"'
    for line in text.splitlines():
        if tag not in line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0]
        try:
            val = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        if name == "vllm:request_success_total":
            done = (done or 0) + val
        elif name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            busy = (busy or 0) + val
    return done, busy


def engine_counters(base_url, model, timeout=10):
    """(finished, busy) from {root}/metrics, or (None, None) when the server
    has no Prometheus endpoint (non-vLLM)."""
    try:
        with urllib.request.urlopen(server_root(base_url) + "/metrics", timeout=timeout) as r:
            return parse_engine_metrics(r.read().decode("utf-8", "replace"), model)
    except Exception:
        return None, None


def parse_spec_metrics(text, model):
    """From Prometheus text: (drafts, accepted tokens) of speculative decoding
    for one model, or (None, None) without speculative decoding. One draft is
    one target-model verify step, so per request (concurrency 1) the decode
    window / drafts is the step time and accepted / drafts the acceptance."""
    drafts = acc = None
    tag = f'model_name="{model}"'
    for line in text.splitlines():
        if tag not in line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0]
        try:
            val = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        if name == "vllm:spec_decode_num_drafts_total":
            drafts = (drafts or 0) + val
        elif name == "vllm:spec_decode_num_accepted_tokens_total":
            acc = (acc or 0) + val
    return drafts, acc


def spec_counters(base_url, model, timeout=10):
    """(drafts, accepted) from {root}/metrics, (None, None) when unavailable."""
    try:
        with urllib.request.urlopen(server_root(base_url) + "/metrics", timeout=timeout) as r:
            return parse_spec_metrics(r.read().decode("utf-8", "replace"), model)
    except Exception:
        return None, None


def count_tokens(base_url, model, messages, tools=None, timeout=120):
    """Exact prompt token count from the server's own chat template and
    tokenizer (vLLM POST /tokenize; no generation, no KV use). Returns None
    when the endpoint has no /tokenize (non-vLLM servers).
    vLLM's /tokenize ignores the 'reasoning_content' alias that
    /v1/chat/completions accepts (it only reads 'reasoning'), so the count is
    taken on a copy with the alias renamed; the request itself is unchanged.
    /tokenize also ignores reasoning_effort: callers add the constant offset
    measured once by effort_offset()."""
    msgs = []
    for m in messages:
        if "reasoning_content" in m and "reasoning" not in m:
            m = dict(m)
            m["reasoning"] = m.pop("reasoning_content")
        msgs.append(m)
    body = {"model": model, "messages": msgs}
    if tools:
        body["tools"] = tools
    try:
        return int(http_post_json(server_root(base_url) + "/tokenize", body, timeout=timeout)["count"])
    except Exception:
        return None


def effort_offset(base_url, model, reasoning_effort):
    """Prompt-token difference between a real chat request carrying
    reasoning_effort and /tokenize on the same messages (measured on this vLLM
    build: a constant -38..-42 tokens). One max_tokens=1 call on a tiny prompt."""
    if not reasoning_effort:
        return 0
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok", "reasoning": "a b c"}, {"role": "user", "content": "go"}]
    t = count_tokens(base_url, model, msgs)
    if t is None:
        return 0
    try:
        u = http_post_json(normalize_base(base_url) + "/chat/completions",
                           {"model": model, "messages": msgs, "max_tokens": 1,
                            "reasoning_effort": reasoning_effort}, timeout=60)["usage"]
        return int(u["prompt_tokens"]) - t
    except Exception:
        return 0


# ---------- streaming ----------
DELTA_KEYS = ("content", "reasoning_content", "reasoning", "tool_calls")


class SSEState:
    """Incremental SSE parser shared by the live probe and the selftest.
    First output = first delta on ANY of content / reasoning_content /
    reasoning / tool_calls (this vLLM build streams thinking as 'reasoning')."""

    def __init__(self):
        self.usage = None
        self.finish = None
        self.n_deltas = 0
        self.tool_call_deltas = 0
        self.reasoning_deltas = 0
        self.content_deltas = 0
        self.done = False

    def feed(self, raw):
        """Returns True when this line carried the first output delta."""
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data:"):
            return False
        data = line[5:].strip()
        if data == "[DONE]":
            self.done = True
            return False
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            return False
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        first = False
        for ch in chunk.get("choices") or []:
            if ch.get("finish_reason"):
                self.finish = ch["finish_reason"]
            d = ch.get("delta") or {}
            if any(d.get(k) for k in DELTA_KEYS):
                first = first or self.n_deltas == 0
                self.n_deltas += 1
                if d.get("tool_calls"):
                    self.tool_call_deltas += 1
                if d.get("reasoning") or d.get("reasoning_content"):
                    self.reasoning_deltas += 1
                if d.get("content"):
                    self.content_deltas += 1
        return first


def parse_sse_lines(lines):
    st = SSEState()
    seen = None
    for raw in lines:
        if st.feed(raw):
            seen = True
        if st.done:
            break
    return seen, st.usage, st.finish, st.n_deltas


def stream_call(base_url, model, messages, tools, max_tokens, timeout=600,
                reasoning_effort=None, seed=None):
    """One streaming call. No sampling params are sent, matching the Hermes
    custom-provider wire shape (zero sampling keys). Records usage including
    prompt_tokens_details.cached_tokens, plus which channels the reply used."""
    import time
    url = normalize_base(base_url) + "/chat/completions"
    body = {"model": model, "messages": messages, "stream": True,
            "max_tokens": max_tokens, "stream_options": {"include_usage": True}}
    if tools:
        body["tools"] = tools
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if seed is not None:
        # 2026-12-04: opt-in (BENCH_REQ_SEED=1 in the replay) per-request sampling seed,
        # to make mini/accrun acceptance less noisy. Production Hermes sends no seed.
        body["seed"] = seed
    if os.environ.get("BENCH_TEMP"):
        # 2026-12-04: opt-in sampling temperature (BENCH_TEMP=0 for greedy), test use only.
        body["temperature"] = float(os.environ["BENCH_TEMP"])
    if max_tokens and os.environ.get("BENCH_FIXED_OUT"):
        # 2026-12-04: opt-in, every call generates exactly max_tokens (vLLM min_tokens),
        # so the step weighting of a mini/accrun run does not move between runs.
        body["min_tokens"] = max_tokens
    t0 = time.time()
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    st = SSEState()
    ttft = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            if st.feed(raw) and ttft is None:
                ttft = time.time() - t0
            if st.done:
                break
    wall = time.time() - t0
    cached = ((st.usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    return {"ttft": ttft, "wall": wall, "usage": st.usage, "finish_reason": st.finish,
            "deltas": st.n_deltas, "cached_tokens": cached,
            "tool_call_deltas": st.tool_call_deltas, "reasoning_deltas": st.reasoning_deltas,
            "content_deltas": st.content_deltas}


def jsonable(obj):
    """Recursively convert Hist objects (and nested containers) to plain dicts."""
    if isinstance(obj, Hist):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


# ---------- selftest ----------
def _selftest():
    assert bin_of(100) == 0 and bin_of(5000) == 3
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([], 0.9) is None
    audit_text("plain generic bench text with numbers 123 and word table")
    _BS = chr(92)
    for bad, why in [("x api_"+"key"+chr(61)+"supersecret1234567890ab", "secret"),
                     ("mail a@"+"b.com now", "email"),
                     ("open C:"+_BS+"Users"+_BS+"someone"+_BS+"x", "user-path"),
                     ("host 10.1.2."+"3 up", "raw-ip")]:
        try:
            audit_text(bad, why)
            raise AssertionError(f"audit missed {why}")
        except ValueError:
            pass
    clean = scrub_text("path C:"+_BS+"Users"+_BS+"anon"+_BS+"dir x a@"+"b.com 192.168.1."+"5 "+"api_"+"key"+chr(58)+" abcdef12345")
    audit_text(clean, "scrubbed")
    line = ("2026-12-02 11:35:46,957 INFO [local-0000aaaa00] agent.conversation_loop: "
            "API call #1: model=vllm/example-model provider=custom in=37379 out=118 "
            "total=37497 latency=9.0s id=chatcmpl-8795")
    m = API_CALL_RE.search(line)
    assert m and m.group(3) == "local-0000aaaa00" and int(m.group(6)) == 37379 and float(m.group(9)) == 9.0
    rng = random.Random(1)
    assert len(filler_chars("prose", 600, rng)) == 600
    a, b = filler_chars("code", 6000, rng), filler_chars("code", 6000, rng)
    assert a != b and len(set(a.splitlines())) > 5
    json.loads(args_json(500, rng))
    audit_text(unique_token_hex(rng), "tail")
    # SSE parser: the same class stream_call uses
    sse = ['data: ' + json.dumps({"choices": [{"delta": {"reasoning": "The"}}]})]
    sse += ['data: ' + json.dumps({"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]})]
    sse += ['data: ' + json.dumps({"usage": {"prompt_tokens": 10, "completion_tokens": 3,
              "prompt_tokens_details": {"cached_tokens": 8}}})]
    seen, usage, finish, nd = parse_sse_lines([s.encode() for s in sse])
    assert seen and nd == 2 and finish == "stop" and usage["prompt_tokens_details"]["cached_tokens"] == 8
    st = SSEState()
    tc = 'data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]})
    assert [st.feed(tc), st.feed(tc)] == [True, False] and st.tool_call_deltas == 2
    assert normalize_base("http://h:8036") == "http://h:8036/v1"
    assert server_root("http://h:8036/v1") == "http://h:8036" and server_root("http://h:8036/") == "http://h:8036"
    h = Hist()
    for _ in range(100):
        h.add(60000)
    vals = {sample_hist(h.to_dict(), random.Random(seed)) for seed in range(50)}
    assert min(vals) >= 32768 and max(vals) < 65536
    mt = "\n".join([
        '# HELP vllm:request_success_total x',
        'vllm:request_success_total{engine="0",finished_reason="stop",model_name="m"} 225.0',
        'vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 310.0',
        'vllm:request_success_total{engine="0",finished_reason="abort",model_name="m"} 2.0',
        'vllm:request_success_total{engine="0",finished_reason="stop",model_name="other"} 99.0',
        'vllm:num_requests_running{engine="0",model_name="m"} 1.0',
        'vllm:num_requests_waiting{engine="0",model_name="m"} 0.0',
        'vllm:num_requests_waiting_by_reason{engine="0",model_name="m",reason="capacity"} 5.0'])
    assert parse_engine_metrics(mt, "m") == (537.0, 1.0)
    assert parse_engine_metrics("", "m") == (None, None)
    sp = "\n".join([
        'vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 182.0',
        'vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 728.0',
        'vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 219.0',
        'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="0"} 150.0',
        'vllm:spec_decode_num_drafts_total{engine="0",model_name="other"} 9.0'])
    assert parse_spec_metrics(sp, "m") == (182.0, 219.0)
    assert parse_spec_metrics(mt, "m") == (None, None)
    print("common selftest: PASS")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
