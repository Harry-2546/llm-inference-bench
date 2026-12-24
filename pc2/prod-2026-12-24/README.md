# Production, 2026-12-24

The serving config on the 4×RTX 5090 rig since 2026-12-24 17:17 UTC, the measurements behind it, and how it got there from the 12-08 recipe. Names like `n83` or `n101e` are our build labels. Times are UTC.

**What is and is not published.** The patch set for this config is not published yet. The latest set you can rebuild byte for byte is still [`../recipe-2026-12-08/`](../recipe-2026-12-08/) (24 files on nightly `1b7ddf0ef7`), and `serve.sh` in [`qwen3.8-flash-next-rtx5090-vllm`](https://github.com/Harry-2546/qwen3.8-flash-next-rtx5090-vllm) builds that one. Production today runs nightly `c389fd6fa` (vLLM 0.36.0rc1.dev666, FlashInfer 0.7.7) with 73 patched or added files, 78 bind mounts in total. This page gives the numbers and what changed, so they can be checked against the method, but not yet the code.

## Same probe as 11-21: fastprobe

[`../fast-2026-11/tools/fastprobe.py`](../fast-2026-11/tools/fastprobe.py) is the script behind the 11-21 numbers. The copy on the server has not changed since 2026-11-21 09:40 UTC. The published copy differs only in where it writes its output. Each run here used 3 warm-ups, then 3 single-stream requests and 2 rounds of 16 requests at 8-way, all 1,024 tokens at temperature 0.6 with thinking off and `ignore_eos`, prompts asking for a detailed explanation of a topic (TCP congestion control for the single stream, 16 topics at 8-way). Then two cold prompts of about 60K tokens, of which we quote the second.

| When (UTC) | Config | Single stream, tok/s | 8-way, tok/s | Accepted per step (single) | Cold 60K TTFT |
|---|---|---|---|---|---|
| 11-21 12:04–12:25 | 11-21 recipe (`u24`), test container, 3 runs alternated with a control | 381.1 / 381.7 / 375.0, mean **379.3** | 1,364 / 1,383 / 1,378, mean **1,375** | 2.76–2.81 | 4.65 s |
| 12-22 04:51–04:52 | `prodn83`, minutes after it went live | 578.2 / 581.1 / 594.1, mean **584.5** | 2,143 / 2,164 / 2,161, mean **2,156** | 2.62–2.69 | 3.78–3.80 s |
| 12-23 20:39–20:41 | `prodn101d`, right after deploy | 587.2 / 586.0 / 591.9, mean **588.4** | 2,250 / 2,269 / 2,260, mean **2,260** | 2.61–2.68 | 3.78–3.80 s |
| 12-23 22:32–22:33 | `prodn101e`, right after deploy | 588.0 / 582.1 / 600.4, mean **590.2** | 2,252 / 2,237 / 2,274, mean **2,254** | 2.59–2.66 | 3.78–3.80 s |
| 12-24 07:58–08:02 | `prodn103`, right after deploy, 5 runs | 593.3 / 623.6 / 610.3 / 603.2 / 615.8, mean **609.2** | 2,263 / 2,245 / 1,812 / 2,272 / 2,264 | 2.63–2.72 | 3.77–3.81 s |
| 12-24 10:43–10:45 | `prodn104`, right after deploy | 601.0 / 614.6 / 613.7, mean **609.8** | 2,243 / 2,267 / 2,262, mean **2,257** | 2.67–2.68 | 3.78–3.81 s |
| 12-24 17:18–17:21 | `prodn105` (current), right after deploy | 610.8 / 602.0 / 619.8, mean **610.9** | 2,269 / 2,298 / 2,266, mean **2,278** | 2.62–2.71 | 3.78–3.82 s |

From 11-21 to 12-22 this is +54% single stream and +57% at 8-way, and cold 60K TTFT went from 4.65 to 3.79 s. Acceptance was a little lower on 12-22 than on 11-21, so the gain is shorter steps, not luckier drafts. `prodn101d` added +4.8% at 8-way over `prodn83` with single stream unchanged within noise. From `prodn101e` to `prodn105`: +3.5% single stream, 8-way within noise. The third `prodn103` run has one 8-way round at 1,466 tok/s (the other 2,158), cause unknown (fastprobe has no traffic guard, see below), so its mean is not quoted.

Single-stream runs of one build spread by ±4% here (`prodn104`: 579–666). fastprobe can show the 12-23 to 12-24 trend, not the size of one sub-1% change. Those are measured with alternated rounds below.

Raw rows: [`fastprobe.jsonl`](fastprobe.jsonl) for 12-22 to 12-24, and rows 26, 28 and 30 (`u24`) of [`../fast-2026-11/results.jsonl`](../fast-2026-11/results.jsonl) for 11-21.

Caveats:
- fastprobe has no traffic guard. The 12-22 to 12-24 runs hit the live port minutes after each deploy, so an agent request could have overlapped a run. The 11-21 runs were on a test container with production stopped.
- Between 11-21 and 12-22 almost everything changed: the image (four nightlies later), MoE padding, the patch set (17 files on 11-28, 73 now) and the kernels. The MTP draft count was 3 on both dates. The comparison says how much faster the whole stack got on one fixed probe. It does not attribute the gain.

## Decode step time, same replay method as 12-04

mini2 is quick.py plus 24 picked agent-shaped calls (12 B1-warm, 12 A1-warm, single stream) from [`../bench-2026-12-04/`](../bench-2026-12-04/), run on the test port with the live server stopped. Step time is `sum(wall − TTFT) / sum(draft rounds)` over the 24 calls ([`mstat.py`](../bench-2026-12-04/scripts/mstat.py)), so it does not depend on how many drafts get accepted. MTP K=3 in every row.

| Date | Config | mini2 step, ms |
|---|---|---|
| 12-07 | the 12-04 production config, 3 alternated restarts | 6.049 / 6.061 / 6.065 |
| 12-08 | the 12-08 recipe | 5.556 / 5.558 / 5.561 |
| 12-09 | + nightly `f07ca06331`, FP8 indexer KV, FP8 hyper-connection weights in prefill too | 5.27–5.29 |
| 12-11 | + router, lm_head and draft vocabulary changes, MoE add fused into the all-reduce (D17) | 4.802–4.825 |
| 12-15 | + FP8 sparse-attention decode, quantization fused into the HC up kernel, GDN index staging (`n24`) | 4.779–4.793 |
| 12-19 | + sparse verify logits, exact draft top-20 (`n44`) | 4.654 / 4.672 / 4.663 |
| 12-21 | the 12-20 production config (`n60b`), control rounds | 4.638 / 4.643 / 4.649 |
| 12-23 | the 12-21 production config (`n83`), control rounds | 4.584 / 4.599 / 4.588 |
| 12-23 | `n101d` | 4.466–4.478 (6 rounds) |
| 12-23 | `n101e` | 4.463–4.488 (5 rounds) |
| 12-24 | `n101e`, control rounds | 4.471 / 4.477 / 4.478 |
| 12-24 | `n103` | 4.398–4.428 (6 rounds) |
| 12-24 | `n104` | 4.392–4.403 (6 rounds) |
| 12-24 | `n105` (current) | 4.405 / 4.386 / 4.389 |

The 12-04 config to `n105`: **6.06 → 4.39 ms, −27%** on the same 24 calls. To `n101d`: 4.47 ms, −26%. To `n83`: 4.59 ms, −24%. The 12-23 and 12-24 rows are in [`mini2.txt`](mini2.txt). mini2 does not separate `n104` from `n105` (0.25% at one request): round-to-round spread on one build is about as large.

Don't mix this column with the c8step numbers below. c8step at N=1 measures a short-context request, mini2 a mix of long agent contexts, and on the same build mini2 reads about 2.5% higher (12-21: c8step 4.53, mini2 4.64 for `n60b`).

## Step time under concurrency: c8step

[`c8step.py`](c8step.py) (in use since 12-20) starts N requests together (3,000 tokens, `ignore_eos`, temperature 0.6, fixed seeds), reads `/metrics` every 0.5 s and takes only the window where all N are running: `step ms = Δt / (Δdraft rounds / N)`. Independent of acceptance. A change counts when its mean over 3 alternated rounds is at most 1.003 × the control and not all 3 rounds are slower.

| N | `prodn60` (12-20) | `prodn83` (12-22, after deploy) | `n101e` (12-23, 3 rounds) |
|---|---|---|---|
| 1 | 4.53 | 4.460 | 4.373 / 4.372 / 4.369 |
| 5 | — | — | 7.570 / 7.618 / 7.640 |
| 6 | 8.53 | 8.311 | 8.062 / 8.053 / 8.067 |
| 8 | 9.70 | 9.414 | 9.132 / 9.135 / 9.192 |

The three 12-24 changes, each in its own batch of 3 + 3 alternated rounds against the build before it (mean of the 3 round medians, ms):

| N | `n101e` → `n103` | `n103` → `n104` | `n104` → `n105` |
|---|---|---|---|
| 1 | 4.381 → 4.305 (−1.73%) | 4.309 → 4.290 (−0.44%) | 4.298 → 4.287 (−0.25%) |
| 5 | 7.627 → 7.576 (−0.67%) | 7.580 → 7.564 (−0.21%) | 7.558 → 7.551 (−0.09%) |
| 6 | 8.071 → 8.022 (−0.61%) | 8.022 → 8.005 (−0.21%) | 8.016 → 7.999 (−0.21%) |
| 7 | 8.749 → 8.631 (−1.35%) | 8.637 → 8.621 (−0.19%) | 8.646 → 8.620 (−0.30%) |
| 8 | 9.175 → 9.103 (−0.78%) | 9.112 → 9.059 (−0.59%) | 9.074 → 9.071 (−0.03%) |

In the first batch no build was slower in any of the 3 rounds at any N. In the second, 1 of 15 round pairs was slower (+0.14%), in the third 3 of 15 (+0.08% to +0.11%). The same build moves by up to 0.3% between batches (`n103` at N=1: 4.305 in the first batch, 4.309 in the second, `n104` at N=8: 9.059 and 9.074), so numbers from different columns should not be compared with each other. Per-round values: [`c8step-2026-12-24.txt`](c8step-2026-12-24.txt).

## quick.py on the current build

quick.py is the structured-JSON test from the serving repo (temperature 0, the best case for MTP). Five rounds on a test container with the `n101e` config, 12-23 21:09–23:21:

| | 12-08 recipe | `n101e` | `n105` (12-24, 3 rounds) |
|---|---|---|---|
| Single stream peak | 746 | 902.8–904.0 | 921.1–922.3 |
| 8-way peak | 2,906 | 4,123–4,286 | 4,185–4,256 |
| Cold 16K prefill | 14,340 tok/s | 15,758–15,858 tok/s | 15,812–15,870 tok/s |

## Where a single-stream step goes (12-24)

A torch profiler trace of `n103` at one request (union of busy time per decode step, and each kernel's exclusive time, the part when nothing else runs on the GPU):

- Busy time per step 4,587 µs on `n101d`, 4,451 µs on `n103`. Exclusive total 3,069 → 2,885 µs.
- Largest exclusive times on `n103`: dense GEMMs 446 µs, all-reduce 408, the hyper-connection up kernel 368, routed MoE 320, the hyper-connection split-K pre kernel 304, our MXFP8 GEMV 207, GDN post-conv 164.
- The all-reduce went from 538 to 408 µs exclusive with the same 102 calls per step (5.27 → 4.00 µs each). Nothing in the all-reduce itself changed. Most likely, with `in_proj_ba` hidden under `in_proj_qkvz`, the four ranks reach each all-reduce closer together and wait less for the slowest one.

Inside one 4-row all-reduce (FlashInfer's two-hop PCIe IPC kernel, timestamps from `globaltimer` in a test build, median per rank): the whole kernel takes 2.8–3.8 µs, of which pushing the data takes 0.5–1.0 µs, waiting for the first rendezvous 0.8–1.5 µs and waiting for the second 0.8–1.3 µs. Every rank waits about 1 µs at the second rendezvous, even the fastest, so that part is the PCIe round trip of the protocol, not skew between ranks. A one-hop variant, which reads the other three cards' data directly, is faster only at 1 row (see the dropped items below). What is left is overlapping the second hop with the work after it. Cross-card arrival order could not be measured: the clock offsets calibrated at start drifted by about 0.5 ms within minutes.

## Quality gate

Every production change passed the same scripted gate before going live: GSM8K 250, BFCL multiple and simple (200 each), IFEval prompt-strict (541) and needle at 32K, 128K and 460K. Floors: GSM8K 95.6, BFCL 93.5 / 95.5, IFEval 83.18, needle 9/9.

| Build | GSM8K | BFCL multiple / simple | IFEval prompt-strict | Needle |
|---|---|---|---|---|
| 12-08 recipe | 97.2 | 93.0 / 96.0 | 84.7 | 9/9 |
| `n83` (12-21) | 97.2 | 95.0 / 98.5 | 84.84 | 9/9 |
| `n101d` (12-23) | 97.2 | 93.5 / 97.5 | 84.47 | 9/9 |
| `n101e` (12-23) | 96.8 | 94.0 / 96.0 | 85.77 | 9/9 |
| `n103` (12-24) | 96.4 | 94.5 / 96.0 | 86.51 | 9/9 |
| `n104` (12-24) | 96.4 | 93.5 / 95.5 | 85.03 | 9/9 |
| `n105` (12-24) | 97.2 | 94.5 / 98.0 | 84.47 | 9/9 |

BFCL multiple for `n101d` sat exactly on its floor, and `n104` sat on both BFCL floors. On 12-21 the same set ranged 93.5–96.0 across builds, which is 5 questions out of 200. `n104` only merges two all-gathers into one, which copies the same bytes, and `n105` on top of it scored 94.5 / 98.0. All builds also passed a 90-prompt concurrent-correctness check three times with 0 wrong.

## What changed from 12-08 to 12-24

Each row went live only after alternated rounds against the build before it and the gate above. Effects are for that change alone, measured as noted.

| Live (UTC) | Change | Measured | Upstream |
|---|---|---|---|
| 12-09 | Nightly `f07ca06331` with the patches ported | mini2 step −4.4% | — |
| 12-09 | QSA indexer KV in FP8 | step −0.6%, KV +5.8% | local |
| 12-09 | FP8 hyper-connection weights for prefill too, bf16 copy dropped | same speed, about 600 MiB per card back | local |
| 12-09 | GDN context-parallel prefill threshold 8192 → 4096 tokens | 16K prefill +4%, 60K TTFT −4% | local knob on [vllm#64621](https://github.com/vllm-project/vllm/pull/64621)'s gate |
| 12-10, 12-11 | Router GEMM from [vllm#64905](https://github.com/vllm-project/vllm/pull/64905) with an SM120 switch, HC kernel from [vllm#73348](https://github.com/vllm-project/vllm/pull/73348), an NVFP4 copy of the main lm_head, [vllm#72629](https://github.com/vllm-project/vllm/pull/72629) | mini2 step 5.28 → 5.05 ms over the two days | backports |
| 12-11 | Drafter vocabulary cut to its first 65,536 rows ([vllm#67897](https://github.com/vllm-project/vllm/pull/67897) + [vllm#70255](https://github.com/vllm-project/vllm/pull/70255), static rows only). Tokens outside get draft probability 0, so the output distribution is unchanged | step −3.9%, agent-shaped decode +4.5% | backports |
| 12-11 | D17: the shared-expert add of every MoE layer done inside FlashInfer's PCIe IPC all-reduce kernel (CUDA, a second input added with `__hadd2` before the push to other ranks) | step −1.1%, bit-identical to add-then-all-reduce | local |
| 12-12 | Nightly `b94097132064` | same speed | — |
| 12-15 | FP8 sparse-attention decode kernel, the next GEMM's MXFP8 input quantization fused into our FP8 HC up kernel, GDN state-index staging ([vllm#74079](https://github.com/vllm-project/vllm/pull/74079), [vllm#74289](https://github.com/vllm-project/vllm/pull/74289)) | step −0.46% together | local + backports |
| 12-15 | Our Triton MXFP8 GEMV for the N=2560, K=1536 linears at M ≤ 32 | step −1.3% (4.722 vs 4.777–4.785 ms) | local |
| 12-16 | Decode n-gram embedding projection split by rows across ranks, [vllm#74290](https://github.com/vllm-project/vllm/pull/74290) | step −0.47% | local + backport |
| 12-16 | Verify-step target logits sampled from a sparse tensor: each rank keeps its top 64, packed with the global index into one int64 all-gather | step −0.6%, 8-way peak +4% | local |
| 12-19 | Drafter keeps the exact global top-20: per-rank top-20, one int64 all-gather, one Triton kernel. Rejection sampling stays exact. Key decode fused into one kernel (13.4 → 2.1 µs) | step −1.0%, accepted drafts +0.115 per step (paired over the same 24 calls, t 4.1) | local |
| 12-20 | Router GEMM for 17–32 rows and split-K (2, 4), same idea as [vllm#75503](https://github.com/vllm-project/vllm/pull/75503) | c8step N=8 −2.4%, N=4 −3.0% | local |
| 12-20 | Top-k then top-p over the 256 kept candidates in one Triton kernel, same cut rules as vLLM's full-vocabulary filter (995 test rows, 0 mismatches) | c8step N=1 −0.6%, N=8 −1.1% | local |
| 12-20 | Load-time FP8 temporaries freed after weight load | KV +9% | local |
| 12-20 | D60: int8 all-reduce for 24–32 rows of 2560 (CUDA kernel in the same header as D17, one fp32 scale per 128 values) | c8step N=8 −2.7%, N=6 −1.3% | local |
| 12-22 | Hyper-connection sequence parallelism for prefill chunks of 1,024+ tokens, bf16 GDN state cache, nightly `5abeebdb5`, decode graphs for 5 and 7 requests, KV 6.7e9 bytes (913,690 tokens) | c8step vs `prodn60`: N=1 −1.5%, N=6 −2.6%, N=8 −2.9% | mostly local |
| 12-23 | Nightly `c389fd6fa`, draft steps reuse the first step's sparse-attention top-k, draft decode graphs for 1–8 requests, wider HC kernels for M > 16 and better tiles for M ≤ 16, draft qkv/o_proj on a FlashInfer CuTe-DSL GEMM, 8 bit-exact sampling-chain changes, block verification | paired decode tok/s on the 24 calls +3.2% (block verification alone +3.9%, t 2.9), fastprobe 8-way +4.8% | mostly local |
| 12-23 | D60 from 16 rows instead of 24 | c8step N=5 −1.07%, other N −0.1 to −0.2% | local |
| 12-24 | Our MXFP8 GEMV with a 512-wide K tile for 1–4 rows (D77). `in_proj_ba` of every GDN layer on its own CUDA stream under graph capture, overlapping `in_proj_qkvz` (D79, bit-identical, about 3 µs per layer in a cold-L2 test). The GDN null-block fix of [vllm#75056](https://github.com/vllm-project/vllm/pull/75056) | c8step vs `n101e`: N=1 −1.73%, N=5 −0.67%, N=6 −0.61%, N=7 −1.35%, N=8 −0.78%, no N slower in any of the 3 rounds | local + backport |
| 12-24 | The drafter's `fc_embedding` and `fc_hidden` outputs packed into one all-gather instead of two (D82) | c8step vs `n103`: N=1 −0.44%, N=5 −0.21%, N=6 −0.21%, N=7 −0.19%, N=8 −0.59% | local |
| 12-24 | Those two local GEMMs on two CUDA streams (D85, bit-identical, 1.4–3.1 µs per draft step in a single-GPU test) | c8step vs `n104`: N=1 −0.25%, N=7 −0.30%, N=8 −0.03% | local |

Tried and dropped on 12-24: splitting the fused sparse-attention prepare kernel so its main-attention part runs on a second stream (bit-identical, but 0.8–3.1 µs per layer slower, because the fused kernel already runs both parts in one grid), computing the n-gram ids on the prefetch stream (bit-identical, −0.06 µs), and a one-hop all-reduce for 4 rows (faster only at 1 row, 2.46 vs 3.05 µs, slower at 4 rows, 4.24 vs 3.41 µs, the tuner already picks it at 1 row).

Tried and dropped from 12-08 to 12-23, among others: MoE split-K at 4 rows (0.4 µs faster in a microbenchmark with weights in L2, 4.6% slower in the served decode step), MXFP8 GEMV for the bf16 draft layers (steps 0.6% shorter, acceptance lower, no net gain), a one-thread-per-group int8 all-reduce for small row counts (4–5× slower), L2 prefetch of the next layer's weights (+2% step), 2 draft tokens at 5+ requests (8-way −11%).

## Files

- `fastprobe.jsonl`: the 20 fastprobe rows from 12-22 to 12-24, untouched.
- `mini2.txt`: mstat output and quick.py lines for the 12-23 mini2 rounds of `n83`, `n101d` and `n101e`, and the 12-24 rounds of `n101e`, `n103`, `n104` and `n105`.
- `c8step.py`: the concurrency step probe.
- `c8step-2026-12-24.txt`: every c8step line of the three 12-24 batches, untouched.
