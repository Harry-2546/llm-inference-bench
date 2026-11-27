# FP4-Local serving recipe and production record (2026-11-27)

Follow-up to [`../fast-2026-11/`](../fast-2026-11/) (the 2026-11-21 speed run). This page covers what has been in service since then: the recipe as it runs today, about 15,400 production requests, two incidents, what we changed, and a night of re-verification on the same rig.

Rig: 4× RTX 5090 32 GB (SM120) behind a PCIe Gen4 switch, no NVLink, driver 610.57.04, 128 GB host RAM. Model: the FP4-Local checkpoint of Qwen3.8-Flash-Next, with the vision tower swapped back to BF16 (see `../fast-2026-11/tools/mk_bf16vis.py`).

## The recipe

[`../fast-2026-11/launch.sh`](../fast-2026-11/launch.sh) is the exact serving command. In short:

| Part | Setting |
|---|---|
| Image | upstream vLLM nightly `8586ccb`, unmodified, with 13 patched files mounted read-only |
| Patches | #66277 (b12x kernels survive CUDA-graph capture), the #68472–#68474 stack (phase-split MXFP8 activations), and a local `expandable_segments` exemption for `SimpleCPUOffloadConnector` (upstream: vllm#42405) |
| Parallelism | TP4, `--async-scheduling`, `--max-num-seqs 8` |
| Kernels | `--moe-backend b12x --linear-backend b12x`, MXFP8 activations in both phases |
| Speculative decoding | MTP, 3 draft tokens, probabilistic draft sampling, NVFP4 draft lm_head |
| Context | 524,288 tokens: YaRN ×2 through `--hf-overrides '{"text_config": {"rope_parameters": …}}'` (the nested form matters, see below) |
| KV cache | fp8, `--kv-cache-memory 4.8e9` (594K tokens), prefix caching, 56 GB CPU tier (`--kv-offloading-backend native --kv-offloading-size 56`) |
| Memory | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the n-gram embedding lives in pinned host RAM (`--engram-config '{"cpu_offload": true}'`) |
| CUDA graphs | `FULL_DECODE_ONLY`, capture sizes `[4, 8, 12, 16, 24, 32]` |
| Prefill | `--max-num-batched-tokens 4096` |
| **New since 11-21** | `--max-num-inflight-kv-loads 2` (2026-11-25, see incident 1) |

Speed as measured on 11-21: 379 tok/s single stream, 1,375 tok/s at 8-way, 4.65 s TTFT on a cold 60K prompt.

## Production record (2026-11-21 → 2026-11-27)

Workload: one long-context agent, sessions up to the full 524K context, resumed often.

| Period | Requests | Notes |
|---|---|---|
| 11-21 21:45 → 11-24 22:53 UTC | 8,601 | until incident 1 |
| 11-24 → 11-25 03:18 UTC | 1,070 | same config, container restarted |
| 11-25 03:18 UTC → 11-27 | 5,741 | with `--max-num-inflight-kv-loads 2`; incident 2 in this period |
| **Total** | **about 15,400** | |

- Prefix cache hit rates as last logged by vLLM: 93.6% for the GPU pool and 26.7% for the external (CPU) tier.
- Over a 281-request sample, the CPU tier served 4.9% of prompt tokens, mostly whole resumed sessions of 118K–192K tokens. A 52,800-token prefix comes back in 0.45–1.9 s instead of a 4.3 s prefill.
- No OOM since `expandable_segments` went in on 11-21.

## Incidents

**1. Illegal memory access during decode, 2026-11-24 22:53 UTC.** Xid 13 "Out Of Range Address" on all four GPUs in the same second, then Xid 43. Two requests were decoding and five CPU→GPU prefix loads were in flight, four of them in one batched copy.

- This matches the pattern of vllm#59768: a finished request's blocks are freed while its MTP draft step is still queued on the GPU, and a CPU-tier load reuses them. We think deferred block freeing does not close this when draft proposal overlaps the output copy, and we have a fix for it (see *Upstream status*). We have not proven that this is what hit us.
- Mitigation: `--max-num-inflight-kv-loads 2`. None since, in about 5,700 requests. At one crash in about 8,600 requests, that is weak evidence.
- A note on evidence: we first matched our crash to that issue by its ESR register values. On 11-27, test runs without any KV offloading (on a nightly missing #66277) crashed on this rig with the same last three ESR words and a different first word. So on this driver those values do not identify a fault, and we no longer use them.

**2. GPU micro-controller halt, 2026-11-26 17:00 UTC.** Xid 62 on one GPU, then Xid 154 (recovery action: function-level reset) and Xid 45. The host was rebooted at 17:08. Only that GPU reported it, and it is the same GPU that logged an Xid 31 on 11-21. We treat it as a hardware problem to watch, not a software one.

## What we got wrong on 11-21

- *"Draft LM head FP8: no SM120 kernel, won't start."* The real reason is narrower: with `--linear-backend b12x`, the only FP8 candidate is b12x's tensor-scaled kernel, which needs static per-tensor activation scales, while the FP8 draft head quantizes activations per token. With automatic selection for FP8 (`--kernel-config '{"linear_backend_per_quant": {"fp8_w8a8": "auto"}}'`) the head gets CUTLASS FP8, and that kernel is correct on SM120 at this head's shapes in our unit tests. On a newer nightly with a fix for this (our upstream patch) and #66277, the FP8 head serves at 307 tok/s single stream with acceptance length 2.74, against 305 tok/s and 2.82 for the NVFP4 head on the same image. That is no reason to switch, so we stay on NVFP4.
- The page said three unmerged PRs; it is four (#66277 and the three-PR #68472–#68474 stack).
- Batch-sharded sampling: −2.8% single / +4.8% 8-way on its own, and +0.9% 8-way once the NVFP4 draft head was in. Still not used.
- The draft-head gain (+1.2% single, +2.4% 8-way) is relative to the average of the two u6 runs (373 / 1,343).

## The YaRN pitfall

The model's config is composite: the language-model fields live on `text_config`. `--hf-overrides '{"rope_parameters": {…}}'` starts without complaint and is silently ignored, so the model runs with plain RoPE. Our needle tests at 275K and 483K still passed, so nothing looked wrong for days. The working form is `{"text_config": {"rope_parameters": {…}}}`. We have a small upstream patch that warns about this.

## Tonight's re-verification (2026-11-27)

We stopped production for the night and ran the recipe again in a fresh container, on the same image, patches and checkpoint.

| Check | Result |
|---|---|
| Single stream (two runs) | 376.6 / 383.5 tok/s, MTP acceptance length 2.77 / 2.80 |
| 8 concurrent (two runs) | 1,368 / 1,395 tok/s |
| Cold 60K prompt, TTFT | 4.59–4.61 s |
| 52,800-token prefix: full prefill / GPU prefix hit / CPU-tier hit | 4.28 s / 2.5 s / 0.46 s (the CPU hit was served from the CPU tier after the prefix had been evicted from the GPU) |
| Vision, math, tool call | all correct |
| Needle retrieval at 220K, 330K, 460K tokens, 3 depths each | 9/9 |

Speed matches 11-21 (379 / 1,375 / 4.65 s) within noise.

**Two candidate changes, tested alternately against the recipe:**

- The load-ordering fix for the CPU tier (our upstream patch for vllm#59768): single stream 381.4 / 378.0, 8-way 1,414 / 1,400 tok/s, TTFT unchanged. There is no measurable cost, which makes it a candidate for production in place of the inflight-load cap.
- vllm#62409, which sizes the M-RoPE cache for the served window. Without it, positions past 262,144 on our setup fall outside the cos/sin cache (only half of the 524K window is covered). We could not see a quality effect. Needle retrieval passes 9/9 with and without the fix. A position-sensitive test (put 8 marked events in a 460K-token prompt, ask for their order) is exactly right on both builds, also when every event sits past position 280K. The model is unusually tolerant: only 12 of 48 layers use rope, on a quarter of each head's dimensions. The fix costs nothing measurable, which makes it a candidate anyway: reading past the end of a buffer is not something to leave in.

**#66277 is still needed on the newest nightly.** On 5aea305 (2026-11-26) with `--linear-backend b12x` and MTP, the server crashes on its first request. The same command with #66277's two files added serves normally. The `… was not prepared before its first use` log lines are not a sign of this: the nightly logs the same number of them with and without #66277.

## Upstream status

| Item | State |
|---|---|
| #66277 (b12x kernels after CUDA-graph capture) | open; in service since 11-21 |
| #68472–#68474 (phase-split MXFP8 activations) | open; in service since 11-21 |
| `expandable_segments` with `SimpleCPUOffloadConnector` (vllm#42405) | narrower patch prepared |
| SimpleCPUOffload load ordering (vllm#59768) | fix prepared and tested |
| NVFP4 shape checks with `--linear-backend b12x` | fix prepared and tested |
| Clearer NVFP4 alignment error for TP-sharded vision encoders | fix prepared and tested |
| Warning for top-level `hf_overrides` on composite configs | fix prepared and tested |
| #62409 (M-RoPE cache sized for the served window) | open; tested on 11-27, no measurable effect on this model, not in service |

## Risks we are carrying

- The load-ordering race is mitigated, not fixed, in production.
- One GPU has now logged both an Xid 31 and an Xid 62.
- Four unmerged PRs are mounted over the image. Upgrading the image means rebuilding them (`../fast-2026-11/patches/build_patches.sh`).
