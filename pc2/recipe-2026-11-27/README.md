# Serving recipe and production record (2026-11-27)

Follow-up to [`../fast-2026-11/`](../fast-2026-11/) (the 2026-11-21 speed run). This page covers what has been in service since then: the recipe as it runs today, about 15,400 production requests, two incidents, what we changed, a night of re-verification on the same rig, the changes that followed, and a test of the newest nightly.

Rig: 4× RTX 5090 32 GB (SM120) behind a PCIe Gen4 switch, no NVLink, driver 610.57.04, 128 GB host RAM. Model: a Qwen3.8-Flash-Next NVFP4 checkpoint in the FP4-Local format (the 11-21 speed run used NVIDIA's FP4-Local itself), with the vision tower swapped back to BF16 (see `../fast-2026-11/tools/mk_bf16vis.py`).

## The recipe

[`../fast-2026-11/launch.sh`](../fast-2026-11/launch.sh) is the exact serving command up to 11-26. Since 11-27, production also mounts the two files described in *Changes on 11-27* and drops `--max-num-inflight-kv-loads 2`. In short:

| Part | Setting |
|---|---|
| Image | upstream vLLM nightly `8586ccb`, unmodified, with 15 patched files mounted read-only (13 until 2026-11-27) |
| Patches | #66277 (b12x kernels survive CUDA-graph capture), the #68472–#68474 stack (phase-split MXFP8 activations), and a local `expandable_segments` exemption for `SimpleCPUOffloadConnector` (upstream: vllm#42405) |
| Parallelism | TP4, `--async-scheduling`, `--max-num-seqs 8` |
| Kernels | `--moe-backend b12x --linear-backend b12x`, MXFP8 activations in both phases |
| Speculative decoding | MTP, 3 draft tokens, probabilistic draft sampling, NVFP4 draft lm_head |
| Context | 524,288 tokens: YaRN ×2 through `--hf-overrides '{"text_config": {"rope_parameters": …}}'` (the nested form matters, see below) |
| KV cache | fp8, `--kv-cache-memory 4.8e9` (594K tokens), prefix caching, 56 GB CPU tier (`--kv-offloading-backend native --kv-offloading-size 56`) |
| Memory | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the n-gram embedding lives in pinned host RAM (`--engram-config '{"cpu_offload": true}'`) |
| CUDA graphs | `FULL_DECODE_ONLY`, capture sizes `[4, 8, 12, 16, 24, 32]` |
| Prefill | `--max-num-batched-tokens 4096` |
| **Changes since 11-21** | 11-25: `--max-num-inflight-kv-loads 2` (see incident 1). 11-27: the cap replaced by our load-ordering fix for the CPU tier, and vllm#62409 added (see *Changes on 11-27*) |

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

- *"Draft LM head FP8: no SM120 kernel, won't start."* The real reason is narrower: with `--linear-backend b12x`, the only FP8 candidate is b12x's tensor-scaled kernel, which needs static per-tensor activation scales, while the FP8 draft head quantizes activations per token. With automatic selection for FP8 (`--kernel-config '{"linear_backend_per_quant": {"fp8_w8a8": "auto"}}'`) the head gets CUTLASS FP8, and that kernel is correct on SM120 at this head's shapes in our unit tests. On a newer nightly with our fix for this ([vllm#70709](https://github.com/vllm-project/vllm/pull/70709), for issue [#70671](https://github.com/vllm-project/vllm/issues/70671)) and #66277, the FP8 head serves at 307 tok/s single stream with acceptance length 2.74, against 305 tok/s and 2.82 for the NVFP4 head on the same image. That is no reason to switch, so we stay on NVFP4.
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

**Two candidate changes, tested alternately against the recipe** (both went into production the same day, see below):

- The load-ordering fix for the CPU tier (our upstream patch for vllm#59768): single stream 381.4 / 378.0, 8-way 1,414 / 1,400 tok/s, TTFT unchanged. There is no measurable cost. Over 25 trials per build, output after a CPU-tier hit matches the GPU-hit output exactly in about a third of the trials on both builds (MTP with probabilistic draft sampling makes exact equality unstable here), and every answer is correct.
- vllm#62409, which sizes the M-RoPE cache for the served window. **Correction (11-28):** we first wrote that without it, positions past 262,144 fall outside the cos/sin cache. That is wrong for this model. With YaRN, the cache is built with `max_position_embeddings × factor` rows, so it already has 524,288 rows and covers the whole 524K window. With #62409 the cache becomes max(262,144, 524,288) × 2 = 1,048,576 rows, twice what is needed (about 64 MiB more). This is why we saw no quality difference: needle retrieval passes 9/9 on both builds, and a position-sensitive test (8 marked events in a 460K-token prompt, asked for their order) is exactly right on both, also with every event past position 280K. #62409 brings no benefit on this setup. It was dropped from production on 11-29.

**#66277 is still needed on the newest nightly.** On 5aea305 (2026-11-26) with `--linear-backend b12x` and MTP, the server crashes on its first request. The same command with #66277's two files added serves normally. The `… was not prepared before its first use` log lines are not a sign of this: the nightly logs the same number of them with and without #66277.

## Changes on 11-27

Production now runs both candidates on the same image: the load-ordering fix (`simple_kv_offload/worker.py`) and #62409 (`rotary_embedding/mrope.py`), with `--max-num-inflight-kv-loads 2` removed. Everything else is unchanged. Checks on the new container before it took traffic:

| Check | Result |
|---|---|
| Single stream (three runs, alternated with the test below) | 376.5 / 375.3 / 374.1 tok/s |
| 8 concurrent | 1,391 / 1,361 / 1,382 tok/s |
| Cold 60K prompt, TTFT | 4.59–4.62 s |
| 52,800-token prefix as a CPU-tier hit (3 prompts) | 0.40–0.52 s, all three answers correct |
| Needle retrieval at 220K, 330K, 460K tokens, 3 depths each | 9/9 |
| Vision, math, tool call | all correct |

## Newest nightly (`de7cf7f`, 2026-11-27)

`de7cf7f` is 475 commits past `8586ccb`. None of the PRs we mount has been merged. All 15 patched files apply to it with a clean three-way merge (11 are unchanged upstream, 4 merge without conflicts). `VLLM_DISABLE_EAGLE_BLOCK_DROP` is gone: upstream removed EAGLE block dropping in vllm#66234 and defaults to lookahead hashes. The same serving command starts in about 5 minutes with the same 594K-token KV cache. Runs alternated with the current production container:

| | single stream, tok/s | 8 concurrent, tok/s | cold 60K TTFT |
|---|---|---|---|
| `8586ccb` (3 runs) | 375.3 (374.1–376.5) | 1,378 (1,361–1,391) | 4.61 s (4.59–4.62) |
| `de7cf7f` (2 runs) | 370.3 (365.2, 375.4) | 1,388 (1,379, 1,396) | 4.78 s (4.74–4.85) |

Correctness is the same (needle 9/9, CPU-tier hits correct, vision, math and tool calls correct). Decode is within run-to-run noise: one single-stream run on `de7cf7f` dipped to 354.6, the others match. Cold prefill is 3.7% slower, and all four `de7cf7f` TTFTs are above all six `8586ccb` ones, so we take that as real. The Qwen4Exp QSA speed-ups in this range (vllm#70187, #69735) are gated to SM100-family GPUs and do not apply on RTX 5090. We have not yet found which change slows prefill here; the new GDN prefill kernels (vllm#69135, #69401) are the first suspects. We stay on `8586ccb` for now.

## Upstream status

| Item | State |
|---|---|
| #66277 (b12x kernels after CUDA-graph capture) | open; in service since 11-21 |
| #68472–#68474 (phase-split MXFP8 activations) | open; in service since 11-21 |
| `expandable_segments` with `SimpleCPUOffloadConnector` (vllm#42405) | our PR [vllm#70698](https://github.com/vllm-project/vllm/pull/70698), open since 11-29. In service as a local patch since 11-21 |
| SimpleCPUOffload load ordering (vllm#59768) | fix prepared and tested; in service since 11-27 |
| NVFP4 shape checks with `--linear-backend b12x` | our PR [vllm#70616](https://github.com/vllm-project/vllm/pull/70616), open since 11-29 |
| Clearer NVFP4 alignment error for TP-sharded vision encoders | our PR [vllm#70613](https://github.com/vllm-project/vllm/pull/70613) (issue [#70607](https://github.com/vllm-project/vllm/issues/70607)), open since 11-29 |
| Warning for top-level `hf_overrides` on composite configs | our PR [vllm#70617](https://github.com/vllm-project/vllm/pull/70617), open since 11-29 |
| FP8 draft `lm_head` with `--linear-backend b12x` | issue [#70671](https://github.com/vllm-project/vllm/issues/70671), our PR [vllm#70709](https://github.com/vllm-project/vllm/pull/70709), open since 11-29. Production keeps the NVFP4 head |
| #62409 (M-RoPE cache sized for the served window) | open. In service from 11-27. Correction (11-28): not needed with YaRN (the cache already covers 524K) and it doubles the cache. Dropped from production on 11-29 |

## Risks we are carrying

- The load-ordering fix replaced the inflight-load cap on 11-27. It is tested by a unit test against real DMA, but the production crash was never reproduced, so we cannot show it is gone. Time in service will tell.
- One GPU has now logged both an Xid 31 and an Xid 62.
- Five unmerged PRs and two local patches are mounted over the image. Upgrading the image means rebuilding them (`../fast-2026-11/patches/build_patches.sh`, then a three-way merge for the newer files); the newest nightly also prefills 3.7% slower here.
