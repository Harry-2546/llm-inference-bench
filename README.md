# llm-inference-bench

Reproducible benchmark harnesses and measurement discipline for multi-GPU LLM serving — developed on a 4×RTX 5090 rig (PEX88096 switch, vLLM TP4 (+EP on r10), Qwen3.8-Flash-Next NVFP4 / FP4-Local, MTP speculative decoding; see companion repos [`qwen3.8-flash-next-rtx5090-vllm`](https://github.com/Harry-2546/qwen3.8-flash-next-rtx5090-vllm) for the serving recipe and [`rtx-5090-p2p-pex88096-consumer-platform`](https://github.com/Harry-2546/rtx-5090-p2p-pex88096-consumer-platform) for the hardware).

These are the tools behind every performance number I publish. The point of this repo is less the scripts and more the **rules they enforce**.

## Methodology rules (learned the hard way)

1. **Compare step rates, not tok/s, across engines/configs.** `tok/s = steps/s × (1 + draft × accept)` — acceptance rate is output-distribution-dependent and not comparable.
2. **Same tokenizer, same prompt text, temperature stated.** Prompt-token counts must match across engines before any ratio is meaningful.
3. **Exclude the first run.** Cold-start effects (autotune, expert-cache warm-up) silently reverse conclusions; one of our published comparisons was an artifact of test order (first-run penalty always landing on the same arm).
4. **Decompose public benchmark scores before quoting them.** A community headline of "549 tok/s" turned out to be ~76% JSON-copy tasks. We report composition.
5. **Pin the noise floor first.** Identical-prompt accept-rate runs spanned 0.45–0.74; anything inside that band is not an effect.
6. **Locked-clock sweeps to attribute bottlenecks**, e.g. step time `T ≈ 19.5/f(GHz) + 1.8 ms` → single-stream decode was ~78% core-frequency-bound; PCIe uplink averaged only ~1.3 GB/s per card.
7. **Measure the noise before using a small threshold.** The same config measured twice gave 8-way results 4% apart; 1% decisions need alternated repeats, not one run per arm.
8. **Don't test a cache tier for exact output equality.** At temperature 0, a full prefill and a GPU prefix hit already differ by a word or two (different kernel paths); judge a CPU-tier hit against that baseline difference.
9. **Agent-workload acceptance needs big samples or picked calls.** With sampling on, one call accepts 0.5–2.8 tokens per step at random, and seeds don't make outputs repeat. A 15-call mini (cv about 9%) once pointed the wrong way on the MTP draft count. 120-call single-stream rounds repeat within 0.2%. A 24-call set of calls that always hit their output cap gets to about 3% in 5 minutes. Pair A/B runs by request.
10. **Compare a number only with one from the same script.** Our replay step time and our concurrency probe at one request differ by about 2.5% on the same build (12-21: 4.64 vs 4.53 ms). A before-and-after that takes the old number from one and the new number from the other is not a measurement. Each table below names its script.

## Contents

| Path | What |
|---|---|
| `pc2/bench/bench.py`, `ab.py`, `accept.py` | Throughput / A-B config comparison / speculative-decoding acceptance harnesses (OpenAI-compatible API) |
| `pc2/bench/coresweep.*`, `conc_strata.py`, `bench_strata_r10.py` | Clock-locked bottleneck sweeps; concurrency curves; cross-engine (Strata vs vLLM) comparisons |
| `pc2/bench/bt/cfg*.json` | Basalt C++ engine configs (2-GPU partitions) |
| `pc2/bench/*.log` | Raw run logs, untouched (the mess is the evidence) |
| `pc2/scripts/pc2speed` | Live serving dashboard: single/concurrent/prefill/acceptance + 24 h recompute-vs-total-time ratio (prefix-cache thrash visibility) |
| `pc2/prod-2026-12-24/` | **Current production (12-24)**: same-probe speed against 11-21 (fastprobe), replay step time against 12-04, step time at 1–8 requests, where a single-stream step goes, quality gates, and every production change from 12-08 to 12-24 with its measured effect |
| `pc2/recipe-2026-12-23/` | **Latest published patch set**: the 12-23 production build (`prodn101e`) on nightly `c389fd6fa`, as five diffs against the image plus our modules, the D17/D60 CUDA included, with a per-file table and SHA256SUMS. `build_patches.sh` and `serve.sh` in the serving repo build and launch it. The 12-24 changes are not in it yet |
| `pc2/bench-2026-12-04/` | **Decode bottleneck work (12-03/04)**: step-time breakdown, about 30 configs and upstream PRs tested against an agent-workload replay, MTP K=3 vs K=4 (paired), why short benchmarks mislead on acceptance and the 24-call mini2, raw results |
| `pc2/recipe-2026-12-08/` | 12-08 patch set (production 12-08 to 12-09): the 12-04 recipe + FP8 hyper-connection weights and small-linear bf16 GEMV for decode (12-07) + small TP all-gathers and the n-gram embedding all-reduce over FlashInfer PCIe IPC (12-08). Decode step 6.05 → 5.56 ms, diffs and alternated-restart results |
| `pc2/recipe-2026-12-04/` | 12-04 production recipe: nightly `1b7ddf0ef7` + ported patches + SM120 HC small-M dispatch, MTP K=3, launch scripts and diffs |
| `pc2/bench-2026-11-28/` | Speed tests of the 11-28 production config (quick/normal scripts), why the older pages' numbers differ |
| `pc2/nopad-2026-11-28/` | Patch removing the b12x W4A16 MoE padding (160 → 192 per rank): diff, A/B, and the prefill bug in the first version with its fix ([flashinfer#10147](https://github.com/flashinfer-ai/flashinfer/pull/10147)). With the fix and an FC1 N tail ([flashinfer#10148](https://github.com/flashinfer-ai/flashinfer/pull/10148)): +5.1% single, +8.1% 8-way, 4 GB freed per card |
| `pc2/fast-2026-11/` | **FP4-Local speed-up (2026-11-21)**: per-change A/B table, current launch script, reproducible patch build (4 unmerged upstream PRs + a KV-offload fix), probe/offload-check tools, all raw results |
| `pc2/launch-r10.sh` | Earlier NVFP4 launch config on the r10 community image (YaRN 524K corrected, `--max-num-seqs` matched to CUDA-graph capture boundary) |
| `strata/` | Cross-rig comparison records |

## Upstream work from this setup

Bugs and slowdowns we hit while serving this model, sent upstream. Status as of 2026-12-27: 2 FlashInfer PRs, 1 llama.cpp PR, 8 vLLM PRs of ours (6 open, plus #70709, the first version of #74668, and #75337, closed after the cause turned out to be a defective GPU, described below), and one co-authored vLLM PR that was merged.

- [flashinfer#10148](https://github.com/flashinfer-ai/flashinfer/pull/10148): run the W4A16 NVFP4 MoE unpadded when the per-rank intermediate size is 32 mod 64 (160 here instead of 192). Decode +5.1% single, +8.1% 8-way, 4 GB more free memory per card (open)
- [flashinfer#10147](https://github.com/flashinfer-ai/flashinfer/pull/10147): keep the b12x W4A16 activation swizzle inside one row for tile_k = 32 (found with the no-padding patch, open)
- [llama.cpp#35147](https://github.com/ggml-org/llama.cpp/pull/35147): avoid Vulkan device loss on RTX 5090 with BF16 models (coopmat2 matmul with f32 accumulators). The cause is an NVIDIA driver bug we [reported](https://forums.developer.nvidia.com/t/vulkan-621-47-device-lost-local-memory-backing-size-wraps-at-32-bits-above-16448-bytes-thread/393078): the per-thread local-memory backing size wraps at 32 bits above 16,448 bytes, so the large tile, which spills, loses the device. The PR stops using that tile for f32-accumulator matmuls. Public repro on Qwen3-0.6B and Qwen3-1.7B BF16: 15 of 16 runs crashed on master, 0 of 16 with the PR (open)
- [vllm#70698](https://github.com/vllm-project/vllm/pull/70698): allow `expandable_segments` with `SimpleCPUOffloadConnector`. Our fix for a prefill OOM caused by allocator fragmentation, in service since 11-21 (open)
- [vllm#70703](https://github.com/vllm-project/vllm/pull/70703): keep FlashInfer's context-parallel prefill route for GDN when it would be picked. On current main: 3.8% lower time to finish two concurrent cold prefills that share one step (0.795 → 0.765 s). The earlier −3.3% cold 60K TTFT was on an older nightly, where 4096-token steps still reached that route (open)
- [vllm#74668](https://github.com/vllm-project/vllm/pull/74668): per-layer `--linear-backend` patterns, which also fixes the FP8 draft `lm_head` failure of issue [#70671](https://github.com/vllm-project/vllm/issues/70671) (open). It replaces our earlier [vllm#70709](https://github.com/vllm-project/vllm/pull/70709) (closed)
- [vllm#70616](https://github.com/vllm-project/vllm/pull/70616): fall back per layer when a forced `--linear-backend` cannot run an NVFP4 shape (open)
- [vllm#70613](https://github.com/vllm-project/vllm/pull/70613): name the layer in the NVFP4 in-features alignment error, issue [#70607](https://github.com/vllm-project/vllm/issues/70607) (open)
- [vllm#70617](https://github.com/vllm-project/vllm/pull/70617): warn when a top-level `hf_overrides` key only exists in `text_config` (open)
- [vllm#72364](https://github.com/vllm-project/vllm/pull/72364): DFlash/DSpark speculative decoding for Qwen4Exp, which feeds the DFlash drafter the hyper-connection mean it was trained on. Co-authored, merged 12-18
- [vllm#75337](https://github.com/vllm-project/vllm/pull/75337) (closed): under MTP, 24 of 80 replies on main had wrong tokens. We traced them to the b12x MXFP8 A16 GEMM in FlashInfer, where the scale conversion `cvt.rn.bf16x2.ue8m0x2` returned wrong values in two lanes, and sent this workaround. A per-SM test later showed the fault was on one card only: on a single SM, lanes 7 and 23 of every warp got wrong results from the `e2m1x2` and `ue8m0x2` unpack conversions at every clock setting, while the other three cards had 0 errors in 1.78 billion conversions each. So it was a hardware defect, not an SM120 bug. We closed this PR and our flashinfer#11043, and the card was replaced. The new card tests clean.

## Headline results (all reproducible with these scripts)

**Current published build (2026-12-23, `prodn101e` on nightly `c389fd6fa`, MTP K=3, patch set in [`pc2/recipe-2026-12-23/`](pc2/recipe-2026-12-23/), results in [`pc2/prod-2026-12-24/`](pc2/prod-2026-12-24/)). The last row is the 12-24 production build, whose five changes are not in the published set yet:**

| Metric | Value |
|---|---|
| fastprobe single / 8-way (same unmodified script as 11-21, 3 runs each) | **590.2 / 2,254 tok/s** (runs 588.0 / 582.1 / 600.4 and 2,252 / 2,237 / 2,274). 12-22 `prodn83`: 584.5 / 2,156. (11-21: 379.3 / 1,375) |
| fastprobe cold 60K TTFT | 3.78–3.80 s (11-21: 4.65 s) |
| Decode step, mini2 replay (24 agent-shaped calls, single stream) | 4.463–4.488 ms. The 12-04 config on 12-07: 6.049–6.065 ms. 6.05 → 4.47 ms, −26% on the same calls |
| Decode step at 1 / 6 / 8 concurrent requests (c8step, 3 rounds) | 4.37 / 8.06 / 9.15 ms |
| quick.py single / 8-way peak (test container, same config) | 902.8–904.0 / 4,123–4,286 tok/s |
| Quality | GSM8K 96.8, BFCL 94.0 / 96.0, IFEval prompt-strict 85.77, needle 9/9 at 32K / 128K / 460K |
| Reproduced from this repo (12-24 23:32–23:57 UTC: `build_patches.sh` and `serve.sh` as published, fresh compile and tuning caches, same machine after one card was replaced) | fastprobe 591.1 / 2,267 tok/s (single 596.5 / 591.8 / 584.9), cold 60K TTFT 3.80 s, mini2 4.471 ms, c8step 4.376 / 9.09–9.14 ms at 1 / 8 requests, GSM8K 96.8, BFCL 94.5 / 97.0, IFEval prompt-strict 86.14, needle 9/9, no errors in the log |
| 12-24 production `prodn105`, not in the published set yet | fastprobe 610.9 / 2,278 tok/s, mini2 4.386–4.405 ms (6.05 → 4.39, −27%), c8step 4.28–4.30 / 7.97–8.02 / 9.05–9.09 ms, quick.py 921–922 / 4,185–4,256 tok/s, GSM8K 97.2, BFCL 94.5 / 98.0, IFEval 84.47, needle 9/9. Re-measured after replacing one card (12-24 21:51–21:53 UTC): 605.2 / 2,265 tok/s, the same speed within noise |

**2026-12-08 (the 12-04 recipe + decode kernels + PCIe IPC collectives, MTP K=3, recipe and results in [`pc2/recipe-2026-12-08/`](pc2/recipe-2026-12-08/)):**

| Metric | Value |
|---|---|
| Decode step, mini2 replay (alternated restarts) | 5.556 / 5.558 / 5.561 ms (12-07: 5.76–5.78, 12-04 config re-run on 12-07: 6.05–6.07) |
| quick.py single / 8-way peak | 746 / 2,906 tok/s |
| Explanatory text single / 8-way (normal.py) | 499 / 1,824 tok/s |
| Creative story single / 8-way (normal.py) | 409 / 1,610 tok/s |
| Quality | GSM8K 97.2, BFCL 93.0 / 96.0, IFEval prompt-strict 84.7, needle 9/9 at 32K / 128K / 460K |

**2026-12-04 (nightly `1b7ddf0ef7` + ported patches + SM120 HC dispatch, MTP K=3; recipe in [`pc2/recipe-2026-12-04/`](pc2/recipe-2026-12-04/), tests in [`pc2/bench-2026-12-04/`](pc2/bench-2026-12-04/)):**

| Metric | Value |
|---|---|
| Decode step at 2K / 32K / 100K context | 5.91 / 5.96 / 6.09 ms (11-28: 6.83 / 6.89 / 6.99) |
| Agent-workload single-stream decode (120-call rounds, warm) | 369.9 tok/s synthetic shape, 385.4 tok/s real skeletons |
| K=3 vs K=4 on the same image, 240 paired calls | +6.0% (95% CI +2.4% to +10.0%) |
| quick.py single / 8-way peak (structured text, high acceptance) | 681 / 2800 tok/s (K=4: 761 / 3012) |


**2026-11-28 (NVFP4 checkpoint in the FP4-Local format, on upstream vLLM `8586ccb` + 17 patched files, no MoE padding; scripts and config in [`qwen3.8-flash-next-rtx5090-vllm`](https://github.com/Harry-2546/qwen3.8-flash-next-rtx5090-vllm), raw results in [`pc2/bench-2026-11-28/`](pc2/bench-2026-11-28/)):**

Measured with the first no-padding patch, which had a prefill correctness bug fixed on 11-29 (see [`pc2/nopad-2026-11-28/`](pc2/nopad-2026-11-28/)). Speed with the fix is within noise of these numbers.

| Metric | Single stream | 8-way |
|---|---|---|
| Explanatory text (TCP prompt, temperature 0.6) | 429 tok/s | 1,721 tok/s |
| Creative story (temperature 0.6) | 333 tok/s | 1,521 tok/s |
| Structured JSON (temperature 0, best case) | 627 tok/s | 2,736 tok/s |
| Cold 16K prefill / cold 60K first token | 13,860 tok/s / 4.41 s | |

**2026-11-21 (FP4-Local on upstream vLLM `8586ccb` + patches, padded MoE; details in [`pc2/fast-2026-11/`](pc2/fast-2026-11/)):**

| Metric | Value |
|---|---|
| Decode, single stream (think off) | 379 tok/s (+11.6% vs our NVFP4 baseline of 340) |
| Aggregate, 8-way | 1,375 tok/s (+3.6% vs 1,327) |
| Cold 60K-token prompt TTFT | 4.65 s (−32% from a 4096-token prefill chunk) |
| GSM8K 250 / GPQA 198 | 96.8% / 92.42% |
| CPU KV tier (56 GB) hit | 52,800-token prefix: TTFT 4.3 s → 0.45–1.9 s |

**2026-11-06 (first upstream-nightly launch `h01` vs the r10 community image, full agent-workload replay):**

The replay is a trace built from the statistics of 5,130 real agent requests (11-01 to 11-05): prompt lengths (20K–500K tokens, median about 157K), per-turn growth, tool gaps and concurrency. Its prompts are not copied from those requests, and every engine got byte-identical prompts. In the same logs one request was in flight 85.5% of the time, two 6.8%, three 3.6%, four or more 4.0%. Six phases, from a growing main session to three overlapping 330K–410K-token sessions.

| Metric | r10 (vLLM nightly `eed1f3d0` + the community patches, TP4 + EP) | h01 (vLLM nightly `a2bcb56`, b12x, pure TP4, FlashInfer PCIe IPC all-reduce, 32 GB CPU KV tier, MTP 3 probabilistic) |
|---|---|---|
| Request latency, weighted by real traffic (mean TTFT + 1,070 tokens / median decode, 85% single session, 14% two streams, 1% three long sessions) | 6.00 s | **4.39 s (−27%)** |
| Three overlapping long sessions, whole phase | 526 s | **159 s** |

The baseline here is the community image, not stock vLLM. On the same day, stock vLLM v0.32 with the NVFP4 checkpoint decoded 22% slower than r10 on the main-session phase (232 vs 298 tok/s), and caught up once FlashInfer's PCIe IPC all-reduce was turned on (303 tok/s, +31%). Upstream disables its custom all-reduce on more than two PCIe-only GPUs.

**Earlier (r10 community image, NVFP4):**

| Metric | Value |
|---|---|
| Step rate | 112.3 idle → 116.1 with a +2000 MHz memory clock offset (recipe's published baseline 106) |
| Decode, single stream (temp 0 + thinking) | 292 code / 256 prose / 265 zh tok/s |
| Aggregate, 8-way | ~1,200 tok/s |
| Prefill | ~12.5 K tok/s |
| `--max-num-seqs` fix | 16-way: 552 → 1,136 tok/s by capping concurrency at 8. CUDA graphs covered only 32 tokens (8 requests × 4), so requests 9–16 ran outside them |
| vLLM vs C++ engine | 1.5× single-stream gap lives in per-step latency (5.9 vs 9.1 ms), not acceptance rate |

