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

## Contents

| Path | What |
|---|---|
| `pc2/bench/bench.py`, `ab.py`, `accept.py` | Throughput / A-B config comparison / speculative-decoding acceptance harnesses (OpenAI-compatible API) |
| `pc2/bench/coresweep.*`, `conc_strata.py`, `bench_strata_r10.py` | Clock-locked bottleneck sweeps; concurrency curves; cross-engine (Strata vs vLLM) comparisons |
| `pc2/bench/bt/cfg*.json` | Basalt C++ engine configs (2-GPU partitions) |
| `pc2/bench/*.log` | Raw run logs, untouched (the mess is the evidence) |
| `pc2/scripts/pc2speed` | Live serving dashboard: single/concurrent/prefill/acceptance + 24 h recompute-vs-total-time ratio (prefix-cache thrash visibility) |
| `pc2/bench-2026-12-04/` | **Decode bottleneck work (12-03/04)**: step-time breakdown, about 30 configs and upstream PRs tested against an agent-workload replay, MTP K=3 vs K=4 (paired), why short benchmarks mislead on acceptance and the 24-call mini2, raw results |
| `pc2/recipe-2026-12-08/` | **Current production recipe**: the 12-04 recipe + FP8 hyper-connection weights and small-linear bf16 GEMV for decode (12-07) + small TP all-gathers and the n-gram embedding all-reduce over FlashInfer PCIe IPC (12-08). Decode step 6.05 → 5.56 ms, diffs and alternated-restart results |
| `pc2/recipe-2026-12-04/` | 12-04 production recipe: nightly `1b7ddf0ef7` + ported patches + SM120 HC small-M dispatch, MTP K=3, launch scripts and diffs |
| `pc2/bench-2026-11-28/` | Speed tests of the 11-28 production config (quick/normal scripts), why the older pages' numbers differ |
| `pc2/nopad-2026-11-28/` | Patch removing the b12x W4A16 MoE padding (160 → 192 per rank): diff, A/B, and the prefill bug in the first version with its fix ([flashinfer#10147](https://github.com/flashinfer-ai/flashinfer/pull/10147)). With the fix and an FC1 N tail: +5.1% single, +8.1% 8-way, 4 GB freed per card |
| `pc2/fast-2026-11/` | **FP4-Local speed-up (2026-11-21)**: per-change A/B table, current launch script, reproducible patch build (4 unmerged upstream PRs + a KV-offload fix), probe/offload-check tools, all raw results |
| `pc2/launch-r10.sh` | Earlier NVFP4 launch config on the r10 community image (YaRN 524K corrected, `--max-num-seqs` matched to CUDA-graph capture boundary) |
| `strata/` | Cross-rig comparison records |

## Upstream work from this setup

Bugs and slowdowns we hit while serving this model, sent upstream (all open as of 2026-11-29):

- [vllm#70698](https://github.com/vllm-project/vllm/pull/70698): allow `expandable_segments` with `SimpleCPUOffloadConnector` (our OOM fix, in service since 11-21)
- [vllm#70703](https://github.com/vllm-project/vllm/pull/70703): keep FlashInfer's CP prefill route for GDN (cold 60K TTFT -3.3% on 4x RTX 5090)
- [vllm#70709](https://github.com/vllm-project/vllm/pull/70709): fall back from a forced `--linear-backend` for the FP8 draft `lm_head` (issue [#70671](https://github.com/vllm-project/vllm/issues/70671))
- [vllm#70616](https://github.com/vllm-project/vllm/pull/70616): fall back per layer when a forced `--linear-backend` cannot run an NVFP4 shape
- [vllm#70613](https://github.com/vllm-project/vllm/pull/70613): name the layer in the NVFP4 in-features alignment error (issue [#70607](https://github.com/vllm-project/vllm/issues/70607))
- [vllm#70617](https://github.com/vllm-project/vllm/pull/70617): warn when a top-level `hf_overrides` key only exists in `text_config`
- [flashinfer#10147](https://github.com/flashinfer-ai/flashinfer/pull/10147): keep the b12x W4A16 activation swizzle inside one row for tile_k = 32 (found with the no-padding patch)

## Headline results (all reproducible with these scripts)

**Current (2026-12-08, the 12-04 recipe + decode kernels + PCIe IPC collectives, MTP K=3, recipe and results in [`pc2/recipe-2026-12-08/`](pc2/recipe-2026-12-08/)):**

| Metric | Value |
|---|---|
| Decode step at 2K context (alternated restarts) | 5.556 / 5.558 / 5.561 ms (12-07: 5.76–5.78, 12-04 config re-run on 12-07: 6.05–6.07) |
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

**Earlier (r10 community image, NVFP4):**

| Metric | Value |
|---|---|
| Step rate | 112.3 idle → 116.1 with VRAM +4000 offset (recipe's published baseline 106) |
| Decode, single stream (temp 0 + thinking) | 292 code / 256 prose / 265 zh tok/s |
| Aggregate, 8-way | ~1,200 tok/s |
| Prefill | ~12.5 K tok/s |
| `--max-num-seqs` fix | 16-way: 552 → 1,136 tok/s (CUDA-graph capture boundary) |
| vLLM vs C++ engine | 1.5× single-stream gap lives in per-step latency (5.9 vs 9.1 ms), not acceptance rate |

