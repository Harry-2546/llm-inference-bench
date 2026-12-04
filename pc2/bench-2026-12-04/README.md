# Decode bottleneck work, 2026-12-03 to 12-04

Two days of single-stream decode work on the 4×RTX 5090 rig (TP4, Qwen3.8-Flash-Next NVFP4 checkpoint, MTP speculative decoding, vLLM). We tested about 30 configurations against an agent workload replay. All times are US Eastern.

**Outcome:**
- Production moved from the 11-28 config (vLLM `8586ccb`, MTP K=4) to the 12-02 nightly `1b7ddf0ef7`, our ported patches, a one-line-scope HC kernel dispatch change for SM120, and MTP K=3.
- Per decode step this is −4.6% at the same K. With K=3, agent-workload decode is about +6% faster again (paired, 95% CI [+2.4%, +10.0%]).
- Recipe: [`../recipe-2026-12-04/`](../recipe-2026-12-04/).

## How we measure

All test servers run on a second port (:8037) that the live agent does not know. Every replay round checks the engine's request counters before and after, and drops itself if it saw a request it did not send (the "traffic guard"). Worker threads are pinned before each run (`scripts/pc2/pinwatch8037.sh`).

| Tool | What it measures | Noise (same config, repeated) |
|---|---|---|
| `stepprobe.py` | Decode step time at fixed contexts 2K / 32K / 100K, fixed 384-token output | about 0.5% |
| `accrun.sh` | 40 agent-shaped calls (replay B1-warm + A1-warm, n=20 each): pooled step ms, acceptance per step, per-position acceptance from `/metrics` | acceptance cv about 10%, so only differences above about 10% show |
| old mini (`runmini8037.sh`) | quick.py + 15 agent calls, about 3 min | step 0.3%, pooled tok/s cv 8.7% |
| **mini2** (`mini2.sh`, new) | quick.py + 24 picked agent calls, about 5 min | **step 0.1%, pooled tok/s cv 3.2%, per-request mean cv 2.4%** |
| formal (`hermes-replay/run-formal-20261202-p8037.sh`) | quick + 5 rounds × 120 calls (warm, cold, 2 and 3 streams, real skeletons), about 1 h 47 min | single-stream rounds repeat within 0.2% (369.3 vs 369.9 on two days) |
| `scripts/pc2/gate.sh` | Quality: GSM8K 250, wikitext perplexity (256 × 100), needle at 32K and 128K × 3 depths | — |

**decode tok/s = (1 + accepted per step) / step time.** Step time is stable. Acceptance is what makes agent-workload numbers noisy: the same prompt sampled twice can accept 0.6 or 2.5 tokens per step.

### Why the old mini was noisy, and mini2

We tried four fixes on the same running server (3 runs each):

| Method | step cv | acceptance cv | pooled cv | per-request mean cv |
|---|---|---|---|---|
| old mini | 0.3% | 14.0% | 8.7% | 5.2% |
| per-request seed (`BENCH_REQ_SEED=1`) | 0.8% | 19.7% | 11.3% | 2.5% |
| force every call to its output cap (`BENCH_FIXED_OUT=1`, `min_tokens`) | 0.4% | 11.9% | 7.5% | 5.6% |
| greedy (`BENCH_TEMP=0`) | 0.9% | 6.4% | 3.7% | 4.1% |
| 10 calls per round (`MINI_N=10`) | 0.4% | 10.2% | 5.6% | 6.1% |

- A seed does not make outputs repeat. Every prompt carries a cache-busting nonce, so the logits differ slightly and the sample path diverges.
- Forcing the cap or greedy decoding inflates acceptance to 2.0 or 2.5, far from real traffic. We don't use either.
- One or two calls per round stop naturally at a random length and can hold 40% of all steps. Doubling n does not fix that.
- **mini2 picks the calls that behave:** 12 B1-warm and 12 A1-warm calls from the formal set that hit their output cap in every run, have a cap between 230 and 1500 tokens, and had steady acceptance across runs. The list is `scripts/mini2_pick-20261204.json`, run with the replay's new `--pick`, with the same prompts as the formal run.
- mini2 leans toward low-acceptance content (about 0.8–1.0). It is the right tool for kernel and image changes. For K or draft-method changes, run mini2 three times per arm and pair by request (`c1cmp.py`), then confirm with formal-size single-stream rounds (`c1pair.sh`).

## Where a decode step goes (K=4, rank 0, before the changes)

| Kernel class | Calls per step | Time per step | Note |
|---|---|---|---|
| Dense MXFP8 GEMM (b12x) | 228 | 1,526 µs | about 0.50 TB/s, 28% of peak. Per-rank shapes are too small for split-K, so grids use 1–33 CTAs of 170 SMs |
| MXFP8 activation quant before each GEMM | 228 | 195 µs | |
| W4A16 MoE (b12x) | 48 | 1,069 µs | about 1.2 TB/s, already efficient |
| Hyper-connection chain (down+SiLU, up, combine-norm, gate-mix) | about 385 | about 1,710 µs | bf16 weights replicated on every rank (not TP-sharded) |
| NCCL all-reduce + PCIe IPC all-reduce | 97 | 1,275 µs | |
| GDN recurrence | 36 | 199 µs | |
| Sparse attention (12 layers) | — | about 171 µs | short-context trace |

The main stream is busy 4,746 µs per step with only 226 µs of gaps, so launch overhead is not the bottleneck. Small kernels running below bandwidth are.

## Results

Baseline (old production, K=4): stepprobe 6.83 / 6.89 / 6.99 ms.

| Change | stepprobe 2K / 32K / 100K (ms) | Verdict |
|---|---|---|
| NVIDIA IRQs moved to housekeeping CPUs; swap worker main-thread cores | ±0.2% | no effect |
| `B12X_AUTOTUNE_EXHAUSTIVE=1` | — | does not apply on vLLM's warm-heuristic path |
| Unquantized decode activations (`phase.decode`) | ±0.1% | no effect |
| **New nightly `1b7ddf0ef7` + ported patches** (v4new) | 6.672 / 6.735 / 6.831 | −2.3%, quality same |
| **+ HC small-M kernel on SM120** (v4newhc, [`patches/hc120.diff`](patches/hc120.diff)) | **6.512 / 6.570 / 6.677** | −2.2% more, −4.6% total. Quality GSM8K 97.6, ppl 5.4115, needle 6/6 |
| HC small-M limit 32 instead of 16 | 6.505 / 6.572 / 6.678 | no change |
| Dense GEMM tile / split-K overrides chosen by microbenchmark | +1.1% to +1.5% | slower in the engine, though −3% in isolation (PDL overlap changes) |
| lm_head online FP8 (#70214) | — | cannot combine with the linear phase plan, and the phase plan is worth 3.6% |
| Adaptive verification (#71326) | step −0.5% | harmful: acceptance fell to 0.23, quick single −42% |
| Mixed-batch scheduling (#71075) | same | no decode change |
| SchedulerOutput packing (#54406) | same | no change, the CPU work already overlaps the GPU |
| shm_broadcast wake fix (#68441) / adaptive spin (#68445), spinloop built from the PR | same | no change at c1 |
| Sparse draft top-k 64 (#69276, plus a `get_top_k_tokens` for the MTP head, [`patches/mtp_topk.diff`](patches/mtp_topk.diff)) | +1.8% | acceptance maybe +10% but within noise. K=3 ABAB: −1% to +3% net. Not used |
| Greedy draft selection | same | acceptance halved (0.66), not used |
| Block verification | same | not measurable at n=20 |
| No prefix caching / no KV offload (baselines for ReplaySSM) | +0.3% / +1.2% | — |
| ReplaySSM (#69775), needs two local fixes ([`patches/rssm_mtp.diff`](patches/rssm_mtp.diff), [`patches/rssm_mu.diff`](patches/rssm_mu.diff)) | +3.5% vs its baseline | slower: it forces the Triton GDN spec-decode path |
| DFlash2 drafter (#66787 + #70653) | +5% | acceptance about 0.08, not usable yet. Cause not settled |
| **MTP K=3** (new image + HC) | **5.905 / 5.958 / 6.088** | −9.3% per step, fewer accepted tokens. See below |

### K=3 vs K=4 (new image + HC patch)

| | B1 step / acc / pooled tok/s | A1 step / acc / pooled tok/s |
|---|---|---|
| K=4 (formal, 12-04 03:54) | 6.714 / 1.427 / 361.5 | 6.585 / 1.481 / 376.8 |
| K=3 (formal-size, 12-04 07:03) | 6.091 / 1.253 / 369.9 | 5.992 / 1.309 / 385.4 |

- 240 request pairs (same prompts): K=3 / K=4 geometric-mean ratio **1.060, 95% bootstrap CI [1.024, 1.100]**.
- Same-config control (K=3 B1 on two days): 1.012, CI [0.973, 1.050].
- mini2 × 3 per arm, paired: 1.096, CI [1.043, 1.153]. Same direction, larger because the picked calls are low-acceptance.
- quick.py, a high-acceptance structured benchmark, goes the other way: K=3 is 10% lower single-stream (681 vs 761) and 5% lower 8-way. The real workload is agent traffic, so production uses K=3.
- An earlier n=5 mini pointed to K=4. That was noise, and it is the reason mini2 exists.

### Formal baseline, new image + HC patch, K=4 (12-04)

| Round | n | per-stream decode pooled / per-request mean (tok/s) | TTFT p50 / p90 |
|---|---|---|---|
| quick | 21 | single peak 761.3, 8-way 3012, 16K prefill 14292 | — |
| B1 warm, 1 stream | 120 | 361.4 / 350.2 | 0.44 / 0.79 s |
| B2 cold, 1 stream | 120 | 343.2 / 341.7 | 6.92 / 16.39 s |
| B3 warm, 2 streams | 120 | 283.8 / 261.0 | 0.56 / 1.11 s |
| B4 warm, 3 streams | 120 | 258.4 / 224.0 | 0.81 / 1.47 s |
| A1 warm, real skeletons | 120 | 376.8 / 364.2 | 0.27 / 0.59 s |

## Upstream candidates (not sent yet)

1. **SM120 HC small-M dispatch:** `hc_up_gate_mix_small_m_supported` accepts SM80+, but the call site only enables SM90 and SM100. The kernel uses only `mma.sync` bf16, `cp.async` and PDL. Upstream `test_hc_ops.py` small-M cases (M = 1, 9, 17, 32, 64, two shapes) pass on SM120. Kernel error at every M is at or below the default path (`scripts/pc2/hc_small_m_test.py`). The env knob in our diff is for testing only.
2. **ReplaySSM on Qwen4-Exp with MTP** fails to start in two places: the MTP draft config is checked for `supports_replayssm`, and the PLE layers (`MambaBase`, no tracker) trip a global "mixed layers" check. A per-group check works and keeps acceptance unchanged.

## Files

- `scripts/`: probes and wrappers (`stepprobe.py`, `accrun.sh`, `mstat.py`, `c1cmp.py`, `c1pair.sh`, `mini2.sh`, `swapto.sh`, `sanity.py`). `${PC2:-user@pc2}` and `${HERMES_BENCH}` stand in for the server and the replay directory.
- `scripts/hermes-replay/`: the agent-workload replay with this round's opt-in switches (`--pick`, `BENCH_REQ_SEED`, `BENCH_FIXED_OUT`, `BENCH_TEMP`, `MINI_N`). With none of them set, it behaves exactly as before. The workload profile and skeleton files stay private.
- `scripts/pc2/`: quality gate, pin watcher for the test port, variant generator, HC kernel accuracy test.
- `patches/`: local patches used in the tests.
- `results/`: raw per-call records (`raw.jsonl`, numbers only) and reports for the formal runs, the K=3 paired run, all mini and mini2 runs and the accruns.
