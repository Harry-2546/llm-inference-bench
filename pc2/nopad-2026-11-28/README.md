# No padding in the b12x W4A16 MoE path (2026-11-27/28)

Qwen3.8-Flash-Next has a MoE intermediate size of 640, so each of 4 tensor-parallel ranks holds 160. vLLM's `_pad_gated_weights` (`quantization/utils/b12x_moe.py`) rounds that up to a multiple of 64, to 192, because the FlashInfer 0.7.4 b12x W4A16 kernel only has K tiles of 64 and 128. Logical tails exist only for the MXFP4 (E8M0, K32) scale layout, not for NVFP4 (E4M3, K16).

The padding costs 3.23 GiB per card, and the extra zero columns are read on every decode step.

[`nopad.diff`](nopad.diff) is against the files in `vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c` (vLLM 0.34.0rc1.dev1014, FlashInfer 0.7.4):

- vLLM: the alignment comes from `NOPAD_ALIGN` (default 64, unchanged behaviour). With it set, the "padding must precede scale swizzling" check is skipped.
- FlashInfer: with `B12X_K32_TILES=1`, two tile shapes with K = 32, (32, 512, 256) and (32, 256, 128), are added as a last resort and allowed by the fit check. Their register counts are set to the architectural cap (255). They are not tuned.
- FlashInfer (added 2026-11-29): the activation shared-memory swizzle is kept inside one row, which the K = 32 tiles need. See the correction below. Submitted upstream as [flashinfer#10147](https://github.com/flashinfer-ai/flashinfer/pull/10147) (open).

Both feature changes are off unless the environment variables are set. The swizzle change is a no-op for K ≥ 64 tiles.

> **Correction (2026-11-29).** The first version of this patch (without the swizzle change) gave wrong results for prefill-sized batches. We ran it in service from 11-27 to 11-29 before a proper quality eval caught it: wikitext-2 NLL 1.534 vs 1.421 padded. The cause and the fix are below. The speed numbers in the table were measured with the first version and a different serving config. A clean A/B of the fixed version against padding (end of the page) shows decode 4–6% faster, 4 GB more free memory per card, and prefill about 3% slower.

## Results (alternated, 4 groups per arm)

| | No padding | Padded (64) | Change |
|---|---|---|---|
| Single stream | 339.2 tok/s | 319.3 tok/s | +6.2% |
| 8 concurrent | 1,518 tok/s | 1,436 tok/s | +5.7% |
| Cold 60K-token prompt, first token | 4.398 s | 4.564 s | −3.6% |
| Free memory per card after startup | 4.7 GB | 0.77 GB | +3.9 GB |

Both arms use prefill CUDA graph size [512] and KV 4.8e9. The speed prompt is the "lighthouse story" one from `pc2/bench-2026-11-28` (lower acceptance than the TCP prompt). Correctness: mean prompt negative log-likelihood on four fixed texts (3 runs unpadded, 2 padded) fell in the same run-to-run range in both arms, for example 0.0133–0.0165 vs 0.0132 on the first text and 0.0578–0.0628 vs 0.0580–0.0628 on the last. Four greedy answers were the same. These checks turned out to be too weak (see below).

The freed memory went into prefill CUDA graphs (every 128 tokens up to 2048) and a larger KV cache (6.5e9 bytes, 804,997 tokens).

## The bug in the first version, and the fix (2026-11-29)

**What we saw.** We ran a quality eval: wikitext-2 NLL over 48 windows (91,139 tokens) and 250 GSM8K questions, with the full serving config:

| Build | wikitext-2 NLL | GSM8K |
|---|---|---|
| No padding, first version | 1.5337 | 96.8% |
| Padded (stock), two runs | 1.4209 / 1.4216 | 97.6% / 97.6% |
| Marlin W4A16 MoE (independent kernel) | 1.4240 | 96.4% |
| **No padding + swizzle fix** | **1.4206** | **97.2%** |

The first version was worse on all 48 windows. GSM8K barely moved (241 questions right in both builds, 3 right only when padded, 1 right only without padding), because it is mostly decode, and decode was correct. The four fixed texts above were too well memorized (NLL 0.01–0.06) to show the difference.

**Kernel-level test.** We used 8 experts, hidden 2560, intermediate 160, top-4, random NVFP4 weights, and compared against an fp32 dequantized reference. The error showed up only at larger M, and it appeared even with all block scales equal, so scale indexing was not the cause:

| Mean relative error | M = 1 | M = 8 | M = 12 | M = 16 | M = 64 |
|---|---|---|---|---|---|
| Padded (stock) | 0.4–0.6% | 0.4–0.5% | — | — | 0.5% |
| No padding, first version | 0.4–0.6% | 0.4–0.5% | 0.45% | 19% | 22–26% |
| No padding + fix | 0.41–0.57% at every M and scale mode tested |

**Cause.** `_activation_smem_permuted_offset` XORs the int4 column with `row & 7`. That assumes at least 8 int4 per activation row, which holds for tile_k ≥ 64. At tile_k = 32 a row has 4 int4, so rows with `row & 7 ≥ 4` move into the next row: row 8j+7 and row 8j+8 land on the same address, and row 15 lands in the next pipeline stage. While the route block is 8 rows, rows 8+ are never written (their cp.async is predicated off), so the overlap is harmless. Once `select_route_block_size_m` moves to 16-row blocks (M ≥ 16 in the test above, and with 512 experts and top-10 that is any batch of about 370 tokens or more, i.e. normal prefill chunks), rows overwrite each other.

**Fix.** One line: `swizzle_mask = min(7, a_gl_rd_delta_o - 1)`, now part of [`nopad.diff`](nopad.diff). It is still 7 for tile_k ≥ 64.

**Stock FlashInfer is not affected.** Stock already has one tile_k = 32 tile, the 32×512 decode FC2 "ultra" tile. Its only register-count entry is `(256, 1, 32, 2, True)`, so it can only be built for 8-row route blocks. With that tile pinned through `force_tile_config` on stock 0.7.4, M = 4/8/12 were correct (8-row blocks, same results with or without the fix), and M = 16 stopped with `missing W4A16 register count … (256, 1, 32, 2, False)`. The bug only appears once more tile_k = 32 register entries are added, as this patch does.

**Speed with the fix**, same serving config as the first version: our daily mixed benchmark 505.0 tok/s (first version 504), single stream / 8 concurrent 724.9 / 2,960 tok/s (733 / 2,926), cold 60K-token first token 4.236 s (4.24 s), 16K prefill 14,338 tok/s (14,350). Free memory per card after startup was 1,801–1,873 MiB (first version 1,571 MiB).

## Clean A/B with the fix (2026-11-29)

Same serving config for both arms (the padded build's config: 2048 batched tokens, KV 2.5e9, 131K context, MTP with 4 draft tokens, no CPU KV offload), stock small-M occupancy, FlashInfer 0.7.4, two alternated rounds. A second A/B run gave the same numbers.

| | Padded (64) | No padding + fix | Change |
|---|---|---|---|
| Single stream peak | 670.0 / 668.1 tok/s | 707.4 / 708.4 tok/s | +5.8% |
| 8 concurrent peak | 2,489 / 2,474 tok/s | 2,586 / 2,604 tok/s | +4.4% |
| Cold 60K-token prompt, first token | 4.175 / 4.175 s | 4.288 / 4.293 s | +2.8% (slower) |
| 16K prefill | 14,360 / 14,344 tok/s | 13,916 / 13,879 tok/s | −3.2% |
| Free memory per card after startup | 1.8–2.2 GB | 6.0–6.1 GB | +4.0 GB |
| wikitext-2 NLL / GSM8K | 1.4211 / 96.4% | 1.4210 / 96.8% | same |

A profiler trace of one cold 60K prefill puts the whole prefill difference in the fused MoE kernel: 727.0 ms padded vs 840.9 ms unpadded (+16%, same number of calls). Every other kernel is unchanged.

> **Correction (2026-11-29, later).** An earlier version of this page blamed the K = 32 FC2 tile for that 16% and suggested a K tail for the K = 64 tiles. Both were wrong, see the next section.

## Where the prefill loss comes from, and an FC1 N tail (2026-11-29)

Not padding changes two shapes, not one. FC2's K drops from 192 to 160, which needs the K = 32 tiles. FC1's N (gate and up together) drops from 384 to 320, and with 128 or 256 threads per block the only generic tile width that divides 320 is 64. So the unpadded FC1 always runs 64-wide N tiles, where the padded one gets 128-wide tiles. Each extra N tile re-reads the expert's input rows, and at prefill sizes that is what costs the time.

Fused MoE kernel time for one cold 60K prefill (rank 0, torch profiler, 1,813 calls each):

| Build | FC1 tile width | FC2 | Fused MoE time |
|---|---|---|---|
| Padded (stock) | 128 | K = 64 tiles, K = 192 | 727.6 ms |
| Padded, FC1 forced to 64-wide tiles (diagnostic) | 64 | K = 64 tiles, K = 192 | 1,071.0 ms |
| No padding, K = 32 FC2 tiles (this patch) | 64 | K = 32 tiles | 840.8 ms |
| No padding, K tail on the K = 64 FC2 tiles | 64 | K = 64 tiles, last step masked | 966.9 ms |

The diagnostic row shows the narrow FC1 tile alone costs 47%. With the same FC1, the K = 32 FC2 tiles are faster than a K tail on the K = 64 tiles (840.8 vs 966.9 ms), because they are wider in N. So the K tail is not worth having.

The fix that does help is an N tail for FC1: run 128-wide tiles on N = 320 and mask only the last N tile (weight loads past N skipped and scales past N zeroed, while FlashInfer's existing tail store already writes only the valid columns). Numerics match stock (mean relative error at most 0.56% against an fp32 reference, M = 1 to 1024). Fused MoE time per call on one GPU, production shapes (512 experts, top-10, hidden 2560, per-rank intermediate 160, random NVFP4 weights), torch profiler, mean of 20 calls:

| Tokens per call | Padded | No padding, K = 32 FC2 | No padding, K = 32 FC2 + FC1 N tail |
|---|---|---|---|
| 5 (1 stream, 4 draft tokens) | 26.3 us | 22.3 us | 20.1 us (-24%) |
| 40 (8 streams) | 159.5 us | 127.8 us | 118.9 us (-25%) |
| 512 | 267.4 us | 229.9 us | 230.0 us (-14%) |
| 2048 (one prefill chunk) | 449.3 us | 521.0 us | 423.6 us (-6%) |

This one-GPU harness reproduces the end-to-end profiler ratios within 2 points (+16.1% / +32.5% / +45.4% vs +15.6% / +32.9% / +47.2%), and takes about 14 seconds per build instead of a server restart.

End to end, same serving config as the clean A/B above (padded and the N-tail build back to back, while the K = 32-only column is the mean of four runs the same day, within 0.3% of each other):

| | Padded | No padding, K = 32 FC2 | No padding, K = 32 FC2 + FC1 N tail | N tail vs padded |
|---|---|---|---|---|
| Single stream peak | 674.0 tok/s | 708.1 tok/s | 708.1 tok/s | +5.1% |
| 8 concurrent peak | 2,477 tok/s | 2,605 tok/s | 2,678 tok/s | +8.1% |
| Cold 60K-token prompt, first token | 4.179 s | 4.290 s | 4.130 s | −1.2% |
| 16K prefill | 14,321 tok/s | 13,901 tok/s | 14,454 tok/s | +0.9% |
| Free memory per card after startup | 1.8–2.2 GB | 6.0–6.1 GB | 6.0–6.1 GB | +4.0 GB |
| wikitext-2 NLL / GSM8K | 1.4211 / 96.4% | 1.4210 / 96.8% | 1.4214 / 96.4% | same |

With the FC1 N tail, not padding is no longer a trade-off in this config: decode keeps the K = 32 gain, prefill is slightly faster than padded, and each card keeps 4 GB more free memory.

The FC1 N tail is not in `nopad.diff` yet. It and the K = 32 tiles are prepared as a follow-up FlashInfer PR on top of #10147. Production has run the fixed version (without the N tail) since 11-29.
