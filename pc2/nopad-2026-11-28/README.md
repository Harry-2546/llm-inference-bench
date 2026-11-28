# No padding in the b12x W4A16 MoE path (2026-11-27/28)

Qwen3.8-Flash-Next has a MoE intermediate size of 640, so each of 4 tensor-parallel ranks holds 160. vLLM's `_pad_gated_weights` (`quantization/utils/b12x_moe.py`) rounds that up to a multiple of 64, to 192, because the FlashInfer 0.7.4 b12x W4A16 kernel only has K tiles of 64 and 128. Logical tails exist only for the MXFP4 (E8M0, K32) scale layout, not for NVFP4 (E4M3, K16).

The padding costs 3.23 GiB per card, and the extra zero columns are read on every decode step.

[`nopad.diff`](nopad.diff) is against the files in `vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c` (vLLM 0.34.0rc1.dev1014, FlashInfer 0.7.4):

- vLLM: the alignment comes from `NOPAD_ALIGN` (default 64, unchanged behaviour); with it set, the "padding must precede scale swizzling" check is skipped.
- FlashInfer: with `B12X_K32_TILES=1`, two tile shapes with K = 32, (32, 512, 256) and (32, 256, 128), are added as a last resort and allowed by the fit check. Their register counts are set to the architectural cap (255); they are not tuned.

Both changes are off unless the environment variables are set. In service with `NOPAD_ALIGN=32 B12X_K32_TILES=1`.

## Results (alternated, 4 groups per arm)

| | No padding | Padded (64) | Change |
|---|---|---|---|
| Single stream | 339.2 tok/s | 319.3 tok/s | +6.2% |
| 8 concurrent | 1,518 tok/s | 1,436 tok/s | +5.7% |
| Cold 60K-token prompt, first token | 4.398 s | 4.564 s | −3.6% |
| Free memory per card after startup | 4.7 GB | 0.77 GB | +3.9 GB |

Both arms use prefill CUDA graph size [512] and KV 4.8e9; the speed prompt is the "lighthouse story" one from `pc2/bench-2026-11-28` (lower acceptance than the TCP prompt). Correctness: mean prompt negative log-likelihood on four fixed texts (3 runs unpadded, 2 padded) fell in the same run-to-run range in both arms, for example 0.0133–0.0165 vs 0.0132 on the first text and 0.0578–0.0628 vs 0.0580–0.0628 on the last; four greedy answers were the same. A full quality run (GSM8K/GPQA) has not been done on this change.

The freed memory went into prefill CUDA graphs (every 128 tokens up to 2048) and a larger KV cache (6.5e9 bytes, 804,997 tokens).
