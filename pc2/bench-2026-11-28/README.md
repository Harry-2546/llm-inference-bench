# Speed tests of the 2026-11-28 production config

Scripts: [`qwen3.8-flash-next-rtx5090-vllm/bench`](https://github.com/Harry-2546/qwen3.8-flash-next-rtx5090-vllm/tree/master/bench) (`quick.py`, `normal.py`, `compare.py`). Raw output: [`results.jsonl`](results.jsonl), one line per run.

Config: NVFP4 checkpoint in the FP4-Local format (BF16 vision tower) on vLLM nightly `8586ccb` with the 17 files listed in that repo's RECIPE, no MoE padding, prefill CUDA graphs every 128 tokens up to 2048, KV 6.5e9 bytes per card.

| Item | tok/s | Acceptance length | Acceptance rate |
|---|---|---|---|
| Single stream, structured JSON, temperature 0 | 627.2 (626.4 / 628.0) | 3.94 | 98.0% |
| 8 concurrent, structured JSON | 2,736 (2,740 / 2,733) | 3.89 | 96.4% |
| Cold 16K-token prefill | 13,860 (13,924 / 13,795) | — | — |
| Single stream, TCP explanation | 428.6 (434.1 / 421.4 / 430.3) | 2.75 | 58.5% |
| Single stream, lighthouse story | 333.4 (336.8 / 336.1 / 327.4) | 2.13 | 37.8% |
| 8 concurrent, 16 technical topics | 1,721 (1,727 / 1,715) | 2.74 | 58.1% |
| 8 concurrent, lighthouse story | 1,521 (1,517 / 1,525) | 2.19 | 39.7% |

Cold 60K-token prompt, time to first token: 4.426 / 4.405 / 4.405 s (60,755 tokens). All four GPUs at 3,060–3,067 MHz in decode. No other client's requests overlapped any item.

## Why the older numbers on this repo differ

- `pc2/fast-2026-11` (11-21) used the TCP prompt; `pc2/recipe-2026-11-27` used the lighthouse-story prompt. On the same server, same minute, the TCP prompt gives 419–434 tok/s with acceptance length 2.7–2.8 and the story 348 tok/s with 2.2. Numbers from the two pages are not comparable.
- Basalt's `basalt-bench --community` headline `decode_tps` is weighted by tokens across three prompts, and the temperature-0 JSON prompt is about three quarters of them. Its fixtures on this server: conv 390–409, struct 626–627, prose 359–371, weighted 544–546 tok/s; 16K / 64K cold prefill 13,913 / 13,563 tok/s.
