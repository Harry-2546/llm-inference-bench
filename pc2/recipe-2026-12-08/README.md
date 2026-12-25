# Production recipe, 2026-12-08

Serving config on the 4×RTX 5090 rig from 2026-12-08 05:26 EST until the next day's nightly upgrade. `build_patches-2026-12-08.sh` in the serving repo rebuilds it. The newer published set is [`../recipe-2026-12-23/`](../recipe-2026-12-23/). For what production runs now, see [`../prod-2026-12-24/`](../prod-2026-12-24/). It is the 12-04 recipe ([`../recipe-2026-12-04/`](../recipe-2026-12-04/)) plus the 12-07 decode kernels and the 12-08 PCIe collectives. The launch script is `serve.sh` in [`qwen3.8-flash-next-rtx5090-vllm`](https://github.com/Harry-2546/qwen3.8-flash-next-rtx5090-vllm).

| | 12-04 | 12-07 | 12-08 |
|---|---|---|---|
| Change | — | + FP8 hyper-connection weights for M ≤ 16, bf16 GEMV for `in_proj_ba`, fused shared-expert gate | + small TP all-gathers and the n-gram embedding all-reduce over FlashInfer PCIe IPC, [vllm#72079](https://github.com/vllm-project/vllm/pull/72079) |
| Decode step, mini2 replay (ms, alternated restarts) | 6.049 / 6.061 / 6.065 | 5.755 / 5.776 / 5.778 | 5.556 / 5.558 / 5.561 |
| quick.py single / 8-way peak (tok/s) | 681 / 2,836–2,875 | 718–722 / 2,861–2,868 | 747–754 / 2,875–2,904 |
| `--kv-cache-memory` | 6e9 (742,617 tokens) | 5.6e9 (693,604) | 5e9 (619,343) |
| GSM8K 250 / BFCL multiple / BFCL simple / IFEval prompt-strict | 97.2 / 93.0 / 95.0 / 85.0 | 97.2 / 94.0 / 95.0 / 85.4 | 97.2 / 93.0 / 96.0 / 84.7 |
| Needle 32K / 128K / 460K | — | 9/9 | 9/9 |

The step row is the mini2 replay (24 agent-shaped calls, single stream, `sum(wall − TTFT) / sum(draft rounds)`). An earlier version of this page labeled it "2K context", which is the fixed-context `stepprobe.py` of [`../bench-2026-12-04/`](../bench-2026-12-04/) (5.91 ms for the 12-04 config) and a different measurement. The 12-04 column of the quality row is the same image re-run on 12-07, not the 12-04 gate. IFEval has a standard error of about 1.5 points at 541 prompts, BFCL about 1.6 at 200, so none of the quality differences are outside noise.

The 12-08 control (the 12-07 config) measured 5.762 / 5.766 / 5.767 / 5.775 / 5.779 ms over five restarts that day. Every run of the new config is outside that range. Separately: all-gathers over IPC alone 5.624 / 5.620 / 5.620, `HC120_SMALL_M_MAX=32` 5.760 / 5.763 (no change, not used).

## Files

- `port1b7d.diff`, `hc120.diff`, `phase_split.py`: unchanged from 12-04.
- `speed1208.diff`: the 12-07 and 12-08 changes, relative to the result of the first two. It adds two modules (`d7opt.py`, `d7pre.py`, our Triton decode kernels) and changes 7 files. `build_patches.sh` in the recipe repo applies all three diffs in order and checks for 24 files. On our machine its output is byte-identical to what production mounts.

## Notes

- **Environment variables.** Every change is off unless its variable is set: `D7_PDL=1 D7_HC8=1 D7_SMALLLIN=1 D7_SMALLLIN_MAXW=163840 D7_SHGATE=1` (12-07), `D7_AG_MAXB=2097152 D7_PLEAR=1` (12-08). `D7_AG_LOG=1` (the default) logs each all-gather shape once and whether it went over IPC.
- **Why the all-gathers went through NCCL.** vLLM's custom all-gather is disabled with more than two PCIe-only GPUs ("Custom allreduce is disabled because it's not supported on more than two PCIe-only GPUs"). FlashInfer's `PcieIpcAllGatherWorkspace` exists in the image's FlashInfer 0.7.6, but vLLM wires only the all-reduce twin for TP. [vllm#65359](https://github.com/vllm-project/vllm/issues/65359) proposes the same wiring and reports that larger IPC gathers can lose to NCCL, which is why we cap them at 2 MB per rank.
- **Stream contract.** FlashInfer's IPC workspaces must be used from one stream at a time. The all-gather workspace is rebound together with the all-reduce one around CUDA graph capture. The n-gram embedding all-reduce runs eagerly between graph segments (`eager_break_during_capture`). We saw no stream-check errors and no quality change, but it has only run for hours, not days.
- **Memory.** The FP8 hyper-connection copy costs about 650 MiB per card, because prefill still reads the bf16 weights. After 12 hours of traffic the 12-07 config (5.6e9) had 275–447 MiB free per card, below our 600 MiB floor, hence 5e9 now.
- **Rollback.** The 12-07 container is kept. Stop the new one and start it.
