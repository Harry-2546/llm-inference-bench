# Production recipe, 2026-12-23

The patch set behind production since 2026-12-23 22:30 UTC (`prodn101e`). Measurements are in [`../prod-2026-12-24/`](../prod-2026-12-24/) (the 12-23 rows), the launch script is `serve.sh` in [`qwen3.8-flash-next-rtx5090-vllm`](https://github.com/Harry-2546/qwen3.8-flash-next-rtx5090-vllm), and `build_patches.sh` there builds the files from this folder.

**Image:** `vllm/vllm-openai:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247` (vLLM 0.36.0rc1.dev666, FlashInfer 0.7.7), never modified. Patched files are bind-mounted read-only over `site-packages`, as in [`../recipe-2026-12-08/`](../recipe-2026-12-08/).

**What you get:** 73 files. 60 vLLM files and 3 FlashInfer files at their `site-packages` paths, our modules `d7opt.py`, `d7pre.py`, `d50k.py`, `d73.py`, `d75k.py`, `d100k.py` and the `d73k` package at the top of `site-packages`, and `d17fi/`, our copy of FlashInfer's PCIe IPC all-reduce CUDA sources, mounted at `/d17fi` and JIT-built from there under its own module name. 71 bind mounts in all.

```
./build_patches.sh ~/qwen-patches /path/to/llm-inference-bench/pc2/recipe-2026-12-23
PATCH_DIR=~/qwen-patches MODEL=<model dir> ./serve.sh
```

`build_patches.sh` copies the image's own files out, applies the five diffs below, copies `modules/`, and checks every file against [`SHA256SUMS`](SHA256SUMS).

**How this differs from what production mounts.** Two things, both deliberate:
- Production also mounts one local workaround for a hardware issue on one of our cards. It is not part of this set, and nothing here depends on it: with this set the image's own copy of that file is used.
- Three comment lines in `d7opt.py`, `d7pre.py` and `d73.py` pointed to internal tool paths and were reworded. No code changed.

Everything else is what production mounts, byte for byte except that `d50k.py` has LF line endings where production's copy has CRLF.

**Checked on 12-24, 23:32–23:57 UTC.** We copied this folder and the two scripts to the server, rebuilt the 73 files from the image (every hash passed) and compared them with the production overlay: 69 identical, plus the three comment lines and the line endings above. Then we started `serve.sh` as written (only the restart policy changed and a test label added) on fresh compile and tuning caches, after one card had been replaced. First start 367 s, KV 913,690 tokens as in production. fastprobe 591.1 tok/s single stream (596.5 / 591.8 / 584.9) and 2,267 at 8-way, cold 60K TTFT 3.80 s, mini2 step 4.471 ms, c8step 4.376 ms at one request and 9.09–9.14 ms at 8. Gate: GSM8K 96.8, BFCL 94.5 / 97.0, IFEval prompt-strict 86.14 (instruction-strict 90.41), needle 9/9 at 32K, 128K and 460K. No errors in the log. Production `prodn101e` at deploy: 590.2 / 2,254 tok/s.

## The five diffs

Each diff touches its own files, so they apply in any order. Every `D*` environment variable is off unless set, and with it off the code path is the image's.

### `backports-c389.diff`: other people's open vLLM PRs (29 files)

| PR (author's, status 12-23) | Files | What it does |
|---|---|---|
| [vllm#66277](https://github.com/vllm-project/vllm/pull/66277) (open) | `utils/gc_utils.py`, `utils/b12x.py` | Keeps b12x kernels loaded after CUDA graph capture. Without it, b12x linear layers crash. `utils/b12x.py` also carries the phase-plan helpers of the next row |
| [vllm#68472](https://github.com/vllm-project/vllm/pull/68472) (open), #68473 and #68474 (closed, folded into it and into [vllm#70536](https://github.com/vllm-project/vllm/pull/70536)) | `config/quantization.py`, `layers/quantization/online/base.py`, `layers/quantization/utils/quant_utils.py`, `model_loader/weight_utils.py`, `kernels/linear/phase_split.py` (new) | `quantization_config.linear.phase`: activation format per phase for b12x linears. We serve MXFP8 in both phases |
| [vllm#67897](https://github.com/vllm-project/vllm/pull/67897) + [vllm#70255](https://github.com/vllm-project/vllm/pull/70255) (open) | `config/speculative.py`, 8 drafter model files, `models/qwen3_5/nvidia/mtp.py`, `utils/flashinfer.py`, `spec_decode/{eagle/utils,gemma4/config,mtp/config}.py` | Context-aware sparse draft lm_head with tensor parallelism. We use only the static rows (`draft_token_map_static_rows: 65536`) |
| [vllm#72629](https://github.com/vllm-project/vllm/pull/72629) (open) | `layers/mamba/abstract.py`, `models/qwen4_exp/amd/ple_layer.py`, `v1/core/single_type_kv_cache_manager.py`, `v1/worker/mamba_utils.py` | No speculative state blocks for the n-gram embedding short conv |
| [vllm#74079](https://github.com/vllm-project/vllm/pull/74079) (open) | `v1/attention/backends/gdn_attn.py` | Stages every GDN group's graph state indices in one launch |
| [vllm#74289](https://github.com/vllm-project/vllm/pull/74289) (open) | `v1/worker/gpu/attn_utils.py`, `v1/worker/gpu/model_states/mamba_hybrid.py` | Skips unused attention metadata for reused Mamba groups |
| [vllm#74290](https://github.com/vllm-project/vllm/pull/74290) (open) | `models/qwen4_exp/common/qsa_indexer.py` | Reuses the sparse-attention indexer's decode/prefill split across indexer groups |

Each is the revision we took when we tested it, carried over to this image by three-way merge. Some PR heads have moved since.

### `fixes-c389.diff`: our serving fixes (6 files)

| File | What it does |
|---|---|
| `config/vllm.py` | Allows `expandable_segments` with `SimpleCPUOffloadConnector` (our [vllm#70698](https://github.com/vllm-project/vllm/pull/70698)), and gives the drafter decode graphs for exactly the target's request sizes (1–8, the stock grid skipped 7) |
| `v1/simple_kv_offload/worker.py` | CPU-tier loads wait for work already queued on the compute stream, so a load cannot overwrite blocks a finished request's last draft forward still reads ([vllm#59768](https://github.com/vllm-project/vllm/issues/59768)) |
| `layers/quantization/utils/b12x_moe.py` | MoE expert width aligned to 32 instead of 64 (`NOPAD_ALIGN=32`): 160 per rank, not 192 |
| `flashinfer/.../moe/_shared/kernels/w4a16/kernel.py` | The K=32 tiles that make that width run (`B12X_K32_TILES=1`) and the swizzle fix ([flashinfer#10148](https://github.com/flashinfer-ai/flashinfer/pull/10148), [flashinfer#10147](https://github.com/flashinfer-ai/flashinfer/pull/10147)) |
| `distributed/device_communicators/all_reduce_utils.py` | Raises the PCIe IPC all-reduce size cap for 4 GPUs on SM120 from 16 KiB (set by [vllm#73668](https://github.com/vllm-project/vllm/pull/73668)) to 10 MiB, so 2048-token all-reduces and D17 stay on it |
| `layers/mamba/gdn/qwen_gdn_linear_attn.py` | GDN context-parallel prefill threshold from an environment variable (`D9_GDN_CP_MIN_TOKENS=4096`) |

### `collectives-c389.diff`: PCIe IPC collectives, our CUDA (8 files)

| File | What it does |
|---|---|
| `d17fi/csrc/pcie_ipc_all_reduce.cu`, `d17fi/include/flashinfer/comm/pcie_ipc_all_reduce.cuh` | D17: the TP4 all-reduce kernels take an optional second input and add it (`__hadd2`) before pushing to the other ranks, so each MoE layer's shared-expert add happens inside the all-reduce. D60: `ipc_rsag_i8_kernel`, an int8 all-reduce for 16–32 rows of 2560 with one fp32 scale per 128 values, sharing the bf16 kernel's slots and epoch counter |
| `flashinfer/comm/pcie_ipc_ar.py` | Builds and loads the D17 module from `/d17fi` (`D17_ARADD=1`), exposes `all_reduce_add`, and checks that every rank sees the same D60 settings |
| `flashinfer/comm/pcie_ipc_tuning.py` | Lets the autotuner accept the int8 kernel within a per-group error bound, only for that kernel's launches |
| `distributed/device_communicators/cuda_communicator.py`, `flashinfer_pcie_ipc_all_reduce.py` | Small tensor-parallel all-gathers (≤ 2 MB per rank) through FlashInfer's PCIe IPC all-gather instead of NCCL (`D7_AG_MAXB`), and the `all_reduce_add` entry point |
| `layers/fused_moe/runner/moe_runner.py` | Calls `all_reduce_add` for the shared-expert add (D17), also under hyper-connection sequence parallelism (D67) |
| `models/qwen4_exp/common/ngram_embedding.py` | The n-gram embedding all-reduce viewed as `[-1, 2560]` so the IPC all-reduce takes it (`D7_PLEAR=1`) |

### `kernels-c389.diff`: decode kernels wired into vLLM (12 files)

| File | What it does |
|---|---|
| `kernels/linear/__init__.py` | The phase-split kernel selection of #68472, plus our routing of drafter and lm_head layers through it |
| `kernels/linear/mxfp8/b12x.py` | [vllm#70536](https://github.com/vllm-project/vllm/pull/70536) (quantized activations for every MXFP8 call), plus our bf16 GEMV for the tiny `in_proj_ba` (`D7_SMALLLIN`), pre-quantized inputs from the HC up kernel (D20) and the Triton MXFP8 GEMV for N=2560, K=1536 at M ≤ 32 (D26, D58) |
| `kernels/linear/cute_dsl/ll_bf16.py`, `layers/fused_moe/router/gate_linear.py`, `warmup/kernel_warmup.py` | [vllm#64905](https://github.com/vllm-project/vllm/pull/64905) (low-latency router GEMM for bf16-output routers), plus our SM120 switch (`D10_LL_SM120`), its use up to 32 rows (`D47_LLMAX=32`) and split-K (2, 4) (`D42_SPLITK`), the same idea as [vllm#75503](https://github.com/vllm-project/vllm/pull/75503) |
| `models/qwen3_moe.py` | Shared-expert gate GEMV, sigmoid and multiply in one kernel (`D7_SHGATE`) |
| `models/qwen4_exp/nvidia/hyperconnection.py` | Hyper-connection down/up with FP8 weights and one scale per row, for decode and prefill (`D7_HC8`, `D7_HC8PRE`), the SM120 small-M dispatch from the 12-08 set, and the D20, D75 and D76 kernel choices |
| `models/qwen4_exp/nvidia/ops/qsa.py`, `ops/qsa_fp8.py` | FP8 sparse-attention decode kernel (`D22_QSAFP8`) |
| `models/qwen4_exp/nvidia/ple_layer.py`, `nvidia/ngram_embedding.py` | #72629 for this backend, plus the n-gram embedding projection split by rows across ranks (D35, D69) and its handling under HC sequence parallelism (D16) |
| `model_loader/utils.py` | Attaches the drafter's bf16 attention projections to the D73 kernel (`D73_LIN=1`) |

### `model-specdec-c389.diff`: model and speculative decoding (10 files)

| File | What it does |
|---|---|
| `models/qwen4_exp/nvidia/model.py` | Sparse verify logits: each rank keeps its top 64, packed with the global index into one int64 all-gather (D39), keys decoded in one kernel (D43), and only the drafter's top 20 stored (D44). NVFP4 lm_head copy (D10). HC sequence parallelism only for prefill chunks of 1,024+ tokens (D16, D67). Persistent sparse buffers (D100) |
| `models/qwen4_exp/nvidia/mtp.py` | #67897/#70255 for this drafter, plus D16 |
| `layers/draft_vocab.py` (new) | #67897/#70255's draft vocabulary layer, plus the exact global top-20 for the drafter (D40, D41) and the sparse key path of D100 |
| `layers/quantization/online/lm_head.py` | #67897/#70255's NVFP4 lm_head rows, plus the main lm_head copy (D10) |
| `v1/worker/gpu/model_runner.py`, `sample/sampler.py`, `sample/states.py` | Sampling from the sparse candidates (D39), top-k then top-p over them in one kernel (D50), and the bit-exact sampling-chain changes of D100 |
| `spec_decode/rejection_sampler.py`, `spec_decode/speculator.py`, `spec_decode/target_dependent_ar/speculator.py` | D100: fused draft token counts, sparse top-20 draft sampling with the dense cache kept exact, fused draft input update |

## Our modules (`modules/`)

| File | What it does |
|---|---|
| `d7opt.py` | Triton decode kernels and their dispatch: FP8 hyper-connection down/up, MXFP8 weight GEMV (D26/D58), bf16 small-linear GEMV, shared-expert gate, load-time FP8 copies (D54 frees their temporaries), D75 and D76 kernel selection |
| `d7pre.py` | Weight-preloading (PDL) variants of the HC kernels, the fused MXFP8 quantization of D20 (`_up_pre_q`), and the K-loop kernels of D76 |
| `d50k.py` | D50: top-k/top-p over the kept candidates with the same cut rules as vLLM's full-vocabulary filter |
| `d73.py`, `d73k/` | D73: `torch.ops.d73.bf16_lin`, a CuTe-DSL warp split-K bf16 GEMM for the drafter's qkv/o_proj. `d73k/dense_bf16_gemm_warp_splitk.py` is FlashInfer's kernel from its main branch (commit `e9882df2a5`, Apache-2.0, header kept) with 3 small changes, so the image's FlashInfer stays as it is |
| `d75k.py` | D100_M1/M2: sparse top-G draft sampling kernel and the fused draft input update |
| `d100k.py` | D100_L3: fused drafted/verified token counts |

## Environment

`serve.sh` sets every switch production uses and nothing else. Four variables the 12-08 script still set are gone, because nothing in this vLLM, this FlashInfer or our files reads them: `VLLM_CUSTOM_ALL_GATHER`, `VLLM_DISABLE_EAGLE_BLOCK_DROP`, `VLLM_GDN_FUSE_IN_PROJ` and `VLLM_CUSTOM_AR_ALLOW_PCIE`. Switches for variants we measured and dropped are still in the code, off by default, and `serve.sh` does not set them.

New launch flags against 12-08: `--kv-cache-memory 6700000000` (913,690 tokens), `--mamba-ssm-cache-dtype bfloat16`, `--attention-config.indexer_kv_dtype fp8`, `--enable-hc-sp`, decode graphs for 1–8 requests, and in the speculative config `draft_token_map_static_rows: 65536`, `index_share_for_mtp_iteration: true` and `rejection_sample_method: block`.
