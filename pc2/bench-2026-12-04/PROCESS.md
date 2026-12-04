# How this round was run, and what is next

## Process

1. **Profile first.** We took a decode trace of one step and ranked kernel classes by time and achieved bandwidth (table in the README). Expected gains were written down before testing, but every candidate still got measured, including the ones expected to give under 2%. Several "obvious" wins (GEMM tile tuning, IRQ placement, adaptive verification) measured flat or negative.
2. **Isolate the test server.** Test containers serve on :8037. The traffic guard compares the engine's finished-request counter with what the harness sent, and any round with a foreign request is thrown away. This caught real contamination once (an agent cron job hitting the production port during a test).
3. **One variable per container.** Each variant is the previous launch line plus one change, generated from the production script (`scripts/pc2/gen_variant.py`). Patched files are bind-mounted read-only, so the image never changes and rollback means starting the old container.
4. **Step time first, acceptance second.** stepprobe (fixed context, fixed output) answers "did the kernel path get faster" with about 0.5% noise. Acceptance-dependent questions go to paired, formal-size rounds.
5. **Quality gate before production.** GSM8K 250, wikitext perplexity and needle at 32K/128K for every candidate config.
6. **Few restarts.** Several measurements run per container start, A/B runs alternate, and a restart's own effect was measured once (about 0.2%).
7. **Write down failures.** Every config that did not help stays in the table, with the reason when we know it.

## Ideas not done yet

- **Fewer, larger GEMMs.** About 1 ms of each step is the fixed 4.5–6 µs cost of 228 small dense GEMM calls. Tile tuning cannot remove it. Merging calls can: fold the GDN `ba` projection into `qkvz`, and fuse the shared-expert `gate_up` and `down`.
- **HC weights are replicated on every rank** (about 1.26 GB read per step per card, bf16). Sharding them or storing them in FP8 would cut that read.
- **`hc_down_silu` runs at about 0.76 TB/s on SM120.** It has headroom.
- **Draft vocabulary / local argmax for the MTP head** could save up to about 0.1 ms per draft.
- **DFlash2** needs its acceptance problem found first (about 0.08 here vs 3.49 with our own earlier patch). Either the hidden-state taps don't match the new HC code, or the checkpoint doesn't match the drafter's training target.
- **mini2 for concurrency.** The picked set is single-stream only. A c2/c3 version would need its own stability check.
