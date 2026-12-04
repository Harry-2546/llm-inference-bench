# Production recipe, 2026-12-04

Serving config on the 4×RTX 5090 rig since 2026-12-04 08:26 EST. The tests behind it are in [`../bench-2026-12-04/`](../bench-2026-12-04/).

| | Before (11-28) | Now |
|---|---|---|
| Image | vLLM `8586ccb` + 16 mounted files | official nightly `1b7ddf0ef7` (2026-12-02) + 16 mounted files ported to it + SM120 HC dispatch |
| MTP drafts | K=4 | **K=3** |
| Decode step, 2K context | 6.83 ms | 5.91 ms |
| Agent-workload decode | — | +6% over the same image at K=4 (paired, 95% CI [+2.4%, +10.0%]), which is itself −4.6% per step vs before |
| quick.py single / 8-way peak | 727 / 2958 tok/s | 681 / 2800 tok/s (K=3 trades structured-text peak for agent traffic) |
| Quality gate (GSM8K 250 / wikitext ppl / needle) | — | 96.8 / 5.3877 / 6/6 (same image at K=4: 97.6 / 5.4115 / 6/6) |
| Free VRAM per card after start | — | 1.87–1.94 GB |

## Files

- `launch.sh`: the production container (K=3). `launch-k4.sh` is the same config with K=4, kept for rollback and for workloads dominated by structured output.
- `port1b7d.diff`: our changes to 15 image files, as a diff against the nightly's own copies. They carry the 11-28 patch set forward (see [`../fast-2026-11/`](../fast-2026-11/) for how it was built and [`../nopad-2026-11-28/`](../nopad-2026-11-28/) for the MoE no-padding part). Most of it is open upstream PRs, listed in the top-level README.
- `phase_split.py`: a file the image does not have (part of the phase plan).
- `hc120.diff`: lets SM120 use the HC small-M up/gate-mix kernel for M ≤ 16, as SM90 already does. The `HC120_SMALL_M_MAX` env var is a test knob, and 32 measured the same as 16.

## Notes

- **Porting to a new nightly:** for each mounted file, apply the diff "old image → our version" onto the new image's file. 9 of 16 files were unchanged upstream, and the other 7 applied cleanly. Without the #66277 import fix the bare `1b7ddf0ef7` image dies with an illegal instruction on the first request.
- **Ports:** production listens on :8036. Test containers use :8037 so live traffic never mixes into a measurement.
- **Rollback:** stop the container and start the K=4 one, or the 11-28 container. Neither was deleted.
