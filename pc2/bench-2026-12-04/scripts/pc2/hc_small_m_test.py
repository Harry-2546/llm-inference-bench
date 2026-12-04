"""Correctness and timing of hc_up_gate_mix_small_m on SM120 vs the default path
(bf16 ReplicatedLinear GEMM for the gate + hc_gate_mix). H=2560, rank=320, 4 streams. 1 GPU."""
import torch
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix
torch.manual_seed(0)
dev = "cuda:0"; H, R, S = 2560, 320, 4
w_up = (torch.randn(S * H, R, device=dev) * 0.05).to(torch.bfloat16)
def ref32(low, xn):
    g = torch.sigmoid(low.float() @ w_up.float().t())            # [M, 4H]
    return (g * xn.float()).view(-1, S, H).mean(1)
def default(low, xn):
    return hc_gate_mix(xn, torch.nn.functional.linear(low, w_up), S)
def gtime(fn, reps=100):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(reps): fn()
    g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(10):
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1000 / reps)
    return sorted(ts)[5]
worst = 0
for M in (1, 2, 3, 4, 5, 8, 10, 12, 15, 16, 20, 25, 32):
    low = torch.randn(M, R, device=dev).to(torch.bfloat16)
    xn = torch.randn(M, S * H, device=dev).to(torch.bfloat16)
    r = ref32(low, xn)
    d = default(low, xn).float()
    try:
        k = hc_up_gate_mix_small_m(low, xn, w_up).float()
    except Exception as e:
        print(f"M={M}: small_m ERROR {type(e).__name__}: {str(e)[:150]}"); continue
    scale = r.abs().max().item()
    ek = (k - r).abs().max().item() / scale; ed = (d - r).abs().max().item() / scale
    worst = max(worst, ek) if M <= 16 else worst
    tk = gtime(lambda: hc_up_gate_mix_small_m(low, xn, w_up)); td = gtime(lambda: default(low, xn))
    print(f"M={M:2d}: max rel err small_m {ek:.2e}  default {ed:.2e} | small_m {tk:6.2f} us  default {td:6.2f} us  ({td/tk:.2f}x)", flush=True)
print(f"HCTEST worst rel err (M<=16) {worst:.2e}")
