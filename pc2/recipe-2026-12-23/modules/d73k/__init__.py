"""D73 private FlashInfer CuTe-DSL low-M bf16 GEMM kernels.

Only the kernel module needed by the MTP draft layer's self_attn qkv/o_proj
linears is copied here (from FlashInfer commit e9882df2a584b8b130be7d33338441ba1223a360);
the serving container's FlashInfer 0.7.7 gemm_base.py / autotuner / utils.py
are left untouched.
"""
