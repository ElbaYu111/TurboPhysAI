"""Contiguous [token, 8, 4, 128] BF16 reduction for gfx936."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_heads(x, y, BLOCK: tl.constexpr):
    # One block per token, eight independent 128-channel KV heads.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = i // 128 * 512 + i % 128
    a = tl.load(x + src).to(tl.float32)
    b = tl.load(x + src + 128).to(tl.float32)
    c = tl.load(x + src + 256).to(tl.float32)
    d = tl.load(x + src + 384).to(tl.float32)
    # Match aten::sum's accumulation order. A tree reduction rounds differently.
    tl.store(y + i, ((a + b) + c) + d)


def sum_heads(x, out):
    with torch.cuda.device(x.device):
        _sum_heads[(x.size(0),)](x, out, BLOCK=1024, num_warps=4)
