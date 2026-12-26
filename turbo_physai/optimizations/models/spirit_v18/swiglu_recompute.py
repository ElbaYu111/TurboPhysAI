"""Fuse regeneration of the BF16 down-projection input with SiLU backward."""

import torch
import triton
import triton.language as tl


@triton.jit
def _restore_and_grad(gate, up, dc, dgate, dup, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    a = tl.load(gate + i, mask, 0).to(tl.float32)
    b = tl.load(up + i, mask, 0)
    dy = tl.load(dc + i, mask, 0)
    sig = tl.sigmoid(a)
    silu = a * sig
    # Preserve Liger's explicit BF16 rounding before the forward multiply.
    c = silu.to(tl.bfloat16) * b
    da = dy * (silu * (1.0 - sig) + sig) * b
    db = dy * silu
    tl.store(dgate + i, da, mask)
    tl.store(dup + i, db, mask)
    # dc is private scratch produced by the input-gradient GEMM.
    tl.store(dc + i, c, mask)


class RecomputeSwiGLU(torch.autograd.Function):
    """Save only gate, up and the parameter, not a third [tokens, 9728] activation."""

    @staticmethod
    def forward(ctx, gate, up, weight, tile):
        from liger_kernel.ops.swiglu import swiglu_forward

        ctx.save_for_backward(gate, up, weight)
        _, _, hidden = swiglu_forward(gate.view(-1, tile), up.view(-1, tile))
        return torch.nn.functional.linear(hidden.view_as(gate), weight)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        gate, up, weight = ctx.saved_tensors
        grad = grad.reshape(-1, grad.size(-1))
        scratch = grad @ weight
        dgate, dup = torch.empty_like(gate), torch.empty_like(up)
        n = gate.numel()
        with torch.cuda.device(gate.device):
            _restore_and_grad[(triton.cdiv(n, 2048),)](
                gate, up, scratch, dgate, dup, n, BLOCK=2048, num_warps=4,
            )
        dw = (scratch.T @ grad).T.contiguous()
        return dgate, dup, dw, None
