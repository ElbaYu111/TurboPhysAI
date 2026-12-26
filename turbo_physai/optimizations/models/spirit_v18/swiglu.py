"""Use smaller power-of-two tiles for Spirit's packed language SwiGLU."""

import os

import torch

from . import fast_training


def use_tiled_swiglu(self, x):
    return (
        self.training
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and getattr(torch.version, "__hcu_version__", None) is not None
        and self.intermediate_size == 9728
    )


class _DownProjection(torch.autograd.Function):
    """Use the same contraction as the gate weight gradient on gfx936."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        # When a checkpoint replays the layer, it can stop as soon as
        # the tensors for backward are saved, before launching the GEMM.
        return x.new_empty((*x.shape[:-1], weight.size(0)))

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = grad @ weight if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            # rocBLAS picks a faster tile for [9728, tokens] @ [tokens, 2560].
            # Return a row-major weight gradient for FSDP's reduce-scatter.
            dw = (x.flatten(0, -2).T @ grad.flatten(0, -2)).T.contiguous()
        return dx, dw


def supported_projection(layer):
    return (
        type(layer) is torch.nn.Linear and layer.bias is None
        and layer.weight.shape == (2560, 9728) and layer.weight.requires_grad
        and not layer._forward_hooks and not layer._forward_pre_hooks
        and not layer._backward_hooks and not layer._backward_pre_hooks
    )


def _use_fast_projection(layer, x, *, min_tokens=10752):
    return (
        x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 3
        and x.size(0) == 1 and min_tokens <= x.size(1) <= 12032
        and supported_projection(layer) and layer.weight.dtype == x.dtype
        and torch.is_grad_enabled()
        and (fast_training() or not torch.are_deterministic_algorithms_enabled())
        and os.getenv("TURBO_PHYSAI_SPIRIT_FAST_MLP", "1") != "0"
        and getattr(torch.cuda.get_device_properties(x.device), "gcnArchName", "").startswith("gfx936")
    )


def _down_projection(layer, x):
    if _use_fast_projection(layer, x):
        out = _DownProjection.apply(x, layer.weight)
        with torch.no_grad():
            torch.mm(x[0], layer.weight.T, out=out[0])
        return out
    return layer(x)


def forward(self, x):
    from liger_kernel.ops import LigerSiLUMulFunction

    gate, up = self.gate_proj(x), self.up_proj(x)
    # SiLU and multiply are elementwise. Liger rounds a row of 9728 to
    # 16384 lanes. Reinterpret complete rows without padding or copying.
    size = gate.numel()
    tile = next(width for width in (4096, 2048, 1024, 512) if size % width == 0)
    if (
        getattr(self, "_spirit_recompute_swiglu", False)
        and gate.is_contiguous() and up.is_contiguous()
        and _use_fast_projection(self.down_proj, gate, min_tokens=1)
    ):
        from .swiglu_recompute import RecomputeSwiGLU

        return RecomputeSwiGLU.apply(gate, up, self.down_proj.weight, tile)
    out = LigerSiLUMulFunction.apply(gate.view(-1, tile), up.view(-1, tile))
    return _down_projection(self.down_proj, out.view_as(gate))
