"""Reduce Spirit's four query heads per KV head inside HCU FA2 backward."""

import os
from functools import wraps

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _GroupSum(TorchDispatchMode):
    """Only installed for the duration of one native varlen_bwd call."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.ops.aten.sum.IntList_out
            and len(args) == 2 and args[1] == [2] and kwargs.keys() == {"out"}
        ):
            x, out = args[0], kwargs["out"]
            if (
                x.ndim == 4 and x.shape[1:] == (8, 4, 128)
                and out.shape == (x.size(0), 8, 128) and 0 < x.size(0) <= 16384
                and x.dtype == out.dtype == torch.bfloat16
                and x.is_cuda and x.device == out.device
                and x.is_contiguous() and out.is_contiguous()
            ):
                from .gqa_kernel import sum_heads

                sum_heads(x, out)
                return out
        return func(*args, **kwargs)


def wrap_varlen_backward(original, options):
    if os.getenv("TURBO_PHYSAI_SPIRIT_FAST_GQA", "1") == "0":
        return original

    @wraps(original)
    def backward(*args, **kwargs):
        # FA2 receives dout, q, k, v, ... . Keep vision and other layouts native.
        if (
            len(args) >= 4 and getattr(torch.version, "__hcu_version__", None)
            and args[1].is_cuda and args[1].dtype == torch.bfloat16
            and args[1].shape[1:] == (32, 128) and args[2].shape[1:] == (8, 128)
            and getattr(torch.cuda.get_device_properties(args[1].device), "gcnArchName", "").startswith("gfx936")
        ):
            with _GroupSum():
                return original(*args, **kwargs)
        return original(*args, **kwargs)

    return backward
