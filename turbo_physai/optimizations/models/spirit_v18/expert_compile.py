"""Optimize packed joint attention and compile fixed-length action branches."""

import os
from functools import wraps

import torch

from . import fast_training, torch_compile_disabled


def use_packed_forward(self, layer, prefix, suffix, prefix_rope, suffix_rope, valid, temb, num_state_tokens=1):
    if torch_compile_disabled():
        return False

    from model.packed_training import PackedAttention

    return self.training and isinstance(valid, PackedAttention)


def _packed_prefix_qkv(attention, hidden):
    # Normalize contiguous heads before exposing the head-major view.
    batch, length, _ = hidden.shape
    shape = (batch, length, -1, attention.head_dim)
    query = attention.q_norm(attention.q_proj(hidden).view(shape)).transpose(1, 2)
    key = attention.k_norm(attention.k_proj(hidden).view(shape)).transpose(1, 2)
    value = attention.v_proj(hidden).view(shape).transpose(1, 2)
    return query, key, value


def packed_forward(self, layer, prefix, suffix, prefix_rope, suffix_rope, valid, temb, num_state_tokens=1):
    from model.modeling_spirit import modeling_qwen3_vl

    pq, pk, pv = _packed_prefix_qkv(layer.self_attn, layer.input_layernorm(prefix))
    pq, pk = modeling_qwen3_vl.apply_rotary_pos_emb(pq, pk, *prefix_rope)
    sq, sk, sv, gate = self.project(suffix, temb, suffix_rope, True)
    if num_state_tokens == 0 and getattr(valid, "_spirit_final_layer", None) is layer:
        suffix_attn = _packed_suffix(valid, layer.self_attn, (pk, pv), (sq, sk, sv), num_state_tokens)
        return None, self.finish(suffix, suffix_attn, gate, temb, True)
    prefix_attn, suffix_attn = valid.joint(
        layer.self_attn, (pq, pk, pv), (sq, sk, sv), num_state_tokens
    )
    prefix = prefix + layer.self_attn.o_proj(prefix_attn.reshape(*prefix.shape[:2], -1))
    prefix = prefix + layer.mlp(layer.post_attention_layernorm(prefix))
    suffix = self.finish(suffix, suffix_attn, gate, temb, True)
    return prefix, suffix


class _PermuteTokens(torch.autograd.Function):
    """A bijection lets backward gather in reverse order without scatter-add."""

    @staticmethod
    def forward(ctx, tokens, order, inverse):
        ctx.save_for_backward(inverse)
        return tokens.index_select(1, order)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(1, inverse), None, None


def _kv_order(packed, width):
    # Each PackedAttention owns one batch. Share the permutation across K, V and layers.
    orders = getattr(packed, "_spirit_kv_orders", None)
    if orders is None:
        orders = packed._spirit_kv_orders = {}
    if width not in orders:
        suffix_start = sum(packed.lengths)
        prefix_start = 0
        order = []
        for length in packed.lengths:
            order.extend(range(prefix_start, prefix_start + length))
            order.extend(range(suffix_start, suffix_start + width))
            prefix_start += length
            suffix_start += width
        order = torch.tensor(order, dtype=torch.long, device="cpu")
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device="cpu")
        orders[width] = (
            order.to(packed.device, non_blocking=True),
            inverse.to(packed.device, non_blocking=True),
        )
    return orders[width]


def no_state_tokens(self, module, prefix, suffix, num_state_tokens=1):
    # With state tokens, the original joint method enforces the state/action mask.
    return num_state_tokens == 0 and not torch_compile_disabled()


def _fold_action_heads(module, query, key, width):
    # Folding changes the KV reduction order. Keep the original grouping
    # under deterministic settings unless this optimization is requested.
    fold = os.getenv("TURBO_PHYSAI_SPIRIT_FOLD_ACTION_HEADS")
    if fold == "0":
        return False
    deterministic = (
        torch.are_deterministic_algorithms_enabled()
        or os.getenv("FLASH_ATTENTION_DETERMINISTIC") == "1"
    )
    if deterministic and not (fast_training() and fold == "1"):
        return False
    return (
        query.is_cuda and getattr(torch.version, "__hcu_version__", None)
        and query.dtype == torch.bfloat16 and width == 16
        and query.shape[1] == 32 and key.shape[1] == 8 and query.shape[-1] == 128
        and module.training and module.attention_dropout == 0
        and getattr(torch.cuda.get_device_properties(query.device), "gcnArchName", "").startswith("gfx936")
    )


def _action_attention(packed, module, query, key, value, width, fold):
    # All 16 action tokens attend to the same keys within each sample. Fold
    # each group of four queries into the token dimension of its shared KV
    # head. This is invalid for causal or state-token attention.
    if fold:
        query = query.unflatten(1, (8, 4)).transpose(2, 3).flatten(2, 3)
    output = packed.attend(
        module, query, key, value,
        (width * (4 if fold else 1),) * len(packed.lengths),
        tuple(length + width for length in packed.lengths),
    )
    if fold:
        # FlashAttention returns [batch, tokens, heads, channels].
        output = output.unflatten(1, (-1, 4)).transpose(2, 3).flatten(2, 3)
    return output


def packed_joint(self, module, prefix, suffix, num_state_tokens=1):
    pq, pk, pv = prefix
    prefix_out = self.attend(module, pq, pk, pv, self.lengths, self.lengths, causal=True)
    return prefix_out, _packed_suffix(self, module, (pk, pv), suffix, num_state_tokens)


def _packed_suffix(self, module, prefix_kv, suffix, num_state_tokens):
    pk, pv = prefix_kv
    sq, sk, sv = suffix
    width = sq.shape[2] // len(self.lengths)
    order, inverse = _kv_order(self, width)

    def pack(prefix_kv, suffix_kv):
        tokens = torch.cat((prefix_kv.transpose(1, 2), suffix_kv.transpose(1, 2)), dim=1)
        return _PermuteTokens.apply(tokens, order, inverse).transpose(1, 2)

    return _action_attention(
        self, module, sq, pack(pk, sk), pack(pv, sv), width,
        num_state_tokens == 0 and _fold_action_heads(module, sq, sk, width),
    )


def _compile_enabled(layer, suffix, packed):
    if torch_compile_disabled():
        return False
    return bool(layer.training and packed and suffix.is_cuda and getattr(torch.version, "__hcu_version__", None))


def use_compiled_project(self, suffix, temb, positions, packed=False):
    return _compile_enabled(self, suffix, packed)


def use_compiled_finish(self, suffix, output, gate, temb, packed=False):
    return _compile_enabled(self, suffix, packed)


def compile_branch(original, options):
    if torch_compile_disabled():
        return original

    # Compile each unbound method once across layers, outside variable-length attention.
    compiled = None

    @wraps(original)
    def forward(*args, **kwargs):
        nonlocal compiled
        if compiled is None:
            compiled = torch.compile(
                original, backend="inductor", fullgraph=True, dynamic=False,
                options={"emulate_precision_casts": True},
            )
        return compiled(*args, **kwargs)

    return forward
