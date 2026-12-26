"""Keep joint activations and selectively checkpoint language-only layers."""

import torch


def use_joint_activations(self, state, actions, time, prefix, cache=None):
    return self.training and self.gradient_checkpointing and cache is None


def _inject_image_rows(hidden, rows, features, *, residual=False):
    # Rows are unique and in packed token order. Avoid expanding a mask over
    # hidden_size and re-running nonzero for each DeepStack residual.
    if features.shape != (rows.numel(), hidden.shape[-1]):
        raise ValueError(
            f"Image features and image tokens do not match: tokens: {rows.numel()}, "
            f"features: {tuple(features.shape)}"
        )
    values = features.to(hidden).unsqueeze(0)
    if residual:
        return hidden.index_add(1, rows, values)
    return hidden.index_copy(1, rows, values)


def velocity(self, state, actions, time, prefix, cache=None):
    from model.modeling_spirit import PackedAttention, attention_mask, suffix_positions
    from torch.utils.checkpoint import checkpoint

    suffix = self.embed_suffix(state, actions)
    temb = self.expert.timestep(time)
    valid = prefix["attention_mask"].bool()
    positions = suffix_positions(prefix["position_ids"], valid, suffix.shape[1])
    packed = self.packed_training
    lengths = PackedAttention(valid) if packed else None
    input_ids, text_positions = prefix["input_ids"], prefix["position_ids"]
    if packed:
        suffix = suffix.flatten(0, 1).unsqueeze(0)
        positions = positions.flatten(1).unsqueeze(1)
        input_ids = input_ids[valid].unsqueeze(0)
        text_positions = text_positions[:, valid].unsqueeze(1)
    suffix_rope = self.vlm.language_model.rotary_emb(suffix, positions)
    layers = self.vlm.language_model.layers
    hidden = self.vlm.get_input_embeddings()(input_ids)
    keep = 0
    retention = getattr(self, "_spirit_retention", None)
    if packed and retention is not None:
        keep = retention.configure(hidden, state.size(0), prefix["pixel_values"].size(0))
    image_rows = None
    if packed and input_ids.is_cuda and getattr(torch.version, "__hcu_version__", None):
        image_rows = (input_ids[0] == self.vlm.config.image_token_id).nonzero(as_tuple=True)[0]
    image_embeds, deepstack = self.vlm.get_image_features(
        prefix["pixel_values"], prefix["image_grid_thw"].int()
    )
    image_embeds = torch.cat(image_embeds, 0).to(hidden.device, hidden.dtype)
    if image_rows is not None:
        hidden = _inject_image_rows(hidden, image_rows, image_embeds)
    else:
        image_mask, _ = self.vlm.get_placeholder_mask(
            input_ids, inputs_embeds=hidden, image_features=image_embeds
        )
        hidden = hidden.masked_scatter(image_mask, image_embeds)
    prefix_rope = self.vlm.language_model.rotary_emb(hidden, text_positions)
    if packed:
        native_mask = None
        kwargs = lengths.kwargs(lengths.lengths, lengths.lengths)
    else:
        native_mask = attention_mask(valid, hidden.shape[1], hidden.dtype, causal=True)
        kwargs = {}
    for index, layer in enumerate(layers):
        if index < self.layer_offset:
            layer_kwargs = dict(
                hidden_states=hidden,
                position_embeddings=prefix_rope,
                attention_mask=native_mask,
                use_cache=False,
                **kwargs,
            )
            if index < self.layer_offset - keep:
                hidden = checkpoint(layer, use_reentrant=False, **layer_kwargs)
            else:
                hidden = layer(**layer_kwargs)
        else:
            expert = self.expert.layers[index - self.layer_offset]
            # Only the final action stream reaches the loss. The last
            # expert still needs the prefix keys/values and their gradients.
            if (
                index == len(layers) - 1 and packed and keep and getattr(retention, "fast", False)
                and not self.config.use_state and layer.self_attn.attention_dropout == 0
            ):
                lengths._spirit_final_layer = layer
            # Keep activations for joint language/action blocks to avoid recomputation.
            hidden, suffix = expert(
                layer,
                hidden,
                suffix,
                prefix_rope,
                suffix_rope,
                lengths if packed else valid,
                temb,
                int(self.config.use_state),
            )
        if index < len(deepstack):
            if image_rows is not None:
                hidden = _inject_image_rows(hidden, image_rows, deepstack[index], residual=True)
            else:
                hidden = self.vlm.language_model._deepstack_process(
                    hidden, image_mask[..., 0], deepstack[index]
                )
    suffix = self.expert.finish(suffix, temb, packed)
    if packed:
        suffix = suffix.reshape(state.shape[0], -1, suffix.shape[-1])
    return self.action_out_proj(suffix[:, -self.config.horizon :].float())
