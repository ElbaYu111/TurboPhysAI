"""Trade spare HCU memory for fewer FSDP2 all-gathers and decoder replays."""

import os
from functools import wraps

import torch
import torch.distributed as dist

from . import fast_training, torch_compile_disabled


class DecoderRetention:
    """One policy per FSDP root. Only decoder stages change their reshard policy."""

    def __init__(self, policy, device):
        layers = policy.vlm.language_model.layers
        # Joint stages are sharded as a group whose forward owner is the expert.
        self.stages = (*layers[:policy.layer_offset], *policy.expert.layers)
        props = torch.cuda.get_device_properties(device)
        self.capacity = props.total_memory
        self.fast = fast_training() and getattr(props, "gcnArchName", "").startswith("gfx936")
        self.active_keep = 0
        self.offset = policy.layer_offset
        self.mlps = []
        if self.fast and os.getenv("TURBO_PHYSAI_SPIRIT_FAST_MLP", "1") != "0":
            from liger_kernel.transformers.swiglu import LigerSwiGLUMLP

            from . import swiglu

            # The extra layers only fit if the installed patch regenerates the
            # down-projection input. Respect disabled groups and module hooks.
            mlps = [layer.mlp for layer in layers]
            if all(
                isinstance(mlp, LigerSwiGLUMLP) and mlp.intermediate_size == 9728
                and getattr(mlp.forward, "__turbo_physai_optimized__", None) is swiglu.forward
                and swiglu.supported_projection(mlp.down_proj)
                for mlp in mlps
            ):
                self.mlps = mlps
        self.supported = all(hasattr(stage, "set_reshard_after_forward") for stage in self.stages)

    def configure(self, hidden, batch, patches):
        # A local length check alone can give different collective orders across
        # ranks. Agree before calling the first decoder layer, including when
        # returning to the ordinary recipe for a longer batch.
        eligible = (
            self.supported and self.capacity >= 63 * 1024**3
            and hidden.dtype == torch.bfloat16 and hidden.size(1) <= 12032
            and batch <= 32 and patches <= 30720
        )
        limit = 7 if self.mlps else 2
        flag = torch.tensor(limit if eligible else 0, device=hidden.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        keep = int(flag.item())
        if keep != self.active_keep:
            for stage in self.stages:
                stage.set_reshard_after_forward(keep == 0, recurse=False)
            for i, mlp in enumerate(self.mlps):
                mlp._spirit_recompute_swiglu = keep > 2 and i >= self.offset - keep
            self.active_keep = keep
        return keep


def wrap_prepare_fsdp2(original, options):
    @wraps(original)
    def prepare_fsdp2(policy, device, *, bf16=True):
        model = original(policy, device, bf16=bf16)
        if (
            bf16 and device.type == "cuda" and getattr(torch.version, "__hcu_version__", None)
            and dist.get_world_size() == 8 and policy.gradient_checkpointing and policy.packed_training
            and not torch_compile_disabled() and os.getenv("TURBO_PHYSAI_SPIRIT_DISABLE_RETENTION") != "1"
        ):
            text = policy.vlm.config.text_config
            vision = policy.vlm.config.vision_config
            if (
                policy.layer_offset == 18 and len(policy.expert.layers) == 18
                and text.hidden_size == 2560 and text.intermediate_size == 9728
                and vision.depth == 24 and vision.hidden_size == 1024
                and policy.config.horizon == 16 and not policy.config.use_state
            ):
                policy._spirit_retention = DecoderRetention(policy, device)
                if (
                    policy._spirit_retention.fast and torch.are_deterministic_algorithms_enabled()
                    and os.getenv("TURBO_PHYSAI_SPIRIT_KEEP_MEMORY_FILL") != "1"
                ):
                    # Only in dedicated torchrun workers. Keep deterministic
                    # algorithms and FA2 backward, skip the debug NaN fill.
                    torch.utils.deterministic.fill_uninitialized_memory = False
        return model

    return prepare_fsdp2
