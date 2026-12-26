"""Share one temporary safetensors mapping during single-node initialization."""

import os
import shutil
import stat
import tempfile
from contextlib import ExitStack
from functools import wraps
from pathlib import Path

import torch.distributed as dist


def _snapshot(source, stack, directory="/dev/shm"):
    """Publish a complete copy only when there is also room for data workers."""
    try:
        info = source.stat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_dev == os.stat(directory).st_dev
            or shutil.disk_usage(directory).free < 2 * info.st_size + (8 << 30)
        ):
            return None
        folder = stack.enter_context(tempfile.TemporaryDirectory(dir=directory, prefix="spirit-"))
        local = Path(folder) / source.name
        shutil.copyfile(source, local)
        current = source.stat()
        if (
            local.stat().st_size == info.st_size == current.st_size
            and os.path.samestat(current, info)
            and current.st_mtime_ns == info.st_mtime_ns
        ):
            return str(local)
    except OSError:
        # Missing or read-only tmpfs, quota exhaustion or an unavailable source.
        # The original loader remains responsible for reporting checkpoint errors.
        pass
    return None


def wrap_load_file(original, options):
    @wraps(original)
    def load_file(filename, device="cpu"):
        # Only the single-node launcher opts in: its workers all load the same
        # file after process group initialization. Leave rank-local loads alone.
        if not (
            device == "cpu"
            and os.getenv("TURBO_PHYSAI_SPIRIT_STAGE_CHECKPOINT") == "1"
            and os.getenv("LOCAL_WORLD_SIZE") == "8"
            and dist.is_initialized() and dist.get_world_size() == 8
            and Path(filename).name == "model.safetensors"
        ):
            return original(filename, device=device)

        with ExitStack() as stack:
            source = Path(filename).resolve()
            message = [None]
            if dist.get_rank() == 0:
                message[0] = (str(source), _snapshot(source, stack))
            dist.broadcast_object_list(message, src=0)
            expected, local = message[0]
            if local is None:
                return original(filename, device=device)
            try:
                if str(source) == expected and Path(local).is_file():
                    if dist.get_rank() == 0:
                        print("Spirit: using a shared checkpoint mapping in /dev/shm", flush=True)
                    return original(local, device=device)
                return original(filename, device=device)
            finally:
                # Linux mappings remain valid after unlink. Wait only until
                # every worker has opened the file, not until training exits.
                dist.barrier()

    return load_file
