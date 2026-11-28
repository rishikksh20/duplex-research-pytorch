"""Release completed-session objects and unused accelerator allocator blocks."""

import gc
import sys


def release_runtime_memory():
    gc.collect()
    if torch := sys.modules.get("torch"):
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    if mx := sys.modules.get("mlx.core"):
        mx.clear_cache()
