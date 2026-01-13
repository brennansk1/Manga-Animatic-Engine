import torch
import gc

def flush_vram():
    """
    Aggressively flush VRAM by clearing CUDA cache and running garbage collection.
    This ensures models are unloaded and memory is freed between pipeline phases.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()  # Ensure all operations are complete
    gc.collect()  # Run Python garbage collection