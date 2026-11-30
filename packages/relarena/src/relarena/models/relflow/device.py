"""Numerical settings shared by every registered relflow model."""


def configure(seed: int) -> None:
    """Fix the thread counts and fast-kernel switches every fit runs with.

    Seeding is left to the trainer.
    """
    import torch

    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        # The pool is fixed once the process has run inter-op work; keep it then.
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    # Runs are seeded but not bit-reproducible: another GPU never replays our numerics,
    # so fused attention kernels and TF32 trade exact reruns for speed and memory.
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
