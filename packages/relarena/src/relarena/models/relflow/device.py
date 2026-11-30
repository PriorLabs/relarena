"""Numerical settings shared by the registered model and its standalone replay."""
import os


def configure(seed):
    import sys
    import torch
    if sys.version_info[:2] != (3,12) or torch.__version__ != '2.13.0+cu130':
        raise RuntimeError('Use the frozen Python 3.12 / torch 2.13.0+cu130 submission environment')
    if os.environ.get('PYTHONHASHSEED')!=str(seed) or os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise RuntimeError('Start Python with PYTHONHASHSEED equal to the run seed and CUBLAS_WORKSPACE_CONFIG=:4096:8')
    if torch.get_num_threads()!=1: torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    # Runs are seeded but not bit-reproducible: another GPU never replays our numerics, so
    # fused attention kernels and TF32 trade exact reruns for speed and memory.
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
